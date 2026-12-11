"""Selective FFmpeg minterpolate / RIFE interpolation and streaming render engine."""

from __future__ import annotations

import collections
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .analyzer import _read_exact, downsample_y_plane, estimate_flow_and_residual
from .binaries import detect_capabilities, passthrough_fps_args, resolve_ffmpeg_path, resolve_rife_path, usable_cpu_count
from .detector import evaluate_verification
from .types import (
    AnalysisData,
    CancelledError,
    ExportOptions,
    PostRenderVerification,
    js_round,
)

_encoder_working_cache: dict[str, bool] = {}


def is_encoder_working(ffmpeg: str, encoder: str, pix_fmt: str) -> bool:
    key = f"{encoder}:{pix_fmt}"
    if key in _encoder_working_cache:
        return _encoder_working_cache[key]
    args = [
        ffmpeg,
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=128x128:d=0.04:r=25",
        "-frames:v",
        "1",
        "-c:v",
        encoder,
        "-pix_fmt",
        pix_fmt,
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=6,
            check=False,
        )
        ok = res.returncode == 0
    except Exception:
        ok = False
    _encoder_working_cache[key] = ok
    return ok


def choose_video_encoder(
    ffmpeg: str,
    analysis: AnalysisData,
    options: ExportOptions,
    use_10bit: bool,
) -> tuple[str, list[str], str]:
    caps = detect_capabilities()
    info = analysis.info
    src_is_hevc = re.search(r"hevc|h265", info.codecName, re.IGNORECASE) is not None

    quality_mult = (
        1.15
        if options.quality == "balanced"
        else 2.0
        if options.quality == "high"
        else 3.2
        if options.quality == "lossless-like"
        else 1.6
    )

    base_rate = info.bitRate if info.bitRate > 0 else 14_000_000
    min_rate = 8_000_000 if options.quality == "balanced" else 12_000_000
    target_bitrate = js_round(min(180_000_000, max(min_rate, base_rate * quality_mult)))

    crf_h264 = (
        "12"
        if options.quality == "lossless-like"
        else "14"
        if options.quality == "high"
        else "19"
        if options.quality == "balanced"
        else "15"
    )
    crf_hevc = (
        "14"
        if options.quality == "lossless-like"
        else "16"
        if options.quality == "high"
        else "21"
        if options.quality == "balanced"
        else "18"
    )

    if options.codec == "prores":
        return (
            "prores_ks",
            ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
            "ProRes 422 HQ",
        )

    want_hevc = (
        options.codec == "hevc"
        or (options.codec == "auto" and (src_is_hevc or use_10bit or info.color.isHDR))
        or (options.codec == "h264" and use_10bit)
    )

    out_pix_fmt = "yuv420p10le" if use_10bit else "yuv420p"

    if want_hevc:
        for cand in caps.hwEncoders.get("hevc", []):
            if cand == "libx265":
                continue
            if is_encoder_working(ffmpeg, cand, out_pix_fmt):
                return (
                    cand,
                    ["-c:v", cand, "-b:v", str(target_bitrate), "-tag:v", "hvc1", "-pix_fmt", out_pix_fmt],
                    cand,
                )
        return (
            "libx265",
            [
                "-c:v",
                "libx265",
                "-crf",
                crf_hevc,
                "-preset",
                "medium",
                "-pix_fmt",
                out_pix_fmt,
                "-tag:v",
                "hvc1",
            ],
            "libx265",
        )

    for cand in caps.hwEncoders.get("h264", []):
        if cand == "libx264":
            continue
        if is_encoder_working(ffmpeg, cand, "yuv420p"):
            return (
                cand,
                ["-c:v", cand, "-b:v", str(target_bitrate), "-pix_fmt", "yuv420p"],
                cand,
            )

    return (
        "libx264",
        [
            "-c:v",
            "libx264",
            "-crf",
            crf_h264,
            "-preset",
            "medium",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
        ],
        "libx264",
    )


def pick_quantized_divisor(phases: list[float]) -> int:
    if len(phases) == 1 and abs(phases[0] - 0.5) <= 0.04:
        return 2
    best_q = 2
    best_err = math.inf
    for q in range(2, 13):
        max_err = 0.0
        for ph in phases:
            k = min(q - 1, max(1, js_round(ph * q)))
            err = abs(k / q - ph)
            if err > max_err:
                max_err = err
        if max_err < best_err - 1e-4:
            best_err = max_err
            best_q = q
        if max_err <= 0.025:
            break
    return best_q


def blend_raw_frames(a: bytes, b: bytes, t: float, is_10bit: bool) -> bytes:
    inv = 1.0 - t
    if is_10bit:
        arr_a = np.frombuffer(a, dtype="<u2").astype(np.float64)
        arr_b = np.frombuffer(b, dtype="<u2").astype(np.float64)
        out = np.floor(arr_a * inv + arr_b * t + 0.5).clip(0, 65535).astype("<u2")
        return out.tobytes()
    arr_a = np.frombuffer(a, dtype=np.uint8).astype(np.float64)
    arr_b = np.frombuffer(b, dtype=np.uint8).astype(np.float64)
    out = np.floor(arr_a * inv + arr_b * t + 0.5).clip(0, 255).astype(np.uint8)
    return out.tobytes()


def interpolate_phases_ffmpeg_mci(
    ffmpeg: str,
    frame_a: bytes,
    frame_b: bytes,
    phases: list[float],
    width: int,
    height: int,
    pix_fmt: str,
    frame_bytes: int,
    cancel_event: Optional[threading.Event] = None,
) -> list[bytes]:
    q = pick_quantized_divisor(phases)
    search_param = min(96, max(48, js_round(width / 20)))
    is_10bit = pix_fmt == "yuv420p10le"
    results: list[bytes] = []
    for ph in phases:
        if cancel_event and cancel_event.is_set():
            raise CancelledError("CANCELLED")

        # Output ticks start at the first input frame, so fps=q/k renders only phase k/q;
        # before the midpoint the pair is swapped to keep that tick the only one inside it.
        k = min(q - 1, max(1, js_round(ph * q)))
        first, second, steps = (frame_a, frame_b, k) if 2 * k >= q else (frame_b, frame_a, q - k)
        flt = (
            f"minterpolate=fps={q}/{steps}:mi_mode=mci:mc_mode=aobmc:"
            f"me_mode=bidir:vsbmc=1:search_param={search_param}:scd=none"
        )

        proc = subprocess.Popen(
            [
                ffmpeg,
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                pix_fmt,
                "-s",
                f"{width}x{height}",
                "-r",
                "1",
                "-i",
                "pipe:0",
                "-vf",
                flt,
                "-frames:v",
                "2",
                "-f",
                "rawvideo",
                "-pix_fmt",
                pix_fmt,
                "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # communicate() writes stdin in PIPE_BUF chunks under the GIL, which serializes
        # parallel workers; one blocking write on a thread releases it.
        def feed() -> None:
            assert proc.stdin is not None
            try:
                proc.stdin.write(first + second + second)
                proc.stdin.close()
            except OSError:
                pass

        err_chunks: list[bytes] = []
        feeder = threading.Thread(target=feed, daemon=True)
        drainer = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()), daemon=True)
        feeder.start()
        drainer.start()
        try:
            assert proc.stdout is not None
            out_buf = proc.stdout.read()
            proc.wait()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            proc.wait()
            raise
        finally:
            feeder.join()
            drainer.join()
        err_buf = b"".join(err_chunks)

        if cancel_event and cancel_event.is_set():
            raise CancelledError("CANCELLED")

        if proc.returncode != 0:
            err_str = err_buf.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg minterpolate error ({proc.returncode}): {err_str}")

        if len(out_buf) >= 2 * frame_bytes:
            results.append(out_buf[frame_bytes : 2 * frame_bytes])
        else:
            results.append(blend_raw_frames(frame_a, frame_b, ph, is_10bit))
    return results


def interpolate_phases_rife(
    ffmpeg: str,
    rife_bin: str,
    frame_a: bytes,
    frame_b: bytes,
    phases: list[float],
    width: int,
    height: int,
    pix_fmt: str,
    frame_bytes: int,
    cancel_event: Optional[threading.Event] = None,
) -> list[bytes]:
    work_dir = tempfile.mkdtemp(prefix="fluidflow-rife-")
    try:
        a_path = os.path.join(work_dir, "a.png")
        b_path = os.path.join(work_dir, "b.png")

        def raw_to_png(raw: bytes, dst: str) -> None:
            r = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    pix_fmt,
                    "-s",
                    f"{width}x{height}",
                    "-i",
                    "pipe:0",
                    "-frames:v",
                    "1",
                    "-y",
                    dst,
                ],
                input=raw,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )
            if r.returncode != 0:
                raise RuntimeError(
                    f"RIFE PNG export failed: {r.stderr.decode('utf-8', errors='replace')}"
                )

        def png_to_raw(src: str) -> bytes:
            r = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-i",
                    src,
                    "-frames:v",
                    "1",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    pix_fmt,
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if r.returncode != 0 or len(r.stdout) < frame_bytes:
                raise RuntimeError(
                    f"RIFE PNG conversion failed: {r.stderr.decode('utf-8', errors='replace')}"
                )
            return r.stdout[:frame_bytes]

        raw_to_png(frame_a, a_path)
        raw_to_png(frame_b, b_path)

        # Only rife-v4 models take an arbitrary timestep (-s); the binary defaults to rife-v2.3.
        # It also exits 0 with a black frame when the model folder is missing, so check it first.
        model_dir = os.path.join(os.path.dirname(os.path.realpath(rife_bin)), "rife-v4.6")
        if os.path.isdir(model_dir):
            results: list[bytes] = []
            for i, ph in enumerate(phases):
                if cancel_event and cancel_event.is_set():
                    raise CancelledError("CANCELLED")
                m_path = os.path.join(work_dir, f"m{i}.png")
                r = subprocess.run(
                    [rife_bin, "-m", model_dir, "-0", a_path, "-1", b_path, "-s", f"{ph:.6f}", "-o", m_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=60,
                    check=False,
                )
                if r.returncode != 0 or not os.path.isfile(m_path):
                    break
                results.append(png_to_raw(m_path))
            else:
                return results

        return interpolate_phases_ffmpeg_mci(
            ffmpeg, frame_a, frame_b, phases, width, height, pix_fmt, frame_bytes, cancel_event
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def render_with_ffmpeg_engine(
    analysis: AnalysisData,
    output_path: str,
    options: ExportOptions,
    use_rife: bool,
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> PostRenderVerification:
    t0 = time.monotonic()
    ffmpeg = resolve_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")

    rife_bin = resolve_rife_path(options.rifePath) if use_rife else None
    if use_rife and not rife_bin:
        raise RuntimeError("rife-ncnn-vulkan was not found. Please set its path in Export settings.")

    info = analysis.info
    plan = analysis.plan
    rotated90 = abs(info.rotation) in (90, 270)
    eff_w = (info.height if rotated90 else info.width) & ~1
    eff_h = (info.width if rotated90 else info.height) & ~1

    use_10bit = options.preserve10Bit and info.color.bitDepth >= 10
    raw_pix_fmt = "yuv420p10le" if use_10bit else "yuv420p"
    cw = math.ceil(eff_w / 2)
    ch = math.ceil(eff_h / 2)
    frame_bytes = (eff_w * eff_h + 2 * cw * ch) * (2 if use_10bit else 1)

    _, enc_args, enc_label = choose_video_encoder(ffmpeg, analysis, options, use_10bit)
    fps_str = f"{info.fpsNum}/{info.fpsDen}"

    color_args: list[str] = []
    if info.color.colorPrimaries and info.color.colorPrimaries != "unknown":
        color_args.extend(["-color_primaries", info.color.colorPrimaries])
    if info.color.colorTransfer and info.color.colorTransfer != "unknown":
        color_args.extend(["-color_trc", info.color.colorTransfer])
    if info.color.colorSpace and info.color.colorSpace != "unknown":
        color_args.extend(["-colorspace", info.color.colorSpace])
    if info.color.colorRange and info.color.colorRange != "unknown":
        color_args.extend(["-color_range", info.color.colorRange])

    audio_args: list[str] = []
    out_ext = Path(output_path).suffix.lower()
    if options.audioMode == "none" or not info.hasAudio:
        audio_args.append("-an")
    else:
        compatible_passthrough = options.audioMode == "passthrough" and (
            out_ext == ".mov"
            or re.match(r"^(aac|mp3|ac3|eac3|alac|opus)$", info.audioCodec or "", re.IGNORECASE) is not None
        )
        if compatible_passthrough:
            audio_args.extend(["-map", "1:a:0?", "-c:a", "copy"])
        else:
            audio_args.extend(["-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"])

    encoder_args = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        raw_pix_fmt,
        "-s",
        f"{eff_w}x{eff_h}",
        "-r",
        fps_str,
        "-i",
        "pipe:0",
        "-i",
        info.path,
        "-map",
        "0:v:0",
        *audio_args,
        "-vf",
        "scale=flags=accurate_rnd+full_chroma_int",
        *enc_args,
        "-threads",
        str(usable_cpu_count()),
        *color_args,
        *(["-movflags", "+faststart"] if out_ext == ".mp4" else []),
        output_path,
    ]

    decoder_args = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        info.path,
        "-map",
        "0:v:0",
        "-vf",
        f"scale={eff_w}:{eff_h}:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format={raw_pix_fmt}",
        *passthrough_fps_args(ffmpeg),
        "-f",
        "rawvideo",
        "-pix_fmt",
        raw_pix_fmt,
        "pipe:1",
    ]

    last_used: dict[int, int] = {}
    total_targets = 0
    for out_idx, p in enumerate(plan):
        if p.kind == "mix":
            total_targets += 1
            a_idx = int(p.a or 0)
            b_idx = int(p.b or 0)
            last_used[a_idx] = max(last_used.get(a_idx, -1), out_idx)
            last_used[b_idx] = max(last_used.get(b_idx, -1), out_idx)
        else:
            s_idx = int(p.srcIndex if p.srcIndex is not None else out_idx)
            last_used[s_idx] = max(last_used.get(s_idx, -1), out_idx)

    engine_label = (
        f"RIFE GPU + {enc_label}{' (10-Bit)' if use_10bit else ''}"
        if rife_bin
        else f"FFmpeg Optical Flow + {enc_label}{' (10-Bit)' if use_10bit else ''}"
    )

    after_steps: list[float] = []
    prev_written_luma: Optional[np.ndarray] = None
    replaced_count = 0

    decoder = subprocess.Popen(
        decoder_args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    encoder = subprocess.Popen(
        encoder_args,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    dec_err_chunks: list[bytes] = []
    enc_err_chunks: list[bytes] = []

    def drain_stream(stream, sink: list[bytes]) -> None:
        while True:
            data = stream.read(4096)
            if not data:
                break
            sink.append(data)

    dec_err_thread = threading.Thread(target=drain_stream, args=(decoder.stderr, dec_err_chunks), daemon=True)
    enc_err_thread = threading.Thread(target=drain_stream, args=(encoder.stderr, enc_err_chunks), daemon=True)
    dec_err_thread.start()
    enc_err_thread.start()

    def kill_both() -> None:
        for p in (decoder, encoder):
            try:
                p.kill()
            except Exception:
                pass

    next_decode_idx = 0
    eof = False
    cache: dict[int, bytes] = {}

    def decode_up_to(target_src_idx: int) -> None:
        nonlocal next_decode_idx, eof
        assert decoder.stdout is not None
        while not eof and next_decode_idx <= target_src_idx:
            if cancel_event and cancel_event.is_set():
                raise CancelledError("CANCELLED")
            frame = _read_exact(decoder.stdout, frame_bytes)
            if frame is None:
                eof = True
                break
            if next_decode_idx in last_used:
                cache[next_decode_idx] = frame
            next_decode_idx += 1

    def evict_through(out_idx: int) -> None:
        to_del = [k for k in cache if last_used.get(k, -1) <= out_idx]
        for k in to_del:
            del cache[k]

    def write_output_frame(buf: bytes) -> None:
        nonlocal prev_written_luma
        y_arr = np.frombuffer(buf, dtype=np.uint8)
        pixels, lw, lh = downsample_y_plane(y_arr, eff_w, eff_h, 10 if use_10bit else 8)
        if prev_written_luma is not None:
            step, _ = estimate_flow_and_residual(prev_written_luma, pixels, lw, lh)
            after_steps.append(float(step))
        else:
            after_steps.append(0.0)
        prev_written_luma = pixels

        assert encoder.stdin is not None
        encoder.stdin.write(buf)
        encoder.stdin.flush()

    # Interpolation is one subprocess per pair, so pairs run in parallel and are written
    # in plan order. RIFE stays serial: concurrent GPU runs are untested.
    workers = 1 if rife_bin else usable_cpu_count()
    pool = ThreadPoolExecutor(max_workers=workers)
    pending: collections.deque[tuple[Future, bool]] = collections.deque()

    def write_ready(max_pending: int) -> None:
        nonlocal replaced_count
        while pending and (len(pending) > max_pending or pending[0][0].done()):
            fut, interpolated = pending.popleft()
            for f in fut.result():
                write_output_frame(f)
                if interpolated:
                    replaced_count += 1

    def push(frames: list[bytes], interpolated: bool = False) -> None:
        fut: Future = Future()
        fut.set_result(frames)
        pending.append((fut, interpolated))

    try:
        if cancel_event and cancel_event.is_set():
            raise CancelledError("CANCELLED")

        out_idx = 0
        total_out = len(plan)
        last_progress_ms = 0.0

        while out_idx < total_out:
            if cancel_event and cancel_event.is_set():
                raise CancelledError("CANCELLED")
            entry = plan[out_idx]

            if entry.kind == "mix":
                a_idx = int(entry.a or 0)
                b_idx = int(entry.b or 0)
                batch_phases: list[float] = [float(entry.phase or 0.5)]
                look = out_idx + 1
                while look < total_out:
                    nxt = plan[look]
                    if nxt.kind == "mix" and nxt.a == a_idx and nxt.b == b_idx:
                        batch_phases.append(float(nxt.phase or 0.5))
                        look += 1
                    else:
                        break

                decode_up_to(max(a_idx, b_idx))
                buf_a = cache.get(a_idx)
                buf_b = cache.get(b_idx)

                if buf_a is not None and buf_b is not None:
                    if rife_bin:
                        fut = pool.submit(
                            interpolate_phases_rife,
                            ffmpeg,
                            rife_bin,
                            buf_a,
                            buf_b,
                            batch_phases,
                            eff_w,
                            eff_h,
                            raw_pix_fmt,
                            frame_bytes,
                            cancel_event,
                        )
                    else:
                        fut = pool.submit(
                            interpolate_phases_ffmpeg_mci,
                            ffmpeg,
                            buf_a,
                            buf_b,
                            batch_phases,
                            eff_w,
                            eff_h,
                            raw_pix_fmt,
                            frame_bytes,
                            cancel_event,
                        )
                    pending.append((fut, True))
                elif buf_a is not None or buf_b is not None:
                    fallback_buf = buf_a if buf_a is not None else buf_b
                    assert fallback_buf is not None
                    push([fallback_buf] * len(batch_phases))

                evict_through(look - 1)
                out_idx = look
            else:
                src_idx = int(entry.srcIndex if entry.srcIndex is not None else out_idx)
                decode_up_to(src_idx)
                src = cache.get(src_idx)
                if src is not None:
                    push([src])
                evict_through(out_idx)
                out_idx += 1

            write_ready(2 * workers)

            now = time.monotonic()
            if on_progress and (now - last_progress_ms) >= 0.07:
                last_progress_ms = now
                pct = min(0.95, out_idx / max(1, total_out))
                on_progress(
                    pct,
                    f"Frame {out_idx} of {total_out} · {replaced_count}/{total_targets} interpolated",
                )

        write_ready(0)

        if on_progress:
            on_progress(0.97, "Finalizing file…")

        if encoder.stdin:
            encoder.stdin.close()
        if decoder.stdout:
            decoder.stdout.close()
        if decoder.poll() is None:
            try:
                decoder.terminate()
            except Exception:
                pass

        dec_code = decoder.wait()
        enc_code = encoder.wait()
        dec_err_thread.join(timeout=2)
        enc_err_thread.join(timeout=2)

        if cancel_event and cancel_event.is_set():
            raise CancelledError("CANCELLED")

        if dec_code not in (0, -15) and not eof and next_decode_idx == 0:
            dec_err = b"".join(dec_err_chunks).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Video decoding failed ({dec_code}): {dec_err}")

        if enc_code != 0:
            enc_err = b"".join(enc_err_chunks).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Video encoding failed ({enc_code}): {enc_err}")

        hitches_after, jitter_before, jitter_after, shot_stats = evaluate_verification(
            analysis, after_steps
        )

        return PostRenderVerification(
            outputPath=output_path,
            afterSteps=after_steps,
            hitchesBefore=analysis.totalHitches,
            hitchesAfter=hitches_after,
            jitterBefore=jitter_before,
            jitterAfter=jitter_after,
            shotStats=shot_stats,
            replacedCount=replaced_count,
            engineUsed=engine_label,
            renderMs=int((time.monotonic() - t0) * 1000),
            outputSizeBytes=os.path.getsize(output_path),
        )
    except Exception:
        kill_both()
        try:
            decoder.wait(timeout=2)
        except Exception:
            pass
        try:
            encoder.wait(timeout=2)
        except Exception:
            pass
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
