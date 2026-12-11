"""Motion, HSV histogram, and 2-level optical flow analysis, accelerated with Numba."""

from __future__ import annotations

import math
import subprocess
import threading
import time
from concurrent.futures import Executor, ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np
from numba import njit

from .binaries import passthrough_fps_args, resolve_ffmpeg_path, usable_cpu_count
from .detector import median, percentile, run_detection
from .probe import probe_clip
from .types import (
    AnalysisData,
    CancelledError,
    DetectionOptions,
    DetectionOverrides,
    js_round,
)

ANALYSIS_WIDTH = 480
H_BINS = 32
S_BINS = 16
HIST_LEN = H_BINS * S_BINS
FLOW_BLOCK = 16
FLOW_MARGIN = 16


@njit(cache=True)
def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    length = min(a.shape[0], b.shape[0])
    if length == 0:
        return 0.0
    total = np.int64(0)
    for i in range(length):
        d = np.int32(a[i]) - np.int32(b[i])
        total += -d if d < 0 else d
    return float(total) / float(length)


@njit(cache=True)
def extract_gray_and_hsv_hist(rgb: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract BT.709 grayscale luma + L1-normalized 32x16 HxS HSV histogram in one pass."""
    n = w * h
    gray = np.empty(n, dtype=np.uint8)
    hist = np.zeros(HIST_LEN, dtype=np.float32)

    rgb_off = 0
    for i in range(n):
        r = np.int32(rgb[rgb_off])
        g = np.int32(rgb[rgb_off + 1])
        b = np.int32(rgb[rgb_off + 2])
        rgb_off += 3

        gray[i] = np.uint8((r * 54 + g * 183 + b * 19) >> 8)

        mx = r if r > g else g
        if b > mx:
            mx = b
        mn = r if r < g else g
        if b < mn:
            mn = b
        delta = mx - mn

        hue_norm = 0.0
        if delta > 0:
            if mx == r:
                h6 = float(g - b) / float(delta)
                if h6 < 0.0:
                    h6 += 6.0
            elif mx == g:
                h6 = float(b - r) / float(delta) + 2.0
            else:
                h6 = float(r - g) / float(delta) + 4.0
            hue_norm = h6 / 6.0

        sat_norm = (float(delta) / float(mx)) if mx > 0 else 0.0
        hb = int(hue_norm * H_BINS)
        if hb >= H_BINS:
            hb = H_BINS - 1
        sb = int(sat_norm * S_BINS)
        if sb >= S_BINS:
            sb = S_BINS - 1
        hist[hb * S_BINS + sb] += np.float32(1.0)

    inv = np.float32(1.0 / float(max(1, n)))
    for i in range(HIST_LEN):
        hist[i] *= inv

    return gray, hist


@njit(cache=True)
def bhattacharyya_distance(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    bc = 0.0
    for i in range(HIST_LEN):
        p = float(hist_a[i]) * float(hist_b[i])
        if p > 0.0:
            bc += math.sqrt(p)
    d = 1.0 - bc
    return 0.0 if d <= 0.0 else math.sqrt(d)


@njit(cache=True)
def _downsample2x(src: np.ndarray, w: int, h: int) -> tuple[np.ndarray, int, int]:
    hw = w >> 1
    hh = h >> 1
    buf = np.empty(hw * hh, dtype=np.uint8)
    for y in range(hh):
        r0 = (y << 1) * w
        r1 = r0 + w
        dst_row = y * hw
        for x in range(hw):
            sx = x << 1
            val = (
                np.int32(src[r0 + sx])
                + np.int32(src[r0 + sx + 1])
                + np.int32(src[r1 + sx])
                + np.int32(src[r1 + sx + 1])
                + 2
            ) >> 2
            buf[dst_row + x] = np.uint8(val)
    return buf, hw, hh


@njit(cache=True)
def _block_sad(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    w: int,
    block_size: int,
    bx: int,
    by: int,
    dx: int,
    dy: int,
    pen: float = 0.0,
    best: float = math.inf,
) -> int:
    # Returns early, with a partial sum, once sad + pen can no longer beat best: SAD only grows.
    sad = 0
    by_d = by + dy
    bx_d = bx + dx
    for py in range(0, block_size, 2):
        row_a = (by + py) * w + bx
        row_b = (by_d + py) * w + bx_d
        for px in range(0, block_size, 2):
            d = np.int32(frame_a[row_a + px]) - np.int32(frame_b[row_b + px])
            sad += -d if d < 0 else d
        if float(sad) + pen >= best:
            return sad
    return sad


@njit(cache=True)
def _half_sad(
    half_a: np.ndarray,
    half_b: np.ndarray,
    hw: int,
    half_block: int,
    hbx: int,
    hby: int,
    hdx: int,
    hdy: int,
    pen: float = 0.0,
    best: float = math.inf,
) -> int:
    sad = 0
    by_d = hby + hdy
    bx_d = hbx + hdx
    for py in range(half_block):
        row_a = (hby + py) * hw + hbx
        row_b = (by_d + py) * hw + bx_d
        for px in range(half_block):
            d = np.int32(half_a[row_a + px]) - np.int32(half_b[row_b + px])
            sad += -d if d < 0 else d
        if float(sad) + pen >= best:
            return sad
    return sad


@njit(cache=True, nogil=True)
def _flow_row(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    half_a: np.ndarray,
    half_b: np.ndarray,
    w: int,
    h: int,
    ry: int,
    mags: np.ndarray,
    block_res: np.ndarray,
) -> None:
    block_size = FLOW_BLOCK
    max_search = 48
    cols = (w - 2 * FLOW_MARGIN) // block_size
    rows = (h - 2 * FLOW_MARGIN) // block_size
    start_x = (w - cols * block_size) // 2
    start_y = (h - rows * block_size) // 2
    sample_count = float((block_size >> 1) * (block_size >> 1))  # 64.0

    hw = w >> 1
    hh = h >> 1
    half_block = block_size >> 1  # 8
    half_max_r = max_search >> 1  # 24

    by = start_y + ry * block_size
    hby = by >> 1
    for rx in range(cols):
        block_idx = ry * cols + rx
        bx = start_x + rx * block_size
        hbx = bx >> 1

        zero_sad = _block_sad(frame_a, frame_b, w, block_size, bx, by, 0, 0)
        zero_mad = float(zero_sad) / sample_count
        if zero_mad < 0.25:
            mags[block_idx] = 0.0
            block_res[block_idx] = zero_mad
            continue

        mean_val = 0.0
        for py in range(0, block_size, 4):
            row_a = (by + py) * w + bx
            for px in range(0, block_size, 4):
                mean_val += float(frame_a[row_a + px])
        mean_val /= 16.0

        tex_var = 0.0
        for py in range(0, block_size, 4):
            row_a = (by + py) * w + bx
            for px in range(0, block_size, 4):
                d = float(frame_a[row_a + px]) - mean_val
                tex_var += -d if d < 0.0 else d
        if tex_var / 16.0 < 3.0:
            mags[block_idx] = 0.0
            block_res[block_idx] = zero_mad
            continue

        # Stage 1: Half-res coarse search over +-24
        h_min_dx = max(-half_max_r, -hbx)
        h_max_dx = min(half_max_r, hw - half_block - hbx)
        h_min_dy = max(-half_max_r, -hby)
        h_max_dy = min(half_max_r, hh - half_block - hby)

        best_hdx = 0
        best_hdy = 0
        best_hcost = float(_half_sad(half_a, half_b, hw, half_block, hbx, hby, 0, 0))

        for hdy in range(h_min_dy, h_max_dy + 1, 2):
            for hdx in range(h_min_dx, h_max_dx + 1, 2):
                if hdx == 0 and hdy == 0:
                    continue
                pen = float(abs(hdx) + abs(hdy)) * 2.2
                cost = float(_half_sad(half_a, half_b, hw, half_block, hbx, hby, hdx, hdy, pen, best_hcost)) + pen
                if cost < best_hcost:
                    best_hcost = cost
                    best_hdx = hdx
                    best_hdy = hdy

        # Refine half-res (+-1 step 1)
        ref_hdx = best_hdx
        ref_hdy = best_hdy
        ref_hcost = best_hcost
        r_min_dy = max(h_min_dy, best_hdy - 1)
        r_max_dy = min(h_max_dy, best_hdy + 1)
        r_min_dx = max(h_min_dx, best_hdx - 1)
        r_max_dx = min(h_max_dx, best_hdx + 1)
        for hdy in range(r_min_dy, r_max_dy + 1):
            for hdx in range(r_min_dx, r_max_dx + 1):
                pen = float(abs(hdx) + abs(hdy)) * 2.2
                cost = float(_half_sad(half_a, half_b, hw, half_block, hbx, hby, hdx, hdy, pen, ref_hcost)) + pen
                if cost < ref_hcost:
                    ref_hcost = cost
                    ref_hdx = hdx
                    ref_hdy = hdy

        # Stage 2: Full-res fine refinement
        f_min_x = max(-max_search, -bx)
        f_max_x = min(max_search, w - block_size - bx)
        f_min_y = max(-max_search, -by)
        f_max_y = min(max_search, h - block_size - by)

        fine_dx = 0
        fine_dy = 0
        fine_cost = float(zero_sad)
        fine_sad = zero_sad

        # Window around (0, 0) radius 4
        y0 = max(f_min_y, -4)
        y1 = min(f_max_y, 4)
        x0 = max(f_min_x, -4)
        x1 = min(f_max_x, 4)
        for dy in range(y0, y1 + 1):
            for dx in range(x0, x1 + 1):
                pen = float(abs(dx) + abs(dy)) * 1.1
                sad = _block_sad(frame_a, frame_b, w, block_size, bx, by, dx, dy, pen, fine_cost)
                cost = float(sad) + pen
                if cost < fine_cost:
                    fine_cost = cost
                    fine_sad = sad
                    fine_dx = dx
                    fine_dy = dy

        pred_x = ref_hdx << 1
        pred_y = ref_hdy << 1
        if abs(pred_x) > 3 or abs(pred_y) > 3:
            y0 = max(f_min_y, pred_y - 3)
            y1 = min(f_max_y, pred_y + 3)
            x0 = max(f_min_x, pred_x - 3)
            x1 = min(f_max_x, pred_x + 3)
            for dy in range(y0, y1 + 1):
                for dx in range(x0, x1 + 1):
                    pen = float(abs(dx) + abs(dy)) * 1.1
                    sad = _block_sad(frame_a, frame_b, w, block_size, bx, by, dx, dy, pen, fine_cost)
                    cost = float(sad) + pen
                    if cost < fine_cost:
                        fine_cost = cost
                        fine_sad = sad
                        fine_dx = dx
                        fine_dy = dy

        # Stage 3: Parabolic sub-pixel refinement
        sub_dx = 0.0
        if fine_dx > f_min_x and fine_dx < f_max_x:
            s_l = _block_sad(frame_a, frame_b, w, block_size, bx, by, fine_dx - 1, fine_dy)
            s_r = _block_sad(frame_a, frame_b, w, block_size, bx, by, fine_dx + 1, fine_dy)
            denom = float(s_l - 2 * fine_sad + s_r)
            if denom > 1.0:
                sub_dx = max(-0.5, min(0.5, (0.5 * float(s_l - s_r)) / denom))

        sub_dy = 0.0
        if fine_dy > f_min_y and fine_dy < f_max_y:
            s_u = _block_sad(frame_a, frame_b, w, block_size, bx, by, fine_dx, fine_dy - 1)
            s_d = _block_sad(frame_a, frame_b, w, block_size, bx, by, fine_dx, fine_dy + 1)
            denom = float(s_u - 2 * fine_sad + s_d)
            if denom > 1.0:
                sub_dy = max(-0.5, min(0.5, (0.5 * float(s_u - s_d)) / denom))

        if float(fine_sad) < float(zero_sad) * 0.92:
            fx = float(fine_dx) + sub_dx
            fy = float(fine_dy) + sub_dy
        else:
            fx = sub_dx * 0.5
            fy = sub_dy * 0.5

        mags[block_idx] = math.hypot(fx, fy)
        block_res[block_idx] = float(fine_sad) / sample_count


def estimate_flow_and_residual(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    w: int,
    h: int,
    pool: Optional[Executor] = None,
) -> tuple[float, float]:
    cols = (w - 2 * FLOW_MARGIN) // FLOW_BLOCK
    rows = (h - 2 * FLOW_MARGIN) // FLOW_BLOCK
    if cols < 2 or rows < 2:
        return 0.0, float(mean_abs_diff(frame_a, frame_b))

    half_a, _, _ = _downsample2x(frame_a, w, h)
    half_b, _, _ = _downsample2x(frame_b, w, h)
    mags = np.empty(rows * cols, dtype=np.float64)
    block_res = np.empty(rows * cols, dtype=np.float64)
    # Rows are independent and _flow_row releases the GIL, so pool threads search rows in parallel.
    run = map if pool is None else pool.map
    list(run(lambda ry: _flow_row(frame_a, frame_b, half_a, half_b, w, h, ry, mags, block_res), range(rows)))

    mags_list = mags.tolist()
    step = 0.5 * (median(mags_list) + percentile(mags_list, 0.9))
    return step, sum(block_res.tolist()) / float(rows * cols)


@njit(cache=True)
def _downsample_y_plane_numba(
    raw_frame: np.ndarray,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    bit_depth: int,
) -> np.ndarray:
    out = np.empty(dst_w * dst_h, dtype=np.uint8)
    if bit_depth > 8:
        for y in range(dst_h):
            sy = min(src_h - 1, (y * src_h) // dst_h)
            src_row = sy * src_w
            dst_row = y * dst_w
            for x in range(dst_w):
                sx = min(src_w - 1, (x * src_w) // dst_w)
                off = (src_row + sx) * 2
                val10 = np.int32(raw_frame[off]) | (np.int32(raw_frame[off + 1]) << 8)
                out[dst_row + x] = np.uint8((val10 >> 2) & 0xFF)
    else:
        for y in range(dst_h):
            sy = min(src_h - 1, (y * src_h) // dst_h)
            src_row = sy * src_w
            dst_row = y * dst_w
            for x in range(dst_w):
                sx = min(src_w - 1, (x * src_w) // dst_w)
                out[dst_row + x] = raw_frame[src_row + sx]
    return out


def downsample_y_plane(
    raw_frame: np.ndarray,
    src_w: int,
    src_h: int,
    bit_depth: int,
) -> tuple[np.ndarray, int, int]:
    dst_w = max(2, min(ANALYSIS_WIDTH, src_w) & ~1)
    dst_h = max(2, js_round((src_h * dst_w) / max(1, src_w)) & ~1)
    pixels = _downsample_y_plane_numba(raw_frame, src_w, src_h, dst_w, dst_h, bit_depth)
    return pixels, dst_w, dst_h


def _read_exact(stream, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None if len(buf) == 0 else None
        buf.extend(chunk)
    return bytes(buf)


def analyze_clip(
    file_path: str,
    options: DetectionOptions,
    overrides: DetectionOverrides,
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> AnalysisData:
    t0 = time.monotonic()
    ffmpeg = resolve_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")

    if on_progress:
        on_progress(0.02, "Reading metadata…")
    info = probe_clip(file_path)
    if cancel_event and cancel_event.is_set():
        raise CancelledError("CANCELLED")

    w = max(2, min(ANALYSIS_WIDTH, info.width) & ~1)
    h = max(2, js_round((info.height * w) / max(1, info.width)) & ~1)
    frame_bytes = w * h * 3

    diffs: list[float] = []
    steps: list[float] = []
    color_diffs: list[float] = []
    residuals: list[float] = []

    prev_gray: Optional[np.ndarray] = None
    prev_hist: Optional[np.ndarray] = None
    frame_index = 0
    estimated_total = max(1, info.frameCount or js_round(info.duration * info.fps) or 1)

    args = [
        ffmpeg,
        "-v",
        "error",
        "-noautorotate",
        "-i",
        file_path,
        "-map",
        "0:v:0",
        "-vf",
        f"scale={w}:{h}:flags=fast_bilinear,format=rgb24",
        *passthrough_fps_args(ffmpeg),
        "-f",
        "rawvideo",
        "pipe:1",
    ]

    flow_pool = ThreadPoolExecutor(max_workers=usable_cpu_count())
    proc = subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stderr_chunks: list[bytes] = []

    def drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            data = proc.stderr.read(4096)
            if not data:
                break
            stderr_chunks.append(data)

    err_thread = threading.Thread(target=drain_stderr, daemon=True)
    err_thread.start()

    last_progress_report = 0.0
    try:
        assert proc.stdout is not None
        while True:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                raise CancelledError("CANCELLED")

            raw = _read_exact(proc.stdout, frame_bytes)
            if raw is None:
                break

            rgb = np.frombuffer(raw, dtype=np.uint8)
            idx = frame_index
            frame_index += 1

            gray, hist = extract_gray_and_hsv_hist(rgb, w, h)

            if idx == 0:
                diffs.append(0.0)
                steps.append(0.0)
                color_diffs.append(0.0)
                residuals.append(0.0)
                prev_gray = gray
                prev_hist = hist
                continue

            assert prev_gray is not None and prev_hist is not None
            d = mean_abs_diff(prev_gray, gray)
            c = bhattacharyya_distance(prev_hist, hist)
            step, residual = estimate_flow_and_residual(prev_gray, gray, w, h, flow_pool)

            diffs.append(float(d))
            steps.append(float(step))
            color_diffs.append(float(c))
            residuals.append(float(residual))

            prev_gray = gray
            prev_hist = hist

            now = time.monotonic()
            if on_progress and (now - last_progress_report) >= 0.065:
                last_progress_report = now
                pct = min(0.95, 0.05 + (idx / estimated_total) * 0.9)
                on_progress(pct, f"Analyzing motion & cadence · frame {idx} / ~{estimated_total}")

        ret = proc.wait()
        err_thread.join(timeout=2)
        if cancel_event and cancel_event.is_set():
            raise CancelledError("CANCELLED")
        if ret != 0:
            err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg analysis failed (code {ret}): {err_msg or 'Unknown error'}")
    except CancelledError:
        try:
            proc.kill()
        except Exception:
            pass
        proc.wait()
        raise
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        proc.wait()
        raise
    finally:
        flow_pool.shutdown()

    if len(diffs) < 2:
        raise RuntimeError("Video contains too few frames to analyze.")

    if on_progress:
        on_progress(0.98, "Computing 4-beat cadence & retiming plan…")

    analysis_ms = int((time.monotonic() - t0) * 1000)
    result = run_detection(
        info,
        diffs,
        steps,
        color_diffs,
        residuals,
        options,
        overrides,
        analysis_ms,
    )
    if on_progress:
        on_progress(1.0, "Analysis complete")
    return result
