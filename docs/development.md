# Fluidflow — Developer & Agent Onboarding Guide

This document is for future coding agents and maintainers resuming work on this project. It summarizes the workspace layout, architecture, engine invariants, and the web frontend.

---

## 1. Workspace Layout

```text
fluidflow/
├── fluidflow/
│   ├── __init__.py       # Package exports
│   ├── types.py          # Dataclasses + camelCase JSON serialization + js_round()
│   ├── binaries.py       # ffmpeg/ffprobe/rife discovery, -fps_mode / -vsync probe, usable_cpu_count()
│   ├── probe.py          # ffprobe ClipInfo + ColorMetadata extraction
│   ├── analyzer.py       # Numba-accelerated optical flow, MAD, HSV hist, analyze_clip()
│   ├── detector.py       # 3-signal cut detection, freeze protection, Takt planner, verification
│   ├── interpolator.py   # Single-pass rawvideo pipe + selective minterpolate / RIFE
│   └── renderer.py       # Output path builder + render_clip() orchestration
├── fluidflow_cli.py        # CLI & PHP bridge (capabilities, analyze, recompute, render, flow)
├── tests/
│   ├── test_cli.py       # End-to-end CLI test on a synthetic clip
│   └── test_web_api.py   # Web API and Range streaming test
├── web/                  # PHP + vanilla JS/CSS web UI
├── deploy/               # LAN Nginx + PHP-FPM config
├── run_local.sh          # Local php -S launcher
├── README.md             # User documentation
└── docs/
    └── development.md    # This file
```

---

## 2. Environment & Constraints

- **OS / Runtime**: Ubuntu Linux (`python3` 3.10.12, `php` 8.1.2, `ffprobe`). FFmpeg **4.4.2 through 9.x**, with `minterpolate` and `scale`. This machine is 4.4.2. FFmpeg 5.1 added `-fps_mode`; 9.0 removed `-vsync`.
- **Frame-rate flag**: `passthrough_fps_args()` in `binaries.py` probes `ffmpeg -h long`. Analysis (`analyzer.py`) and the render decoder (`interpolator.py`) pass `-fps_mode passthrough` when that option is present, and `-vsync 0` otherwise. The parallel MCI render and the row-wise flow search run on every version that probe accepts.
- **Usable CPUs**: `usable_cpu_count()` in `binaries.py` takes `os.process_cpu_count()` on Python 3.13+ and `os.cpu_count()` otherwise, then caps that count by every cgroup v2 `cpu.max` on the process's cgroup path (parents included). No quota leaves the count unchanged. The analysis row pool, the `minterpolate` pair pool, and the encoder `-threads` value all use it. RIFE stays one worker.
- **Python libraries available**: `numpy` 2.2.6, `cv2` 5.0.0, `scipy` 1.15.3, `PIL` 11.3.0, `numba` 0.62.1 (`torch` is not installed).
- **Optical flow choice**: Keep the Numba-accelerated 2-level block-matching optical flow in `fluidflow/analyzer.py` (do not replace with OpenCV dense flow), as all Fluidflow thresholds were tuned against it. Analysis maps block rows across a per-call thread pool sized by `usable_cpu_count()`; the kernel is `@njit(cache=True, nogil=True)`. `_block_sad` and `_half_sad` return early once `sad + penalty` can no longer beat the best cost. The winner's SAD is still a full sum, so flow results stay the same. Render's verification flow calls `estimate_flow_and_residual` with no pool, so those rows stay serial.

---

## 3. Engine invariants

Do not break these when editing the Python engine:

1. **Half-up rounding (`js_round`)**: Python's `round()` uses round-half-to-even. `js_round()` rounds half toward `+∞` (`int(math.floor(x + 0.5))`). Always use `js_round()` from `fluidflow/types.py` for dimensions, `search_param`, `pick_quantized_divisor`, and bitrate calculations.
2. **Exact percentile indexing**: `detector.py`'s `percentile(values, p)` uses `sorted[min(n - 1, max(0, int(math.floor((n - 1) * p))))]`. Do **not** swap in `np.percentile`, which interpolates.
3. **Numba uint8 subtraction**: Frame buffers are `uint8`. Inside `@njit(cache=True)` functions in `analyzer.py`, always cast pixel values to `np.int32` before subtracting (`np.int32(a) - np.int32(b)`) to prevent unsigned underflow.
4. **Subprocess pipe safety**:
   - Drain `ffmpeg` `stderr` on background daemon threads whenever reading/writing `stdout`/`stdin`.
   - At the end of `render_with_ffmpeg_engine` in `interpolator.py`, close `encoder.stdin`, close `decoder.stdout`, and `terminate()` `decoder` if trailing source frames were not needed by `plan`—otherwise `decoder.wait()` can deadlock on an unread pipe.
5. **Atomic status updates & cancellation**:
   - `fluidflow_cli.py` writes `--status-file` atomically via `<path>.tmp.<pid>` + `os.replace()`.
   - `SIGTERM` / `SIGINT` handlers set `cancel_event`, which kills child `ffmpeg` processes and triggers partial output file cleanup in `renderer.py`.
6. **JSON schema compatibility**: `types.py` serializes with camelCase keys (`AnalysisData`, `ClipInfo`, `ShotInfo`, `FramePlanEntry`, `MixMarker`, `PostRenderVerification`, `EngineCapabilities`) so the PHP/JS frontend can consume CLI JSON directly.
7. **FFmpeg frame-rate flag**: Decode through `passthrough_fps_args()`. A hardcoded `-fps_mode` fails on 4.4.2; a hardcoded `-vsync` fails on 9.0 and later. Keep the MCI thread pool and the analysis row pool on for every version the probe accepts.
8. **Worker and thread caps**: Size the analysis row pool, the `minterpolate` pair pool, and the encoder `-threads` argument with `usable_cpu_count()`, not `os.cpu_count()`. `libx264`, `libx265`, and `prores_ks` otherwise take the host core count and oversubscribe a cgroup quota. Keep RIFE serial: concurrent GPU runs are untested.
9. **RIFE timestep**: Call `rife-ncnn-vulkan` once per phase with `-m <binary dir>/rife-v4.6 -s <phase>`. The binary defaults to `rife-v2.3`, which rejects every timestep except 0.5, and sequence mode (`-n`) writes time `2k/(q+1)` rather than `k/q`. It also exits 0 and writes a black frame when the model folder is missing, so check that the folder exists and fall back to `minterpolate` when it does not.
10. **SAD early exit**: A candidate may return a partial sum only after `sad + penalty` can no longer win. Do not store that partial sum as the winning cost.

---

## 4. Verification Commands

Run these after any engine or CLI change:

```bash
python3 fluidflow_cli.py capabilities
python3 tests/test_cli.py
python3 tests/test_web_api.py
```

Expected: `capabilities` returns valid JSON; `test_cli.py` exits `0` with hitches detected on the synthetic clip and `hitchesAfter == 0` after render; `test_web_api.py` exits `0` confirming PHP lint, JS syntax check, chunked upload, background analysis/render, synchronous recompute, HTTP 206 Range streaming, local browse/import, and cleanup.

---

## 5. Web UI

The web UI has **no build step and no Node runtime**:

- **Worker**: `fluidflow_worker.py` (background `analyze`/`render` with atomic `<jobId>.status.json` progress and `SIGTERM` cancellation).
- **PHP Backend**: `web/config.php`, `web/lib/jobs.php`, `web/api.php` (chunked uploads, local browse/import, background worker spawn, sync `recompute`, `cancel`, `remove`), and `web/media.php` (HTTP `Range` `206 Partial Content` streaming + `download=1`).
- **Frontend**: `web/index.php`, `web/style.css`, `web/app.js` (MasterGrade dark UI: olive surfaces, lime `#caf300` / `#d4ff00` actions, Rajdhani display type, Atkinson body, bundled in `web/fonts/`; queue sidebar, Before/After/Split player, high-DPI canvas timeline, Adjust & Scenes/Markers drawers, `<dialog>` Export & Local Browser modals).
- **Deployment**: `run_local.sh` (`PHP_CLI_SERVER_WORKERS=4 php -S ... -t web`) and `deploy/nginx-fluidflow.conf`.

---

[DeepWiki Documentation](https://deepwiki.com/slpstream/fluidflow)


