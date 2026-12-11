<p align="center">
  <img src="wordmark.png" alt="Fluidflow" width="520">
</p>

# Fluidflow

A standalone pro-tool that fixes the 4-frame cadence stutter common in AI-generated / HappyWan camera pans (where every 4th frame is a near-duplicate and the preceding frame jumps twice as far) without blurring clean motion or ghosting across scene cuts.

## Two ways to run it

* **Command-line** or just let your agent drive it directly. Similar to how ffmpeg is called. The power-user option and great for automating workflows.

* **In the browser** through the included web frontend UI with bells and whistles for the knobs/dropdowns, for end-users who prefer drag'n'drop easiness.

---

## How It Works (4-Stage Pipeline)

1. **Probe (`fluidflow/probe.py`)**
   Reads exact rational frame rate (`fpsNum`/`fpsDen`), rotation, audio codec, bitrate, 8/10/12-bit depth, and HDR color metadata via `ffprobe`.
2. **Motion & Cut Analysis (`fluidflow/analyzer.py`)**
   Decodes a 480px-wide RGB24 stream via `ffmpeg` and computes four per-frame signals using Numba-accelerated (`@njit(cache=True)`) kernels:
   - BT.709 luma Mean Absolute Difference (`diffs`)
   - 32×16 H×S HSV histogram Bhattacharyya distance (`colorDiffs`)
   - 2-level coarse-to-fine block-matching optical flow step (`steps`, `±48 px` search with parabolic sub-pixel refinement). Block rows run in parallel on a pool sized to the usable CPU count. A candidate's sum of absolute differences stops early once it can no longer beat the best so far; the winning candidate is still a full sum, so the signals stay the same.
   - Motion-compensated residual MAD (`residuals`)
3. **4-Beat "Takt" Cadence Planner (`fluidflow/detector.py`)**
   - Splits the clip at 3-signal scene cuts (`cuts`) and protects deliberate freeze segments (`>= freezeLength` identical frames).
   - Measures each shot's local 4-beat cadence profile `[p0, p1, p2, p3]` relative to a centered 4-step moving average (`base_tempo`).
   - Integrates true frame timestamps (`source_time`), aligns them to the integer frame grid, and builds a per-frame `plan`: `copy` untouched originals within `snapThreshold`, and `mix(a, b, phase)` **only** for frames that need retiming.
4. **Selective Interpolation & On-the-Fly Verification (`fluidflow/interpolator.py`, `fluidflow/renderer.py`)**
   - Streams raw `yuv420p` / `yuv420p10le` through a single decode → sliding-window cache → encode pipeline.
   - Runs interpolation **only** on active `mix` pairs. FFmpeg `minterpolate` (AOBMC + bidirectional ME + VSBMC) still picks a quantized divisor `Q ∈ [2..12]`, then asks for `fps=Q/k` so the only tick inside the pair is phase `k/Q` (the pair is swapped below the midpoint). Those pairs run in parallel, up to the usable CPU count.
   - Optional `rife-ncnn-vulkan` (release 20221029 or newer) replaces that path with one call per phase: `-m <binary dir>/rife-v4.6 -s <phase>`. RIFE stays serial. If the `rife-v4.6` folder is missing, that pair falls back to `minterpolate`.
   - The encoder is passed `-threads` equal to the usable CPU count, because `libx264`, `libx265`, and `prores_ks` would otherwise size threads from the host. Decode uses `-fps_mode passthrough` when that option exists, and `-vsync 0` on older FFmpeg.
   - Preserves 10-bit depth, color metadata tags, and audio (`passthrough`, `aac`, or `none`), and computes before→after hitch and jitter metrics on the fly without a third pass.

---

## Requirements

- **Python**: 3.10+
- **Python packages**: `numpy`, `numba`
- **System binaries**: `ffmpeg` (with `minterpolate` and `scale` filters) and `ffprobe`
- **Optional**: `rife-ncnn-vulkan` for GPU Vulkan interpolation (release 20221029 or newer, with its `rife-v4.6` model folder next to the binary)

---

## Quickstart & CLI Reference

The CLI entrypoint is `fluidflow_cli.py` at the repository root.

[Developer & Agent Onboarding Guide](docs/development.md)

[Additional Documentation](https://deepwiki.com/slpstream/fluidflow)

### For Agents

```text
Read docs/development.md and follow it before changing this repository. Preserve the optical-flow implementation, the rounding and pipe-safety rules, and the JSON field names. After an engine or CLI change, run:

python3 fluidflow_cli.py capabilities
python3 tests/test_cli.py
python3 tests/test_web_api.py
```

### One-Shot Flow (`flow`)

Analyze and render a clip in one command:

```bash
python3 fluidflow_cli.py flow /path/to/clip.mp4
```

Options:
- `--suffix _flow` — Output filename suffix (default: `_flow`; automatically avoids collisions with `_2`, `_3`, ...)
- `--output-dir DIR` — Output directory (defaults to the input file's directory)
- `--codec auto|h264|hevc|prores` — Output video codec (`prores` writes `.mov` using `prores_ks`)
- `--quality auto|high|balanced|lossless-like` — Bitrate/CRF quality preset
- `--engine auto|ffmpeg-mci|rife` — Interpolation engine (`auto` uses `rife-ncnn-vulkan` if found, else `ffmpeg-mci`; a found binary without `rife-v4.6` beside it still falls back per pair)
- `--audio passthrough|aac|none` — Audio handling
- `--no-10bit` — Disable 10-bit `yuv420p10le` preservation
- `--rife-path PATH` — Custom path to `rife-ncnn-vulkan`
- `--options-json JSON` — Override detection options (e.g. `'{"taktCleanThreshold": 0.2}'`)
- `--json` — Print full `analysis` + `verification` JSON to stdout instead of the human-readable summary

### Individual Pipeline Subcommands

- **Check capabilities & encoders**:
  ```bash
  python3 fluidflow_cli.py capabilities [--rife-path PATH]
  ```
- **Analyze a clip** (writes `AnalysisData` JSON):
  ```bash
  python3 fluidflow_cli.py analyze /path/to/clip.mp4 \
    [--options-json STR | --options-file PATH] \
    [--overrides-json STR | --overrides-file PATH] \
    [--out analysis.json] [--status-file status.json] [--progress-jsonl]
  ```
- **Recompute retiming plan** (instant re-planning without re-decoding video):
  ```bash
  python3 fluidflow_cli.py recompute --analysis analysis.json \
    [--options-json STR | --options-file PATH] \
    [--overrides-json STR | --overrides-file PATH] \
    [--out updated.json]
  ```
- **Render from an analysis file**:
  ```bash
  python3 fluidflow_cli.py render --analysis analysis.json \
    [--export-json STR | --export-file PATH] \
    [--out verification.json] [--status-file status.json] [--progress-jsonl]
  ```

### Environment Variables

You can override binary discovery with:
- `FLUIDFLOW_FFMPEG` — Path to `ffmpeg`
- `FLUIDFLOW_FFPROBE` — Path to `ffprobe`
- `FLUIDFLOW_RIFE` — Path to `rife-ncnn-vulkan`

### Flags the engine passes

These are not CLI options. Fluidflow adds them when it starts FFmpeg or RIFE. The usable CPU count is `os.process_cpu_count()` on Python 3.13+ (otherwise `os.cpu_count()`), capped by any cgroup v2 `cpu.max` quota on the process's cgroup path. With no quota, the count is unchanged.

- **Decode** — `-fps_mode passthrough` if `ffmpeg -h long` lists `-fps_mode`, otherwise `-vsync 0`. A hardcoded `-fps_mode` fails on FFmpeg 4.4; a hardcoded `-vsync` fails on FFmpeg 9.
- **Encode** — `-threads <usable CPUs>` for `libx264`, `libx265`, and `prores_ks`.
- **minterpolate** — one process per phase, `fps=Q/k`, so the only tick is phase `k/Q`. Pairs run in parallel up to the usable CPU count.
- **rife-ncnn-vulkan** — one process per phase: `-m <binary dir>/rife-v4.6 -0 <frame A> -1 <frame B> -s <phase> -o <out>`. Calls stay serial. Without the model folder, that pair uses `minterpolate` instead.

---

## Default Detection Options

| Option | Default | Purpose |
| --- | --- | --- |
| `exactDupThreshold` | `0.5` | Luma MAD ceiling for exact-duplicate / freeze detection |
| `cutThreshold` | `50.0` | Hard luma MAD scene-cut threshold |
| `colorCutThreshold` | `0.25` | HSV Bhattacharyya color-cut threshold |
| `colorCutJump` | `2.5` | Relative multiplier over `±4` neighbor median |
| `residualCutThreshold` | `20.0` | Motion-compensated residual cut threshold |
| `residualCutJump` | `4.0` | Relative multiplier over `±4` neighbor median |
| `taktWindow` | `8` | Local 4-beat Takt window half-width (`±8` frames) |
| `taktCleanThreshold` | `0.25` | Max deviation from `1.0` before a cadence is treated as choppy |
| `snapThreshold` | `0.25` | Grid-snap distance in frames (closer frames are copied untouched) |
| `freezeLength` | `3` | Minimum consecutive identical frames protected as a freeze |
| `protectFreezes` | `true` | Keep intentional freeze segments untouched |

---

## Web UI (Local & LAN)

The PHP + vanilla JS/CSS web frontend lives in `web/` and requires no Node.js or build step.

### Run Locally (`php -S`)

```bash
./run_local.sh
# or custom host/port:
HOST=0.0.0.0 PORT=8080 ./run_local.sh
```

Then open `http://127.0.0.1:8080` in your browser. `run_local.sh` sets `PHP_CLI_SERVER_WORKERS=4` so concurrent `<video>` Range streams and API polling run fluidly.

### Features
- **Drag-and-drop & file-picker chunked uploads** (768 KB chunks into `data/uploads/`, works over LAN without raising Nginx/PHP body limits)
- **Optional server file/folder browser** (`Browse Local`, configurable via `web/config.php` / `web/config.local.php`)
- **Synchronized Before / After / Split comparison player** with draggable divider, frame stepping (`←` / `→`), play/pause (`Space`), and marker jumping (`[` / `]`)
- **Interactive high-DPI motion & cadence timeline** showing per-frame step sizes, hitches, scene cuts, and retimed frames
- **Adjust & Scenes drawers** for live `recompute` of detection thresholds and toggling individual shots or retimed frames
- **Batch Queue** (`Flow All`) and **Export Settings** modal persisted in `localStorage`

### LAN Deployment (Nginx + PHP-FPM)

See `deploy/nginx-fluidflow.conf` for a ready-to-use Nginx server block:
- Point `root` at `/path/to/fluidflow/web`.
- Ensure the PHP-FPM user (e.g. `www-data`) has write permission to `data/`.
- Optionally create `web/config.local.php` to customize settings or disable local filesystem browsing on a shared LAN:
  ```php
  <?php
  return ['allow_local_browse' => false];
  ```

---

## Optional: Verification & Tests

Run the command-line end-to-end suite:

```bash
python3 tests/test_cli.py
```

Run the web API, chunked upload, background worker, and Range streaming suite:

```bash
python3 tests/test_web_api.py
```

---

Free and open source. Fork it, share it, make it part of another tool. Licensed under the [MIT License](LICENSE).


