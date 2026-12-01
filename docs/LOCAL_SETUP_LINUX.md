# Linux setup (local-setup branch)

Changes needed to run this repository on a Linux GPU server. Every change is opt-in: with none of the variables below set, behaviour is unchanged from `main`.

## Environment

- `uv sync --locked --extra nvrtc` (Python 3.12, PyTorch 2.9.1+cu128, CuPy 14.2). Do not use `just setup` / `just check` afterwards: they run `uv sync --locked` / `uv run --locked` without the `nvrtc` extra and uninstall CuPy. Call `.venv/bin/python scripts/check.py` directly.
- `CUDA_HOME=/opt/cuda` (or `CUDA_PATH`): the NVRTC kernels take their CCCL headers (`nv/target`) from there, as on Windows. No code change.
- `CUDA_VISIBLE_DEVICES=<gpu>`: one job per GPU; the repository's code assumes a single device.

## Opt-in code changes

| Variable | File | Effect |
|---|---|---|
| `RWKV_HOST_TUNING=skip` | `scripts/gpu_r01_training.py` | Skips the Windows-only host placement (F36/F71 core pinning through `GetSystemCpuSetInformation`) and process QoS (F86 EcoQoS/priority classes). Scheduling only: arithmetic and order are unchanged. The run report records `host_tuning_skipped`. Unset, the code path is identical to `main`. Throughput is therefore not comparable with Windows numbers that used these placements. |

## Unchanged

- `scripts/r01_queue.py` already has POSIX fallbacks: it polls the coordination directory (at most every 15 s) instead of Windows change notifications, checks liveness with `psutil`/`os.kill`, and skips the Windows job object (a dead wrapper does not kill its child on Linux).

## Checks run on eregion (2026-12-01, RTX PRO 6000 Blackwell Max-Q, driver 615.78.08, CUDA 13.4 headers)

- `scripts/check.py`: passed.
- `scripts/check_gpu.py` (the `-Check` path of `run_gpu_trial.ps1`): passed (synthetic CUDA training, resume).
- `check_gpu_row_tiles.py --exact` and `check_gpu_exact_group_norm.py` need real R01 windows: pending until the dataset is present.
