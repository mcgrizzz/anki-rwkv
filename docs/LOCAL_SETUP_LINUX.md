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
| `R01_EXTRA_CLAIMS=gpu1` | `scripts/r01_claim.py` (used by `scripts/r01_queue.py`) | Adds a queue claim per extra GPU, so each GPU queues on its own (pin the job with `CUDA_VISIBLE_DEVICES` and claim `gpu` for GPU 0, `gpu1` for GPU 1). Quiet windows and `--timing` still only look at `gpu`. Unset, the claim names are unchanged. |

## Unchanged

- `scripts/r01_queue.py` already has POSIX fallbacks: it polls the coordination directory (at most every 15 s) instead of Windows change notifications, checks liveness with `psutil`/`os.kill`, and skips the Windows job object (a dead wrapper does not kill its child on Linux).

## Checks run on eregion (2026-12-01, RTX PRO 6000 Blackwell Max-Q, driver 615.78.08, CUDA 13.4 headers)

- `scripts/check.py`: passed.
- `scripts/check_gpu.py` (the `-Check` path of `run_gpu_trial.ps1`): passed (synthetic CUDA training, resume).
- `check_gpu_row_tiles.py --exact` and `check_gpu_exact_group_norm.py` need real R01 windows: pending until the dataset is present.

## Evaluation on this machine (reproduction gate, 2026-12-01)

- Dataset: original `open-spaced-repetition/anki-revlogs-10k` at `75299740cff05894ef42d7ad990666691efdd2da` (the revision in `artifacts/accuracy/tiers.json`, which every SM scorer reads; the `-id` variant is not used for scoring). All 29,937 files, sizes and 29,934 Parquet SHA-256 hashes match the Hub; 10,000 users, 727,738,650 reviews, `cards` missing for 66 users. `data/anki-revlogs-10k-original-20261011` is a symlink to it.
- `scripts/local_rebuild_eval.py run-json` writes a minimal `artifacts/full-run/run-8k-20261013/run.json` (not committed) from the committed tiers.json user lists and Parquet footer counts: every tier's train/eval review total matches tiers.json exactly, and the 732 pool equals `eval-users-732.json`. `labels` builds the label DB with the scorer tree's own `rwkv/find_equalize_test_reviews.py` (CPU only).
- Scorer tree: branch `local-scorer-b081a802` = b081a802 (the commit that scored SM118's 732-set rows) + opt-in `RWKV_MAIN_CHECKOUT` / `RWKV_SPLIT_JSON` path overrides (paths only).
- Result: the release Small two-head model (SM118, `master.pth` sha256 b4fe1175...) on 8 users of the 732 set (one per history-length decile 1-8), `w8+s8@e2s-query`, matches the recorded rows on branch `sm118`: identical label counts and benchmark sizes, losses within 4.1e-7, benchmark metrics and AUC within 1e-6 (the rows' rounding unit). PASS under the AGENT.md tolerance. Evidence: `artifacts/ex/repro/` (`repro-compare.json`, `repro-rows.jsonl`, `users-repro-8.json`, `repro-score.log`). `scripts/local_compare_rows.py` does the comparison.
- Wall time: 27 s for the 8 users on one RTX PRO 6000 Blackwell Max-Q (GPU 0), including a cold kernel compile; per-user model time is about 1.1-1.8x the recorded RTX 5080 times (no host tuning, 250 W card), apart from the first user's compile.
