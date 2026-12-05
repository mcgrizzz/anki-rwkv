# EX10 stage 0b: SM187 itself (written before scoring)

**Why.** Stage 0 used EX01's dumps of the **release Big SM91s2**, not SM187; the stage-0 notes said so only in passing. Stage 0b scores SM187, the base of both proposals, and SM188, the app's Big instant model, on the same developmental users.

## Masters
- Both are rebuilt from the next-family packages (`ex10_rebuild_big.py`; `rebuild-sm187.json`, `rebuild-sm188.json`).
- The release package proves the layout: its master.pth is the package tensors in package order, bit for bit.
- Package sha256 is checked against the manifest. The file sha256 cannot match the pin (torch serialization id).

## Scoring
- Users: the 765 Big decisive users. These are EX01's held-out set; developmental, examined in SM187/SM188/EX01/EX06/EX07.
- REF `w8+s8hx8`, show-time inputs with session inputs, deleted cards neighbour, scorer tree `scorer-05c20ad5` (SM187's scorer plus EX01's opt-in dumps).
- Dumps: the EX01 benchmark curve dump and the all-scope dump.
- GPU 0 runs SM187, GPU 1 runs SM188. No training; the reserved S/C cohorts and the final test are untouched.

## G0 (fixed now)
- Per-user benchmark LogLoss vs SM187's / SM188's committed decisive rows: mean |d| ≤ 5e-6 and max |d| ≤ 5e-5, with equal benchmark sizes.
- The instant head decides for SM188, whose curve head is untrained.
- If G0 fails, nothing downstream is read.

## Uses
1. **Stage 0 rerun on SM187.** Same script and rule (`ex10_wp.py`), on SM187's curve dump.
2. **Instant error analysis on SM187 and SM188** (plan in `plan-instant-diag.md`, written before reading the dumps).
