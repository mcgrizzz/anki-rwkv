# EX04 training restart 1 (2026-12-02, before any result was read)

- **What failed (13:49-14:20).** The first training attempt stopped in both lanes at update 1814: "Unlabelled batch user 5599, offset 32768". This is the trainer's own integrity guard. User 5599 ends with 14 unlabelled reviews.
- **Why it did not happen in EX03.** EX03 trimmed that tail automatically through its teacher-replay label check. EX04 has no teacher, so the trim never ran; the EX04 implementation missed this pre-flight step.
- **First fix attempt, undone.** `scripts/sm72_label_windows.py --trim` (the release tool for runs without a teacher) applied a different label rule (SM72's leak-free recipe). It trimmed 5 further users (6,055 more reviews) whose tails EX03 trained with labels, so it was undone. Its report is kept as `label-windows-sm72.undone.json` in each run folder.
- **Applied fix.** EX03's recorded trim exactly: user 5599, 32,782 -> 32,768 reviews (`ex04_trim.py`). Every protocol row was checked against EX03's. Training data: 67,310,673 reviews, as the design states. `ex04_prepare.py pair` still passes.
- **Restart.** Training restarted from scratch, not resumed, so that the per-update gate logs and the zero-gate pairing are clean. The failed attempts are kept in each folder's `failed-attempt-1/` (Z and lr3e-4/lam0 only), unread.
- **Unaffected.** The proofs (`checks/proofs`) and the smokes do not depend on this user.
- **Cost.** About 1.0 GPU-hour lost; the estimate grows accordingly.
