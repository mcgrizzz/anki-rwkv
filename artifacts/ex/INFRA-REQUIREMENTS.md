# Recurring infrastructure requirements (from EX01-EX04), for an eventual general training / queueing system

This is a record, not a plan of work: framework development stays out of the experiments' critical path. Each item names the workaround the experiments used.

## Scheduling and execution

1. **Dependency DAG with integrity gates.**
   - Need: steps (export → verify → proofs → training lanes → report → selection → screen → conditional confirmation) run in order, and stop dependent steps on a failed check.
   - Workaround: bash pipelines with `until` loops on marker files (`.gpu0-free`, `.gatedump-applied`) and `grep` on summary JSON.
2. **GPU policy as configuration.**
   - Need: allowed devices (0, 1), excluded devices (2: llama-swap; 3: owner), and "do not take over a busy GPU".
   - Workaround: `env.sh` `gpu_free` plus `r01_queue.py` claims per GPU.
3. **No nested tickets.**
   - Need: a job holding a GPU claim must be able to run sub-steps without registering new tickets.
   - What happened: EX03 ticket 000087's trainer smoke failed inside an outer ticket and was re-run separately.
4. **Accounting.**
   - Need: GPU-hours per experiment and per step.
   - Workaround: reconstructed from `artifacts/coordination/queue/history.jsonl`. It should be a first-class report.
5. **Resumable runs.**
   - Need: resume from snapshots, already present in `expertium_decay.py`.
   - Workaround: the scratch resume copies used for reproducibility tests (EX03 §7.3) had to be assembled by hand, by rewriting `protocol.json` / `latest.json`. A "replay from snapshot N into a scratch folder" command is needed.

## Provenance and code state

6. **Run-tree immutability during runs.**
   - What happened: a scorer-only commit landed while EX03 round 1 trained. `implementation_sha256` showed the training code was unchanged.
   - Need: lock the run tree, or record per-run diffs automatically.
7. **Opt-in flags proliferate as environment variables.**
   - Examples: `EX03_GATES`, `EX03_GATE_DUMP`, `EX04_LOSS`, `EX02_RESET`, `EX02_RANK_DIR`, `EX01_DUMP_CURVE`, `HELDOUT_USERS_FILE_ONLY`, `RWKV_HOST_TUNING`, …
   - Need: a typed experiment configuration, recorded in every result file, with "all unset = release" checked once per tree.
8. **Trainer extension points.**
   - Currently handled by in-process monkeypatching of `CatchUp.optimizer` / `CatchUp.loss`. That includes a re-entrancy depth guard, because `CatchUp.loss` re-enters under the state-carry context.
   - Need first-class hooks for: a custom loss, a parameter subset or freezing, an eval-mode (dropout-off) forward, extra regularisers, and per-update side logs.
9. **Identity-proof harness as a library.**
   - Every EX needed the same pattern: flag off = stock (training path bitwise; scorer rows), zero-init = release, gradients non-zero per layer step.
   - Workaround: rebuilt per experiment (`ex03_updates.py` → `ex04_updates.py`).

## State, inputs and evaluation

10. **Carried-state contexts as explicit objects.**
    - `StateCarry.attach` resets only on a user change. Re-running a window, or switching mode, silently reuses state. This caused the withdrawn EX03 diagnostic (v1) and two probe errors.
    - Need: an API that creates independent contexts and asserts once-per-window chronological advance.
11. **Random id/day code draws differ between training and scoring.**
    - Per-window seeds with `batched_id_encodings` in training; `2025 + user` in the scorer.
    - Need: a recorded draw policy, plus a way to score under alternative draws (`--seed-offset` exists in the scorer only).
12. **Cohort registry.**
    - Need: which user sets exist, which experiments examined them (screen, selection, confirmation, release decisions), and enforcement of sealed sets (the 500 final-test users).
    - Workaround: written into each design by hand.
13. **Label DBs for arbitrary user lists.**
    - Need: scoring users outside the scorer pools.
    - Workaround: a separate validation label DB plus `HELDOUT_USERS_FILE_ONLY`.
14. **Per-review side outputs.**
    - Needed for: curve inputs (EX01), ranks (EX02), gate values (EX03), predictions.
    - Each was an ad-hoc dump. Need: a common per-review output schema keyed by `review_th`, with a guarantee (tested) that side outputs never change predictions (EX03 check 2 had to prove it after the fact).
15. **Teacher-target caches.**
    - Need: export and verify KD replay caches for arbitrary user sets and precisions, with provenance (teacher hash, residual-inclusive definition).
    - Workaround: done manually in EX03 A2/A3.

## Artifacts

16. **Artifacts are git-ignored.**
    - Every commit needs `git add -f`; one EX02 commit silently failed without it.
    - Need: an artifact store, or an explicit allow-list, that separates committed small results from server-only arrays and checkpoints.

## Training-data preparation (lesson from EX04 restart 1)

17. **Training-data preparation must be independent of teacher-target generation.**
    - In EX03 the unlabelled-tail trim happened only as a side effect of the teacher-replay label check.
    - EX04 has no teacher, so its first attempt reached an empty-supervision window (user 5599, update 1814) after 31 minutes on two GPUs.
18. **Audit every optimizer window before GPU launch, using the active objective's exact supervision mask.**
    - The mask must be the active objective's own: for example, labelled query rows for a binary instant loss, or labelled curve rows for a curve loss.
    - Run the audit over the same window/lane layout the trainer will use.
19. **Detect empty-supervision windows and record deterministic trims before training.**
    - The trim (user, from, to, dropped reviews, rule used) goes into the run's protocol and decay record.
    - It must never be discovered late in a run.
20. **Recipe-specific label rules stay explicit.**
    - A generic trimming tool must not silently substitute another recipe's rule.
    - `scripts/sm72_label_windows.py` applies SM72's leak-free rule. Under EX04's show-time recipe it would have trimmed 5 further users whose tails carry labels.
    - Each trim tool should take the rule as an explicit, recorded parameter and refuse a recipe it was not written for.

## Cohorts (lesson from the EX05 cohort audit)

21. **Freshness is per model, so the registry needs each model's training users.**
    - The same user can be untouched for one model and a training user of another. Users with id < 5000 in the split's train set are unseen by Big but are training users of Small and Tiny.
    - The EX05 audit had to piece the needed facts together from several sources:
      - the split `run.json`;
      - the pool rules in `scripts/eval_pools.py`;
      - each release manifest's `train_users_from`;
      - every EX user list;
      - the prose in `docs/decisions/DECISIONS-full.md`.
    - Need: a registry entry per model (training users, teacher-target runs on which users) and per examination (cohort, experiment, what was looked at: screen, selection, confirmation, release decision). The query "eligible untouched users for model M" should be answerable by one call.
    - Undocumented upstream subsets cannot be excluded today, so every design must state that limitation.
22. **Draw cohorts from ids and counts only, and commit them with the design.**
    - EX05 drew its selection and confirmation cohorts before any result existed, recorded the rule, seed and sha256, and reserved the remaining eligible users.
    - The registry should record reserved users, so later experiments do not consume them unknowingly.

## Harness and artifact size (lessons from EX05 phase D)

23. **Check harnesses need their own failing and passing fixtures.**
    - EX05's first run stopped because the check script crashed before comparing anything: a metadata key matched its own filter. The guard held (no result read, no report), but a full pipeline cycle was lost.
    - Need: every integrity check ships with a synthetic pass case and a synthetic fail case, run before the pipeline launches (part of the proof-harness library, item 9).
24. **The size guard conflicts with committed per-user aggregates.**
    - The pre-commit guard refuses files above its size limit. EX05's per-user rows (about 8 MB per model × curve) are aggregates, not per-review arrays, but cannot be committed. They stay server-only with sha256 recorded.
    - Need: the artifact store of item 16, with retention and checksums, so reviewers can fetch the rows behind a committed report.

## Reference implementations (lesson from EX07)

25. **Correctness references should run at higher precision than the thing they check, with tie handling defined up front.**
    - EX07's exact-inverse reference ran in f32. It disagreed with the deployed search at an exact f32 tie, and the explanation rule needed a documented amendment (A1) before the accuracy run.
    - Need: reference inverses and evaluations in f64 by default; equality rules that state how exact ties at rounding boundaries are counted.

## Fork worktrees (lesson from the Big cache cleanup)

26. **A fork worktree needs a setup script, not hand steps.**
    - A new `git worktree` of the fork has empty `ftl/core-repo` and `ftl/qt-repo` submodules, so `anki_i18n`'s build script panics (`gather.rs:78`, file not found). Copying the populated submodules from the main checkout works (same commits), but the copied `.git` gitfiles point to a path that does not exist from the worktree and break `git status` until removed.
    - A relative `CARGO_TARGET_DIR` resolves after the script's `cd`, so the first build went into a stray directory inside the worktree.
    - `pkill -f <pattern>` run over ssh matched the ssh session's own command line and killed it, leaving the stray build running.
    - Need: one script that creates the worktree, fills the submodules without a download (or `git submodule update --init` from a local mirror), sets an absolute per-worktree target dir seeded from the main target, and stops jobs by recorded PID only.

## Session-input models and upstream checkpoints (lessons from EX08 setup)

27. **Session-input models need a second dataset export, and nothing says so until a worker crashes.**
    - Every session-input model (SM179 and later: the next family's Small, Tiny and Big) reads `review_time` from the show-time export `anki-revlogs-10k-id` (pinned revision `93a7e824…`) through `SM179_TIME_DATA`, next to the answer-time training export. Our server had only the answer-time export; the first trainer worker failed on a missing column, and pointing the main data path at the show-time export instead fails another assertion (`add_queries`: `review_time not found`).
    - The two exports also store rows in different orders; positional comparisons are wrong (they align by the parquet row index).
    - Need: the data manifest (item 1) lists both exports with revisions, and a preflight that loads one user through `get_rwkv_data` in the run's input mode before any ticket.
28. **Upstream checkpoints cannot be verified by file hash once rebuilt.**
    - SM195 th-ctl's `master.pth` exists only in the upstream owner's workspace. Rebuilding it from the fork package's `weights.f32.bin` gives the same 420 tensors and the same byte size, but a different sha256: `torch.save` writes a per-file `serialization_id` that includes `std::hash` of the record names, which differs between platforms.
    - Need: a tensor-level checksum (sha256 of each tensor's bytes, in state-dict order) recorded next to every pinned checkpoint, so a rebuilt or re-saved file can be checked exactly.
29. **Cross-platform scorer rows differ by up to about 1e-5 per user on the curve head.**
    - With identical tensors and inputs, this GPU reproduces upstream's committed rows to a mean of about 1e-6 but up to 1.4e-5 on one user's curve at REF (the release SM118, from its original file, shows the same pattern at up to 4e-6). Tolerances calibrated on one machine (SM195's 3e-6 per user) are too tight across machines.
    - Need: reproduction gates stated as a mean and a maximum over a seeded user sample, with a known-checkpoint platform reference scored alongside.
30. **Launcher pitfalls seen twice in one session.**
    - `cd DIR && nohup CMD &` backgrounds the whole list, `cd` included, so the next command runs in the old directory.
    - The queue accepts the `gpu1` claim only when `R01_EXTRA_CLAIMS=gpu1` is exported in the launcher's own environment; `env.sh` sourced inside the ticket is too late. A lane failed at registration while the other lane was already training.
    - Need: a launcher template that sources the environment first, uses absolute paths, and checks every claim with a dry registration before the first ticket.

## The shipped format of a model (lesson from EX08's fork parity)

31. **"Shipped format" is defined in two places that disagree on the weights.**
    - The research scorer's shipped-format labels for Small and Big (F6 = `w8+lr2.16.4q6x8`) use int8 per-channel weights. The fork app loads `sm195th/weights.f32.bin` (`qt/aqt/rwkv_model.py`, the `RWKV_NEXT_*` map) and keeps float32 weights; quantised (packed) linears exist only in test builds. The low-rank int6 state is the same in both.
    - So a "deployment codec" check run through the scorer's F6 label tests int8 weights that the app does not use.
    - Need: one machine-readable record per model of what the app runs (weight file and precision, state policy as resolved by `precision.rs`), read by both the scorer's labels and the fork's tests, with a test that fails when they diverge.
    - Also seen: a per-call replay dump that includes the five recurrent states is about 90 KB per row (2.3 GB for a 25k-review user). Identity harnesses should hash per-row outputs instead of storing them.
