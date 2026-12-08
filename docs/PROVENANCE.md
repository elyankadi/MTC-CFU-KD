# Provenance of this release

## Source and freeze

- **Development repository:** private, branch `n2-publication`, commit
  `8cc10ce19a580ca1624c940eee4de0187ca53b54`.
- **Freeze:** tag `n2-freeze-v1` = commit `cea11f57fe8b0e2b56688c180c2e11d47ba309bf`, 2026-12-05 22:00:36 UTC. It
  froze 24 files: the algorithm, the runner, evaluation, N1 modules and configurations. Their SHA-256 hashes are in
  `n2/FREEZE.json`.
- **Spec commit:** the specification commit preceding the freeze is `5c0b0ab`.
- **Partitions:** the confirmatory partitions were generated and locked after the freeze, in commit `ba87ed3`, which
  changed no frozen file. Each confirmatory run records `ba87ed3` as its code commit in `run.json`.

## What was copied, and how

- **Code:** every code file is byte-identical to the development repository at the source commit, except
  `rc1/integrity.py`, and the 24 frozen files are identical to the freeze. `tools/verify_release.py` checks the frozen files, and `release_manifest.json`
  lists the SHA-256 of every copied file.
- **Code that changed after the freeze:** only the reporting scripts (`n2/conf_analysis.py`, `n2/conf_figures.py`,
  `n2/verify_*.py`) were edited after the freeze. These edits changed no rule, margin, safeguard or test.
- **Results:** per-configuration result files are copied without model checkpoints (`*.pt`). The SHA-256 of every
  saved model is recorded in each configuration's `state_sha256.json` and in the `*.json` sidecars.
- **Redacted paths:**
  - files that contained the workstation's home directory have it replaced by `<USER_HOME>`;
  - these are 63 files: `run.json` records, timing records, queue scripts, the progress log, data locks and the
    manuscript number file;
  - `release_manifest.json` (field `redacted`) records the original and released SHA-256 of each.
- **Portability change:** in `rc1/integrity.py`, which is not frozen, the absolute workstation path of
  `VALIDATED_REPO` is replaced by the repository root (overridable with `MTC_VALIDATED_REPO`). `release_manifest.json`
  (field `modified`) records the original and released SHA-256. The module only checks the environment before a run
  and does not affect any computation.
- **Not redacted:** the two frozen code files with absolute paths (`docs/DATA.md`) are released unchanged, so that the
  frozen hashes stay valid.

## Execution history of the confirmatory study

- **Workers:** three worker processes ran the 44 configurations concurrently on one GPU between
  2026-12-05 22:01 UTC and 2026-12-06 17:31 UTC (`outputs/n2c/progress_log.txt`).
- **Queue-script error:** at 16:13:39 UTC on 6 December, pass 2 of the queue script started a duplicate of seed 854
  while its first attempt was still running. The script is kept as `outputs/n2c/queue_confirm_v1_with_pass2_bug.sh`.
  - Four jobs shared the GPU for less than one minute.
  - The duplicate was stopped before any model was trained and is recorded as void
    (`INCOMPLETE_c_emnist_full_a1_s854_2026-12-06T161344Z`).
- **GPU fault and reruns:** at 16:14:25 UTC the first attempts of seeds 844 and 854 failed with a CUDA illegal memory
  access.
  - As the protocol allows, each was rerun once with identical code and seed (`outputs/n2c/rerun_and_finish.sh`).
  - Both reruns completed, and all 44 configurations were admitted.
- **Timing runs:** the exclusive-GPU timing runs followed on 6 December between 18:08 and 20:10 UTC.

## Public history

This repository starts a new git history. The development history is not published for two reasons:

- it contains material outside the scope of this release, such as internal development notes and earlier
  prototypes;
- every development commit carries a personal e-mail address.
