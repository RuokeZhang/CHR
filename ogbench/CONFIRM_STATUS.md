# Fresh-seed confirmation log

Times use America/Los_Angeles. The isolated directory on Tillicum is `/gpfs/projects/stf/cutecat/chr/ogbench/confirm-v1`. Retain job IDs under `receipts/` and never replace a pending ID without checking Slurm accounting.

## Verification commands

Run from the isolated directory with the pinned upstream checkout, support packages and data linked. The first two commands require no validation files. The raw check uses the four validation archives. The dry launcher uses no-op model execution.

```bash
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
export PATH=/gpfs/projects/stf/cutecat/cooking/env/bin:$PATH
python3 -B -m unittest -v test_confirm_report
bash test_gcivl_goals.sh
bash test_gcivl_goals.sh --raw
bash test_matched_goals.sh
```

For local statistical and dispatch tests from the repository root use `cd ogbench && uv run --no-project --with scipy python3 -B -m unittest -v test_confirm_report`. For each tier in order, run `python3 -B confirm_submit.py --tier 1 --stage smoke` and after smoke completion `python3 -B confirm_submit.py --tier 1 --stage full`, replacing 1 with the tier number. Run `python3 -B confirm_report.py --tier 1` only on tier completion, likewise for tiers 2 through 4.

## Events

- 2026-12-08T13:22-08:00 Phase 0. Disabled the local search recovery process. No control socket during maintenance. No login attempted. The remote STOP and accounting reconciliation await the account holder's socket.
- 2026-12-08T13:27-08:00 Offline preparation. Both patched learners passed synthetic routing checks against the pinned source for four observation widths, batches and individual evaluation inputs.
- 2026-12-08T13:29-08:00 Offline preparation. Three synthetic tests passed, including incomplete-tier refusal, interval and Holm checks, mock dispatch and duplicate protection. No Slurm jobs or fresh evaluations used.
- 2026-12-08T18:47-08:00 No authenticated socket. Saved offline preparation on a separate Git branch pending Phase 0 reconciliation. No submission or fresh-seed results.
- 2026-12-08T18:53:42-08:00 Phase 0 complete. Search STOP verified. Archived jobs 593045 and 593049 in main 15e9883.
- 2026-12-08T18:53:42-08:00 Phase 1 complete. GitHub main 1875f7b verified before any submission. Budget use USD 104.01 of 250.00 before launch.
- 2026-12-08T18:53:42-08:00 Phase 2 complete. Both upstream learner SHA-256 hashes matched the pinned sources. Verified 992 Double, 2974 Triple, 992 Puzzle and 992 Scene validation rows. All 33 dry launches and three synthetic analysis/dispatch tests passed.
- 2026-12-08T18:53:43-08:00 Tier 1 smoke gciql triple control · Slurm 595275 · no dependency
- 2026-12-08T18:53:43-08:00 Tier 1 smoke gciql triple arm-drop-value · Slurm 595276 · no dependency
- 2026-12-08T18:56:58-08:00 Tier 1 full gciql triple control · Slurm 595281 · afterok:595275
- 2026-12-08T18:56:58-08:00 Tier 1 full gciql triple arm-drop-value · Slurm 595282 · afterok:595276
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gciql double control · Slurm 595297 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gciql double arm-drop-value · Slurm 595298 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gciql scene control · Slurm 595299 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gciql scene arm-drop-value · Slurm 595300 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gciql puzzle-4x4 control · Slurm 595301 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gciql puzzle-4x4 arm-drop-value · Slurm 595302 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gcivl triple control · Slurm 595303 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gcivl triple arm-drop-value · Slurm 595304 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gcivl double control · Slurm 595305 · no dependency
- 2026-12-08T18:57:00-08:00 Tier 2 smoke gcivl double arm-drop-value · Slurm 595306 · no dependency
- 2026-12-08T18:57:01-08:00 Tier 2 smoke gcivl scene control · Slurm 595307 · no dependency
- 2026-12-08T18:57:01-08:00 Tier 2 smoke gcivl scene arm-drop-value · Slurm 595308 · no dependency
- 2026-12-08T18:57:01-08:00 Tier 2 smoke gcivl puzzle-4x4 control · Slurm 595309 · no dependency
- 2026-12-08T18:57:01-08:00 Tier 2 smoke gcivl puzzle-4x4 arm-drop-value · Slurm 595310 · no dependency
