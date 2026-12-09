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
- 2026-12-08T18:59:04-08:00 Tier 2 full gciql double control · Slurm 595315 · afterok:595297
- 2026-12-08T18:59:04-08:00 Tier 2 full gciql double arm-drop-value · Slurm 595316 · afterok:595298
- 2026-12-08T18:59:04-08:00 Tier 2 full gciql scene control · Slurm 595317 · afterok:595299, afterany:595281
- 2026-12-08T18:59:04-08:00 Tier 2 full gciql scene arm-drop-value · Slurm 595318 · afterok:595300, afterany:595282
- 2026-12-08T18:59:04-08:00 Tier 2 full gciql puzzle-4x4 control · Slurm 595319 · afterok:595301, afterany:595315
- 2026-12-08T18:59:04-08:00 Tier 2 full gciql puzzle-4x4 arm-drop-value · Slurm 595320 · afterok:595302, afterany:595316
- 2026-12-08T18:59:04-08:00 Tier 2 full gcivl triple control · Slurm 595321 · afterok:595303, afterany:595317
- 2026-12-08T18:59:05-08:00 Tier 2 full gcivl triple arm-drop-value · Slurm 595322 · afterok:595304, afterany:595318
- 2026-12-08T18:59:05-08:00 Tier 2 full gcivl double control · Slurm 595337 · afterok:595305, afterany:595319
- 2026-12-08T18:59:05-08:00 Tier 2 full gcivl double arm-drop-value · Slurm 595338 · afterok:595306, afterany:595320
- 2026-12-08T18:59:05-08:00 Tier 2 full gcivl scene control · Slurm 595339 · afterok:595307, afterany:595321
- 2026-12-08T18:59:05-08:00 Tier 2 full gcivl scene arm-drop-value · Slurm 595340 · afterok:595308, afterany:595322
- 2026-12-08T18:59:05-08:00 Tier 2 full gcivl puzzle-4x4 control · Slurm 595341 · afterok:595309, afterany:595337
- 2026-12-08T18:59:05-08:00 Tier 2 full gcivl puzzle-4x4 arm-drop-value · Slurm 595342 · afterok:595310, afterany:595338
- 2026-12-08T18:59:07-08:00 Tier 3 smoke gciql triple arm-drop-both · Slurm 595343 · no dependency
- 2026-12-08T18:59:07-08:00 Tier 3 smoke gciql double arm-drop-both · Slurm 595344 · no dependency
- 2026-12-08T18:59:07-08:00 Tier 3 smoke gciql scene arm-drop-both · Slurm 595345 · no dependency
- 2026-12-08T18:59:07-08:00 Tier 3 smoke gciql puzzle-4x4 arm-drop-both · Slurm 595346 · no dependency
- 2026-12-08T18:59:07-08:00 Tier 3 smoke gcivl triple arm-drop-both · Slurm 595347 · no dependency
- 2026-12-08T18:59:07-08:00 Tier 3 smoke gcivl double arm-drop-both · Slurm 595348 · no dependency
- 2026-12-08T18:59:07-08:00 Tier 3 smoke gcivl scene arm-drop-both · Slurm 595349 · no dependency
- 2026-12-08T18:59:07-08:00 Tier 3 smoke gcivl puzzle-4x4 arm-drop-both · Slurm 595350 · no dependency
- 2026-12-08T19:01:40-08:00 Tier 3 full gciql triple arm-drop-both · Slurm 595353 · afterok:595343, afterany:595339
- 2026-12-08T19:01:40-08:00 Tier 3 full gciql double arm-drop-both · Slurm 595354 · afterok:595344, afterany:595340
- 2026-12-08T19:01:41-08:00 Tier 3 full gciql scene arm-drop-both · Slurm 595355 · afterok:595345, afterany:595341
- 2026-12-08T19:01:41-08:00 Tier 3 full gciql puzzle-4x4 arm-drop-both · Slurm 595356 · afterok:595346, afterany:595342
- 2026-12-08T19:01:41-08:00 Tier 3 full gcivl triple arm-drop-both · Slurm 595357 · afterok:595347, afterany:595353
- 2026-12-08T19:01:41-08:00 Tier 3 full gcivl double arm-drop-both · Slurm 595358 · afterok:595348, afterany:595354
- 2026-12-08T19:01:41-08:00 Tier 3 full gcivl scene arm-drop-both · Slurm 595359 · afterok:595349, afterany:595355
- 2026-12-08T19:01:41-08:00 Tier 3 full gcivl puzzle-4x4 arm-drop-both · Slurm 595360 · afterok:595350, afterany:595356
- 2026-12-08T19:01:42-08:00 Tier 4 smoke gciql triple oraclerep-fixed · Slurm 595361 · no dependency
- 2026-12-08T19:01:43-08:00 Tier 4 smoke gciql triple her-task · Slurm 595362 · no dependency
- 2026-12-08T19:01:43-08:00 Tier 4 smoke gciql double oraclerep-fixed · Slurm 595363 · no dependency
- 2026-12-08T19:01:43-08:00 Tier 4 smoke gciql double her-task · Slurm 595364 · no dependency
- 2026-12-08T19:01:43-08:00 Tier 4 smoke gciql scene oraclerep-fixed · Slurm 595365 · no dependency
- 2026-12-08T19:01:43-08:00 Tier 4 smoke gciql scene her-task · Slurm 595366 · no dependency
- 2026-12-08T19:01:43-08:00 Tier 4 smoke gcivl triple oraclerep-fixed · Slurm 595367 · no dependency
- 2026-12-08T19:01:43-08:00 Tier 4 smoke gcivl double oraclerep-fixed · Slurm 595368 · no dependency
- 2026-12-08T19:01:43-08:00 Tier 4 smoke gcivl scene oraclerep-fixed · Slurm 595369 · afterany:595361
- 2026-12-08T19:04:46-08:00 Tier 4 full gciql triple oraclerep-fixed · Slurm 595370 · afterok:595361
- 2026-12-08T19:04:46-08:00 Tier 4 full gciql triple her-task · Slurm 595371 · afterok:595362, afterany:595370
- 2026-12-08T19:04:46-08:00 Tier 4 full gciql double oraclerep-fixed · Slurm 595372 · afterok:595363, afterany:595371
- 2026-12-08T19:04:47-08:00 Tier 4 full gciql double her-task · Slurm 595373 · afterok:595364, afterany:595372
- 2026-12-08T19:04:47-08:00 Tier 4 full gciql scene oraclerep-fixed · Slurm 595377 · afterok:595365, afterany:595373
- 2026-12-08T19:04:47-08:00 Tier 4 full gciql scene her-task · Slurm 595378 · afterok:595366, afterany:595377
- 2026-12-08T19:04:47-08:00 Tier 4 full gcivl triple oraclerep-fixed · Slurm 595379 · afterok:595367, afterany:595357
- 2026-12-08T19:04:47-08:00 Tier 4 full gcivl double oraclerep-fixed · Slurm 595380 · afterok:595368, afterany:595358
- 2026-12-08T19:04:47-08:00 Tier 4 full gcivl scene oraclerep-fixed · Slurm 595381 · afterok:595369, afterany:595359
- 2026-12-08T19:05:35-08:00 Phase 3 dispatch complete. All 33 ten-update smokes passed. All 33 full arrays have distinct receipts covering 264 runs. No official confirmation evaluation opened. Other jobs unchanged.
- 2026-12-08T19:06:22-08:00 Started the remote report process. It checks accounting every two minutes and runs the frozen analysis only after every array element in a tier succeeds. No credentials are stored on the cluster for GitHub publication.
- 2026-12-08T20:46:41-08:00 Mac control socket absent. Remote Slurm and reporting were previously started. Their current state cannot be verified until the account holder restores the connection. No fresh login or resubmission attempted.
- 2026-12-08T21:24:26-08:00 Tier 1 complete and validated by the frozen analysis. Four evaluations and a nonempty 1M checkpoint per seed. CSVs archived.
- 2026-12-09T04:28:33-08:00 Tier 2 complete and validated by the frozen analysis. Four evaluations and a nonempty 1M checkpoint per seed. CSVs archived.
- 2026-12-09T08:58:40-08:00 Tier 3 complete and validated by the frozen analysis. Four evaluations and a nonempty 1M checkpoint per seed. CSVs archived.
- 2026-12-09T10:42:45-08:00 Tier 4 complete and validated by the frozen analysis. Four evaluations and a nonempty 1M checkpoint per seed. CSVs archived.
- 2026-12-09T12:38:39-08:00 Reconnected and verified Slurm success (16/112/64/72), 1,056 checkpoint evaluations and matching SHA-256 digests for four reports and seven CSVs. Located the GCIQL training-log discrepancy on Puzzle 4×4. Closed the confirmation.
