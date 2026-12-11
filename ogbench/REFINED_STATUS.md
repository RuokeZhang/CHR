# Refined goal confirmation

Times are Pacific.

- 2026-12-09T20:36:41-08:00 Phase 0. Reproduced the committed Quadruple report in next-v1 after all 72 runs completed. Published task counts and fractions of matched oracle success. No new Quadruple training. The pinned first task moves two cubes.
- 2026-12-09T20:42:28-08:00 Phase 1. Froze P1/P2, the 16-test family, tier gates and analysis code before Slurm submission. Validated 992/2,974/992/992 archived raw rows on Double/Triple/Scene/Puzzle respectively, plus 99 reconstructed hand states per environment. The validation files store positions and velocities but omit contact forces. One-action MuJoCo replay gave maximum normalized force errors 0.01019/0.000017/0.000002/0.01287. Both agent paths and input ranks passed. Personal budget before smoke USD 250.00, used 181.81, headroom 68.19 and available above the reserve 48.19. No active account jobs at preflight.

Run the following from the Tillicum refined-v1 directory with the pinned Python on PATH. Set PYTHONPATH to the upstream, upstream/impls, support and extra directories and OGBENCH_DATA_DIR to the data directory.

- `bash test_gcivl_goals.sh --refined`
- `python3 -B -m unittest test_refined_report test_confirm_report`
- `python3 -B refined_report.py --tier 1` (use 2 and 3 only when funded and complete).

One normal H200 MIG slice costs USD 0.1287 per elapsed hour with one CPU. [UW Tillicum rates](https://hyak.uw.edu/docs/systems/tillicum/scheduling-jobs/)
- 2026-12-09T20:42:49-08:00 Preflight headroom USD 68.19. Expected tiers before slowdown calibration: 16.39, 12.65, 27.93 USD. Smoke and pilot combined wall-limit cost USD 2.15.
- 2026-12-09T20:42:49-08:00 smoke gciql triple control job 604557, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql triple arm-drop-both job 604558, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql triple joints-drop-value job 604559, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql triple joints-drop-both job 604560, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql scene control job 604561, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql scene arm-drop-both job 604562, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql scene joints-drop-value job 604563, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql scene joints-drop-both job 604564, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql double control job 604565, 15 min.
- 2026-12-09T20:42:50-08:00 smoke gciql double arm-drop-both job 604566, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gciql double joints-drop-value job 604567, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gciql double joints-drop-both job 604568, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gciql puzzle-4x4 control job 604569, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gciql puzzle-4x4 arm-drop-both job 604570, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gciql puzzle-4x4 joints-drop-value job 604571, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gciql puzzle-4x4 joints-drop-both job 604572, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gcivl triple control job 604573, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gcivl triple arm-drop-both job 604574, 15 min.
- 2026-12-09T20:42:51-08:00 smoke gcivl triple joints-drop-value job 604575, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl triple joints-drop-both job 604576, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl scene control job 604577, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl scene arm-drop-both job 604578, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl scene joints-drop-value job 604579, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl scene joints-drop-both job 604580, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl double control job 604581, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl double arm-drop-both job 604582, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl double joints-drop-value job 604583, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl double joints-drop-both job 604584, 15 min.
- 2026-12-09T20:42:52-08:00 smoke gcivl puzzle-4x4 control job 604585, 15 min.
- 2026-12-09T20:42:53-08:00 smoke gcivl puzzle-4x4 arm-drop-both job 604586, 15 min.
- 2026-12-09T20:42:53-08:00 smoke gcivl puzzle-4x4 joints-drop-value job 604587, 15 min.
- 2026-12-09T20:42:53-08:00 smoke gcivl puzzle-4x4 joints-drop-both job 604588, 15 min.
- 2026-12-09T20:42:53-08:00 timing gciql triple control job 604589, 65 min.
- 2026-12-09T20:42:53-08:00 timing gciql scene control job 604590, 65 min.
- 2026-12-09T20:42:53-08:00 timing gciql double control job 604591, 65 min.
- 2026-12-09T20:42:53-08:00 timing gciql puzzle-4x4 control job 604592, 65 min.
- 2026-12-09T20:42:53-08:00 timing gcivl triple control job 604593, 65 min.
- 2026-12-09T20:42:53-08:00 timing gcivl scene control job 604594, 65 min.
- 2026-12-09T20:42:55-08:00 timing gcivl double control job 604595, 65 min.
- 2026-12-09T20:42:55-08:00 timing gcivl puzzle-4x4 control job 604596, 65 min.
- 2026-12-09T21:05:19-08:00 Protocol amendment approved before any seed 33–40 submission. All eight 10k–95k training windows cleared 50% slowdown (88.5–94.2%). Use matched default compilation for full training and deterministic 20k seed-9 diagnostics. Tier 3 is assigned to future rental hardware.
- 2026-12-09T21:12:01-08:00 Deterministic preflight settled. All 40 jobs passed, consuming 3.045 slice-hours (USD 0.392 at the published rate). No formal job was launched under the superseded protocol. [Per-cell speed](results/refined_v1_timing.csv) · [Elapsed times](results/refined_v1_preflight_jobs.csv)
- 2026-12-09T21:12:01-08:00 Default-compilation smokes 604731–604746 passed. Deterministic seed-9 20k jobs 604759–604774 were submitted separately. Approved revision 7fd42d3 was on GitHub before any full submission. Tier 1 full IDs 604820–604827 and Tier 2 IDs 604828–604835, 8 seed elements each. Pre-submission headroom USD 67.70. At submission the expected totals were USD 16.39 and 12.65, with wall-limit costs USD 21.62 and 16.47. [Tier 1](results/refined_v1_tier1_submission.csv) · [Tier 2](results/refined_v1_tier2_submission.csv)
- 2026-12-09T21:15:23-08:00 All 16 seed-9 20k diagnostic jobs finished. GCIQL logged 60/80 exact pairs, all 20 mismatches on Puzzle. GCIVL logged 80/80. Freed 32 slices for the four Triple arrays as the short jobs finished. Reproduce with `python3 -B refined_repeat_report.py`.
- 2026-12-09T21:38:54-08:00 Slurm reported 32 running and 96 queued full jobs across the two Tillicum tiers. Each tier has its own completion-gated export on Tillicum, under refined-default-v1/results/export-tier1 or export-tier2. Raw exports retain device records, per-seed/task results and checkpoint hashes. [Portable collector](portable_collect.py)
- 2026-12-10T13:42-08:00 Tier 1 completed 64/64 runs and exported its checkpoint manifest. Independently reproduced both paired intervals from 256 evaluation rows. Neither P1 nor P2 met its criterion. Tier 2 completed 51/64. Six Double runs and seven Puzzle runs timed out during the 900k evaluation, each with 100k and 800k evaluations on disk. Final Tier 2 analysis is pending. [Tier 1 report](results/refined_v1_tier1.md)
- 2026-12-10 Pacific. Froze the robot-goal dropout development screen and decision rule before submissions. Refined Tier 2 retries have first claim on the remaining compute budget.
- 2026-12-10 13:54 Pacific. Preregistration `6d21d3f` was on main before submission. Retried exactly 13 timed-out Tier 2 elements from initialization under the original default-compiled configuration, retaining the old outputs. Old/new arrays were 604829/611306, 604828/611307, 604833/611308 and 604834/611316. Their combined projected cost was USD 4.20, with wall-limit liability USD 5.52. The initial balance was USD 38.10. Each submission rechecked outstanding commitments, slice count and the USD 20 reserve.
- On the eight archived control runs, learner code, effective training flags, dataset, evaluation resets, hardware and checkpoints matched. The archives used GLFW and the fixed runtime used EGL. Added four fresh controls in each environment for all screen comparisons. The archived endpoint means were 3.40% and 51.67%. [Control audit](results/robot_screen_control_audit.csv)
- Four-environment raw-field checks passed, including 2,974 Triple and 992 Scene validation rows. Actual GCIQL call recording passed independent row masks, shared value-path inputs, unchanged states and actor RNG, the 50% frequency check and full policy goals at dropout evaluation. Submitted 10-update smoke arrays 611364 (five Triple conditions) and 611366 (four Scene conditions). Reproduce from the pinned work directory with `bash test_gcivl_goals.sh --refined`, `JAX_PLATFORMS=cpu python3 -B test_robot_goals.py` and `python3 -B -m unittest test_refined_report test_confirm_report`.
- 2026-12-10 13:58 Pacific. All nine condition/environment smokes completed successfully on H200 MIG 1g.18gb. Submitted `611396` (Triple, 20 runs including hand-drop and fresh controls) and `611397` (Scene, 16 runs including fresh controls). The per-submission projections were USD 5.37 and USD 3.49. The balance was USD 38.04; even the combined outstanding wall limits at the second submission left USD 20.22. Scene parallelism is bounded by the remaining slots under the 40-slice cap. The complete-case report evaluates both variants only after all 36 runs finish. CRL Tier 1 costs USD 18.46 by its default pilots and exceeds the available balance above the reserve even before charging the higher-priority full runs. CRL remains assigned to rental hardware. [Budget and job IDs](results/robot_screen_submissions.csv)
- 2026-12-10T15:54-08:00 All 13 replacements completed and Tier 2 passed its completion gate. [Validated report](results/refined_v1_tier2.json)
- 2026-12-10T19:26-08:00 Neither variant passed. The dropout compromise failed this development screen. Stop this line. [Validated report](results/robot_screen_report.md)
