# Refined goal confirmation

Times are Pacific.

- 2026-12-09T20:36:41-08:00 Phase 0. Reproduced the committed Quadruple report in next-v1 after all 72 runs completed. Published task counts and fractions of matched oracle success. No new Quadruple training. The pinned first task moves two cubes.
- 2026-12-09T20:42:28-08:00 Phase 1. Froze P1/P2, the 16-test family, tier gates and analysis code before Slurm submission. Validated 992/2,974/992/992 archived raw rows on Double/Triple/Scene/Puzzle respectively, plus 99 reconstructed hand states per environment. The validation files store positions and velocities but omit contact forces. One-action MuJoCo replay gave maximum normalized force errors 0.01019/0.000017/0.000002/0.01287. Both agent paths and input ranks passed. Personal budget before smoke USD 250.00, used 181.81, headroom 68.19 and available above the reserve 48.19. No active account jobs at preflight.

Run the following from the Tillicum refined-v1 directory with the pinned Python on PATH. Set PYTHONPATH to the upstream, upstream/impls, support and extra directories and OGBENCH_DATA_DIR to the data directory.

- `bash test_gcivl_goals.sh --refined`
- `python3 -B -m unittest test_refined_report test_confirm_report`
- `python3 -B refined_report.py --tier 1` (use 2 and 3 only when funded and complete).

One normal H200 MIG slice costs USD 0.1287 per elapsed hour with one CPU. [UW Tillicum rates](https://hyak.uw.edu/docs/systems/tillicum/scheduling-jobs/)
