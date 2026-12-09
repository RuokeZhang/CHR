# Follow-up experiments

Times use America/Los_Angeles. Jobs run under `/gpfs/projects/stf/cutecat/chr/ogbench/next-v1`. Per-job receipts are exclusive files under `receipts/`. The previous confirmation remains archived.

- 2026-12-09T12:44-08:00 A. Checked the published standard dataset, learner configurations and endpoint. Requested download of the Berkeley training and validation NPZs. Account headroom at preflight was USD 89.93.
- 2026-12-09T12:50:26-08:00 A. Preregistration reached GitHub main at 1593cbd before GPU submission. The train/validation archives contain 5,005,000/500,500 serialized observations including terminal frames (55 columns), 1,861,419,607/185,890,898 compressed bytes. Checked 4,956 validation rows against raw joint, cube position, quaternion and yaw fields. Reproduce with `bash test_gcivl_goals.sh --quadruple` in next-v1. Nine condition smokes 603103–603111 and two 100k timing pilots 603112–603113 use seed 9.
- 2026-12-09T12:50:26-08:00 B/C. Submitted Scene and Triple checkpoint/object probes 603122–603123 and six 20k Puzzle default repeat jobs 603124–603129. Checkpoint inference uses archived weights. No training on confirmation seeds.
- 2026-12-09T12:51:24-08:00 D. Audited the pinned goal sampler, learner patch, evaluation adapter, official oracle implementation, HER-Task projection and search-v2 proposal inputs. Added the information disclosure table.
