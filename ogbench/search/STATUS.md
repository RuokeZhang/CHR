# Cube Double search status

Snapshot reconstructed from Slurm receipts in the [verified history](../results/search_v2/history.json). Times are Pacific. The server-side log remains in the remote search directory.

- 2026-12-08T00:21:35-08:00  A-R0 · 590732 · completed
- 2026-12-08T00:26:05-08:00  A-R1 · 590750 · completed
- 2026-12-08T00:33:36-08:00  C-references · 590778 · completed
- 2026-12-08T01:19:16-08:00  D-test-round-01 · 591255 · completed
- 2026-12-08T01:22:16-08:00  D-screen-round-01 · 591278 · completed
- 2026-12-08T01:50:09-08:00  D-test-round-02 · 591455 · completed
- 2026-12-08T01:51:39-08:00  D-screen-round-02 · 591472 · completed
- 2026-12-08T01:54:12-08:00  B · 590346 and 590348 complete. The paired decision failed the two-environment gate. No fresh confirmation.
- 2026-12-08T02:19:38-08:00  D-test-round-03 · 591584 · completed
- 2026-12-08T02:21:09-08:00  D-screen-round-03 · 591590 · completed
- 2026-12-08T02:48:43-08:00  D-test-round-04 · 591681 · completed
- 2026-12-08T02:50:14-08:00  D-screen-round-04 · 591694 · completed
- 2026-12-08T03:18:26-08:00  D-test-round-05 · 591807 · completed
- 2026-12-08T03:19:57-08:00  D-screen-round-05 · 591811 · completed
- 2026-12-08T03:47:56-08:00  D-test-round-06-attempt1 · 592003 · failed before training, diagnosed and retried once
- 2026-12-08T03:56:39-08:00  D-test-round-06 · 592072 · completed
- 2026-12-08T03:58:09-08:00  D-screen-round-06 · 592084 · completed
- 2026-12-08T04:25:43-08:00  D-test-round-07 · 592195 · completed
- 2026-12-08T04:27:13-08:00  D-screen-round-07 · 592198 · completed
- 2026-12-08T04:55:37-08:00  D-test-round-08 · 592396 · completed
- 2026-12-08T04:57:07-08:00  D-screen-round-08 · 592412 · completed
- 2026-12-08T05:24:07-08:00  D-promote-round-08 · 592534 · completed
- 2026-12-08T06:39:10-08:00  D-test-round-09 · 592820 · completed
- 2026-12-08T06:40:41-08:00  D-screen-round-09 · 592840 · completed
- 2026-12-08T07:07:41-08:00  D · Last verified state requested proposal 10. Nine screens complete. One promotion completed.
- 2026-12-08T09:02:01-08:00  Archive · SSH timed out during scheduled maintenance. No failure of a training job inferred.
- 2026-12-08T09:10:00-08:00  Recovery · Preserve remote history, check for a STOP file and reconcile Slurm job IDs before resuming. Do not submit arrays manually.

## Recovery

Use the original directory on Tillicum. Inspect the remote history before starting the controller. Never copy this older snapshot over the remote files. If an existing job lacks a receipt, check Slurm accounting using its original name. A live controller owns a process lock. The [runbook](../SEARCH_V2.md#reproduction-and-live-state) gives the launch and test commands. Resume only if there is no STOP file, no recorded stop condition and no running controller. Leave all previously submitted jobs unchanged.

At 09:12 PST on 8 December the local archive helper switched to socket-only checks. It makes no SSH login attempt without an existing authenticated Tillicum control socket. For up to 36 hours of polling it can reconcile the known Slurm receipts and scores when a connection returns. It checks the controller source hashes, stop conditions, session and process lock before any resume. Restoration has not been verified during maintenance. The helper does not create credentials. If the SSH session has expired, the account holder can restore it from their Mac with `ssh -MNf tillicum` and UW authentication after the cluster reopens.

## Final archive

- 2026-12-08T18:51:11-08:00 Reused the authenticated socket. The queue contained no active search task. Wrote `search/STOP`. No controller resumed.
- 2026-12-08T18:51:33-08:00 Archived the two post-snapshot receipts. Smoke 593045 and screen 593049 (4/4) completed with exit code zero. Round 10 scored 50.25% with two paired wins. Final archive contains 25 Slurm receipts and 120 evaluation records. The local automatic recovery process is disabled.
