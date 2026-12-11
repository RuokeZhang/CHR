# Frozen-checkpoint mechanism study

## Budget before analysis

On December 10 the personal Tillicum ledger showed USD 250.00 allocated and USD 223.58 consumed. The available balance was USD 26.42 with an empty user queue. The account holder approved a USD 5 reserve for this round alone. The normal H200 1g.18gb MIG rate is USD 0.1287 per slice-hour.

| Item in submission order | Reference for expected runtime | Expected cost (USD) | Wall allowance and maximum cost (USD) |
| --- | --- | ---: | --- |
| M1/M2, Triple and Scene | Previous forward-only jobs 603122/603123 took 27/30 s. Allow 5 min each for additional models and gradients | 0.02 | 2 × 20 min, 0.09 |
| CRL Tier 1 | Default pilots 604748/604749 project 8,650/7,485 s per seed on Triple/Scene | 13.84 | 24 × 170 min + 24 × 145 min, 16.22 |
| M3, 5,600 episodes | Pilot evaluation times 987/712 s per 250 episodes, scaled to 4,000 Triple and 1,600 Scene episodes | 0.73 | 56 × 20 min, 2.41 |
| CRL ordering, archived protocol | Previous 27/30 s ordering jobs, allow 5 min per environment | 0.02 | 2 × 15 min, 0.07 |

The combined wall allowance is USD 18.78 and leaves approximately USD 7.64. Check the live balance and pending liabilities again at submission. The limits include setup time. No machine rental. The maximum concurrent allocation across the account is 40 slices.

## Preregistration

The predictions, controls, geometry, sampling, estimators and limitations were frozen before checkpoint inference. See [Why GCIQL is most affected](GOAL_CONTROLS.md#why-gciql-is-most-affected).

## Submitted work

- M1/M2 were submitted first. Jobs 613037 (Triple) and 613038 (Scene) read the archived confirmation checkpoints.
- After submission of the six CRL arrays, M3 job 613069 was accepted for 56 checkpoint evaluations on seeds 17–24. Each element runs 100 episodes. Full XYZ traces are retained under mechanism-v1/traces. Its dependencies wait for the CRL arrays, with a maximum of 40 concurrent slices. The ledger at M3 submission showed USD 26.42 with USD 16.30 reserved against active or pending work.

- M1 and M2 completed in 213 s (Triple) and 152 s (Scene), approximately USD 0.013 combined. All 48 checkpoint/condition/seed combinations were available. M1 held at own and common actions. The M2 cross-learner difference held and the within-GCIQL interval included zero. [Complete paired contrasts](results/mechanism_offline_contrasts.csv).

- Before any M3 rollout, verified that the official goal initializer samples two settling actions from a fresh Gym Box at each access. During reset, M3 supplies one identically seeded Box and seeds the simulation with the registered episode seed. The action distribution and controller are unchanged. Two independently instantiated environments produced exactly matching full initial and goal observations on all five Triple and all five Scene tasks, including after different preceding actions. The regression command in the prepared mechanism-v1 directory is `OGBENCH_DATA_DIR="$PWD/data" PYTHONPATH="$PWD/upstream/impls:$PWD/upstream:$PWD/support:$PWD/extra" JAX_PLATFORMS=cpu MUJOCO_GL=egl /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -B -m unittest test_mechanism_reset`. M3 additionally exports the achieved reset and goal coordinate differences across conditions.

- December 10. Preregistered the two width-49 Cube Triple distractor conditions, validation gates, four-seed thresholds and 1M gradient diagnostics before submission. CRL and M3, then the hand-relevance/current-goal round, have priority. This registration allocates no compute.

- December 10. Staged the two width-49 conditions and restored the pinned sampler on synthetic episodes. All five tests passed in the Tillicum runtime, including identical sampled rewards, masks and original 46 coordinates, episode-boundary handling, paired evaluation goal draws and online recurrence. From the prepared study directory the exact command is `OGBENCH_DATA_DIR="$PWD/data" PYTHONPATH="$PWD/upstream/impls:$PWD/upstream:$PWD/support:$PWD/extra" MUJOCO_GL=egl JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -B -m unittest -v test_goal_distractors`. The training and gradient analysis are also packaged in a [portable supplement](goal-distractors-addon.tar.gz) with [launch instructions](DISTRACTORS.md). These tests used synthetic data. Benchmark validation and training remain behind the registered priority and cost gates.

- December 10. The one-shot dispatcher is waiting for the CRL Tier 1, M3, goal-hand and current-goal publications or their registered budget dispositions. No distractor Slurm job has been submitted. The previous 20-element Triple array had a maximum elapsed time of 9,407 seconds. At the registered hardware rate of USD 0.1287 per slice-hour, eight 225-minute limits plus 20 minutes for validation and 45 minutes for checkpoint analysis project to USD 4.00. The actual submission gate re-reads the live balance, earlier charges and queued limits before each stage. A missing control socket pauses dispatch until the account holder restores it.

- December 11, Pacific. M3 array 613069 started its first rollout. Three newly timed-out Scene CRL elements have replacement array 615633. The result collector now waits for all eight replacements across the two retry waves. Later budget gates include this three-element array in settled charges. The hand/current-goal follow-ups and distractor study retain their existing launch order.

- 2026-12-11T01:26-08:00 All 56 checkpoint evaluations and 5,600 episodes passed geometry and completeness checks. Published all prespecified directions, including uncertain and opposite effects.

- December 11, 01:46 Pacific. Verified empty distractor receipts and results, no distractor jobs in Slurm accounting or the live queue, and an unreleased priority gate. Registered the secondary attraction/dilution reading and side-by-side checkpoint ratios before submission. Added one sentence on the occupancy and cube-progress findings to the M3 report.

- December 11. Implemented the amendment registered in commit `6208f21` using exact success fractions for the 5 pp comparison. The portable report records both gradient ratios for each seed and their means, and expresses uncontrollable sensitivity as a percentage of the cube gradient. Verified the inclusive reference band, strict dilution rule, unresolved cases, seed pairing and report rendering on synthetic inputs. All seven CPU tests passed in the staged Tillicum directory with `OGBENCH_DATA_DIR="$PWD/data" PYTHONPATH="$PWD/upstream/impls:$PWD/upstream:$PWD/support:$PWD/extra" MUJOCO_GL=egl JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -B -m unittest -v test_goal_distractors`. The portable supplement contains the same tested source.

- Registered A1–A3 and the development-only current-goal screen after the CRL and M3 reports were published and before any follow-up outcome was computed. The portable bundle includes the matched four-condition fallback.

- Phase A job 616744 completed on all four environments. Published episode-bootstrap intervals, official task breakdowns, coverage, ties and all three registered readings. Synthetic checks passed with `python3 -B -m unittest test_hand_followups` in the pinned runtime.

- Phase B reference audit: reuse archived references. 8 elements at 190 min, USD 3.26 maximum, live balance USD 9.38, other queued wall costs USD 0.00. Submitted array 616746.

- Phase B array 616746 is complete. The registered development-only reading was partial. Per-seed and per-task results are archived. No confirmation runs were launched.

- 2026-12-11T05:43-08:00 Earlier work has its published results or budget disposition. Verified the distractor study inside the combined portable archive. <!-- distractor-bundle -->

- 2026-12-11T05:43-08:00 The validate stage did not fit the USD 5 reserve. Live USD 7.28, unsettled-charge cap USD 7.28, other queued wall costs USD 0.00, remaining study allowance USD 4.00, projected remainder USD 3.28. No additional Slurm allocation was requested. The portable run is ready. The primary and gradient predictions remain untested. <!-- distractor-validate-budget -->

- December 11. Corrected the current-goal screen after measuring 20,552/102,400 versus 75/102,400 value successes with the pinned sampler on CPU. Both measurements used RNG seed 9. Archived screen endpoints and registered decision are preserved with the corrected interpretation. Reproduce from the prepared diagnostic directory with its pinned environment using `python3 -B current_goal_frequency.py`.

- December 11. Preregistered test-time replacement of the goal robot block before any diagnostic rollout. M3 measured maxima of 212 s/100 Triple control episodes and 154 s/100 Scene control episodes. At design time the queue was empty and live headroom was USD 7.28. Full design wall exposure including the gate is USD 1.73. The controllability distractor study stays in the portable bundle.

- December 11. Gate job 617676 completed in 30 s. All 3,523 actions and episode lengths matched exactly across the first episode of each task for Triple arm-drop-both seed 17. The eligible E2 bank contains 1,501,500 of 3,003,000 training frames. Full array 617678 pairs all conditions in the same seed/task element, with 80 elements capped at 40 concurrently. Both environments and E2 fit at measured-wall pricing. After the gate, the array ceiling was USD 1.716 and projected remaining balance was USD 5.56. [Gate](results/robot_eval_invariance.csv) · [Frame bank](results/robot_eval_frames.csv) · [Budget](results/robot_eval_budget_screen.csv)

- December 11. Array 617678 completed all 80 elements and 10,000 episodes. The Triple E1 primary was +1.60 pp (2.55% to 4.15%) and met the registered “not supported” rule. Descriptive Triple E2 was +7.30 pp and Scene E1 was −0.25 pp. Recomputed all paired contrasts from episode counts and verified exact M3 overlap on 1,600 E0 episodes. Combined gate and evaluation cost by Slurm elapsed time was USD 0.595, and the live balance after completion was USD 6.69. No training or rental. [Accounting](results/robot_eval_accounting.csv) · [Final report](GOAL_CONTROLS.md#frozen-checkpoint-results)

- Reproduce the independent paired-success, interval and M3-overlap checks from the repository root with `python3 -B ogbench/test_robot_eval_archive.py`. This audit reads the published episode archive and uses the Python standard library.

- December 11. Registered the frozen-actor sensitivity analysis before sampling perturbations, running resets or loading any checkpoint for this study. The scope is 24 archived GCIQL Cube Triple actors, two input sets, paired 5 cm perturbations and a validation-goal replacement reference. The USD 5 reserve applies.

- December 11. After preregistration `0e5ca74` was published, submitted offline job 617787. It generates both input schedules before loading the first checkpoint, verifies the pinned hand and cube scaling against the encoder source and uses the archived actor mask for arm-drop-both. The queue was empty at submission. A 25-minute limit at USD 0.1287 per slice-hour costs at most USD 0.054, leaving more than USD 6.63 at the wall limit. [Budget receipt](results/actor_sensitivity_budget.csv)

- December 11. Job 617787 completed in 93 s. All 24 archived checkpoints were restored, retaining 20,726/24,000 M1 pairs and 100/100 official resets. Raw P1 was opposite, normalised P1 inconclusive and overall P1 unresolved under its robustness rule. P2 was opposite. Arm-drop-both had exactly zero hand-induced change on every retained pair for all seeds. Independently recomputed all ten paired intervals from the seed measurements and verified the saved shift directions were unit length. The final live Tillicum balance was USD 6.68. [Full report](GOAL_CONTROLS.md#actor-sensitivity-to-goal-coordinates) · [Per-seed measurements](results/actor_sensitivity_seeds.csv)

- December 11. Inventoried 100 distinct archived 1M GCIQL checkpoints before registering the direction study. All 16 primary Triple files (control and arm-drop-both, seeds 33–40) matched their published SHA-256 hashes. No arm-drop-value file exists for those eight seeds. The development set includes all three conditions (dropout array 611396 and value-only array 590348). Double, Scene and Puzzle each have all three conditions on confirmation seeds 17–24. Checked the learner, environment and seed against the archived flags. None of the 100 hashes occurs in the Triple 17–24 discovery archive. [Paths, byte counts, hashes and missing cells](results/directed_response_inventory.csv)

- December 11. Preregistered independent actor and fixed-action critic direction tests, the two-hypothesis Holm family, development checks and the descriptive cross-environment comparisons. No study outcomes were computed before publication. [Design and decision rules](GOAL_CONTROLS.md#confirmation-of-directed-responses-to-cube-goals)

- December 11. After design commit `8bb7168` reached main, array 617824 started four offline inference elements, one per registered environment. The queue was empty and live headroom was USD 6.68. The four 25-minute wall limits together cost at most USD 0.2145, leaving USD 6.4655 at the limit. The Triple schedule must match the original archived schedule field for field before loading any model. [Budget](results/directed_response_budget.csv) · [Inference code](directed_response.py)

- December 11. All four elements of 617824 completed (192, 168, 173 and 184 s in environment order). Restored 100 distinct checkpoints. On independent Triple 33–40, H1 was supported (A gap +0.1436, Holm p = 1.37e−6) and H2 was supported (C gap +0.1752, Holm p = 1.98e−8). Both gaps were positive in all eight pairs. The four development pairs also passed both readings. Across environments, Scene’s positive direction gaps accompanied a −6.83 pp success difference. Elapsed-time cost was USD 0.0256 at the registered slice rate. The post-job live balance read USD 6.66. [Results and interpretation](GOAL_CONTROLS.md#independent-direction-results) · [Full-precision paired tests](results/directed_response_contrasts.csv) · [Environment comparisons](results/directed_response_environments.csv)
- From the repository root, run `python3 -B ogbench/test_directed_response_archive.py` to independently recompute the paired intervals, integrate two-sided t tails, check Holm decisions and recover success gains from all five official tasks. From `ogbench/`, run `python3 -B directed_response_report.py` in the study’s SciPy environment to regenerate the tables.

- December 11. Before registering the cross-learner direction study, verified 64 distinct archived 1M checkpoints against the saved learner, seed and environment flags. All 24 Triple CRL and 24 Scene CRL files on seeds 41–48 match the SHA-256 values in the completed CRL archive, including retries. All 16 Triple GCIVL control and value-only files on seeds 17–24 are present. [Checkpoint paths, job IDs, sizes and SHA-256](results/learner_direction_inventory.csv)
- Code audit. The deployed CRL agent and network source both match the pinned OGBench source archive at `6eda27402c69681cfe584cc9f3a3fe2a24ec9163`. The DDPG+BC actor consumes the minimum of two online bilinear logits, each a dot product divided by the square root of the latent dimension. The Q loss divides its negative mean by a stop-gradient batch scale. The contrastive training loss uses sigmoid cross-entropy separately. GCIVL's AWR actor uses state-value differences and has no action-value head. Verified the CRL routing and minimum-Q lines in every masked run. [CRL actor loss](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/crl.py#L102-L120) · [Bilinear head](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/utils/networks.py#L351-L389)

- December 11. Locked the H3 and H4 estimates, interval gates, one-sided tests at 0.09 and 0.0875, and two-test Holm family before computing responses. Registered descriptive GCIVL A only and unpaired GCIQL context. [Design and quoted CRL score](GOAL_CONTROLS.md#direction-measures-across-learners)

- December 11. Published preregistration `b124ed2` before submitting offline array 617964 (CRL Triple, CRL Scene and GCIVL Triple). The loader restores each archived network with its own saved config. The existing schedule, action, cosine and online minimum-Q gradient functions are reused. GCIVL skips the unavailable action gradient. At submission the queue was empty, the balance was USD 6.66, and three 20-minute wall limits at USD 0.1287 per slice-hour left at least USD 6.5313. [Budget](results/learner_direction_budget.csv) · [Evaluator](directed_response.py)
