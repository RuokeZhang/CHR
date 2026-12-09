# Cube Double development search

GCIQL uses full current observations and a raw actor goal. Candidates can alter critic goals or hindsight matches using training data and the robot/world split. The search uses no task mask. Each screen evaluates five tasks with 20 episodes at 200k and 400k updates on seeds 1–4. Rank by mean 400k success. Promote a gain of at least four percentage points with three or more paired wins over the better reference. At most four promotions use seeds 5–8 and 50 episodes per task at 800k, 900k and 1M. Promotion scores average those checkpoints within seed. All seeds are development seeds.

The controller runs one candidate per round, up to 30. It stops after six consecutive rounds more than two points below the best, an invalid or duplicate proposal, an unresolved checker rejection, an unexplained run failure or a STOP file. No confirmation or transfer is authorized.

R0 35.00%, R1 47.25%. B = R1 (47.25%).

| Run | Hypothesis | Screen | Wins vs B | Decision | Promotion |
| --- | --- | ---: | ---: | --- | ---: |
| R0 | Full goals | 35.00% | — | Reference | — |
| R1 | Remove robot entries from critic goals | 47.25% | — | Reference | 39.97% |
| round-01 | Giving the critic each world feature’s signed displacement to its goal will improve swap success by making the direction of each required change explicit. | 43.50% | 1/4 | Screen only | — |
| round-02 | Giving partial terminal credit for near matches across world features will raise mean success at 400k by at least 0.04 over R1, with wins on at least three of four paired seeds. | 47.00% | 2/4 | Screen only | — |
| round-03 | If R1’s critic relies too heavily on individual world-goal features, randomly hiding those features during training will improve mean success by at least 0.04 over R1 at 400k updates, with wins on at least three of seeds 1–4. | 46.00% | 1/4 | Screen only | — |
| round-04 | If the critic overlooks meaningful differences in world-goal features with small training spread, standardizing those features will raise mean success by at least 0.04 over R1 at 400k updates, with wins on at least three of seeds 1–4. | 51.00% | 3/4 | Screen only | — |
| round-05 | Treating small world-feature discrepancies as exact matches in the critic goal will help the critic distinguish which features still need to move. I predict mean success of at least 0.5125 at 400k updates, with wins over R1 on at least three of seeds 1–4. | 43.50% | 0/4 | Screen only | — |
| round-06 | Giving the critic a scalar distance to the goal alongside the absolute world target will raise mean success at 400k to at least 0.5125, with wins over R1 on at least three of seeds 1–4. | 28.75% | 0/4 | Screen only | — |
| round-07 | If large standardized world-goal values make the critic less sensitive to smaller target differences, compressing those extremes will raise mean success to at least 0.5125 at 400k updates, with paired wins over R1 on at least three of seeds 1–4. | 42.25% | 2/4 | Screen only | — |
| round-08 | If unusually slow-changing world features give the critic a shortcut, downweighting them will raise mean success to at least 0.5125 at 400k updates, with paired wins over R1 on at least three of seeds 1–4. | 51.75% | 3/4 | Promote | 41.03% |
| round-09 | If the critic gives too much weight to shifts shared by all standardized world-goal features, halving those shifts will raise mean success to at least 0.5125 at 400k updates, with wins over R1 on at least three of seeds 1–4. | 54.00% | 2/4 | Screen only | — |
| round-10 | Making agreement between each world feature’s observed and target values explicit to the critic will raise mean success to at least 0.5125 at 400k updates, with wins over R1 on at least three of seeds 1–4. | 50.25% | 2/4 | Screen only | — |

Recorded jobs used 30.520 MIG slice-hours, including smoke tests and recorded failures. Each array task requested one slice. Job IDs, mechanism changes, diagnostics and predictions are in the history.

Smoke job 592003 failed. The robot-mask helper received a NumPy training vector before update one. Converting its input to a JAX array fixed the type error. Round 06 retried the same expression with no score from the failed attempt.
Stopped. paused in favour of fresh-seed confirmation; Double screens are within screening noise and the legal prior's effect is concentrated on Triple.
Best promotion round-08 minus R1 was +1.07 pp.
No search candidate advances. The separately preregistered Triple test uses the original arm split.

At 18:51 PST we reconciled the two post-snapshot jobs. Smoke 593045 and all four elements of screen 593049 completed successfully. Round 10 scored 50.25% against 47.25% for R1, with 2/4 paired wins. It missed the promotion rule. The STOP file is present and the controller was not resumed.

## Overnight checkpoint, 8 December 2026

The last verified snapshot at 07:07 PST contains nine complete screens and one promotion. Astra was asked for round 10. Both Tillicum login addresses were unreachable at the start of the scheduled 09:00–17:00 maintenance window. Later results and the state of the remote controller are unknown. The recorded slice-hours cover only this snapshot. See the [status log](search/STATUS.md) for job receipts and the recovery procedure.

**Recommendation at this checkpoint.** Keep the confirmation set untouched. Round 9 had the highest screen mean, 54.00%, but won two seeds and tied two against R1 (57/56/50/53% versus 38/48/50/53%). Round 8 was the only candidate eligible for promotion. Its gain shrank from 4.50 pp in screening to 1.07 pp on seeds 5–8. The paired 95% t interval spans −2.19 to +4.32 pp. Both seeds and training budget changed between stages, so the cause of the smaller gain is unresolved.

| Promotion, mean of 800k/900k/1M | Seed 5 | Seed 6 | Seed 7 | Seed 8 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 38.00% | 33.20% | 44.40% | 44.27% | 39.97% |
| Round 8 | 40.13% | 32.00% | 44.40% | 47.60% | 41.03% |
| Difference (pp) | +2.13 | −1.20 | 0.00 | +3.33 | +1.07 |

Round 8 standardized the world goal from training observations and gave lower weight to features with little one-step motion relative to their spread. Its promotion gain was concentrated in single pick-and-place (+5.00 pp). Double pick-and-place improved by 0.67 and 0.83 pp, while swap and stack fell by 0.17 and 1.00 pp. The longer run gives little evidence of improved coordination across multiple objects.

[Search history](results/search_v2/history.json) · [Per-seed results](results/search_v2/results.csv)

## Reproduction and live state

The remote run directory is `/gpfs/projects/stf/cutecat/chr/ogbench/search-v2`. This run uses the tools and Slurm header from `cube-split-v1`, with separate search, log, and output directories. `search/STATUS.md` records phase changes and Slurm IDs. `search/history.json` is the resume point. `search/STOP` prevents further submissions. A running array finishes normally. Only the lightweight controller and proposer run outside the allocations.

All jobs use the pinned OGBench GCIQL source. The controller checks the source hashes, generates the fixed training scaffold without ARM_MODE, and verifies each candidate against its checked expressions before submission and inside each worker. A proposal edits the critic goal formula in `search/round-NN/agent_candidate.py` and optionally the extra soft match in `sampler_candidate.py`. The latter changes training reward and continuation masks together. It cannot change rollout success. Expressions have no indexing, imports, arbitrary calls or access to evaluation data. The sole split is `PROPRIO_DIM = 19`. Feature means, standard deviations and absolute one-step changes are computed from the training split with episode boundaries respected. This search space excludes arbitrary architecture rewrites. One Astra proposal per round uses the complete history, including both checkpoints, diagnostics, code diffs and the arm/orientation screen when available. A checker rejection permits one correction.

The first two smoke jobs use ten updates and one rollout each. R0 passes through the full goal. R1 zeros only the robot part for the value pathway, including the policy loss critic. No masking is applied to the policy input. The controller waits for eight available slots for the references and submits a single array at a time. An already measured R1 promotion on seeds 5–8 is reused for the same paired comparison. Each search job uses a single MIG slice per seed. The cap is eight simultaneous slices, below the requested limit of sixteen. A pending resource request from another job blocks new submissions. Searches and promotions are restricted to Cube Double.

Historical reproduction commands follow. This search was closed on 8 December. Leave the STOP file and controller unchanged.

```bash
cd /gpfs/projects/stf/cutecat/chr/ogbench/search-v2
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
PYTHONPATH="$PWD/upstream:$PWD/support:$PWD/extra" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$OG_PYTHON" -B -m unittest -v test_search_v2
{ sed -n '1,/^#SBATCH -o /p' cubes.sh; echo 'set -euo pipefail'; echo 'exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -B search_v2_agent.py "$1"'; } > worker.sh
bash -n worker.sh
# Historical launch only: tmux new-session -d -s og-search-v2 -c "$PWD" 'exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -uB search_v2.py >>search/controller.log 2>&1'
```

No fresh-seed confirmation, transfer or new external baseline is part of this run. The Step 1 decision in [GOAL_CONTROLS.md](GOAL_CONTROLS.md) concerns eligibility only.
