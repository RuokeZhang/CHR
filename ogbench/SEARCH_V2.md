# Cube Double development search

Started on 7 December 2026. Status at launch: the CPU checks passed. R0 and R1 await cluster capacity. No screening score is available yet.

Screen seeds 1–4 at 200k and 400k with 20 episodes on each of five tasks. B is the higher reference mean at 400k. A gain of 4 pp or more and at least three paired wins triggers a promotion on seeds 5–8, up to four promotions. Average the 800k, 900k and 1M evaluations at 50 episodes per task within each promotion seed. All eight seeds are development seeds.

Stop at 30 candidates or six consecutive rounds more than two points below the best. Stop on a duplicate, an invalid proposal, two failed static checks for a proposal, an unexplained failed run or a STOP file.

## Reproduction and live state

The remote run directory is `/gpfs/projects/stf/cutecat/chr/ogbench/search-v2`. This run uses the tools and Slurm header from `cube-split-v1`, with separate search, log, and output directories. `search/STATUS.md` records phase changes and Slurm IDs. `search/history.json` is the resume point. `search/STOP` prevents further submissions. A running array finishes normally. Only the lightweight controller and proposer run outside the allocations.

All jobs use the pinned OGBench GCIQL source. The controller checks the source hashes, generates the fixed training scaffold without ARM_MODE, and verifies each candidate against its checked expressions before submission and inside each worker. A proposal edits the critic goal formula in `search/round-NN/agent_candidate.py` and optionally the extra soft match in `sampler_candidate.py`. The latter changes training reward and continuation masks together. It cannot change rollout success. Expressions have no indexing, imports, arbitrary calls or access to evaluation data. The sole split is `PROPRIO_DIM = 19`. Feature means, standard deviations and absolute one-step changes are computed from the training split with episode boundaries respected. This search space excludes arbitrary architecture rewrites. One Astra proposal per round uses the complete history, including both checkpoints, diagnostics, code diffs and the arm/orientation screen when available. A checker rejection permits one correction.

The first two smoke jobs use ten updates and one rollout each. R0 passes through the full goal. R1 zeros only the robot part for the value pathway, including the policy loss critic. No masking is applied to the policy input. The controller waits for eight available slots for the references and submits a single array at a time. An already measured R1 promotion on seeds 5–8 is reused for the same paired comparison. Each search job uses a single MIG slice per seed. The cap is eight simultaneous slices, below the requested limit of sixteen. A pending resource request from another job blocks new submissions. Searches and promotions are restricted to Cube Double.

From the prepared remote directory with the pinned checkout at `upstream/`, run these CPU tests and start or resume a non-stopped controller. The process lock prevents a second active controller.

```bash
cd /gpfs/projects/stf/cutecat/chr/ogbench/search-v2
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
"$OG_PYTHON" -B -m unittest -v test_search_v2
{ sed -n '1,/^#SBATCH -o /p' cubes.sh; echo 'set -euo pipefail'; echo 'exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -B search_v2_agent.py "$1"'; } > worker.sh
bash -n worker.sh
tmux new-session -d -s og-search-v2 -c "$PWD" 'exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -uB search_v2.py >>search/controller.log 2>&1'
```

No fresh-seed confirmation, transfer or new external baseline is part of this run. The Step 1 decision in [GOAL_CONTROLS.md](GOAL_CONTROLS.md) concerns eligibility only.
