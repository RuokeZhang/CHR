"""Evaluate a trusted OGBench GCIQL checkpoint in equal, independently seeded shards."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import ogbench
from agents.gciql import GCIQLAgent, get_config
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent

checkpoint = Path(sys.argv[1])
rank = int(os.environ['SLURM_PROCID'])
workers = int(os.environ['SLURM_NTASKS'])
assert workers % 5 == 0 and 250 % workers == 0
task = rank % 5 + 1
episodes = 250 // workers
seed = 20261206 + rank
flags = json.loads((checkpoint.parent / 'flags.json').read_text())
step = int(checkpoint.stem.split('_')[1])
config = get_config()
config.alpha = flags['agent']['alpha']
assert json.loads(config.to_json()) == flags['agent']
assert flags['agent']['agent_name'] == 'gciql'
np.random.seed(seed)
env = ogbench.make_env_and_datasets(flags['env_name'], env_only=True)
env.action_space.seed(seed)
env.reset(seed=seed)
agent = GCIQLAgent.create(flags['seed'], np.zeros((1, *env.observation_space.shape), dtype=np.float32),
                         np.zeros((1, *env.action_space.shape), dtype=np.float32), config)
agent = restore_agent(agent, str(checkpoint.parent), step)
start = time.monotonic()
stats, trajectories, _ = evaluate(agent, env, task_id=task, config=config, num_eval_episodes=episodes)
seconds = time.monotonic() - start
env.close()
result = dict(dataset=flags['env_name'], step=step, task=task, rank=rank, seed=seed,
              episodes=episodes, successes=round(float(stats['success'])*episodes),
              transitions=sum(len(t['action']) for t in trajectories),
              seconds=seconds)
Path(f"metrics/{os.environ['SLURM_JOB_ID']}/{rank}.json").write_text(json.dumps(result))
print(result, flush=True)
