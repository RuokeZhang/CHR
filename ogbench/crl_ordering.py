"""CRL temporal ordering from the dataset action and mean raw critic logit."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from confirm_report import read_csv, read_run, receipt, require, write_once
from crl_report import SEEDS
from refined_report import full_job
from scene_diagnosis import LAGS, examples, order_metrics, pair_masks
from study_hardware import verify_default


def measure(env):
    import jax
    from agents.crl import CRLAgent, get_config
    from utils.flax_utils import restore_agent

    starts,goals,episodes,actions=examples(env,"val",with_actions=True)
    near,far,masks=pair_masks(goals)
    config=get_config()
    config.alpha=3.
    template=CRLAgent.create(9,starts[:1],actions[:1],config)

    @jax.jit
    def score(agent,state,action,goal):
        return agent.network.select("critic")(state,goal,action).mean(axis=0)

    observations=np.repeat(starts,len(LAGS),axis=0)
    repeated_actions=np.repeat(actions,len(LAGS),axis=0)
    rows=[]
    for arm in ("control","arm-drop-value"):
        cell=("crl",env,arm)
        job=receipt(cell,"full").read_text().strip()
        targets=goals.reshape(-1,goals.shape[-1]).copy()
        if arm=="arm-drop-value": targets[:,:19]=0
        for seed in SEEDS:
            _,folder=read_run(cell,full_job(cell,seed,job),seed)
            verify_default(folder)
            agent=restore_agent(template,str(folder),1000000)
            values=np.concatenate([np.asarray(score(agent,observations[i:i+1024],repeated_actions[i:i+1024],targets[i:i+1024]))
                                  for i in range(0,len(targets),1024)]).reshape(len(starts),len(LAGS))
            if not np.isfinite(values).all(): raise ValueError((env,arm,seed))
            rows.extend(order_metrics(env,arm,seed,starts,episodes,near,far,masks,values))
    write_once(Path(f"results/crl_v1_{env}_ordering.csv"),rows)
    archive=Path(__file__).resolve().parent/"results"/f"{env}_value_diagnosis.csv"
    comparisons=[]
    for arm in ("control","arm-drop-value"):
        for subset in masks:
            entry=dict(environment=env,condition=arm,subset=subset)
            for learner,seeds,table in (("gciql",range(17,25),read_csv(archive)),("crl",SEEDS,rows)):
                group=[r for r in table if r["condition"]==arm and r["subset"]==subset]
                require(sorted(int(r["seed"]) for r in group)==list(seeds),(arm,subset,learner))
                entry[f"{learner}_seeds"]=f"{seeds[0]}-{seeds[-1]}"
                for metric in ("spearman","ranking"):
                    entry[f"{learner}_{metric}"]=mean(float(r[metric]) for r in group)
            comparisons.append(entry)
    write_once(Path(f"results/crl_v1_{env}_ordering_comparison.csv"),comparisons)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("environment",choices=("scene","triple"))
    measure(parser.parse_args().environment)
