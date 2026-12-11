"""Portable Cube Triple development screen and its registered checkpoint analysis."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
from fractions import Fraction
from statistics import mean, stdev
import subprocess
import sys

import numpy as np
from confirm_report import read_run, require, write_once
from goal_distractors import CONDITIONS, actions_and_final, split_features, validation
from portable_setup import HASHES, check_file
from study_hardware import verify_default, tier_hardware

ROOT = Path(__file__).resolve().parent
SEEDS = range(9, 13)
CELL = ("gciql", "triple", "arm-drop-both")
RUN = "90000912"
REFERENCE = Fraction("28.90")


def immutable(path, data):
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        require(path.read_text() == text, path)
    else:
        with path.open("x") as stream:
            stream.write(text)


def verify(work, data):
    for suffix, checksum in zip(("", "-val"), HASHES["cube-triple"]):
        check_file(data/f"cube-triple-play-v0{suffix}.npz", checksum)
    metrics = validation(data)
    metrics["dataset_sha256"] = HASHES["cube-triple"]
    metrics["implementation_sha256"] = feature_digest()
    immutable(work/"results/distractor_validation.json", metrics)
    return metrics["passed"]


def feature_digest():
    return hashlib.sha256((ROOT/"goal_distractors.py").read_bytes()).hexdigest()


def prepare(work, data):
    original = (ROOT/"cubes.sh").read_text()
    hook = 'agent_options=(--agent.expectile="$expectile")'
    require(original.count(hook)==1, "pinned launcher")
    code = original.replace(hook, """cp "$root/goal_distractors.py" "$run_dir/"
grep -Fxq 'from utils.env_utils import make_env_and_datasets' "$entry"
sed -i 's/^from utils.env_utils import make_env_and_datasets$/from goal_distractors import make_env_and_datasets/' "$entry"
"""+hook)
    for condition in CONDITIONS:
        path = work/condition
        for folder in ("logs","search","runs"):
            (path/folder).mkdir(exist_ok=True, parents=True)
        for name in ("upstream","support","extra","arm_shuffle.patch","study_hardware.py","goal_distractors.py","data"):
            target = data if name=="data" else ROOT/name
            if name in ("support","extra") and not target.exists():
                continue
            require(target.exists(), target)
            link = path/name
            if not link.exists():
                link.symlink_to(target.resolve())
            require(link.resolve()==target.resolve(),link)
        launcher = path/"cubes.sh"
        if launcher.exists():
            require(launcher.read_text()==code, launcher)
        else:
            with launcher.open("x") as out:
                out.write(code)


def element(work, data, index, platform, profile):
    require(0<=index<8 and platform and profile, index)
    if platform=="tillicum":
        require(profile=="1g.18gb",profile)
    gate = json.loads((work/"results/distractor_validation.json").read_text())
    require(gate["passed"] and gate["implementation_sha256"]==feature_digest()
            and gate["dataset_sha256"]==list(HASHES["cube-triple"]), "validation gate")
    seed = 9+index//2
    condition = CONDITIONS[index%2]
    path = work/condition
    require((path/"data").resolve()==data, data)
    job = os.environ.get("SLURM_ARRAY_JOB_ID", RUN) if platform=="tillicum" else RUN
    directory = path/f"runs/confirm-{job}/seed-{seed}/arm-drop-both"
    if directory.exists():
        require((directory/"completed.txt").read_text().strip()=="0", directory)
        return
    env = dict(os.environ, OG_DISTRACTOR=condition, OG_TASK_INDEX=str(index//2), OG_CELL_ID=job,
               OG_RUN_ID=job, OG_FIRST_SEED="9", ARM_CONDITIONS="arm-drop-both", OG_AGENT="gciql",
               OG_PYTHON=sys.executable, OG_STUDY_PLATFORM=platform, OG_GPU_PROFILE=profile,
               MUJOCO_GL="egl", OG_REFINED="0", XLA_FLAGS="", CUBLAS_WORKSPACE_CONFIG="")
    for key in ("JAX_PLATFORMS","JAX_PLATFORM_NAME"):
        env.pop(key,None)
    directory.mkdir(parents=True)
    immutable(directory/"distractor.json",dict(seed=seed, condition=condition, width=49,
              dataset_sha256=gate["dataset_sha256"], implementation=feature_digest(), platform=platform, profile=profile))
    subprocess.run(["bash","cubes.sh","triple","arm-confirm"],cwd=path,env=env,check=True)


def anchors(starts, lengths):
    lags = np.array([10,50,100,200,400])
    rng = np.random.default_rng(9)
    selected = []
    for start, length in zip(starts,lengths):
        available = length+1-lags[-1]
        if available>0:
            selected.extend(start+rng.choice(available,min(16,available),replace=False))
    current = np.repeat(selected,len(lags))
    return current, current+np.tile(lags,len(selected))


def gradients(folder, seed, observations, goals, scale, condition):
    import jax
    import jax.numpy as jnp
    from agents import gciql
    from utils.flax_utils import restore_agent

    config = gciql.get_config()
    for name,value in json.loads((folder/"flags.json").read_text())["agent"].items():
        config[name] = tuple(value) if isinstance(value,list) else value
    template = gciql.GCIQLAgent.create(seed, np.zeros((1,49),np.float32), np.zeros((1,5),np.float32), config)
    agent = restore_agent(template, str(folder), 1000000)
    @jax.jit
    def derivative(agent, obs, goal):
        masked = goal.at[:,:19].set(0.)
        actions = jax.lax.stop_gradient(jnp.clip(agent.network.select("actor")(obs,masked).mode(),-1,1))
        def q(target,action):
            left,right = agent.network.select("critic")(obs,target,action)
            return jnp.minimum(left,right).sum()
        return jax.grad(q,argnums=(0,1))(masked,actions)
    grad_z,grad_xyz,cosines = [],[],[]
    for i in range(0,len(observations),512):
        obs = observations[i:i+512]
        goal = goals[i:i+512]
        g,a = map(np.asarray,derivative(agent,obs,goal))
        grad_z.extend(np.linalg.norm(g[:,46:],axis=1))
        grad_xyz.extend(np.linalg.norm(g[:,[19,20,21,28,29,30,37,38,39]],axis=1))
        if condition=="controllable":
            direction = (goal[:,46:]-.95*obs[:,46:])*scale
            denominator = np.linalg.norm(a[:,:3],axis=1)*np.linalg.norm(direction,axis=1)
            valid = denominator>0
            cosines.extend(np.sum(a[valid,:3]*direction[valid],axis=1)/denominator[valid])
    z,xyz = np.mean(grad_z,dtype=float),np.mean(grad_xyz,dtype=float)
    require(xyz>0 and np.isfinite([z,xyz]).all(),"gradient norms")
    return dict(condition=condition,seed=seed,z_norm=z,xyz_norm=xyz,ratio=z/xyz,
                action_cosine=float(np.mean(cosines)) if cosines else None,cosine_retained=len(cosines),
                anchors=len(observations))


def interval(values):
    value = mean(map(float,values))
    radius = 3.182446305284263 * stdev(map(float,values))/2
    return [value-radius,value+radius]


def verdict(difference):
    return "supported" if difference<=-5 else "not supported" if difference>=-2 else "inconclusive"


def descriptive_reading(controllable, uncontrollable):
    if controllable < uncontrollable and abs(uncontrollable - REFERENCE) <= 5:
        return "favours attraction by controllable features"
    if max(controllable, uncontrollable) < REFERENCE - 5:
        return "favours dilution"
    return "leaves attraction and dilution unresolved"


def gradient_summary(ratios):
    by_seed = {str(seed): {condition: float(ratios[condition, seed]) for condition in CONDITIONS}
               for seed in SEEDS}
    means = {condition: mean(row[condition] for row in by_seed.values()) for condition in CONDITIONS}
    percentages = [100 * row["uncontrollable"] for row in by_seed.values()]
    proximity = (f"Relative to a cube gradient of 100%, the uncontrollable z gradient averaged "
                 f"{100 * means['uncontrollable']:.4g}% across seeds "
                 f"(seed range {min(percentages):.4g}% to {max(percentages):.4g}%).")
    return dict(ratio_by_seed=by_seed, mean_ratio=means, uncontrollable_near_zero_description=proximity)


def report(work, data, job):
    with np.load(data/"cube-triple-play-v0-val.npz") as archive:
        original,actions,final = archive["observations"],archive["actions"],archive["terminals"]
    scale = np.asarray(json.loads((work/"results/distractor_validation.json").read_text())["scale"])
    rows, devices, sensitivity, checkpoints = [],[],[],[]
    scores, ratios = {},{}
    for condition in CONDITIONS:
        z, _, _, starts, lengths, _ = split_features(actions,final,1,condition,scale)
        index,target = anchors(starts,lengths)
        obs = np.column_stack((original[index],z[index]))
        goals = np.column_stack((original[target],z[target]))
        with contextlib.chdir(work/condition):
            for seed in SEEDS:
                records,folder = read_run(CELL,job,seed)
                meta = json.loads((folder.parents[2]/"distractor.json").read_text())
                require(meta["condition"]==condition and meta["seed"]==seed and meta["width"]==49
                        and meta["implementation"]==feature_digest(),meta)
                hw = verify_default(folder)
                require(hw["platform"]==meta["platform"] and hw["gpu_profile"]==meta["profile"],hw)
                devices.append(hw)
                for record in records:
                    checkpoints.append(dict(record,condition=condition))
                counts = [sum(round(50*r[f"task{i}"]) for r in records[1:]) for i in range(1,6)]
                scores[condition,seed] = Fraction(sum(counts)*100,750)
                rows.append(dict(condition=condition,seed=seed,success_pct=float(scores[condition,seed]),
                                 **{f"task{i}_pct":count*100/150 for i,count in enumerate(counts,1)},
                                 platform=hw["platform"],gpu_model=hw["gpu_model"],gpu_profile=hw["gpu_profile"]))
                metrics = gradients(folder,seed,obs,goals,scale,condition)
                ratios[condition,seed] = metrics["ratio"]
                sensitivity.append(metrics)
    hardware = tier_hardware(devices)
    if hardware[0]=="tillicum":
        require(hardware==("tillicum","NVIDIA H200 MIG 1g.18gb","1g.18gb"), hardware)
    differences = [scores[CONDITIONS[0],s]-scores[CONDITIONS[1],s] for s in SEEDS]
    mechanism = [ratios[CONDITIONS[0],s]-ratios[CONDITIONS[1],s] for s in SEEDS]
    ci = interval(mechanism)
    averages = {c:mean(scores[c,s] for s in SEEDS) for c in CONDITIONS}
    difference = mean(differences)
    decision = dict(means_pct={c:float(v) for c,v in averages.items()}, difference_pp=float(difference), interval95_pp=interval(differences),
                    paired_differences_pp=list(map(float,differences)),reading=verdict(difference),
                    uncontrollable_minus_separate_reference_pp=float(averages["uncontrollable"]-REFERENCE),
                    descriptive_reference_reading=descriptive_reading(averages["controllable"], averages["uncontrollable"]),
                    **gradient_summary(ratios),
                    ratio_difference=mean(mechanism),ratio_interval95=ci,
                    ratio_reading="supported" if ci[0]>0 else "opposite direction" if ci[1]<0 else "inconclusive")
    write_once(work/"results/distractor_seed_tasks.csv",rows)
    write_once(work/"results/distractor_checkpoints.csv",checkpoints)
    write_once(work/"results/distractor_gradients.csv",sensitivity)
    immutable(work/"results/distractor_decision.json",decision)
    return decision


def main():
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=("validate","element","report","portable"))
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--index",type=int)
    p.add_argument("--platform")
    p.add_argument("--profile")
    p.add_argument("--job",default=RUN)
    args=p.parse_args()
    work,data=args.work.resolve(),args.data.resolve()
    (work/"results").mkdir(parents=True,exist_ok=True)
    if args.step in ("validate","portable"):
        prepare(work,data)
        require(verify(work,data),"pre-training validation failed; see distractor_validation.json")
    if args.step=="element":
        element(work,data,args.index,args.platform,args.profile)
    if args.step=="portable":
        require(args.platform and args.platform!="tillicum" and args.profile,"portable hardware")
        for index in range(8):
            element(work,data,index,args.platform,args.profile)
    if args.step in ("report","portable"):
        sys.path[:0] = [str(ROOT/"upstream/impls"),str(ROOT/"upstream")]
        print(json.dumps(report(work,data,args.job),indent=2))


if __name__=="__main__":
    main()
