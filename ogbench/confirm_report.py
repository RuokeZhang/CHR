"""Frozen seed-level analysis for confirm-v1. Run from the Slurm submission directory."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess

from scipy.stats import t

SEEDS = range(17, 25)
STEPS = (100000, 800000, 900000, 1000000)
ENVIRONMENTS = ("triple", "double", "scene", "puzzle-4x4")
PAIRS = [(agent, env) for agent in ("gciql", "gcivl") for env in ENVIRONMENTS]
TIERS = {
    1: [(*PAIRS[0], arm) for arm in ("control", "arm-drop-value")],
    2: [(*pair, arm) for pair in PAIRS[1:] for arm in ("control", "arm-drop-value")],
    3: [(*pair, "arm-drop-both") for pair in PAIRS],
    4: [(agent, env, arm) for agent, env in PAIRS if env != "puzzle-4x4"
        for arm in ("oraclerep-fixed", "her-task") if agent == "gciql" or arm == "oraclerep-fixed"],
}


def receipt(cell, stage):
    return Path("receipts") / ("-".join((*cell, stage)) + ".id")


def completed(job_ids):
    output = subprocess.check_output(
        ["sacct", "-XnP", "--array", "-j", ",".join(sorted(set(job_ids))),
         "-o", "JobID%60,State,ExitCode"], text=True)
    return {job for job, state, code in (line.split("|") for line in output.splitlines())
            if state == "COMPLETED" and code == "0:0"}


def require(condition, detail):
    if not condition:
        raise ValueError(f"Incomplete or invalid confirmation evidence at {detail}")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_run(cell, job, seed, smoke=False):
    agent, env, arm = cell
    root = Path("runs") / f"confirm-{job}" / f"seed-{seed}" / arm
    folder, = root.glob(f"dummy/{env}/*/flags.json")
    flags = json.loads(folder.read_text())
    folder = folder.parent
    steps = (10,) if smoke else STEPS
    require((folder / f"params_{steps[-1]}.pkl").stat().st_size > 0, folder)
    dataset = ("cube-" if env in ("double", "triple", "quadruple") else "") + env + "-play"
    dataset += "-oraclerep-v0" if arm == "oraclerep-fixed" else "-v0"
    config = flags["agent"]
    require(flags["seed"] == seed and flags["train_steps"] == steps[-1] and flags["env_name"] == dataset
            and flags["eval_episodes"] == (1 if smoke else 50) and flags.get("eval_tasks") == (1 if smoke else None)
            and config["agent_name"] == agent and config["batch_size"] == 1024, folder)
    if agent == "crl":
        required = dict(actor_loss="ddpgbc", alpha=3., lr=.0003, discount=.99, layer_norm=True,
                        latent_dim=512, actor_hidden_dims=[512]*3, value_hidden_dims=[512]*3,
                        value_p_curgoal=0., value_p_trajgoal=1., value_p_randomgoal=0., value_geom_sample=True,
                        actor_p_curgoal=0., actor_p_trajgoal=1., actor_p_randomgoal=0., actor_geom_sample=False,
                        const_std=True, discrete=False, encoder=None, dataset_class="GCDataset")
        require(all(config[k] == v for k, v in required.items()), folder)
    else:
        require(config["alpha"] == (1 if agent == "gciql" else 10) and config["expectile"] == .9, folder)
    entry = (root / "main.py").read_text()
    require("env.reset(seed=1000000 + 100 * FLAGS.seed + i // 100000)" in entry, root)
    if arm.startswith(("arm-drop-", "joints-drop-", "robot-dropout-", "hand-drop-")):
        require(f"ARM_MODE = '{arm}'" in (root / "gciql_arm.py").read_text(), root)
        module = {"gciql": "gciql_arm", "gcivl": "gcivl_goal", "crl": "crl_goal"}[agent]
        require(f"from {module} import" in entry, root)
    if arm == "oraclerep-fixed":
        require("from oracle_dataset import" in entry and "from oracle_evaluation import" in entry, root)
    if arm == "her-task":
        require("from gciql_her_task import" in entry, root)
    rows = read_csv(folder / "eval.csv")
    require(tuple(int(row["step"]) for row in rows) == steps, folder)
    records = []
    for row in rows:
        tasks = sorted(key for key in row if key.startswith("evaluation/task") and key.endswith("_success"))
        require(len(tasks) == (1 if smoke else 5), folder)
        values = [float(row[key]) for key in tasks]
        require(all(key.startswith(f"evaluation/task{index}_") for index, key in enumerate(tasks, 1)), folder)
        require(all(0 <= value <= 1 and math.isclose(value * flags["eval_episodes"],
                    round(value * flags["eval_episodes"]), abs_tol=1e-7) for value in values), folder)
        require(math.isclose(mean(values), float(row["evaluation/overall_success"]), abs_tol=1e-8), folder)
        records.append(dict(agent=agent, environment=env, condition=arm, job=job, seed=seed, step=int(row["step"]),
                            overall=mean(values), **{f"task{i}": value for i, value in enumerate(values, 1)}))
    return records, folder


def collect(tier):
    cells = [cell for number in range(1, tier + 1) for cell in TIERS[number]]
    jobs = {cell: receipt(cell, "full").read_text().strip() for cell in cells}
    require(len(set(jobs.values())) == len(cells) and all(job.isdigit() for job in jobs.values()), "job IDs")
    successful = completed(jobs.values())
    missing = [f"{job}_{index}" for job in jobs.values() for index in range(len(SEEDS))
               if f"{job}_{index}" not in successful]
    require(not missing, missing)
    records, folders, scores = [], {}, {}
    for cell, job in jobs.items():
        scores[cell] = []
        for seed in SEEDS:
            rows, folders[cell, seed] = read_run(cell, job, seed)
            if cell in TIERS[tier]:
                records.extend(rows)
            scores[cell].append([mean(row[key] for row in rows[1:])
                                 for key in ("overall", "task1", "task2", "task3", "task4", "task5")])
    return records, folders, scores


def paired(first, second, seeds=SEEDS):
    delta = [round(100 * (left[0] - right[0]), 12) for left, right in zip(first, second, strict=True)]
    require(len(delta) == 8, "seed pairs")
    center = mean(delta)
    error = stdev(delta) / math.sqrt(len(delta))
    margin = t.ppf(.975, 7) * error
    probability = 2 * t.sf(abs(center) / error, 7) if error else float(center == 0)
    return dict(mean_pp=center, low_pp=center-margin, high_pp=center+margin, wins=sum(x > 0 for x in delta),
                p=float(probability), **{f"seed_{seed}_pp": value for seed, value in zip(seeds, delta)})


def holm(probabilities):
    adjusted = [0.] * len(probabilities)
    running = 0.
    for rank, index in enumerate(sorted(range(len(probabilities)), key=probabilities.__getitem__)):
        running = max(running, (len(probabilities) - rank) * probabilities[index])
        adjusted[index] = min(1., running)
    return adjusted


def invariance(folders, pairs=PAIRS, seeds=SEEDS, value_arm="arm-drop-value", both_arm="arm-drop-both"):
    checks = []
    for agent, env in pairs:
        fields = ["training/value/value_loss", "training/critic/critic_loss" if agent == "gciql" else "training/actor/adv"]
        for seed in seeds:
            logs = [read_csv(folders[(agent, env, arm), seed] / "train.csv")
                    for arm in (value_arm, both_arm)]
            for log in logs:
                require([int(row["step"]) for row in log] == list(range(5000, 1000001, 5000)), (agent, env, seed))
            matches = sum(all(math.isfinite(float(left[field])) and left[field] == right[field] for field in fields)
                          for left, right in zip(*logs))
            checks.append(dict(agent=agent, environment=env, seed=seed, matches=matches, total=len(logs[0])))
    return checks


def write_once(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.exists():
        require(path.read_text() == stream.getvalue(), path)
    else:
        with path.open("x") as output:
            output.write(stream.getvalue())


def report(tier):
    records, folders, scores = collect(tier)
    checks = invariance(folders) if tier == 3 else []
    lines = ["### " + {1: "Primary result", 2: "Secondary outcomes before family correction",
                        3: "Secondary tests and training invariance", 4: "Matched context"}[tier], "",
             "Overall success is mean ± sample SD across seeds. T1–T5 are mean success rates in benchmark order (%).", "",
             "| Learner | Environment | Condition | Overall (%) | T1 | T2 | T3 | T4 | T5 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cell in TIERS[tier]:
        overall, *tasks = zip(*scores[cell])
        values = [f"{100*mean(overall):.2f} ± {100*stdev(overall):.2f}", *[f"{100*mean(task):.2f}" for task in tasks]]
        lines.append("| " + " | ".join([*cell, *values]) + " |")
    contrasts = []
    if tier in (1, 3):
        for agent, env, treatment in TIERS[tier] if tier == 1 else TIERS[2] + TIERS[3]:
            if treatment == "control":
                continue
            reference = "control" if treatment == "arm-drop-value" else "arm-drop-value"
            result = paired(scores[agent, env, treatment], scores[agent, env, reference])
            contrasts.append(dict(agent=agent, environment=env, treatment=treatment, reference=reference, **result))
        require(len(contrasts) == (1 if tier == 1 else 15), "contrast family")
        if tier == 3:
            for row, adjusted in zip(contrasts, holm([row["p"] for row in contrasts])):
                row["holm_p"] = adjusted
        lines += ["", "| Learner | Environment | Difference | Mean pp [unadjusted 95% CI] | Wins | Two-sided p | Holm p |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for row in contrasts:
            correction = f"{row['holm_p']:.5g}" if tier == 3 else "—"
            lines.append(f"| {row['agent']} | {row['environment']} | {row['treatment']} − {row['reference']} | "
                         f"{row['mean_pp']:+.2f} [{row['low_pp']:+.2f}, {row['high_pp']:+.2f}] | "
                         f"{row['wins']}/8 | {row['p']:.5g} | {correction} |")
        if tier == 1:
            lines += ["", "H1 is supported." if contrasts[0]["low_pp"] > 0 else "H1 is not supported."]
        else:
            for agent in ("gciql", "gcivl"):
                subset = [check for check in checks if check["agent"] == agent]
                lines += ["", f"{agent.upper()} matched exactly on {sum(row['matches'] for row in subset):,} "
                          f"of {sum(row['total'] for row in subset):,} paired training records."]
            if any(row["matches"] != row["total"] for row in checks):
                lines += ["", "**Invariance failed. Investigate before attributing changes to the actor input.**"]
    if tier == 2:
        lines += ["", "Inference waits for the complete family of 15 secondary comparisons in Tier 3."]
    if tier == 4:
        lines += ["", "Context only. No significance tests were performed."]
    Path("results").mkdir(exist_ok=True)
    for suffix, rows in [("evaluations", records), ("paired", contrasts), ("invariance", checks)]:
        if rows:
            path = Path(f"results/confirm_v1_tier{tier}_{suffix}.csv")
            write_once(path, rows)
            lines += ["", f"[{suffix.title()}]({path})"]
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", required=True, type=int, choices=TIERS)
    report(parser.parse_args().tier)
