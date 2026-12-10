"""Preregistered refined-goal endpoints. Run in refined-v1 after each complete tier."""
import argparse
from pathlib import Path
from statistics import mean, stdev

from study_hardware import tier_hardware, verify_default
from confirm_report import completed, holm, invariance, paired, read_run, receipt, require, write_once

SEEDS = range(33, 41)
ENVS = ("triple", "scene", "double", "puzzle-4x4")
ARMS = ("control", "arm-drop-both", "joints-drop-value", "joints-drop-both")
TIERS = {1: [("gciql", e, a) for e in ENVS[:2] for a in ARMS],
         2: [("gciql", e, a) for e in ENVS[2:] for a in ARMS],
         3: [("gcivl", e, a) for e in ENVS for a in ARMS]}
XLA = "--xla_gpu_deterministic_ops=true --xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0"
WORKSPACE = ":4096:8"
FIELDS = ("overall", "task1", "task2", "task3", "task4", "task5")
SECONDARY = ([("gciql", e, "joints-drop-both", "control") for e in ENVS[2:]]
             + [("gciql", e, "joints-drop-value", "control") for e in ENVS]
             + [("gciql", e, "joints-drop-both", "arm-drop-both") for e in ENVS[:2]]
             + [("gcivl", e, a, "control") for e in ENVS for a in ARMS[2:]])


def primary_decision(triple, scene):
    return triple["low_pp"] > 0, scene["low_pp"] > -3


def full_job(cell, seed, original_job):
    retry = receipt(cell, f"retry-{seed}")
    if not retry.exists():
        return original_job
    job = retry.read_text().strip()
    require(job.isdigit() and job != original_job, retry)
    return job


def collect(tier, tiers=None, seeds=None, only_tier=False):
    tiers = TIERS if tiers is None else tiers
    seeds = SEEDS if seeds is None else seeds
    levels = [tier] if only_tier else range(1, tier + 1)
    cells = [cell for level in levels for cell in tiers[level]]
    hardware = {cell: [] for cell in cells}
    jobs = {cell: receipt(cell, "full").read_text().strip() for cell in cells}
    require(len(set(jobs.values())) == len(cells) and all(x.isdigit() for x in jobs.values()), "receipts")
    runs = {(cell, seed): full_job(cell, seed, jobs[cell]) for cell in cells for seed in seeds}
    if not Path("receipts/standalone").exists():
        keys = {f"{runs[cell, seed]}_{i}" for cell in cells for i, seed in enumerate(seeds)}
        require(keys <= completed(runs.values()), "Slurm completion")
    evaluations, folders, scores = [], {}, {}
    for cell in cells:
        scores[cell] = []
        for seed in seeds:
            job = runs[cell, seed]
            rows, folder = read_run(cell, job, seed)
            device = verify_default(folder)
            hardware[cell].append(device)
            for row in rows:
                row.update({key:device[key] for key in ("platform","gpu_model","gpu_profile")})
            scores[cell].append([mean(row[key] for row in rows[1:]) for key in FIELDS])
            folders[cell, seed] = folder
            if cell in tiers[tier]:
                evaluations.extend(rows)
    for level in levels:
        tier_hardware([device for cell in tiers[level] for device in hardware[cell]])
    return evaluations, folders, scores


def contrast(scores, learner, env, arm, ref):
    return dict(learner=learner, environment=env, condition=arm, reference=ref,
                **paired(scores[learner, env, arm], scores[learner, env, ref], SEEDS))


def secondary(scores, final):
    available = [key for key in SECONDARY if key[:3] in scores]
    rows = [contrast(scores, *key) for key in available]
    if final:
        # Missing budget-limited tests cannot reject. Keep all 16 Holm slots.
        adjusted = holm([r["p"] for r in rows] + [1.] * (len(SECONDARY) - len(rows)))
        for row, probability in zip(rows, adjusted):
            row["holm_p"] = probability
    return rows


def differences_table(rows):
    print("| Learner | Environment | Treatment − reference | Mean pp [95% CI] | Wins | Two-sided p vs zero | Holm p |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        adjusted = format(row["holm_p"], ".5g") if "holm_p" in row else "—"
        print(f"| {row['learner']} | {row['environment']} | {row['condition']} − {row['reference']} | "
              f"{row['mean_pp']:+.2f} [{row['low_pp']:+.2f}, {row['high_pp']:+.2f}] | "
              f"{row['wins']}/8 | {row['p']:.5g} | {adjusted} |")


def report(tier, only_tier=False):
    budget = 3 if only_tier else int(Path("receipts/funded-tiers").read_text().strip())
    require(1 <= tier <= budget <= 3, "funded tiers")
    evaluations, folders, scores = collect(tier, only_tier=only_tier)
    pairs = list(dict.fromkeys(cell[:2] for cell in TIERS[tier]))
    checks = invariance(folders, pairs, SEEDS, "joints-drop-value", "joints-drop-both")
    prefix = Path(f"results/refined_v1_tier{tier}")
    write_once(Path(f"{prefix}_evaluations.csv"), evaluations)
    write_once(Path(f"{prefix}_invariance.csv"), checks)
    if tier == 1:
        primary = [contrast(scores, "gciql", env, "joints-drop-both", "control") for env in ENVS[:2]]
        passed = primary_decision(*primary)
        write_once(Path(f"{prefix}_primary.csv"), primary)
        print("### Primary results\n")
        differences_table(primary)
        print(f"\nP1 superiority on Triple {'passed' if passed[0] else 'did not pass'}. "
              f"P2 non-inferiority on Scene {'passed' if passed[1] else 'did not pass'} (margin −3.0 pp). "
              f"The joint method claim {'passed' if all(passed) else 'did not pass'}.")
    if tier == budget and not only_tier:
        family = secondary(scores, final=True)
        write_once(Path(f"{prefix}_secondary.csv"), family)
        print(f"\n### Secondary family\n\n{len(family)} of 16 planned contrasts were estimable. "
              "The adjustment retains all 16 planned tests.\n")
        differences_table(family)
    print(f"\n### Tier {tier} descriptive results\n")
    descriptive = [contrast(scores, agent, env, "arm-drop-both", "control") for agent, env in pairs if agent == "gciql"]
    if descriptive:
        write_once(Path(f"{prefix}_descriptive.csv"), descriptive)
        differences_table(descriptive)
    print("\n| Learner | Environment | Condition | Success % (SD) | T1 | T2 | T3 | T4 | T5 |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cell in TIERS[tier]:
        overall, *tasks = zip(*scores[cell])
        print("| " + " | ".join([*cell, f"{100*mean(overall):.2f} ({100*stdev(overall):.2f})",
                                  *[f"{100*mean(task):.2f}" for task in tasks]]) + " |")
    for agent, env in pairs:
        subset = [r for r in checks if (r["agent"], r["environment"]) == (agent, env)]
        matches, total = (sum(r[k] for r in subset) for k in ("matches", "total"))
        print(f"\n{agent.upper()} {env} had {matches:,}/{total:,} exact paired training records. "
              + ("The fixed-critic interpretation is unavailable." if matches != total else "All logged pairs agreed."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=int, choices=TIERS, required=True)
    report(parser.parse_args().tier)
