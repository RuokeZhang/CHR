"""Report the prespecified four-seed robot-goal dropout screen."""
import os
from pathlib import Path
from fractions import Fraction
from statistics import mean

from confirm_report import completed, read_run, require, write_once
from robot_screen_submit import ARCHIVES, ARMS
from study_hardware import platform_key, verify_default

SEEDS=range(9,13)
TASKS=range(1,6)
VARIANTS=("robot-dropout-value","robot-dropout-both")


def score(counts,env,arm,seed):
    return Fraction(100*sum(counts[env,arm,seed]),3*5*50)


def decision(triple_gain, reference_gain, wins, scene_gain):
    return (2*triple_gain>=reference_gain, wins>=3, scene_gain>=-3)


def report():
    counts={}
    evidence=[]
    work=Path.cwd()
    fresh=Path("receipts/control-decision").read_text().strip()
    require(fresh in ("fresh","reuse"),fresh)
    for env,group in ARMS.items():
        arms=(*group,"control") if fresh=="fresh" else group
        job=Path(f"receipts/{env}-full.id").read_text().strip()
        successful=completed([job])
        require({f"{job}_{i}" for i in range(4*len(arms))}<=successful,(env,job))
        for seed in SEEDS:
            for arm in (*group,"control"):
                archived=arm=="control" and fresh=="reuse"
                run_job=ARCHIVES[env] if archived else job
                try:
                    if archived:os.chdir(work.parent)
                    rows,folder=read_run(("gciql",env,arm),run_job,seed)
                    if not archived:
                        device=verify_default(folder)
                        require(platform_key(device)==("tillicum","NVIDIA H200 MIG 1g.18gb","1g.18gb"),device)
                        if arm.startswith(("robot-dropout-","hand-drop-")):
                            module=(folder.parents[2]/"gciql_arm.py").read_text()
                            require(f"ARM_MODE = '{arm}'" in module and "from gciql_arm import GCIQLAgent" in (folder.parents[2]/"main.py").read_text(),folder)
                    for row in rows:row.update(platform="tillicum",gpu_model="NVIDIA H200 MIG 1g.18gb")
                    evidence.extend(rows)
                    counts[env,arm,seed]=[sum(round(row[f"task{i}"]*50) for row in rows[1:]) for i in TASKS]
                finally:os.chdir(work)
    prefix=Path("results")
    write_once(prefix/"robot_screen_evaluations.csv",evidence)
    seeds=[]
    for (env,arm,seed),tasks in counts.items():
        success=score(counts,env,arm,seed)
        seeds.append(dict(environment=env,condition=arm,seed=seed,success_pct=float(success),
                          paired_control_pp=float(success-score(counts,env,"control",seed)),
                          paired_arm_drop_both_pp=float(success-score(counts,env,"arm-drop-both",seed)),
                          **{f"task{i}_pct":100*tasks[i-1]/150 for i in TASKS}))
    write_once(prefix/"robot_screen_seeds.csv",seeds)
    def difference(env,arm,ref):
        return mean(score(counts,env,arm,s)-score(counts,env,ref,s) for s in SEEDS)
    reference=difference("triple","arm-drop-both","control")
    outcomes=[]
    for arm in VARIANTS:
        gain=difference("triple",arm,"control")
        scene=difference("scene",arm,"control")
        wins=sum(score(counts,"triple",arm,s)>score(counts,"triple","control",s) for s in SEEDS)
        gain_ok,wins_ok,scene_ok=decision(gain,reference,wins,scene)
        outcomes.append(dict(variant=arm,D_pp=float(reference),required_triple_pp=float(reference/2),triple_gain_pp=float(gain),
                             triple_wins=wins,scene_gain_pp=float(scene),triple_vs_arm_drop_both_pp=float(difference("triple",arm,"arm-drop-both")),
                             scene_vs_arm_drop_both_pp=float(difference("scene",arm,"arm-drop-both")),gain_ok=gain_ok,wins_ok=wins_ok,
                             scene_ok=scene_ok,passed=all((gain_ok,wins_ok,scene_ok))))
    write_once(prefix/"robot_screen_decisions.csv",outcomes)
    print("# Robot-goal dropout development results\n")
    print(f"Seeds 9–12. Triple D = {float(reference):.2f} pp. Required recovery = {float(reference/2):.2f} pp.\n")
    print("| Variant | Triple gain (pp) | Triple wins | Scene gain (pp) | Pass |\n|---|---:|---:|---:|---|")
    for row in outcomes:
        print(f"| {row['variant']} | {row['triple_gain_pp']:+.2f} | {row['triple_wins']}/4 | {row['scene_gain_pp']:+.2f} | {row['passed']} |")
    print("\n| Environment | Condition | Success % | vs. control (pp) | vs. arm-drop-both (pp) | T1 | T2 | T3 | T4 | T5 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for env,arms in ARMS.items():
        for arm in ("control",*arms):
            group=[r for r in seeds if r["environment"]==env and r["condition"]==arm]
            fields=["success_pct","paired_control_pp","paired_arm_drop_both_pp",*[f"task{i}_pct" for i in TASKS]]
            print("| "+" | ".join([env,arm,*[f"{mean(r[k] for r in group):.2f}" for k in fields]])+" |")
    winners=[r["variant"] for r in outcomes if r["passed"]]
    print("\n"+("Recommend separate fresh-seed confirmation for "+", ".join(winners)+". Approval is required before launch."
                  if winners else "Neither variant passed. The dropout compromise failed this development screen. Stop this line."))


if __name__=="__main__":
    report()
