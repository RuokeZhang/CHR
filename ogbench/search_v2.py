"""A serial, resumable proposer with parallel seed arrays on Tillicum."""
import csv
from datetime import datetime
import difflib
import fcntl
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time

from search_v2_agent import FUNCTIONS, PROTOCOL, Rejected, check_expression, render, verify

ROOT = Path("search")
RUNNER = "/gpfs/projects/stf/cutecat/cooking/env/bin/python3"
CODEX = "/gpfs/projects/stf/cutecat/partnr/tools/codex"
FIELDS = ("parent", "hypothesis", "mechanism", "justification", "prediction", "diagnostic", "goal", "hit")
LIMIT = 30


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def record(history, message):
    history["updated"] = stamp()
    history["status"] = message
    save(ROOT / "history.json", json.dumps(history, indent=2, allow_nan=False) + "\n")
    with (ROOT / "STATUS.md").open("a") as log:
        print(f"- {history['updated']}  {message}", file=log)
    print(history["updated"], message, flush=True)


def validate(proposal, entries):
    if not isinstance(proposal, dict) or set(proposal) != set(FIELDS):
        raise ValueError("Invalid proposal fields")
    for field in FIELDS:
        value = proposal[field]
        if field == "prediction":
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("Invalid predicted score")
        elif not isinstance(value, str) or len(value) > 1000 or (not value.strip() and field not in ("hit", "justification")):
            raise ValueError(f"Invalid {field}")
    parent = entries[proposal["parent"]]
    proposal["goal"] = check_expression(proposal["goal"])
    if proposal["hit"]:
        proposal["hit"] = check_expression(proposal["hit"])
    if any(all(row[key] == proposal[key] for key in ("goal", "hit")) for row in entries.values()):
        raise ValueError("Duplicate proposal")
    if all(parent[key] != proposal[key] for key in ("goal", "hit")) and not proposal["justification"].strip():
        raise ValueError("Two edits with no written justification")


def install(history, name, proposal):
    directory = ROOT / name
    directory.mkdir(exist_ok=True)
    files = render(proposal["goal"], proposal["hit"])
    for filename, source in files.items():
        save(directory / filename, source)
    verify(directory, proposal)
    if "parent" in proposal:
        parent = history["entries"][proposal["parent"]]
        previous = render(parent["goal"], parent["hit"])
        proposal["diff"] = "".join("".join(difflib.unified_diff(
            previous.get(key, "").splitlines(True), files.get(key, "").splitlines(True),
            proposal["parent"] + "/" + key, name + "/" + key, n=1)) for key in sorted(previous.keys() | files.keys()))
    history["entries"][name] = proposal


def start():
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "history.json"
    if path.exists():
        return json.loads(path.read_text())
    history = dict(entries={}, jobs={}, promotions=[], misses=0, stopped="", created=stamp())
    for name, goal in [("R0", "goal"), ("R1", "zero_arm(goal)")]:
        install(history, name, dict(goal=goal, hit="", hypothesis="Full goals" if name == "R0" else "Remove robot entries from critic goals"))
    record(history, "A | Frozen references prepared. Waiting for an idle slice for the unmodified smoke test.")
    return history


def propose(history, feedback):
    schema = {"type": "object", "additionalProperties": False, "required": list(FIELDS),
              "properties": {key: {"type": "number" if key == "prediction" else "string"} for key in FIELDS}}
    schema_path = ROOT / "schema.json"
    save(schema_path, json.dumps(schema))
    screen = ROOT / "screen.md"
    context = screen.read_text() if screen.is_file() else "Still pending."
    prompt = f"""Use only this prompt. Do not use tools. Produce one original proposal in English for an
offline state-based Cube Double GCIQL experiment. Read ALL prior results, diagnostics and diffs.
Scores are fractions, five tasks in order: single pick/place, double pick/place 1 and 2, swap, stack.
400k updates, seeds 1-4, five tasks x 20 episodes, score at 400k. Goal: beat the higher reference
by 0.04 with >=3 paired wins. Prior work found filtering the critic goals mattered more than
actor-only filtering. Long-lived nuisance features can defeat a persistence rule. Interpret the last
result. Name one falsifiable hypothesis, its single mechanism relative to an existing parent (R0,
R1 or round-NN), a numeric predicted score in [0,1], and a directional prediction for a named
task, V mean or value loss. Use justification only to explain necessary coupled edits. Do not
duplicate an earlier proposal. Prefer meaningful changes of mechanism over tiny parameter sweeps.
No environment knowledge beyond the robot/world split, no manually chosen coordinates, object
count, grouping, privileged state, success predicate, held-out data or evaluation inputs.
Only two editable expressions. goal returns a full-width critic goal at current/next and actor-Q
calls. Raw actor inputs and current observations stay fixed. hit is empty or an additional soft
success of shape (batch,1) clipped to [0,1], scaling both the original negative reward and mask by
1-hit. Keep the unchanged expression identical to its parent. Available arrays: state, goal, noise
(standard normal), uniform (0 to 1), all batch by width. Training-only per-feature vectors:
motion = mean absolute within-episode one-step change, center = mean, spread = standard deviation.
Numeric literals, + - * / comparisons and these functions with arities {FUNCTIONS}. zero_arm(x)
zeros robot entries on a matrix or vector. world_mean(x) and world_rms(x) reduce over world
features only and keep the last dimension. where, clip, absolute etc. are elementwise. No indices,
attributes, strings, pow, comments or imports. Use safe denominators. One short Python expression
per field, max 600 characters and 110 AST nodes. Examples of possible mechanisms include
data-adaptive weighting, stochastic critic bottlenecks, relative representations or soft matching.
Context only, never copy task indices from this: {context}
Previous checker rejection to fix, if any: {feedback}
Full history: {json.dumps(history, separators=(',', ':'))}"""
    answer = ROOT / "answer.json"
    answer.unlink(missing_ok=True)
    command = [CODEX, "exec", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-m", "gpt-6.2-astra",
               "-c", 'model_reasoning_effort="xhigh"', "--output-schema", str(schema_path), "-o", str(answer), "-"]
    with (ROOT / "proposer.log").open("w") as log:
        subprocess.run(command, input=prompt, text=True, stdout=log, stderr=log, check=True, timeout=900)
    return json.loads(answer.read_text())


class SchedulerUnavailable(RuntimeError):
    pass


def output(*args):
    try:
        return subprocess.check_output(args, text=True, timeout=50).strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        if args[0] not in ("squeue", "sacct", "sinfo", "scontrol"):
            raise
        raise SchedulerUnavailable(args[0]) from error


def available():
    waiting = output("squeue", "-hp", "gpu-h200-mig", "-t", "PD", "-o", "%R")
    if any("Dependency" not in reason and "JobHeld" not in reason for reason in waiting.splitlines()):
        return 0
    free = 0
    for node in output("sinfo", "-hN", "-p", "gpu-h200-mig", "-o", "%N").splitlines():
        info = output("scontrol", "show", "node", node)
        if not re.search(r"State=(IDLE|MIXED)\s", info):
            continue
        def gpu_count(key):
            line = next(line for line in info.splitlines() if line.lstrip().startswith(key + "="))
            count = re.search(r"gres/gpu=(\d+)", line)
            return int(count[1]) if count else 0
        free += min(gpu_count("CfgTRES") - gpu_count("AllocTRES"),
                    int(re.search(r"CPUTot=(\d+)", info)[1]) - int(re.search(r"CPUAlloc=(\d+)", info)[1]),
                    (int(re.search(r"RealMemory=(\d+)", info)[1]) - int(re.search(r"AllocMem=(\d+)", info)[1])) // (28 * 1024))
    return free


def submit(history, key, protocol, tasks):
    if (ROOT / "STOP").exists():
        return
    assert len(tasks) <= 8 and all(job.get("complete") for job in history["jobs"].values())
    for name, seed in tasks:
        verify(ROOT / name, history["entries"][name])
        assert seed in (range(5, 9) if protocol == "promotion" else range(1, 5))
    if available() < len(tasks):
        status = f"{key} | Waiting for {len(tasks)} idle MIG slices behind existing work."
        if history["status"] != status:
            record(history, status)
        return
    job = dict(protocol=protocol, tasks=tasks, submitted=stamp())
    history["jobs"][key] = job
    record(history, f"{key} | Submitting {len(tasks)} {protocol} tasks.")
    wall = {"smoke": "00:12:00", "screen": "01:50:00", "promotion": "03:30:00"}[protocol]
    command = ["sbatch", "--parsable", "--array=0-" + str(len(tasks)-1), "-J", "ogv2-" + key,
               "-t", wall, "worker.sh", key]
    job["id"] = output(*command).split(";")[0]
    if not job["id"].isdigit():
        raise ValueError("Unknown submission status")
    record(history, f"{key} | Slurm {job['id']} submitted for {protocol}.")


def accounting(job):
    rows = output("sacct", "-XnP", "-j", job["id"], "-o", "JobID%60,State,ExitCode,ElapsedRaw").splitlines()
    elapsed = {}
    for line in rows:
        item, state, code, seconds = line.split("|")
        if state in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED"):
            continue
        if state != "COMPLETED" or code != "0:0":
            raise ValueError(f"Slurm {item} ended {state} {code}")
        elapsed[int(item.split("_")[1])] = int(seconds)
    return elapsed


def read_run(directory, seed, protocol, seconds):
    flags, = directory.glob("*/double/*/flags.json")
    config = json.loads(flags.read_text())
    budget, steps, episodes = PROTOCOL[protocol]
    assert (config["seed"], config["train_steps"], config["env_name"], config["eval_episodes"]) == (
        seed, budget, "cube-double-play-v0", episodes)
    assert config["eval_tasks"] == (1 if protocol == "smoke" else None)
    assert config["agent"]["agent_name"] == "gciql" and config["agent"]["alpha"] == 1.0
    assert config["agent"]["expectile"] == 0.9 and config["agent"]["batch_size"] == 1024
    assert (flags.parent / f"params_{budget}.pkl").is_file()
    with flags.with_name("train.csv").open() as stream:
        training = {int(row["step"]): row for row in csv.DictReader(stream)}
    with flags.with_name("eval.csv").open() as stream:
        evaluation = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in evaluation] == steps
    results = []
    for row in evaluation:
        step = int(row["step"])
        tasks = {key[11:]: float(value) for key, value in row.items() if key.startswith("evaluation/task")}
        assert len(tasks) == (1 if protocol == "smoke" else 5) and all(0 <= x <= 1 for x in tasks.values())
        overall = float(row["evaluation/overall_success"])
        assert math.isclose(statistics.mean(tasks.values()), overall, abs_tol=1e-8)
        loss, value = [float(training[step]["training/value/" + key]) for key in ("value_loss", "v_mean")]
        assert all(math.isfinite(x) for x in (loss, value))
        results.append(dict(step=step, tasks=tasks, overall=overall, value_loss=loss, v_mean=value))
    return dict(seed=seed, wall_seconds=seconds, evaluations=results)


def summarize(runs, protocol):
    assert len(runs) == 4
    runs.sort(key=lambda run: run["seed"])
    scores = [statistics.mean(e["overall"] for e in run["evaluations"] if protocol == "promotion" or e["step"] == 400000)
              for run in runs]
    return dict(score=statistics.mean(scores), scores=scores, runs=runs)

def finish(history, key):
    job = history["jobs"][key]
    if "id" not in job:
        # A disconnect between sbatch and the receipt must never cause duplicate submission.
        ids = output("sacct", "-XnP", "--name=ogv2-" + key, "-S", job["submitted"][:19], "-o", "JobID%60")
        matches = {row.split("_")[0] for row in ids.splitlines() if row}
        if len(matches) != 1:
            raise ValueError(f"Could not uniquely reconcile {key}: {sorted(matches)}")
        job["id"] = matches.pop()
        record(history, f"{key} | Recovered Slurm ID {job['id']}.")
    elapsed = accounting(job)
    if len(elapsed) < len(job["tasks"]):
        if len(elapsed) != job.get("finished", 0):
            job["finished"] = len(elapsed)
            record(history, f"{key} | Slurm {job['id']} completed {len(elapsed)}/{len(job['tasks'])}.")
        return False
    protocol = job["protocol"]
    runs = {}
    for index, (name, seed) in enumerate(job["tasks"]):
        directory = Path("runs") / job["id"] / str(index)
        runs.setdefault(name, []).append(read_run(directory, seed, protocol, elapsed[index]))
    job.update(complete=True, seconds=sum(elapsed.values()))
    for name, group in runs.items():
        entry = history["entries"][name]
        entry[protocol] = group[0] if protocol == "smoke" else summarize(group, protocol)
    if key == "C-references":
        history["baseline"] = max(("R0", "R1"), key=lambda name: history["entries"][name]["screen"]["score"])
        history["best"] = history["entries"][history["baseline"]]["screen"]["score"]
    elif protocol == "screen":
        decide(history, name)
    scores = " ".join(f"{name}={history['entries'][name][protocol]['score']:.2%}" for name in runs if protocol != "smoke")
    record(history, f"{key} | Slurm {job['id']} complete. {scores}".rstrip())
    return True


def decide(history, name):
    entries = history["entries"]
    baseline = entries[history["baseline"]]["screen"]
    entry = entries[name]
    result = entry["screen"]
    entry["wins"] = sum(x > y + 1e-10 for x, y in zip(result["scores"], baseline["scores"]))
    entry["gain"] = result["score"] - baseline["score"]
    history["best"] = max(history["best"], result["score"])
    history["misses"] = history["misses"] + 1 if result["score"] < history["best"] - .02 - 1e-10 else 0
    if entry["gain"] + 1e-10 >= .04 and entry["wins"] >= 3:
        if len(history["promotions"]) < 4:
            history["promotions"].append(name)
            entry["decision"] = "Promote"
        else:
            entry["decision"] = "Promotion cap"
    else:
        entry["decision"] = "Screen only"


def stop_reason(history):
    if (ROOT / "STOP").exists():
        return "STOP file"
    if history["misses"] >= 6:
        return "Six consecutive rounds more than two points below the best"
    if len(history["entries"]) - 2 >= LIMIT:
        return "30 candidates"
    return ""


def next_job(history):
    entries = history["entries"]
    for name in ("R0", "R1"):
        if "smoke" not in entries[name]:
            return "A-" + name, "smoke", [(name, 1)]
    if "baseline" not in history:
        return "C-references", "screen", [(name, seed) for seed in range(1, 5) for name in ("R0", "R1")]
    for name in history["promotions"]:
        if "promotion" not in entries[name]:
            names = [name] if "promotion" in entries["R1"] else ["R1", name]
            return "D-promote-" + name, "promotion", [(item, seed) for seed in range(5, 9) for item in names]
    if stop_reason(history):
        return None
    name = list(entries)[-1]
    if "screen" in entries[name]:
        name = f"round-{len(entries)-1:02d}"
        feedback = history.get("retry", "")
        record(history, f"D | Requesting {name} from Astra." if not feedback else f"D | One checker retry for {name}.")
        proposal = propose(history, feedback)
        try:
            validate(proposal, entries)
            install(history, name, proposal)
        except Rejected as error:
            if feedback:
                raise
            history["retry"] = str(error)
            record(history, f"D | {name} rejected by checker. {error}")
            return next_job(history)
        history.pop("retry", None)
        record(history, f"D | {name} checked. {proposal['hypothesis']}")
    if "smoke" not in entries[name]:
        return "D-test-" + name, "smoke", [(name, 1)]
    return "D-screen-" + name, "screen", [(name, seed) for seed in range(1, 5)]


def report(history):
    rows = []
    lines = ["# Cube Double development search", "",
             "GCIQL uses full current observations and a raw actor goal. Candidates can alter critic goals or hindsight matches using training data and the robot/world split. The search uses no task mask. Each screen evaluates five tasks with 20 episodes at 200k and 400k updates on seeds 1–4. Rank by mean 400k success. Promote a gain of at least four percentage points with three or more paired wins over the better reference. At most four promotions use seeds 5–8 and 50 episodes per task at 800k, 900k and 1M. Promotion scores average those checkpoints within seed. All seeds are development seeds.", "",
             "The controller runs one candidate per round, up to 30. It stops after six consecutive rounds more than two points below the best, an invalid or duplicate proposal, an unresolved checker rejection, an unexplained run failure or a STOP file. No confirmation or transfer is authorized.", ""]
    entries = history["entries"]
    if "baseline" in history:
        winner = history["baseline"]
        lines.append(f"R0 {entries['R0']['screen']['score']:.2%}, R1 {entries['R1']['screen']['score']:.2%}. B = {winner} ({entries[winner]['screen']['score']:.2%}).")
    lines += ["", "| Run | Hypothesis | Screen | Wins vs B | Decision | Promotion |",
              "| --- | --- | ---: | ---: | --- | ---: |"]
    for name, entry in entries.items():
        score = lambda key: f"{entry[key]['score']:.2%}" if key in entry else "—"
        hypothesis = entry["hypothesis"].replace("|", "/").replace("\n", " ")
        wins = str(entry["wins"]) + "/4" if "wins" in entry else "—"
        decision = entry.get("decision", "Reference" if name in ("R0", "R1") else "Pending")
        lines.append(f"| {name} | {hypothesis} | {score('screen')} | {wins} | {decision} | {score('promotion')} |")
        for phase in ("screen", "promotion"):
            if phase not in entry:
                continue
            for run in entry[phase]["runs"]:
                for item in run["evaluations"]:
                    rows.append(dict(name=name, protocol=phase, seed=run["seed"], step=item["step"],
                                     **item["tasks"], overall=item["overall"], value_loss=item["value_loss"],
                                     v_mean=item["v_mean"], run_wall_seconds=run["wall_seconds"]))
    if rows:
        with (ROOT / "results.tmp").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (ROOT / "results.tmp").replace(ROOT / "results.csv")
    hours = sum(job.get("seconds", 0) for job in history["jobs"].values()) / 3600
    lines += ["", f"Recorded jobs used {hours:.3f} MIG slice-hours, including smoke tests and recorded failures. Each array task requested one slice. Job IDs, mechanism changes, diagnostics and predictions are in the history.", ""]
    for job in history["jobs"].values():
        if "failure" in job:
            lines.append(f"Smoke job {job['id']} failed. {job['failure']}")
    if history["stopped"]:
        lines.append("Stopped. " + history["stopped"] + ".")
        promoted = [name for name in history["promotions"] if "promotion" in entries[name]]
        if promoted:
            best = max(promoted, key=lambda name: entries[name]["promotion"]["score"])
            delta = entries[best]["promotion"]["score"] - entries["R1"]["promotion"]["score"]
            lines.append(f"Best promotion {best} minus R1 was {100*delta:+.2f} pp.")
            if delta > 0:
                lines.append(f"Consider {best} for independent confirmation after human review.")
            else:
                lines.append("No candidate improved on R1 at the longer budget. Do not advance a candidate.")
        else:
            lines.append("No completed promotion supports confirmation.")
    else:
        lines.append("In progress. " + history["status"])
    save(ROOT / "SEARCH_V2.md", "\n".join(lines) + "\n")


def tick(history):
    for key, job in history["jobs"].items():
        if not job.get("complete"):
            if not finish(history, key):
                return
            report(history)
    if (ROOT / "STOP").exists():
        history["stopped"] = "STOP file"
    else:
        request = next_job(history)
        if request:
            submit(history, *request)
            return
        history["stopped"] = stop_reason(history)
    record(history, "Stopped | " + history["stopped"])


def main():
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = start()
        while not history["stopped"]:
            try:
                tick(history)
            except SchedulerUnavailable as error:
                record(history, f"Scheduler | Read-only {error} unavailable. Retrying without submission.")
            except Exception as error:
                history["stopped"] = f"{type(error).__name__} {str(error)[:300]}"
                record(history, "Stopped | " + history["stopped"])
            report(history)
            if not history["stopped"]:
                time.sleep(90)


if __name__ == "__main__":
    main()
