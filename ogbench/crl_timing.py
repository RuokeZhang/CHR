"""Price the two registered CRL tiers from completed development pilots."""
from pathlib import Path

from confirm_report import completed, read_csv, read_run, receipt, require, write_once
from refined_submit import accounting, headroom, RATE, RESERVE, steady
from study_hardware import tier_hardware, verify_default
from tillicum_study import ARMS, costs, ENVS, queue, wall_hours


def measurements():
    rows = []
    for compiler, work in (("default", Path(".")), ("deterministic", Path("../crl-v1"))):
        for env in ("triple", "scene"):
            job = (work / receipt(("crl", env, "control"), "timing")).read_text().strip()
            state, = accounting(job)
            require(state[1:3] == ["COMPLETED", "0:0"], (job, state))
            run = work / f"runs/confirm-{job}/seed-9/control"
            require((next(run.glob("dummy/*/*/params_100000.pkl"))).stat().st_size > 0, run)
            train = steady(run)
            log = (work / f"logs/cube-{job}.log").read_text().splitlines()
            evaluation, = [float(line.split()[1]) for line in log if line.startswith("evaluation_seconds ")]
            elapsed = int(state[3])
            projected = 10 * train + 4 * evaluation + max(0, elapsed - train - evaluation)
            rows.append(dict(compiler=compiler, environment=env, job=job, seed=9, elapsed_seconds=elapsed,
                             seconds_per_100k=train, seconds_per_250_rollouts=evaluation, projected_seconds=projected))
    write_once(Path("results/crl_v1_timing.csv"), rows)


def assess():
    smoke = []
    for env in ENVS:
        for arm in ARMS["crl"]:
            cell = ("crl", env, arm)
            job = receipt(cell, "smoke").read_text().strip()
            require(f"{job}_0" in completed([job]), (cell, job))
            _, folder = read_run(cell, job, 9, smoke=True)
            smoke.append(dict(environment=env, condition=arm, job=job, **verify_default(folder)))
    tier_hardware(smoke)
    write_once(Path("results/crl_v1_default_smokes.csv"), smoke)

    live = queue()
    remaining_refined = known_wall = 0.
    base = Path("../refined-default-v1")
    for tier in (1, 2):
        for row in read_csv(base / f"results/refined_v1_tier{tier}_submission.csv"):
            env = row["environment"]
            for arm in ARMS["refined"]:
                job = (base / receipt(("gciql", env, arm), "full")).read_text().strip()
                count = sum(1 for number,_ in live if number == job)
                remaining_refined += count * float(row["expected_seconds"]) * RATE / 3600
                known_wall += count * float(row["wall_minutes"]) * RATE / 60
    outstanding_wall = sum(wall_hours(limit) * RATE for _, limit in live)
    other = max(0., outstanding_wall - known_wall)
    room = headroom()
    available = room - RESERVE - remaining_refined - other
    rows = []
    for tier, envs in ((1, ENVS[:2]), (2, ENVS[2:])):
        expected = sum(32 * costs("crl", env)[0] * RATE / 3600 for env in envs)
        ceiling = sum(32 * costs("crl", env)[1] * RATE / 60 for env in envs)
        rows.append(dict(tier=tier, runs=64, calibration="direct" if tier==1 else "slower measured environment proxy",
                         rate_usd_per_hour=RATE, headroom_usd=room, reserve_usd=RESERVE,
                         refined_outstanding_expected_usd=remaining_refined, other_outstanding_wall_usd=other,
                         all_outstanding_wall_usd=outstanding_wall, available_after_projected_usd=available,
                         expected_usd=expected, wall_limit_usd=ceiling, surplus_over_expected_usd=available-expected,
                         fits_projected=available>=expected, fits_wall=room-RESERVE-outstanding_wall>=ceiling))
    write_once(Path("results/crl_v1_budget.csv"),rows)
    for row in rows: print(row)


if __name__ == "__main__":
    require(Path.cwd().name == "crl-default-v1", Path.cwd())
    measurements()
    assess()
