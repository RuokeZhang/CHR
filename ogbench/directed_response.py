"""Evaluate registered action and critic direction measures on frozen goal-conditioned checkpoints."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import ogbench
from agents import crl, gciql, gcivl
from utils.flax_utils import restore_agent

import actor_sensitivity
import mechanism
from confirm_report import require, write_once
from goal_hand import site_geometry, xyz
from portable_setup import HASHES, check_file

ENVIRONMENTS = ("triple", "double", "scene", "puzzle-4x4")
RESULTS = Path("results")


def puzzle_perturbation(dataset, observations, goals, stream):
    columns = 19 + 4 * np.arange(16)
    for array in (observations, goals):
        require(np.all((array[:, columns] == 0) | (array[:, columns] == 1)), "button encoding")
        require(np.all(array[:, columns] + array[:, columns + 1] == 1), "button one-hot")
    matches = observations[:, columns] == goals[:, columns]
    anchors = np.flatnonzero(matches.any(axis=1))
    buttons = np.array([stream.choice(np.flatnonzero(row)) for row in matches[anchors]])
    env = ogbench.make_env_and_datasets(dataset, env_only=True)
    try:
        mechanism.paired_reset(env, 1, 1170100)
        geometry = site_geometry(env, "puzzle-4x4")
    finally:
        env.close()
    origins, slopes = map(np.stack, zip(*geometry))
    displacements = observations[anchors, columns[buttons] + 2] / 120.
    sites = origins[buttons] + slopes[buttons] * displacements[:, None]
    vector = sites[:, :2] - xyz(observations[anchors], 12)[:, :2]
    lengths = np.linalg.norm(vector, axis=1)
    valid = lengths > 0
    anchors, buttons = anchors[valid], buttons[valid]
    shifted = goals[anchors].copy()
    fields = columns[buttons, None] + np.arange(2)
    rows = np.arange(len(anchors))[:, None]
    shifted[rows, fields] = shifted[rows, fields[:, ::-1]]
    require(np.all(np.sum(shifted != goals[anchors], axis=1) == 2), "button flip")
    return anchors, shifted, vector[valid] / lengths[valid, None]


def make_pairs(environment):
    name = "cube-" + environment if environment in ("triple", "double") else environment
    dataset = name + "-play-v0"
    check_file(Path("data") / (dataset + "-val.npz"), HASHES[name][1])
    mechanism.DATA.setdefault(environment, dataset)
    observations, _, goals, _ = mechanism.sample(environment)
    groups = np.tile(mechanism.LAGS, len(goals) // len(mechanism.LAGS))
    if environment == "triple":
        inputs, _ = actor_sensitivity.make_inputs("validation", 0, observations, goals, groups, goals)
        selected, variants, schedule = inputs
        with np.load(RESULTS / "actor_sensitivity_schedule.npz") as archived:
            for field, values in schedule.items():
                np.testing.assert_array_equal(values, archived["validation_" + field])
        return selected, variants["base"], variants["cube"], schedule["cube_xy"], len(goals), inputs

    stream = np.random.default_rng([20261211, ENVIRONMENTS.index(environment), 0])
    if environment == "puzzle-4x4":
        anchors, shifted, directions = puzzle_perturbation(dataset, observations, goals, stream)
    else:
        starts = np.array([19, 28] if environment == "double" else [19])
        columns = starts[:, None] + np.arange(3)
        displacement = goals[:, columns].astype(float) - observations[:, columns].astype(float)
        changed = np.linalg.norm(displacement, axis=2) / actor_sensitivity.SCALE > .04
        anchors = np.flatnonzero(changed.any(axis=1))
        cubes = np.array([stream.choice(np.flatnonzero(row)) for row in changed[anchors]])
        directions = actor_sensitivity.direction(stream, len(anchors))
        shifted = goals[anchors].copy()
        fields = starts[cubes, None] + np.arange(2)
        shifted[np.arange(len(anchors))[:, None], fields] += .05 * actor_sensitivity.SCALE * directions
    return observations[anchors], goals[anchors], shifted, directions, len(goals), None


def restore(row, width, archive):
    checkpoint = archive / row["checkpoint"]
    check_file(checkpoint, row["sha256"])
    condition = row["condition"]
    flags = json.loads((checkpoint.parent / "flags.json").read_text())
    learner = row.get("learner", "gciql")
    module, agent_class = {"gciql": (gciql, gciql.GCIQLAgent), "crl": (crl, crl.CRLAgent),
                           "gcivl": (gcivl, gcivl.GCIVLAgent)}[learner]
    require(flags["agent"]["agent_name"] == learner, checkpoint)
    if learner != "gcivl":
        require(flags["agent"]["actor_loss"] == "ddpgbc", checkpoint)
    require(flags["seed"] == int(row["seed"]) and flags["env_name"] == mechanism.DATA[row["environment"]], flags["env_name"])
    config = module.get_config()
    for field, value in flags["agent"].items():
        config[field] = tuple(value) if isinstance(value, list) else value
    template = agent_class.create(flags["seed"], np.zeros((1, width), np.float32),
                                  np.zeros((1, 5), np.float32), config)
    agent = restore_agent(template, str(checkpoint.parent), 1000000)
    folder = checkpoint.parents[3]
    if condition == "control":
        require("from gciql_arm import" not in (folder / "main.py").read_text(), folder)
        return agent, None
    spec = importlib.util.spec_from_file_location("archived_gciql_routing", folder / "gciql_arm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.ARM_MODE == condition and module.MASK_VALUE and
            module.MASK_ACTOR == (condition == "arm-drop-both"), folder)
    return agent, module.value_goal


def cosine(original, perturbed, directions):
    require(np.isfinite(original).all() and np.isfinite(perturbed).all(), "nonfinite responses")
    delta = perturbed[:, :2].astype(float) - original[:, :2]
    length = np.linalg.norm(delta, axis=1)
    valid = length > 0
    require(valid.any(), "no defined cosine")
    projection = (delta[valid] * directions[valid]).sum(axis=1)
    return float(np.mean(projection / length[valid])), int(valid.sum())


def evaluate(environment, archive, learner="gciql"):
    require(jax.default_backend() == "gpu", "expected allocated GPU")
    observations, base, shifted, directions, total, original_inputs = make_pairs(environment)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1., rtol=0, atol=1e-10)
    inventory_file = "directed_response_inventory.csv" if learner == "gciql" else "learner_direction_inventory.csv"
    with (RESULTS / inventory_file).open() as stream:
        inventory = [r for r in csv.DictReader(stream) if r["environment"] == environment
                     and r.get("learner", "gciql") == learner and r["status"] == "verified"]
    require(inventory, (learner, environment))
    rows = []
    for row in inventory:
        agent, routing = restore(row, observations.shape[1], archive)
        masked_actor = row["condition"] == "arm-drop-both"
        critic_goals = [np.asarray(routing(g)) if routing else g for g in (base, shifted)]
        if routing:
            for goal, routed in zip((base, shifted), critic_goals):
                require(np.all(routed[:, :19] == 0) and np.array_equal(routed[:, 19:], goal[:, 19:]), "goal routing")
        actor_base, actor_shift = critic_goals if masked_actor else (base, shifted)
        fixed_action = mechanism.batched(mechanism.mode, agent, observations, actor_base)
        if original_inputs is not None:
            original = actor_sensitivity.responses(agent, routing if masked_actor else None, original_inputs, masked_actor)
            actor, actor_valid = original["cube_cosine"], original["cube_cosine_n"]
        else:
            changed_action = mechanism.batched(mechanism.mode, agent, observations, actor_shift)
            actor, actor_valid = cosine(fixed_action, changed_action, directions)
        critic, critic_valid = "", ""
        if learner != "gcivl":
            gradients = [mechanism.batched(mechanism.slopes, agent, observations, goal, fixed_action) for goal in critic_goals]
            critic, critic_valid = cosine(*gradients, directions)
        rows.append(dict(environment=environment, seed=row["seed"], condition=row["condition"], sha256=row["sha256"],
                         total=total, eligible=len(observations), A=actor, A_nonzero=actor_valid, C=critic, C_nonzero=critic_valid))
    filename = (f"directed_response_{environment}.csv" if learner == "gciql"
                else f"learner_direction_{learner}_{environment}.csv")
    write_once(RESULTS / filename, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", choices=ENVIRONMENTS)
    parser.add_argument("--archive", type=Path, default=Path(".."))
    parser.add_argument("--learner", choices=("gciql", "crl", "gcivl"), default="gciql")
    args = parser.parse_args()
    evaluate(args.environment, args.archive, args.learner)
