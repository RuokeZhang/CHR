"""Cube Triple action-driven distractors. The pinned sampler only sees augmented observations."""
import os
from pathlib import Path

import numpy as np

CONDITIONS = ("controllable", "uncontrollable")
DECAY = 0.95
CHECKPOINTS = (100000, 800000, 900000, 1000000)


def episode_layout(final):
    ends = np.flatnonzero(final) + 1
    if len(ends) < 2 or ends[-1] != len(final):
        raise ValueError("Expected complete episodes, including final observations.")
    starts = np.r_[0, ends[:-1]]
    lengths = ends - starts - 1
    if np.any(lengths < 1):
        raise ValueError("Empty episode")
    return starts, lengths


def donors(lengths, split):
    rng = np.random.default_rng([20261210, split])
    paired = np.full(len(lengths), -1, dtype=int)
    leftovers = []
    for length in np.unique(lengths):
        group = rng.permutation(np.flatnonzero(lengths == length))
        if len(group) == 1:
            leftovers.append(group[0])
        else:
            paired[group] = np.roll(group, -1)
    if len(leftovers) == 1:
        last = leftovers[0]
        previous = rng.choice(np.flatnonzero(paired >= 0))
        paired[last], paired[previous] = paired[previous], last
    elif leftovers:
        group = rng.permutation(leftovers)
        paired[group] = np.roll(group, -1)
    if np.any(paired == np.arange(len(paired))) or len(np.unique(paired)) != len(paired):
        raise ValueError("Invalid donor permutation")
    return paired


def features(actions, starts, lengths, paired):
    # Vectorize over episodes at the same time offset and keep terminal frames.
    output = np.zeros((len(actions), 3), dtype=np.float32)
    state = np.zeros((len(starts), 3), dtype=np.float64)
    for step in range(int(max(lengths))):
        active = np.flatnonzero(lengths > step)
        sources = paired[active]
        indices = starts[sources] + step % lengths[sources]
        state[active] = DECAY * state[active] + actions[indices, :3]
        output[starts[active] + step + 1] = state[active]
    return output


def split_features(actions, final, split, condition, scale=None):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    starts, lengths = episode_layout(final)
    paired = donors(lengths, split)
    identity = np.arange(len(lengths))
    own = None
    if scale is None or condition == "controllable":
        own = features(actions, starts, lengths, identity)
    if scale is None:
        scale = own.std(axis=0, dtype=np.float64)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Degenerate controllable training scale")
    values = own if condition == "controllable" else features(actions, starts, lengths, paired)
    scaled = (values / scale).astype(np.float32)
    bank = scaled if condition == "controllable" else (
        (own / scale).astype(np.float32) if own is not None else None)
    return scaled, scale, bank, starts, lengths, paired


def reset_indices(base, task, episode, frames, episodes):
    prefix = [int(base), int(task), int(episode)]
    goal = int(np.random.default_rng([*prefix, 0]).integers(frames))
    donor = int(np.random.default_rng([*prefix, 1]).integers(episodes))
    return goal, donor


class EvalDistractor:
    def __init__(self, condition, bank, actions, starts, lengths, scale):
        self.condition = condition
        self.bank = bank
        self.actions = actions
        self.starts = starts
        self.lengths = lengths
        self.scale = scale
        self.base = 0
        self.counters = {}

    def reset(self, seed=None, task=0):
        if seed is not None:
            self.base = int(seed)
            self.counters.clear()
        episode = self.counters.get(task, 0)
        self.counters[task] = episode + 1
        index, self.donor = reset_indices(self.base, task, episode, len(self.bank), len(self.starts))
        self.goal = self.bank[index]
        self.raw = np.zeros(3, dtype=np.float64)
        self.offset = 0

    def step(self, action):
        if self.condition == "controllable":
            drive = action
        else:
            index = self.starts[self.donor] + self.offset % self.lengths[self.donor]
            drive = self.actions[index]
        self.raw = DECAY * self.raw + np.asarray(drive)[:3]
        self.offset += 1

    def observation(self):
        return (self.raw / self.scale).astype(np.float32)


def make_env_and_datasets(dataset_name, frame_stack=None):
    import gymnasium as gym
    from utils.datasets import Dataset
    from utils.env_utils import make_env_and_datasets as original

    if dataset_name != "cube-triple-play-v0" or frame_stack is not None:
        raise ValueError((dataset_name, frame_stack))
    condition = os.environ["OG_DISTRACTOR"]
    env, train, val = original(dataset_name, frame_stack=frame_stack)
    train_z, scale, bank, starts, lengths, _ = split_features(
        train["actions"], train["valids"] == 0, 0, condition)
    val_z, *_ = split_features(val["actions"], val["valids"] == 0, 1, condition, scale)
    actions = train["actions"]

    class Wrapper(gym.Wrapper):
        def __init__(self, wrapped):
            super().__init__(wrapped)
            space = wrapped.observation_space
            self.observation_space = gym.spaces.Box(
                np.r_[space.low, [-np.inf]*3].astype(space.dtype),
                np.r_[space.high, [np.inf]*3].astype(space.dtype), dtype=space.dtype)
            self.distractor = EvalDistractor(condition, bank, actions, starts, lengths, scale)

        def reset(self, **kwargs):
            observation, info = self.env.reset(**kwargs)
            task = int((kwargs.get("options") or {}).get("task_id") or 0)
            self.distractor.reset(kwargs.get("seed"), task)
            return self.augment(observation, info)

        def augment(self, observation, info):
            if "goal" in info:
                info = dict(info, goal=np.r_[info["goal"], self.distractor.goal])
            return np.r_[observation, self.distractor.observation()], info

        def step(self, action):
            observation, reward, terminated, truncated, info = self.env.step(action)
            self.distractor.step(action)
            observation, info = self.augment(observation, info)
            return observation, reward, terminated, truncated, info

    def augment_dataset(dataset, z):
        if dataset["observations"].shape != (len(z), 46):
            raise ValueError("Expected the pinned width-46 Cube Triple play observations")
        return Dataset.create(**dict(dataset, observations=np.column_stack((dataset["observations"], z))))

    return Wrapper(env), augment_dataset(train, train_z), augment_dataset(val, val_z)


def actions_and_final(data, validation):
    suffix = "-val" if validation else ""
    with np.load(Path(data)/f"cube-triple-play-v0{suffix}.npz") as archive:
        return archive["actions"], archive["terminals"]


def lag_indices(starts, lengths, lag):
    first = np.concatenate([np.arange(start, start+n+1-lag) for start, n in zip(starts, lengths) if n >= lag])
    return first, first+lag


def validation(data):
    actions, final = actions_and_final(data, False)
    bank, scale, _, starts, lengths, paired = split_features(actions, final, 0, "controllable")
    def pairing(lengths, paired):
        return dict(episodes=len(lengths), wrapped=int(sum(lengths > lengths[paired])),
                    wraps=int(sum((lengths-1)//lengths[paired])))
    summary = dict(scale=scale.tolist(), train_pairing=pairing(lengths, paired))
    lower, upper = bank.min(axis=0), bank.max(axis=0)
    channels = [EvalDistractor(condition, bank, actions, starts, lengths, scale) for condition in CONDITIONS]
    goals = []
    matched = True
    for seed in range(9,13):
        for step in CHECKPOINTS:
            for channel in channels:
                channel.reset(1000000+100*seed+step//100000)
            for task in range(1,6):
                for episode in range(50):
                    for channel in channels:
                        channel.reset(task=task)
                    matched &= np.array_equal(channels[0].goal, channels[1].goal)
                    goals.append(channels[0].goal)
    goals = np.stack(goals)
    passed = len(goals)==4000 and matched and bool(((goals>=lower)&(goals<=upper)).all())
    del channels
    summary.update(eval_vectors=len(goals), eval_paired_and_in_range=passed, train_min=lower.tolist(),
                   train_max=upper.tolist(), eval_min=goals.min(0).tolist(), eval_max=goals.max(0).tolist())
    del actions, bank
    actions, final = actions_and_final(data, True)
    stats = {}
    for condition in CONDITIONS:
        values, _, _, starts, lengths, paired = split_features(actions, final, 1, condition, scale)
        summary["validation_pairing"] = pairing(lengths, paired)
        first, second = lag_indices(starts, lengths, 1)
        design = np.column_stack((np.ones(len(first)), values[first]))
        target = values[second].astype(np.float64)
        def sse(matrix):
            fit = np.linalg.lstsq(matrix, target, rcond=None)[0]
            return np.square(target - matrix@fit).sum(axis=0)
        partial = 1 - sse(np.column_stack((design, actions[first,:3]))) / sse(design)
        stats[condition] = dict(partial_r2=partial.tolist(), mean=values.mean(0,dtype=float).tolist(),
                                std=values.std(0,dtype=float).tolist())
        passed &= bool(np.all(partial>=.99) if condition=="controllable" else np.all(partial<=.05))
        for lag in (1,50):
            first, second = lag_indices(starts, lengths, lag)
            stats[condition][f"lag{lag}"] = [float(np.corrcoef(values[first,i],values[second,i])[0,1]) for i in range(3)]
    for key in ("mean","std","lag1","lag50"):
        diff = np.array(stats["controllable"][key]) - stats["uncontrollable"][key]
        summary[key+"_difference"] = diff.tolist()
        if key.startswith("lag"):
            passed &= bool(np.all(np.abs(diff)<=.01))
    summary.update(validation=stats, passed=bool(passed))
    return summary
