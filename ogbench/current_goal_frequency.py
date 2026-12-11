"""Count index-match successes returned by the pinned Cube Triple value sampler."""
from pathlib import Path

import numpy as np
from agents.gciql import get_config
from ogbench.utils import load_dataset
from utils.datasets import Dataset, GCDataset

from confirm_report import write_once
from portable_setup import HASHES, check_file


if __name__ == "__main__":
    path = Path("data/cube-triple-play-v0.npz")
    check_file(path, HASHES["cube-triple"][0])
    dataset = Dataset.create(**load_dataset(path, compact_dataset=True))
    rows = []
    for name, current, future in (("original", .2, .5), ("nocur", 0., .7)):
        config = get_config()
        assert config.gc_negative and config.value_geom_sample and config.value_p_randomgoal == .3
        config.value_p_curgoal, config.value_p_trajgoal = current, future
        sampler = GCDataset(dataset, config)
        np.random.seed(9)
        counts = []
        for _ in range(100):
            batch = sampler.sample(1024)
            success = batch["masks"] == 0
            np.testing.assert_array_equal(success, batch["rewards"] == 0)
            counts.append(int(success.sum()))
        rows.append(dict(setting=name, random_seed=9, current=current, trajectory=future, random=.3,
                         batches=100, batch_size=1024, successes=sum(counts), sampled=102400,
                         mean_success_fraction=float(np.mean(np.array(counts)/1024))))
    write_once(Path("results/current_goal_frequency.csv"), rows)
