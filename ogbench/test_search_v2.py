import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import search_v2 as search
import search_v2_agent as agent


class SearchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        root_patch = patch.object(search, "ROOT", root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.root = root
        self.history = search.start()

    def test_checker_and_pins(self):
        for bad in ["oracle_reps", "qpos", "qvel", "button_states", "task_goal(goal)", "drop_orientation(goal)",
                    "eval_goals", "cube-triple", "scene", "goal[..., 19:]", "goal[1]", "goal[..., :offset]",
                    "goal.at[0].set(1)", "goal.__class__", "open('file')", "getattr(state, 'x')",
                    "goal # oracle_reps", "goal * [1,0]", "state.take(3)", "abs(goal)", "goal + 1e309"]:
            with self.subTest(bad=bad), self.assertRaises(agent.Rejected):
                agent.check_expression(bad)
        agent.check_expression("zero_arm(goal * sigmoid(motion / (spread + 0.001)))")
        files = agent.render("zero_arm(goal)", "world_rms(goal-state) < 0.1")
        for name, source in files.items():
            compile(source, name, "exec")
        for _, steps, _ in agent.PROTOCOL.values():
            compile(agent.main_source(steps), "main.py", "exec")
        folder = self.root / "R0"
        with (folder / "agent_candidate.py").open("a") as stream:
            stream.write("x = observations[..., 4]\n")
        with self.assertRaises(agent.Rejected):
            agent.verify(folder, self.history["entries"]["R0"])

    def test_resume_and_frozen_references(self):
        with patch.object(search, "available", return_value=0), patch.object(search, "output") as submit:
            search.tick(self.history)
            submit.assert_not_called()
        with patch.object(search, "available", return_value=8), patch.object(search, "output", return_value="123") as submit:
            search.tick(self.history)
            history = search.start()
            with patch.object(search, "accounting", return_value={}):
                search.tick(history)
            self.assertEqual(submit.call_count, 1)
            self.assertEqual(history["jobs"]["A-R0"]["id"], "123")
        for row in self.history["entries"].values():
            row["smoke"] = {}
        key, protocol, tasks = search.next_job(self.history)
        self.assertEqual((key, protocol, len(tasks)), ("C-references", "screen", 8))
        self.assertEqual({seed for name, seed in tasks}, {1, 2, 3, 4})

    def references(self):
        for name, row in self.history["entries"].items():
            row.update(smoke={}, screen={"score": .4, "scores": [.4]*4, "runs": []})
        self.history.update(baseline="R1", best=.4)

    def test_promotion_and_stopping(self):
        self.references()
        for number in range(1, 6):
            name = f"round-{number:02d}"
            self.history["entries"][name] = dict(hypothesis="example", screen=dict(
                score=.44, scores=[.46,.46,.46,.38], runs=[]))
            search.decide(self.history, name)
        self.assertEqual(len(self.history["promotions"]), 4)
        key, protocol, tasks = search.next_job(self.history)
        self.assertEqual((protocol, len(tasks)), ("promotion", 8))
        self.assertEqual({seed for name, seed in tasks}, {5, 6, 7, 8})
        self.history["entries"]["R1"]["promotion"] = dict(score=.4, runs=[])
        self.assertEqual(len(search.next_job(self.history)[2]), 4)
        row = self.history["entries"][name]
        row["screen"].update(score=.42, scores=[.42]*4)
        search.decide(self.history, name)
        self.assertEqual(self.history["misses"], 0)
        row["screen"].update(score=.41, scores=[.41]*4)
        for _ in range(6):
            search.decide(self.history, name)
        self.assertIn("Six", search.stop_reason(self.history))
        self.history["misses"] = 0
        with patch.object(search, "LIMIT", 5):
            self.assertIn("30", search.stop_reason(self.history))
        (self.root / "STOP").touch()
        search.tick(self.history)
        self.assertEqual(self.history["stopped"], "STOP file")

    def test_checker_retry_duplicate_and_invalid(self):
        self.references()
        def proposal(goal):
            return dict(parent="R1", goal=goal, hit="", hypothesis="Reduce noise", mechanism="scale",
                        prediction=.48, diagnostic="V mean increases", justification="")
        with patch.object(search, "propose", side_effect=[proposal("goal[3]"), proposal("zero_arm(goal)*0.8")]) as model:
            self.assertEqual(search.next_job(self.history)[1], "smoke")
            self.assertEqual(model.call_count, 2)
        with self.assertRaises(ValueError):
            search.validate(proposal("zero_arm( goal ) * 0.8"), self.history["entries"])
        with self.assertRaises(ValueError):
            search.validate(dict(proposal("goal * 2"), hit="world_rms(goal) < 0.1"), self.history["entries"])

    def test_screen_score_and_stop_on_partial_data(self):
        folder = self.root / "dummy/double/trial"
        folder.mkdir(parents=True)
        config = dict(seed=1, train_steps=400000, env_name="cube-double-play-v0", eval_episodes=20, eval_tasks=None,
                      agent=dict(agent_name="gciql", alpha=1, expectile=.9, batch_size=1024))
        (folder / "flags.json").write_text(json.dumps(config))
        (folder / "params_400000.pkl").touch()
        (folder / "train.csv").write_text("step,training/value/value_loss,training/value/v_mean\n200000,2,-3\n400000,1,-2\n")
        fields = ",".join(f"evaluation/task{i}_success" for i in range(1, 6))
        evaluation = folder / "eval.csv"
        evaluation.write_text("step," + fields + ",evaluation/overall_success\n200000,0,0,0,0,0,0\n")
        with self.assertRaises(AssertionError):
            search.read_run(self.root, 1, "screen", 100)
        with evaluation.open("a") as stream:
            stream.write("400000,1,1,0,0,0,0.4\n")
        run = search.read_run(self.root, 1, "screen", 100)
        self.assertEqual(search.summarize([dict(run, seed=i) for i in range(1,5)], "screen")["score"], .4)
        self.assertEqual(run["evaluations"][-1]["v_mean"], -2)

    def test_transient_scheduler_read_and_uncertain_submit(self):
        failure = search.subprocess.TimeoutExpired("squeue", 50)
        with patch.object(search.subprocess, "check_output", side_effect=failure):
            for command in ("squeue", "sacct", "sinfo", "scontrol"):
                with self.assertRaises(search.SchedulerUnavailable):
                    search.output(command)
            with self.assertRaises(search.subprocess.TimeoutExpired):
                search.output("sbatch")
        self.assertFalse(self.history["jobs"])

    def test_training_vector_as_robot_mask(self):
        import numpy as np
        import jax.numpy as jnp
        namespace = dict(jnp=jnp)
        exec(agent.HELPERS, namespace)
        spread = np.arange(37, dtype=np.float32)
        masked = namespace["zero_arm"](0 * spread + 1)
        np.testing.assert_array_equal(masked, np.r_[np.zeros(19), np.ones(18)])

    def test_wait_for_other_jobs(self):
        with patch.object(search, "output", return_value="(Priority)"):
            self.assertEqual(search.available(), 0)
        resources = "State=MIXED CPUTot=64 CPUAlloc=52 RealMemory=2060000 AllocMem=1490944\nCfgTRES=gres/gpu=56\nAllocTRES=gres/gpu=48"
        with patch.object(search, "output", side_effect=["(Dependency)", "g024", resources]):
            self.assertEqual(search.available(), 8)
