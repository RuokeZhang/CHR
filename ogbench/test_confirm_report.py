"""Synthetic evidence only. No cluster access or benchmark data required."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scipy.stats import ttest_rel

import confirm_report as report
import confirm_submit as dispatch


class ConfirmationTests(unittest.TestCase):
    def test_design_and_statistics(self):
        cells = [cell for tier in report.TIERS.values() for cell in tier]
        self.assertEqual([len(tier) for tier in report.TIERS.values()], [2, 14, 8, 9])
        self.assertEqual(len(set(cells)), 33)
        self.assertEqual(list(report.SEEDS), list(range(17, 25)))
        self.assertEqual(report.holm([.04, .001, .03, .8]), [.09, .004, .09, .8])
        left = [.01, .02, .03, .04, .05, .06, .07, .08]
        right = [.04] * 8
        result = report.paired([[x] for x in left], [[x] for x in right])
        reference = ttest_rel(left, right)
        self.assertAlmostEqual(result["p"], reference.pvalue)
        self.assertAlmostEqual(result["low_pp"], 100 * reference.confidence_interval().low)
        self.assertEqual(result["wins"], 4)
        self.assertEqual(report.paired([[0]]*8, [[0]]*8)["p"], 1)

    def test_dispatch(self):
        original = Path.cwd()
        commands = []

        def fake_submit(command, **kwargs):
            commands.append(command)
            return str(len(commands))

        with TemporaryDirectory() as directory, patch.object(dispatch, "completed") as successful, \
                patch.object(dispatch, "read_run"), patch.object(dispatch.subprocess, "check_output", fake_submit), \
                redirect_stdout(io.StringIO()):
            os.chdir(directory)
            try:
                successful.return_value = set()
                dispatch.submit(1, "smoke")
                with self.assertRaises(ValueError):
                    dispatch.submit(1, "full")
                with self.assertRaises(ValueError):
                    dispatch.submit(2, "smoke")
                self.assertEqual(len(commands), 2)
                for tier in report.TIERS:
                    dispatch.submit(tier, "smoke")
                    for cell in report.TIERS[tier]:
                        successful.return_value.add(dispatch.job_id(cell, "smoke") + "_0")
                    dispatch.submit(tier, "full")
                    dispatch.submit(tier, "full")
                self.assertEqual(len(commands), 66)
                tails = set()
                for number, command in enumerate(commands, 1):
                    if "--array=0-7" not in command:
                        continue
                    dependency, = [item for item in command if item.startswith("--dependency=")]
                    self.assertIn("afterok:", dependency)
                    if "afterany:" in dependency:
                        tails.remove(int(dependency.split("afterany:")[1]))
                    tails.add(number)
                    self.assertLessEqual(len(tails), 5 if "oc1-t4" in str(command) else 4)
                self.assertEqual(len(tails), 5)
            finally:
                os.chdir(original)

    def test_tier_gate(self):
        original = Path.cwd()
        with TemporaryDirectory() as directory, patch.object(report, "completed") as successful:
            os.chdir(directory)
            try:
                Path("receipts").mkdir()
                successful.return_value = set()
                for job, cell in enumerate(report.TIERS[1], 1):
                    arm = cell[2]
                    report.receipt(cell, "full").write_text(str(job))
                    for index, seed in enumerate(report.SEEDS):
                        successful.return_value.add(f"{job}_{index}")
                        root = Path(f"runs/confirm-{job}/seed-{seed}/{arm}")
                        folder = root / "dummy/triple/example"
                        folder.mkdir(parents=True)
                        (root / "main.py").write_text("from gciql_arm import GCIQLAgent\n"
                                                     "env.reset(seed=1000000 + 100 * FLAGS.seed + i // 100000)")
                        (root / "gciql_arm.py").write_text(f"ARM_MODE = '{arm}'")
                        flags = dict(seed=seed, train_steps=1000000, env_name="cube-triple-play-v0", eval_episodes=50,
                                     agent=dict(agent_name="gciql", alpha=1, expectile=.9, batch_size=1024))
                        (folder / "flags.json").write_text(json.dumps(flags))
                        checkpoint = folder / "params_1000000.pkl"
                        checkpoint.write_bytes(b"fixture")
                        path = folder / "eval.csv"
                        header = "step," + "".join(f"evaluation/task{i}_success," for i in range(1, 6))
                        rows = [header + "evaluation/overall_success"]
                        for step in report.STEPS:
                            value = 1 if step == 100000 else (job-1) * (index+1) / 50
                            rows.append(",".join([str(step)] + [str(value)] * 6))
                        path.write_text("\n".join(rows))
                successful.return_value.remove("2_7")
                with self.assertRaises(ValueError):
                    report.report(1)
                successful.return_value.add("2_7")
                checkpoint.write_bytes(b"")
                with self.assertRaises(ValueError):
                    report.report(1)
                checkpoint.write_bytes(b"fixture")
                path.write_text("\n".join(rows[:-1]))
                with self.assertRaises(ValueError):
                    report.report(1)
                self.assertFalse(Path("results").exists())
                path.write_text("\n".join(rows))
                with redirect_stdout(io.StringIO()) as output:
                    report.report(1)
                    report.report(1)
                self.assertIn("+9.00", output.getvalue())
                self.assertEqual(len(report.read_csv(Path("results/confirm_v1_tier1_evaluations.csv"))), 64)
                with self.assertRaises(ValueError):
                    report.write_once(Path("results/confirm_v1_tier1_evaluations.csv"), [dict(seed=99)])
            finally:
                os.chdir(original)


if __name__ == "__main__":
    unittest.main()
