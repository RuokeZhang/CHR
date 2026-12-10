"""Offline tests for the seed-33–40 design, decisions and evidence gates."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import refined_report as report


class RefinedTests(unittest.TestCase):
    def test_design_and_decisions(self):
        self.assertEqual([8 * len(x) for x in report.TIERS.values()], [64, 64, 128])
        self.assertEqual(len(set(report.SECONDARY)), 16)
        self.assertEqual(list(report.SEEDS), list(range(33, 41)))
        self.assertEqual(report.primary_decision({"low_pp": 0.}, {"low_pp": -3.}), (False, False))
        self.assertEqual(report.primary_decision({"low_pp": .001}, {"low_pp": -2.999}), (True, True))
        cells = {cell: [[0.]] * 8 for cell in report.TIERS[1]}
        self.assertEqual(len(report.secondary(cells, final=False)), 4)
        with patch.object(report, "contrast", return_value={"p": .001}):
            corrected = report.secondary(cells, final=True)
            self.assertEqual(corrected[0]["holm_p"], .016)

    def test_complete_case_gate(self):
        cell = ("gciql", "triple", "joints-drop-both")
        initial_dir = Path.cwd()
        with TemporaryDirectory() as directory, patch.dict(report.TIERS, {1: [cell]}, clear=True), \
                patch.object(report, "completed") as completed:
            os.chdir(directory)
            try:
                Path("receipts").mkdir()
                report.receipt(cell, "full").write_text("123")
                completed.return_value = {f"123_{i}" for i in range(8)}
                for seed in report.SEEDS:
                    root = Path(f"runs/confirm-123/seed-{seed}/joints-drop-both")
                    folder = root / "dummy/triple/example"
                    folder.mkdir(parents=True)
                    (root / "completed.txt").write_text("0\n")
                    device=dict(platform="test", gpu_model="Test GPU", gpu_profile="full", xla_flags="", cublas_workspace="")
                    (root / "hardware.json").write_text(json.dumps(device))
                    (root / "main.py").write_text("from gciql_arm import GCIQLAgent\nenv.reset(seed=1000000 + 100 * FLAGS.seed + i // 100000)")
                    (root / "gciql_arm.py").write_text("ARM_MODE = 'joints-drop-both'")
                    (folder / "flags.json").write_text(json.dumps(dict(seed=seed, train_steps=1000000,
                        env_name="cube-triple-play-v0", eval_episodes=50,
                        agent=dict(agent_name="gciql", alpha=1, expectile=.9, batch_size=1024))))
                    checkpoint = folder / "params_1000000.pkl"
                    checkpoint.write_bytes(b"test")
                    evaluation = folder / "eval.csv"
                    with evaluation.open("w") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["step", *(f"evaluation/task{i}_success" for i in range(1, 6)), "evaluation/overall_success"])
                        for step in (100000, 800000, 900000, 1000000):
                            writer.writerow([step, *([1.0 if step == 100000 else .2] * 6)])
                records, _, values = report.collect(1)
                self.assertEqual(len(records), 32)
                self.assertAlmostEqual(values[cell][0][0], .2)
                (root / "hardware.json").write_text(json.dumps(dict(device, gpu_model="Different GPU")))
                with self.assertRaisesRegex(ValueError,"Mixed"):
                    report.collect(1)
                (root / "hardware.json").write_text(json.dumps(dict(device, platform="different site")))
                with self.assertRaisesRegex(ValueError,"Mixed"):
                    report.collect(1)
                (root / "hardware.json").write_text(json.dumps(device))
                checkpoint.write_bytes(b"")
                with self.assertRaises(ValueError):
                    report.collect(1)
                checkpoint.write_bytes(b"test")
                data = evaluation.read_text()
                evaluation.write_text("\n".join(data.splitlines()[:-1]) + "\n")
                with self.assertRaises(ValueError):
                    report.collect(1)
                evaluation.write_text(data)
                completed.return_value.remove("123_7")
                with self.assertRaises(ValueError):
                    report.collect(1)
                replacement = "456"
                report.receipt(cell, f"retry-{seed}").write_text(replacement)
                alternate = Path(f"runs/confirm-{replacement}") / root.parent.name / root.name
                alternate.parent.mkdir(parents=True)
                root.rename(alternate)
                with self.assertRaises(ValueError):
                    report.collect(1)
                completed.return_value.add("456_7")
                rows, _, _ = report.collect(1)
                self.assertEqual({r["job"] for r in rows if r["seed"]==seed}, {replacement})
                self.assertEqual({r["job"] for r in rows if r["seed"]!=seed}, {"123"})
                self.assertFalse(Path("results").exists())
            finally:
                os.chdir(initial_dir)


if __name__ == "__main__":
    unittest.main()
