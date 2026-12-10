"""Regression tests for CRL contrasts, floor and completion gates."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import crl_report as crl
import refined_report


class CRLTests(unittest.TestCase):
    def test_floor_and_family(self):
        scores={c:[[.02] for s in crl.SEEDS] for cells in crl.TIERS.values() for c in cells}
        self.assertEqual(len(crl.family(scores)),7)
        self.assertEqual(len(set(crl.SECONDARY)),7)
        self.assertFalse(crl.contrast(scores,"triple","arm-drop-both","control")["floor"])
        scores["crl","triple","control"]=[[.019]]*8
        self.assertTrue(crl.contrast(scores,"triple","arm-drop-both","control")["floor"])
        self.assertEqual([len(v)*8 for v in crl.TIERS.values()],[64,64])
        self.assertEqual(list(crl.SEEDS),list(range(41,49)))

    def test_incomplete_tier(self):
        old=Path.cwd()
        with TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                Path("receipts").mkdir()
                for i,c in enumerate(crl.TIERS[1],1):
                    refined_report.receipt(c,"full").write_text(str(i))
                with patch.object(refined_report,"completed",return_value=set()):
                    with self.assertRaisesRegex(ValueError,"Slurm completion"):
                        crl.report(1)
                self.assertFalse(Path("results").exists())
            finally:
                os.chdir(old)


if __name__=="__main__":
    unittest.main()
