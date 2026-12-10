"""No cluster, GPU or benchmark outcomes are needed for these package tests."""
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from confirm_report import receipt
import crl_report
from portable_collect import export_tier, validated_scores
from portable_run import slots


class PortableTests(unittest.TestCase):
    def test_worker_limits(self):
        self.assertEqual(slots("0",4,3,2,list(range(6))),[("0",[0,1]),("0",[2,3]),("0",[4,5])])
        self.assertEqual(slots("0,1",2,1,1,[5,7]),[("0",[5])])

    def test_standalone_crl_export(self):
        old=Path.cwd()
        with TemporaryDirectory() as temporary:
            work=Path(temporary)
            try:
                os.chdir(work)
                Path("receipts").mkdir()
                Path("results").mkdir()
                Path("receipts/standalone").touch()
                for job,cell in enumerate(crl_report.TIERS[1],1):
                    receipt(cell,"full").write_text(str(job))
                    _,env,arm=cell
                    for seed in crl_report.SEEDS:
                        root=Path(f"runs/confirm-{job}/seed-{seed}/{arm}")
                        folder=root/f"dummy/{env}/fixture"
                        folder.mkdir(parents=True)
                        (root/"completed.txt").write_text("0")
                        (root/"hardware.json").write_text(json.dumps(dict(platform="unit",gpu_model="fixture",gpu_profile="full",xla_flags="",cublas_workspace="")))
                        (root/"main.py").write_text("from crl_goal import CRLAgent\nenv.reset(seed=1000000 + 100 * FLAGS.seed + i // 100000)" if arm!="control" else "env.reset(seed=1000000 + 100 * FLAGS.seed + i // 100000)")
                        (root/"gciql_arm.py").write_text(f"ARM_MODE = '{arm}'")
                        config=dict(agent_name="crl",actor_loss="ddpgbc",alpha=3,lr=.0003,discount=.99,layer_norm=True,latent_dim=512,batch_size=1024,
                                    actor_hidden_dims=[512]*3,value_hidden_dims=[512]*3,value_p_curgoal=0,value_p_trajgoal=1,value_p_randomgoal=0,value_geom_sample=True,
                                    actor_p_curgoal=0,actor_p_trajgoal=1,actor_p_randomgoal=0,actor_geom_sample=False,const_std=True,discrete=False,encoder=None,dataset_class="GCDataset")
                        (folder/"flags.json").write_text(json.dumps(dict(seed=seed,train_steps=1000000,env_name=("cube-" if env=="triple" else "")+env+"-play-v0",eval_episodes=50,agent=config)))
                        (folder/"params_1000000.pkl").write_bytes(b"synthetic")
                        with (folder/"eval.csv").open("w") as f:
                            w=csv.writer(f)
                            w.writerow(["step","evaluation/overall_success",*[f"evaluation/task{i}_success" for i in range(1,6)]])
                            for step in (100000,800000,900000,1000000):w.writerow([step,*([.04]*6)])
                        (folder/"train.csv").write_text("step,training/critic/contrastive_loss\n"+"".join(f"{step},0.1\n" for step in range(5000,1000001,5000)))
                out=work/"export"
                with redirect_stdout(io.StringIO()):export_tier("crl",1,work,out)
                scores,tiers=validated_scores("crl",[out])
                self.assertEqual(tiers,{1})
                self.assertEqual(len(scores),8)
                (out/"crl_v1_tier1_evaluations.csv").write_text("truncated")
                with self.assertRaises(ValueError):validated_scores("crl",[out])
            finally:
                os.chdir(old)


if __name__=="__main__":
    unittest.main()
