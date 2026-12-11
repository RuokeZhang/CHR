"""Build the self-contained source bundle against the verified upstream tarball."""
import argparse
import gzip
import io
from pathlib import Path
import tarfile
from portable_setup import check_file, ARCHIVE_SHA

ROOT=Path(__file__).resolve().parent
FILES=("goal_distractors.py","distractor_study.py","DISTRACTORS.md","test_goal_distractors.py","nocur_screen.py","PORTABLE_GPU.md","portable-requirements.txt","portable_setup.py","portable_run.py","portable_collect.py",
       "test_portable.py","cubes.sh","arm_shuffle.patch","gcivl_goal.patch","crl_goal.patch","study_hardware.py",
       "test_crl_goals.sh","test_gcivl_goals.sh","confirm_report.py","refined_report.py","crl_report.py",
       "test_crl_report.py","test_refined_report.py","scene_diagnosis.py","crl_ordering.py",
       "results/confirm_v1_tier1_evaluations.csv","results/confirm_v1_tier2_evaluations.csv","results/confirm_v1_tier3_evaluations.csv",
       "results/scene_value_diagnosis.csv","results/triple_value_diagnosis.csv")


def build(upstream,target):
    check_file(upstream,ARCHIVE_SHA)
    with target.open("wb") as output, gzip.GzipFile(fileobj=output,mode="wb",mtime=0,filename="") as compressed:
        with tarfile.open(fileobj=compressed,mode="w") as bundle:
            for name,path in [(f,ROOT/f) for f in FILES]+[("ogbench-source.tar.gz",upstream)]:
                content=path.read_bytes()
                info=tarfile.TarInfo("goal-learning-gpu/"+name)
                info.size=len(content)
                info.mode=0o755 if name.endswith(".sh") else 0o644
                bundle.addfile(info,io.BytesIO(content))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--upstream-archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    build(args.upstream_archive,args.output)
