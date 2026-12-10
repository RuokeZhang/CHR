"""Set up the pinned Linux GPU bundle and verify the official compressed play datasets."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

COMMIT="6eda27402c69681cfe584cc9f3a3fe2a24ec9163"
ARCHIVE_SHA="65372dfab49571c587b6dda23bf9d4808238f5285e4abbe9efbacdfc5c1f3dd4"
BASE_URL="https://rail.eecs.berkeley.edu/datasets/ogbench/"
HASHES={
"cube-double":("a73d1a33d029cedb8bc170ef94791ec585fa2d9450096f4f2a02b8cfbcf608c9","b1fcdf4bd40750351a58d0d491d6be198366ce898f0c6a2e4cb5db331966013e"),
"cube-triple":("4e09a9f5ba7eaba59350dbef7e85887b9a2746490c69eaa83af34a3f9029202b","bd6cb3817fc464d7afc50bd90d766f353bc5b8d097579c70afe680a9aa0404a6"),
"scene":("66625e0cd9f2fcf92f5988f4d1bedeb2aa8b1e748316e507e89f4a9afb87c341","6700c42a1602fa4a9457414395613d9d8ad6350181662a79751ca02dc0423cb2"),
"puzzle-4x4":("396a029c4c347498eed3e21cd85f99c72c56f786e84c29787715808f27cdfe8a","472324d739ed9d029600fd112738d2602b15a7a3039d03ce91265b65c5943d4d")}


def check_file(path,expected):
    with path.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    if digest!=expected:
        raise ValueError(f"SHA-256 mismatch in {path}: {digest}")


def prepare(root,data_dir,source_only=False,verify_only=False):
    archive=root/"ogbench-source.tar.gz"
    check_file(archive,ARCHIVE_SHA)
    source=root/"upstream"
    if not source.exists():
        if verify_only: raise FileNotFoundError(source)
        with tempfile.TemporaryDirectory(dir=root) as work:
            subprocess.run(["tar","-xzf",str(archive),"-C",work],check=True)
            extracted=Path(work)/("ogbench-"+COMMIT)
            for file,before,after in (("ogbench/utils.py","'~/.ogbench/data'",'os.environ["OGBENCH_DATA_DIR"]'),
                                      ("impls/utils/log_utils.py","mode='online'",'mode="disabled"')):
                path=extracted/file
                text=path.read_text()
                if text.count(before)!=1: raise ValueError(path)
                path.write_text(text.replace(before,after))
            extracted.rename(source)
    code_digest=hashlib.sha256()
    for path in sorted(source.rglob("*"),key=lambda path:path.as_posix()):
        if path.suffix in (".py",".xml") and path.is_file():
            checksum=hashlib.sha256(path.read_bytes()).hexdigest()
            code_digest.update(f"{path.relative_to(source).as_posix()}\0{checksum}\n".encode())
    if code_digest.hexdigest()!="7c5b3080310db8f259270d9b54b6f7fabee406947791d63bf40ce6f72f69035b":
        raise ValueError("Pinned Python sources or environment XML have changed")
    if source_only:return
    data_dir.mkdir(parents=True,exist_ok=True)
    for env,hashes in HASHES.items():
        for suffix,digest in zip(("", "-val"),hashes):
            target=data_dir/f"{env}-play-v0{suffix}.npz"
            if not target.exists():
                if verify_only: raise FileNotFoundError(target)
                with tempfile.NamedTemporaryFile(dir=data_dir,delete=True) as tmp:
                    subprocess.run(["curl","-fL","--retry","3","-o",tmp.name,BASE_URL+target.name],check=True)
                    check_file(Path(tmp.name),digest)
                    os.link(tmp.name,target)
            check_file(target,digest)
            print("Verified",target,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-dir",type=Path,default=Path("data"))
    parser.add_argument("--source-only",action="store_true")
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    prepare(Path(__file__).resolve().parent,args.data_dir.resolve(),args.source_only,args.verify_only)
