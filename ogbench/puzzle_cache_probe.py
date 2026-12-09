"""Trace which archived GPU update binary moves Puzzle value weights on one seed-9 minibatch."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def checksum(values):
    digest=hashlib.sha256()
    for array in values:
        digest.update(np.asarray(array).tobytes())
    return digest.hexdigest()


def probe(arm, output):
    import jax
    from jax._src import compiler, compilation_cache
    from utils.datasets import Dataset, GCDataset
    from utils.env_utils import make_env_and_datasets

    archive=Path("../confirm-v1").resolve()
    job=(archive/f"receipts/gciql-puzzle-4x4-{arm}-smoke.id").read_text().strip()
    source=archive/f"runs/confirm-{job}/seed-9/{arm}"
    sys.path.insert(0,str(source))
    from gciql_arm import ARM_MODE, GCIQLAgent, get_config
    assert ARM_MODE==arm
    config=get_config()
    config.alpha=1.
    _,train,_=make_env_and_datasets("puzzle-4x4-play-v0")
    dataset=GCDataset(Dataset.create(**train),config)
    np.random.seed(9)
    example=dataset.sample(1)
    agent=GCIQLAgent.create(9,example["observations"],example["actions"],config)
    batch=dataset.sample(1024)
    output.mkdir(exist_ok=True)
    metadata={"arm":arm,"smoke_job":job,"minibatch_hash":checksum(batch[k] for k in sorted(batch)),
              "init_hash":checksum(jax.tree_util.tree_leaves(agent.network.params))}
    candidates=[]
    for path in (archive/"search/jax-cache").glob("jit_update-*-cache"):
        raw=compilation_cache.decompress_executable(path.read_bytes())
        binary,seconds=compilation_cache.extract_executable_and_time(raw)
        if str(source).encode() in binary:
            candidates.append((path,binary,seconds))
    (path,binary,seconds),=candidates
    read=compiler._cache_read
    def inspect(module_name, cache_key, options, backend):
        if module_name!="jit_update":
            return read(module_name,cache_key,options,backend)
        metadata["requested_key"]=cache_key
        metadata["archived_key"]=path.name.removesuffix("-cache")
        metadata["binary_sha256"]=hashlib.sha256(binary).hexdigest()
        executable=backend.deserialize_executable(binary,options)
        hlo,=executable.hlo_modules()
        (output/f"{arm}.hlo").write_text(hlo.to_string())
        return executable,seconds
    compiler._cache_read=inspect
    updated,info=agent.update(batch)
    assert "binary_sha256" in metadata
    for key in ("value/value_loss","critic/critic_loss"):
        metadata[key]=float(info[key])
    from flax.traverse_util import flatten_dict
    arrays={"/".join(key):np.asarray(value) for key,value in flatten_dict(updated.network.params).items()}
    np.savez(output/f"{arm}.npz",**arrays)
    for _ in range(9):
        updated,_=updated.update(dataset.sample(1024))
    import pickle
    checkpoint,=source.glob("dummy/puzzle-4x4/*/params_10.pkl")
    with checkpoint.open("rb") as stream:
        original=flatten_dict(pickle.load(stream)["agent"]["network"]["params"])
    current=flatten_dict(updated.network.params)
    for name in ("value","critic","target_critic","actor"):
        metadata[name+"_max_abs_vs_archived_step10"]=max(float(np.max(abs(np.asarray(current[k])-original[k])))
                                                          for k in original if k[0]=="modules_"+name)
    (output/f"{arm}.json").write_text(json.dumps(metadata,indent=2)+"\n")


def kernels(path):
    import re
    from collections import defaultdict
    result=defaultdict(list)
    for line in path.read_text().splitlines():
        op=re.search(r'metadata=\{op_name="([^"]+)"',line)
        if not op or "modules_actor" in op[1] or "backend_config={" not in line:
            continue
        config=json.JSONDecoder().raw_decode(line.split("backend_config=",1)[1])[0]
        if "gemm_backend_config" in config:
            backend="cuBLAS "+str(config["gemm_backend_config"].get("selected_algorithm","default"))
        elif "triton_gemm_config" in config.get("fusion_backend_config",{}):
            backend="Triton "+json.dumps(config["fusion_backend_config"]["triton_gemm_config"],sort_keys=True)
        else:
            continue
        result[op[1]].append(backend)
    return result


def compare(output):
    from confirm_report import write_once
    left,right=[json.loads((output/f"{arm}.json").read_text()) for arm in ("arm-drop-value","arm-drop-both")]
    assert left["minibatch_hash"]==right["minibatch_hash"] and left["init_hash"]==right["init_hash"]
    rows=[]
    with np.load(output/"arm-drop-value.npz") as first,np.load(output/"arm-drop-both.npz") as second:
        assert sorted(first.files)==sorted(second.files)
        for key in sorted(first.files):
            diff=np.abs(first[key]-second[key])
            rows.append(dict(parameter=key,different=int(np.count_nonzero(diff)),entries=diff.size,max_abs=float(diff.max())))
    write_once(Path("results/puzzle_archived_update.csv"),rows)
    # Preserve the one-step provenance file and store the ten-step cross-check separately.
    verification=[{k:v for k,v in row.items() if k=="arm" or k.endswith("_step10")} for row in (left,right)]
    if len(verification[0])>1:
        write_once(Path("results/puzzle_archived_step10.csv"),verification)
    write_once(Path("results/puzzle_archived_provenance.csv"),[{k:v for k,v in row.items() if not k.endswith("_step10")}
                                                                for row in (left,right)])
    for row in rows:
        if row["different"] and not row["parameter"].startswith("modules_actor/"):
            print(row)
    first,second=[kernels(output/f"{arm}.hlo") for arm in ("arm-drop-value","arm-drop-both")]
    choices=[dict(operation=name,value_only="; ".join(sorted(first[name])),both="; ".join(sorted(second[name])))
             for name in sorted(first.keys()|second.keys()) if sorted(first[name])!=sorted(second[name])]
    if choices:
        write_once(Path("results/puzzle_archived_kernels.csv"),choices)
    print(left,right)


if __name__=="__main__":
    output=Path("runs/puzzle-cache-probe")
    if sys.argv[1]=="compare":
        compare(output)
    else:
        probe(sys.argv[1],output)
