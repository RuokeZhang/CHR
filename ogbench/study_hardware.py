"""Run provenance for paired confirmation on Slurm or standalone GPUs."""
import json
import os
from pathlib import Path
import socket
import sys


def capture(directory):
    import jax
    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise ValueError(f"Expected exactly one visible GPU, got {devices}")
    record = dict(platform=os.environ["OG_STUDY_PLATFORM"], gpu_model=devices[0].device_kind,
                  gpu_profile=os.environ["OG_GPU_PROFILE"], hostname=socket.gethostname(),
                  xla_flags=os.environ.get("XLA_FLAGS",""), cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG",""))
    path = directory / "hardware.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Hardware changed at {directory}")
    else:
        with path.open("x") as stream:
            json.dump(record, stream, sort_keys=True)


def platform_key(record):
    fields = tuple(record[k] for k in ("platform", "gpu_model", "gpu_profile"))
    if not all(fields):
        raise ValueError("Incomplete platform or GPU provenance")
    return fields


def tier_hardware(records):
    identities = {platform_key(r) for r in records}
    if len(identities) != 1:
        raise ValueError(f"Mixed or missing tier hardware: {sorted(identities)}")
    return identities.pop()


def verify_default(folder):
    root = folder.parents[2]
    record = json.loads((root / "hardware.json").read_text())
    platform_key(record)
    if record["xla_flags"] or record["cublas_workspace"]:
        raise ValueError(f"Unexpected compiler settings at {root}")
    if (root / "completed.txt").read_text().strip() != "0":
        raise ValueError(f"Incomplete run at {root}")
    return record


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
