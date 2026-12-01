"""Profile one C4A16 case and attribute exactly one main task to each eager call."""

import csv
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def collect(directory, count):
    paths = sorted(directory.rglob("op_summary_*.csv"))
    tasks = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("OP Type", "").strip() != "FiMixedQuantFlashAttn":
                    continue
                duration = float(row["Task Duration(us)"])
                start = float(row["Task Start Time(us)"])
                if not math.isfinite(duration) or duration <= 0 or not math.isfinite(start):
                    raise ValueError(f"Invalid main task timing in {path}")
                tasks.append(dict(time_us=duration, start_us=start, source=str(path), row=row))
    if len(tasks) != count:
        raise ValueError(f"Expected {count} FiMixedQuantFlashAttn tasks, found {len(tasks)} in {directory}")
    return sorted(tasks, key=lambda task: task["start_us"]), {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }


def worker(args, case):
    import os
    import torch
    from .test_runner import identities
    from .golden_cache import save_json
    from .operator_api import Runtime

    torch.set_num_threads(1)
    os.environ["FLASHINFER_NPU_JIT_DISABLE"] = "1"
    with TemporaryDirectory(prefix="c4a16-profile-") as alias_dir:
        runtime = Runtime(Path(alias_dir), args.device_id)
        call, _, metadata = runtime.prepare(case, args.inputs)
        torch.npu.synchronize()
        for _ in range(args.warmup + args.rounds * args.repeats):
            call()
        torch.npu.synchronize()
        save_json(args.output / "operator.json", dict(
            case=case.name, profile=args.inputs, metadata=metadata,
            input_id=identities(case, args.inputs)[1], provenance=runtime.provenance,
        ))


