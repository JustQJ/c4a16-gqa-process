"""Run gen → cpu → npu → compare with the C4A16 cache and public API."""

from dataclasses import asdict
import json
from pathlib import Path

import torch

from ..quant_flash_attn_paramset_common import DEFAULT_REFERENCE_BACKEND, as_case
from . import golden_cache, quant_flash_attn_golden as golden, result_compare_method
from .graph_replay import run_accuracy


def identities(case, profile, reference_backend=DEFAULT_REFERENCE_BACKEND, schedule_id=None):
    recipe = golden.generate_data(case, profile)
    identity = golden_cache.digest(recipe)
    key = dict(inputs=identity, mask=case.mask, lse=case.lse, golden="fp64-v1")
    if reference_backend == "kernel":
        key.update(golden="fia-tiles-v1", schedule=schedule_id)
    return recipe, identity, golden_cache.digest(key)


def execute_test(params, golden_mode, cache_dir, execution_options, runtime=None):
    case = as_case(params)
    mode = set(golden_mode)
    opt = execution_options
    profile, backend = opt.inputs, params["reference_backend"]
    cache, output = Path(cache_dir), Path(opt.output)
    record_file = output / "records" / case.suite / f"{case.name}.json"
    cache_slot = golden_cache.cache_run_slot(cache, case.suite, case.name, profile, opt.npu_mode,
                                           case.kv_layout, case.scale_dtype)
    recipe, input_id, _ = identities(case, profile)
    recipe_file = cache / "inputs" / f"{input_id}.json"
    schedule_id = None
    if backend == "kernel":
        schedule_index = cache_slot / "schedule.json"
        if runtime is not None and bool(mode & {"cpu", "npu"}):
            metadata = runtime.fetch_metadata(case)
            schedule_id = golden_cache.digest(dict(metadata=metadata.tolist(), input_id=input_id,
                                                   producer=runtime.provenance))
            golden_cache.save_tensor(cache / "schedule" / f"{schedule_id}.pt", schedule_id, (metadata,))
            golden_cache.save_json(schedule_index, dict(input_id=input_id, schedule_id=schedule_id))
        elif mode & {"cpu", "npu", "compare"}:
            saved = json.loads(schedule_index.read_text())
            if saved["input_id"] != input_id:
                raise ValueError("Metadata cache belongs to a different input")
            schedule_id = saved["schedule_id"]
            metadata, = golden_cache.load_tensor(cache / "schedule" / f"{schedule_id}.pt", schedule_id)
    _, _, reference_id = identities(case, profile, backend, schedule_id)
    reference_file = cache / "cpu" / f"{reference_id}.pt"
    provenance = runtime.provenance if runtime is not None else {"backend": "cpu", "torch": str(torch.__version__)}
    saved_run = None
    if "compare" in mode and "npu" not in mode:
        saved_run = json.loads((cache_slot / "npu.json").read_text())
        if saved_run["input_id"] != input_id:
            raise ValueError("NPU cache belongs to a different input")
        provenance = saved_run["provenance"]
    phase = opt.phase or opt.golden_mode
    record = dict(case=asdict(case), profile=profile, mode=opt.npu_mode, phase=phase,
                  stages=sorted(mode), input_id=input_id, reference_id=reference_id, provenance=provenance,
                  reference_backend=backend, fp64_reference=opt.fp64_reference)
    if "compare" in mode:
        record["attention_rule"] = result_compare_method.ATTENTION_RULE
        if case.lse:
            record["lse_tolerances"] = dict(zip(("atol", "rtol"), result_compare_method.LSE_TOLERANCES))
    if "npu" in mode:
        record["replays"] = opt.replays if opt.npu_mode == "graph" else 0
    if saved_run:
        record["saved_npu_run_id"] = saved_run["run_id"]
    run_id = golden_cache.digest(record)
    archived = output / "npu" / case.suite / f"{case.name}.pt"
    target = cache / "npu" / f"{run_id}.pt"
    if opt.resume and record_file.exists():
        previous = json.loads(record_file.read_text())
        if (previous.get("run_id") == run_id and previous.get("status") == "passed"
                and recipe_file.exists() and ("cpu" not in mode or reference_file.exists())
                and ("npu" not in mode or target.exists()) and (not opt.save_npu or "npu" not in mode or archived.exists())):
            return previous.get("metrics")
    record["run_id"] = run_id
    try:
        if "gen" in mode:
            golden_cache.save_json(recipe_file, recipe)
        elif json.loads(recipe_file.read_text()) != json.loads(json.dumps(recipe)):
            raise ValueError("Input recipe does not match the requested configuration")
        reference = None
        if "cpu" in mode:
            if reference_file.exists():
                reference = golden_cache.load_tensor(reference_file, reference_id)
            else:
                if backend == "kernel":
                    from .cpu_mxfp4_golden_kernel import cpu_mxfp4_golden_kernel
                    reference = cpu_mxfp4_golden_kernel(case, profile, metadata)
                else:
                    reference = golden.cpu_mxfp4_golden(case, profile)
                result_compare_method.check_outputs(case, reference)
                golden_cache.save_tensor(reference_file, reference_id, reference)
        if "npu" in mode:
            call, buffers, summary = runtime.prepare(case, profile)
            record["metadata"] = summary
            actual = run_accuracy(call, buffers, opt.npu_mode, opt.replays)
            result_compare_method.check_outputs(case, actual)
            golden_cache.save_tensor(target, run_id, actual)
            pointer = dict(input_id=input_id, run_id=run_id, provenance=provenance, metadata=summary)
            golden_cache.save_json(cache_slot / "npu.json", pointer)
            if opt.save_npu:
                # Keep the reference package's exported NPU output next to the phase report.
                golden_cache.save_tensor(archived, run_id, actual)
        elif saved_run:
            record["metadata"] = saved_run["metadata"]
            npu_id = saved_run["run_id"]
            actual = golden_cache.load_tensor(cache / "npu" / f"{npu_id}.pt", npu_id)
        if "compare" in mode:
            if reference is None:
                reference = golden_cache.load_tensor(reference_file, reference_id)
            metrics = result_compare_method.compare(case, reference, actual)
            record["metrics"] = metrics
            if opt.fp64_reference and backend == "kernel":
                from .reference_metrics import reference_gap
                fp64 = golden.cpu_mxfp4_golden(case, profile)
                record["fp64_gap"] = dict(npu=reference_gap(actual, fp64), cpu=reference_gap(reference, fp64))
            if any(not result["passed"] for result in metrics.values()):
                raise AssertionError(f"{case.name}: {metrics}")
    except Exception as error:
        golden_cache.save_json(record_file, dict(record, status="failed", message=str(error)))
        raise
    golden_cache.save_json(record_file, dict(record, status="passed"))
    return record.get("metrics")
