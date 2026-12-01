"""Time the main C4A16 operator with fixed inputs and output buffers."""

from contextlib import ExitStack
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median

import torch

from .test_runner import identities
from .golden_cache import digest, save_json
from .graph_replay import capture, compare_replays, poison
from .result_compare_method import compare


def measure(calls, options):
    for call in calls:
        for _ in range(options.warmup):
            call()
    torch.npu.synchronize()

    samples = [[] for _ in calls]
    for _ in range(options.rounds):
        for call, durations in zip(calls, samples, strict=True):
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            begin.record()
            for _ in range(options.repeats):
                call()
            end.record()
            end.synchronize()
            durations.append(begin.elapsed_time(end) * 1000 / options.repeats)

    results = []
    for durations in samples:
        if any(not math.isfinite(sample) or sample <= 0 for sample in durations):
            raise AssertionError(f"Invalid NPU timing samples: {durations}")
        elapsed = median(durations)
        results.append(dict(time_us=elapsed, samples_us=durations, min_us=min(durations), max_us=max(durations),
                            spread_pct=(max(durations) - min(durations)) * 100 / elapsed))
    return results


def verified_replay(call, outputs, replays, cleanup):
    eager = tuple(t.clone() for t in outputs)
    torch.npu.synchronize()
    graph = capture(call)
    cleanup.callback(graph.reset)
    cleanup.callback(torch.npu.synchronize)
    compare_replays(graph, outputs, eager, replays)
    return graph.replay


def execute_performance(case, options, runtime, *, fia_v5=None):
    record = dict(case=asdict(case), profile=options.inputs, mode=options.npu_mode, phase="performance",
                  input_id=identities(case, options.inputs)[1], provenance=runtime.provenance,
                  warmup=options.warmup, rounds=options.rounds, repeats=options.repeats,
                  replays=options.replays if options.npu_mode == "graph" else 0, metric="npu_event_us")
    if fia_v5 is not None:
        record["fia_v5_provenance"] = fia_v5.provenance
    run_id = digest(record)
    path = Path(options.output) / "records" / case.suite / f"{case.name}.json"
    if options.resume and path.exists():
        existing = json.loads(path.read_text())
        if existing.get("status") == "passed" and existing.get("run_id") == run_id:
            return
    record["run_id"] = run_id
    try:
        with ExitStack() as cleanup:
            inputs = runtime.inputs(case, options.inputs) if fia_v5 is not None else None
            call, outputs, metadata = runtime.prepare(case, options.inputs, inputs=inputs)
            record["metadata"] = metadata
            poison(outputs)
            call()
            torch.npu.synchronize()
            if not torch.isfinite(outputs[0]).all() or torch.isnan(outputs[1]).any() or torch.isneginf(outputs[1]).any():
                raise AssertionError("Unexpected output in benchmark preflight")

            calls = [call]
            buffers = [outputs]
            if fia_v5 is not None:
                reference = torch.empty_like(outputs[0])
                mask = runtime.mask if case.mask == 3 else None
                baseline = cleanup.enter_context(fia_v5.prepare(case, inputs, mask, reference))
                poison((reference,))
                baseline()
                lse = outputs[1].cpu()
                metrics = compare(case, (reference.cpu(), lse), (outputs[0].cpu(), lse))
                record["metrics"] = metrics
                if not metrics["attention"]["passed"]:
                    raise AssertionError(metrics["attention"])
                calls.append(baseline)
                buffers.append((reference,))

            if options.npu_mode == "graph":
                calls = [verified_replay(invoke, out, options.replays, cleanup)
                         for invoke, out in zip(calls, buffers, strict=True)]
            timings = measure(calls, options)
            record.update(timings[0])
            if fia_v5 is not None:
                record.update(fia_v5_timing=timings[1],
                              fia_v5_over_flashinfer=timings[1]["time_us"] / timings[0]["time_us"])
    except Exception as error:
        save_json(path, dict(record, status="failed", message=str(error)))
        raise
    save_json(path, dict(record, status="passed"))
