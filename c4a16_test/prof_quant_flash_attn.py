"""Profile a named C4A16 attention case with msprof task timing."""

import argparse
import json
import shlex
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

from .common.golden_cache import save_json
from .common.perf_profiler import collect, worker
from .quant_flash_attn_paramset_common import as_case
from .quant_flash_attn_paramset_debug import get_cases as debug_cases
from .quant_flash_attn_paramset_func_rdv import get_cases as accuracy_cases
from .quant_flash_attn_paramset_perf_rdv import get_cases as performance_cases, performance_params, with_kv_layout


def named_cases():
    cases = {p["name"]: p for p in accuracy_cases("full", "all") + debug_cases()}
    for case_set in ("document", "all", "mxfp8", "bench16k"):
        cases.update((p["name"], performance_params(with_kv_layout(p, "PA_BNBD")))
                     for p in performance_cases("full", "all", case_set))
    return cases


def profile_case(name, output, *, inputs="random", device_id=0, warmup=3, rounds=5, repeats=20,
                 msprof="msprof", params=None):
    output = Path(output).resolve()
    params = named_cases()[name] if params is None else params
    as_case(params)
    if device_id < 0 or min(warmup, rounds, repeats) < 1:
        raise ValueError("Invalid device ID or profiling counts")
    output.mkdir(parents=True, exist_ok=False)
    spec = output / "case.json"
    save_json(spec, params)
    application = shlex.join([
        sys.executable, "-B", "-m", "c4a16_test.prof_quant_flash_attn", name, str(output),
        "--inputs", inputs, "--device-id", str(device_id), "--warmup", str(warmup), "--rounds", str(rounds),
        "--repeats", str(repeats), "--worker-case-file", str(spec),
    ])
    cmd = [msprof, f"--application={application}", f"--output={output / 'msprof'}",
           "--task-time=on", "--aic-metrics=PipeUtilization"]
    save_json(output / "command.json", cmd)
    with (output / "msprof.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    tasks, hashes = collect(output / "msprof", warmup + rounds * repeats)
    timings = [task["time_us"] for task in tasks[warmup:]]
    samples = [mean(timings[start:start+repeats]) for start in range(0, len(timings), repeats)]
    center = median(samples)
    result = json.loads((output / "operator.json").read_text(encoding="utf-8"))
    result.update(metric="msprof_task_us", time_us=center, samples_us=samples,
                  min_us=min(samples), max_us=max(samples), spread_pct=(max(samples)-min(samples))*100/center,
                  warmup=warmup, rounds=rounds, repeats=repeats, task_count=len(tasks), source_csv_sha256=hashes)
    save_json(output / "tasks.json", tasks)
    save_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="Exact case name from the functional or performance parameter tables")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--inputs", choices=("random", "bank"), default="random")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--msprof", default="msprof")
    parser.add_argument("--worker-case-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_case_file:
        return worker(args, as_case(json.loads(args.worker_case_file.read_text())))
    try:
        result = profile_case(args.case, args.output, inputs=args.inputs, device_id=args.device_id,
                              warmup=args.warmup, rounds=args.rounds, repeats=args.repeats, msprof=args.msprof)
    except KeyError as error:
        parser.error(f"Unknown case {error.args[0]}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
