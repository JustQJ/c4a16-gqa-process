"""Timing entry for the C4A16 public API."""

from dataclasses import asdict

import pytest

from .quant_flash_attn_paramset_common import as_case


@pytest.mark.perf_rdv
def test_quant_flash_attn_performance(perf_params, perf_options, request):
    case = as_case(perf_params)
    if perf_options.npu_mode == "msprof":
        from .common.golden_cache import save_json
        from .prof_quant_flash_attn import profile_case
        path = perf_options.output / "records" / case.suite / f"{case.name}.json"
        record = dict(case=asdict(case), profile=perf_options.inputs, mode="msprof",
                      phase="performance", input_id=None)
        try:
            result = profile_case(case.name, perf_options.output / "msprof" / case.name, inputs=perf_options.inputs,
                                  device_id=perf_options.device_id, warmup=perf_options.warmup,
                                  rounds=perf_options.rounds, repeats=perf_options.repeats, params=perf_params)
        except Exception as error:
            save_json(path, dict(record, status="failed", message=str(error)))
            raise
        result.pop("case")
        save_json(path, dict(record, **result, status="passed"))
    else:
        from .common.perf_runner import execute_performance
        runtime = request.getfixturevalue("runtime")
        baseline = request.getfixturevalue("fia_v5") if perf_options.compare_fia_v5 else None
        execute_performance(case, perf_options, runtime, fia_v5=baseline)
