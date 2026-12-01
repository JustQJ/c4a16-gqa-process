"""Functional accuracy against CPU golden or CANN FIA V5."""

from dataclasses import asdict

import pytest

from . import quant_flash_attn_paramset_func_rdv as paramset
from .quant_flash_attn_paramset_common import as_case


@pytest.mark.func_rdv
@pytest.mark.ci
def test_quant_flash_attn_mxfp4(params, golden_mode, cache_dir, execution_options, request):
    if execution_options.compare_fia_v5:
        compare_fia_v5(as_case(params), request.getfixturevalue("runtime"),
                       request.getfixturevalue("fia_v5"), execution_options)
        return

    from .common import test_runner
    test_runner.execute_test(params, golden_mode, cache_dir, execution_options,
                             request.getfixturevalue("accuracy_runtime"))


def compare_fia_v5(case, runtime, fia_v5, options):
    import torch

    from .common.golden_cache import save_json
    from .common.graph_replay import run_accuracy
    from .common.result_compare_method import compare
    from .common.test_runner import identities

    profile = options.inputs
    path = options.output / "records" / case.suite / f"{case.name}.json"
    record = dict(case=asdict(case), phase="fia_v5_accuracy", mode=options.npu_mode, profile=profile,
                  input_id=identities(case, profile)[1],
                  provenance=dict(flashinfer=runtime.provenance, fia_v5=fia_v5.provenance))
    try:
        inputs = runtime.inputs(case, profile)
        call, outputs, metadata = runtime.prepare(case, profile, inputs=inputs)
        record["metadata"] = metadata
        actual, lse = run_accuracy(call, outputs, options.npu_mode, options.replays)
        reference = torch.empty_like(outputs[0])
        mask = runtime.mask if case.mask == 3 else None
        with fia_v5.prepare(case, inputs, mask, reference) as baseline:
            expected, = run_accuracy(baseline, (reference,), options.npu_mode, options.replays)
        metrics = compare(case, (expected, lse), (actual, lse))
        metrics["attention"]["bitwise_different"] = int((actual.view(torch.int16) != expected.view(torch.int16)).sum())
        record["metrics"] = metrics
        assert metrics["attention"]["passed"], metrics["attention"]
    except Exception as error:
        save_json(path, dict(record, status="failed", message=str(error)))
        raise
    save_json(path, dict(record, status="passed"))
