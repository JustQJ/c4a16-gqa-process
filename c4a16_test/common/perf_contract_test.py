import csv
import json

import pytest

from .golden_cache import save_json
from .perf_report import compare


def test_comparison_requires_matched_input_and_emits_ratio(tmp_path):
    baseline, candidate, output = (tmp_path / name for name in ("baseline", "candidate", "comparison"))
    relative = "records/qwen3_8b/decode.json"
    record = dict(
        case=dict(name="decode", suite="qwen3_8b", kind="decode"), phase="performance", status="passed",
        provenance=dict(backend="ascendc", device_id=0, visible_devices="7", device_name="Ascend950",
                        torch="2.10", torch_npu="2.10", cann_home="/cann"),
        profile="bank", input_id="same-shape-and-seed", metric="npu_event_us", warmup=3, rounds=5, repeats=20,
    )
    save_json(baseline / relative, dict(record, mode="eager", time_us=8))
    save_json(candidate / relative, dict(record, mode="graph", time_us=4))
    compare(baseline, candidate, output)
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["cases"] == 1
    with (output / "comparison.csv").open(encoding="utf-8") as file:
        assert float(next(csv.DictReader(file))["baseline_over_candidate"]) == 2
    save_json(candidate / relative, dict(record, mode="graph", time_us=4, input_id="different"))
    with pytest.raises(ValueError, match="Different inputs"):
        compare(baseline, candidate, output)


def test_performance_shards_preserve_source_case_names():
    from ..quant_flash_attn_paramset_perf_rdv import get_cases, shard_cases

    selected = get_cases("small", "all", "all")
    shards = [shard_cases(selected, index, 5) for index in range(5)]
    assert sum(map(len, shards)) == len(selected) == 36
    assert {case["name"] for case in selected} == {case["name"] for shard in shards for case in shard}
    with pytest.raises(ValueError, match="shard"):
        shard_cases(selected, 5, 5)
