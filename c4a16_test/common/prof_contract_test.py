import pytest

from .perf_profiler import collect


def test_profiler_attributes_only_main_operator_tasks(tmp_path):
    source = tmp_path / "op_summary_1.csv"
    source.write_text(
        "OP Type,Task Duration(us),Task Start Time(us)\n"
        "FiMixedQuantFlashAttn,4.0,15\n"
        "FiMixedQuantFlashAttnMetadata,6.2,11\n"
        "FiMixedQuantFlashAttn,3.5,13\n",
        encoding="utf-8",
    )
    tasks, hashes = collect(tmp_path, 2)
    assert [task["time_us"] for task in tasks] == [3.5, 4.0]
    assert list(hashes) == [str(source)]
    with pytest.raises(ValueError, match="Expected 3"):
        collect(tmp_path, 3)


def test_named_profiler_includes_debug_and_performance_cases():
    from ..prof_quant_flash_attn import named_cases

    cases = named_cases()
    assert "qwen3_8b_decode_1" in cases
    assert "qwen3_30b_TP1_empty_and_q_padding_N2TGD_M3_LSE1" in cases
    assert "bench16k_decode_1" in cases
