"""Verify cases generated directly by the package parameter sets."""

from collections import Counter
from itertools import product

from ..quant_flash_attn_paramset_common import as_case
from ..quant_flash_attn_paramset_func_rdv import get_cases, scenarios
from ..quant_flash_attn_paramset_qwen3_8b import get_accuracy_cases, get_performance_cases


def test_accuracy_matrix_expands_directly_from_parameter_sets():
    params = get_cases("small", "all")
    assert {case["reference_backend"] for case in params} == {"kernel"}
    cases = list(map(as_case, params))
    by_name = {case.name: case for case in cases}
    assert len(by_name) == len(cases) == 864
    assert Counter(c.suite for c in cases) == {
        "document_small_d128": 612, "document_small_d256": 204,
        "qwen3_8b": 20, "qwen3_8b_page256": 16, "bench16k": 12,
    }
    document = scenarios("small")
    assert len(document) == 51
    for shape, tp, layout, mask in product(document, (1, 2, 4), ("TND", "N2TGD"), (0, 3)):
        name = f"qwen3_30b_TP{tp}_{shape['name']}_{layout}_M{mask}_LSE1"
        case = by_name[name]
        assert (case.heads, case.kv_heads, case.dim) == (32 // tp, 4 // tp, 128)
        assert (case.page, case.mask, case.lse) == (shape["page"], mask, True)
        assert (case.q_lengths, case.used_kv) == (tuple(shape["qlens"]), tuple(shape["klens"]))
        assert (case.used_q is None) == (layout == "N2TGD")
    for shape, layout, mask in product(document, ("TND", "N2TGD"), (0, 3)):
        name = f"qwen36_35b_TP2_{shape['name']}_{layout}_M{mask}_LSE1"
        case = by_name[name]
        assert (case.heads, case.kv_heads, case.dim, case.tp) == (8, 1, 256, 2)
        assert (case.page, case.mask, case.lse, case.seed, case.scale) == (shape["page"], mask, True, 421, 1 / 16)
        assert (case.q_lengths, case.used_kv) == (tuple(shape["qlens"]), tuple(shape["klens"]))
        assert (case.used_q is None) == (layout == "N2TGD")


def test_qwen_pool_and_long_sequence_counts():
    for suite, page, pages, count in (("qwen3_8b", 128, 65536, 20), ("qwen3_8b_page256", 256, 32768, 16)):
        cases = get_performance_cases("small", suite)
        assert len(cases) == len(get_accuracy_cases("small", suite)) == count
        assert [c["name"] for c in cases] == [c["name"] for c in get_accuracy_cases("small", suite)]
        assert all((c["N_q"], c["N_kv"], c["D"], c["page"], c["kv_cache_num_blocks"])
                   == (32, 8, 128, page, pages) for c in cases)


def test_bank_matches_expanded_paged_fp64():
    from dataclasses import replace
    import torch
    from .cpu_mxfp4_golden_fp64 import cpu_golden
    from .quant_flash_attn_golden import BANK_TOKENS, page_mapping, pattern_bank, query_tensor, cpu_mxfp4_golden
    template = as_case(get_cases("small")[0])
    case = replace(template, heads=4, kv_heads=2, page=64, cu_q=(0, 5, 10, 12),
                   used_q=(4, 3, 2), used_kv=(129, 2, 0), max_q=5, max_kv=129, mask=3, lse=True)
    table, assigned, patterns = page_mapping(case)
    cache = []
    for tensor in pattern_bank(case):
        payload = torch.zeros((case.pages, case.kv_heads, case.page, tensor.shape[-1]), dtype=tensor.dtype)
        payload[assigned] = tensor[patterns].repeat(1, 1, case.page // BANK_TOKENS, 1)
        cache.append(payload)
    expected = cpu_golden(
        query_tensor(case), *cache, block_table=table, cu_seqlens_q=torch.tensor(case.cu_q),
        seqused_q=torch.tensor(case.used_q), seqused_kv=torch.tensor(case.used_kv), softmax_scale=case.scale,
        mask_mode=case.mask, return_softmax_lse=True,
    )
    actual = cpu_mxfp4_golden(case, "bank")
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=1e-6)


def test_fia_bf16_accepts_exactly_half_percent_outside_tolerance():
    import torch
    from .result_compare_method import compare_attention
    reference = torch.ones(200, dtype=torch.bfloat16)
    actual = reference.clone()
    actual[0] = 1 + 2 ** -7  # One BF16 ULP at 1.0 fits the selected rule.
    actual[1] = 1.015625
    result = compare_attention(actual, reference)
    assert result["atol"] == 1e-4
    assert result["rtol"] == 0.0078125
    assert result["mismatched"] == 1
    assert result["pass_fraction"] == 0.995
    assert abs(result["max_normalized_mismatch"] - 0.015625 / 1.015625) < 1e-8
    assert result["passed"]

    actual[2] = 1.015625
    result = compare_attention(actual, reference)
    assert result["mismatched"] == 2
    assert not result["passed"]


def test_lse_requires_every_finite_element_to_pass():
    from dataclasses import replace
    import torch
    from .result_compare_method import compare
    template = as_case(get_cases("small")[0])
    case = replace(template, heads=1, kv_heads=1, used_q=(2,), cu_q=(0, 2), max_q=2, mask=0)
    out = torch.zeros((2, 1, case.dim), dtype=torch.bfloat16)
    lse = torch.tensor([[0., 2.]], dtype=torch.float32)
    actual_lse = torch.tensor([[2e-5, 2.009]], dtype=torch.float32)
    metrics = compare(case, (out, lse), (out, actual_lse))
    assert metrics["attention"]["passed"]
    assert metrics["lse"]["atol"] == 2.5e-5
    assert metrics["lse"]["rtol"] == 0.005
    assert metrics["lse"]["passed"]

    actual_lse[0, 0] = 3e-5
    metrics = compare(case, (out, lse), (out, actual_lse))
    assert metrics["lse"]["mismatched"] == 1
    assert not metrics["lse"]["passed"]
