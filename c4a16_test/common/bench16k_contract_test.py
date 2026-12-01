"""Check the source bench16k inventory and C4A16 schedule coverage."""

from dataclasses import replace

import pytest

from ..quant_flash_attn_paramset_bench16k import get_accuracy_cases, get_performance_cases
from ..quant_flash_attn_paramset_common import as_case
from ..quant_flash_attn_paramset_func_rdv import get_cases
from ..quant_flash_attn_paramset_perf_rdv import performance_params


def test_bench16k_retains_original_d256_contract():
    accuracy, performance = get_accuracy_cases(), get_performance_cases()
    assert (len(accuracy), len(performance)) == (12, 16)
    assert all(p["D"] == 256 and p["kv_cache_num_blocks"] == 31374 for p in accuracy)
    assert all(as_case(p).dim == 256 and as_case(p).pages == 31374 for p in accuracy)
    assert all(as_case(performance_params(p)).dim == 256 for p in performance)


@pytest.mark.parametrize("grouped, heads", [(False, 1), (True, 4)])
@pytest.mark.parametrize("dim, kv_tile", [(128, 512), (256, 256)])
def test_cpu_kernel_reference_decodes_split_kv_schedule(grouped, heads, dim, kv_tile):
    import torch

    from .cpu_mxfp4_golden_kernel import cpu_mxfp4_golden_kernel
    from .mxfp4_schedule import decode_sections
    from .quant_flash_attn_golden import cpu_mxfp4_golden

    p = get_cases("small")[1]
    kv = kv_tile + 1
    case = replace(as_case(p), heads=heads, kv_heads=1, dim=dim, used_kv=(kv,), max_q=1, max_kv=kv,
                   source_q_scale_layout="N2TGD" if grouped else "TND")
    header = [1, 1, 16, kv_tile, 2, 4, int(grouped)] + [0] * 9
    fa = [0, 0, 0, 0, 0, 1, 0] + [0] * 9 + [0, 0, 1, 1, 0, 0, 1] + [0] * 9
    fd = [0, 0, 0, 2, 0, heads] + [0] * 58
    metadata = torch.tensor(header + fa + fd, dtype=torch.int32)
    assert decode_sections(metadata, case)[0] == [
        (head, 0, 1, ((0, kv_tile), (kv_tile, kv))) for head in range(heads)
    ]
    reference = cpu_mxfp4_golden(case, "bank")
    actual = cpu_mxfp4_golden_kernel(case, "bank", metadata)
    torch.testing.assert_close(actual[0], reference[0], atol=0.002, rtol=0.01)
    torch.testing.assert_close(actual[1], reference[1], atol=1e-5, rtol=1e-5)
    metadata[16 + 3] = 1
    with pytest.raises(ValueError, match="Discontinuous|Incomplete"):
        decode_sections(metadata, case)


def test_grouped_causal_schedule_splits_a_token_across_query_tiles():
    import torch

    from .mxfp4_schedule import decode_sections

    case = replace(as_case(get_cases("small")[1]), heads=3, kv_heads=1, cu_q=(0, 12),
                   used_q=None, max_q=12, used_kv=(24,), max_kv=24, mask=3,
                   source_q_scale_layout="N2TGD")
    header = [1, 0, 32, 512, 1, 2, 1] + [0] * 9
    fa = [0, 0, 0, 1, 0, 0, 0] + [0] * 9
    metadata = torch.tensor(header + fa + [0] * 32, dtype=torch.int32)
    assert decode_sections(metadata, case)[0] == [
        (0, 0, 11, ((0, 23),)), (1, 0, 11, ((0, 23),)), (2, 0, 10, ((0, 23),)),
        (0, 11, 12, ((0, 24),)), (1, 11, 12, ((0, 24),)), (2, 10, 12, ((0, 24),)),
    ]
