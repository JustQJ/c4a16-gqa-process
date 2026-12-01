"""Check the C4A16 reference and compare both public operators on Ascend950."""

import argparse
import os
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from c4a16_test.common.cpu_mxfp4_golden_fp64 import cpu_golden, decode_pages
from c4a16_test.common.result_compare_method import LSE_TOLERANCES, compare_attention


def inputs(page, *, causal, strided, lse, prefill_rows=5):
    g = torch.Generator().manual_seed(421 + page)
    q_lengths = (1, prefill_rows, 3)
    used_q, used_kv = (1, prefill_rows - 1, 3), (page + 3, 2 * page + 1, 0)
    heads, kv_heads = 4, 2
    dim, pages = 128, 6
    q = (torch.randn((sum(q_lengths), heads, dim), generator=g) * .4).to(torch.bfloat16)

    def cache(tensor):
        if not strided:
            return tensor
        backing = torch.empty((pages * 2, kv_heads * 2, *tensor.shape[2:]), dtype=tensor.dtype)
        view = backing[::2, ::2]
        view.copy_(tensor)
        return view

    shape = (pages, kv_heads, page)
    k = cache(torch.randint(256, (*shape, dim // 2), dtype=torch.uint8, generator=g))
    v = cache(torch.randint(256, (*shape, dim // 2), dtype=torch.uint8, generator=g))
    ks = cache((torch.rand((*shape, dim // 32), generator=g) * .15 + .015).to(torch.bfloat16))
    vs = cache((torch.rand((*shape, dim // 32), generator=g) * .25 + .02).to(torch.bfloat16))
    options = dict(
        block_table=torch.tensor(((4, 0, -1), (3, 4, 1), (-1, -1, -1)), dtype=torch.int32),
        cu_seqlens_q=torch.tensor((0, *accumulate(q_lengths)), dtype=torch.int32),
        seqused_q=torch.tensor(used_q, dtype=torch.int32),
        seqused_kv=torch.tensor(used_kv, dtype=torch.int32),
        softmax_scale=dim ** -0.5,
        mask_mode=3 if causal else 0,
        return_softmax_lse=lse,
    )
    return (q, k, v, ks, vs), options


def check_reference():
    raw = torch.tensor([[[[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 8]]], dtype=torch.uint8)
    scale = torch.tensor([[[[1., .5, 2., 3.]]]], dtype=torch.bfloat16)
    codes = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])
    torch.testing.assert_close(decode_pages(raw, scale).flatten().float(), codes.repeat(8) *
                               scale.flatten().repeat_interleave(32).float(), rtol=0, atol=0)
    args, options = inputs(64, causal=True, strided=True, lse=True)
    out, lse = cpu_golden(*args, **options)
    cu_q, used_q, used_kv = (options[name].tolist() for name in ("cu_seqlens_q", "seqused_q", "seqused_kv"))
    q, k, v, ks, vs = args
    for b, (q_len, kv_len) in enumerate(zip(used_q, used_kv)):
        group = q.shape[1] // k.shape[1]
        for i in range(q_len):
            allowed = max(0, kv_len - q_len + i + 1)
            t = cu_q[b] + i
            if not allowed:
                assert (out[t] == 0).all() and lse[:, t].isposinf().all()
                continue
            logical = torch.arange(allowed)
            p = options["block_table"][b, logical // k.shape[2]].long()
            idx = logical % k.shape[2]
            keys = decode_pages(k[p, :, idx], ks[p, :, idx]).double().repeat_interleave(group, dim=1)
            values = decode_pages(v[p, :, idx], vs[p, :, idx]).double().repeat_interleave(group, dim=1)
            score = torch.einsum("hd,lhd->hl", q[t].double(), keys) * options["softmax_scale"]
            expected = torch.einsum("hl,lhd->hd", torch.softmax(score, dim=1), values)
            torch.testing.assert_close(out[t], expected.bfloat16(), rtol=0, atol=0)
            torch.testing.assert_close(lse[:, t], torch.logsumexp(score, 1).float(), rtol=0, atol=1e-6)
    print("PASS CPU E2M1 codes, BF16 groups, paged causal attention, and empty rows")


def prepare_packages(directory):
    from flashinfer.ascendc import load_contract
    from flashinfer.jit.discovery import AotPackageIndex
    from flashinfer.operators.testing import vendor_directory, vendor_search_path

    index = AotPackageIndex(roots=os.environ["FLASHINFER_AOT_PATHS"].split(os.pathsep))
    vendors = []
    for op in ("mixed_quant_flash_attn", "mixed_quant_flash_attn_metadata"):
        key = f"ascendc/attention/{op}/native/Ascend950"
        descriptor, _, spec = load_contract(key)
        match = index.find(spec, descriptor=descriptor, target_soc="Ascend950")
        vendors.append(vendor_directory(match, directory))
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = vendor_search_path(vendors, replace={Path(p).name for p in vendors})


def decode_inputs(page, *, causal, lse, query_rows, kv_len):
    g = torch.Generator().manual_seed(966)
    pages = (kv_len + page - 1) // page
    shape = (pages, 2, page)
    q = (torch.randn((query_rows, 8, 128), generator=g) * .4).to(torch.bfloat16)
    k = torch.randint(256, (*shape, 64), dtype=torch.uint8, generator=g)
    v = torch.randint(256, (*shape, 64), dtype=torch.uint8, generator=g)
    ks = (torch.rand((*shape, 4), generator=g) * .15 + .015).to(torch.bfloat16)
    vs = (torch.rand((*shape, 4), generator=g) * .25 + .02).to(torch.bfloat16)
    return (q, k, v, ks, vs), dict(
        block_table=torch.randperm(pages, generator=g, dtype=torch.int32).reshape(1, -1),
        cu_seqlens_q=torch.tensor((0, query_rows), dtype=torch.int32),
        seqused_q=torch.tensor((query_rows,), dtype=torch.int32),
        seqused_kv=torch.tensor((kv_len,), dtype=torch.int32),
        softmax_scale=128 ** -0.5,
        mask_mode=3 if causal else 0,
        return_softmax_lse=lse,
    )


def multi_section_inputs(page):
    batch, heads, q_len, kv_len = 2, 16, 33, 32769
    shape = (3, heads, page)
    q = torch.zeros((batch * q_len, heads, 128), dtype=torch.bfloat16)
    k = torch.full((*shape, 64), 0x22, dtype=torch.uint8)
    ks = torch.ones((*shape, 4), dtype=torch.bfloat16)
    values = torch.tensor([1., 2., 4.], dtype=torch.bfloat16)
    vs = ks * values[:, None, None, None]
    table = (torch.arange((kv_len + page - 1) // page, dtype=torch.int32)
             + torch.arange(batch, dtype=torch.int32)[:, None]) % len(values)
    visible = torch.arange(kv_len - q_len + 1, kv_len + 1)
    seq = table.long().repeat_interleave(page, dim=-1)[:, :kv_len]
    means = (values[seq].float().cumsum(dim=-1)[:, visible - 1] / visible).reshape(-1, 1, 1)
    out = means.to(torch.bfloat16).expand_as(q).contiguous()
    lse = visible.float().log().repeat(batch).expand(heads, -1).contiguous()
    return (q, k, k, ks, vs), dict(
        block_table=table,
        cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32) * q_len,
        seqused_q=torch.full((batch,), q_len, dtype=torch.int32),
        seqused_kv=torch.full((batch,), kv_len, dtype=torch.int32),
        softmax_scale=128 ** -0.5,
        mask_mode=3,
        return_softmax_lse=True,
    ), (out, lse)


def kernel_reference(args, options, metadata):
    from flashinfer.operators.attention.mixed_quant_flash_attn._cpu_golden import golden
    from flashinfer.operators.attention.mixed_quant_flash_attn_metadata.operator import KernelSplitMode

    q, k, v, ks, vs = args
    data = dict(q=q, k=k, v=v, k_scale=ks, v_scale=vs, block_table=options["block_table"])
    p = dict(dim=q.shape[-1], heads=q.shape[1], kv_heads=k.shape[1], page=k.shape[2],
             q_lengths=torch.diff(options["cu_seqlens_q"]).tolist(),
             used_q=options["seqused_q"].tolist(), kv_lengths=options["seqused_kv"].tolist(),
             bn_split_mode=KernelSplitMode.BN1_S1_S2, mask_mode=options["mask_mode"],
             softmax_scale=options["softmax_scale"], lse=options["return_softmax_lse"],
             max_q=options["max_seqlen_q"])
    return golden(data, p, metadata)


def check_npu(page, *, causal, strided, lse, prefill_rows=5, decode_rows=0, decode_kv_len=8193,
              multi_section=False, expect_fd=None):
    import flashinfer

    device = torch.device("npu", 0)
    if multi_section:
        args, options, expected = multi_section_inputs(page)
    else:
        if decode_rows:
            args, options = decode_inputs(page, causal=causal, lse=lse, query_rows=decode_rows, kv_len=decode_kv_len)
        else:
            args, options = inputs(page, causal=causal, strided=strided, lse=lse, prefill_rows=prefill_rows)

    def to_npu(tensor):
        flat = tensor.reshape(-1).to(device)
        if tensor.is_contiguous():
            return flat.reshape(tensor.shape)
        extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
        storage = torch.empty(extent, dtype=tensor.dtype, device=device)
        npu = storage.as_strided(tensor.shape, tensor.stride())
        npu.copy_(flat.reshape(tensor.shape))
        return npu

    options["max_seqlen_q"] = max(1, int(options["seqused_q"].max()))
    q, k, v, ks, vs = (to_npu(tensor) for tensor in args)
    opts = {name: to_npu(value) if isinstance(value, torch.Tensor) else value for name, value in options.items()}
    heads, kv_heads, dim = q.shape[1], k.shape[1], q.shape[-1]
    capacity = (16 * (1 + 108 * opts["seqused_kv"].numel() * heads) + 4095) // 4096 * 4096
    supplied = torch.empty((1, capacity), dtype=torch.int32, device=device)
    meta = flashinfer.mixed_quant_flash_attn_metadata(
        heads, kv_heads, dim, opts["cu_seqlens_q"], opts["seqused_kv"],
        seqused_q=opts["seqused_q"], mask_mode=opts["mask_mode"], bn_split_mode=1, out=supplied,
        max_seqlen_q=opts["max_seqlen_q"],
        backend="ascendc",
    )
    assert meta is supplied
    schedule = meta[0].cpu()
    if not multi_section:
        expected = kernel_reference(args, options, schedule.unsqueeze(0))
    query_tile = 16 if options["max_seqlen_q"] == 1 else 32
    assert tuple(map(int, schedule[2:4])) == (query_tile, 512)
    assert int(schedule[6]) == 0
    if expect_fd is not None:
        assert int(schedule[1]) == int(expect_fd)
    if expect_fd:
        sections, cubes, vectors = (int(schedule[i]) for i in (0, 4, 5))
        assert not multi_section or sections > 1
        fd_base = 16 * (1 + sections * cubes)
        split_counts = [int(schedule[record + 3]) for record in
                        range(fd_base, fd_base + 16 * sections * vectors, 16)
                        if int(schedule[record + 5]) > 0]
        assert split_counts and min(split_counts) >= 2
        print(f"FlashDecoding metadata sections={sections} q_rows={q.shape[0]} reducers={len(split_counts)} "
              f"kv_splits={min(split_counts)}..{max(split_counts)}")
    if causal:
        opts["attn_mask"] = torch.ones((2048, 2048), dtype=torch.int8, device=device).triu_(1)
    buffers = tuple(torch.empty_like(tensor, device=device).fill_(float("nan")) for tensor in expected)
    actual = flashinfer.mixed_quant_flash_attn(
        q, k.view(torch.float4_e2m1fn_x2), v.view(torch.float4_e2m1fn_x2), ks, vs,
        metadata=meta, out=buffers, backend="ascendc", **opts,
    )
    assert all(received is provided for received, provided in zip(actual, buffers))
    torch.npu.synchronize()
    result = tuple(tensor.cpu() for tensor in actual)
    attention = compare_attention(result[0], expected[0])
    if not attention["passed"]:
        raise AssertionError(f"Attention did not meet the FIA BF16 rule: {attention}")
    lse_atol, lse_rtol = LSE_TOLERANCES
    torch.testing.assert_close(result[1], expected[1], rtol=lse_rtol, atol=lse_atol)
    print(f"PASS tile={query_tile}x512 page={page} q_rows={q.shape[0]} causal={causal} "
          f"strided={strided} lse={lse} attention_max_abs={attention['max_abs']:.6g} "
          f"attention_pass_fraction={attention['pass_fraction']:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.cpu_only:
        torch.set_num_threads(1)
        check_reference()
        return

    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "7":
        raise RuntimeError("Use ASCEND_RT_VISIBLE_DEVICES=7 with only physical card 7 visible")

    with TemporaryDirectory(prefix="c4a16-vendors-") as directory:
        prepare_packages(Path(directory))
        import torch_npu  # noqa: F401

        if torch.npu.device_count() != 1:
            raise RuntimeError("Expected one visible NPU for physical card 7")
        torch.npu.set_device(0)
        torch.set_num_threads(1)
        check_reference()
        for page, causal, strided, lse in (
            (64, True, False, True), (128, False, True, True),
            (256, True, True, True), (512, False, False, False),
        ):
            check_npu(page, causal=causal, strided=strided, lse=lse)
        check_npu(128, causal=True, strided=True, lse=True, prefill_rows=129)
        # More than 36 Q tiles across heads exercises reuse of FIA's task ring
        # across query tiles on a single cube core.
        check_npu(128, causal=True, strided=True, lse=True, prefill_rows=257)
        # 256 valid Q rows attend to 129 KV rows, including a partially active Q tile.
        check_npu(64, causal=True, strided=True, lse=True, prefill_rows=257)
        check_npu(64, causal=True, strided=False, lse=True, decode_rows=1, decode_kv_len=257, expect_fd=False)
        check_npu(128, causal=True, strided=False, lse=True, decode_rows=1, expect_fd=True)
        check_npu(64, causal=False, strided=False, lse=False, decode_rows=1, expect_fd=True)
        check_npu(64, causal=True, strided=False, lse=False, decode_rows=5, expect_fd=True)
        check_npu(256, causal=True, strided=False, lse=True, multi_section=True, expect_fd=True)


if __name__ == "__main__":
    main()
