"""CPU reference for paged C4A16 GQA with independent E2M1 decoding."""

from __future__ import annotations

import math

import torch


def decode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    exponent = scale.view(torch.uint8).to(torch.int32)
    decoded = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent - 127)
    return decoded.masked_fill_(exponent == 255, math.nan)


def decode_pages(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode BF16 tiles from PA_BNBD bytes and token-major BF16 or E8M0 scales."""
    raw = packed.view(torch.uint8)
    magnitudes = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2).to(torch.long)
    values = magnitudes[codes & 7]
    values = torch.where(codes < 8, values, -values)
    scale = decode_e8m0(scale) if scale.dtype in (torch.uint8, torch.float8_e8m0fnu) else scale.float()
    return (values * scale.repeat_interleave(32, dim=-1)).to(torch.bfloat16)


def cpu_golden(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_kv: torch.Tensor,
    seqused_q: torch.Tensor | None = None,
    softmax_scale: float = 1.,
    mask_mode: int = 0,
    return_softmax_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP64 attention after decoding K and V to the BF16 operand format."""
    if k_descale.dtype == torch.float8_e8m0fnu:
        k_descale = k_descale.view(torch.uint8)
    if v_descale.dtype == torch.float8_e8m0fnu:
        v_descale = v_descale.view(torch.uint8)
    total, query_heads, dim = q.shape
    _, kv_heads, page_size, _ = k.shape
    group = query_heads // kv_heads
    output = torch.zeros((total, query_heads, dim), dtype=torch.bfloat16)
    lse = torch.full((query_heads, total), math.inf, dtype=torch.float32)
    boundaries = cu_seqlens_q.tolist()
    spans = [end - start for start, end in zip(boundaries, boundaries[1:])]
    used_q = spans if seqused_q is None else seqused_q.tolist()
    for batch, (q_len, kv_len) in enumerate(zip(used_q, seqused_kv.tolist())):
        if not q_len or not kv_len:
            continue
        pages = block_table[batch, : (kv_len + page_size - 1) // page_size].long()
        keys = decode_pages(k.view(torch.uint8)[pages], k_descale[pages])
        values = decode_pages(v.view(torch.uint8)[pages], v_descale[pages])
        keys = keys.transpose(0, 1).reshape(kv_heads, -1, dim)[:, :kv_len].double()
        values = values.transpose(0, 1).reshape(kv_heads, -1, dim)[:, :kv_len].double()
        start = boundaries[batch]
        for head in range(query_heads):
            kv_head = head // group
            for first in range(0, q_len, 64):
                last = min(first + 64, q_len)
                query = q[start + first:start + last, head].double()
                maximum = torch.full((last - first,), -math.inf, dtype=torch.float64)
                denominator = torch.zeros_like(maximum)
                numerator = torch.zeros((last - first, dim), dtype=torch.float64)
                for lo in range(0, kv_len, 2048):
                    hi = min(lo + 2048, kv_len)
                    score = (query @ keys[kv_head, lo:hi].T) * softmax_scale
                    if mask_mode == 3:
                        causal_end = torch.arange(first, last) + kv_len - q_len
                        score.masked_fill_(torch.arange(lo, hi) > causal_end[:, None], -math.inf)
                    updated_max = torch.maximum(maximum, score.amax(dim=-1))
                    shift = torch.where(torch.isfinite(updated_max), updated_max, 0.)
                    rescale = torch.exp(maximum - shift)
                    weight = torch.exp(score - shift[:, None])
                    numerator = numerator * rescale[:, None] + weight @ values[kv_head, lo:hi]
                    denominator = denominator * rescale + weight.sum(dim=-1)
                    maximum = updated_max
                valid = denominator > 0
                divisor = torch.where(valid, denominator, 1.)
                output[start + first:start + last, head] = numerator / divisor[:, None]
                lse[head, start + first:start + last] = torch.where(
                    valid, maximum + torch.log(divisor), math.inf
                )
    return output, lse if return_softmax_lse else torch.empty((0,), dtype=torch.float32)


def cpu_mxfp4_golden_fp64(case, q):
    from .quant_flash_attn_golden import random_request_pages
    output = torch.zeros_like(q)
    lse = torch.full((case.heads, q.shape[0]), math.inf, dtype=torch.float32) if case.lse else torch.empty(0)
    for batch, (q_len, kv_len, pages) in enumerate(zip(case.q_lengths, case.used_kv, case.pages_per_request)):
        if not q_len or not kv_len:
            continue
        start = case.cu_q[batch]
        rows = slice(start, start + q_len)
        actual, stat = cpu_golden(
            q[rows], *random_request_pages(case, batch),
            block_table=torch.arange(pages, dtype=torch.int32).reshape(1, -1),
            cu_seqlens_q=torch.tensor((0, q_len), dtype=torch.int32),
            seqused_kv=torch.tensor((kv_len,), dtype=torch.int32),
            softmax_scale=case.scale, mask_mode=case.mask, return_softmax_lse=case.lse,
        )
        output[rows] = actual
        if case.lse:
            lse[:, rows] = stat
    return output, lse
