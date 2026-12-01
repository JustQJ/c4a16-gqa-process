"""Model C4A16 by its actual M/N ranges, BF16 P, and FP32 split-KV merge."""

import math

import torch

from .mxfp4_schedule import decode_sections
from .quant_flash_attn_golden import decode_inputs, query_tensor


def cpu_tile(query, keys, values, positions, limit, maximum, scale):
    score = (query.float() @ keys.float().T) * scale
    score.masked_fill_(positions[None, :] >= limit[:, None], -math.inf)
    new_max = torch.maximum(maximum, score.amax(dim=1))
    safe_max = torch.where(torch.isfinite(new_max), new_max, 0.)
    weights = (score - safe_max[:, None]).exp()
    return new_max, weights.sum(dim=1), weights.to(torch.bfloat16).float() @ values.float()


def _scale_to(a, b):
    return (a - torch.where(torch.isfinite(b), b, 0.)).exp()


def cpu_mxfp4_golden_kernel(case, profile, metadata):
    schedule = decode_sections(metadata, case)
    kv_tile = int(metadata[3])
    q = query_tensor(case)
    out = torch.zeros_like(q)
    lse = torch.full((case.heads, q.shape[0]), math.inf, dtype=torch.float32) if case.lse else None
    group = case.heads // case.kv_heads
    for batch, tasks in schedule.items():
        keys, values = decode_inputs(case, profile, batch)
        length = case.used_kv[batch]
        base = case.cu_q[batch]
        for head, start, stop, parts in tasks:
            key, value = keys[head//group], values[head//group]
            query = q[base+start:base+stop, head].contiguous()
            limit = (torch.arange(start, stop) + length - case.q_lengths[batch] + 1
                     if case.mask == 3 else torch.full((stop-start,), length))
            numerator = torch.zeros((stop-start, case.dim), dtype=torch.float32)
            denominator = torch.zeros((stop-start,), dtype=torch.float32)
            maximum = torch.full_like(denominator, -math.inf)
            for begin, end in parts:
                part_num, part_sum = torch.zeros_like(numerator), torch.zeros_like(denominator)
                part_max = torch.full_like(denominator, -math.inf)
                for lo in range(begin, end, kv_tile):
                    hi = min(lo + kv_tile, end)
                    positions = torch.arange(lo, hi)
                    updated_max, z, pv = cpu_tile(query, key[lo:hi], value[lo:hi], positions, limit, part_max, case.scale)
                    factor = _scale_to(part_max, updated_max)
                    part_sum = part_sum * factor + z
                    part_num = part_num * factor[:, None] + pv
                    part_max = updated_max
                merged = torch.maximum(maximum, part_max)
                left, right = _scale_to(maximum, merged), _scale_to(part_max, merged)
                numerator = numerator * left[:, None] + part_num * right[:, None]
                denominator = denominator * left + part_sum * right
                maximum = merged
            valid = denominator > 0
            divisor = torch.where(valid, denominator, 1.)
            out[base+start:base+stop, head] = numerator / divisor[:, None]
            if lse is not None:
                lse[head, base+start:base+stop] = torch.where(valid, maximum + divisor.log(), math.inf)
    return out, lse if lse is not None else torch.empty((0,), dtype=torch.float32)
