"""Prepare fixed paged FP4 buffers for C4A16 accuracy and performance."""

from math import prod

import torch

from .perf_convert import fp4_storage, kv_storage_view, to_npu_nd
from .quant_flash_attn_golden import BANK_TOKENS, page_mapping, pattern_bank, random_request_pages

UPLOAD_PAGES = 256


def fill_device_cache(case, profile, device):
    table, assigned, patterns = page_mapping(case)

    def storage(tensor, scale):
        return kv_storage_view(tensor, case.kv_layout, scale=scale)

    def upload(tensor, scale):
        return to_npu_nd(storage(tensor, scale), device)

    def allocate(width, dtype, scale):
        shape = storage(torch.empty((0, case.kv_heads, case.page, width), dtype=dtype), scale).shape[1:]
        return torch.empty(case.pages * prod(shape), dtype=dtype, device=device).reshape(case.pages, *shape)

    scales_are_e8m0 = case.scale_dtype == "e8m0"
    scale_dtype = torch.uint8 if scales_are_e8m0 else torch.bfloat16
    is_scale = (False, False, True, True)
    widths = (case.dim // 2,) * 2 + (case.dim // 32,) * 2
    dtypes = (torch.uint8,) * 2 + (scale_dtype,) * 2
    cache = tuple(allocate(width, dtype, scale) for width, dtype, scale in zip(widths, dtypes, is_scale))
    if profile == "bank":
        repeat = case.page // BANK_TOKENS
        bank = tuple(upload(block.repeat(1, 1, repeat, 1), scale)
                     for block, scale in zip(pattern_bank(case), is_scale))
        for start in range(0, len(assigned), UPLOAD_PAGES):
            indices = assigned[start:start + UPLOAD_PAGES].to(device)
            ids = patterns[start:start + UPLOAD_PAGES].to(device)
            for dst, proto in zip(cache, bank):
                dst.index_copy_(0, indices, proto.index_select(0, ids))
    else:
        offset = 0
        for request, count in enumerate(case.pages_per_request):
            if count:
                data = random_request_pages(case, request)
                for lo in range(0, count, UPLOAD_PAGES):
                    size = min(count - lo, UPLOAD_PAGES)
                    indices = assigned[offset + lo:offset + lo + size].to(device)
                    for dst, src, scale in zip(cache, data, is_scale):
                        dst.index_copy_(0, indices, upload(src[lo:lo + size], scale))
            offset += count
    k, v, ks, vs = cache
    if scales_are_e8m0:
        ks, vs = ks.view(torch.float8_e8m0fnu), vs.view(torch.float8_e8m0fnu)
    return (fp4_storage(k), fp4_storage(v), ks, vs), table.to(device)
