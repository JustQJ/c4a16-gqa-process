"""Generate deterministic test inputs and run the global C4A16 reference."""

import math

import torch
from torch.nn import functional as F

from .cpu_mxfp4_golden_fp64 import decode_pages

BANK_PAGES = 8
BANK_TOKENS = 16


def generator(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def query_tensor(case):
    shape = (case.cu_q[-1], case.heads, case.dim)
    return (torch.randn(shape, generator=generator(case.seed)) * .4).to(torch.bfloat16)


def _packed(case, pages, tokens, rng):
    shape = (pages, case.kv_heads, tokens)
    k = torch.randint(0, 256, (*shape, case.dim // 2), dtype=torch.uint8, generator=rng)
    v = torch.randint(0, 256, k.shape, dtype=torch.uint8, generator=rng)
    ks = (torch.rand((*shape, case.dim // 32), generator=rng) * .15 + .015).to(torch.bfloat16)
    vs = (torch.rand(ks.shape, generator=rng) * .25 + .02).to(torch.bfloat16)
    if case.scale_dtype == "e8m0":
        ks, vs = (scale.float().log2().round().to(torch.int16).add_(127).to(torch.uint8) for scale in (ks, vs))
    return k, v, ks, vs


def pattern_bank(case):
    return _packed(case, BANK_PAGES, BANK_TOKENS, generator(case.seed + 1))


def random_request_pages(case, request):
    return _packed(case, case.pages_per_request[request], case.page,
                   generator(case.seed + 3 + request * 104729))


def page_mapping(case):
    needed = sum(case.pages_per_request)
    assigned = torch.randperm(case.pages, generator=generator(case.seed + 2))[:needed]
    table = torch.full((len(case.used_kv), max(1, max(case.pages_per_request))), -1, dtype=torch.int32)
    offset = 0
    for row, count in enumerate(case.pages_per_request):
        table[row, :count] = assigned[offset:offset + count].int()
        offset += count
    patterns = torch.randint(BANK_PAGES, (needed,), generator=generator(case.seed + 104729))
    return table, assigned, patterns


def _bank_counts(case, q_len, kv_len, patterns, first, last):
    # A page is filled by repeating its bank entry. Count complete pages and
    # the partial page for each row's actual causal prefix.
    allowed = torch.full((last - first,), kv_len, dtype=torch.long)
    if case.mask == 3:
        allowed = (torch.arange(first, last) + kv_len - q_len + 1).clamp_min(0)
    full, tail = allowed // case.page, allowed % case.page
    one_hot = F.one_hot(patterns, num_classes=BANK_PAGES)
    prefix = torch.cat((torch.zeros((1, BANK_PAGES), dtype=torch.long), one_hot.cumsum(0)))
    next_page = torch.cat((one_hot, torch.zeros((1, BANK_PAGES), dtype=torch.long)))[full]
    extra = (tail[:, None] // BANK_TOKENS
             + (torch.arange(BANK_TOKENS)[None, :] < tail[:, None] % BANK_TOKENS))
    return (
        (prefix[full] * (case.page // BANK_TOKENS))[:, :, None] + next_page[:, :, None] * extra[:, None, :]
    ).reshape(last - first, BANK_PAGES * BANK_TOKENS)


def _bank_reference(case, q):
    k, v, ks, vs = pattern_bank(case)
    keys = decode_pages(k, ks).transpose(0, 1).reshape(case.kv_heads, -1, case.dim).double()
    values = decode_pages(v, vs).transpose(0, 1).reshape(case.kv_heads, -1, case.dim).double()
    _, _, all_patterns = page_mapping(case)
    group = case.heads // case.kv_heads
    out = torch.zeros_like(q)
    lse = torch.full((case.heads, q.shape[0]), math.inf, dtype=torch.float32) if case.lse else torch.empty(0)
    offset = 0
    for batch, (q_len, kv_len, pages) in enumerate(zip(case.q_lengths, case.used_kv, case.pages_per_request)):
        patterns = all_patterns[offset:offset + pages]
        offset += pages
        if not q_len or not kv_len:
            continue
        start = case.cu_q[batch]
        for first in range(0, q_len, 256):
            last = min(first + 256, q_len)
            rows = slice(start + first, start + last)
            counts = _bank_counts(case, q_len, kv_len, patterns, first, last)
            # Counts add a log multiplicity to each unique key's score.
            bias = counts.double().log().repeat(group, 1)
            query = q[rows].double().transpose(0, 1)
            for head in range(case.kv_heads):
                heads = slice(head * group, (head + 1) * group)
                score = (query[heads].reshape(-1, case.dim) @ keys[head].T) * case.scale + bias
                stat = score.logsumexp(dim=-1)
                valid = torch.isfinite(stat)
                shift = torch.where(valid, stat, 0.)
                result = (score - shift[:, None]).exp() @ values[head]
                out[rows, heads] = result.reshape(group, last - first, case.dim).transpose(0, 1)
                if case.lse:
                    lse[heads, rows] = torch.where(valid, stat, math.inf).reshape(group, last - first)
    return out, lse


def generate_data(case, profile):
    from .golden_cache import input_recipe
    return dict(input_recipe(case, profile), generator=str(torch.__version__))


def decode_inputs(case, profile, batch):
    if profile == "random":
        pages = random_request_pages(case, batch)
    else:
        _, _, patterns = page_mapping(case)
        offset = sum(case.pages_per_request[:batch])
        patterns = patterns[offset:offset + case.pages_per_request[batch]]
        pages = tuple(source[patterns].repeat(1, 1, case.page // BANK_TOKENS, 1)
                      for source in pattern_bank(case))
    k, v, ks, vs = pages
    limit = case.used_kv[batch]
    def decode(payload, scale):
        return decode_pages(payload, scale).transpose(0, 1).reshape(case.kv_heads, -1, case.dim)[:, :limit]
    return decode(k, ks), decode(v, vs)


def cpu_mxfp4_golden(case, profile):
    from .cpu_mxfp4_golden_fp64 import cpu_mxfp4_golden_fp64
    q = query_tensor(case)
    if profile == "bank":
        return _bank_reference(case, q)
    return cpu_mxfp4_golden_fp64(case, q)
