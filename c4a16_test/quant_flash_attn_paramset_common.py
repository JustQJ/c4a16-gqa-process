#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Dependency-free parameters for the C4A16 public interface."""
import copy
import itertools
import math
from dataclasses import dataclass

MODELS = [('qwen3_30b', 128, 32, 4)]
SCOPES = ('full', 'small')
DEFAULT_KV_LAYOUT = 'PA_BNBD'
KV_LAYOUTS = (DEFAULT_KV_LAYOUT, 'PA_BBND', 'PA_NZ')
DEFAULT_REFERENCE_BACKEND = 'kernel'
DEFAULT_SCALE_DTYPE = 'bf16'
SCALE_DTYPES = (DEFAULT_SCALE_DTYPE, 'e8m0')
LONG_SEQUENCE_SPECS = (
    ('prefill_q8192_kv8192', 'prefill', [8192], [8192]),
    ('prefill_q8192_kv65536', 'prefill', [8192], [64 * 1024]),
    ('decode_b64_q4_kv32768', 'decode', [4] * 64, [32 * 1024] * 64),
    ('decode_b16_q4_kv131072', 'decode', [4] * 16, [128 * 1024] * 16),
)
PARAM_NAMES = [
    'B', 'N_q', 'N_kv', 'D', 'cu_seqlens_q', 'cu_seqlens_kv',
    'seqused_q', 'seqused_kv', 'max_seqlen_q', 'max_seqlen_kv',
    'enable_pa', 'kv_cache_layout', 'input_layout', 'block_size',
    'mask_mode', 'q_scale_layout', 'softmax_scale', 'enable_lse', 'seed',
    'model', 'tp', 'reference_backend', 'scale_dtype',
]
TEST_PARAMS_DEFAULTS = {
    'cu_seqlens_kv': [None], 'seqused_q': [None],
    'max_seqlen_q': [-1], 'max_seqlen_kv': [-1],
    'enable_pa': [True], 'kv_cache_layout': [DEFAULT_KV_LAYOUT], 'input_layout': ['TND'],
    'softmax_scale': [None], 'enable_lse': [True],
    'seed': [421], 'model': ['custom'], 'tp': [1], 'reference_backend': [DEFAULT_REFERENCE_BACKEND],
    'scale_dtype': [DEFAULT_SCALE_DTYPE],
}


def paged_kv_pool_size(kv_lengths, page, requested=None, extra_pages=0):
    """Resolve physical capacity independently of the effective KV lengths."""
    required = sum((length + page - 1) // page for length in kv_lengths)
    if requested is None:
        return required + extra_pages
    if type(requested) is not int or requested <= 0 or requested < required:
        raise ValueError('kv_cache_num_blocks must be a positive integer covering all requested KV pages')
    return requested


def normalize_params(params):
    result = {key: copy.deepcopy(value[0]) for key, value in TEST_PARAMS_DEFAULTS.items()}
    result.update(copy.deepcopy(params))
    missing = set(PARAM_NAMES) - set(result)
    if missing:
        raise ValueError(f'Missing C4 parameters: {sorted(missing)}')
    if result['D'] not in (128, 256):
        raise ValueError('Unknown head dimension in the source case table')
    if result['scale_dtype'] not in SCALE_DTYPES:
        raise ValueError('scale_dtype must be bf16 or e8m0')
    if result['reference_backend'] not in ('global', 'kernel'):
        raise ValueError('reference_backend must be global or kernel')
    if result['N_q'] <= 0 or result['N_kv'] <= 0 or result['N_q'] % result['N_kv']:
        raise ValueError('Q heads must be a positive multiple of KV heads')
    if not result['enable_pa'] or result['kv_cache_layout'] not in KV_LAYOUTS \
            or result['input_layout'] != 'TND':
        raise ValueError('C4A16 requires TND input/output and a supported paged KV layout')
    if result['cu_seqlens_kv'] is not None:
        raise ValueError('Paged KV uses seqused_kv; cu_seqlens_kv must be None')
    if result['q_scale_layout'] not in ('TND', 'N2TGD') or result['mask_mode'] not in (0, 3):
        raise ValueError('Unsupported Qscale layout or mask mode')
    if result['block_size'] not in (64, 128, 256, 512):
        raise ValueError('C4A16 requires page size 64/128/256/512')
    cu, kv = result['cu_seqlens_q'], result['seqused_kv']
    if result['B'] <= 0 or len(cu) != result['B'] + 1 or len(kv) != result['B']:
        raise ValueError('Length arrays do not match B')
    if cu[0] != 0 or any(a > b for a, b in zip(cu, cu[1:])) or cu[-1] <= 0:
        raise ValueError('Q cumulative storage lengths must start at 0 and be nondecreasing, with T>0')
    stored = [b-a for a, b in zip(cu, cu[1:])]
    used = result['seqused_q'] if result['seqused_q'] is not None else stored
    if len(used) != result['B'] or any(q < 0 or q > capacity for q, capacity in zip(used, stored)):
        raise ValueError('Effective Q lengths must fit their storage segments')
    if any(k < 0 for k in kv):
        raise ValueError('KV lengths must be nonnegative')
    paged_kv_pool_size(kv, result['block_size'], result.get('kv_cache_num_blocks'))
    logical_shape = result.get('logical_kv_cache_shape')
    if logical_shape is not None and logical_shape != [result.get('kv_cache_num_blocks'),
                                                       result['block_size'], result['N_kv'] * result['D']]:
        raise ValueError('logical_kv_cache_shape must match the page count, page size and KV heads')
    for name, lengths in [('max_seqlen_q', stored), ('max_seqlen_kv', kv)]:
        if result[name] != -1 and result[name] < max(lengths):
            raise ValueError(f'{name} is smaller than the represented lengths')
    scale = result['softmax_scale']
    result['softmax_scale'] = result['D'] ** -0.5 if scale is None else float(scale)
    if not math.isfinite(result['softmax_scale']) or result['softmax_scale'] <= 0:
        raise ValueError('softmax_scale must be positive and finite')
    return result


def expand_paramset_to_cases(test_params):
    cases = []
    for name, params in test_params.items():
        expanded = dict(TEST_PARAMS_DEFAULTS, **params)
        unknown = set(expanded) - set(PARAM_NAMES)
        if unknown:
            raise ValueError(f'Unknown parameters: {sorted(unknown)}')
        products = list(itertools.product(*(expanded[key] for key in PARAM_NAMES)))
        for index, values in enumerate(products):
            case_name = name if len(products) == 1 else f'{name}__{index:03d}'
            cases.append(normalize_params(dict(zip(PARAM_NAMES, values), name=case_name)))
    return cases


def model_configs(scope):
    if scope not in SCOPES:
        raise ValueError(f'Unknown scope: {scope}')
    return [(name, d, heads//tp, max(1, kv//tp), tp)
            for name, d, heads, kv in MODELS for tp in (1, 2, 4)]


def build_paramset(scope, scenarios, lse_modes=(True,), *, configurations=None):
    result = {}
    configurations = model_configs(scope) if configurations is None else configurations
    for model, dimension, heads, kv_heads, tp in configurations:
        for scenario in scenarios:
            stored, kv = scenario['qlens'], scenario['klens']
            cu = [0] + list(itertools.accumulate(stored))
            for qlayout, mask, lse in itertools.product(('TND', 'N2TGD'), (0, 3), lse_modes):
                name = f"{model}_TP{tp}_{scenario['name']}_{qlayout}_M{mask}_LSE{int(lse)}"
                used = scenario.get('used_q', stored if qlayout == 'TND' else None)
                result[name] = {
                    'B': [len(stored)], 'N_q': [heads], 'N_kv': [kv_heads], 'D': [dimension],
                    'cu_seqlens_q': [cu], 'seqused_q': [used], 'seqused_kv': [kv],
                    'max_seqlen_q': [max(stored)], 'max_seqlen_kv': [max(kv)],
                    'block_size': [scenario['page']], 'mask_mode': [mask],
                    'q_scale_layout': [qlayout], 'enable_lse': [lse], 'model': [model], 'tp': [tp],
                }
    return result


@dataclass(frozen=True)
class Case:
    name: str
    suite: str
    kind: str
    model: str
    tp: int
    heads: int
    kv_heads: int
    dim: int
    page: int
    cu_q: tuple[int, ...]
    used_q: tuple[int, ...] | None
    used_kv: tuple[int, ...]
    max_q: int
    max_kv: int
    mask: int
    lse: bool
    scale: float
    seed: int
    pool_pages: int | None
    source_q_scale_layout: str
    performance: bool
    kv_layout: str = DEFAULT_KV_LAYOUT
    scale_dtype: str = DEFAULT_SCALE_DTYPE

    @property
    def q_lengths(self):
        if self.used_q is not None:
            return self.used_q
        return tuple(b - a for a, b in zip(self.cu_q, self.cu_q[1:]))

    @property
    def bn_split_mode(self):
        # Preserve the split chosen by the source QFA parameter set.
        return 0 if self.source_q_scale_layout == "N2TGD" else 1

    @property
    def pages_per_request(self):
        return tuple((length + self.page - 1) // self.page for length in self.used_kv)

    @property
    def pages(self):
        return self.pool_pages or max(1, sum(self.pages_per_request) + 3)

def as_case(params):
    p = normalize_params(params)
    if p.get('skip_reason'):
        raise ValueError(p['skip_reason'])
    stored = tuple(b-a for a,b in zip(p['cu_seqlens_q'], p['cu_seqlens_q'][1:]))
    used_q = p['seqused_q']
    lengths = stored if used_q is None else used_q
    kv = tuple(p['seqused_kv'])
    kind = p.get('kind') or (
        'decode' if max(lengths) <= 4 and max(kv) > 32
        else 'mixed' if len(set(lengths)) > 1 else 'prefill'
    )
    suite = p.get('case_set', 'document_small_d128')
    return Case(
        p['name'], suite, kind, p['model'], p['tp'], p['N_q'], p['N_kv'], p['D'],
        p['block_size'], tuple(p['cu_seqlens_q']), None if used_q is None else tuple(used_q),
        kv, max(stored) if p['max_seqlen_q'] < 0 else p['max_seqlen_q'],
        max(kv) if p['max_seqlen_kv'] < 0 else p['max_seqlen_kv'], p['mask_mode'],
        p['enable_lse'], p['softmax_scale'], p['seed'], p.get('kv_cache_num_blocks'),
        p['q_scale_layout'], p.get('performance', suite.startswith('qwen3_8b')), p['kv_cache_layout'], p['scale_dtype'],
    )
