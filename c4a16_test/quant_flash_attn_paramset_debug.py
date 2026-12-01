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

"""Small shapes: both layouts/masks, LSE on/off, empty and padded Q rows."""
from itertools import accumulate, product

from .quant_flash_attn_paramset_common import build_paramset, expand_paramset_to_cases, normalize_params

SCENARIOS = [
    dict(name='smoke', qlens=[17], klens=[257], page=256),
    dict(name='empty_and_q_padding', qlens=[5, 0, 3], used_q=[3, 0, 3], klens=[0, 33, 1], page=128),
    dict(name='page_tail', qlens=[3, 9], klens=[129, 513], page=512),
]
TEST_PARAMS = build_paramset('full', SCENARIOS, (False, True))
CASES = expand_paramset_to_cases(TEST_PARAMS)
SKIP_CASES = set()


def d256_cases():
    scenarios = (
        (64, (1,), (1,), (257,)),
        (128, (1,), (1,), (4097,)),
        (256, (11,), (11,), (129,)),
        (512, (3, 0, 9), (2, 0, 9), (0, 33, 513)),
    )
    for (page, spans, used, kv), layout, mask in product(scenarios, ("TND", "N2TGD"), (0, 3)):
        yield normalize_params(dict(
            name=f"d256_page{page}_{layout}_M{mask}_LSE1", case_set="debug", D=256,
            B=len(spans), N_q=6, N_kv=2, block_size=page, mask_mode=mask, q_scale_layout=layout,
            cu_seqlens_q=[0, *accumulate(spans)], seqused_q=list(used), seqused_kv=list(kv),
        ))
    yield normalize_params(dict(
        name="d256_high_q_stride_TND_M0_LSE1", case_set="debug", D=256,
        B=1, N_q=256, N_kv=4, block_size=64, mask_mode=0, q_scale_layout="TND",
        cu_seqlens_q=[0, 5], seqused_kv=[13],
    ))


def get_cases(scope='full'):
    cases = CASES if scope == 'full' else expand_paramset_to_cases(build_paramset(scope, SCENARIOS, (False, True)))
    return [dict(case, case_set='debug') for case in cases] + list(d256_cases())
