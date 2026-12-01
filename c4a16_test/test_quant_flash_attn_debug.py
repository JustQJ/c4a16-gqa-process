"""Debug and boundary cases for the C4A16 public API."""

import pytest

from . import quant_flash_attn_paramset_debug as paramset


@pytest.mark.debug
def test_quant_flash_attn_mxfp4(params, golden_mode, cache_dir, execution_options, accuracy_runtime):
    from .common import test_runner
    test_runner.execute_test(params, golden_mode, cache_dir, execution_options, accuracy_runtime)
