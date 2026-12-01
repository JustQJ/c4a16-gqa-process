"""Collect source-style debug, functional and performance entry points."""

import os
from pathlib import Path

import pytest

from .quant_flash_attn_paramset_common import (
    DEFAULT_KV_LAYOUT, DEFAULT_REFERENCE_BACKEND, DEFAULT_SCALE_DTYPE, KV_LAYOUTS, SCALE_DTYPES,
)

collect_ignore = ["common/test_runner.py"]
_STAGES = {"gen", "cpu", "npu", "compare"}
_STAGE_ALIASES = {
    "reference": "gen,cpu", "accuracy": "npu,compare", "all": "all",
}


def _parse_golden_mode(raw):
    parts = {part.strip() for part in raw.split(",") if part.strip()}
    if not parts or parts - (_STAGES | {"all"}):
        raise pytest.UsageError("golden-mode must be all or a combination of gen,cpu,npu,compare")
    return _STAGES if "all" in parts else parts


def pytest_addoption(parser):
    group = parser.getgroup("C4A16 accuracy")
    group.addoption("--golden-mode", default="all")
    group.addoption("--phase", choices=(*_STAGE_ALIASES, "performance"))
    group.addoption("--scope", choices=("small", "full"), default="full")
    group.addoption("--accuracy-case-set",
                    choices=("document", "document_small_d256", "bench16k", "qwen3_8b", "qwen3_8b_page256", "all"),
                    help="Defaults to document for CPU golden or all for FIA V5 comparison")
    group.addoption("--case-set",
                    choices=("all", "document_small_d128", "document_small_d256", "qwen3_8b", "qwen3_8b_page256"))
    group.addoption("--case-match")
    group.addoption("--kind", choices=("all", "prefill", "decode", "mixed"), default="all")
    group.addoption("--kv-layout", choices=KV_LAYOUTS, default=DEFAULT_KV_LAYOUT)
    group.addoption("--scale-dtype", choices=SCALE_DTYPES, default=DEFAULT_SCALE_DTYPE)
    group.addoption("--package", choices=("flashinfer",), default="flashinfer")
    group.addoption("--cache-dir", type=Path, default=Path("results/cache"))
    group.addoption("--output", type=Path, default=Path("results/manual"))
    group.addoption("--inputs", choices=("random", "bank"), default="random")
    group.addoption("--reference-backend", choices=("global", "kernel"), default=DEFAULT_REFERENCE_BACKEND,
                    help="Metadata-based CPU model (default) or global FP64 reference")
    group.addoption("--fp64-reference", action="store_true")
    group.addoption("--compare-fia-v5", action="store_true")
    group.addoption("--reference-threads", type=int, default=1)
    group.addoption("--device-id", type=int, default=0)
    group.addoption("--npu-mode", choices=("eager", "graph"), default="eager")
    group.addoption("--replays", type=int, default=3)
    group.addoption("--resume", action="store_true")
    group.addoption("--save-npu", action="store_true")
    group.addoption("--shard-index", type=int, default=0)
    group.addoption("--shard-count", type=int, default=1)
    perf = parser.getgroup("C4A16 performance")
    perf.addoption("--run-perf", action="store_true")
    perf.addoption("--perf-case-set", choices=("document", "mxfp8", "bench16k", "qwen3_8b", "qwen3_8b_page256", "all"),
                   default="all")
    perf.addoption("--perf-kind", choices=("all", "prefill", "decode", "mixed"))
    perf.addoption("--perf-backends", choices=("flashinfer",), default="flashinfer")
    perf.addoption("--perf-mode", choices=("eager", "graph", "msprof"))
    perf.addoption("--perf-warmup", "--warmup", dest="warmup", type=int, default=3)
    perf.addoption("--perf-rounds", "--rounds", dest="rounds", type=int, default=5)
    perf.addoption("--perf-repeats", "--repeats", dest="repeats", type=int, default=20)
    perf.addoption("--perf-output", type=Path)
    perf.addoption("--perf-shard-index", type=int)
    perf.addoption("--perf-shard-count", type=int)


def pytest_generate_tests(metafunc):
    from .quant_flash_attn_paramset_common import as_case
    from .quant_flash_attn_paramset_perf_rdv import get_cases, performance_params, shard_cases, with_kv_layout

    config = metafunc.config.option
    legacy = "document" if config.case_set == "document_small_d128" else config.case_set
    try:
        if "perf_params" in metafunc.fixturenames:
            selected = get_cases(config.scope, config.perf_kind or config.kind, legacy or config.perf_case_set)
            values = [dict(performance_params(with_kv_layout(p, config.kv_layout)), scale_dtype=config.scale_dtype)
                      for p in selected]
            index = config.shard_index if config.perf_shard_index is None else config.perf_shard_index
            count = config.shard_count if config.perf_shard_count is None else config.perf_shard_count
            enabled = config.run_perf or config.phase == "performance"
            target = "perf_params"
        elif "params" in metafunc.fixturenames:
            module = metafunc.module.paramset
            case_set = legacy or config.accuracy_case_set
            scale_dtype = config.scale_dtype
            if config.compare_fia_v5 and hasattr(module, "get_fia_v5_cases"):
                if config.kv_layout != "PA_BNBD":
                    raise ValueError("FIA V5 accuracy requires --kv-layout PA_BNBD")
                stages = _parse_golden_mode(_STAGE_ALIASES.get(config.phase, config.golden_mode))
                if not {"npu", "compare"} <= stages:
                    raise ValueError("FIA V5 accuracy requires the npu and compare stages")
                values = module.get_fia_v5_cases(config.scope, case_set or "all")
                scale_dtype = "e8m0"
            elif hasattr(module, "CASE_SETS"):
                values = module.get_cases(config.scope, case_set or "document")
            else:
                values = module.get_cases(config.scope)
            values = [dict(p, kv_cache_layout=config.kv_layout, reference_backend=config.reference_backend,
                           scale_dtype=scale_dtype) for p in values]
            if config.kind != "all":
                values = [p for p in values if p.get("skip_reason") or as_case(p).kind == config.kind]
            index, count = config.shard_index, config.shard_count
            enabled, target = True, "params"
        else:
            return
        values = [p for p in values if config.case_match is None or config.case_match in p["name"]]
        values = shard_cases(values, index, count)
        if not values:
            raise ValueError("No cases match the requested selection")
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    parameters = []
    for p in values:
        reason = p.get("skip_reason") or ("Requires --run-perf" if not enabled else None)
        parameters.append(pytest.param(p, id=p["name"], marks=pytest.mark.skip(reason=reason) if reason else ()))
    metafunc.parametrize(target, parameters)


@pytest.fixture(scope="session")
def execution_options(pytestconfig):
    opt = pytestconfig.option
    if min(opt.reference_threads, opt.replays, opt.rounds, opt.repeats) < 1 or min(opt.device_id, opt.warmup) < 0:
        raise pytest.UsageError("Invalid device, CPU threads, or repetition count")
    import torch
    torch.set_num_threads(opt.reference_threads)
    return opt


@pytest.fixture
def golden_mode(execution_options):
    return _parse_golden_mode(_STAGE_ALIASES.get(execution_options.phase, execution_options.golden_mode))


@pytest.fixture
def cache_dir(execution_options):
    return execution_options.cache_dir


@pytest.fixture(scope="session")
def runtime(execution_options, tmp_path_factory):
    for name in ("FLASHINFER_AOT_PATHS", "FLASHINFER_ACLNN_ADAPTER_PATH"):
        if not os.environ.get(name):
            raise pytest.UsageError(f"{name} is required for NPU execution. Source packages.env first.")
    os.environ["FLASHINFER_NPU_JIT_DISABLE"] = "1"
    from .common.operator_api import Runtime
    return Runtime(tmp_path_factory.mktemp("vendors"), execution_options.device_id)


@pytest.fixture(scope="session")
def fia_v5(runtime):
    from .common.fia_v5 import FiaV5

    return FiaV5()


@pytest.fixture
def accuracy_runtime(golden_mode, execution_options, cache_dir, params, request):
    if "npu" in golden_mode:
        return request.getfixturevalue("runtime")
    if execution_options.reference_backend == "kernel" and "cpu" in golden_mode:
        from .common.golden_cache import cache_run_slot

        slot = cache_run_slot(cache_dir, params.get("case_set", "document_small_d128"), params["name"],
                              execution_options.inputs, execution_options.npu_mode, params["kv_cache_layout"],
                              params["scale_dtype"])
        slot = slot / "schedule.json"
        if "gen" in golden_mode or not slot.exists():
            return request.getfixturevalue("runtime")
    return None


@pytest.fixture(scope="session")
def perf_options(execution_options):
    from copy import copy
    opt = copy(execution_options)
    opt.npu_mode = opt.perf_mode or opt.npu_mode
    opt.output = opt.perf_output or opt.output
    if opt.compare_fia_v5 and (opt.npu_mode not in ("eager", "graph")
                               or opt.scale_dtype != "e8m0" or opt.kv_layout != "PA_BNBD"):
        raise pytest.UsageError("--compare-fia-v5 requires eager or graph, --scale-dtype e8m0 and --kv-layout PA_BNBD")
    return opt
