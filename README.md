# C4A16 GQA

在 Ascend950 上运行 FlashInfer `mixed_quant_flash_attn` 与配套的 `mixed_quant_flash_attn_metadata`。主算子使用 BF16 Query、E2M1 packed KV，以及逐 token、每 D32 一组的 BF16 或 E8M0 scale。
## 1. 安装代码

在装有 CANN、PyTorch、TorchNPU、C/C++ 编译器和 CMake 的 Ascend950 Linux 容器中执行。下面使用 `tangpeng_a16c4` 的工作目录。将 `FLASHINFER_SRC` 指向含有两个算子的 FlashInfer checkout，将 `FLASHINFER_CATLASS_ROOT` 指向配套的 CATLASS checkout。先用 `npu-smi info` 查看空闲显存，再设置 `C4A16_DEVICE` 为选中的物理卡号。

```bash
export WORK_ROOT=${WORK_ROOT:-/home/t00970481/C4A16-GQA}
export TEST_ROOT=${TEST_ROOT:-$WORK_ROOT/c4a16-gqa-process}
export FLASHINFER_SRC=${FLASHINFER_SRC:-$WORK_ROOT/flashinfer-ascend}
export FLASHINFER_CATLASS_ROOT=${FLASHINFER_CATLASS_ROOT:-$WORK_ROOT/catlass-c4a16}
export BUILD_DIR=${BUILD_DIR:-$WORK_ROOT/build/c4a16-gqa}
export C4A16_DEVICE=${C4A16_DEVICE:-7}
export ASCEND_RT_VISIBLE_DEVICES="$C4A16_DEVICE"

cd "$TEST_ROOT"
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export C4A16_PYTHON="$(command -v python3)"
npu-smi info
"$C4A16_PYTHON" -m pip install -r requirements.txt

set -o pipefail
mkdir -p "$BUILD_DIR"
bash build_packages.sh "$FLASHINFER_SRC" "$BUILD_DIR" 2>&1 | tee "$BUILD_DIR/build.log" &&
  source "$BUILD_DIR/packages.env"
```

`build_packages.sh` 构建两个 Ascend950 AOT 算子包和 ACLNN adapter。`packages.env` 配置 FlashInfer 源码、AOT 包与 adapter 的路径，并关闭 NPU JIT。新终端重新加载 CANN 和 `packages.env`。通过 `ASCEND_RT_VISIBLE_DEVICES` 只暴露一张物理卡后，pytest 的 `--device-id` 默认指向逻辑设备 `0`。

需要离线安装 pytest 时，准备与容器 Python 版本匹配的 wheel 目录，用 `PIP_NO_INDEX=1 PIP_FIND_LINKS=/path/to/wheels` 执行依赖安装命令。

## 2. 测试精度

`test_quant_flash_attn_func_rdv.py` 是统一的精度入口。默认使用 CPU golden，传入 `--compare-fia-v5` 时以 CANN FIA V5 的输出为参考。

### CPU golden 对照

先用一个 D128 causal 用例跑通 CPU golden、eager 和 ACLGraph。图模式在图外生成 metadata，捕获使用固定输出缓冲区的主算子，再逐元素对比 replay 与 eager。

```bash
cd "$TEST_ROOT"
export RESULT_ROOT=${RESULT_ROOT:-$TEST_ROOT/results/repro}

bash run_validation.sh all "$RESULT_ROOT/eager" \
  --accuracy-case-set document --case-match TP1_short1_TND_M3 \
  --inputs random --npu-mode eager

bash run_validation.sh all "$RESULT_ROOT/graph" \
  --accuracy-case-set document --case-match TP1_short1_TND_M3 \
  --inputs random --npu-mode graph --replays 3
```

跑全量 **1,872 例**时，使用 `--scope full --accuracy-case-set all`。下面的命令复现 5 号卡验收配置，使用模板页输入、`PA_BNBD`、BF16 scale 和默认的 kernel CPU golden，每例执行 3 次 ACLGraph 回放。

```bash
cd "$TEST_ROOT"
export RESULT_ROOT="${RESULT_ROOT:-$TEST_ROOT/results/repro}"

C4A16_DEVICE=5 SAVE_NPU=0 \
bash run_validation.sh all "$RESULT_ROOT/cpu-golden-full-card5" \
  --scope full --accuracy-case-set all \
  --inputs bank --npu-mode graph --replays 3 \
  --reference-threads 1
```

真机验收将全量用例分成 48 个分片。每个分片使用独立的结果目录，设置 `--shard-count 48` 和相应的 `--shard-index`（0 到 47）。先用 `reference` 生成 CPU golden，再在同一分片目录用 `all --resume` 复用参考缓存并执行 NPU 对比。

`run_validation.sh all` 依次生成输入、计算参考值、跑 NPU 并比较。可用 `reference` 和 `accuracy` 分阶段执行，两阶段共用结果目录和用例、输入、布局及 dtype 参数。`--resume` 复用已有缓存和通过记录。大批量测试可设 `SAVE_NPU=0`，逐例指标仍写入 `records/` 和 `cases.csv`。

| `--accuracy-case-set` | Small 用例数 | Full 用例数 | 覆盖 |
| --- | ---: | ---: | --- |
| `document` | 612 | 1,620 | D128，Qwen3-30B TP1/2/4 |
| `document_small_d256` | 204 | 204 | D256，Qwen3.6-35B TP2 |
| `qwen3_8b` / `qwen3_8b_page256` | 20 / 16 | 20 / 16 | D128，page=128/256，物理页池分别为 65536/32768 页 |
| `bench16k` | 12 | 12 | D256，page=128 |
| `all` | 864 | 1,872 | 上述全部集合 |

`--inputs random` 生成独立 FP4 payload 与 scale，`bank` 使用模板页。用 `--kv-layout` 切换 `PA_BNBD`、`PA_BBND`、`PA_NZ`，用 `--scale-dtype` 切换 `bf16` 与 `e8m0`。`--kind` 可筛选 `prefill`、`decode` 或 `mixed`。`run_validation.sh smoke "$RESULT_ROOT/smoke"` 运行 12 个专项烟测，可加 `--cpu-only` 自检 CPU 参考。

默认 [CPU kernel golden](c4a16_test/common/cpu_mxfp4_golden_kernel.py) 按设备 metadata 模拟 BF16 P 舍入和 FP32 split-KV 归约。`--reference-backend global` 使用 [全局 FP64 参考](c4a16_test/common/cpu_mxfp4_golden_fp64.py)。BF16 Attention 用 `atol=1e-4, rtol=0.0078125`，每例至少 99.5% 元素通过，超限元素的最大归一化误差小于 10。FP32 LSE 用 `atol=2.5e-5, rtol=0.005` 检查每个有限元素。空行要求 Attention 为 0、LSE 为 `+inf`。

### CANN FIA V5 配对精度

FlashInfer 和 CANN `aclnnFusedInferAttentionScoreV5` 共用 BF16 Q、`PA_BNBD` FP4 KV、页表和 E8M0 scale。FIA V5 的 6/6 模式在执行前按页表整理 scale。用例关闭 LSE，比较 Attention。默认基线是当前 CANN 的 `libopapi.so`。对照指定源码构建时，设置 `C4A16_FIA_V5_LIBRARY` 为导出 V5 接口的库，并将对应 vendor 目录加入 `ASCEND_CUSTOM_OPP_PATH`。

`--compare-fia-v5` 默认选择 Qwen3-8B 两种页大小共 36 例和 bench16k 的 16 例。可用 `--accuracy-case-set qwen3_8b`、`qwen3_8b_page256` 或 `bench16k` 分组运行。图模式使用 `--npu-mode graph`，两边分别校验 replay 与各自的 eager 输出。

```bash
bash run_validation.sh all "$RESULT_ROOT/fia-v5-accuracy" \
  --compare-fia-v5 --inputs random --npu-mode eager
```

逐例记录和汇总 CSV 写到 `$RESULT_ROOT/fia-v5-accuracy/all/`。

## 3. CANN FIA V5 性能对比

完成第 1 节后，在同一张物理卡上运行 `test_quant_flash_attn_perf_rdv.py` 的配对模式。`--compare-fia-v5` 让 FlashInfer 和 CANN FIA V5 使用同一份 BF16 Q、`PA_BNBD` FP4 KV、E8M0 scale 和页表。程序先校验两边的 eager Attention，再分别 capture 固定输出地址的图，并校验各自的 replay 输出。`graph` 模式用 NPU Event 测 replay 时延，设置 `PERF_MODE=eager` 可测 eager 调用时延。输入准备、FlashInfer metadata 生成、FIA V5 scale 重排和图 capture 都在计时前完成。

```bash
cd "$TEST_ROOT"
RESULT_ROOT="${RESULT_ROOT:-$TEST_ROOT/results/repro}"
PERF_MODE="${PERF_MODE:-graph}"

# bench16k，D256，page=128，16 例
bash run_validation.sh performance "$RESULT_ROOT/fia-v5-$PERF_MODE-bench16k" \
  --perf-case-set bench16k --perf-mode "$PERF_MODE" --scale-dtype e8m0 --compare-fia-v5

# Qwen3-8B，D128，page=128，20 例
bash run_validation.sh performance "$RESULT_ROOT/fia-v5-$PERF_MODE-qwen3_8b" \
  --perf-case-set qwen3_8b --perf-mode "$PERF_MODE" --scale-dtype e8m0 --compare-fia-v5

# Qwen3-8B，D128，page=256，16 例
bash run_validation.sh performance "$RESULT_ROOT/fia-v5-$PERF_MODE-qwen3_8b_page256" \
  --perf-case-set qwen3_8b_page256 --perf-mode "$PERF_MODE" --scale-dtype e8m0 --compare-fia-v5
```

默认每侧预热 3 次，计时 5 轮，每轮 20 次调用。每轮用一对 Event 计时并换算成单次平均时延，再取 5 轮中位数。用 `--warmup`、`--rounds`、`--repeats` 调整采样次数。三组共覆盖 52 个 prefill、decode 和 mixed 用例。

每组的 `performance/cases.csv` 逐例记录 `time_us`（FlashInfer）、`fia_v5_time_us`（CANN FIA V5）和 `fia_v5_over_flashinfer`（FIA V5 时延除以 FlashInfer 时延）。两边的逐轮时延与软件版本记录在 `performance/records/`。
