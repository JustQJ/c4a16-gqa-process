#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo 'Usage: bash build_packages.sh FLASHINFER_SRC BUILD_DIR' >&2
    exit 2
fi
source_root=$(cd "$1" && pwd)
mkdir -p "$2"
build=$(cd "$2" && pwd)
python=${C4A16_PYTHON:-$(command -v python3)}
export PYTHONPATH="$source_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$source_root"
"$python" -B -m flashinfer.operators build \
    --kernel-id ascendc/attention/mixed_quant_flash_attn/native/Ascend950 \
    --kernel-id ascendc/attention/mixed_quant_flash_attn_metadata/native/Ascend950 \
    --output-dir "$build/fi-packages"
"$python" -B -m flashinfer.aclnn.build --output-dir "$build/fi-adapter"

{
    printf 'export C4A16_PYTHON=%q\n' "$python"
    printf 'export FLASHINFER_SRC=%q\n' "$source_root"
    printf 'export FLASHINFER_AOT_PATHS=%q\n' "$build/fi-packages"
    printf 'export FLASHINFER_ACLNN_ADAPTER_PATH=%q\n' "$build/fi-adapter"
    printf 'export PYTHONPATH=%q\n' "$PYTHONPATH"
    printf 'export FLASHINFER_NPU_JIT_DISABLE=1\n'
} > "$build/packages.env"
