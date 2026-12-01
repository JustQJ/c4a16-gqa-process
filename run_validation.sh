#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo 'Usage: bash run_validation.sh reference|accuracy|all|performance|smoke RESULTS_DIR [pytest options]' >&2
    exit 2
fi
phase=$1
case $phase in reference|accuracy|all|performance|smoke) ;; *) echo "Unknown phase $phase" >&2; exit 2 ;; esac
mkdir -p "$2"
root=$(cd "$2" && pwd)
shift 2
test_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${C4A16_PYTHON:-$(command -v python3)}
export PYTHONPATH="$test_root${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=${C4A16_DEVICE:-${ASCEND_RT_VISIBLE_DEVICES:-7}}
cd "$test_root"

if [[ $phase == smoke ]]; then
    "$python" -B -u validate_c4a16.py "$@" 2>&1 | tee "$root/smoke.log"
    exit
fi
output="$root/$phase"
mkdir -p "$output"
entry=c4a16_test/test_quant_flash_attn_func_rdv.py
selection=(--scope small --accuracy-case-set all)
if [[ $phase == performance ]]; then
    entry=c4a16_test/test_quant_flash_attn_perf_rdv.py
    selection=(--scope small --perf-case-set all --run-perf)
fi
run=("$python" -B -m pytest -q -p no:cacheprovider "$entry" --phase "$phase" "${selection[@]}"
    --output "$output" --cache-dir "$root/cache" --junitxml="$output/junit.xml" "$@")
if [[ ${SAVE_NPU:-1} == 1 && ( $phase == all || $phase == accuracy ) ]]; then
    run+=(--save-npu)
fi
rm -f "$output/junit.xml"
{
    printf '%q ' "${run[@]}"
    printf '\n'
} > "$output/command.txt"
rc=0
"${run[@]}" 2>&1 | tee "$output/pytest.log" || rc=$?
"$python" -B -m c4a16_test.common.perf_report "$output"
exit "$rc"
