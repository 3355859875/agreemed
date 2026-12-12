#!/bin/bash
# 方向 A 最终测试（只跑一次）：CAPPM 官方划分（第 0 折测试、第 1 折选 epoch），种子 0–4。结束写 "final done"。
# 用法（仓库根目录）：nohup bash scripts/run_final.sh > logs/final.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p logs
run() { gpu=$1; name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu $PY src/cappm_agents/main_cv.py --raw-root data/raw/data --rounds 0 "$@" > logs/final_$name.log 2>&1; echo "$name rc=$?"; }
run 0 ANM_a --task ANM --seeds 0 1 &
run 0 ANM_b --task ANM --seeds 2 3 4 &
run 0 ANM_MMSE_a --task ANM_MMSE --seeds 0 1 &
run 0 ANM_MMSE_b --task ANM_MMSE --seeds 2 3 4 &
run 0 ANM_early --task ANM_early --seeds 0 1 2 3 4 &
run 0 ADNI --task ADNI --seeds 0 1 2 3 4 &
run 0 ADNI_early --task ADNI_early --seeds 0 1 2 3 4 &
run 0 ADNI_MMSE --task ADNI_MMSE --seeds 0 1 2 3 4 &
wait
echo "final done $(date +%H:%M)"
