#!/bin/bash
# 方向 A 主实验开发阶段（6 折轮换 × 种子 0–2），两张卡各 4 个进程；全部结束后写 "all done"。
# 用法（仓库根目录）：nohup bash scripts/run_main.sh > logs/main.log 2>&1 &
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p logs
run() { gpu=$1; name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu $PY src/cappm_agents/main_cv.py --raw-root data/raw/data "$@" > logs/main_$name.log 2>&1; echo "$name rc=$?"; }
run 0 ANM_a --task ANM --rounds 1 2 3 &
run 0 ANM_b --task ANM --rounds 4 5 6 &
run 0 ADNI --task ADNI &
run 0 ADNI_early --task ADNI_early &
run 1 ANM_MMSE_a --task ANM_MMSE --rounds 1 2 3 &
run 1 ANM_MMSE_b --task ANM_MMSE --rounds 4 5 6 &
run 1 ANM_early --task ANM_early &
run 1 ADNI_MMSE --task ADNI_MMSE &
wait
echo "all done $(date +%H:%M)"
