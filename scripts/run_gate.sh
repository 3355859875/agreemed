#!/bin/bash
# 方向 A 可行性：6 个任务各一个进程，两张卡各 3 个（模型很小，显存 < 2 GB）。
# 在仓库根目录下：nohup bash scripts/run_gate.sh > logs/gate.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p logs
run() {  # run <gpu> <task>
  local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$1 $PY src/cappm_agents/gate_cv.py --task $2 --raw-root data/raw/data >> logs/gate_$2.log 2>&1
  echo "$(date '+%F %T') $2 rc=$? $(( $(date +%s) - t0 ))s"
}
echo "$(date '+%F %T') start"
run 0 ANM & run 0 ADNI & run 0 ADNI_early &
run 1 ANM_MMSE & run 1 ANM_early & run 1 ADNI_MMSE &
wait
echo "$(date '+%F %T') all done"
