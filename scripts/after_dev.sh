#!/bin/bash
# 开发阶段 108 个结果齐了之后：GPU 1 跑 LLM 先验打分 → 知识智能体 6 折；GPU 0 跑剂量–效应 6 折。结束写 "after_dev done"。
# 用法（仓库根目录）：nohup bash scripts/after_dev.sh > logs/after_dev.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p logs
until [ "$(ls results/cappm/main/*/r[1-6]_s*.json 2>/dev/null | wc -l)" -ge 108 ]; do sleep 60; done
while pgrep -u "$USER" -f "cappm_agents/main_cv.py" > /dev/null; do sleep 30; done
echo "dev complete $(date +%H:%M)"
(
  CUDA_VISIBLE_DEVICES=1 $PY src/cappm_agents/llm_prior.py score > logs/llm_prior.log 2>&1; echo "llm_prior rc=$?"
  for t in ANM ANM_early ANM_MMSE ADNI ADNI_early ADNI_MMSE; do
    CUDA_VISIBLE_DEVICES=1 $PY src/cappm_agents/knowledge_cv.py --task $t --raw-root data/raw/data > logs/knowledge_$t.log 2>&1 &
  done; wait; echo "knowledge done $(date +%H:%M)"
) &
(
  for t in ANM ANM_early ANM_MMSE ADNI ADNI_early ADNI_MMSE; do
    CUDA_VISIBLE_DEVICES=0 $PY src/cappm_agents/dose_cv.py --task $t --raw-root data/raw/data > logs/dose_$t.log 2>&1 &
  done; wait; echo "dose done $(date +%H:%M)"
) &
wait
echo "after_dev done $(date +%H:%M)"
