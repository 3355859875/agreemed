"""描述性敏感性分析：最终测试的 6 任务合并区间去掉 ADNI_early（测试折只有 9 个访视、增益最大）后是否还成立。
输出 results/cappm/sensitivity_final.json
用法：~/.local/bin/uv run --no-project --with numpy --with scikit-learn python src/cappm_agents/sensitivity_final.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_main import RES, TASKS, arms, boot, load, main_arm  # noqa: E402

M = main_arm()
B = {}
for t in TASKS:
    runs = load("main", t, True)
    k = len(runs[0]["probs"]["C"][0])
    B[t] = boot({r["seed"]: (np.asarray(r["y"]), arms(r["probs"])[0]) for r in runs}, k, 2000, M)
out = {}
for name, ts in (("all6", TASKS), ("without_ADNI_early", [t for t in TASKS if t != "ADNI_early"])):
    out[name] = {}
    for c in ("NEG-C", "NEG-Cpre", "U-C", "Cpre-C"):
        v = np.mean([np.asarray(B[t][c]["samples"]) for t in ts], axis=0)
        out[name][c] = dict(point=float(np.mean([B[t][c]["point"] for t in ts])), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
(RES / "sensitivity_final.json").write_text(json.dumps(dict(main_arm=M, **out), indent=1))
for n, d in out.items():
    print(n, {c: f"{q['point']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}]" for c, q in d.items()})
