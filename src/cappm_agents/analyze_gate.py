"""方向 A 可行性判定：读 results/cappm/gate/<task>/r*_s*.json 和 audit.json，按协议算 σ_C、U − C 等。

输出 results/cappm/gate_summary.json、results/cappm/可行性汇总.md
用法：~/.local/bin/uv run --no-project --with numpy python src/cappm_agents/analyze_gate.py
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CAPPM_ROOT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results" / "cappm"
TASKS = ["ANM", "ANM_early", "ANM_MMSE", "ADNI", "ADNI_early", "ADNI_MMSE"]
ARMS = ["C", "P", "U", "P_mri", "P_pro", "U_mri", "U_pro"]


def main():
    audit = json.loads((RES / "audit.json").read_text()) if (RES / "audit.json").exists() else {}
    out, L = {}, ["# 方向 A 可行性汇总", "", "协议见作业 README「方向 A 可行性实验协议」。6 折轮换交叉验证（测试折未动），种子 0–2；指标为评估折宏 F1 的 6 折平均。", ""]
    L += ["| 任务 | 训练访视增加（MRI / 蛋白） | C | P | U | σ_C | U − C | U − P | P − C | 达标 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    n_pass = 0
    for t in TASKS:
        d = RES / "gate" / t
        runs = [json.loads(p.read_text()) for p in sorted(d.glob("r*_s*.json"))] if d.exists() else []
        if not runs:
            continue
        seeds = sorted({r["seed"] for r in runs})
        per_seed = {a: [] for a in ARMS}
        per_seed_metric = {m: {a: [] for a in ARMS} for m in ("acc", "auroc")}
        for s in seeds:
            rs = [r for r in runs if r["seed"] == s]
            for a in ARMS:
                per_seed[a].append(np.mean([r["metrics"][a]["f1"] for r in rs]))
                for m in per_seed_metric:
                    per_seed_metric[m][a].append(np.nanmean([r["metrics"][a][m] for r in rs]))
        mean = {a: float(np.mean(v)) for a, v in per_seed.items()}
        sigma = float(np.std(per_seed["C"], ddof=1)) if len(seeds) > 1 else float("nan")
        # 训练访视增加：用实际各轮训练数的平均
        ntr = [r["n_train"] for r in runs]
        g_m = np.mean([n["mri_unpaired"] / n["paired"] for n in ntr])
        g_p = np.mean([n["pro_unpaired"] / n["paired"] for n in ntr])
        pre = max(g_m, g_p) >= 0.30
        uc = mean["U"] - mean["C"]
        ok = pre and uc > 0 and uc > sigma
        complete = len(runs) == 18
        n_pass += ok and complete
        out[t] = dict(n_runs=len(runs), seeds=seeds, f1=mean, f1_per_seed={a: list(map(float, v)) for a, v in per_seed.items()},
                      acc={a: float(np.mean(v)) for a, v in per_seed_metric["acc"].items()},
                      auroc={a: float(np.mean(v)) for a, v in per_seed_metric["auroc"].items()},
                      sigma_C=sigma, gain=dict(mri=float(g_m), protein=float(g_p)), precondition=bool(pre),
                      U_minus_C=uc, U_minus_P=mean["U"] - mean["P"], P_minus_C=mean["P"] - mean["C"], pass_=bool(ok),
                      audit=audit.get(t, {}).get("gain"))
        L.append(f"| {t}{'' if complete else f'（{len(runs)}/18）'} | {g_m:+.0%} / {g_p:+.0%} | {mean['C']:.3f} | {mean['P']:.3f} | {mean['U']:.3f} | "
                 f"{sigma:.3f} | {uc:+.3f} | {mean['U'] - mean['P']:+.3f} | {mean['P'] - mean['C']:+.3f} | {'是' if ok else '否'} |")
    L += ["", "单模态智能体（宏 F1）：" + "；".join(f"{t} P_mri {v['f1']['P_mri']:.3f} / U_mri {v['f1']['U_mri']:.3f} / "
                                              f"P_pro {v['f1']['P_pro']:.3f} / U_pro {v['f1']['U_pro']:.3f}" for t, v in out.items()), ""]
    if len(out) == 6 and all(v["n_runs"] == 18 for v in out.values()):
        out["gate"] = dict(n_pass=int(n_pass), pass_=n_pass >= 3,
                           decision="过：方向 A 按“未配对数据 + 模态智能体”做主方法" if n_pass >= 3 else "不过：回到方案 ②")
        L.append(f"**判定**：{n_pass}/6 个任务达标 → {out['gate']['decision']}")
    (RES / "gate_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    (RES / "可行性汇总.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
