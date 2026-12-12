"""剂量–效应（dose_cv.py）与 LLM 知识智能体（knowledge_cv.py）的分析。
输出 results/cappm/extra_summary.json、results/cappm/补充分析汇总.md
用法：~/.local/bin/uv run --no-project --with numpy --with scikit-learn python src/cappm_agents/analyze_extra.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_main import RES, TASKS, f1, negotiate  # noqa: E402


def runs(d):
    return {(r["round"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted(d.glob("r*_s*.json")))} if d.exists() else {}


def seed_mean(vals):
    """vals: {(round, seed): value} → 先对轮平均，再给各种子列表。"""
    seeds = sorted({s for _, s in vals})
    return [float(np.mean([v for (r, s), v in vals.items() if s == sd])) for sd in seeds]


def main():
    S, L = {"dose": {}, "knowledge": {}}, ["# 补充分析汇总（开发阶段 6 折 × 3 种子，宏 F1）", ""]
    # ---- 剂量–效应
    L += ["## 剂量–效应：未配对数据用多少", "", "| 任务 | 0%（P） | 25% | 50% | 100%（U） | MRI 智能体 0/25/50/100 | 蛋白智能体 0/25/50/100 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for t in TASKS:
        main_r, dose_r = runs(RES / "main" / t), runs(RES / "dose" / t)
        keys = sorted(set(main_r) & set(dose_r))
        if not keys:
            continue
        row = {}
        for name, getm in (("U", lambda r: (np.asarray(r["probs"]["U_mri"]) + np.asarray(r["probs"]["U_pro"])) / 2),
                           ("mri", lambda r: np.asarray(r["probs"]["U_mri"])), ("pro", lambda r: np.asarray(r["probs"]["U_pro"]))):
            p0 = {"U": lambda r: (np.asarray(r["probs"]["P_mri"]) + np.asarray(r["probs"]["P_pro"])) / 2,
                  "mri": lambda r: np.asarray(r["probs"]["P_mri"]), "pro": lambda r: np.asarray(r["probs"]["P_pro"])}[name]
            curve = []
            for frac, src in ((0, "p0"), (25, "d"), (50, "d"), (100, "m")):
                vals = {}
                for kk in keys:
                    y = np.asarray(main_r[kk]["y"])
                    if src == "p0":
                        p = p0(main_r[kk])
                    elif src == "m":
                        p = getm(main_r[kk])
                    else:
                        p = np.asarray(dose_r[kk]["probs"][f"{name}_{frac}"])
                    vals[kk] = f1(y, p)
                sm = seed_mean(vals)
                curve.append(dict(frac=frac, mean=float(np.mean(sm)), sd=float(np.std(sm, ddof=1)) if len(sm) > 1 else float("nan")))
            row[name] = curve
        S["dose"][t] = dict(n_runs=len(keys), **row)
        c = lambda n: "/".join(f"{q['mean']:.3f}" for q in row[n])
        L.append(f"| {t}（{len(keys)}） | " + " | ".join(f"{q['mean']:.3f}" for q in row["U"]) + f" | {c('mri')} | {c('pro')} |")
    # ---- 知识智能体
    L += ["", "## LLM 蛋白知识智能体", "", "| 任务 | K0 无先验 | **K1 软门控** | K1 − K0 | K2 先验选半 | D2 ANOVA 选半 | R2 随机选半 | 协商(K0) | 协商(K1) | K2 与 D2 重合 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    n_pos, diffs = 0, []
    for t in TASKS:
        main_r, kn = runs(RES / "main" / t), runs(RES / "knowledge" / t)
        keys = sorted(set(main_r) & set(kn))
        if not keys:
            continue
        agg = {}
        for a in ("K0", "K1", "K2", "D2", "R2", "NEG_K0", "NEG_K1"):
            vals = {}
            for kk in keys:
                y = np.asarray(kn[kk]["y"])
                if a.startswith("NEG"):
                    p, _ = negotiate(np.asarray(main_r[kk]["probs"]["U_mri"]), np.asarray(kn[kk]["probs"][a[4:]]), np.asarray(main_r[kk]["probs"]["Cpre"]))
                else:
                    p = np.asarray(kn[kk]["probs"][a])
                vals[kk] = f1(y, p)
            sm = seed_mean(vals)
            agg[a] = dict(mean=float(np.mean(sm)), per_seed=sm)
        d = agg["K1"]["mean"] - agg["K0"]["mean"]
        diffs.append(d)
        n_pos += d > 0
        ov = float(np.mean([kn[kk]["overlap_K2_D2"] for kk in keys]))
        S["knowledge"][t] = dict(n_runs=len(keys), overlap_K2_D2=ov, **agg)
        L.append(f"| {t}（{len(keys)}） | {agg['K0']['mean']:.3f} | {agg['K1']['mean']:.3f} | {d:+.3f} | {agg['K2']['mean']:.3f} | {agg['D2']['mean']:.3f} | "
                 f"{agg['R2']['mean']:.3f} | {agg['NEG_K0']['mean']:.3f} | {agg['NEG_K1']['mean']:.3f} | {ov:.2f} |")
    if len(diffs) == 6:
        ok = n_pos >= 4 and np.mean(diffs) > 0
        S["knowledge_decision"] = dict(n_pos=int(n_pos), mean_diff=float(np.mean(diffs)), include=bool(ok))
        L += ["", f"**判定（第 3 阶段）**：K1 − K0 > 0 的任务 {n_pos}/6，平均 {np.mean(diffs):+.4f} → "
              + ("并入最终方法" if ok else "不并入（LLM 先验无增益，如实报告）")]
    pri = RES / "llm" / "prior.json"
    if pri.exists():
        P = json.loads(pri.read_text())
        S["llm_meta"] = P["meta"]
        for src, v in P["prior"].items():
            s = np.array([q["prior"] for q in v.values()])
            top = sorted(v.items(), key=lambda kv: -kv[1]["prior"])[:12]
            S.setdefault("llm_prior_stats", {})[src] = dict(n=len(s), mean=float(s.mean()), frac_ge_05=float((s >= 0.5).mean()),
                                                            mass_mean=float(np.mean([q["mass"] for q in v.values()])),
                                                            top=[(q["desc"][:60], round(q["prior"], 3)) for _, q in top])
        m = P["meta"]
        L += ["", f"LLM 先验：{m['model']}，提示 token 合计 {m['total_prompt_tokens']:,}，耗时 {m['seconds']} s，峰值显存 {m['peak_gb']} GB。"]
        for src, st in S["llm_prior_stats"].items():
            L.append(f"- {src}：{st['n']} 个特征，先验均值 {st['mean']:.3f}，≥ 0.5 的占 {st['frac_ge_05']:.0%}，0–3 四档概率质量均值 {st['mass_mean']:.3f}；最高：" + "；".join(f"{d} {p}" for d, p in st["top"][:8]))
    (RES / "extra_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
    (RES / "补充分析汇总.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
