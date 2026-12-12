"""方向 A 主实验分析：在 main_cv.py 保存的逐题概率上算各融合规则、消融、机制和缺模态结果。

开发阶段：python src/cappm_agents/analyze_main.py --out main          （读 r1..r6）
最终测试：python src/cappm_agents/analyze_main.py --out main --final  （读 r0，种子 0–4，含配对 bootstrap）
用法：~/.local/bin/uv run --no-project --with numpy --with scikit-learn python src/cappm_agents/analyze_main.py ...
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(os.environ.get("CAPPM_ROOT", Path(__file__).resolve().parents[2]))
RES = ROOT / "results" / "cappm"
TASKS = ["ANM", "ANM_early", "ANM_MMSE", "ADNI", "ADNI_early", "ADNI_MMSE"]
NAMES = {"C": "CAPPM", "Cnc": "CAPPM−conf", "Cat": "Concat", "P": "P 晚融合（配对）", "Cpre": "C+pre（公平对照）",
         "U": "U 平均", "UW": "U-uw 不确定度加权", "All3": "All3 三者平均", "NEG": "协商（主）", "LRm": "MRI 智能体 + 蛋白 LR",
         "NEG_LR": "协商（蛋白 LR）"}
CANDIDATES = ["NEG", "U", "UW", "All3"]  # 协议里的最终方法候选


def unc(p):
    k = p.shape[1]
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(k)


def uw(p1, p2):
    w1, w2 = 1 - unc(p1), 1 - unc(p2)
    s = np.clip(w1 + w2, 1e-6, None)
    return (w1[:, None] * p1 + w2[:, None] * p2) / s[:, None]


def negotiate(p1, p2, pm):
    cons = uw(p1, p2)
    conflict = p1.argmax(1) != p2.argmax(1)
    out = cons.copy()
    out[conflict] = (cons[conflict] + pm[conflict]) / 2
    return out, conflict


def arms(pr):
    p = {a: np.asarray(v) for a, v in pr.items()}
    p["P"] = (p["P_mri"] + p["P_pro"]) / 2
    p["U"] = (p["U_mri"] + p["U_pro"]) / 2
    p["UW"] = uw(p["U_mri"], p["U_pro"])
    p["All3"] = (p["U_mri"] + p["U_pro"] + p["Cpre"]) / 3
    p["NEG"], conflict = negotiate(p["U_mri"], p["U_pro"], p["Cpre"])
    p["LRm"] = (p["U_mri"] + p["LR_pro"]) / 2
    p["NEG_LR"], _ = negotiate(p["U_mri"], p["LR_pro"], p["Cpre"])
    return p, conflict


def f1(y, p):
    return f1_score(y, p.argmax(1), average="macro")


def met(y, p, k):
    m = dict(f1=float(f1(y, p)), acc=float(accuracy_score(y, p.argmax(1))))
    try:
        m["auroc"] = float(roc_auc_score(np.eye(k)[y], p, average="macro", multi_class="ovr"))
    except ValueError:
        m["auroc"] = float("nan")
    return m


def load(out, task, final):
    d = RES / out / task
    runs = [json.loads(p.read_text()) for p in sorted(d.glob("r*_s*.json"))] if d.exists() else []
    return [r for r in runs if (r["round"] == 0) == final]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="main")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    tag = "final" if a.final else "dev"
    S, L = {}, []
    L += [f"# 方向 A 主实验{'最终测试' if a.final else '开发阶段（6 折轮换 CV）'}汇总", "",
          "协议见作业 README「方向 A 主实验协议」。宏 F1；" + ("测试折 = CAPPM 第 0 折，5 个种子。" if a.final else "每个种子先对 6 个评估折求平均，再对种子求均值，括号为种子间标准差。"), ""]
    order = ["C", "Cnc", "Cat", "P", "Cpre", "U", "UW", "All3", "NEG", "LRm", "NEG_LR"]
    table = {}
    for t in TASKS:
        runs = load(a.out, t, a.final)
        if not runs:
            continue
        k = len(runs[0]["probs"]["C"][0])
        seeds = sorted({r["seed"] for r in runs})
        per_seed = {m: {x: [] for x in order + ["U_mri", "U_pro", "P_mri", "P_pro", "LR_pro", "C_hm", "C_hp", "Cpre_hm", "Cpre_hp"]} for m in ("f1", "acc", "auroc")}
        mech = dict(n=0, conflict=0, acc_agree_U=[], acc_conf_U=[], acc_conf_NEG=[], acc_conf_Cpre=[], acc_conf_mri=[], acc_conf_pro=[])
        miss = {"mri_only": {}, "pro_only": {}}
        cost = {}
        pooled = {}  # 最终测试：每个种子在测试访视上的概率，用于 bootstrap
        for s in seeds:
            rs = [r for r in runs if r["seed"] == s]
            vals = {m: {x: [] for x in per_seed["f1"]} for m in per_seed}
            mm = {"mri_only": {}, "pro_only": {}}
            for r in rs:
                y = np.asarray(r["y"])
                p, conflict = arms(r["probs"])
                for x in per_seed["f1"]:
                    mt = met(y, p[x], k)
                    for m in vals:
                        vals[m][x].append(mt[m])
                mech["n"] += len(y)
                mech["conflict"] += int(conflict.sum())
                ok = lambda q: (q.argmax(1) == y)
                mech["acc_agree_U"] += ok(p["U"])[~conflict].tolist()
                for key, x in (("acc_conf_U", "U"), ("acc_conf_NEG", "NEG"), ("acc_conf_Cpre", "Cpre"), ("acc_conf_mri", "U_mri"), ("acc_conf_pro", "U_pro")):
                    mech[key] += ok(p[x])[conflict].tolist()
                for kind in mm:
                    for x, v in r["miss"][kind].items():
                        if x == "y":
                            continue
                        mm[kind].setdefault(x, ([], []))
                        mm[kind][x][0].extend(r["miss"][kind]["y"])
                        mm[kind][x][1].extend(v)
                for x, v in r["seconds"].items():
                    cost.setdefault(x, []).append(v)
                cost.setdefault("_params", r["n_params"])
                if a.final:
                    pooled[s] = (y, p)
            for m in vals:
                for x in vals[m]:
                    per_seed[m][x].append(float(np.nanmean(vals[m][x])))
            for kind in mm:
                for x, (yy, pp) in mm[kind].items():
                    if len(yy):
                        miss[kind].setdefault(x, []).append(dict(n=len(yy), f1=float(f1(np.asarray(yy), np.asarray(pp))),
                                                               acc=float(np.mean(np.asarray(pp).argmax(1) == np.asarray(yy)))))
        mean = {m: {x: float(np.mean(v)) for x, v in per_seed[m].items()} for m in per_seed}
        sd = {x: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan") for x, v in per_seed["f1"].items()}
        wins = {x: int(sum(json_f1(r, x, k) > json_f1(r, "C", k) for r in runs)) for x in ["Cpre", "U", "NEG", "UW", "All3"]}
        S[t] = dict(seeds=seeds, n_runs=len(runs), mean=mean, sd_f1=sd, per_seed_f1=per_seed["f1"], wins_over_C=wins,
                    mechanism=dict(conflict_rate=mech["conflict"] / mech["n"], **{kk: float(np.mean(v)) if v else float("nan") for kk, v in mech.items() if kk.startswith("acc")}),
                    missing={kind: {x: dict(n=v[0]["n"], f1=float(np.mean([q["f1"] for q in v])), acc=float(np.mean([q["acc"] for q in v]))) for x, v in miss[kind].items()} for kind in miss},
                    cost=dict(seconds={x: float(np.mean(v)) for x, v in cost.items() if x != "_params"}, params=cost.get("_params")))
        if a.final:
            S[t]["boot"] = boot(pooled, k, a.boot, main_arm())
        table[t] = mean
    # ---- 表 1：主结果
    L += ["## 主结果（宏 F1）", "", "| 方法 | " + " | ".join(TASKS) + " | 6 任务平均 |", "| --- |" + " --- |" * (len(TASKS) + 1)]
    for x in order:
        row = [S[t]["mean"]["f1"][x] for t in TASKS if t in S]
        L.append(f"| {NAMES[x]} | " + " | ".join(f"{S[t]['mean']['f1'][x]:.3f} ({S[t]['sd_f1'][x]:.3f})" for t in TASKS if t in S) + f" | {np.mean(row):.3f} |")
    for m in ("acc", "auroc"):
        L += ["", f"{m}：" + "；".join(f"{NAMES[x]} " + "/".join(f"{S[t]['mean'][m][x]:.3f}" for t in TASKS if t in S) for x in ("C", "Cpre", "U", "NEG"))]
    complete = len(S) == 6
    if complete and a.final:
        avg = {x: float(np.mean([S[t]["mean"]["f1"][x] for t in TASKS])) for x in CANDIDATES}
        S["selection"] = dict(avg_f1_test=avg, chosen=main_arm(), note="最终方法由开发阶段选定，测试结果不参与选择")
        L += ["", f"**最终方法（开发阶段已选定，测试不参与选择）**：{NAMES[main_arm()]}；测试上各候选的 6 任务平均宏 F1 仅供参考：" + "，".join(f"{NAMES[x]} {v:.4f}" for x, v in avg.items())]
    elif complete:
        avg = {x: float(np.mean([S[t]["mean"]["f1"][x] for t in TASKS])) for x in CANDIDATES}
        best = max(CANDIDATES, key=avg.get)
        S["selection"] = dict(avg_f1=avg, chosen=best)
        L += ["", f"**最终方法选择（协议规则：候选 {CANDIDATES} 里 6 任务 CV 平均宏 F1 最高）**：" + "，".join(f"{NAMES[x]} {v:.4f}" for x, v in avg.items()) + f" → **{NAMES[best]}**"]
    # ---- 表 2：差值
    L += ["", "## 与 CAPPM、公平对照的差（宏 F1，均值）", "", "| 任务 | C+pre − C | U − C | 协商 − C | 协商 − C+pre | 协商 − U |", "| --- | --- | --- | --- | --- | --- |"]
    for t in S:
        if t not in TASKS:
            continue
        f = S[t]["mean"]["f1"]
        L.append(f"| {t} | {f['Cpre'] - f['C']:+.3f} | {f['U'] - f['C']:+.3f} | {f['NEG'] - f['C']:+.3f} | {f['NEG'] - f['Cpre']:+.3f} | {f['NEG'] - f['U']:+.3f} |")
    if a.final:
        L += ["", "## 配对 bootstrap（测试访视重采样 2,000 次，5 个种子平均 F1 之差，95% 区间）", "", f"| 任务 | n | {NAMES[main_arm()]} − C | {NAMES[main_arm()]} − C+pre | U − C | C+pre − C |", "| --- | --- | --- | --- | --- | --- |"]
        for t in TASKS:
            if t in S:
                b = S[t]["boot"]
                L.append(f"| {t} | {b['n']} | " + " | ".join(fmt_ci(b[c]) for c in ("NEG-C", "NEG-Cpre", "U-C", "Cpre-C")) + " |")
        if complete:
            S["boot_all"] = boot_all({t: S[t]["boot"] for t in TASKS})
            L.append("| 6 任务等权合并 | — | " + " | ".join(fmt_ci(S["boot_all"][c]) for c in ("NEG-C", "NEG-Cpre", "U-C", "Cpre-C")) + " |")
    # ---- 机制
    L += ["", "## 协商机制（评估折配对访视合并）", "", "| 任务 | 冲突比例 | 一致时 U 准确率 | 冲突时：MRI / 蛋白 / U / 调解 / 协商 准确率 |", "| --- | --- | --- | --- |"]
    for t in TASKS:
        if t in S:
            m = S[t]["mechanism"]
            L.append(f"| {t} | {m['conflict_rate']:.2f} | {m['acc_agree_U']:.3f} | {m['acc_conf_mri']:.3f} / {m['acc_conf_pro']:.3f} / {m['acc_conf_U']:.3f} / {m['acc_conf_Cpre']:.3f} / {m['acc_conf_NEG']:.3f} |")
    # ---- 缺模态
    L += ["", "## 缺模态", "", "评估访视只给一种模态（宏 F1）：", "", "| 任务 | 只给 MRI：CAPPM 头 / C+pre 头 / MRI 智能体 | 只给蛋白：CAPPM 头 / C+pre 头 / 蛋白智能体 / 蛋白 LR |", "| --- | --- | --- |"]
    for t in TASKS:
        if t in S:
            f = S[t]["mean"]["f1"]
            L.append(f"| {t} | {f['C_hm']:.3f} / {f['Cpre_hm']:.3f} / {f['U_mri']:.3f} | {f['C_hp']:.3f} / {f['Cpre_hp']:.3f} / {f['U_pro']:.3f} / {f['LR_pro']:.3f} |")
    L += ["", "评估折被试的真实缺模态访视（这些访视不进训练；合并各轮后算，种子平均）：", ""]
    for t in TASKS:
        if t in S:
            for kind, v in S[t]["missing"].items():
                if v:
                    L.append(f"- {t} {kind}（n={next(iter(v.values()))['n']}）：" + "，".join(f"{x} F1 {q['f1']:.3f} / 准确率 {q['acc']:.3f}" for x, q in v.items()))
    # ---- 成本
    L += ["", "## 成本（每轮平均训练秒数；参数量）", ""]
    for t in TASKS:
        if t in S:
            c = S[t]["cost"]
            L.append(f"- {t}：" + "，".join(f"{x} {v:.0f}s" for x, v in c["seconds"].items()) + f"；参数 {c['params']}")
    (RES / f"main_{tag}_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
    (RES / f"主实验{'最终测试' if a.final else '开发'}汇总.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def json_f1(r, x, k):
    p, _ = arms(r["probs"])
    return f1(np.asarray(r["y"]), p[x])


def main_arm():
    """最终测试用开发阶段按协议选出的方法。"""
    f = RES / "main_dev_summary.json"
    return json.loads(f.read_text())["selection"]["chosen"] if f.exists() else "NEG"


def boot(pooled, k, B, M):
    seeds = sorted(pooled)
    y = pooled[seeds[0]][0]
    n = len(y)
    rng = np.random.default_rng(0)
    pairs = {"NEG-C": (M, "C"), "NEG-Cpre": (M, "Cpre"), "U-C": ("U", "C"), "Cpre-C": ("Cpre", "C")}
    pred = {x: [pooled[s][1][x].argmax(1) for s in seeds] for x in {M, "C", "Cpre", "U"}}
    out = {c: [] for c in pairs}
    idx_all = [np.arange(n)] + [rng.integers(0, n, n) for _ in range(B)]
    for j, idx in enumerate(idx_all):
        for c, (a_, b_) in pairs.items():
            d = np.mean([f1_score(y[idx], pa[idx], average="macro") - f1_score(y[idx], pb[idx], average="macro")
                         for pa, pb in zip(pred[a_], pred[b_])])
            out[c].append(d)
    return dict(n=int(n), **{c: dict(point=float(v[0]), lo=float(np.percentile(v[1:], 2.5)), hi=float(np.percentile(v[1:], 97.5)), samples=v[1:]) for c, v in out.items()})


def boot_all(bs):
    res = {}
    for c in ("NEG-C", "NEG-Cpre", "U-C", "Cpre-C"):
        v = np.mean([np.asarray(b[c]["samples"]) for b in bs.values()], axis=0)
        pt = float(np.mean([b[c]["point"] for b in bs.values()]))
        res[c] = dict(point=pt, lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
    for b in bs.values():
        for c in res:
            b[c].pop("samples", None)
    return res


def fmt_ci(d):
    return f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


if __name__ == "__main__":
    main()
