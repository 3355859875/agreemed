"""方向 A 报告配图（本机运行，读 results/cappm/ 下的汇总与逐题结果）。出 PDF（纯矢量）+ SVG 到 figures/。
用法：~/.local/bin/uv run --no-project --with numpy --with matplotlib --with scikit-learn python src/cappm_agents/viz_A.py [图名 ...]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_main as AM  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "cappm"
OUT = ROOT / "figures"
plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none",
                     "font.family": ["Arial Unicode MS", "PingFang SC", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 8.5})
# 一套调色板贯穿全文：灰 = CAPPM 系基线，蓝 = 公平对照，绿 = 模态智能体，红 = 本文方法，金 = LLM 知识
C = {"C": "#8d939b", "Cnc": "#b5bac0", "Cat": "#d5d8dc", "P": "#9fc5a8", "Cpre": "#4c78a8", "U": "#59a14f",
     "UW": "#8cc084", "All3": "#e8a3a8", "NEG": "#d1495b", "LLM": "#c9a227", "mri": "#7f6eb5", "pro": "#e08a3c",
     "paired": "#4c78a8", "light": "#dfe6ee"}
TASKS = AM.TASKS
TN = {"ANM": "ANM", "ANM_early": "ANM-early", "ANM_MMSE": "ANM-MMSE", "ADNI": "ADNI", "ADNI_early": "ADNI-early", "ADNI_MMSE": "ADNI-MMSE"}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_data():
    """图：每个任务可用的配对访视与未配对单模态访视（非测试折）。"""
    a = json.loads((RES / "audit.json").read_text())
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    x = np.arange(len(TASKS))
    pr = [a[t]["paired"]["train"] + a[t]["paired"]["val"] for t in TASKS]
    mo = [sum(a[t]["mri_only"][k] for k in ("train", "val", "new")) for t in TASKS]
    po = [sum(a[t]["protein_only"][k] for k in ("train", "val", "new")) + a[t]["protein_extra_month"]["train"] + a[t]["protein_extra_month"]["new"] for t in TASKS]
    w = 0.27
    for off, v, c, lab in ((-w, pr, C["paired"], "配对访视（CAPPM 只用这些）"), (0, mo, C["mri"], "只有 MRI 的访视"), (w, po, C["pro"], "只有蛋白的访视")):
        b = ax.bar(x + off, v, w, color=c, label=lab)
        ax.bar_label(b, fontsize=6.5, padding=1)
    ax.set_xticks(x, [TN[t] for t in TASKS])
    ax.set_ylabel("访视数（非测试折被试）")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
    ax.set_ylim(0, max(po) * 1.18)
    save(fig, "A1_数据构成")


def load(tag):
    return json.loads((RES / f"main_{tag}_summary.json").read_text())


ARMS = [("Cat", "Concat"), ("Cnc", "CAPPM−conf"), ("C", "CAPPM"), ("P", "P 配对晚融合"), ("Cpre", "C+pre 公平对照"),
        ("U", "U 平均"), ("NEG", "AgreeMed（本文）")]


def _main(tag, name, title):
    S = load(tag)
    fig, axes = plt.subplots(1, 6, figsize=(10.5, 2.5), sharey=False)
    for ax, t in zip(axes, TASKS):
        m, sd = S[t]["mean"]["f1"], S[t]["sd_f1"]
        x = np.arange(len(ARMS))
        ax.bar(x, [m[a] for a, _ in ARMS], 0.72, yerr=[sd[a] for a, _ in ARMS], color=[C[a] for a, _ in ARMS],
               error_kw=dict(lw=0.6, capsize=1.5))
        ax.set_title(TN[t], fontsize=8.5)
        ax.set_xticks([])
        lo = min(m[a] for a, _ in ARMS)
        ax.set_ylim(max(0, lo - 0.12), max(m[a] + sd[a] for a, _ in ARMS) + 0.04)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel(f"宏 F1（{title}）")
    from matplotlib.patches import Patch
    fig.legend([Patch(color=C[a]) for a, _ in ARMS], [n for _, n in ARMS], ncol=7, frameon=False, fontsize=7.5,
               loc="lower center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, name)


def fig_main_dev():
    """开发阶段 CV 宏 F1：各方法 × 6 任务，误差线 = 种子间标准差。"""
    _main("dev", "A2_开发阶段主结果", "6 折 CV")


def fig_main_test():
    _main("final", "A3_测试主结果", "测试折，5 种子")


def fig_forest():
    """测试折配对 bootstrap 95% 区间（森林图）。"""
    S = load("final")
    comps = [("NEG-C", "本文 − CAPPM", C["NEG"]), ("NEG-Cpre", "本文 − C+pre", C["Cpre"]), ("Cpre-C", "C+pre − CAPPM", C["C"])]
    rows = TASKS + ["6 任务合并"]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for j, (c, lab, col) in enumerate(comps):
        for i, t in enumerate(rows):
            b = S["boot_all"][c] if t == "6 任务合并" else S[t]["boot"][c]
            y = i + (j - 1) * 0.24
            ax.plot([b["lo"], b["hi"]], [y, y], color=col, lw=1.4)
            ax.plot(b["point"], y, "o", color=col, ms=3.5, label=lab if i == 0 else None)
    ax.axvline(0, color="#555", lw=0.6, ls="--")
    ax.set_yticks(range(len(rows)), [TN.get(t, t) for t in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.axhline(len(rows) - 1.5, color="#bbb", lw=0.5)
    ax.set_xlabel("宏 F1 之差（测试访视配对 bootstrap 95% 区间）")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    save(fig, "A4_测试差值森林图")


def fig_mech():
    """协商机制：冲突比例；一致 / 冲突样本上各智能体的准确率。"""
    S = load("dev")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.6), gridspec_kw=dict(width_ratios=[1, 2.6]))
    cr = [S[t]["mechanism"]["conflict_rate"] for t in TASKS]
    axes[0].barh(range(6), cr, color=C["NEG"], alpha=0.85)
    axes[0].set_yticks(range(6), [TN[t] for t in TASKS])
    axes[0].set_ylim(5.5, -0.5)
    axes[0].set_xlabel("两个模态智能体冲突的比例")
    for i, v in enumerate(cr):
        axes[0].text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=7)
    keys = [("acc_agree_U", "一致时（共识）", C["light"]), ("acc_conf_mri", "冲突：MRI 智能体", C["mri"]),
            ("acc_conf_pro", "冲突：蛋白智能体", C["pro"]), ("acc_conf_U", "冲突：两者平均", C["U"]),
            ("acc_conf_Cpre", "冲突：调解智能体", C["Cpre"]), ("acc_conf_NEG", "冲突：协商结果", C["NEG"])]
    w = 0.14
    for j, (k, lab, col) in enumerate(keys):
        axes[1].bar(np.arange(6) + (j - 2.5) * w, [S[t]["mechanism"][k] for t in TASKS], w, color=col, label=lab)
    axes[1].set_xticks(range(6), [TN[t] for t in TASKS])
    axes[1].set_ylabel("准确率")
    axes[1].legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    axes[1].grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, "A5_协商机制")


def fig_missing():
    """缺模态：评估访视只给一种模态时的宏 F1（开发阶段）。"""
    S = load("dev")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.4), sharey=True)
    for ax, (title, ks) in zip(axes, (("只给 MRI", [("C_hm", "CAPPM 单模态头", C["C"]), ("Cpre_hm", "C+pre 单模态头", C["Cpre"]), ("U_mri", "MRI 智能体", C["mri"])]),
                                      ("只给蛋白", [("C_hp", "CAPPM 单模态头", C["C"]), ("Cpre_hp", "C+pre 单模态头", C["Cpre"]), ("U_pro", "蛋白智能体", C["pro"])]))):
        w = 0.26
        for j, (k, lab, col) in enumerate(ks):
            ax.bar(np.arange(6) + (j - 1) * w, [S[t]["mean"]["f1"][k] for t in TASKS], w, color=col, label=lab,
                   yerr=[S[t]["sd_f1"][k] for t in TASKS], error_kw=dict(lw=0.5, capsize=1))
        ax.set_xticks(range(6), [TN[t] for t in TASKS], fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("宏 F1（6 折 CV）")
    fig.tight_layout()
    save(fig, "A6_缺模态")


def _final_runs(t):
    return [json.loads(p.read_text()) for p in sorted((RES / "main" / t).glob("r0_s*.json"))]


def fig_curves():
    """最终测试训练过程：验证宏 F1 随 epoch 变化（5 个种子均值 ± 标准差），每任务一个面板。"""
    arms = [("C", "CAPPM", C["C"]), ("Cpre", "调解智能体（C+pre）", C["Cpre"]), ("U_mri", "MRI 智能体", C["mri"]), ("U_pro", "蛋白智能体", C["pro"])]
    fig, axes = plt.subplots(2, 6, figsize=(10.8, 3.6), sharex=True)
    for j, t in enumerate(TASKS):
        rs = _final_runs(t)
        for a, lab, col in arms:
            H = np.array([r["history"][a] for r in rs if "history" in r])
            if not len(H):
                continue
            ep = np.arange(1, H.shape[1] + 1)
            for i, (ax, k) in enumerate(((axes[0, j], 0), (axes[1, j], 1))):
                mu, sd = H[:, :, k].mean(0), H[:, :, k].std(0)
                ax.plot(ep, mu, color=col, lw=1, label=lab)
                ax.fill_between(ep, mu - sd, mu + sd, color=col, alpha=0.12, lw=0)
        axes[0, j].set_title(TN[t], fontsize=8.5)
        for ax in axes[:, j]:
            ax.grid(lw=0.3, alpha=0.5)
            ax.tick_params(labelsize=7)
    axes[0, 0].set_ylabel("训练损失\n（CAPPM / 调解为三项之和）", fontsize=7.5)
    axes[1, 0].set_ylabel("验证宏 F1")
    fig.supxlabel("epoch", fontsize=8.5, y=0.01)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "A8_训练过程")


def bsize(p):
    return 14 * (np.log10(p) - 4) ** 2


def fig_bubble():
    """工作量气泡图：横轴每任务每轮训练 GPU 秒（开发阶段实测，6 任务平均），纵轴 6 任务平均 CV 宏 F1（开发阶段，
    这样 LLM 知识智能体变体也在同一口径上），气泡面积 ∝ √参数量（LLM 变体含 9B 的知识智能体）。"""
    S = load("dev")
    E = json.loads((RES / "extra_summary.json").read_text()) if (RES / "extra_summary.json").exists() else {}
    secs = {a: np.mean([S[t]["cost"]["seconds"].get(a, 0) for t in TASKS]) for a in ("C", "Cnc", "Cat", "P", "U_mri", "U_pro", "Cpre")}
    par = {t: S[t]["cost"]["params"] for t in TASKS}
    pm = lambda k: np.mean([par[t][k] for t in TASKS])
    f1 = lambda a: np.mean([S[t]["mean"]["f1"][a] for t in TASKS])
    pts = [("Concat", secs["Cat"], pm("Cat"), f1("Cat"), C["Cat"]), ("CAPPM−conf", secs["Cnc"], pm("Cnc"), f1("Cnc"), C["Cnc"]),
           ("CAPPM", secs["C"], pm("C"), f1("C"), C["C"]), ("P 配对晚融合", secs["P"], pm("mri_agent") + pm("pro_agent"), f1("P"), C["P"]),
           ("U 平均", secs["U_mri"] + secs["U_pro"], pm("mri_agent") + pm("pro_agent"), f1("U"), C["U"]),
           ("C+pre 公平对照", secs["U_mri"] + secs["U_pro"] + secs["Cpre"], pm("Cpre"), f1("Cpre"), C["Cpre"]),
           ("AgreeMed（本文）", secs["U_mri"] + secs["U_pro"] + secs["Cpre"], pm("mri_agent") + pm("pro_agent") + pm("Cpre"), f1("NEG"), C["NEG"])]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    for name, x, p, y, col in pts:
        ax.scatter(x, y, s=bsize(p), color=col, alpha=0.85, edgecolor="#333", lw=0.5, zorder=3)
        ax.annotate(name, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=7.5)
    if "llm_meta" in E and "knowledge" in E:
        m = E["llm_meta"]
        x = secs["U_mri"] + secs["U_pro"] + secs["Cpre"] + m["seconds"] / 6
        y = np.mean([E["knowledge"][t]["NEG_K1"]["mean"] for t in TASKS])
        ax.scatter(x, y, s=bsize(9e9 + pm("mri_agent") + pm("pro_agent") + pm("Cpre")), color=C["LLM"], alpha=0.5, edgecolor="#333", lw=0.5, zorder=2)
        ax.annotate(f"AgreeMed + LLM 知识（9B，{m['total_prompt_tokens'] / 1e3:.0f}k token）", (x, y), xytext=(6, -10), textcoords="offset points", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("训练开销：每任务每轮的 GPU 秒（对数轴，RTX 4090，多进程并发实测）")
    ax.set_ylabel("6 任务平均宏 F1（6 折 CV）")
    ax.grid(lw=0.3, alpha=0.5)
    ax.text(0.02, 0.6, "气泡面积 ∝ (log10 参数量 − 4)²\n小 ≈ 3M，中 ≈ 6–9M，大 = 含 9B LLM", transform=ax.transAxes, ha="left", fontsize=7, color="#555")
    save(fig, "A9_工作量气泡图")


def fig_llm():
    """LLM 知识智能体：(a) 先验分布；(b) 各蛋白智能体变体的 CV 宏 F1。"""
    P = json.loads((RES / "llm" / "prior.json").read_text())["prior"]
    E = json.loads((RES / "extra_summary.json").read_text())["knowledge"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.6), gridspec_kw=dict(width_ratios=[1, 2.4]))
    for src, col in (("ADNI", C["pro"]), ("ANM", C["mri"])):
        s = [q["prior"] for q in P[src].values()]
        axes[0].hist(s, bins=np.linspace(0, 1, 21), color=col, alpha=0.6, label=f"{src}（{len(s)} 个特征）")
    axes[0].set_xlabel("LLM 给出的 AD 相关先验 s")
    axes[0].set_ylabel("特征数")
    axes[0].legend(frameon=False, fontsize=7)
    ks = [("K0", "无先验", C["light"]), ("K1", "K1 软门控", C["LLM"]), ("K2", "K2 先验选一半", "#e6cf7a"),
          ("D2", "D2 ANOVA 选一半", C["Cpre"]), ("R2", "R2 随机选一半", C["C"])]
    w = 0.16
    for j, (k, lab, col) in enumerate(ks):
        axes[1].bar(np.arange(6) + (j - 2) * w, [E[t][k]["mean"] for t in TASKS], w, color=col, label=lab)
    axes[1].set_xticks(range(6), [TN[t] for t in TASKS], fontsize=7.5)
    axes[1].set_ylabel("蛋白智能体宏 F1（6 折 CV）")
    axes[1].legend(frameon=False, fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    axes[1].grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, "A10_LLM知识智能体")


def fig_cases():
    """案例：ADNI 测试折（种子 0）上两个模态智能体冲突的样本，展示提案、共识、调解与最终结果。
    选法固定：冲突样本里按“协商改对 U / 协商与 U 都对 / 协商改错 U / 都错”各取第一个（按访视顺序）。"""
    r = [x for x in _final_runs("ADNI") if x["seed"] == 0][0]
    y = np.asarray(r["y"])
    p = {k: np.asarray(v) for k, v in r["probs"].items()}
    U = (p["U_mri"] + p["U_pro"]) / 2
    neg, conflict = AM.negotiate(p["U_mri"], p["U_pro"], p["Cpre"])
    cons = AM.uw(p["U_mri"], p["U_pro"])
    kinds = [("协商纠正", lambda i: neg[i].argmax() == y[i] and U[i].argmax() != y[i]),
             ("都对", lambda i: neg[i].argmax() == y[i] and U[i].argmax() == y[i]),
             ("协商改错", lambda i: neg[i].argmax() != y[i] and U[i].argmax() == y[i]),
             ("都错", lambda i: neg[i].argmax() != y[i] and U[i].argmax() != y[i])]
    picks = []
    for name, cond in kinds:
        idx = [i for i in np.flatnonzero(conflict) if cond(i)]
        if idx:
            picks.append((name, idx[0]))
    cls = ["CN", "MCI", "AD"]
    fig, axes = plt.subplots(1, len(picks), figsize=(2.6 * len(picks), 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    rows = [("MRI 智能体", p["U_mri"], C["mri"]), ("蛋白智能体", p["U_pro"], C["pro"]), ("共识", cons, C["U"]),
            ("调解智能体", p["Cpre"], C["Cpre"]), ("协商结果", neg, C["NEG"])]
    for ax, (name, i) in zip(axes, picks):
        w = 0.16
        for j, (lab, q, col) in enumerate(rows):
            ax.bar(np.arange(3) + (j - 2) * w, q[i], w, color=col, label=lab)
        ax.set_xticks(range(3), cls)
        ax.set_title(f"{name}（真实：{cls[y[i]]}）", fontsize=8.5)
        ax.axvspan(y[i] - 0.45, y[i] + 0.45, color="#f3f3f3", zorder=-1)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("类别概率")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "A11_协商案例")
    n = int(conflict.sum())
    print("ADNI s0 冲突样本", n, {k: sum(c(i) for i in np.flatnonzero(conflict)) for k, c in kinds})


def fig_dose():
    """剂量–效应：未配对数据比例 vs 宏 F1。"""
    E = json.loads((RES / "extra_summary.json").read_text())["dose"]
    fig, axes = plt.subplots(1, 6, figsize=(10.5, 2.2), sharex=True)
    for ax, t in zip(axes, TASKS):
        if t not in E:
            continue
        for k, lab, col in (("U", "平均融合", C["U"]), ("mri", "MRI 智能体", C["mri"]), ("pro", "蛋白智能体", C["pro"])):
            fr = [q["frac"] for q in E[t][k]]
            mu = np.array([q["mean"] for q in E[t][k]])
            sd = np.array([q["sd"] for q in E[t][k]])
            ax.plot(fr, mu, "-o", color=col, ms=3, lw=1.2, label=lab)
            ax.fill_between(fr, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
        ax.set_title(TN[t], fontsize=8.5)
        ax.set_xticks([0, 25, 50, 100])
        ax.grid(lw=0.3, alpha=0.5)
    axes[0].set_ylabel("宏 F1（6 折 CV）")
    fig.supxlabel("加入的未配对访视比例（%）", fontsize=8.5, y=0.02)
    axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "A7_剂量效应")


# ---------------- 20261212 补充：雷达图、配对点图、混淆矩阵、胜率热图、不确定度 ----------------
DIAG = ["ANM", "ANM_early", "ADNI", "ADNI_early"]  # 三分类诊断任务（MMSE 任务是 4–5 档，不并入混淆矩阵）

import matplotlib.colorbar  # noqa: E402
matplotlib.colorbar.Colorbar.n_rasterize = 10**9  # 色条不栅格化（保持纯矢量）


def vheat(ax, M, **kw):
    """代替 imshow：每格一个矢量色块，行列朝向与 imshow 一致。"""
    M = np.asarray(M, float)
    q = ax.pcolormesh(np.arange(M.shape[1] + 1) - 0.5, np.arange(M.shape[0] + 1) - 0.5, np.ma.masked_invalid(M),
                      shading="flat", edgecolors="face", linewidth=0.2, **kw)
    ax.set_xlim(-0.5, M.shape[1] - 0.5)
    ax.set_ylim(M.shape[0] - 0.5, -0.5)
    ax.set_aspect("equal")
    return q


def _radar_axes(ax, labels, rmax=1.0, ticks=(0.2, 0.4, 0.6, 0.8)):
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(ang, labels, fontsize=7.5)
    ax.set_ylim(0, rmax)
    ax.set_yticks(ticks, [f"{t:.1f}" for t in ticks], fontsize=6, color="#777")
    ax.set_rlabel_position(90 / len(labels))
    ax.grid(lw=0.4, color="#ccc")
    ax.spines["polar"].set_color("#bbb")
    return np.r_[ang, ang[:1]]


def fig_radar():
    """雷达图：(a) 6 个任务的测试宏 F1；(b) 6 任务平均的多维画像（测试折）。"""
    S = load("final")
    fig = plt.figure(figsize=(8.6, 3.9))
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    ang = _radar_axes(ax1, [TN[t] for t in TASKS], rmax=0.9, ticks=(0.2, 0.4, 0.6, 0.8))
    for a, lab, ls in (("C", "CAPPM", "--"), ("Cpre", "C+pre 公平对照", "-"), ("U", "U 平均", ":"), ("NEG", "AgreeMed（本文）", "-")):
        v = [S[t]["mean"]["f1"][a] for t in TASKS]
        ax1.plot(ang, v + v[:1], ls, color=C[a], lw=1.6 if a == "NEG" else 1.1, label=lab)
        ax1.fill(ang, v + v[:1], color=C[a], alpha=0.12 if a in ("NEG", "C") else 0.04)
    ax1.set_title("(a) 各任务测试宏 F1", fontsize=8.5, pad=14)
    ax1.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)

    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    dims = ["宏 F1", "准确率", "宏 AUROC", "只给 MRI\n宏 F1", "只给蛋白\n宏 F1", "种子稳定性\n1 − σ"]
    ang = _radar_axes(ax2, dims, rmax=1.0)
    prof = {"C": ("C", "C_hm", "C_hp"), "Cpre": ("Cpre", "Cpre_hm", "Cpre_hp"), "NEG": ("NEG", "U_mri", "U_pro")}
    names = {"C": "CAPPM", "Cpre": "C+pre 公平对照", "NEG": "AgreeMed（本文）"}
    for a, (k, km, kp) in prof.items():
        m = lambda met, key: np.mean([S[t]["mean"][met][key] for t in TASKS])
        v = [m("f1", k), m("acc", k), m("auroc", k), m("f1", km), m("f1", kp), 1 - np.mean([S[t]["sd_f1"][k] for t in TASKS])]
        ax2.plot(ang, v + v[:1], "--" if a == "C" else "-", color=C[a], lw=1.6 if a == "NEG" else 1.1, label=names[a], marker="o", ms=2.5)
        ax2.fill(ang, v + v[:1], color=C[a], alpha=0.12 if a in ("NEG", "C") else 0.04)
    ax2.set_title("(b) 6 任务平均的多维画像", fontsize=8.5, pad=14)
    ax2.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.tight_layout()
    save(fig, "A12_雷达图")


def fig_seeds():
    """测试折逐种子宏 F1：同一种子的三种方法用灰线相连（配对），横线为均值。"""
    S = load("final")
    arms = [("C", "CAPPM"), ("Cpre", "C+pre"), ("NEG", "本文")]
    fig, axes = plt.subplots(1, 6, figsize=(10.5, 2.6), sharey=True)
    for ax, t in zip(axes, TASKS):
        V = np.array([S[t]["per_seed_f1"][a] for a, _ in arms])  # 方法 × 种子
        for j in range(V.shape[1]):
            ax.plot(range(3), V[:, j], color="#c9ccd1", lw=0.7, zorder=1)
        for i, (a, _) in enumerate(arms):
            ax.scatter(np.full(V.shape[1], i), V[i], s=14, color=C[a], edgecolor="white", lw=0.4, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [V[i].mean()] * 2, color=C[a], lw=2, zorder=2)
        up = int((V[2] > V[0]).sum())
        ax.set_title(f"{TN[t]}\n本文 > CAPPM：{up}/5 个种子", fontsize=7.5)
        ax.set_xticks(range(3), [n for _, n in arms], fontsize=7.5)
        ax.set_xlim(-0.5, 2.5)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("测试宏 F1（每点一个种子）")
    fig.tight_layout()
    save(fig, "A13_逐种子配对")


def fig_confusion():
    """测试折混淆矩阵（4 个三分类诊断任务 × 5 种子合并，按真实类别行归一化）。"""
    from matplotlib.colors import LinearSegmentedColormap
    arms = [("C", "CAPPM"), ("Cpre", "C+pre 公平对照"), ("NEG", "AgreeMed（本文）")]
    M = {a: np.zeros((3, 3)) for a, _ in arms}
    for t in DIAG:
        for r in _final_runs(t):
            y = np.asarray(r["y"])
            p, _ = AM.arms(r["probs"])
            for a, _ in arms:
                np.add.at(M[a], (y, p[a].argmax(1)), 1)
    cls = ["CN", "MCI", "AD"]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.7))
    for ax, (a, lab) in zip(axes, arms):
        R = M[a] / M[a].sum(1, keepdims=True)
        cmap = LinearSegmentedColormap.from_list(a, ["#ffffff", C[a]])
        vheat(ax, R, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{R[i, j]:.2f}\n({int(M[a][i, j])})", ha="center", va="center", fontsize=7,
                        color="white" if R[i, j] > 0.55 else "#222")
        rec = np.diag(R)
        ax.set_title(f"{lab}\n各类召回 {' / '.join(f'{v:.2f}' for v in rec)}", fontsize=8)
        ax.set_xticks(range(3), cls)
        ax.set_yticks(range(3), cls)
        ax.set_xlabel("预测类别", fontsize=7.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("真实类别", fontsize=7.5)
    fig.tight_layout()
    save(fig, "A14_混淆矩阵")
    print({a: np.round(np.diag(M[a] / M[a].sum(1, keepdims=True)), 3).tolist() for a, _ in arms})


def fig_winrate():
    """开发阶段两两胜率热图：格子 (i, j) = 108 次运行（6 任务 × 6 轮 × 3 种子）中方法 i 宏 F1 高于方法 j 的比例（平局记 0.5）。"""
    arms = [("Cat", "Concat"), ("Cnc", "CAPPM−conf"), ("C", "CAPPM"), ("P", "P 晚融合"), ("Cpre", "C+pre"),
            ("U", "U 平均"), ("UW", "U-uw"), ("All3", "All3"), ("NEG", "AgreeMed（本文）")]
    F = []
    for t in TASKS:
        for p_ in sorted((RES / "main" / t).glob("r*_s*.json")):
            r = json.loads(p_.read_text())
            if r["round"] == 0:
                continue
            p, _ = AM.arms(r["probs"])
            y = np.asarray(r["y"])
            F.append([AM.f1(y, p[a]) for a, _ in arms])
    F = np.array(F)
    n = len(arms)
    W = np.array([[np.mean((F[:, i] > F[:, j]) + 0.5 * (F[:, i] == F[:, j])) if i != j else np.nan for j in range(n)] for i in range(n)])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("rb", [C["Cpre"], "#ffffff", C["NEG"]])
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    im = vheat(ax, W, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(W[i, j] - 0.5) > 0.32 else "#222")
    ax.set_xticks(range(n), [l for _, l in arms], rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(range(n), [l for _, l in arms], fontsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("对手（列）")
    ax.set_ylabel("方法（行）")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("行方法胜出的比例", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    save(fig, "A15_胜率热图")
    print("runs", len(F), "NEG 平均胜率", round(np.nanmean(W[-1]), 3))


def fig_uncert():
    """不确定度是否可信：开发阶段评估折合并。(a) 按 u 五分位分箱的准确率；(b) 答对 / 答错样本的 u 分布（小提琴图）。"""
    U = {"U_mri": ([], []), "U_pro": ([], []), "Cpre": ([], [])}
    for t in TASKS:
        for p_ in sorted((RES / "main" / t).glob("r*_s*.json")):
            r = json.loads(p_.read_text())
            if r["round"] == 0:
                continue
            y = np.asarray(r["y"])
            for k in U:
                q = np.asarray(r["probs"][k])
                U[k][0].append(AM.unc(q))
                U[k][1].append(q.argmax(1) == y)
    lab = {"U_mri": ("MRI 智能体", C["mri"]), "U_pro": ("蛋白智能体", C["pro"]), "Cpre": ("调解智能体", C["Cpre"])}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1.4]))
    stats = {}
    for k, (u, ok) in U.items():
        u, ok = np.concatenate(u), np.concatenate(ok)
        edges = np.quantile(u, np.linspace(0, 1, 6))
        b = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, 4)
        xs = [u[b == i].mean() for i in range(5)]
        ys = [ok[b == i].mean() for i in range(5)]
        axes[0].plot(xs, ys, "-o", color=lab[k][1], ms=3.5, lw=1.3, label=lab[k][0])
        stats[k] = (u, ok)
    axes[0].set_xlabel("不确定度 u（归一化熵，五分位分箱的均值）")
    axes[0].set_ylabel("该箱内准确率")
    axes[0].grid(lw=0.3, alpha=0.5)
    axes[0].legend(frameon=False, fontsize=7)
    pos, data, cols = [], [], []
    for i, k in enumerate(U):
        u, ok = stats[k]
        for j, (sel, dx) in enumerate(((ok, -0.18), (~ok, 0.18))):
            pos.append(i + dx)
            data.append(u[sel])
            cols.append((lab[k][1], 0.85 if j == 0 else 0.3))
    vp = axes[1].violinplot(data, positions=pos, widths=0.32, showmedians=True, showextrema=False)
    for body, (c, al) in zip(vp["bodies"], cols):
        body.set_facecolor(c)
        body.set_edgecolor(c)
        body.set_alpha(al)
    vp["cmedians"].set_color("#333")
    vp["cmedians"].set_linewidth(0.8)
    axes[1].set_xticks(range(3), [f"{lab[k][0]}\n左：答对  右：答错" for k in U], fontsize=7.5)
    axes[1].set_ylabel("不确定度 u")
    axes[1].grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, "A16_不确定度")
    print({k: (round(float(np.median(u[ok])), 3), round(float(np.median(u[~ok])), 3), int(len(u))) for k, (u, ok) in stats.items()})


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in dir() if n.startswith("fig_")]
    for n in names:
        globals()[n]()
