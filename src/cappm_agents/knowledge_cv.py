"""第 3 阶段：LLM 蛋白知识智能体。只重训蛋白智能体（K1 软门控、K2 先验选特征、D2 ANOVA 选特征、R2 随机选特征），
其余（MRI 智能体、调解智能体）沿用 main_cv.py 同轮同种子的结果。协议见作业 README「方向 A 主实验协议」第 3 阶段。

输出 results/cappm/<out>/<task>/r<r>_s<seed>.json：probs = K0（无先验）、K1、K2、D2、R2（评估折配对访视上的蛋白智能体概率）
用法（服务器）：~/.venv/bin/python src/cappm_agents/knowledge_cv.py --task ADNI --raw-root data/raw/data [--rounds 0 --seeds 0 1 2 3 4]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import f_classif

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_cv as G  # noqa: E402
from gate_cv import NeuralNetwork, TrainPreprocessor, cappm_train, metrics, predict, train_agent  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(G.OPTS))
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="knowledge")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr, _ = G.HP["ANM" if args.task.startswith("ANM") else "ADNI"]
    standardize = args.task.startswith("ADNI")
    paired, ppu, mru, info = G.build(args.task, args.raw_root)
    k = info["classes"]
    pri = json.loads((G.ROOT / "results/cappm/llm/prior.json").read_text())["prior"]["ANM" if args.task.startswith("ANM") else "ADNI"]
    feats = list(paired["x"].columns)
    s_all = np.array([pri[f]["prior"] for f in feats])
    out = G.ROOT / "results" / "cappm" / args.out / args.task
    out.mkdir(parents=True, exist_ok=True)
    for r in args.rounds:
        inner = 1 if r == 0 else r % 6 + 1
        tr = np.isin(paired["fold"], [f for f in range(1, 7) if f not in (r, inner)])
        va, ev = paired["fold"] == inner, paired["fold"] == r
        pu = ~np.isin(ppu["fold"], [0, r, inner])
        for seed in args.seeds:
            fpath = out / f"r{r}_s{seed}.json"
            if fpath.exists():
                continue
            Xall = pd.concat([paired["x"][tr], ppu["x"][pu]])
            prepU = TrainPreprocessor(standardize=standardize).fit(Xall)
            keep = np.asarray(prepU.state["keep"], bool)
            s = s_all[keep]
            XUtr, XUv, XUe = prepU.transform(Xall), prepU.transform(paired["x"][va]), prepU.transform(paired["x"][ev])
            yU = np.concatenate([paired["y"][tr], ppu["y"][pu]])
            half = int(np.ceil(len(s) / 2))
            sel = {"K2": np.argsort(-s, kind="stable")[:half],
                   "D2": np.argsort(-np.nan_to_num(f_classif(XUtr, yU)[0]), kind="stable")[:half],
                   "R2": np.random.default_rng(seed).permutation(len(s))[:half]}
            probs = {}
            cappm_train.setup_seed(seed)  # K0：同一随机流程、不用先验（K1 的直接对照）
            net = train_agent(NeuralNetwork(XUtr.shape[1], num_classes=k), XUtr, yU, XUv, paired["y"][va], lr, device)
            probs["K0"] = predict(net, (XUe,), device)
            g = (0.5 + 0.5 * s).astype(np.float32)
            cappm_train.setup_seed(seed)
            net = train_agent(NeuralNetwork(XUtr.shape[1], num_classes=k), XUtr * g, yU, XUv * g, paired["y"][va], lr, device)
            probs["K1"] = predict(net, (XUe * g,), device)
            for name, idx in sel.items():
                cappm_train.setup_seed(seed)
                net = train_agent(NeuralNetwork(len(idx), num_classes=k), XUtr[:, idx], yU, XUv[:, idx], paired["y"][va], lr, device)
                probs[name] = predict(net, (XUe[:, idx],), device)
            ye = paired["y"][ev]
            res = dict(task=args.task, round=r, seed=seed, y=ye.tolist(), n_features=int(len(s)), half=half,
                       overlap_K2_D2=len(set(sel["K2"]) & set(sel["D2"])) / half,
                       metrics={a: metrics(ye, v, k) for a, v in probs.items()},
                       probs={a: np.round(v, 5).tolist() for a, v in probs.items()})
            fpath.write_text(json.dumps(res))
            print(f"r{r} s{seed} " + " ".join(f"{a}={v['f1']:.3f}" for a, v in res["metrics"].items()), flush=True)


if __name__ == "__main__":
    main()
