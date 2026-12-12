"""描述性分析：未配对数据用多少，模态智能体就提升多少（剂量–效应）。
对每轮每种子，按被试随机抽取未配对访视的 25%、50%（抽样种子 = 训练种子），重训两个模态智能体，
在评估折配对访视上记录 MRI / 蛋白智能体与平均融合的概率。0% 和 100% 即主实验的 P、U。
输出 results/cappm/<out>/<task>/r<r>_s<seed>.json
用法（服务器）：~/.venv/bin/python src/cappm_agents/dose_cv.py --task ADNI --raw-root data/raw/data
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_cv as G  # noqa: E402
from gate_cv import NeuralNetwork, TrainPreprocessor, cappm_train, metrics, new_AttentionMultiScaleCNN, predict, train_agent  # noqa: E402

FRACS = (0.25, 0.5)


def subj_subset(ids, frac, rng):
    """按被试抽样：同一被试的访视要么全进要么全不进。"""
    subj = pd.Series(ids).str.split("_").str[0].to_numpy()
    u = np.unique(subj)
    keep = set(rng.permutation(u)[:int(round(frac * len(u)))])
    return np.array([s in keep for s in subj])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(G.OPTS))
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="dose")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr, _ = G.HP["ANM" if args.task.startswith("ANM") else "ADNI"]
    standardize = args.task.startswith("ADNI")
    paired, ppu, mru, info = G.build(args.task, args.raw_root)
    k = info["classes"]
    out = G.ROOT / "results" / "cappm" / args.out / args.task
    out.mkdir(parents=True, exist_ok=True)
    for r in args.rounds:
        inner = r % 6 + 1
        tr = np.isin(paired["fold"], [f for f in range(1, 7) if f not in (r, inner)])
        va, ev = paired["fold"] == inner, paired["fold"] == r
        mu0, pu0 = ~np.isin(mru["fold"], [0, r, inner]), ~np.isin(ppu["fold"], [0, r, inner])
        for seed in args.seeds:
            fpath = out / f"r{r}_s{seed}.json"
            if fpath.exists():
                continue
            ye, probs, ns = paired["y"][ev], {}, {}
            for frac in FRACS:
                rng = np.random.default_rng(1000 + seed)
                mu = mu0 & subj_subset(mru["ids"], frac, rng)
                pu = pu0 & subj_subset(ppu["ids"], frac, rng)
                Xall = pd.concat([paired["x"][tr], ppu["x"][pu]])
                prepU = TrainPreprocessor(standardize=standardize).fit(Xall)
                cappm_train.setup_seed(seed)
                mri = train_agent(new_AttentionMultiScaleCNN(num_classes=k), np.concatenate([paired["img"][tr], mru["img"][mu]]),
                                  np.concatenate([paired["y"][tr], mru["y"][mu]]), paired["img"][va], paired["y"][va], lr, device)
                pro = train_agent(NeuralNetwork(prepU.transform(Xall).shape[1], num_classes=k), prepU.transform(Xall),
                                  np.concatenate([paired["y"][tr], ppu["y"][pu]]), prepU.transform(paired["x"][va]), paired["y"][va], lr, device)
                pm, pp = predict(mri, (paired["img"][ev],), device), predict(pro, (prepU.transform(paired["x"][ev]),), device)
                f = f"{int(frac * 100)}"
                probs.update({f"mri_{f}": pm, f"pro_{f}": pp, f"U_{f}": (pm + pp) / 2})
                ns[f] = dict(mri_unpaired=int(mu.sum()), pro_unpaired=int(pu.sum()))
            res = dict(task=args.task, round=r, seed=seed, y=ye.tolist(), n_unpaired=ns,
                       metrics={a: metrics(ye, v, k) for a, v in probs.items()}, probs={a: np.round(v, 5).tolist() for a, v in probs.items()})
            fpath.write_text(json.dumps(res))
            print(f"r{r} s{seed} " + " ".join(f"{a}={v['f1']:.3f}" for a, v in res["metrics"].items()), flush=True)


if __name__ == "__main__":
    main()
