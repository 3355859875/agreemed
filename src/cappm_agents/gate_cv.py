"""方向 A 第 1 步：C / P / U 三组对照的 6 折轮换交叉验证。协议见作业 README「方向 A 可行性实验协议」。

C：CAPPM 原样（直接调用其 models.AVClassifier 和 train.train_epoch，官方超参）；只用配对访视。
P：两个模态智能体（CAPPM 的 MRI 编码器 new_AttentionMultiScaleCNN、蛋白 MLP NeuralNetwork，各自分类），概率平均；只用配对访视。
U：同 P，但每个智能体再加上自己那一模态的未配对访视（评估折、内部验证折、测试折被试的除外；标签冲突访视除外）。
测试折（CAPPM 第 0 折）全程不读。每轮评估折 r ∈ 1..6，内部验证折 = r 之后的下一个非测试折，其余 4 折训练。

输出 results/cappm/gate/<task>/r<r>_s<seed>.json（评估折上的逐题概率与指标）。支持续跑。
用法（服务器）：~/.venv/bin/python src/cappm_agents/gate_cv.py --task ANM --raw-root data/raw/data [--rounds 1 --seeds 0]
"""
import argparse
import copy
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

CODE = Path(os.environ.get("CAPPM_CODE", Path(os.environ.get("CAPPM_ROOT", Path(__file__).resolve().parents[2])) / "code/cappm"))
ROOT = Path(os.environ.get("CAPPM_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(CODE / "cappm"))
from data_utils import TrainPreprocessor  # noqa: E402
from models import AVClassifier  # noqa: E402
from MRImodels import new_AttentionMultiScaleCNN  # noqa: E402
from Plasmamodels import NeuralNetwork  # noqa: E402
import train as cappm_train  # noqa: E402

OPTS = {"ANM": {}, "ANM_early": {}, "ANM_MMSE": {"merge_lowest_mmse": True},
        "ADNI": {}, "ADNI_early": {"resize_mri": True}, "ADNI_MMSE": {"adni_mmse_valid_only": True}}
HP = {"ANM": (1e-4, 0.95), "ADNI": (1e-3, 1.1)}  # CAPPM README 的官方命令：学习率、gamma
EPOCHS, BS = 50, 16


def mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def folds_of(frame, seed, P):
    """与 CAPPM split_subjects 完全相同的分配，但返回 0..6 的折号（0 测试、1 验证、2–6 训练）。"""
    subjects = P.subject_ids(frame["ID_Visit"])
    groups = []
    for subject, group in frame.assign(_subject=subjects).groupby("_subject", sort=True):
        counts = group["label"].value_counts()
        groups.append((subject, int(max(counts[counts == counts.max()].index)), len(group)))
    rng = np.random.default_rng(seed)
    totals = np.zeros(7, dtype=int)
    assign = {}
    for label in sorted({g[1] for g in groups}):
        cand = [g for g in groups if g[1] == label]
        rng.shuffle(cand)
        cand.sort(key=lambda g: g[2], reverse=True)
        per = np.zeros(7, dtype=int)
        for subject, _, size in cand:
            ch = np.flatnonzero(per == per.min())
            f = int(ch[np.argmin(totals[ch])])
            assign[subject] = f
            per[f] += size
            totals[f] += size
    return assign


def resize72(a):
    """与 CAPPM load_task 的 --resize-mri 相同的双线性缩放到 (3,72,72)。"""
    a = np.asarray(a, dtype=np.float32)
    if a.shape == (3, 72, 72):
        return a
    h, w = a.shape[1:]
    yy = np.clip((np.arange(72) + 0.5) * h / 72 - 0.5, 0, h - 1)
    xx = np.clip((np.arange(72) + 0.5) * w / 72 - 0.5, 0, w - 1)
    y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (yy - y0)[None, :, None], (xx - x0)[None, None, :]
    return ((1 - wy) * (1 - wx) * a[:, y0[:, None], x0[None, :]] + (1 - wy) * wx * a[:, y0[:, None], x1[None, :]]
            + wy * (1 - wx) * a[:, y1[:, None], x0[None, :]] + wy * wx * a[:, y1[:, None], x1[None, :]]).astype(np.float32)


def build(task, raw_root):
    """返回配对表（含折号）和两种模态的未配对访视（含被试折号，新被试记 -1）。"""
    P = mod(CODE / f"processing/{'ANM' if task.startswith('ANM') else 'ADNI'}/prepare_tasks.py", "prep")
    frame, features, _ = P.load_task(task, raw_root, duplicate_policy="first", **OPTS[task])
    assign = folds_of(frame, 42, P)
    idx = P.split_subjects(frame, 42)  # 核对：与 CAPPM 自己的划分一致
    fold = P.subject_ids(frame["ID_Visit"]).map(assign).to_numpy()
    assert set(np.flatnonzero(fold == 0)) == set(idx["test"]) and set(np.flatnonzero(fold == 1)) == set(idx["val"])
    directory, csv_name, pkl_name, classes = P.TASKS[task]
    src = raw_root / directory
    pp = pd.read_csv(src / csv_name, low_memory=False)
    mri = pd.read_pickle(src / pkl_name)
    if task.startswith("ANM"):
        month = pd.to_numeric(pp["Month"], errors="coerce")
        pp = pp.loc[month.notna()].reset_index(drop=True)
        month = month.dropna().astype(int).reset_index(drop=True)
        ids = pp["Unnamed: 0"].astype(str).str.split("_").str[0] + "_m" + month.astype(str).str.zfill(2)
        lab = pp["MMSE_label"] if task.endswith("MMSE") else pp["Diagnosis"].map(P.LABELS)
        month_ok = month.isin([0, 12]).to_numpy() if task == "ANM" else np.ones(len(pp), bool)
    else:
        ids = pp["RID"].astype(str) + "_" + pp["Visit_Code"].astype(str)
        lab = pp["MMSE_label"] if task.endswith("MMSE") else pp["label"].map(P.LABELS)
        month_ok = np.ones(len(pp), bool)
    if "ID_Visit" not in mri:
        rid = mri["RID"].astype(str).str.split("_").str[-1].str.lstrip("0").replace("", "0")
        mri = mri.assign(ID_Visit=rid + "_" + mri["Visit"].astype(str))
    ycol = "MMSE_label" if task.endswith("MMSE") else "label"

    def fix(y):
        y = pd.to_numeric(y, errors="coerce")
        if task == "ANM_MMSE":
            y = y.clip(upper=4)
        return y.where(y.isin(range(classes)))

    x = pp[features].mask(pp[features].eq(".")).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    ppd = pd.DataFrame({"ID_Visit": ids.to_numpy(), "y": fix(lab).to_numpy(), "month_ok": month_ok})
    ppd = pd.concat([ppd, x.reset_index(drop=True)], axis=1).drop_duplicates("ID_Visit").reset_index(drop=True)
    mrd = pd.DataFrame({"ID_Visit": mri["ID_Visit"].astype(str).to_numpy(), "y": fix(mri[ycol]).to_numpy(),
                        "img": list(mri["img_array"])}).drop_duplicates("ID_Visit").reset_index(drop=True)  # 与 first 策略一致
    pp_ok_ids = set(ppd.loc[ppd.month_ok, "ID_Visit"])
    # 未配对：蛋白访视没有 MRI 访视的，或因月份筛选没进 CAPPM 的；MRI 访视没有（合格）蛋白访视的。标签冲突访视（两边都有却不在配对表里）除外。
    conflict = (pp_ok_ids & set(mrd["ID_Visit"])) - set(frame["ID_Visit"])
    pp_un = ppd[~ppd.ID_Visit.isin(frame["ID_Visit"]) & ~ppd.ID_Visit.isin(conflict) & ppd.y.notna()].reset_index(drop=True)
    mr_un = mrd[~mrd.ID_Visit.isin(frame["ID_Visit"]) & ~mrd.ID_Visit.isin(conflict) & mrd.y.notna()].reset_index(drop=True)
    mr_un = mr_un.assign(img=[resize72(a) for a in mr_un["img"]])
    good = np.array([a.shape == (3, 72, 72) and np.isfinite(a).all() for a in mr_un["img"]], dtype=bool)
    mr_un = mr_un[good].reset_index(drop=True)
    for d in (pp_un, mr_un):
        d["fold"] = P.subject_ids(d["ID_Visit"]).map(assign).fillna(-1).astype(int).to_numpy()
    paired = dict(x=frame[features], img=np.stack([np.asarray(a, np.float32) for a in frame["img_array"]]),
                  y=frame["label"].to_numpy(int), fold=fold, ids=frame["ID_Visit"].tolist())
    info = dict(n_paired=len(frame), n_conflict=len(conflict), n_pp_unpaired=len(pp_un), n_mri_unpaired=len(mr_un),
                n_mri_bad=int((~good).sum()), classes=classes)
    return paired, dict(x=pp_un[features], y=pp_un.y.to_numpy(int), fold=pp_un.fold.to_numpy(), ids=pp_un.ID_Visit.tolist()), \
        dict(img=np.stack(list(mr_un["img"])) if len(mr_un) else np.zeros((0, 3, 72, 72), np.float32),
             y=mr_un.y.to_numpy(int), fold=mr_un.fold.to_numpy(), ids=mr_un.ID_Visit.tolist()), info


def loader(*arrays, shuffle):
    """训练时（shuffle=True）若最后一批恰好只有 1 个样本就丢掉：CAPPM 的蛋白 MLP 有 BatchNorm，单样本批会报错
    （20261211 ANM 第 1 轮训练集 ≡ 1 mod 16 时触发；其他情况行为不变）。"""
    ds = torch.utils.data.TensorDataset(*[torch.as_tensor(a) for a in arrays])
    drop = shuffle and len(ds) % BS == 1
    return torch.utils.data.DataLoader(ds, batch_size=BS, shuffle=shuffle, num_workers=0, drop_last=drop)


def macro_f1(y, p):
    return f1_score(y, p.argmax(1), average="macro")


def predict(fn, arrays, device):
    out = []
    with torch.no_grad():
        for b in loader(*arrays, shuffle=False):
            out.append(torch.softmax(fn(*[t.to(device) for t in b]), 1).cpu().numpy())
    return np.concatenate(out)


def train_agent(net, X, y, Xv, yv, lr, device, hist=None):
    """单模态智能体：类别加权交叉熵，Adam，按内部验证折宏 F1 选 epoch。hist 给了列表时逐 epoch 记录（训练损失, 验证宏 F1），不影响训练。"""
    net = net.to(device)
    w = compute_class_weight("balanced", classes=np.unique(y), y=y)
    wt = torch.ones(net_classes(net), device=device)
    wt[np.unique(y)] = torch.tensor(w, dtype=torch.float, device=device)
    crit = nn.CrossEntropyLoss(wt)
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    best, best_state = -1, None
    for _ in range(EPOCHS):
        net.train()
        tot, nb = 0.0, 0
        for xb, yb in loader(X, y, shuffle=True):
            if len(yb) < 2:  # BatchNorm 不能吃单样本批
                continue
            opt.zero_grad()
            loss = crit(net(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        net.eval()
        f = macro_f1(yv, predict(net, (Xv,), device))
        if hist is not None:
            hist.append((round(tot / max(nb, 1), 4), round(float(f), 4)))
        if f > best:
            best, best_state = f, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    net.eval()
    return net


def net_classes(net):
    return net.fc.out_features if hasattr(net, "fc") else net.fc4.out_features


def train_cappm(task, n_in, Xtr, Itr, ytr, Xv, Iv, yv, lr, gamma, device):
    args = argparse.Namespace(dataset=task, ckpt_path="CAPPM_subject_split", use_healnet=True, use_conflict=True,
                              gamma=gamma, n_classes=int(ytr.max()) + 1)
    model = torch.nn.DataParallel(AVClassifier(args, n_in).to(device), device_ids=[0]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-08)
    sch = torch.optim.lr_scheduler.StepLR(opt, 30, 0.1)  # 官方 constant 调度下不调用 step
    cw = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    cw = torch.tensor(cw, dtype=torch.float).to(device)
    dl = loader(Itr, Xtr, ytr, shuffle=True)
    best, best_state = -1, None
    for ep in range(EPOCHS):
        cappm_train.train_epoch(args, ep, model, device, dl, opt, sch, cw, None)
        model.eval()
        p = predict(lambda i, x: model(i, x)[0], (Iv, Xv), device)
        f = macro_f1(yv, p)
        if f > best:
            best, best_state = f, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model


def metrics(y, p, k):
    m = dict(f1=float(macro_f1(y, p)), acc=float(accuracy_score(y, p.argmax(1))))
    try:
        m["auroc"] = float(roc_auc_score(np.eye(k)[y], p, average="macro", multi_class="ovr"))
    except ValueError:
        m["auroc"] = float("nan")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(OPTS))
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="gate")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr, gamma = HP["ANM" if args.task.startswith("ANM") else "ADNI"]
    standardize = args.task.startswith("ADNI")  # 与 CAPPM 的 ADNI / ANM 数据类一致
    paired, ppu, mru, info = build(args.task, args.raw_root)
    k = info["classes"]
    out = ROOT / "results" / "cappm" / args.out / args.task
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_info.json").write_text(json.dumps(info, indent=1))
    print(args.task, info, flush=True)
    for r in args.rounds:
        inner = r % 6 + 1
        tr = np.isin(paired["fold"], [f for f in range(1, 7) if f not in (r, inner)])
        va, ev = paired["fold"] == inner, paired["fold"] == r
        ok_un = lambda f: ~np.isin(f, [0, r, inner])  # 新被试（-1）和其余训练折被试的未配对访视可用
        for seed in args.seeds:
            fpath = out / f"r{r}_s{seed}.json"
            if fpath.exists():
                continue
            t0 = time.time()
            res = dict(task=args.task, round=r, inner_val=inner, seed=seed, ids=[paired["ids"][i] for i in np.flatnonzero(ev)],
                       y=paired["y"][ev].tolist())
            prep = TrainPreprocessor(standardize=standardize).fit(paired["x"][tr])
            Xtr, Xv, Xe = (prep.transform(paired["x"][m]) for m in (tr, va, ev))
            Itr, Iv, Ie = paired["img"][tr], paired["img"][va], paired["img"][ev]
            ytr, yv, ye = paired["y"][tr], paired["y"][va], paired["y"][ev]
            # ---- C
            cappm_train.setup_seed(seed)
            mC = train_cappm(args.task, Xtr.shape[1], Xtr, Itr, ytr, Xv, Iv, yv, lr, gamma, device)
            pC = predict(lambda i, x: mC(i, x)[0], (Ie, Xe), device)
            # ---- P
            cappm_train.setup_seed(seed)
            mri_P = train_agent(new_AttentionMultiScaleCNN(num_classes=k), Itr, ytr, Iv, yv, lr, device)
            pro_P = train_agent(NeuralNetwork(Xtr.shape[1], num_classes=k), Xtr, ytr, Xv, yv, lr, device)
            pmP, ppP = predict(mri_P, (Ie,), device), predict(pro_P, (Xe,), device)
            # ---- U：蛋白智能体的预处理在它自己的训练行（配对训练 + 未配对蛋白）上拟合
            mu, pu = ok_un(mru["fold"]), ok_un(ppu["fold"])
            Xall = pd.concat([paired["x"][tr], ppu["x"][pu]])
            prepU = TrainPreprocessor(standardize=standardize).fit(Xall)
            cappm_train.setup_seed(seed)
            mri_U = train_agent(new_AttentionMultiScaleCNN(num_classes=k), np.concatenate([Itr, mru["img"][mu]]),
                                np.concatenate([ytr, mru["y"][mu]]), Iv, yv, lr, device)
            pro_U = train_agent(NeuralNetwork(Xtr.shape[1], num_classes=k), prepU.transform(Xall),
                                np.concatenate([ytr, ppu["y"][pu]]), prepU.transform(paired["x"][va]), yv, lr, device)
            pmU, ppU = predict(mri_U, (Ie,), device), predict(pro_U, (prepU.transform(paired["x"][ev]),), device)
            probs = dict(C=pC, P=(pmP + ppP) / 2, U=(pmU + ppU) / 2, P_mri=pmP, P_pro=ppP, U_mri=pmU, U_pro=ppU)
            res.update(n_train=dict(paired=int(tr.sum()), mri_unpaired=int(mu.sum()), pro_unpaired=int(pu.sum())),
                       metrics={k_: metrics(ye, v, k) for k_, v in probs.items()},
                       probs={k_: np.round(v, 5).tolist() for k_, v in probs.items()}, seconds=round(time.time() - t0, 1))
            fpath.write_text(json.dumps(res))
            print(f"r{r} s{seed} {res['n_train']} " + " ".join(f"{k_}={v['f1']:.3f}" for k_, v in res["metrics"].items())
                  + f" {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
