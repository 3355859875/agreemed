"""方向 A 主实验：训练各组模型并保存逐题概率。协议见作业 README「方向 A 主实验协议」。

--rounds 1..6：开发阶段（6 折轮换，评估折 r，内部验证折 r%6+1，测试折 0 不碰）。
--rounds 0  ：最终测试（CAPPM 官方划分：第 2–6 折训练，第 1 折选 epoch，第 0 折测试）。只在开发阶段定完方法后跑一次。

每轮每种子输出 results/cappm/<out>/<task>/r<r>_s<seed>.json：
  probs（评估折配对访视）：C、Cnc（HealNet 无梯度冲突）、Cat（拼接）、Cpre（UMT：编码器用未配对预训练）、
        C_hm / C_hp、Cpre_hm / Cpre_hp（CAPPM 的 MRI / 蛋白单模态辅助头）、P_mri、P_pro、U_mri、U_pro、LR_pro
  miss（评估折被试真实缺模态访视）：mri_only / pro_only 上各模型的概率
融合规则（U、协商等）由 analyze_main.py 在这些概率上算。
用法（服务器）：~/.venv/bin/python src/cappm_agents/main_cv.py --task ANM --raw-root data/raw/data [--rounds 1 --seeds 0]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_cv as G  # noqa: E402  （同时把 CAPPM 代码加入路径）
from gate_cv import (AVClassifier, NeuralNetwork, TrainPreprocessor, cappm_train, loader, macro_f1,  # noqa: E402
                     metrics, new_AttentionMultiScaleCNN, predict, train_agent)


def train_fused(task, n_in, Itr, Xtr, ytr, Iv, Xv, yv, lr, gamma, device, conflict=True, healnet=True, init=None, hist=None):
    """CAPPM 的 AVClassifier + train_epoch。init=(mri_agent, pro_agent) 时按 UMT 模式用它们初始化编码器（最后一层换成新的 64 维）。"""
    args = argparse.Namespace(dataset=task, ckpt_path="CAPPM_subject_split", use_healnet=healnet, use_conflict=conflict,
                              gamma=gamma, n_classes=int(ytr.max()) + 1)
    core = AVClassifier(args, n_in)
    if init is not None:
        sm = {k: v for k, v in init[0].state_dict().items() if not k.startswith("fc.")}
        sp = {k: v for k, v in init[1].state_dict().items() if not k.startswith("fc4.")}
        assert not core.audio_net.load_state_dict(sm, strict=False).unexpected_keys
        assert not core.visual_net.load_state_dict(sp, strict=False).unexpected_keys
    model = torch.nn.DataParallel(core.to(device), device_ids=[0]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-08)
    sch = torch.optim.lr_scheduler.StepLR(opt, 30, 0.1)
    cw = torch.tensor(G.compute_class_weight("balanced", classes=np.unique(ytr), y=ytr), dtype=torch.float).to(device)
    dl = loader(Itr, Xtr, ytr, shuffle=True)
    best, best_state = -1, None
    for ep in range(G.EPOCHS):
        loss = cappm_train.train_epoch(args, ep, model, device, dl, opt, sch, cw, None)[0]
        model.eval()
        f = macro_f1(yv, predict(lambda i, x: model(i, x)[0], (Iv, Xv), device))
        if hist is not None:
            hist.append((round(float(loss), 4), round(float(f), 4)))
        if f > best:
            best, best_state = f, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


def heads(model, I, X, device):
    """融合模型的三个输出：融合、MRI 辅助头、蛋白辅助头。"""
    o = [predict(lambda i, x, j=j: model(i, x)[j], (I, X), device) for j in range(3)]
    return o


def nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(G.OPTS))
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="main")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr, gamma = G.HP["ANM" if args.task.startswith("ANM") else "ADNI"]
    standardize = args.task.startswith("ADNI")
    paired, ppu, mru, info = G.build(args.task, args.raw_root)
    k = info["classes"]
    out = G.ROOT / "results" / "cappm" / args.out / args.task
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_info.json").write_text(json.dumps(info, indent=1))
    print(args.task, info, flush=True)
    for r in args.rounds:
        inner = 1 if r == 0 else r % 6 + 1
        tr = np.isin(paired["fold"], [f for f in range(1, 7) if f not in (r, inner)])
        va, ev = paired["fold"] == inner, paired["fold"] == r
        ok_un = lambda f: ~np.isin(f, [0, r, inner])  # 评估折、内部验证折、测试折被试的未配对访视不进训练
        mu, pu = ok_un(mru["fold"]), ok_un(ppu["fold"])
        me, pe = mru["fold"] == r, ppu["fold"] == r  # 评估折被试的真实缺模态访视
        if r != 0:
            assert not (me & mu).any() and not (pe & pu).any()
        for seed in args.seeds:
            fpath = out / f"r{r}_s{seed}.json"
            if fpath.exists():
                continue
            t0, secs = time.time(), {}
            res = dict(task=args.task, round=r, inner_val=inner, seed=seed,
                       ids=[paired["ids"][i] for i in np.flatnonzero(ev)], y=paired["y"][ev].tolist(),
                       miss=dict(mri_only=dict(y=mru["y"][me].tolist()), pro_only=dict(y=ppu["y"][pe].tolist())))
            prep = TrainPreprocessor(standardize=standardize).fit(paired["x"][tr])
            Xtr, Xv, Xe = (prep.transform(paired["x"][m]) for m in (tr, va, ev))
            Itr, Iv, Ie = paired["img"][tr], paired["img"][va], paired["img"][ev]
            ytr, yv, ye = paired["y"][tr], paired["y"][va], paired["y"][ev]
            Xall = pd.concat([paired["x"][tr], ppu["x"][pu]])
            prepU = TrainPreprocessor(standardize=standardize).fit(Xall)
            XUtr, XUv, XUe = prepU.transform(Xall), prepU.transform(paired["x"][va]), prepU.transform(paired["x"][ev])
            Ime, Xpe_C, Xpe_U = mru["img"][me], prep.transform(ppu["x"][pe]), prepU.transform(ppu["x"][pe])
            probs, miss, npar = {}, {"mri_only": {}, "pro_only": {}}, {}
            H = {a: [] for a in ("C", "Cnc", "Cat", "P_mri", "P_pro", "U_mri", "U_pro", "Cpre")}  # 逐 epoch（训练损失, 内部验证宏 F1）

            def fused_missing(name, model, Xp_for_pro, nin):
                # 真实缺模态：另一模态用全零占位，只取对应的单模态辅助头
                if me.any():
                    miss["mri_only"][name] = predict(lambda i, x: model(i, x)[1], (Ime, np.zeros((me.sum(), nin), np.float32)), device)
                if pe.any():
                    miss["pro_only"][name] = predict(lambda i, x: model(i, x)[2], (np.zeros((pe.sum(), 3, 72, 72), np.float32), Xp_for_pro), device)

            # ---- 只用配对数据的融合基线：C、C−conf、Concat
            for name, conf, heal in (("C", True, True), ("Cnc", False, True), ("Cat", False, False)):
                t = time.time()
                cappm_train.setup_seed(seed)
                m = train_fused(args.task, Xtr.shape[1], Itr, Xtr, ytr, Iv, Xv, yv, lr, gamma, device, conf, heal, hist=H[name])
                secs[name] = time.time() - t
                npar[name] = nparams(m)
                o = heads(m, Ie, Xe, device)
                probs[name] = o[0]
                if name == "C":
                    probs["C_hm"], probs["C_hp"] = o[1], o[2]
                    fused_missing("C", m, Xpe_C, Xtr.shape[1])
            # ---- P：只用配对数据的模态智能体
            t = time.time()
            cappm_train.setup_seed(seed)
            mri_P = train_agent(new_AttentionMultiScaleCNN(num_classes=k), Itr, ytr, Iv, yv, lr, device, hist=H["P_mri"])
            pro_P = train_agent(NeuralNetwork(Xtr.shape[1], num_classes=k), Xtr, ytr, Xv, yv, lr, device, hist=H["P_pro"])
            secs["P"] = time.time() - t
            probs["P_mri"], probs["P_pro"] = predict(mri_P, (Ie,), device), predict(pro_P, (Xe,), device)
            # ---- U：模态智能体用上未配对访视
            t = time.time()
            cappm_train.setup_seed(seed)
            mri_U = train_agent(new_AttentionMultiScaleCNN(num_classes=k), np.concatenate([Itr, mru["img"][mu]]),
                                np.concatenate([ytr, mru["y"][mu]]), Iv, yv, lr, device, hist=H["U_mri"])
            secs["U_mri"] = time.time() - t
            t = time.time()
            pro_U = train_agent(NeuralNetwork(XUtr.shape[1], num_classes=k), XUtr, np.concatenate([ytr, ppu["y"][pu]]),
                                XUv, yv, lr, device, hist=H["U_pro"])
            secs["U_pro"] = time.time() - t
            npar.update(mri_agent=nparams(mri_U), pro_agent=nparams(pro_U))
            probs["U_mri"], probs["U_pro"] = predict(mri_U, (Ie,), device), predict(pro_U, (XUe,), device)
            if me.any():
                miss["mri_only"]["U"] = predict(mri_U, (Ime,), device)
            if pe.any():
                miss["pro_only"]["U"] = predict(pro_U, (Xpe_U,), device)
            # ---- C+pre：CAPPM UMT 模式，编码器用 U 的模态智能体初始化（调解智能体）
            t = time.time()
            cappm_train.setup_seed(seed)
            mC = train_fused(args.task, XUtr.shape[1], Itr, prepU.transform(paired["x"][tr]), ytr, Iv, XUv, yv, lr, gamma,
                             device, init=(mri_U, pro_U), hist=H["Cpre"])
            secs["Cpre"] = time.time() - t
            npar["Cpre"] = nparams(mC)
            o = heads(mC, Ie, XUe, device)
            probs["Cpre"], probs["Cpre_hm"], probs["Cpre_hp"] = o
            fused_missing("Cpre", mC, Xpe_U, XUtr.shape[1])
            # ---- 蛋白逻辑回归（描述性）
            t = time.time()
            sc = StandardScaler().fit(XUtr)
            lrm = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(sc.transform(XUtr), np.concatenate([ytr, ppu["y"][pu]]))
            secs["LR_pro"] = time.time() - t
            p = np.zeros((len(XUe), k))
            p[:, lrm.classes_] = lrm.predict_proba(sc.transform(XUe))
            probs["LR_pro"] = p
            if pe.any():
                q = np.zeros((pe.sum(), k))
                q[:, lrm.classes_] = lrm.predict_proba(sc.transform(Xpe_U))
                miss["pro_only"]["LR"] = q
            res.update(n_train=dict(paired=int(tr.sum()), mri_unpaired=int(mu.sum()), pro_unpaired=int(pu.sum()),
                                    mri_only_eval=int(me.sum()), pro_only_eval=int(pe.sum())),
                       metrics={a: metrics(ye, v, k) for a, v in probs.items()},
                       probs={a: np.round(v, 5).tolist() for a, v in probs.items()},
                       seconds={a: round(v, 1) for a, v in secs.items()}, n_params=npar, history=H,
                       total_seconds=round(time.time() - t0, 1))
            for kind in miss:
                for a, v in miss[kind].items():
                    res["miss"][kind][a] = np.round(v, 5).tolist()
            fpath.write_text(json.dumps(res))
            print(f"r{r} s{seed} {res['n_train']} " + " ".join(f"{a}={v['f1']:.3f}" for a, v in res["metrics"].items())
                  + f" {res['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
