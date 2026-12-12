"""方向 A 第 0 步：数据审计（不训练）。协议见作业 README「方向 A 可行性实验协议」。

按 CAPPM `processing/*/prepare_tasks.py` 的读法统计每个任务：配对且标签一致 / 标签冲突 / 只有蛋白 / 只有 MRI 的访视数和被试数，
并用 CAPPM 自己的被试划分（种子 42、7 折）标出未配对访视能不能进训练（测试折被试的不能）。
pickle 来自外部数据，只在服务器上读。

用法（服务器，CAPPM 代码在 $CAPPM_CODE）：
    ~/.venv/bin/python src/cappm_agents/audit_data.py --raw-root data/raw/data --out results/cappm/audit.json
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(os.environ.get("CAPPM_CODE", Path(os.environ.get("CAPPM_ROOT", Path(__file__).resolve().parents[2])) / "code/cappm"))
OPTS = {  # 与 CAPPM README 的官方准备命令一致
    "ANM": {}, "ANM_early": {}, "ANM_MMSE": {"merge_lowest_mmse": True},
    "ADNI": {}, "ADNI_early": {"resize_mri": True}, "ADNI_MMSE": {"adni_mmse_valid_only": True},
}


def mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def audit(task, raw_root, P):
    directory, csv_name, pkl_name, classes = P.TASKS[task]
    src = raw_root / directory
    pp_all = pd.read_csv(src / csv_name, low_memory=False)
    mri = pd.read_pickle(src / pkl_name)
    # ---- 与 load_task 相同的 ID 和标签构造（不做 ANM 月份筛选，单独统计）
    pp = pp_all
    if task.startswith("ANM"):
        month = pd.to_numeric(pp["Month"], errors="coerce")
        ok_month = month.notna()
        pp = pp.loc[ok_month].reset_index(drop=True)
        month = month[ok_month].astype(int).reset_index(drop=True)
        ids = pp["Unnamed: 0"].astype(str).str.split("_").str[0] + "_m" + month.astype(str).str.zfill(2)
        lab = pp["MMSE_label"] if task.endswith("MMSE") else pp["Diagnosis"].map(P.LABELS)
        month_ok = month.isin([0, 12]) if task == "ANM" else pd.Series(True, index=pp.index)
    else:
        ids = pp["RID"].astype(str) + "_" + pp["Visit_Code"].astype(str)
        lab = pp["MMSE_label"] if task.endswith("MMSE") else pp["label"].map(P.LABELS)
        month_ok = pd.Series(True, index=pp.index)
    pp_lab = pd.to_numeric(lab, errors="coerce")
    if "ID_Visit" not in mri:
        rid = mri["RID"].astype(str).str.split("_").str[-1].str.lstrip("0").replace("", "0")
        mri = mri.assign(ID_Visit=rid + "_" + mri["Visit"].astype(str))
    ycol = "MMSE_label" if task.endswith("MMSE") else "label"
    mri_lab = pd.to_numeric(mri[ycol], errors="coerce")

    def fix(y):  # MMSE 任务的标签约定与官方准备命令一致
        y = y.copy()
        if task == "ANM_MMSE":
            y = y.clip(upper=4)
        return y.where(y.isin(range(classes)))

    pp_df = pd.DataFrame({"ID_Visit": ids, "y": fix(pp_lab), "month_ok": month_ok}).drop_duplicates("ID_Visit")
    mri_df = pd.DataFrame({"ID_Visit": mri["ID_Visit"].astype(str), "y": fix(mri_lab)}).drop_duplicates("ID_Visit")
    # ---- CAPPM 实际使用的配对集合与被试划分（直接调用其代码）
    frame, features, summary = P.load_task(task, raw_root, duplicate_policy="first", **OPTS[task])
    idx = P.split_subjects(frame, 42)
    fold_of = {}
    for split, rows in idx.items():
        for s in P.subject_ids(frame.iloc[rows]["ID_Visit"]):
            fold_of[s] = split
    paired = set(frame["ID_Visit"])
    both = set(pp_df.loc[pp_df.month_ok, "ID_Visit"]) & set(mri_df["ID_Visit"])
    conflict = both - paired
    pp_only = pp_df[~pp_df.ID_Visit.isin(mri_df.ID_Visit)]
    mri_only = mri_df[~mri_df.ID_Visit.isin(pp_df.loc[pp_df.month_ok, "ID_Visit"])]
    pp_extra_month = pp_df[(~pp_df.month_ok) & pp_df.ID_Visit.isin(mri_df.ID_Visit)]  # ANM：有 MRI 但被月份筛掉的蛋白行

    def where(df):
        subj = P.subject_ids(df["ID_Visit"]).map(lambda s: fold_of.get(s, "new"))
        lab_ok = df["y"].notna().to_numpy()
        return {k: int(((subj == k).to_numpy() & lab_ok).sum()) for k in ("train", "val", "test", "new")} | {
            "no_label": int((~lab_ok).sum()), "subjects_new": int(P.subject_ids(df.loc[(subj == "new").to_numpy() & lab_ok, "ID_Visit"]).nunique())}

    n_paired = {k: int(len(v)) for k, v in idx.items()}
    nontest_paired = n_paired["train"] + n_paired["val"]
    out = dict(
        task=task, classes=classes, protein_features=len(features),
        protein_rows=int(len(pp_all)), mri_rows=int(len(mri)),
        cappm_summary=summary, paired=n_paired, paired_subjects=len(fold_of),
        conflict_visits=len(conflict),
        protein_only=where(pp_only), mri_only=where(mri_only), protein_extra_month=where(pp_extra_month),
        labels_paired={str(k): int(v) for k, v in frame["label"].value_counts().sort_index().items()},
    )
    usable = lambda d: d["train"] + d["val"] + d["new"]  # 非测试折被试 + 新被试，有标签
    out["gain"] = dict(
        mri_agent=(nontest_paired + usable(out["mri_only"])) / nontest_paired - 1,
        protein_agent=(nontest_paired + usable(out["protein_only"]) + usable(out["protein_extra_month"])) / nontest_paired - 1,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    P = mod(CODE / "processing/ANM/prepare_tasks.py", "prep_anm")
    Q = mod(CODE / "processing/ADNI/prepare_tasks.py", "prep_adni")
    res = {}
    for task in OPTS:
        try:
            res[task] = audit(task, args.raw_root, P if task.startswith("ANM") else Q)
        except Exception as e:  # 记下来，不中断其他任务
            res[task] = {"error": repr(e)}
        print(task, json.dumps(res[task], ensure_ascii=False)[:1500], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
