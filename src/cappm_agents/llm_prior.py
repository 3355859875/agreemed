"""LLM 蛋白知识智能体：给每个蛋白特征一个“与 AD 相关”的先验分数（离线、每个蛋白问一次）。

步骤 map：ANM 的 UniProt 号经 UniProt REST 映射成基因名 + 蛋白名（避免 LLM 只看编号瞎编）；ADNI 的列名本身就是蛋白名。
步骤 score：Qwen3.5-9B（关闭思考），读下一 token 在 0–3 上的概率，先验 = 期望分 / 3。只做一次前向，不生成。
输出 results/cappm/llm/uniprot_map.json、prior.json（含每个特征的描述、四档概率、先验、提示 token 数）。
用法（服务器）：~/.venv/bin/python src/cappm_agents/llm_prior.py map ; CUDA_VISIBLE_DEVICES=1 ~/.venv/bin/python src/cappm_agents/llm_prior.py score
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("CAPPM_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "results" / "cappm" / "llm"
MODEL = Path(os.environ.get("QWEN_PATH", Path.home() / "models" / "Qwen3.5-9B"))
PROMPT = ("You are an expert in Alzheimer's disease (AD) biomarker research.\n"
          "Protein: {desc}\n"
          "Question: How strong is the published evidence that the blood (plasma or serum) level of this protein differs "
          "between people with AD or mild cognitive impairment and cognitively normal people, or tracks AD pathology?\n"
          "Answer with a single digit: 0 = no known evidence, 1 = weak or indirect evidence, 2 = moderate evidence, "
          "3 = strong, replicated evidence.")


ACC = re.compile(r"[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}")


def accs_of(f):
    """列名里的 UniProt 号：可能是复合物（逗号 / 空格分隔），SomaScan 重复适配体带 .1/.2 后缀。"""
    return ACC.findall(f)


def dump_features():
    """两个数据源的蛋白特征列（与 CAPPM prepare_tasks.load_task 的 features 完全一致），写 results/cappm/features.json。"""
    import importlib.util
    out = {}
    for src in ("ANM", "ADNI"):
        spec = importlib.util.spec_from_file_location("prep", ROOT / f"code/cappm/processing/{src}/prepare_tasks.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _, features, _ = m.load_task(src, ROOT / "data/raw/data", duplicate_policy="first")
        out[src] = list(features)
    (ROOT / "results/cappm/features.json").write_text(json.dumps(out))
    return out


def do_map():
    f = ROOT / "results/cappm/features.json"
    feats = json.loads(f.read_text()) if f.exists() else dump_features()
    accs = sorted({a for f in feats["ANM"] for a in accs_of(f)})
    got = {}
    for i in range(0, len(accs), 100):
        q = " OR ".join(f"accession:{a}" for a in accs[i:i + 100])
        url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(
            dict(query=q, fields="accession,gene_primary,protein_name", format="tsv", size=500))
        txt = urllib.request.urlopen(url, timeout=60).read().decode()
        for line in txt.strip().split("\n")[1:]:
            acc, gene, name = (line.split("\t") + ["", ""])[:3]
            got[acc] = dict(gene=gene, name=re.sub(r"\s*\(.*$", "", name).strip())
        time.sleep(0.5)
    missing = [a for a in accs if a not in got]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "uniprot_map.json").write_text(json.dumps(dict(map=got, missing=missing), indent=1))
    print(len(accs), "accessions;", len(got), "mapped;", len(missing), "missing", missing[:10])


def describe():
    feats = json.loads((ROOT / "results/cappm/features.json").read_text())
    um = json.loads((OUT / "uniprot_map.json").read_text())["map"]
    d = {"ADNI": {}, "ANM": {}}
    for f in feats["ADNI"]:
        d["ADNI"][f] = re.sub(r"\s*\((?:[a-zA-Zµ]+/[a-zA-Z]+|ratio|[a-zA-Z]*U/[a-zA-Z]+)\)\s*$", "", f).strip()
    for f in feats["ANM"]:
        parts = []
        for a in accs_of(f):
            m = um.get(a)
            parts.append(f"{m['name']} (gene {m['gene']}, UniProt {a})" if m and m["gene"] else (f"{m['name']} (UniProt {a})" if m else f"UniProt {a}"))
        d["ANM"][f] = "; ".join(parts) + (" [protein complex]" if len(parts) > 1 else "")
    return d


def do_score():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(str(MODEL))
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    tok = proc.tokenizer
    cand = {str(i): sorted({tok.encode(s, add_special_tokens=False)[0] for s in (str(i), " " + str(i))
                            if len(tok.encode(s, add_special_tokens=False)) == 1}) for i in range(4)}
    res, ntok, t0 = {}, 0, time.time()
    for src, items in describe().items():
        res[src] = {}
        for f, desc in items.items():
            msgs = [{"role": "user", "content": [{"type": "text", "text": PROMPT.format(desc=desc)}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            enc = proc(text=[text], return_tensors="pt").to("cuda")
            with torch.no_grad():
                lp = torch.log_softmax(model(**enc).logits[0, -1].float(), -1)
            pr = {i: float(lp[ids].exp().sum()) for i, ids in cand.items()}
            mass = sum(pr.values())
            p = {i: v / mass for i, v in pr.items()}
            res[src][f] = dict(desc=desc, p=p, mass=mass, prior=sum(int(i) * v for i, v in p.items()) / 3,
                               n_prompt_tokens=int(enc["input_ids"].shape[1]))
            ntok += int(enc["input_ids"].shape[1])
        print(src, len(items), "done", round(time.time() - t0), "s", flush=True)
    meta = dict(model="Qwen3.5-9B", prompt=PROMPT, candidates=cand, total_prompt_tokens=ntok, seconds=round(time.time() - t0, 1),
                peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
    (OUT / "prior.json").write_text(json.dumps(dict(meta=meta, prior=res), indent=1))
    print(meta)


if __name__ == "__main__":
    {"map": do_map, "score": do_score}[sys.argv[1]]()
