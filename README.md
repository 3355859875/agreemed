# AgreeMed: agree, else mediate — modality agents for MRI + plasma-proteomics Alzheimer's diagnosis

Course project for *Multimodal Machine Learning (MML 2026)*. We replace the fusion Transformer of [CAPPM](https://github.com/xu12341223/cappm) (HEALNet cross-attention + MMPareto gradient-conflict handling) with **AgreeMed** (*Agree, else Mediate*), a small multi-agent system. The name is the inference rule: when the two modality agents agree, take their consensus; only when they conflict, call a mediator.

AgreeMed has three parts:

- an **MRI agent** and a **protein agent** that are each trained on *every* visit of their own modality. CAPPM can only use visits where both modalities are present. In the course data, single-modality visits outnumber paired visits by 0.6–8×.
- a **mediator agent**: CAPPM itself, with its encoders initialised from the two modality agents;
- a per-sample **negotiation rule** at inference time:
  - when the two agents agree, use their uncertainty-weighted consensus;
  - when they disagree, call the mediator;
  - when only one modality exists, the matching agent answers alone.

![Framework](figures/framework.png)

*Left: CAPPM (replaced part). Right: our framework. Figure labels are in Chinese, the language of the course report.*

## Method

Each modality agent $m \in \{\text{mri}, \text{pro}\}$ outputs class probabilities $p_m$. Its uncertainty $u_m$ is the entropy normalised by $\log K$, which puts it in $[0, 1]$.

1. **Proposals**: $(p_\text{mri}, u_\text{mri})$ and $(p_\text{pro}, u_\text{pro})$.
2. **Consensus**: $\bar p = \dfrac{(1-u_\text{mri})\,p_\text{mri} + (1-u_\text{pro})\,p_\text{pro}}{(1-u_\text{mri}) + (1-u_\text{pro})}$.
3. **Conflict check**: the agents conflict when their predicted classes (argmax) differ.
4. **Mediation**: if there is no conflict, output $\bar p$. If there is a conflict, output $\tfrac12(\bar p + p_\text{med})$.

The rule has no tuned thresholds, because the validation folds contain only 9–61 visits.

We also tested an optional **LLM knowledge agent**. Qwen3.5-9B scores how strongly each protein is linked to AD (`llm_prior.py`), and the protein agent uses this prior as soft gating or for feature selection. It gave no gain under the pre-registered rule, so it is **not** part of the final method.

## Results

There are six CAPPM tasks: ANMerge and ADNI, each with diagnosis (3-class), early-stage diagnosis, and MMSE bands. Protocol:

- Everything was pre-registered before running.
- The final method was selected by 6-fold rotating cross-validation (3 seeds).
- The held-out test fold (CAPPM's fold 0) was evaluated **once**, with 5 seeds.
- Single-modality visits of evaluation, validation and test subjects never enter training.

**Test macro-F1** (mean of 5 seeds; test visits per task in parentheses).

| Method | ANM (61) | ANM-early (22) | ANM-MMSE (61) | ADNI (22) | ADNI-early (9) | ADNI-MMSE (21) | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CAPPM | 0.455 | 0.367 | 0.224 | 0.583 | 0.293 | 0.231 | 0.359 |
| C+pre (fair control: CAPPM + agent-pretrained encoders) | 0.399 | 0.420 | 0.226 | 0.607 | 0.814 | 0.321 | 0.465 |
| Two agents, plain average | 0.452 | 0.357 | 0.261 | 0.553 | 0.703 | 0.319 | 0.441 |
| **AgreeMed (ours)** | 0.440 | 0.399 | 0.256 | 0.636 | 0.751 | 0.365 | **0.474** |

**Paired bootstrap** over test visits: 2,000 resamples, 95% CI, six tasks pooled with equal weight.

| Comparison | All six tasks | Without ADNI-early (9 test visits) |
| --- | --- | --- |
| Ours − CAPPM | **+0.116 [+0.053, +0.160]** | +0.047 [+0.001, +0.089] |
| Ours − C+pre | +0.010 [−0.013, +0.028] | +0.024 [+0.005, +0.044] |

Honest reading:

- **The gain over CAPPM is significant, but it mostly comes from data.** Letting each modality use all of its visits matters most; CAPPM given the same unpaired data through pretraining (C+pre) recovers most of the gain.
- **The AgreeMed rule adds a small, consistent improvement.** In cross-validation the mean macro-F1 is 0.479 vs 0.447 for C+pre, and AgreeMed beats CAPPM in 86 of 108 runs.
- **Its clearest extra value is missing-modality inference.** On test, when only MRI is given, macro-F1 is 0.375 vs 0.255 for CAPPM's unimodal head. In development, the modality agents beat CAPPM's unimodal heads in all 12 task × missing-modality settings.
- **Test folds are tiny.** The standard deviation across seeds is 0.03–0.21.

| | |
| --- | --- |
| ![Radar](figures/radar.png) | ![Forest](figures/forest.png) |

## Repository layout

```
src/cappm_agents/
  audit_data.py        data audit: paired / conflicting / single-modality visits (no training)
  gate_cv.py           feasibility study (CAPPM vs paired vs unpaired agents) + shared data/agent code
  main_cv.py           main experiment: CAPPM, variants, agents, C+pre; saves per-visit probabilities
  knowledge_cv.py      LLM knowledge-agent variants of the protein agent
  dose_cv.py           dose-response: 25 % / 50 % of unpaired visits
  llm_prior.py         UniProt mapping + Qwen3.5-9B protein priors
  analyze_*.py         fusion rules (negotiate()), method selection, bootstrap
  sensitivity_final.py test results without ADNI-early
  viz_A.py, svg2pdf.py figures
scripts/               batch run scripts (2 GPUs, several processes per GPU)
results/cappm/         aggregated summaries only (no per-visit outputs)
figures/               framework (M1) and protocol (M2) diagrams as editable SVG + PDF, result figures
```

## Reproduce

1. Get the CAPPM code and the data. The data is the CAPPM / course data package, Zenodo record 24329856, `data.zip`. Follow its terms of use; it is not redistributed here.

   ```bash
   git clone https://github.com/xu12341223/cappm code/cappm && git -C code/cappm checkout 9f58b87
   mkdir -p data/raw && unzip data.zip -d data/raw     # gives data/raw/data/<task folders>
   pip install -r requirements.txt
   ```

2. Run the experiments (about 4 h on two RTX 4090s). Set `PY=/path/to/python` if needed.

   ```bash
   python src/cappm_agents/audit_data.py --raw-root data/raw/data --out results/cappm/audit.json
   bash scripts/run_main.sh          # development: 6 tasks x 6 rotating folds x 3 seeds
   python src/cappm_agents/llm_prior.py map     # optional, needs access to rest.uniprot.org
   bash scripts/after_dev.sh         # optional: LLM priors (QWEN_PATH=...) + knowledge agent + dose-response
   bash scripts/run_final.sh         # final test, run once: fold 0, seeds 0-4
   ```

   To debug a single task: `python src/cappm_agents/main_cv.py --task ADNI_early --raw-root data/raw/data --rounds 1 --seeds 0 --out smoke`.

3. Analyse the results.

   ```bash
   python src/cappm_agents/analyze_main.py --out main            # development summary + method selection
   python src/cappm_agents/analyze_extra.py                      # knowledge agent + dose-response
   python src/cappm_agents/analyze_main.py --out main --final    # test + bootstrap
   python src/cappm_agents/sensitivity_final.py
   python src/cappm_agents/viz_A.py                              # figures -> figures/
   ```

Paths can be changed with the environment variables `CAPPM_ROOT` (experiment root, default: repository root), `CAPPM_CODE` (default: `code/cappm`) and `QWEN_PATH` (default: `~/models/Qwen3.5-9B`). Code comments are in Chinese.

## Acknowledgements

- CAPPM: <https://github.com/xu12341223/cappm>
- HEALNet (Hemker et al., NeurIPS 2024) and MMPareto (Wei & Hu, ICML 2024), both used inside CAPPM
- Data from ANMerge and ADNI, as packaged for the course

## License

MIT for the code in this repository. The CAPPM code and the data are **not** included and keep their own terms.
