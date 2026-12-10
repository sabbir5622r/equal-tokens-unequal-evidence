<div align="center">

# 🔤 Equal Tokens, Unequal Evidence

### Separating Evidence Loss from Evidence Use in Multilingual LLMs

**A reproducible evaluation of evidence availability and use under fixed input-token budgets across seven languages.**

**Models:** Qwen2.5-3B-Instruct · Gemma 3 4B IT · Qwen2.5-7B-Instruct · Gemma 3 12B IT

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E)](https://huggingface.co/docs/transformers/)

</div>

<p align="center">
  <img src="assets/matched_repair_accuracy.png" alt="Accuracy under prefix truncation, placebo repair, evidence repair, and relevant-only context" width="95%">
</p>

## Contents

1. [Overview](#overview)
2. [Key findings](#key-findings)
3. [Experimental design](#experimental-design)
4. [Reproduction](#reproduction)
5. [Repository structure](#repository-structure)
6. [Citation](#citation)

## Overview

This project evaluates fixed token budgets for reading comprehension in English, Bangla, Hindi, Urdu, Nepali, Sinhala, and Southern Pashto. It records which parts of an aligned passage pack survive truncation and compares performance with a relevant-passage-only baseline.

The study compares prefix truncation, length-matched placebo repair, and relevant-passage repair. The repair and placebo replace content at the same slot and use the same numerical input cap.

## Key findings

| Model | Prefix | Placebo | Repaired | Relevant passage only |
|---|---:|---:|---:|---:|
| Qwen 3B | 32.7 | 34.8 | **51.0** | 55.5 |
| Gemma 4B | 35.7 | 34.3 | **55.5** | 66.1 |
| Qwen 7B | 32.5 | 33.4 | **56.1** | 61.7 |
| Gemma 12B | 33.4 | 34.3 | **75.9** | 80.7 |

Values are accuracy percentages on 431 shared Belebele question–language pairs. Restoring the relevant passage improved accuracy over placebo by 16.2 to 41.5 percentage points. In a separate Qwen 7B experiment, the gain held at early, middle, and late positions. In natural-context QA, same-budget answer-centered windows produced their largest F1 gains when the prefix had excluded the annotated answer span.

## Experimental design

| Backend | Model |
|---|---|
| `qwen` | `Qwen/Qwen2.5-3B-Instruct` |
| `gemma` | `google/gemma-3-4b-it` |
| `qwen7b` | `Qwen/Qwen2.5-7B-Instruct` |
| `gemma12b` | `google/gemma-3-12b-it` |

| Dataset | Role | Study sample |
|---|---|---|
| Belebele | Budget sweep and matched evidence repair | 120 aligned source questions in the sweep and 431 question–language pairs in the repair |
| Belebele held-out passages | Evidence-position evaluation | 32 source passages and 224 question–language pairs |
| MLQA | Aligned English–Hindi natural-context QA | 64 aligned questions |
| TyDi QA Gold Passage | Native Bangla natural-context QA | 32 questions |

The controlled repair and position experiments use a 2,048-token input cap. Qwen 3B used FP16, Gemma 4B used BF16, and Qwen 7B and Gemma 12B used NF4 weight loading. Dataset sources and preparation are documented in [`data/README.md`](data/README.md).

## Reproduction

### 1. Install

```bash
git clone https://github.com/sabbir5622r/equal-tokens-unequal-evidence.git
cd equal-tokens-unequal-evidence
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Prepare the datasets

Use the pinned releases described in the [data guide](data/README.md).

```bash
python -m evidence_budget prepare
python -m evidence_budget flagship-plan --out runs/flagship-audit --audit-only
```

### 3. Run a smoke test

```bash
python -m pip install -r requirements-gpu.txt
python -m evidence_budget flagship-plan --out runs/flagship-qwen --retrieval-device cuda:0
python -m experiments.run_study --stage qwen-sweep --probe-only
```

### 4. Run the full matrix

```bash
python -m experiments.run_study --stage qwen-sweep
python -m experiments.run_study --stage qwen-repair
python -m experiments.run_study --stage gemma-repair
python -m experiments.run_study --stage qwen7b-repair
python -m experiments.run_study --stage gemma12b-repair
python -m experiments.run_study --stage position
python -m experiments.run_study --stage natural-qa
```

Run stages individually on a CUDA GPU. The recorded runs used one Tesla T4, PyTorch `2.11.0+cu130`, Transformers `4.57.3`, SDPA, and 512-token attention query blocks. For Gemma, accept the model terms and provide an authorized `HF_TOKEN`. To resume, keep the same run folder, model configuration, code, dependencies, and device. Evaluations save checkpoints and export result archives to `results/`.

### 5. Reproduce tables and figures

Place the verified `flagship-qwen-sweep-results.zip`, `flagship-gemma-repair-rerun.zip`, `qwen7b-repair-checkpoint.zip`, `gemma12b-repair-checkpoint.zip`, `qwen7b-position-checkpoint.zip`, and `qwen7b-natural-qa-checkpoint.zip` in `results/`, or generate them in the previous step.

```bash
python -m pip install -r requirements-analysis.txt
python analysis/analyze_results.py
python analysis/make_figures.py
```

The scripts write CSV tables, LaTeX tables, and PDF and PNG figures to `results/paper_analysis/`. Figure generation requires Times New Roman. Use `--font-dir` if Matplotlib cannot find it.

## Repository structure

```text
equal-tokens-unequal-evidence/
├── analysis/
├── assets/
├── data/
├── experiments/
├── evidence_budget/
├── config.yaml
├── requirements.txt
├── requirements-gpu.txt
└── requirements-analysis.txt
```

Datasets, model weights, raw predictions, and generated outputs are excluded from Git. The README preview is tracked in `assets/`.

## 📚 Citation

If you use this repository or its experimental framework, please consider citing the associated study:

```bibtex
@misc{hossen2026equaltokens,
  title = {Equal Tokens, Unequal Evidence: Separating Evidence Loss from Evidence Use in Multilingual LLMs},
  author = {Hossen, Md. Sabbir},
  year = {2026},
  howpublished = {Research code repository},
  url = {https://github.com/sabbir5622r/equal-tokens-unequal-evidence}
}
```

---

<div align="center">

**Built with love ❤️ for reproducible research on multilingual language models.**

*If this repository supports your research, consider giving it a ⭐ and citing the paper.*

**❤️ Md. Sabbir Hossen ❤️**

</div>
