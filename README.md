# Equal Tokens, Unequal Evidence

**Separating Evidence Loss from Evidence Use in Multilingual LLMs**

![Status: In Development](https://img.shields.io/badge/Status-In%20Development-orange)
![Target: ACL or EMNLP](https://img.shields.io/badge/Target-ACL%20%2F%20EMNLP-blue)

---

## Project objective

This project investigates how fixed input-token budgets affect multilingual reading comprehension. It measures how often truncation excludes the relevant passage and how model performance changes when that passage remains available. The study compares equal token budgets with matched retained content, using relevant-passage-only baselines to account for differences in task performance across languages.

## Datasets

- **Belebele** provides aligned reading comprehension for controlled passage-packing experiments. The main evaluation uses English as a reference and one language for each of six South Asian countries.

  | Country | Evaluation language |
  | --- | --- |
  | Bangladesh | Bangla (`ben_Beng`) |
  | India | Hindi (`hin_Deva`) |
  | Pakistan | Urdu (`urd_Arab`) |
  | Nepal | Nepali (`npi_Deva`) |
  | Sri Lanka | Sinhala (`sin_Sinh`) |
  | Afghanistan | Southern Pashto (`pbt_Arab`) |

  Southern Pashto is spoken in Afghanistan and Pakistan. These assignments describe evaluation coverage. The aligned release does not include Dhivehi, Dzongkha, or Dari. [Dataset language list](https://github.com/facebookresearch/belebele#languages)

- **MLQA** provides paired English and Hindi questions with annotated answer spans for natural-context evaluation.
- **TyDiQA-GoldP** provides independently authored Bangla and English questions for a natural-context replication within each language.

## Models

Planned checkpoints, subject to pilot validation:

- **Qwen2.5-3B-Instruct**
- **Gemma 3 4B IT**
- **Aya Expanse 8B**

## Status

The project is under active development, targeting a future ACL or EMNLP submission.

## Flagship evidence repair

The held-out study takes 120 aligned Belebele questions, disjoint from development source-passage clusters. The primary sweep uses Qwen at 512, 1,024, 2,048 and 4,096 input tokens. Each question has a deterministic middle or late passage placement across all seven evaluation languages. The candidate lists can exceed the model context. Only the budgeted prompts are sent to the model.

A repair starts from Qwen's actual prefix. It replaces one contiguous block with the full relevant passage, then constructs a placebo using a screened alternate passage in the same slot. Both models receive identical passage slices. The three prompt lengths must differ by at most 64 tokens in each tokenizer and fit within the selected budget. The match must leave at least one shared passage fragment. The planner records incomplete, complete and unmatched cases by language. It selects the first budget in 2,048 and 4,096 that yields at least 15 shared pairs in every language, without using model predictions. If neither budget meets that rule, review the coverage before deciding on a revised design.

### Prepare and freeze plans

```bash
python -m evidence_budget prepare
python -m evidence_budget flagship-plan --out runs/flagship-audit --audit-only
python -m evidence_budget flagship-plan --out runs/flagship --retrieval-device cuda:0
```

Rerun preparation and the CPU audit if you have the earlier Tamil-inclusive outputs. Use new run directories for the updated scope. The audit only needs the pinned tokenizers and prepared datasets. Access to Gemma requires accepting its terms on Hugging Face and supplying an authorized `HF_TOKEN` to the session. The planner writes `repair_coverage.json`, a manifest with plan checksums, and run folders for `qwen-sweep`, `qwen-repair` and `gemma-repair`. Qwen's repair run also evaluates retrieval. Keep the generated plans together across sessions.

### Time, run and resume

```bash
python -m evidence_budget probe --run runs/flagship/qwen-sweep --attention-block-size 512
python -m evidence_budget benchmark --run runs/flagship/qwen-sweep --attention-block-size 512 --per-stratum 1 --repeats 1 --warmups 1
python -m evidence_budget evaluate --run runs/flagship/qwen-sweep --attention-block-size 512 --max-minutes 540
python -m evidence_budget checkpoint --run runs/flagship --out flagship-checkpoint.zip
```

Probe and time each stage separately. Evaluate `qwen-repair` and `gemma-repair` in separate sessions using the same command with the corresponding run path. The time limit stops between predictions, so leave time for plan preparation, export and Kaggle's session overhead. Download the checkpoint ZIP and extract it into `runs/` in the next session. Reuse the same code, runtime configuration and shard settings when resuming. The evaluator reports progress and skips saved predictions. The 512-token query block limits each attention allocation without truncating the input.

### Analyze

```bash
python -m evidence_budget analyze --run runs/flagship/qwen-sweep
python -m evidence_budget flagship-analyze --run runs/flagship
```

The paired analysis requires both repair runs to finish. It reports gold versus placebo, gold versus the original prefix, the residual gap to relevant-only, and Qwen retrieval versus prefix. Confidence intervals resample source-passage clusters. The report also includes contrasts by original evidence state and language contrasts against English on shared question IDs. Coverage depends on the evidence excluded and feasibility of the matching rule. The paired effects apply to those eligible prompts.
