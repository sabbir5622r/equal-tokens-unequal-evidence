# Datasets

| Dataset | Source | Study input required |
|---|---|---|
| Belebele | [Dataset revision](https://huggingface.co/datasets/facebook/belebele/tree/7899cdfa4e1e0d733fd77c848e2c273cb1d32be2) | Seven aligned test partitions |
| MLQA | [Project](https://github.com/facebookresearch/MLQA), [MLQA v1 archive](https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip) | English and Hindi development and test files |
| TyDi QA Gold Passage | [Dataset revision](https://huggingface.co/datasets/google-research-datasets/tydiqa/tree/da78f23f9119363459acbaf46bf89426ff26c259) | Gold Passage validation release, native Bangla subset for the natural QA experiment |

Use the upstream sources for passages and questions. Belebele aligns English (`eng_Latn`), Bangla (`ben_Beng`), Hindi (`hin_Deva`), Urdu (`urd_Arab`), Nepali (`npi_Deva`), Sinhala (`sin_Sinh`), and Southern Pashto (`pbt_Arab`). MLQA aligns question IDs across English and Hindi. The native Bangla TyDi QA questions are evaluated separately.

## Prepare the datasets

Keep the released files unchanged. The builder checks passage and question alignment, verifies answer offsets, and records source checksums and dataset revisions in `data/prepared/manifest.json`.

From the repository root:

```bash
python -m evidence_budget prepare
python -m evidence_budget flagship-plan --out runs/flagship-audit --audit-only
```

The Belebele preparation aligns 900 test questions per language. The flagship sweep samples 120 aligned questions and the matched repair retains 431 question–language pairs. The held-out position evaluation uses 32 source passages outside the flagship clusters. The natural QA runs use 64 aligned English–Hindi MLQA questions and 32 native Bangla TyDi QA questions. Corpus-level eligibility and sample selection are recorded in the run coverage files.
