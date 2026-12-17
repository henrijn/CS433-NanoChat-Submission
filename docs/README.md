# CS-433 Project 2 — NanoChat Submission

**Authors:** Henri Jouneau, Vadim El Guedj, Gustave Charles-Saigne

This repository contains the course starter kit plus only the files required to reproduce our submitted model and report (`report/report.pdf`). The course README (`../README.md`) contains the full project rules.

## The submitted model

`runs/experiment.sh` builds everything from an empty `$NANOCHAT_BASE_DIR` and packages the submission in `submission/`: the model (`policy/`: RL checkpoint, step 350, with its compute ledger and the fixed tokenizer), `data_card.json`, `data_manifest.json`, `experiment.sh`, and `submission.json`.

| Metric | Value |
|---|---|
| Validation score | **52.21** — Arithmetic 76.0, GSM8K Easy 49.7, Python Math 75.5, MBPP Easy 7.7 |
| Training compute | `2.889e18` FLOPs = **96.3% of B** (pretraining 92.86%, SFT 3.05%, RL 0.39%): `OK, within budget` |
| Data selection (`C_data`, not in B) | `8.35e19` FLOPs declared (GLiDE-9B scoring of FineMath-4+; LESS scoring of TinyGSM) |
| Final report | [`report/report.pdf`](../report/report.pdf) (compiled from `report/report.typ` + `report/references.bib`) |

## Rebuild from scratch

```bash
NPROC=4 bash runs/experiment.sh     # NPROC in {1, 2, 4, 8}; runs from an empty $NANOCHAT_BASE_DIR
```

| Step | What it does |
|---|---|
| 1. Data | Builds the 15 sources of `configs/data/final.json` (reading `scores/` directly) and the fixed RL problems |
| 2. Tokenizer | Trains the fixed 32,768-token BPE tokenizer |
| 3. Pretraining | Depth-10, 16-expert MoE (top-2 + 1 shared), value embeddings on every layer, Engram-16 on odd layers 1, 3, 5, 7, 9; Stage 1 (`configs/mixtures/final_stage1.json`, constant LR), then Stage 2 (`final_stage2.json`, linear LR decay to 0) |
| 4. SFT | Stage 1: broad curated mixture (`tinygsm_nofd`, `metamathqa_small50`, `magicoder_purepy`, `gsm8k`, `mbpp`, `smoltalk`); Stage 2: GSM8K, MBPP ×10, LESS-selected TinyGSM, and negative-answer examples |
| 5. RL | Fixed GRPO RL stage, 5M math and 12M code tokens, checkpoint every 25 steps |
| 6. Selection | Evaluates every RL checkpoint on the validation suite and packages the highest-scoring step |
| 7. Packaging | `scripts/make_submission.py` with `configs/data_card.json`, followed by `scripts/evaluate.py --submission` |

## Verification checks (grader protocol)

```bash
uv sync --extra gpu && source .venv/bin/activate
python -m scripts.check_flops                          # verifies analytic FLOPs of our submitted architecture
python -m scripts.evaluate --submission submission/    # score and compute budget check
python -m scripts.prepare_data --config configs/data/final.json && python -m scripts.prepare_data --rl
python -c "import json; from nanochat.datapipe import read_manifest as r; s = json.load(open('submission/data_manifest.json'))['sources']; print(sum((r(m['name'], m['kind']) or {}).get('fingerprint') == m['fingerprint'] for m in s), 'of', len(s), 'data fingerprints match')"
```

Verified with the course's original copy of every fixed file swapped back in (all fixed files are byte-identical to upstream): `check_flops` passes (`train 0.00%`, `prefill -2.15%`, `decode 0.00%`), offline `evaluate --submission` reproduces **52.21** (`OK, within budget`), and `make_submission` matches all 17 data fingerprints with zero warnings.

## Files added or modified

| Path | Purpose |
|---|---|
| `runs/experiment.sh` | End-to-end experiment runner (full recipe parameters at top of file) |
| `configs/data/final.json` | 6 pretraining and 9 SFT sources (`fineweb` trains only the fixed tokenizer) |
| `configs/mixtures/final_stage1.json`, `final_stage2.json` | Two-stage pretraining token mixtures (25/30/45 → 10/50/40) |
| `configs/data_card.json` | Complete data card: usage notes and declared `C_data` |
| `my_filters.py` | FineWeb, FineMath, CodeParrot, Magicoder, and MetaMathQA filters + score-table lookup |
| `fix_filters.py` | Executable TinyGSM filter without `//` (deterministic trace limit) and `q <= 50` MetaMathQA filter |
| `neg_filters.py` | Negative-answer selection filter for GSM8K and MetaMathQA |
| `scores/` | Precomputed GLiDE-9B (FineMath) and LESS (TinyGSM) score tables (kept rows + metadata) |
| `scripts/score_glide.py`, `scripts/score_sft_less.py`, `configs/rubrics.json` | Model-based scoring scripts and 0–5 rubrics used to generate `scores/` |
| `nanochat/gpt.py`, `scripts/base_train.py` | Architecture options (MoE, Engram, all-layer VE, plus ablation flags off by default) |
| `scripts/check_flops.py` | Default flags set to our submitted architecture |
| `tasks/common.py` | `SFT_SEED` support for reproducible SFT mixture shuffling |
| `report/` | Final 4-page report + appendices (`report.pdf`, `report.typ`, `references.bib`) |

**Rule 7 compliance:** Every file marked `[do not modify]` by the course is untouched.

**Filter module placement:** Filter modules sit at the repository root because each data source's fingerprint encodes its `module:function` path.
