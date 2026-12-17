#!/bin/bash
# =============================================================================
# runs/experiment.sh: rebuilds our submitted model from scratch, end to end.
#
#   NPROC=4 bash runs/experiment.sh          # NPROC in {1, 2, 4, 8} (the global batch of 512 rows must split evenly)
#
#   data      configs/data/final.json: catalog sources only, selected with filters (my_filters.py, fix_filters.py,
#             neg_filters.py) and two precomputed score tables (scores/: GLiDE-9B FineMath quality, LESS TinyGSM
#             influence; C_data declared)
#   tokenizer the fixed one
#   pretrain  d10, MoE 16 routed experts (top-2) + 1 shared, value embeddings on all layers, Engram on layers 1,3,5,7,9;
#             stage 1: 25/30/45 FineWeb/FineMath/CodeParrot, constant LR; stage 2: 10/50/40 with the best-scored math
#             and algorithmic code, LR decayed to 0
#   SFT       stage 1, broad (TinyGSM without `//`, MetaMathQA with no number above 50, Magicoder, GSM8K, MBPP, a
#             little SmolTalk), then stage 2, gold (GSM8K, MBPP x10, the LESS-selected TinyGSM, negative-answer problems)
#   RL        the fixed RL stage, 5M math + 12M code tokens, a checkpoint every 25 steps
#   select    every RL checkpoint is evaluated on the validation suite; the best one is packaged (RL_STEP overrides)
#
# Pretraining uses NPROC GPUs. SFT, RL and the evaluations run on one GPU, exactly as in our experiments.
# On 4x H100 (our final run, ~6 h): data ~1.3 h (downloads), pretraining ~2 h, SFT ~30 min, RL ~1.3 h, evaluations ~40 min.
# Total training compute: ~96% of B (printed by the evaluation and by make_submission).
# Each stage writes a marker in results/, so an interrupted run resumes where it stopped.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"       # wandb run-name prefix ('dummy' disables wandb)
TAG="${TAG:-final}"                   # checkpoint tag
DATA_WORKERS="${DATA_WORKERS:-16}"
RL_STEP="${RL_STEP:-}"                # package this RL step instead of the best one on the validation suite
OUT="${OUT:-submission}"
mkdir -p "$NANOCHAT_BASE_DIR" results

# ----------------------------------------------------------------------------- the recipe
ARCH=(--depth=10 --max-seq-len=1024 --window-pattern=L
      --moe-experts=16 --moe-top-k=2 --moe-shared=1 --ve-all-layers
      --engram-slots=16 --engram-layers=1,3,5,7,9 --engram-dim=256)
S1_STEPS=7737                         # pretraining stage 1 (75% of the steps) ...
S2_STEPS=2579                         # ... and stage 2: 92.86% of B in total
S1_MIX=configs/mixtures/final_stage1.json     # FineWeb 25% / FineMath top-20% 30% / CodeParrot 45%
S2_MIX=configs/mixtures/final_stage2.json     # FineWeb 10% / FineMath top-10% 50% / algorithmic CodeParrot 40%
SFT1_MIX="tinygsm_nofd:1,metamathqa_small50:1,magicoder_purepy:1,gsm8k:1,mbpp:2,smoltalk:0.05"
SFT1_ITERS=420                        # sets the LR schedule; the one-pass mixture runs out at step 324
SFT2_MIX="gsm8k:2,mbpp:10,tinygsm_less_p50_nofd:0.15,magicoder_purepy:0.25,neg_mm:20,neg_gsm:20"
export SFT_SEED="${SFT_SEED:-1}"       # seed of the SFT mixture shuffle (tasks/common.py)
RL_MATH=5e6
RL_CODE=12e6
OPT=(--batch-size=512 --device-batch-size=64 --matrix-lr=0.02 --embedding-lr=0.3 --unembedding-lr=0.008
     --scalar-lr=0.5 --weight-decay=0.28 --save-every=-1 --sample-every=-1)

# ----------------------------------------------------------------------------- environment
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
run() { [ "$WANDB_RUN" = dummy ] && echo dummy || echo "${WANDB_RUN}_$1"; }
done_() { [ -f "results/$TAG.$1.done" ]; }
mark() { touch "results/$TAG.$1.done"; echo "=== [$TAG] $1 done at $(date -u +%H:%M:%S) ==="; }

# ----------------------------------------------------------------------------- step 1: data
# The filters read the two score tables in scores/, the outputs of our data-selection models (scripts/score_glide.py
# with fastino/GLiDE-9B on all 64 FineMath shards; scripts/score_sft_less.py with a d8 anchor model on TinyGSM). The
# repository keeps the rows at or above the strictest threshold used here (top 20% / top 50%), which gives the same
# selection as the full tables.
if ! done_ data; then
    python -m scripts.prepare_data --config configs/data/final.json --num-workers "$DATA_WORKERS"
    python -m scripts.prepare_data --rl
    mark data
fi

# ----------------------------------------------------------------------------- step 2: tokenizer (fixed)
[ -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ] || python -m scripts.tok_train

# ----------------------------------------------------------------------------- step 3: pretraining, 2 stages
if ! done_ pt1; then
    $LAUNCH scripts.base_train $SEP "${ARCH[@]}" "${OPT[@]}" --mixture="$S1_MIX" --num-iterations="$S1_STEPS" \
        --warmup-steps=40 --warmdown-ratio=0.0 --final-lr-frac=1.0 --eval-every=500 \
        --model-tag="${TAG}_s1" --run="$(run s1)"
    mark pt1
fi
if ! done_ pt2; then
    $LAUNCH scripts.base_train $SEP --init-from="${TAG}_s1" --load-optimizer=1 "${OPT[@]}" --mixture="$S2_MIX" \
        --num-iterations="$S2_STEPS" --warmup-steps=0 --warmdown-ratio=1.0 --final-lr-frac=0.0 --eval-every=250 \
        --model-tag="$TAG" --run="$(run s2)"
    mark pt2
fi

# ----------------------------------------------------------------------------- step 4: SFT, 2 stages
if ! done_ sft1; then
    python -m scripts.chat_sft --source=base --model-tag="$TAG" --output-tag="${TAG}_sft_s1" --mixture="$SFT1_MIX" \
        --init-lr-frac=0.25 --warmdown-ratio=0.5 --final-lr-frac=0.32 --load-optimizer=0 --num-iterations="$SFT1_ITERS" \
        --eval-every=200 --val-every=0 --save-every=-1 --run="$(run sft1)"
    mark sft1
fi
if ! done_ sft2; then
    python -m scripts.chat_sft --source=sft --model-tag="${TAG}_sft_s1" --output-tag="${TAG}_sft" --mixture="$SFT2_MIX" \
        --init-lr-frac=0.08 --warmdown-ratio=0.8 --final-lr-frac=0.0 --load-optimizer=0 \
        --eval-every=200 --val-every=0 --save-every=-1 --run="$(run sft2)"
    python -m scripts.evaluate --model "sft:${TAG}_sft" --output "results/${TAG}_sft.json"
    mark sft2
fi

# ----------------------------------------------------------------------------- step 5: RL
if ! done_ rl; then
    python -m scripts.chat_rl --model-tag="${TAG}_sft" --output-tag="${TAG}_rl" \
        --math-tokens="$RL_MATH" --code-tokens="$RL_CODE" --save-every=25 --run="$(run rl)"
    mark rl
fi

# ----------------------------------------------------------------------------- step 6: validation of every RL checkpoint
for f in "$NANOCHAT_BASE_DIR/chatrl_checkpoints/${TAG}_rl"/model_*.pt; do
    st=$((10#$(basename "$f" .pt | sed 's/^model_//')))
    [ -f "results/${TAG}_rl_step$st.json" ] || python -m scripts.evaluate --model "rl:${TAG}_rl:$st" --output "results/${TAG}_rl_step$st.json"
done
if [ -z "$RL_STEP" ]; then
    RL_STEP=$(python - "$TAG" <<'EOF'
import glob, json, re, sys
scores = {int(re.search(r"_step(\d+)\.json$", p).group(1)): json.load(open(p))["summary"]["final_score"]
          for p in glob.glob(f"results/{sys.argv[1]}_rl_step*.json")}
print(min(scores, key=lambda s: (-scores[s], s)))  # best validation score, earliest step on ties
EOF
)
fi
echo "=== [$TAG] packaging RL step $RL_STEP ==="

# ----------------------------------------------------------------------------- step 7: packaging
python -m scripts.make_submission --model "rl:${TAG}_rl:$RL_STEP" --runner runs/experiment.sh \
    --data-card configs/data_card.json --out "$OUT"
python -m scripts.evaluate --submission "$OUT"
