#!/usr/bin/env bash
set -euo pipefail

TRAIN_BIN="${TRAIN_BIN:-data/fineweb10B/fineweb_train_*.bin}"
VAL_BIN="${VAL_BIN:-data/fineweb10B/fineweb_val_*.bin}"
BACKBONE_MODEL="${BACKBONE_MODEL:-modern-125m}"
CHECKPOINT="${CHECKPOINT:-}"
INIT_FROM_HF="${INIT_FROM_HF:-}"
OUTPUT_DIR="${OUTPUT_DIR:-logs/stage0}"
SEQUENCE_LENGTH="${SEQUENCE_LENGTH:-1024}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-4}"
BUCKET_EXITS="${BUCKET_EXITS:-}"
QK_NORM="${QK_NORM:-}"
ACTIVATION="${ACTIVATION:-}"
POSITION_EMBEDDING_TYPE="${POSITION_EMBEDDING_TYPE:-}"
NORM_TYPE="${NORM_TYPE:-}"
STOCHASTIC_DEPTH_MAX_PROB="${STOCHASTIC_DEPTH_MAX_PROB:-0.0}"
SELF_BATCHES="${SELF_BATCHES:-8}"
PROBE_TRAIN_STEPS="${PROBE_TRAIN_STEPS:-200}"
PROBE_EVAL_BATCHES="${PROBE_EVAL_BATCHES:-8}"
PROBE_HIDDEN_DIM="${PROBE_HIDDEN_DIM:-1024}"
PROBE_LR="${PROBE_LR:-1e-3}"
ORACLE_BATCHES="${ORACLE_BATCHES:-4}"
ORACLE_HORIZON="${ORACLE_HORIZON:-8}"
ORACLE_GAMMA="${ORACLE_GAMMA:-1.0}"
ORACLE_MAX_SAMPLES="${ORACLE_MAX_SAMPLES:-256}"
ORACLE_CHUNK_SIZE="${ORACLE_CHUNK_SIZE:-16}"
DRAFT_HORIZONS="${DRAFT_HORIZONS:-1,2,4}"
WANDB="${WANDB:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-ehat}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_TAGS="${WANDB_TAGS:-}"
WANDB_MODE="${WANDB_MODE:-online}"

ARGS=(
  --train-bin "$TRAIN_BIN"
  --val-bin "$VAL_BIN"
  --backbone-model "$BACKBONE_MODEL"
  --output-dir "$OUTPUT_DIR"
  --sequence-length "$SEQUENCE_LENGTH"
  --device-batch-size "$DEVICE_BATCH_SIZE"
  --stochastic-depth-max-prob "$STOCHASTIC_DEPTH_MAX_PROB"
  --self-batches "$SELF_BATCHES"
  --probe-train-steps "$PROBE_TRAIN_STEPS"
  --probe-eval-batches "$PROBE_EVAL_BATCHES"
  --probe-hidden-dim "$PROBE_HIDDEN_DIM"
  --probe-lr "$PROBE_LR"
  --oracle-batches "$ORACLE_BATCHES"
  --oracle-horizon "$ORACLE_HORIZON"
  --oracle-gamma "$ORACLE_GAMMA"
  --oracle-max-samples "$ORACLE_MAX_SAMPLES"
  --oracle-chunk-size "$ORACLE_CHUNK_SIZE"
  --draft-horizons "$DRAFT_HORIZONS"
  --wandb-project "$WANDB_PROJECT"
  --wandb-entity "$WANDB_ENTITY"
  --wandb-name "$WANDB_NAME"
  --wandb-tags "$WANDB_TAGS"
  --wandb-mode "$WANDB_MODE"
)

if [[ -n "$CHECKPOINT" ]]; then
  ARGS+=(--checkpoint "$CHECKPOINT")
fi
if [[ -n "$INIT_FROM_HF" ]]; then
  ARGS+=(--init-from-hf "$INIT_FROM_HF")
fi
if [[ -n "$BUCKET_EXITS" ]]; then
  ARGS+=(--bucket-exits "$BUCKET_EXITS")
fi
if [[ "$WANDB" == "1" ]]; then
  ARGS+=(--wandb)
fi
if [[ -n "$QK_NORM" ]]; then
  case "$QK_NORM" in
    1|true|True|TRUE|yes|YES) ARGS+=(--qk-norm) ;;
    0|false|False|FALSE|no|NO) ARGS+=(--no-qk-norm) ;;
    *) echo "Unsupported QK_NORM value: $QK_NORM" >&2; exit 1 ;;
  esac
fi
if [[ -n "$ACTIVATION" ]]; then
  ARGS+=(--activation "$ACTIVATION")
fi
if [[ -n "$POSITION_EMBEDDING_TYPE" ]]; then
  ARGS+=(--position-embedding-type "$POSITION_EMBEDDING_TYPE")
fi
if [[ -n "$NORM_TYPE" ]]; then
  ARGS+=(--norm-type "$NORM_TYPE")
fi

python stage0_diagnostics.py "${ARGS[@]}" "$@"
