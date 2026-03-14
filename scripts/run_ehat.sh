#!/usr/bin/env bash
set -euo pipefail

ABLATION="${ABLATION:-stage_a_fixed}"
BACKBONE_MODEL="${BACKBONE_MODEL:-modern-125m}"
TRAIN_BIN="${TRAIN_BIN:-data/fineweb10B/fineweb_train_*.bin}"
VAL_BIN="${VAL_BIN:-data/fineweb10B/fineweb_val_*.bin}"
OUTPUT_DIR="${OUTPUT_DIR:-logs/ehat}"
SEQUENCE_LENGTH="${SEQUENCE_LENGTH:-1024}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-8}"
TOTAL_BATCH_SIZE="${TOTAL_BATCH_SIZE:-64}"
NUM_ITERATIONS="${NUM_ITERATIONS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-3e-4}"
WARMUP_ITERS="${WARMUP_ITERS:-0}"
WARMDOWN_ITERS="${WARMDOWN_ITERS:-200}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
OPTIMIZER="${OPTIMIZER:-adamw}"
BUCKET_EXITS="${BUCKET_EXITS:-}"
DRAFT_BUCKETS="${DRAFT_BUCKETS:-}"
LATENT_DIM="${LATENT_DIM:-0}"
PACKET_DIM="${PACKET_DIM:-128}"
EVENT_DIM="${EVENT_DIM:-256}"
EVENT_TIME_DIM="${EVENT_TIME_DIM:-32}"
MAX_HORIZON="${MAX_HORIZON:-4}"
CONTEXT_HORIZON="${CONTEXT_HORIZON:-8}"
EVENT_THRESHOLD="${EVENT_THRESHOLD:-0.5}"
MTP_HORIZON="${MTP_HORIZON:-4}"
TEACHER_FORCE_START="${TEACHER_FORCE_START:-1.0}"
TEACHER_FORCE_END="${TEACHER_FORCE_END:-0.3}"
STOCHASTIC_DEPTH_MAX_PROB="${STOCHASTIC_DEPTH_MAX_PROB:-0.1}"
ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-0}"
VAL_LOSS_EVERY="${VAL_LOSS_EVERY:-250}"
VAL_MAX_STEPS="${VAL_MAX_STEPS:-20}"
SAVE_EVERY="${SAVE_EVERY:-0}"
WANDB="${WANDB:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-ehat}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_TAGS="${WANDB_TAGS:-}"
WANDB_MODE="${WANDB_MODE:-online}"
CONTEXT_TARGET_MODE="${CONTEXT_TARGET_MODE:-proxy}"
CONTEXT_ORACLE_FRACTION="${CONTEXT_ORACLE_FRACTION:-0.0}"
CONTEXT_ORACLE_MAX_SAMPLES="${CONTEXT_ORACLE_MAX_SAMPLES:-0}"
CONTEXT_ORACLE_HORIZON="${CONTEXT_ORACLE_HORIZON:-8}"
CONTEXT_ORACLE_CHUNK_SIZE="${CONTEXT_ORACLE_CHUNK_SIZE:-16}"
CONTEXT_ORACLE_REPLAY_CAPACITY="${CONTEXT_ORACLE_REPLAY_CAPACITY:-0}"
CONTEXT_ORACLE_REPLAY_BATCH_SIZE="${CONTEXT_ORACLE_REPLAY_BATCH_SIZE:-0}"
CONTEXT_ORACLE_REPLAY_REFRESH_EVERY="${CONTEXT_ORACLE_REPLAY_REFRESH_EVERY:-0}"
CONTEXT_ORACLE_REPLAY_WEIGHT="${CONTEXT_ORACLE_REPLAY_WEIGHT:-1.0}"
AUX_LOSS_FRACTION="${AUX_LOSS_FRACTION:-0.25}"
AUX_LOSS_MAX_SAMPLES="${AUX_LOSS_MAX_SAMPLES:-0}"
ROLLOUT_ROW_CHUNK_SIZE="${ROLLOUT_ROW_CHUNK_SIZE:-256}"
DETACH_AUX_BACKBONE="${DETACH_AUX_BACKBONE:-0}"
AUX_WARMUP_STEPS="${AUX_WARMUP_STEPS:-0}"
LAMBDA_EXIT="${LAMBDA_EXIT:-}"
LAMBDA_SELF="${LAMBDA_SELF:-}"
LAMBDA_SPEC="${LAMBDA_SPEC:-}"
LAMBDA_STATE="${LAMBDA_STATE:-}"
LAMBDA_OV="${LAMBDA_OV:-}"
LAMBDA_UTILITY="${LAMBDA_UTILITY:-}"
LAMBDA_VERT="${LAMBDA_VERT:-}"
LAMBDA_PKT="${LAMBDA_PKT:-}"
LAMBDA_MTP="${LAMBDA_MTP:-}"
INIT_FROM_CHECKPOINT="${INIT_FROM_CHECKPOINT:-}"
FREEZE_BACKBONE="${FREEZE_BACKBONE:-0}"
BACKBONE_LR_FACTOR="${BACKBONE_LR_FACTOR:-1.0}"
INIT_FROM_HF="${INIT_FROM_HF:-}"
COMPILE_MODEL="${COMPILE_MODEL:-0}"
QK_NORM="${QK_NORM:-}"
ACTIVATION="${ACTIVATION:-}"
POSITION_EMBEDDING_TYPE="${POSITION_EMBEDDING_TYPE:-}"
NORM_TYPE="${NORM_TYPE:-}"
MUON_LR_FACTOR="${MUON_LR_FACTOR:-0.1}"
MUON_MOMENTUM="${MUON_MOMENTUM:-0.95}"
TORCHRUN="${TORCHRUN:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

ARGS=(
  --ablation "$ABLATION"
  --backbone-model "$BACKBONE_MODEL"
  --train-bin "$TRAIN_BIN"
  --val-bin "$VAL_BIN"
  --output-dir "$OUTPUT_DIR"
  --sequence-length "$SEQUENCE_LENGTH"
  --device-batch-size "$DEVICE_BATCH_SIZE"
  --total-batch-size "$TOTAL_BATCH_SIZE"
  --num-iterations "$NUM_ITERATIONS"
  --learning-rate "$LEARNING_RATE"
  --warmup-iters "$WARMUP_ITERS"
  --warmdown-iters "$WARMDOWN_ITERS"
  --weight-decay "$WEIGHT_DECAY"
  --optimizer "$OPTIMIZER"
  --packet-dim "$PACKET_DIM"
  --event-dim "$EVENT_DIM"
  --event-time-dim "$EVENT_TIME_DIM"
  --max-horizon "$MAX_HORIZON"
  --context-horizon "$CONTEXT_HORIZON"
  --event-threshold "$EVENT_THRESHOLD"
  --mtp-horizon "$MTP_HORIZON"
  --teacher-force-start "$TEACHER_FORCE_START"
  --teacher-force-end "$TEACHER_FORCE_END"
  --stochastic-depth-max-prob "$STOCHASTIC_DEPTH_MAX_PROB"
  --val-loss-every "$VAL_LOSS_EVERY"
  --val-max-steps "$VAL_MAX_STEPS"
  --save-every "$SAVE_EVERY"
  --muon-lr-factor "$MUON_LR_FACTOR"
  --muon-momentum "$MUON_MOMENTUM"
  --wandb-project "$WANDB_PROJECT"
  --wandb-entity "$WANDB_ENTITY"
  --wandb-name "$WANDB_NAME"
  --wandb-tags "$WANDB_TAGS"
  --wandb-mode "$WANDB_MODE"
  --context-target-mode "$CONTEXT_TARGET_MODE"
  --context-oracle-fraction "$CONTEXT_ORACLE_FRACTION"
  --context-oracle-max-samples "$CONTEXT_ORACLE_MAX_SAMPLES"
  --context-oracle-horizon "$CONTEXT_ORACLE_HORIZON"
  --context-oracle-chunk-size "$CONTEXT_ORACLE_CHUNK_SIZE"
  --context-oracle-replay-capacity "$CONTEXT_ORACLE_REPLAY_CAPACITY"
  --context-oracle-replay-batch-size "$CONTEXT_ORACLE_REPLAY_BATCH_SIZE"
  --context-oracle-replay-refresh-every "$CONTEXT_ORACLE_REPLAY_REFRESH_EVERY"
  --context-oracle-replay-weight "$CONTEXT_ORACLE_REPLAY_WEIGHT"
  --aux-loss-fraction "$AUX_LOSS_FRACTION"
  --aux-loss-max-samples "$AUX_LOSS_MAX_SAMPLES"
  --rollout-row-chunk-size "$ROLLOUT_ROW_CHUNK_SIZE"
)

if [[ "$ACTIVATION_CHECKPOINTING" == "1" ]]; then
  ARGS+=(--activation-checkpointing)
fi

if [[ -n "$BUCKET_EXITS" ]]; then
  ARGS+=(--bucket-exits "$BUCKET_EXITS")
fi
if [[ -n "$DRAFT_BUCKETS" ]]; then
  ARGS+=(--draft-buckets "$DRAFT_BUCKETS")
fi
if [[ "$LATENT_DIM" != "0" ]]; then
  ARGS+=(--latent-dim "$LATENT_DIM")
fi
if [[ -n "$INIT_FROM_CHECKPOINT" ]]; then
  ARGS+=(--init-from-checkpoint "$INIT_FROM_CHECKPOINT")
fi
if [[ "$FREEZE_BACKBONE" == "1" ]]; then
  ARGS+=(--freeze-backbone)
fi
if [[ "$BACKBONE_LR_FACTOR" != "1.0" ]]; then
  ARGS+=(--backbone-lr-factor "$BACKBONE_LR_FACTOR")
fi
if [[ -n "$INIT_FROM_HF" ]]; then
  ARGS+=(--init-from-hf "$INIT_FROM_HF")
fi
for lvar in EXIT SELF SPEC STATE OV UTILITY VERT PKT MTP; do
  lval_var="LAMBDA_${lvar}"
  lval="${!lval_var}"
  if [[ -n "$lval" ]]; then
    lname=$(echo "$lvar" | tr '[:upper:]' '[:lower:]')
    ARGS+=(--lambda-${lname} "$lval")
  fi
done
if [[ "$COMPILE_MODEL" == "1" ]]; then
  ARGS+=(--compile-model)
fi
if [[ "$DETACH_AUX_BACKBONE" == "1" ]]; then
  ARGS+=(--detach-aux-backbone)
fi
if [[ "$AUX_WARMUP_STEPS" != "0" ]]; then
  ARGS+=(--aux-warmup-steps "$AUX_WARMUP_STEPS")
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

if [[ "$TORCHRUN" == "1" ]]; then
  torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" train_ehat.py "${ARGS[@]}" "$@"
else
  python train_ehat.py "${ARGS[@]}" "$@"
fi
