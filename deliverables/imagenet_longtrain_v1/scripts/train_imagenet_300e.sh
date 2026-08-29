#!/usr/bin/env bash
set -Eeuo pipefail
umask 002

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
cd "${ROOT_DIR}"

info() { printf '[launcher] %s\n' "$*"; }
warn() { printf '[launcher][WARN] %s\n' "$*" >&2; }
die() { printf '[launcher][FATAL] %s\n' "$*" >&2; exit 2; }
is_positive_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
is_nonnegative_int() { [[ "$1" =~ ^[0-9]+$ ]]; }
is_positive_number() {
  [[ "$1" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] \
    && ! [[ "$1" =~ ^(0+([.]0*)?|[.]0+)([eE][+-]?[0-9]+)?$ ]]
}

GPU_VISIBILITY_HELPER="${SCRIPT_DIR}/gpu_visibility.sh"
[[ -r "${GPU_VISIBILITY_HELPER}" ]] \
  || die "GPU visibility helper is missing: ${GPU_VISIBILITY_HELPER}"
# shellcheck source=gpu_visibility.sh
source "${GPU_VISIBILITY_HELPER}"

CONFIG="${1:-${ROOT_DIR}/configs/mergenet_l2_spatial_r3.yaml}"
if [[ $# -gt 0 ]]; then
  shift
fi
EXTRA_ARGS=("$@")
if [[ ! -f "${CONFIG}" && -f "${ROOT_DIR}/${CONFIG}" ]]; then
  CONFIG="${ROOT_DIR}/${CONFIG}"
fi
[[ -f "${CONFIG}" ]] || die "config not found: ${CONFIG}"
CONFIG=$(cd "$(dirname "${CONFIG}")" && pwd)/$(basename "${CONFIG}")

# Keep the post-YAML override surface deliberately narrow. Scientific identity,
# topology, paths, batch schedule, seed, and resume state have dedicated,
# validated interfaces below.
lr_override_seen=0
extra_index=0
while (( extra_index < ${#EXTRA_ARGS[@]} )); do
  arg="${EXTRA_ARGS[extra_index]}"
  case "${arg}" in
    --lr)
      (( extra_index + 1 < ${#EXTRA_ARGS[@]} )) || die '--lr requires a numeric value'
      lr_override="${EXTRA_ARGS[extra_index + 1]}"
      is_positive_number "${lr_override}" \
        || die "--lr requires a positive numeric value; got ${lr_override}"
      lr_override_seen=1
      extra_index=$((extra_index + 2))
      ;;
    --lr=*)
      lr_override="${arg#--lr=}"
      is_positive_number "${lr_override}" \
        || die "--lr requires a positive numeric value; got ${lr_override}"
      lr_override_seen=1
      extra_index=$((extra_index + 1))
      ;;
    --prefetcher)
      extra_index=$((extra_index + 1))
      ;;
    *)
      die "unsupported extra argument: ${arg}; only --lr and --prefetcher may override the audited config"
      ;;
  esac
done

[[ -n "${DATA_DIR:-}" ]] || die 'DATA_DIR is required'
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs}"
config_seed=$(sed -nE 's/^seed:[[:space:]]*"?([0-9]+)"?[[:space:]]*$/\1/p' "${CONFIG}" | tail -n 1)
[[ -n "${config_seed}" ]] || die "config must contain one non-negative integer seed: ${CONFIG}"
SEED="${SEED:-${config_seed}}"
is_nonnegative_int "${SEED}" || die "SEED must be a non-negative integer; got ${SEED}"

variant=$(basename "${CONFIG}")
variant=${variant%.yaml}
variant=${variant%.yml}
RUN_NAME="${RUN_NAME:-in1k300_${variant}_seed${SEED}}"
[[ "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
  || die 'RUN_NAME must start with a letter or digit and contain only letters, digits, dot, underscore, and hyphen'

# Launch modes:
#   standalone: one node, torchrun --standalone
#   multinode:  explicit NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT
#   slurm:      one srun launcher task per node; map the common Slurm env
LAUNCH_MODE="${LAUNCH_MODE:-auto}"
case "${LAUNCH_MODE}" in
  auto)
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
      LAUNCH_MODE=slurm
    elif [[ -n "${NNODES:-}" && "${NNODES}" != 1 ]]; then
      LAUNCH_MODE=multinode
    else
      LAUNCH_MODE=standalone
    fi
    ;;
  standalone|multinode|slurm) ;;
  *) die "LAUNCH_MODE must be auto, standalone, multinode, or slurm; got ${LAUNCH_MODE}" ;;
esac

case "${LAUNCH_MODE}" in
  standalone)
    [[ -z "${NNODES:-}" || "${NNODES}" == 1 ]] \
      || die "standalone mode requires NNODES=1; got ${NNODES}"
    [[ -z "${NODE_RANK:-}" || "${NODE_RANK}" == 0 ]] \
      || die "standalone mode requires NODE_RANK=0; got ${NODE_RANK}"
    NNODES=1
    NODE_RANK=0
    ;;
  multinode)
    NNODES="${NNODES:-}"
    NODE_RANK="${NODE_RANK:-}"
    is_positive_int "${NNODES}" || die 'multinode mode requires positive NNODES'
    is_nonnegative_int "${NODE_RANK}" || die 'multinode mode requires non-negative NODE_RANK'
    (( NODE_RANK < NNODES )) || die "NODE_RANK=${NODE_RANK} must be smaller than NNODES=${NNODES}"
    [[ -n "${MASTER_ADDR:-}" ]] || die 'multinode mode requires MASTER_ADDR'
    ;;
  slurm)
    [[ -n "${SLURM_JOB_ID:-}" ]] || die 'slurm mode requires SLURM_JOB_ID'
    [[ -n "${SLURM_NNODES:-}" ]] || die 'slurm mode requires SLURM_NNODES'
    [[ -n "${SLURM_NODEID:-}" ]] || die 'slurm mode requires SLURM_NODEID'
    NNODES="${NNODES:-${SLURM_NNODES}}"
    NODE_RANK="${NODE_RANK:-${SLURM_NODEID}}"
    is_positive_int "${NNODES}" || die "invalid Slurm NNODES=${NNODES}"
    is_nonnegative_int "${NODE_RANK}" || die "invalid Slurm NODE_RANK=${NODE_RANK}"
    (( NODE_RANK < NNODES )) || die "Slurm NODE_RANK=${NODE_RANK} must be smaller than NNODES=${NNODES}"
    if [[ -n "${SLURM_NTASKS:-}" && "${SLURM_NTASKS}" != "${NNODES}" ]]; then
      die "Slurm launch requires exactly one launcher task per node: SLURM_NTASKS=${SLURM_NTASKS}, NNODES=${NNODES}"
    fi
    if [[ -n "${SLURM_LOCALID:-}" && "${SLURM_LOCALID}" != 0 ]]; then
      die "Slurm launch requires one launcher task per node (SLURM_LOCALID must be 0)"
    fi
    [[ -z "${GPUS:-}" ]] \
      || die 'do not set GPUS in Slurm mode; use the CUDA_VISIBLE_DEVICES assigned by Slurm'
    if [[ -z "${MASTER_ADDR:-}" ]]; then
      command -v scontrol >/dev/null 2>&1 \
        || die 'MASTER_ADDR is unset and scontrol is unavailable'
      [[ -n "${SLURM_JOB_NODELIST:-}" ]] \
        || die 'MASTER_ADDR is unset and SLURM_JOB_NODELIST is unavailable'
      MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | sed -n '1p')
      [[ -n "${MASTER_ADDR}" ]] || die 'could not resolve the first Slurm hostname as MASTER_ADDR'
    fi
    ;;
esac

configure_gpu_visibility || exit $?

PYTHON_BIN="${PYTHON_BIN:-python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
CHECKPOINT_VERIFIER="${CHECKPOINT_VERIFIER:-${SCRIPT_DIR}/verify_resume_checkpoint.py}"
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "python executable not found: ${PYTHON_BIN}"
command -v "${TORCHRUN_BIN}" >/dev/null 2>&1 || die "torchrun executable not found: ${TORCHRUN_BIN}"
[[ -f "${CHECKPOINT_VERIFIER}" ]] \
  || die "checkpoint verifier is missing: ${CHECKPOINT_VERIFIER}"

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  NPROC_PER_NODE=$("${PYTHON_BIN}" - <<'PY'
import torch
print(torch.cuda.device_count())
PY
  )
fi
is_positive_int "${NPROC_PER_NODE}" \
  || die "NPROC_PER_NODE must be a positive integer; got ${NPROC_PER_NODE}"
WORLD_SIZE=$((NNODES * NPROC_PER_NODE))

MASTER_PORT="${MASTER_PORT:-29500}"
is_positive_int "${MASTER_PORT}" || die "MASTER_PORT must be a positive integer; got ${MASTER_PORT}"
(( MASTER_PORT <= 65535 )) || die "MASTER_PORT must be <= 65535; got ${MASTER_PORT}"

if [[ "${LAUNCH_MODE}" == standalone ]]; then
  LAUNCH_ID="${LAUNCH_ID:-local-$(date +%Y%m%d-%H%M%S)-$$}"
else
  LAUNCH_ID="${LAUNCH_ID:-}"
  if [[ -z "${LAUNCH_ID}" && "${LAUNCH_MODE}" == slurm ]]; then
    LAUNCH_ID="slurm-${SLURM_JOB_ID}"
  fi
  [[ -n "${LAUNCH_ID}" ]] \
    || die 'multinode mode requires one shared LAUNCH_ID on every node'
fi
[[ "${LAUNCH_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
  || die 'LAUNCH_ID must start with a letter or digit and contain only letters, digits, dot, underscore, and hyphen'
RDZV_ID="${RDZV_ID:-${LAUNCH_ID}}"
[[ "${RDZV_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
  || die 'RDZV_ID contains unsupported characters'

GLOBAL_BATCH="${GLOBAL_BATCH:-1024}"
MAX_MICRO_BATCH="${MAX_MICRO_BATCH:-64}"
is_positive_int "${GLOBAL_BATCH}" || die "GLOBAL_BATCH must be a positive integer; got ${GLOBAL_BATCH}"
is_positive_int "${MAX_MICRO_BATCH}" || die "MAX_MICRO_BATCH must be a positive integer; got ${MAX_MICRO_BATCH}"

if [[ -n "${BATCH_SIZE:-}" ]]; then
  is_positive_int "${BATCH_SIZE}" || die "BATCH_SIZE must be a positive integer; got ${BATCH_SIZE}"
fi
if [[ -n "${UPDATE_FREQ:-}" ]]; then
  is_positive_int "${UPDATE_FREQ}" || die "UPDATE_FREQ must be a positive integer; got ${UPDATE_FREQ}"
fi

if [[ -n "${BATCH_SIZE:-}" && -n "${UPDATE_FREQ:-}" ]]; then
  effective_batch=$((BATCH_SIZE * WORLD_SIZE * UPDATE_FREQ))
  [[ "${effective_batch}" -eq "${GLOBAL_BATCH}" ]] \
    || die "BATCH_SIZE*WORLD_SIZE*UPDATE_FREQ=${effective_batch}, expected GLOBAL_BATCH=${GLOBAL_BATCH}"
elif [[ -n "${BATCH_SIZE:-}" ]]; then
  denominator=$((BATCH_SIZE * WORLD_SIZE))
  (( GLOBAL_BATCH % denominator == 0 )) \
    || die "GLOBAL_BATCH=${GLOBAL_BATCH} is not divisible by BATCH_SIZE*WORLD_SIZE=${denominator}"
  UPDATE_FREQ=$((GLOBAL_BATCH / denominator))
elif [[ -n "${UPDATE_FREQ:-}" ]]; then
  denominator=$((WORLD_SIZE * UPDATE_FREQ))
  (( GLOBAL_BATCH % denominator == 0 )) \
    || die "GLOBAL_BATCH=${GLOBAL_BATCH} is not divisible by WORLD_SIZE*UPDATE_FREQ=${denominator}"
  BATCH_SIZE=$((GLOBAL_BATCH / denominator))
else
  (( GLOBAL_BATCH % WORLD_SIZE == 0 )) \
    || die "GLOBAL_BATCH=${GLOBAL_BATCH} must be divisible by WORLD_SIZE=${WORLD_SIZE}"
  per_worker_effective=$((GLOBAL_BATCH / WORLD_SIZE))
  UPDATE_FREQ=$(((per_worker_effective + MAX_MICRO_BATCH - 1) / MAX_MICRO_BATCH))
  while (( UPDATE_FREQ <= per_worker_effective && per_worker_effective % UPDATE_FREQ != 0 )); do
    UPDATE_FREQ=$((UPDATE_FREQ + 1))
  done
  (( UPDATE_FREQ <= per_worker_effective )) || die 'could not derive an exact accumulation schedule'
  BATCH_SIZE=$((per_worker_effective / UPDATE_FREQ))
fi

effective_batch=$((BATCH_SIZE * WORLD_SIZE * UPDATE_FREQ))
[[ "${effective_batch}" -eq "${GLOBAL_BATCH}" ]] || die 'internal effective-batch validation failed'
(( BATCH_SIZE <= MAX_MICRO_BATCH )) \
  || die "derived micro-batch ${BATCH_SIZE} exceeds MAX_MICRO_BATCH=${MAX_MICRO_BATCH}; set an exact safe schedule"
if [[ "${GLOBAL_BATCH}" -ne 1024 && "${lr_override_seen}" -ne 1 ]]; then
  die 'GLOBAL_BATCH differs from the 1024 protocol; pass an intentional --lr override'
fi

# create_loader uses a padded DistributedSampler followed by a drop-last train
# loader. Reject a final partial accumulation group: otherwise world sizes 1/2
# perform 1252 optimizer steps while the registered 4/8/16-GPU schedules do
# 1251, despite sharing the same nominal global batch.
EXPECTED_TRAIN_IMAGES="${EXPECTED_TRAIN_IMAGES:-1281167}"
is_positive_int "${EXPECTED_TRAIN_IMAGES}" \
  || die "EXPECTED_TRAIN_IMAGES must be a positive integer; got ${EXPECTED_TRAIN_IMAGES}"
per_rank_train_samples=$(((EXPECTED_TRAIN_IMAGES + WORLD_SIZE - 1) / WORLD_SIZE))
train_microsteps=$((per_rank_train_samples / BATCH_SIZE))
(( train_microsteps > 0 )) || die 'training topology produces zero full micro-batches per rank'
(( train_microsteps % UPDATE_FREQ == 0 )) \
  || die "train microsteps/rank=${train_microsteps} is not divisible by UPDATE_FREQ=${UPDATE_FREQ}; this topology would add a partial optimizer update (canonical world sizes: 4/8/16)"
optimizer_steps_per_epoch=$((train_microsteps / UPDATE_FREQ))

# timm 0.9's distributed validation sampler pads when the validation set is
# not divisible by WORLD_SIZE. That would count repeated images in the paper
# metric. Keep the delivered protocol exact; use more parallel runs instead of
# a topology that pads ImageNet-1K validation.
EXPECTED_VAL_IMAGES="${EXPECTED_VAL_IMAGES:-50000}"
is_positive_int "${EXPECTED_VAL_IMAGES}" \
  || die "EXPECTED_VAL_IMAGES must be a positive integer; got ${EXPECTED_VAL_IMAGES}"
(( EXPECTED_VAL_IMAGES % WORLD_SIZE == 0 )) \
  || die "WORLD_SIZE=${WORLD_SIZE} would pad the ${EXPECTED_VAL_IMAGES}-image validation set; use a paper topology (world size 4/8/16)"

RUN_DIR="${OUTPUT_DIR%/}/${RUN_NAME}"
RESUME="${RESUME:-auto}"
RESUME_ARGS=()
RESUME_CHECKPOINT=''

is_checkpoint_or_model_artifact() {
  local name="${1,,}"
  case "${name}" in
    *.pth*|*.pt|*.pt.*|*.ckpt*|*.safetensors*|checkpoint-*|model_best*|last*) return 0 ;;
    *) return 1 ;;
  esac
}

guard_fresh_run_dir() {
  local launch_kind="$1"
  local entry name
  local has_entries=0
  local only_launcher_logs=1

  if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
    [[ -d "${RUN_DIR}" && ! -L "${RUN_DIR}" ]] \
      || die "run path exists but is not a regular directory: ${RUN_DIR}"
  else
    return 0
  fi

  while IFS= read -r -d '' entry; do
    has_entries=1
    name=${entry##*/}
    if is_checkpoint_or_model_artifact "${name}"; then
      die "refusing ${launch_kind} run: checkpoint/model artifact exists in ${RUN_DIR}: ${name}"
    fi
    if [[ -L "${entry}" || ! -f "${entry}" || "${name}" != launcher_*.log ]]; then
      only_launcher_logs=0
      die "refusing ${launch_kind} run: only top-level regular launcher_*.log files may be reused; found ${name}"
    fi
    # Concurrent launchers from the same multi-node launch may arrive after a
    # peer has opened its node log. A stale launch ID still needs explicit opt-in.
    if [[ "${name}" != "launcher_${LAUNCH_ID}_node"*.log ]]; then
      only_launcher_logs=0
    fi
  done < <(find "${RUN_DIR}" -mindepth 1 -maxdepth 1 -print0)

  if (( has_entries && ! only_launcher_logs )); then
    [[ "${ALLOW_EXISTING_RUN_DIR:-0}" == 1 ]] \
      || die "refusing ${launch_kind} run in a stale log-only directory: ${RUN_DIR}; set ALLOW_EXISTING_RUN_DIR=1 only after inspection"
    info "ALLOW_EXISTING_RUN_DIR=1 accepted stale launcher logs in ${RUN_DIR}"
  fi
}

case "${RESUME}" in
  auto)
    if [[ -f "${RUN_DIR}/last.pth.tar" ]]; then
      RESUME_CHECKPOINT="${RUN_DIR}/last.pth.tar"
      RESUME_ARGS=(--resume "${RESUME_CHECKPOINT}")
      info "auto-resume selected: ${RESUME_CHECKPOINT}"
    else
      guard_fresh_run_dir 'auto-without-last'
    fi
    ;;
  none|'')
    guard_fresh_run_dir scratch
    ;;
  *)
    [[ -f "${RESUME}" ]] || die "explicit RESUME checkpoint not found: ${RESUME}"
    RESUME=$(cd "$(dirname "${RESUME}")" && pwd)/$(basename "${RESUME}")
    RESUME_CHECKPOINT="${RESUME}"
    RESUME_ARGS=(--resume "${RESUME_CHECKPOINT}")
    ;;
esac

export OPENTOME_SKIP_OPTIONAL_NLP=1
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1

CMD=("${TORCHRUN_BIN}")
if [[ "${LAUNCH_MODE}" == standalone ]]; then
  CMD+=(--standalone --nnodes 1 --nproc-per-node "${NPROC_PER_NODE}")
else
  CMD+=(
    --nnodes "${NNODES}"
    --node-rank "${NODE_RANK}"
    --nproc-per-node "${NPROC_PER_NODE}"
    --rdzv-backend c10d
    --rdzv-endpoint "${MASTER_ADDR}:${MASTER_PORT}"
    --rdzv-id "${RDZV_ID}"
    --max-restarts 0
  )
fi
CMD+=(
  "${ROOT_DIR}/trainer/classification/in1k_trainer.py"
  --config "${CONFIG}"
  --data_dir "${DATA_DIR}"
  --train_split train
  --val_split val
  --batch_size "${BATCH_SIZE}"
  --update_freq "${UPDATE_FREQ}"
  --seed "${SEED}"
  --output "${OUTPUT_DIR}"
  --experiment "${RUN_NAME}"
  "${RESUME_ARGS[@]}"
)
if [[ -n "${VAL_BATCH_SIZE:-}" ]]; then
  is_positive_int "${VAL_BATCH_SIZE}" \
    || die "VAL_BATCH_SIZE must be a positive integer; got ${VAL_BATCH_SIZE}"
  CMD+=(--validation-batch-size "${VAL_BATCH_SIZE}")
fi
CMD+=("${EXTRA_ARGS[@]}")

info "mode=${LAUNCH_MODE}, launch_id=${LAUNCH_ID}, config=${CONFIG}"
info "run_dir=${RUN_DIR}"
info "nnodes=${NNODES}, node_rank=${NODE_RANK}, workers(local)=${NPROC_PER_NODE}, world_size=${WORLD_SIZE}"
info "batch/GPU=${BATCH_SIZE}, update_freq=${UPDATE_FREQ}, effective_global_batch=${effective_batch}, seed=${SEED}"
info "train_microsteps/rank=${train_microsteps}, optimizer_steps/epoch=${optimizer_steps_per_epoch}"
printf '[launcher] command:'
printf ' %q' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  info 'not starting training (DRY_RUN=1)'
  exit 0
fi

if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  info "verifying full-state resume checkpoint before preflight"
  "${PYTHON_BIN}" "${CHECKPOINT_VERIFIER}" \
    --checkpoint "${RESUME_CHECKPOINT}" \
    --config "${CONFIG}" \
    --seed "${SEED}" \
    --world-size "${WORLD_SIZE}" \
    --global-batch "${GLOBAL_BATCH}" \
    --run-name "${RUN_NAME}"
fi

if [[ "${RUN_PREFLIGHT:-1}" == 1 ]]; then
  preflight_skip_count="${SKIP_IMAGE_COUNT:-0}"
  if (( NODE_RANK != 0 )) && [[ "${PREFLIGHT_FULL_EVERY_NODE:-0}" != 1 ]]; then
    preflight_skip_count=1
  fi
  DATA_DIR="${DATA_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" \
    NPROC_PER_NODE="${NPROC_PER_NODE}" EXPECTED_WORLD_SIZE="${WORLD_SIZE}" \
    SKIP_IMAGE_COUNT="${preflight_skip_count}" \
    PYTHON_BIN="${PYTHON_BIN}" TORCHRUN_BIN="${TORCHRUN_BIN}" \
    bash "${SCRIPT_DIR}/preflight_imagenet.sh" "${CONFIG}"
else
  warn 'preflight disabled explicitly'
fi

if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then
  info 'not starting training (PREFLIGHT_ONLY=1)'
  exit 0
fi

mkdir -p "${RUN_DIR}"
[[ -w "${RUN_DIR}" ]] || die "run directory is not writable: ${RUN_DIR}"
LOG_FILE="${RUN_DIR}/launcher_${LAUNCH_ID}_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
info "streaming node ${NODE_RANK} log to ${LOG_FILE}"
"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"

# A clean torchrun exit must represent a complete 300-epoch run. This also
# catches the trainer's historical KeyboardInterrupt path, which can otherwise
# return zero after an incomplete epoch.
if (( NODE_RANK == 0 )) && [[ "${VERIFY_COMPLETE_ON_SUCCESS:-1}" == 1 ]]; then
  [[ -s "${RUN_DIR}/last.pth.tar" ]] || die 'torchrun exited cleanly but last.pth.tar is missing'
  [[ -s "${RUN_DIR}/summary.csv" ]] || die 'torchrun exited cleanly but summary.csv is missing'
  "${PYTHON_BIN}" - "${RUN_DIR}/summary.csv" <<'PY'
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
import sys

path = Path(sys.argv[1])
with path.open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
if not rows:
    raise SystemExit("summary.csv has no epoch rows")
try:
    epoch_value = Decimal(rows[-1]["epoch"])
    if not epoch_value.is_finite() or epoch_value != epoch_value.to_integral_value():
        raise ValueError(f"epoch is not an exact integer: {epoch_value}")
    last_epoch = int(epoch_value)
except (InvalidOperation, KeyError, TypeError, ValueError) as exc:
    raise SystemExit(f"cannot read final epoch from {path}: {exc}")
if last_epoch != 299:
    raise SystemExit(f"incomplete run: final summary epoch is {last_epoch}, expected 299")
print(f"[launcher] completion verified: final_epoch={last_epoch}, checkpoint={path.parent / 'last.pth.tar'}")
PY
  info 'verifying final checkpoint integrity and exact saved epoch'
  "${PYTHON_BIN}" "${CHECKPOINT_VERIFIER}" \
    --checkpoint "${RUN_DIR}/last.pth.tar" \
    --config "${CONFIG}" \
    --seed "${SEED}" \
    --world-size "${WORLD_SIZE}" \
    --global-batch "${GLOBAL_BATCH}" \
    --run-name "${RUN_NAME}" \
    --expected-epoch 299
fi
