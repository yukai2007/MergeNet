#!/usr/bin/env bash
# Canonical two-node example. Any #SBATCH line can be overridden by sbatch CLI.
# Keep exactly one launcher task per node: torchrun creates the GPU workers.
#SBATCH --job-name=mn-r3-in1k
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=7-00:00:00

set -Eeuo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
PRETRAIN="${SCRIPT_DIR}/pretrain_imagenet_300e.sh"
TRAIN_LAUNCHER="${SCRIPT_DIR}/train_imagenet_300e.sh"

die() { printf '[slurm-entry][FATAL] %s\n' "$*" >&2; exit 2; }

[[ -n "${SLURM_JOB_ID:-}" ]] || die 'submit this file with sbatch'
[[ -n "${SLURM_NNODES:-}" ]] || die 'SLURM_NNODES is unavailable'
[[ -n "${SLURM_JOB_NODELIST:-}" ]] || die 'SLURM_JOB_NODELIST is unavailable'
[[ -n "${DATA_DIR:-}" ]] || die 'export DATA_DIR before sbatch'
[[ -n "${OUTPUT_DIR:-}" ]] || die 'export OUTPUT_DIR before sbatch'
[[ -r "${PRETRAIN}" ]] || die "canonical pretrain wrapper is missing: ${PRETRAIN}"
[[ -r "${TRAIN_LAUNCHER}" ]] || die "training launcher is missing: ${TRAIN_LAUNCHER}"
command -v scontrol >/dev/null 2>&1 || die 'scontrol is unavailable'
command -v srun >/dev/null 2>&1 || die 'srun is unavailable'

MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | sed -n '1p')}"
[[ -n "${MASTER_ADDR}" ]] || die 'failed to resolve MASTER_ADDR'

if [[ -z "${MASTER_PORT:-}" ]]; then
  numeric_job_id=${SLURM_JOB_ID%%_*}
  [[ "${numeric_job_id}" =~ ^[0-9]+$ ]] \
    || die 'set MASTER_PORT explicitly for a non-numeric Slurm job ID'
  MASTER_PORT=$((15000 + numeric_job_id % 40000))
fi

export LAUNCH_MODE=slurm
export MASTER_ADDR MASTER_PORT
# Keep the identity stable across a Slurm requeue. If preemption happens before
# the first checkpoint, the fresh launcher may safely reuse only log files with
# this exact job identity; a different job still fails the stale-directory gate.
export LAUNCH_ID="${LAUNCH_ID:-slurm-${SLURM_JOB_ID}}"
export RDZV_ID="${RDZV_ID:-${LAUNCH_ID}}"
export RUN_NAME="${RUN_NAME:-in1k300_mergenet_l2_spatial_r3_seed${SEED:-42}}"
export RESUME="${RESUME:-auto}"

ENTRYPOINT="${PRETRAIN}"
ENTRY_ARGS=()
if [[ -n "${TRAIN_CONFIG:-}" ]]; then
  config_path="${TRAIN_CONFIG}"
  if [[ ! -f "${config_path}" && -f "${ROOT_DIR}/${config_path}" ]]; then
    config_path="${ROOT_DIR}/${config_path}"
  fi
  [[ -f "${config_path}" ]] || die "TRAIN_CONFIG does not exist: ${TRAIN_CONFIG}"
  ENTRYPOINT="${TRAIN_LAUNCHER}"
  ENTRY_ARGS=("${config_path}")
fi

printf '[slurm-entry] nodes=%s master=%s:%s launch_id=%s run=%s\n' \
  "${SLURM_NNODES}" "${MASTER_ADDR}" "${MASTER_PORT}" "${LAUNCH_ID}" "${RUN_NAME}"

# One shell per node; each shell invokes torchrun for all GPUs visible on that
# node. --kill-on-bad-exit propagates a node-local preflight/training failure to
# the whole Slurm step.
srun \
  --nodes="${SLURM_NNODES}" \
  --ntasks="${SLURM_NNODES}" \
  --ntasks-per-node=1 \
  --kill-on-bad-exit=1 \
  --label \
  bash "${ENTRYPOINT}" "${ENTRY_ARGS[@]}"
