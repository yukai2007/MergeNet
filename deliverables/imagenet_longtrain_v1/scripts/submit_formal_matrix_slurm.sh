#!/usr/bin/env bash
# Print or submit the preregistered 10-run ImageNet matrix as independent jobs.
# Safe default: no scheduler mutation unless EXECUTE=1 is explicit.
set -Eeuo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
FORMAL_DIR="${ROOT_DIR}/configs/formal"
SBATCH_TEMPLATE="${SCRIPT_DIR}/pretrain_imagenet_slurm.sbatch"

info() { printf '[matrix-submit] %s\n' "$*"; }
die() { printf '[matrix-submit][FATAL] %s\n' "$*" >&2; exit 2; }
is_positive_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
contains_control_character() { [[ "$1" == *$'\n'* || "$1" == *$'\r'* ]]; }

EXECUTE="${EXECUTE:-0}"
[[ "${EXECUTE}" == 0 || "${EXECUTE}" == 1 ]] \
  || die "EXECUTE must be 0 or 1; got ${EXECUTE}"

# A 32-GPU handoff is intentionally three scheduler waves of independent
# eight-GPU jobs.  ``all`` preserves the original 10-job interface, but does
# not impose a scheduler-side concurrency cap; use waves 1, 2, and 3 in order
# when the allocation/budget must never exceed 32 GPUs.
WAVE="${WAVE:-all}"
case "${WAVE}" in
  1|2|3|all) ;;
  *) die "WAVE must be 1, 2, 3, or all; got ${WAVE}" ;;
esac

NODES="${NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
CPUS_PER_TASK="${CPUS_PER_TASK:-64}"
TIME_LIMIT="${TIME_LIMIT:-7-00:00:00}"
is_positive_int "${NODES}" || die "NODES must be a positive integer; got ${NODES}"
is_positive_int "${GPUS_PER_NODE}" \
  || die "GPUS_PER_NODE must be a positive integer; got ${GPUS_PER_NODE}"
is_positive_int "${CPUS_PER_TASK}" \
  || die "CPUS_PER_TASK must be a positive integer; got ${CPUS_PER_TASK}"
[[ "${TIME_LIMIT}" =~ ^[0-9]+(-[0-9]{1,2})?:[0-9]{2}:[0-9]{2}$ ]] \
  || die "TIME_LIMIT must look like HH:MM:SS or D-HH:MM:SS; got ${TIME_LIMIT}"

DATA_VALUE="${DATA_DIR:-/path/to/imagenet}"
OUTPUT_VALUE="${OUTPUT_DIR:-/path/to/shared/output}"
for value_name in DATA_VALUE OUTPUT_VALUE; do
  value="${!value_name}"
  [[ -n "${value}" ]] || die "${value_name%_VALUE} must not be empty"
  contains_control_character "${value}" \
    && die "${value_name%_VALUE} must not contain newline characters"
done
if [[ "${EXECUTE}" == 1 ]]; then
  [[ -n "${DATA_DIR:-}" ]] || die 'DATA_DIR is required when EXECUTE=1'
  [[ -n "${OUTPUT_DIR:-}" ]] || die 'OUTPUT_DIR is required when EXECUTE=1'
fi

[[ -d "${FORMAL_DIR}" ]] || die "formal config directory is missing: ${FORMAL_DIR}"
[[ -r "${SBATCH_TEMPLATE}" ]] || die "Slurm template is missing: ${SBATCH_TEMPLATE}"

mapfile -t configs < <(find "${FORMAL_DIR}" -maxdepth 1 -type f -name '*.yaml' -print | LC_ALL=C sort)
[[ "${#configs[@]}" -eq 10 ]] \
  || die "formal matrix must contain exactly 10 YAML files; found ${#configs[@]}"

expected_names=(
  deit_dense__seed42.yaml
  deit_dense__seed43.yaml
  deit_dense__seed44.yaml
  mn_l2_flat_w8__seed42.yaml
  mn_l2_global__seed42.yaml
  mn_l2_global__seed43.yaml
  mn_l2_global__seed44.yaml
  mn_l2_spatial_r3__seed42.yaml
  mn_l2_spatial_r3__seed43.yaml
  mn_l2_spatial_r3__seed44.yaml
)
for index in "${!expected_names[@]}"; do
  [[ "$(basename "${configs[index]}")" == "${expected_names[index]}" ]] \
    || die "formal matrix identity mismatch at index ${index}"
done

case "${WAVE}" in
  1)
    selected_names=(
      mn_l2_spatial_r3__seed42.yaml
      mn_l2_global__seed42.yaml
      deit_dense__seed42.yaml
      mn_l2_flat_w8__seed42.yaml
    )
    ;;
  2)
    selected_names=(
      mn_l2_spatial_r3__seed43.yaml
      mn_l2_spatial_r3__seed44.yaml
      mn_l2_global__seed43.yaml
      mn_l2_global__seed44.yaml
    )
    ;;
  3)
    selected_names=(
      deit_dense__seed43.yaml
      deit_dense__seed44.yaml
    )
    ;;
  all)
    selected_names=("${expected_names[@]}")
    ;;
esac

declare -A config_by_name=()
for config in "${configs[@]}"; do
  config_by_name["$(basename "${config}")"]="${config}"
done
selected_configs=()
for selected_name in "${selected_names[@]}"; do
  [[ -n "${config_by_name[${selected_name}]:-}" ]] \
    || die "selected formal config is missing: ${selected_name}"
  selected_configs+=("${config_by_name[${selected_name}]}")
done
[[ "${#selected_configs[@]}" -eq "${#selected_names[@]}" ]] \
  || die "internal wave selection count mismatch for WAVE=${WAVE}"

SBATCH_BIN="${SBATCH_BIN:-sbatch}"
if [[ "${EXECUTE}" == 1 ]]; then
  command -v "${SBATCH_BIN}" >/dev/null 2>&1 \
    || die "sbatch executable not found: ${SBATCH_BIN}"
fi

SBATCH_ARGS=(
  --nodes="${NODES}"
  --ntasks-per-node=1
  --gpus-per-node="${GPUS_PER_NODE}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --time="${TIME_LIMIT}"
)
[[ -z "${SBATCH_PARTITION:-}" ]] || SBATCH_ARGS+=(--partition="${SBATCH_PARTITION}")
[[ -z "${SBATCH_ACCOUNT:-}" ]] || SBATCH_ARGS+=(--account="${SBATCH_ACCOUNT}")
[[ -z "${SBATCH_QOS:-}" ]] || SBATCH_ARGS+=(--qos="${SBATCH_QOS}")
[[ -z "${SBATCH_CONSTRAINT:-}" ]] || SBATCH_ARGS+=(--constraint="${SBATCH_CONSTRAINT}")
if [[ -n "${SBATCH_EXTRA_ARGS:-}" ]]; then
  # Intentionally no eval: site flags are whitespace-delimited argv elements.
  read -r -a extra_site_args <<< "${SBATCH_EXTRA_ARGS}"
  SBATCH_ARGS+=("${extra_site_args[@]}")
fi

print_command() {
  printf '[matrix-submit][DRY-RUN]'
  printf ' %q' \
    env \
    "DATA_DIR=$1" \
    "OUTPUT_DIR=$2" \
    "TRAIN_CONFIG=$3" \
    "RUN_NAME=$4" \
    "SEED=$5" \
    RESUME=auto \
    "${SBATCH_BIN}" \
    "${SBATCH_ARGS[@]}" \
    --job-name="$4" \
    "${SBATCH_TEMPLATE}"
  printf '\n'
}

submitted=0
info "selected WAVE=${WAVE}: ${#selected_configs[@]} independent job(s), ${NODES} node(s) x ${GPUS_PER_NODE} GPU(s) each"
if [[ "${WAVE}" == all ]]; then
  info 'WAVE=all has no concurrency cap; use WAVE=1, then 2, then 3 for a staged 32-GPU campaign'
fi
for config in "${selected_configs[@]}"; do
  filename=$(basename "${config}")
  run_name=${filename%.yaml}
  if [[ "${run_name}" =~ __seed([0-9]+)$ ]]; then
    seed="${BASH_REMATCH[1]}"
  else
    die "formal config name has no __seedN suffix: ${filename}"
  fi

  if [[ "${EXECUTE}" == 0 ]]; then
    print_command "${DATA_VALUE}" "${OUTPUT_VALUE}" "${config}" "${run_name}" "${seed}"
    continue
  fi

  info "submitting ${run_name} (${NODES} node(s) x ${GPUS_PER_NODE} GPU(s))"
  env \
    DATA_DIR="${DATA_VALUE}" \
    OUTPUT_DIR="${OUTPUT_VALUE}" \
    TRAIN_CONFIG="${config}" \
    RUN_NAME="${run_name}" \
    SEED="${seed}" \
    RESUME=auto \
    "${SBATCH_BIN}" "${SBATCH_ARGS[@]}" --job-name="${run_name}" "${SBATCH_TEMPLATE}"
  submitted=$((submitted + 1))
done

if [[ "${EXECUTE}" == 0 ]]; then
  info "printed ${#selected_configs[@]} command(s); nothing submitted (set EXECUTE=1 to submit)"
else
  info "submitted ${submitted}/${#selected_configs[@]} independent formal jobs for WAVE=${WAVE}"
fi
