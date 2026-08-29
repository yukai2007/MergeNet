#!/usr/bin/env bash
set -Eeuo pipefail

TEST_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${TEST_DIR}/.." && pwd)
SUBMITTER="${ROOT_DIR}/scripts/submit_formal_matrix_slurm.sh"
FAKE_SBATCH="${TEST_DIR}/fixtures/fake_sbatch.sh"
FAKE_SLURM_COMMAND="${TEST_DIR}/fixtures/fake_slurm_command.sh"
SBATCH_TEMPLATE="${ROOT_DIR}/scripts/pretrain_imagenet_slurm.sbatch"
TMP_BASE="${TMPDIR:-/tmp}"
TEST_TMP=$(mktemp -d "${TMP_BASE%/}/mergenet-matrix-submit.XXXXXX")

cleanup() {
  if [[ -n "${TEST_TMP:-}" && -d "${TEST_TMP}" \
        && "${TEST_TMP}" == "${TMP_BASE%/}"/mergenet-matrix-submit.* ]]; then
    rm -rf -- "${TEST_TMP}"
  fi
}
trap cleanup EXIT

fail() {
  printf '[matrix-submit-test][FAIL] %s\n' "$*" >&2
  exit 1
}

# The enclosing preflight necessarily exports the real ImageNet/output paths.
# A default submitter dry-run must still exercise its portable placeholders,
# so isolate this contract check from caller-owned launch paths.
dry_output=$(env -u DATA_DIR -u OUTPUT_DIR bash "${SUBMITTER}" 2>&1) \
  || fail 'default dry-run failed'
dry_count=$(grep -c '^\[matrix-submit\]\[DRY-RUN\]' <<< "${dry_output}")
[[ "${dry_count}" -eq 10 ]] || fail "dry-run printed ${dry_count}, expected 10 commands"
grep -Fq '/path/to/imagenet' <<< "${dry_output}" \
  || fail 'dry-run did not use an explicit portable dataset placeholder'
grep -Fq 'nothing submitted' <<< "${dry_output}" \
  || fail 'dry-run did not state its non-mutating status'
grep -Fq 'WAVE=all has no concurrency cap' <<< "${dry_output}" \
  || fail 'all-matrix dry-run did not disclose its unconstrained scheduler concurrency'

assert_wave() {
  local wave="$1"
  local expected_count="$2"
  shift 2
  local output names actual_name
  output=$(env -u DATA_DIR -u OUTPUT_DIR WAVE="${wave}" bash "${SUBMITTER}" 2>&1) \
    || fail "WAVE=${wave} dry-run failed"
  [[ "$(grep -c '^\[matrix-submit\]\[DRY-RUN\]' <<< "${output}")" -eq "${expected_count}" ]] \
    || fail "WAVE=${wave} did not print ${expected_count} commands"
  names=$(sed -nE 's/.*RUN_NAME=([^ ]+).*/\1/p' <<< "${output}")
  [[ "$(wc -l <<< "${names}")" -eq "${expected_count}" ]] \
    || fail "WAVE=${wave} run identities could not be parsed"
  for actual_name in "$@"; do
    grep -Fxq "${actual_name}" <<< "${names}" \
      || fail "WAVE=${wave} omitted ${actual_name}"
  done
}

assert_wave 1 4 \
  mn_l2_spatial_r3__seed42 mn_l2_global__seed42 \
  deit_dense__seed42 mn_l2_flat_w8__seed42
assert_wave 2 4 \
  mn_l2_spatial_r3__seed43 mn_l2_spatial_r3__seed44 \
  mn_l2_global__seed43 mn_l2_global__seed44
assert_wave 3 2 deit_dense__seed43 deit_dense__seed44

invalid_wave_output=''
if invalid_wave_output=$(WAVE=0 bash "${SUBMITTER}" 2>&1); then
  fail 'invalid WAVE value was accepted'
fi
grep -Fq 'WAVE must be 1, 2, 3, or all' <<< "${invalid_wave_output}" \
  || fail "invalid WAVE failed for the wrong reason: ${invalid_wave_output}"

invalid_output=''
if invalid_output=$(EXECUTE=yes bash "${SUBMITTER}" 2>&1); then
  fail 'invalid EXECUTE value was accepted'
fi
grep -Fq 'EXECUTE must be 0 or 1' <<< "${invalid_output}" \
  || fail "invalid EXECUTE failed for the wrong reason: ${invalid_output}"

mkdir -p "${TEST_TMP}/imagenet" "${TEST_TMP}/outputs"
capture="${TEST_TMP}/sbatch.tsv"
: > "${capture}"
execute_output=$(
  EXECUTE=1 \
  DATA_DIR="${TEST_TMP}/imagenet" \
  OUTPUT_DIR="${TEST_TMP}/outputs" \
  NODES=2 \
  GPUS_PER_NODE=8 \
  CPUS_PER_TASK=48 \
  TIME_LIMIT=6-12:00:00 \
  SBATCH_PARTITION=paper-gpu \
  SBATCH_EXTRA_ARGS='--exclusive --comment=contract-test' \
  SBATCH_BIN="${FAKE_SBATCH}" \
  CAPTURE_FILE="${capture}" \
  bash "${SUBMITTER}" 2>&1
) || fail 'explicit matrix submission through fake sbatch failed'

[[ "$(wc -l < "${capture}")" -eq 10 ]] \
  || fail 'EXECUTE=1 did not invoke sbatch exactly 10 times'
[[ "$(cut -f1 "${capture}" | LC_ALL=C sort -u | wc -l)" -eq 10 ]] \
  || fail 'formal RUN_NAME values are not unique'
[[ "$(cut -f2 "${capture}" | LC_ALL=C sort -u | tr '\n' ' ')" == '42 43 44 ' ]] \
  || fail 'formal seeds were not derived from config identity'
grep -Fq $'mn_l2_spatial_r3__seed43\t43\t' "${capture}" \
  || fail 'primary seed-43 config was not submitted with matching identity'
grep -Fq -- '--nodes=2' "${capture}" || fail 'NODES was not forwarded to sbatch'
grep -Fq -- '--gpus-per-node=8' "${capture}" || fail 'GPUS_PER_NODE was not forwarded'
grep -Fq -- '--partition=paper-gpu' "${capture}" || fail 'site partition was not forwarded'
grep -Fq -- '--comment=contract-test' "${capture}" || fail 'site extra args were not forwarded'
[[ "$(grep -o -- '--job-name=[^ ]*' "${capture}" | LC_ALL=C sort -u | wc -l)" -eq 10 ]] \
  || fail 'formal jobs did not receive 10 distinct scheduler job names'
grep -Fq -- '--job-name=mn_l2_spatial_r3__seed43' "${capture}" \
  || fail 'scheduler job name does not match the formal run identity'
grep -Fq 'submitted 10/10 independent formal jobs for WAVE=all' <<< "${execute_output}" \
  || fail 'submitter did not report complete submission'

# The intended 32-GPU first tranche is four genuinely separate one-node,
# eight-GPU sbatch calls, not one 32-GPU distributed training job.
wave_capture="${TEST_TMP}/sbatch-wave1.tsv"
: > "${wave_capture}"
WAVE=1 EXECUTE=1 \
DATA_DIR="${TEST_TMP}/imagenet" OUTPUT_DIR="${TEST_TMP}/outputs" \
NODES=1 GPUS_PER_NODE=8 SBATCH_BIN="${FAKE_SBATCH}" \
CAPTURE_FILE="${wave_capture}" bash "${SUBMITTER}" >/dev/null \
  || fail 'WAVE=1 fake submission failed'
[[ "$(wc -l < "${wave_capture}")" -eq 4 ]] \
  || fail 'WAVE=1 did not invoke four independent sbatch jobs'
[[ "$(grep -c -- '--nodes=1' "${wave_capture}")" -eq 4 ]] \
  || fail 'WAVE=1 jobs were not all single-node jobs'
[[ "$(grep -c -- '--gpus-per-node=8' "${wave_capture}")" -eq 4 ]] \
  || fail 'WAVE=1 jobs were not all eight-GPU jobs'

# Execute the sbatch template itself with a fake srun. This guards the critical
# dispatch edge: TRAIN_CONFIG must select the generic guarded launcher, while
# an unset TRAIN_CONFIG must retain the canonical wrapper.
mkdir -p "${TEST_TMP}/fake-bin"
ln -s "${FAKE_SLURM_COMMAND}" "${TEST_TMP}/fake-bin/srun"
ln -s "${FAKE_SLURM_COMMAND}" "${TEST_TMP}/fake-bin/scontrol"
srun_capture="${TEST_TMP}/srun-config.txt"
template_output=$( \
  PATH="${TEST_TMP}/fake-bin:${PATH}" \
  SRUN_CAPTURE_FILE="${srun_capture}" \
  SLURM_JOB_ID=1234 SLURM_RESTART_COUNT=7 \
  SLURM_NNODES=1 SLURM_JOB_NODELIST=fake-node-0 \
  DATA_DIR="${TEST_TMP}/imagenet" OUTPUT_DIR="${TEST_TMP}/outputs" \
  TRAIN_CONFIG="${ROOT_DIR}/configs/formal/mn_l2_global__seed43.yaml" \
  RUN_NAME=mn_l2_global__seed43 SEED=43 MASTER_ADDR=fake-node-0 \
  bash "${SBATCH_TEMPLATE}" 2>&1
) || fail 'Slurm template failed with an explicit TRAIN_CONFIG'
grep -Fq 'launch_id=slurm-1234' <<< "${template_output}" \
  || fail 'Slurm requeue did not retain a stable shared launch identity'
grep -Fq "train_imagenet_300e.sh ${ROOT_DIR}/configs/formal/mn_l2_global__seed43.yaml" \
  "${srun_capture}" \
  || fail 'Slurm template did not dispatch TRAIN_CONFIG to the guarded generic launcher'
if grep -Fq 'pretrain_imagenet_300e.sh' "${srun_capture}"; then
  fail 'Slurm template ignored TRAIN_CONFIG and dispatched the canonical wrapper'
fi

canonical_capture="${TEST_TMP}/srun-canonical.txt"
PATH="${TEST_TMP}/fake-bin:${PATH}" \
SRUN_CAPTURE_FILE="${canonical_capture}" \
SLURM_JOB_ID=1235 SLURM_NNODES=1 SLURM_JOB_NODELIST=fake-node-0 \
DATA_DIR="${TEST_TMP}/imagenet" OUTPUT_DIR="${TEST_TMP}/outputs" \
TRAIN_CONFIG= RUN_NAME=canonical SEED=42 MASTER_ADDR=fake-node-0 \
bash "${SBATCH_TEMPLATE}" >/dev/null \
  || fail 'Slurm template failed without TRAIN_CONFIG'
grep -Fq 'pretrain_imagenet_300e.sh' "${canonical_capture}" \
  || fail 'Slurm template default no longer dispatches the canonical wrapper'

printf 'FORMAL_MATRIX_SUBMIT_TEST_PASS\n'
