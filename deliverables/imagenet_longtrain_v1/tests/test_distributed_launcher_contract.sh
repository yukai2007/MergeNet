#!/usr/bin/env bash
# Pure shell contract test: no torch import, dataset scan, GPU, or torchrun.
set -Eeuo pipefail

TEST_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${TEST_DIR}/.." && pwd)
LAUNCHER="${ROOT_DIR}/scripts/train_imagenet_300e.sh"
PRETRAIN="${ROOT_DIR}/scripts/pretrain_imagenet_300e.sh"
CONFIG="${ROOT_DIR}/configs/mergenet_l2_spatial_r3.yaml"
FAKE_TORCHRUN="${TEST_DIR}/fixtures/fake_torchrun.sh"
FAKE_CHECKPOINT_VERIFIER="${TEST_DIR}/fixtures/fake_checkpoint_verifier.py"
REAL_PYTHON=$(command -v python) \
  || { printf '[distributed-launcher-test][FAIL] python is not on PATH\n' >&2; exit 1; }
TMP_BASE="${TMPDIR:-/tmp}"
TEST_TMP=$(mktemp -d "${TMP_BASE%/}/mergenet-distributed-launcher.XXXXXX")

cleanup() {
  if [[ -n "${TEST_TMP:-}" && -d "${TEST_TMP}" \
        && "${TEST_TMP}" == "${TMP_BASE%/}"/mergenet-distributed-launcher.* ]]; then
    rm -rf -- "${TEST_TMP}"
  fi
}
trap cleanup EXIT

fail() {
  printf '[distributed-launcher-test][FAIL] %s\n' "$*" >&2
  exit 1
}

invoke() {
  env \
    DATA_DIR="${TEST_TMP}/imagenet" \
    OUTPUT_DIR="${TEST_TMP}/outputs" \
    RUN_NAME=contract_run \
    SEED=43 \
    GPUS= \
    CUDA_VISIBLE_DEVICES= \
    NPROC_PER_NODE=8 \
    NNODES= \
    NODE_RANK= \
    MASTER_ADDR= \
    MASTER_PORT= \
    LAUNCH_ID= \
    RDZV_ID= \
    LAUNCH_MODE=standalone \
    SLURM_JOB_ID= \
    SLURM_NNODES= \
    SLURM_NODEID= \
    SLURM_NTASKS= \
    SLURM_LOCALID= \
    SLURM_JOB_NODELIST= \
    GLOBAL_BATCH=1024 \
    MAX_MICRO_BATCH=64 \
    BATCH_SIZE= \
    UPDATE_FREQ= \
    VAL_BATCH_SIZE= \
    RESUME=none \
    RUN_PREFLIGHT=0 \
    DRY_RUN=1 \
    PYTHON_BIN=true \
    TORCHRUN_BIN=true \
    CHECKPOINT_VERIFIER= \
    "$@"
}

standalone=$(invoke bash "${LAUNCHER}" "${CONFIG}" 2>&1) \
  || fail 'standalone dry-run failed'
grep -Fq 'nnodes=1, node_rank=0, workers(local)=8, world_size=8' <<< "${standalone}" \
  || fail "standalone topology was not resolved: ${standalone}"
grep -Fq 'batch/GPU=64, update_freq=2, effective_global_batch=1024, seed=43' <<< "${standalone}" \
  || fail 'standalone exact global batch was not resolved'
grep -q -- '--standalone --nnodes 1 --nproc-per-node 8' <<< "${standalone}" \
  || fail 'standalone torchrun command is missing guarded topology arguments'
grep -q -- '--seed 43' <<< "${standalone}" || fail 'dedicated seed was not forwarded'
[[ ! -e "${TEST_TMP}/outputs" ]] || fail 'DRY_RUN unexpectedly created output state'

seed_from_config=$(invoke \
  SEED= RUN_NAME=seed_from_config \
  bash "${LAUNCHER}" "${ROOT_DIR}/configs/formal/mn_l2_spatial_r3__seed44.yaml" 2>&1) \
  || fail 'config-owned seed dry-run failed'
grep -q -- '--seed 44' <<< "${seed_from_config}" \
  || fail 'launcher did not inherit seed 44 from the selected formal config'

# Every registered formal job uses one eight-GPU process group and the exact
# 64 x 8 x 2 = 1,024 optimization schedule.  Exercise all ten configs, not
# just the primary R3 wrapper, so a baseline-specific config cannot silently
# drift to a different batch/seed identity.
formal_count=0
for formal_config in "${ROOT_DIR}"/configs/formal/*.yaml; do
  formal_run=$(basename "${formal_config}" .yaml)
  formal_seed=${formal_run##*__seed}
  formal_output=$(invoke \
    SEED= RUN_NAME="${formal_run}" \
    bash "${LAUNCHER}" "${formal_config}" 2>&1) \
    || fail "formal launcher dry-run failed: ${formal_run}"
  grep -Fq 'workers(local)=8, world_size=8' <<< "${formal_output}" \
    || fail "formal job is not one eight-GPU run: ${formal_run}"
  grep -Fq 'batch/GPU=64, update_freq=2, effective_global_batch=1024' \
    <<< "${formal_output}" \
    || fail "formal job batch schedule drifted: ${formal_run}"
  grep -q -- "--seed ${formal_seed}" <<< "${formal_output}" \
    || fail "formal job seed does not match its config identity: ${formal_run}"
  grep -q -- "--experiment ${formal_run}" <<< "${formal_output}" \
    || fail "formal job run identity was not forwarded: ${formal_run}"
  formal_count=$((formal_count + 1))
done
[[ "${formal_count}" -eq 10 ]] \
  || fail "formal launcher contract exercised ${formal_count} configs, expected 10"

multinode=$(invoke \
  LAUNCH_MODE=multinode NNODES=2 NODE_RANK=1 \
  MASTER_ADDR=trainer-01 MASTER_PORT=29400 LAUNCH_ID=paper-a1 \
  bash "${LAUNCHER}" "${CONFIG}" 2>&1) \
  || fail 'manual multi-node dry-run failed'
grep -Fq 'nnodes=2, node_rank=1, workers(local)=8, world_size=16' <<< "${multinode}" \
  || fail 'manual multi-node world size was not resolved'
grep -Fq 'batch/GPU=64, update_freq=1, effective_global_batch=1024' <<< "${multinode}" \
  || fail 'multi-node batch schedule did not use total world size'
grep -q -- '--node-rank 1 --nproc-per-node 8 --rdzv-backend c10d' <<< "${multinode}" \
  || fail 'multi-node torchrun command is missing node/rendezvous arguments'
grep -q -- '--rdzv-endpoint trainer-01:29400 --rdzv-id paper-a1 --max-restarts 0' <<< "${multinode}" \
  || fail 'multi-node rendezvous contract drifted'

slurm=$(invoke \
  LAUNCH_MODE=slurm SLURM_JOB_ID=9876 SLURM_NNODES=2 SLURM_NODEID=1 \
  SLURM_NTASKS=2 SLURM_LOCALID=0 MASTER_ADDR=slurm-node-0 \
  bash "${LAUNCHER}" "${CONFIG}" 2>&1) \
  || fail 'Slurm environment dry-run failed'
grep -Fq 'mode=slurm, launch_id=slurm-9876' <<< "${slurm}" \
  || fail 'Slurm launch ID was not derived'
grep -Fq 'nnodes=2, node_rank=1, workers(local)=8, world_size=16' <<< "${slurm}" \
  || fail 'Slurm topology was not mapped'

# A peer node can open its log before this node reaches the run-directory
# guard. Logs carrying the exact same shared launch ID are safe and idempotent.
mkdir -p "${TEST_TMP}/outputs/race_contract"
touch "${TEST_TMP}/outputs/race_contract/launcher_shared-a1_node0_20260827_120000.log"
race_output=$(invoke \
  RUN_NAME=race_contract LAUNCH_MODE=multinode NNODES=2 NODE_RANK=1 \
  MASTER_ADDR=trainer-01 LAUNCH_ID=shared-a1 \
  bash "${LAUNCHER}" "${CONFIG}" 2>&1) \
  || fail 'same-launch multi-node log race was rejected'
grep -Fq 'launch_id=shared-a1' <<< "${race_output}" \
  || fail 'same-launch race did not preserve launch identity'

expect_failure() {
  local label="$1"
  local needle="$2"
  shift 2
  local output=''
  if output=$(invoke "$@" 2>&1); then
    fail "${label} was accepted"
  fi
  grep -Fq -- "${needle}" <<< "${output}" \
    || fail "${label} failed for the wrong reason: ${output}"
}

expect_failure missing_multinode_id 'requires one shared LAUNCH_ID' \
  LAUNCH_MODE=multinode NNODES=2 NODE_RANK=0 MASTER_ADDR=trainer-01 \
  bash "${LAUNCHER}" "${CONFIG}"

expect_failure inconsistent_global_batch 'expected GLOBAL_BATCH=1024' \
  BATCH_SIZE=32 UPDATE_FREQ=1 \
  bash "${LAUNCHER}" "${CONFIG}"

expect_failure nondivisible_global_batch 'must be divisible by WORLD_SIZE=12' \
  LAUNCH_MODE=multinode NNODES=2 NODE_RANK=0 NPROC_PER_NODE=6 \
  MASTER_ADDR=trainer-01 LAUNCH_ID=paper-a2 \
  bash "${LAUNCHER}" "${CONFIG}"

expect_failure partial_optimizer_update 'would add a partial optimizer update' \
  LAUNCH_MODE=standalone NPROC_PER_NODE=2 \
  bash "${LAUNCHER}" "${CONFIG}"

expect_failure padded_validation 'would pad the 50000-image validation set' \
  LAUNCH_MODE=multinode NNODES=4 NODE_RANK=0 NPROC_PER_NODE=8 \
  MASTER_ADDR=trainer-01 LAUNCH_ID=paper-a3 \
  bash "${LAUNCHER}" "${CONFIG}"

expect_failure changed_batch_without_lr 'pass an intentional --lr override' \
  GLOBAL_BATCH=512 \
  bash "${LAUNCHER}" "${CONFIG}"

scaled=$(invoke GLOBAL_BATCH=512 bash "${LAUNCHER}" "${CONFIG}" --lr 2.5e-4 2>&1) \
  || fail 'intentional global-batch/LR override was rejected'
grep -Fq 'batch/GPU=64, update_freq=1, effective_global_batch=512' <<< "${scaled}" \
  || fail 'scaled protocol did not preserve exact effective batch'

expect_failure slurm_multiple_tasks_per_node 'exactly one launcher task per node' \
  LAUNCH_MODE=slurm SLURM_JOB_ID=9876 SLURM_NNODES=2 SLURM_NODEID=0 \
  SLURM_NTASKS=4 SLURM_LOCALID=0 MASTER_ADDR=slurm-node-0 \
  bash "${LAUNCHER}" "${CONFIG}"

expect_failure slurm_gpu_override 'do not set GPUS in Slurm mode' \
  LAUNCH_MODE=slurm SLURM_JOB_ID=9876 SLURM_NNODES=2 SLURM_NODEID=0 \
  SLURM_NTASKS=2 SLURM_LOCALID=0 MASTER_ADDR=slurm-node-0 GPUS=0,1 \
  bash "${LAUNCHER}" "${CONFIG}"

canonical=$(invoke bash "${PRETRAIN}" 2>&1) \
  || fail 'canonical wrapper dry-run failed'
grep -Fq "config=${CONFIG}" <<< "${canonical}" \
  || fail 'canonical wrapper did not select true-2D R3 sparse config'

# Exercise the post-torchrun completion contract without importing torch.
complete_output=$(invoke \
  DRY_RUN=0 RUN_NAME=complete_contract RESUME=none \
  PYTHON_BIN="${REAL_PYTHON}" TORCHRUN_BIN="${FAKE_TORCHRUN}" \
  CHECKPOINT_VERIFIER="${FAKE_CHECKPOINT_VERIFIER}" \
  bash "${LAUNCHER}" "${CONFIG}" 2>&1) \
  || fail 'epoch-299 fake run did not satisfy completion verification'
grep -Fq 'completion verified: final_epoch=299' <<< "${complete_output}" \
  || fail 'full completion verifier did not acknowledge epoch 299'
grep -Fq 'FAKE_CHECKPOINT_VERIFY_PASS expected_epoch=299' <<< "${complete_output}" \
  || fail 'completion did not invoke full checkpoint verification for epoch 299'
[[ -s "${TEST_TMP}/outputs/complete_contract/last.pth.tar" ]] \
  || fail 'completion contract did not preserve last.pth.tar'

incomplete_output=''
if incomplete_output=$(invoke \
  DRY_RUN=0 RUN_NAME=incomplete_contract RESUME=none FAKE_FINAL_EPOCH=298 \
  PYTHON_BIN="${REAL_PYTHON}" TORCHRUN_BIN="${FAKE_TORCHRUN}" \
  CHECKPOINT_VERIFIER="${FAKE_CHECKPOINT_VERIFIER}" \
  bash "${LAUNCHER}" "${CONFIG}" 2>&1); then
  fail 'clean torchrun exit with final epoch 298 was accepted'
fi
grep -Fq 'incomplete run: final summary epoch is 298, expected 299' <<< "${incomplete_output}" \
  || fail "incomplete completion failed for the wrong reason: ${incomplete_output}"

fractional_output=''
if fractional_output=$(invoke \
  DRY_RUN=0 RUN_NAME=fractional_contract RESUME=none FAKE_FINAL_EPOCH=299.9 \
  PYTHON_BIN="${REAL_PYTHON}" TORCHRUN_BIN="${FAKE_TORCHRUN}" \
  CHECKPOINT_VERIFIER="${FAKE_CHECKPOINT_VERIFIER}" \
  bash "${LAUNCHER}" "${CONFIG}" 2>&1); then
  fail 'clean torchrun exit with fractional final epoch 299.9 was accepted'
fi
grep -Fq 'epoch is not an exact integer: 299.9' <<< "${fractional_output}" \
  || fail "fractional completion failed for the wrong reason: ${fractional_output}"

# Dry-run reports resume intent without loading hundreds of MB. A real launch
# must reject even an existing regular file when it is not a valid torch archive.
mkdir -p "${TEST_TMP}/outputs/corrupt_resume"
printf 'truncated checkpoint\n' > "${TEST_TMP}/outputs/corrupt_resume/last.pth.tar"
resume_plan=$(invoke RUN_NAME=corrupt_resume RESUME=auto \
  bash "${LAUNCHER}" "${CONFIG}" 2>&1) \
  || fail 'resume dry-run planning unexpectedly failed'
grep -Fq 'auto-resume selected:' <<< "${resume_plan}" \
  || fail 'auto resume did not select last.pth.tar'

corrupt_output=''
if corrupt_output=$(invoke \
  DRY_RUN=0 RUN_NAME=corrupt_resume RESUME=auto \
  PYTHON_BIN="${REAL_PYTHON}" TORCHRUN_BIN="${FAKE_TORCHRUN}" \
  bash "${LAUNCHER}" "${CONFIG}" 2>&1); then
  fail 'corrupt last.pth.tar was accepted for a real resume'
fi
grep -Fq 'resume checkpoint is not a PyTorch zip archive' <<< "${corrupt_output}" \
  || fail "corrupt resume failed for the wrong reason: ${corrupt_output}"

printf 'DISTRIBUTED_LAUNCHER_CONTRACT_TEST_PASS\n'
