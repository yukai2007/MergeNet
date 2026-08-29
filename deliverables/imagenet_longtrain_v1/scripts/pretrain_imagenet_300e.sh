#!/usr/bin/env bash
set -Eeuo pipefail

# Canonical paper-scale ImageNet-1K pretraining entrypoint. The fixed model
# protocol is MergeNet-L2 with true 2-D Euclidean R=3 sparse DTEM matching.
# Delegate topology, global-batch validation, resume, and preflight to the
# guarded launcher.
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
LAUNCHER="${SCRIPT_DIR}/train_imagenet_300e.sh"
CONFIG="${ROOT_DIR}/configs/mergenet_l2_spatial_r3.yaml"

die() { printf '[pretrain-launcher][FATAL] %s\n' "$*" >&2; exit 2; }

[[ -r "${LAUNCHER}" ]] || die "audited launcher is missing: ${LAUNCHER}"
[[ -f "${CONFIG}" ]] || die "canonical protocol is missing: ${CONFIG}"

exec bash "${LAUNCHER}" "${CONFIG}" "$@"
