#!/usr/bin/env bash
set -Eeuo pipefail
: "${CAPTURE_FILE:?CAPTURE_FILE is required}"
printf '%s\t%s\t%s\t%s\t' \
  "${RUN_NAME:-}" "${SEED:-}" "${TRAIN_CONFIG:-}" "${RESUME:-}" \
  >> "${CAPTURE_FILE}"
printf '%q ' "$@" >> "${CAPTURE_FILE}"
printf '\n' >> "${CAPTURE_FILE}"
printf 'Submitted batch job %s\n' "$((1000 + ${SEED:-0}))"
