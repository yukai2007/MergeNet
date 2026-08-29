#!/usr/bin/env bash
set -Eeuo pipefail

case "$(basename "$0")" in
  scontrol)
    printf 'fake-node-0\n'
    ;;
  srun)
    : "${SRUN_CAPTURE_FILE:?SRUN_CAPTURE_FILE is required}"
    printf '%q ' "$@" > "${SRUN_CAPTURE_FILE}"
    printf '\n' >> "${SRUN_CAPTURE_FILE}"
    ;;
  *)
    printf '[fake-slurm-command][FATAL] unexpected command name: %s\n' "$0" >&2
    exit 2
    ;;
esac
