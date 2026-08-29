#!/usr/bin/env bash
set -Eeuo pipefail

output=''
experiment=''
args=("$@")
for ((index = 0; index < ${#args[@]}; index++)); do
  case "${args[index]}" in
    --output)
      output="${args[index + 1]:-}"
      index=$((index + 1))
      ;;
    --experiment)
      experiment="${args[index + 1]:-}"
      index=$((index + 1))
      ;;
  esac
done

[[ -n "${output}" && -n "${experiment}" ]] || {
  printf '[fake-torchrun][FATAL] output/experiment arguments are required\n' >&2
  exit 2
}

run_dir="${output%/}/${experiment}"
mkdir -p "${run_dir}"
printf 'fake checkpoint for launcher contract\n' > "${run_dir}/last.pth.tar"
printf 'epoch,eval_top1\n%s,78.5\n' "${FAKE_FINAL_EPOCH:-299}" > "${run_dir}/summary.csv"
printf '[fake-torchrun] wrote epoch %s\n' "${FAKE_FINAL_EPOCH:-299}"
exit "${FAKE_TORCHRUN_EXIT_CODE:-0}"
