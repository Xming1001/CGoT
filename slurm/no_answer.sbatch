#!/usr/bin/env bash
#SBATCH --job-name=bl-cron-na-e5
#SBATCH --time=5-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"
teacher_budget "${1:-}" "${2:-}"
root="$stage/derived"
out="$root/primary"
mkdir -p "$out"
exec 9>"$out/cron.lock"
flock -n 9 || exit 1
test -s "$root/derived_audit.json"
test ! -e "$root/review/cron.primary.json"
test "$(wc -l < "$root/cron.sft.jsonl")" -eq 72
"$PYTHON_BIN" -u -B -m bi_layer_agent.sft_data_gen "${teacher_args[@]}" \
    --tempr1-dir "$root" --dataset cron --split train --resume --seed 20261216 \
    --target 72 --attempts 72 --hard-samples 3 --easy-samples 2 --output "$out/cron.jsonl"
