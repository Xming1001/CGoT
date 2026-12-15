#!/usr/bin/env bash
#SBATCH --job-name=bl-cron-delta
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
out="$stage/delta"
mkdir -p "$out"
exec 8>"$stage/primary/cron.lock"
flock -n 8 || { echo 'Primary CRON is active'; exit 1; }
exec 9>"$out/cron.lock"
flock -n 9 || { echo 'CRON delta is active'; exit 1; }
test -s "$stage/review/cron.primary.json"
test ! -e "$stage/review/cron.delta.json"
"$PYTHON_BIN" -u -B -m bi_layer_agent.sft_data_gen "${teacher_args[@]}" \
    --tempr1-dir "$stage/strict" --dataset cron --split train --resume --delta \
    --hard-samples 1 --easy-samples 1 --output "$out/cron.jsonl"
if [[ -f "$out/cron.jsonl" ]]; then
    "$PYTHON_BIN" -u -B -m bi_layer_agent.export_sft --dataset cron --phase delta --device "$device"
fi
