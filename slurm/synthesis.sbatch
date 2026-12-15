#!/usr/bin/env bash
#SBATCH --job-name=bilayer-sft-e5
#SBATCH --time=5-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"
corpus="${1:?Choose multitq or cron}"
case "$corpus" in multitq|cron) ;; *) exit 2 ;; esac
teacher_budget "${2:-}" "${3:-}"
out="$stage/primary"
mkdir -p "$out"
exec 9>"$out/$corpus.lock"
flock -n 9 || { echo "Another generator holds the $corpus lock"; exit 1; }
test -s "$stage/zero_leakage_audit.json"
test ! -e "$stage/review/$corpus.primary.json"
if [[ $corpus == cron ]]; then test ! -e "$stage/delta/cron.requests.jsonl"; fi
n=$(wc -l < "$stage/strict/$corpus.sft.jsonl")
"$PYTHON_BIN" -u -B -m bi_layer_agent.sft_data_gen "${teacher_args[@]}" \
    --tempr1-dir "$stage/strict" --dataset "$corpus" --split train --seed 42 --resume \
    --hard-samples 3 --easy-samples 2 --target "$n" --attempts "$n" --output "$out/$corpus.jsonl"
