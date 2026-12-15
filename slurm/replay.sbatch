#!/usr/bin/env bash
#SBATCH --job-name=bl-replay
#SBATCH --time=5-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"
root="$stage"
corpus=${1:?choose cron or multitq}
phase=${2:-primary}
case "$corpus/$phase" in cron/primary|multitq/primary|cron/delta) ;; *) exit 2 ;; esac
test -s "$root/zero_leakage_audit.json"
case "${3:-official}" in
    official) ;;
    derived)
        test "$corpus/$phase" = cron/primary
        root="$root/derived"
        test -s "$root/derived_audit.json" ;;
    *) exit 2 ;;
esac
test -e "$root/$phase/$corpus.jsonl"
exec 9>"$root/$phase/$corpus.lock"
flock -n 9 || { echo "Generator for $corpus is still running"; exit 1; }
"$PYTHON_BIN" -u -B -m bi_layer_agent.export_sft --root "$root" \
    --dataset "$corpus" --phase "$phase" --device "$device"
