#!/usr/bin/env bash
#SBATCH --job-name=bl-cron-parents
#SBATCH --time=00:25:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"
export CUDA_VISIBLE_DEVICES=""
"$PYTHON_BIN" -B -u -m bi_layer_agent.derived_cron "${1:---build}"
