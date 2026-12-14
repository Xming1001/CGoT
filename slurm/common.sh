#!/usr/bin/env bash
# Source this file from the repository root after activating the Python environment.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_cgot() {
    local stage=$1 dataset=$2 n=1 check=0 option
    shift 2
    local -a cmd=("${PYTHON:-python}" -B -u)
    for option in "$@"; do
        if [[ $option == --check || $option == --help || $option == -h ]]; then
            check=1
        fi
    done
    if (( check )); then
        export CUDA_VISIBLE_DEVICES=""
    elif [[ $stage == grpo ]]; then
        n=${NGPU:-${SLURM_GPUS_ON_NODE:-1}}
        if ! [[ $n =~ ^[1-9][0-9]*$ ]]; then
            echo "Set NGPU to the number of allocated GPUs." >&2
            return 2
        fi
        if (( n > 1 )); then
            cmd+=(-m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$n" --max-restarts=0)
        fi
    fi
    exec "${cmd[@]}" "src/$stage.py" "$dataset" "$@"
}
