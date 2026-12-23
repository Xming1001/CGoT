#!/usr/bin/env bash
# Sourced by the Slurm templates. Select the partition with sbatch --partition.
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
test -f bi_layer_agent/__init__.py
export PYTHON_BIN="${PYTHON_BIN:-python}"
export BILAYER_RUNS="${BILAYER_RUNS:-$PWD/bi_layer_agent/runs}"
export PYTHONPATH="$PWD:${BILAYER_TEMPR1:-$PWD/Temp-R1-vllm085}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
stage="$BILAYER_RUNS/stage1"
device="${BILAYER_RETRIEVER_DEVICE:-cuda:0}"
teacher_args=(--openai-responses --model gpt-6.1-terra --reasoning-effort none)
if [[ -n ${BILAYER_ENV_FILE:-} ]]; then
    teacher_args+=(--env-file "$BILAYER_ENV_FILE")
fi

teacher_budget() {
    local calls="${1:?Set a cumulative request cap}" tokens="${2:?Set a cumulative token cap}"
    [[ $calls =~ ^[1-9][0-9]*$ && $tokens =~ ^[1-9][0-9]*$ ]] || exit 2
    [[ -n ${OPENAI_API_KEY:-} || -r ${BILAYER_ENV_FILE:-} ]] || {
        echo 'Configure a private environment file or supply credentials through the scheduler.' >&2
        exit 2
    }
    teacher_args+=(--api-call-limit "$calls" --api-token-limit "$tokens" --workers "${BILAYER_WORKERS:-5}")
    teacher_args+=(--max-tokens 2048 --turn-retries 2 --max-turns "${MAX_TURNS:-12}" --retriever-device "$device")
}
