#!/usr/bin/env bash
# Run inside a GPU allocation on the target host. Defaults to read-only checks.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
# A transferred package is self-contained. Ignore paths from the source cluster.
if [[ -e SHA256SUMS ]]; then
    unset BILAYER_TEMPR1 BILAYER_DATA BILAYER_CORPUS BILAYER_RUNS BILAYER_TEST_MASKS BILAYER_E5
fi
root="${BILAYER_RUNS:-$PWD/bi_layer_agent/runs}/stage1"
export PYTHONPATH="$PWD:${BILAYER_TEMPR1:-$PWD/Temp-R1-vllm085}${PYTHONPATH:+:$PYTHONPATH}"
export BILAYER_E5="${BILAYER_E5:-$PWD/models/e5-base-v2}"
export TOKENIZERS_PARALLELISM=false
python_bin="${PYTHON_BIN:-python}"
mode="${1:-check}"
model="${2:-}"
dataset="${3:-cron}"
out="${4:-$PWD/checkpoints}"
variant="${PROMPT_VARIANT:-standard}"
steps="${GRPO_STEPS:-300}"
device="${DEVICE:-cuda:0}"
case "$variant" in standard|compact) ;; *) echo 'Choose standard or compact' >&2; exit 2;; esac
case "$dataset" in cron|multitq) ;; *) echo 'Choose cron or multitq' >&2; exit 2;; esac
if [[ -e SHA256SUMS ]]; then sha256sum --quiet --check SHA256SUMS; fi
test -f "$root/zero_leakage_audit.json"
test -f "$BILAYER_E5/config.json"
default_source=$("$python_bin" -B -c 'import sys,json; print(json.load(open(sys.argv[1]))["default_sft"])' "$root/zero_leakage_audit.json")
case "$default_source" in
    strict) tracks=(strict) ;;
    with_no_answer) tracks=(strict with_no_answer) ;;
    *) echo 'Missing audited training selection' >&2; exit 2 ;;
esac
case "${SFT_SOURCE:-auto}" in
    auto) source_dir="$default_source" ;;
    official|strict) source_dir=strict ;;
    with_no_answer)
        [[ $default_source == with_no_answer ]] || { echo 'No refusal supplement in this release' >&2; exit 2; }
        source_dir=with_no_answer ;;
    *) echo 'Choose SFT_SOURCE=official or with_no_answer' >&2; exit 2 ;;
esac
sft_data="$root/$source_dir/sft.$variant.jsonl"
printf 'SFT selection %s\n' "$sft_data"

if [[ "$mode" == check ]]; then
    "$python_bin" -B -m bi_layer_agent.zero_leakage_audit --final --verify-only
    for track in "${tracks[@]}"; do
        for prompt in standard compact; do
            "$python_bin" -B -m bi_layer_agent.train_sft --data "$root/$track/sft.$prompt.jsonl" \
                --output "$out" --check-data
        done
    done
    for task in cron multitq; do
        "$python_bin" -B -m bi_layer_agent.train_grpo --dataset "$task" --data-root "$root" \
            --output "$out" --check-data --group_size 8 --max_turns 10 --steps "$steps"
    done
    "$python_bin" -B - "$model" "$default_source" <<'PY'
import sys
from bi_layer_agent.eval import load_test_manifest
from bi_layer_agent.train_grpo import group_advantages
from bi_layer_agent.train_sft import masked_turns
from bi_layer_agent.rollout import configure_tokenizer
from bi_layer_agent.zero_leakage_audit import STAGE, jsonlines
from transformers import AutoTokenizer
for name in ("cron","multitq"):
    info = load_test_manifest(name)
    print(name, "official/clean scorable", info["scored"], info["clean_scored"])
assert len(group_advantages([0.0]*4+[1.0]*4)) == 8
if sys.argv[1]:
    tok = configure_tokenizer(AutoTokenizer.from_pretrained(sys.argv[1]))
    sources = ("strict","derived") if sys.argv[2] == "with_no_answer" else ("strict",)
    for source in sources:
        for variant in ("standard","compact"):
            sample = next(jsonlines(STAGE/source/f"sft.{variant}.jsonl"))
            for example, msg in zip(masked_turns(sample,tok), sample["messages"][2::2],strict=True):
                target = [t for t in example["labels"] if t!=-100]
                if tok.decode(target,clean_up_tokenization_spaces=False) != msg["content"]:
                    raise ValueError("Target tokenizer changes the supervised action")
        print("Student tokenizer verified", source)
PY
    exit 0
fi
case "$mode" in sft|grpo|dev|test) ;; *) echo 'Use check, sft, grpo, dev or test' >&2; exit 2;; esac
test -n "$model" || { echo 'Supply a base or full checkpoint path as the second argument' >&2; exit 2; }
"$python_bin" -B - "$device" <<'PY'
import sys,torch
with torch.cuda.device(sys.argv[1]):
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 GPU required")
    smoke=torch.ones((32,32),device=sys.argv[1],dtype=torch.bfloat16)
    if not (smoke@smoke==32).all():
        raise RuntimeError("BF16 GEMM check failed")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
PY
common=(--model "$model" --bf16 --max_turns 10 --device "$device")
graph=(--dataset "$dataset" --data-root "$root" --e5 "$BILAYER_E5" --retriever-device "$device")
case "$mode" in
sft)
    "$python_bin" -B -m bi_layer_agent.train_sft "${common[@]}" --finetune full \
        --data "$sft_data" --epochs "${SFT_EPOCHS:-1}" --lr "${SFT_LR:-2e-5}" \
        --gradient_accumulation_steps "${SFT_ACCUM:-8}" --output "$out"
    ;;
grpo)
    "$python_bin" -B -m bi_layer_agent.train_grpo "${common[@]}" "${graph[@]}" --finetune full \
        --stage both --group_size 8 --steps "$steps" --lr "${GRPO_LR:-2e-6}" --output "$out"
    ;;
dev)
    "$python_bin" -B -m bi_layer_agent.eval "${common[@]}" "${graph[@]}" --split dev --output "$out"
    ;;
test)
    "$python_bin" -B -m bi_layer_agent.eval "${common[@]}" "${graph[@]}" --split test --dual-test --output "$out"
    ;;
esac
