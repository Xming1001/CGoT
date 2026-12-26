#!/usr/bin/env bash
# Run inside a GPU allocation on the target host. Defaults to read-only checks.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
# A transferred package is self-contained. Ignore paths from the source cluster.
if [[ -e SHA256SUMS ]]; then
    unset BILAYER_RL_REFUSAL_DIR
    unset BILAYER_TEMPR1 BILAYER_DATA BILAYER_CORPUS BILAYER_RUNS BILAYER_STAGE_DIR BILAYER_TEST_MASKS BILAYER_E5
fi
root="${BILAYER_STAGE_DIR:-${BILAYER_RUNS:-$PWD/bi_layer_agent/runs}/stage1}"
export PYTHONPATH="$PWD:${BILAYER_TEMPR1:-$PWD/Temp-R1-vllm085}${PYTHONPATH:+:$PYTHONPATH}"
export BILAYER_E5="${BILAYER_E5:-$PWD/models/e5-base-v2}"
export TOKENIZERS_PARALLELISM=false
python_bin="${PYTHON_BIN:-python}"
mode="${1:-check}"
model="${2:-}"
dataset="${3:-}"
case "$mode" in
    check|sft) dataset="${dataset:-all}" ;;
    grpo|dev|test) dataset="${dataset:-cron}" ;;
    grpo-pair)
        if [[ -n "${GRPO_RESUME_FROM:-}" || -z "${4:-}" ]]; then
            echo 'Use grpo-pair SFT DATASET NEW_OUTPUT for fresh runs. Resume each profile with grpo.' >&2
            exit 2
        fi
        ;;
    *) echo 'Use check, sft, grpo, grpo-pair, dev or test' >&2; exit 2 ;;
esac
case "$mode/$dataset" in
    */multitq|*/cron|sft/all|check/all|test/icews) ;;
    *) echo "Invalid mode/dataset $mode/$dataset. Use multitq or cron, all for SFT, icews for test only." >&2; exit 2 ;;
esac
out="${4:-$PWD/checkpoints}"
variant="${PROMPT_VARIANT:-standard}"
GRPO_STEPS="${GRPO_STEPS:-500}"
GRPO_BATCH_SIZE="${GRPO_BATCH_SIZE:-16}"
GRPO_GROUP_SIZE="${GRPO_GROUP_SIZE:-8}"
GRPO_SAVE_EVERY="${GRPO_SAVE_EVERY:-100}"
grpo_args=(--batch-size "$GRPO_BATCH_SIZE" --group-size "$GRPO_GROUP_SIZE" --save-every "$GRPO_SAVE_EVERY")
grpo_args+=(--rl-source "${GRPO_SOURCE:-auto}")
if [[ -n "${BILAYER_RL_REFUSAL_DIR:-}" ]]; then grpo_args+=(--refusal-dir "$BILAYER_RL_REFUSAL_DIR"); fi
grpo_args+=(--rollout-backend "${GRPO_ROLLOUT_BACKEND:-auto}" --hf-batch-size "${GRPO_HF_BATCH_SIZE:-8}"
    --micro-batch-size "${GRPO_MICRO_BATCH_SIZE:-4}" --ref-batch-size "${GRPO_REF_BATCH_SIZE:-8}"
    --vllm-memory-fraction "${VLLM_MEMORY_FRACTION:-0.25}" --vllm-max-model-len "${VLLM_MAX_MODEL_LEN:-16384}")
if [[ "${GRPO_FULL_POOL:-0}" == 1 ]]; then
    grpo_args+=(--full-pool)
else
    grpo_args+=(--steps "$GRPO_STEPS")
fi
device="${DEVICE:-cuda:0}"
max_turns="${MAX_TURNS:-12}"
case "$variant" in standard|compact) ;; *) echo 'Choose standard or compact' >&2; exit 2;; esac
if [[ -e SHA256SUMS ]]; then sha256sum --quiet --check SHA256SUMS; fi
if [[ ! -f "$root/zero_leakage_audit.json" || ! -f "$BILAYER_E5/config.json" ]]; then
    echo 'Missing audited run or E5. Extract bilayer_b200.tar.gz and run from bilayer_b200/.' >&2
    exit 2
fi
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
if [[ "$mode" == sft ]]; then printf 'SFT dataset=%s file=%s\n' "$dataset" "$sft_data"; fi

if [[ "$mode" == check ]]; then
    "$python_bin" -B -m bi_layer_agent.zero_leakage_audit --final --verify-only
    refusal_dir="${BILAYER_RL_REFUSAL_DIR:-$root/rl_refusal}"
    if [[ -d "$refusal_dir" || -n "${BILAYER_RL_REFUSAL_DIR:-}" ]]; then
        "$python_bin" -B -m bi_layer_agent.rl_refusal --root "$root" --folder "$refusal_dir"
    fi
    for track in "${tracks[@]}"; do
        for prompt in standard compact; do
            for selection in all multitq cron; do
                "$python_bin" -B -m bi_layer_agent.train_sft --data "$root/$track/sft.$prompt.jsonl" \
                    --dataset "$selection" --output "$out" --check-data --max_turns "$max_turns"
            done
        done
    done
    for task in cron multitq; do
        plans=()
        for profile in v4 v5; do
            plan=$("$python_bin" -B -m bi_layer_agent.train_grpo --dataset "$task" --data-root "$root" \
                --output "$out" --check-data --reward-profile "$profile" --max_turns "$max_turns" --device "$device" \
                --retriever-device "${BILAYER_RETRIEVER_DEVICE:-$device}" "${grpo_args[@]}")
            printf '%s\n' "$plan"
            plans+=("${plan##*$'\n'}")
        done
        "$python_bin" -B - "$task" "${plans[@]}" <<'PY'
import json, sys
v4, v5 = map(json.loads, sys.argv[2:])
if (v4.pop("reward_profile") != "v4" or v5.pop("reward_profile") != "v5"
        or v4["dataset"] != sys.argv[1] or not v4["schedule_sha256"] or v4 != v5):
    raise ValueError("Mismatched v4/v5 GRPO schedules or configuration")
PY
    done
    "$python_bin" -B - "$model" "$default_source" <<'PY'
import json, sys
from pathlib import Path
from bi_layer_agent.datasets import icews_test_info
from bi_layer_agent.eval import load_test_manifest
from bi_layer_agent.train_grpo import _verl, group_advantages
from bi_layer_agent.train_sft import masked_turns, upgrade_protocol
from bi_layer_agent.rollout import configure_tokenizer
from bi_layer_agent.zero_leakage_audit import STAGE, jsonlines
from transformers import AutoTokenizer
refresh = json.loads((STAGE/"retention.json").read_text()).get("refresh")
if refresh:
    from collections import Counter
    from bi_layer_agent.prompts import PROTOCOL, STUDENT_PROMPTS, parse_action
    if refresh["protocol"] != PROTOCOL:
        raise ValueError("Unexpected SFT replay protocol")
    for variant, prompt in STUDENT_PROMPTS.items():
        counts, actions, ops = Counter(), Counter(), {"cron": Counter(), "multitq": Counter()}
        for row in jsonlines(STAGE/sys.argv[2]/f"sft.{variant}.jsonl"):
            ds = row["dataset"]
            counts[ds] += 1
            if row["messages"][0]["content"] != prompt:
                raise ValueError("Old prompt in refreshed SFT")
            for msg in row["messages"][2::2]:
                actions[ds] += 1
                tag, spec = parse_action(msg["content"])
                if tag == "retrieve":
                    raw = json.loads(msg["content"].split("<retrieve>")[1].split("</retrieve>")[0])
                    if raw["mode"] not in ("probe", "slice"):
                        raise ValueError("Legacy action in refreshed SFT")
                if tag == "answer" and isinstance(spec, dict):
                    ops[ds][spec["op"]] += 1
        for ds, entry in refresh["by_dataset"].items():
            if (entry["rows"] != counts[ds] or entry["actions"] != actions[ds] or
                    entry["by_op"] != ops[ds] or entry["symbolic"] != sum(ops[ds].values())):
                raise ValueError("SFT replay census differs from exported actions")
        print("Refreshed SFT verified", variant, json.dumps(ops))
for name in ("cron","multitq"):
    info = load_test_manifest(name)
    print(name, "official/clean scorable", info["scored"], info["clean_scored"],
          "null answers", info["null_answers"])
print("ICEWS OOD", json.dumps(icews_test_info()), flush=True)
_verl()  # The loss still needs verl even though group normalization is local.
if abs(group_advantages([0.15] + [0.05] * 7)[0] - 0.35) > 1e-6:
    raise ValueError("Unexpected GRPO advantage for a low-variance group")
if sys.argv[1]:
    base = Path(sys.argv[1])
    if not (base / "config.json").is_file():
        raise FileNotFoundError(f"Missing local model config in {base}")
    for ext in ("model.safetensors", "pytorch_model.bin"):
        index = base / (ext + ".index.json")
        if index.is_file():
            parts = set(json.loads(index.read_text())["weight_map"].values())
            if not parts or any(not (base / part).is_file() for part in parts):
                raise FileNotFoundError(f"Incomplete local model shards in {base}")
            break
        if (base / ext).is_file():
            break
    else:
        raise FileNotFoundError(f"No local model weights in {base}")
    tok = configure_tokenizer(AutoTokenizer.from_pretrained(base, local_files_only=True))
    sources = ("strict","derived") if sys.argv[2] == "with_no_answer" else ("strict",)
    for source in sources:
        for variant in ("standard","compact"):
            sample = upgrade_protocol(next(jsonlines(STAGE/source/f"sft.{variant}.jsonl")))
            for example, msg in zip(masked_turns(sample,tok), sample["messages"][2::2],strict=True):
                target = [t for t in example["labels"] if t!=-100]
                if tok.decode(target,clean_up_tokenization_spaces=False) != msg["content"]:
                    raise ValueError("Target tokenizer changes the supervised action")
        print("Student tokenizer verified", source)
PY
    exit 0
fi
test -n "$model" || { echo 'Supply a base or full checkpoint path as the second argument' >&2; exit 2; }
"$python_bin" -B - "$device" "$mode" "$dataset" "$model" "$out" <<'PY'
import sys, torch
from pathlib import Path
from bi_layer_agent.rollout import check_checkpoint_dataset
if sys.argv[2] != "sft":
    info = check_checkpoint_dataset(sys.argv[4], "cron" if sys.argv[3] == "icews" else sys.argv[3])
    if sys.argv[2] == "grpo-pair":
        if (info.get("sft_dataset") != sys.argv[3] or info.get("training") != "full"
                or "stage" in info or "reward_profile" in info):
            raise ValueError("grpo-pair requires the matching dataset's full SFT checkpoint")
        for profile in ("v4", "v5"):
            target = Path(sys.argv[5]) / profile
            if target.exists() and any(target.iterdir()):
                raise ValueError(f"Choose an empty comparison directory. Found existing output in {target}")
with torch.cuda.device(sys.argv[1]):
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 GPU required")
    smoke=torch.ones((32,32),device=sys.argv[1],dtype=torch.bfloat16)
    if not (smoke@smoke==32).all():
        raise RuntimeError("BF16 GEMM check failed")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
PY
common=(--model "$model" --bf16 --max_turns "$max_turns" --device "$device")
graph=(--dataset "$dataset" --data-root "$root" --e5 "$BILAYER_E5" --retriever-device "${BILAYER_RETRIEVER_DEVICE:-$device}")
evaluation=(--eval-backend "${EVAL_BACKEND:-auto}" --eval-batch-size "${EVAL_BATCH_SIZE:-128}"
    --eval-hf-batch-size "${EVAL_HF_BATCH_SIZE:-8}" --vllm-memory-fraction "${EVAL_VLLM_MEMORY_FRACTION:-0.8}"
    --vllm-max-model-len "${VLLM_MAX_MODEL_LEN:-16384}")
case "$mode" in
sft)
    "$python_bin" -B -m bi_layer_agent.train_sft "${common[@]}" --finetune full \
        --dataset "$dataset" --data "$sft_data" --epochs "${SFT_EPOCHS:-1}" --lr "${SFT_LR:-2e-5}" \
        --gradient_accumulation_steps "${SFT_ACCUM:-8}" --output "$out"
    ;;
grpo|grpo-pair)
    if [[ -n "${GRPO_RESUME_FROM:-}" ]]; then grpo_args+=(--resume-from "$GRPO_RESUME_FROM"); fi
    profiles=("${GRPO_REWARD_PROFILE:-v5}")
    if [[ "$mode" == grpo-pair ]]; then profiles=(v4 v5); fi
    for profile in "${profiles[@]}"; do
        target="$out"
        if [[ "$mode" == grpo-pair ]]; then target="$out/$profile"; fi
        # Separate processes start both actors and KL references from the same SFT.
        "$python_bin" -B -m bi_layer_agent.train_grpo "${common[@]}" "${graph[@]}" --finetune full \
            --stage both "${grpo_args[@]}" --lr "${GRPO_LR:-2e-6}" --reward-profile "$profile" --output "$target"
    done
    ;;
dev)
    "$python_bin" -B -m bi_layer_agent.eval "${common[@]}" "${graph[@]}" "${evaluation[@]}" --split dev --domain in --output "$out"
    ;;
test)
    if [[ "$dataset" == icews ]]; then
        view=(--split test --domain ood)
    else
        view=(--split test --dual-test --domain in)
    fi
    "$python_bin" -B -m bi_layer_agent.eval "${common[@]}" "${graph[@]}" "${evaluation[@]}" "${view[@]}" --output "$out"
    ;;
esac
