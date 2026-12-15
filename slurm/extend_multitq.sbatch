#!/usr/bin/env bash
#SBATCH --job-name=bl-mtq-expand
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"
# Optional historical expansion. This intentionally requires an untouched v1 snapshot.
export CUDA_VISIBLE_DEVICES=""
exec 9>"$stage/primary/multitq.lock"
flock -n 9
"$PYTHON_BIN" -B -u - <<'PY'
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json, random, shutil, subprocess, sys
from bi_layer_agent.clean_splits import bucket, check, fingerprint, jsonlines, key, read, uid
from bi_layer_agent.datasets import load_questions
from bi_layer_agent.sft_data_gen import resume_state
from bi_layer_agent.zero_leakage_audit import STAGE as root, TRAIN_FILES, save_json, locked_files

seed = 20261216
quotas = {"Single/before_after":150, "Multiple/equal_multi":150,
          "Multiple/before_last":100, "Multiple/after_first":80}
v1 = root / "v1_1404"
prior = read(v1 / "zero_leakage_audit.json")
check(prior["scope"] == "final" and prior["status"] == "passed" and
      prior["final_sft"]["rows"] == 1404, "Expected the finalized v1 release")
old = v1 / "strict"
for path in locked_files(root):
    check(fingerprint(path) == prior["files"][str(path.relative_to(root))], "V1 has changed " + str(path))
for path in old.glob("multitq*.jsonl"):
    check(fingerprint(path) == prior["files"]["strict/"+path.name], "Invalid backup")
for path in (v1/"primary").glob("multitq*.jsonl"):
    check(fingerprint(root/"primary"/path.name) == fingerprint(path), "Primary has advanced")
check(fingerprint(root/"review/multitq.primary.json") == fingerprint(v1/"review/multitq.primary.json"),
      "Expected the original MultiTQ review")
original = list(jsonlines(old/"multitq.sft.jsonl"))
check(len(original) == 631 and (old/"multitq.sft.jsonl").read_bytes().endswith(b"\n"),"Invalid v1 SFT prefix")
avoid_ids = {r["source"]["id"] for r in original}
avoid_text = {key(r) for n in ("cron","multitq") for r in jsonlines(old/f"{n}.sft.jsonl")}
pools = {b: [] for b in quotas}
for r in jsonlines(old/"multitq.rl_s2.jsonl"):
    b = bucket(r)
    if b in pools and r["source"]["id"] not in avoid_ids and key(r) not in avoid_text:
        check(uid(r)==r["source"]["id"] and r["split"]=="train" and r["source"]["file"]==TRAIN_FILES["multitq"],
              "Unverified GRPO source")
        pools[b].append(r)
rng = random.Random(seed)
added = []
for b, n in quotas.items():
    for r in rng.sample(pools[b], n):
        added.append(dict(r, sft_key=f"multitq_v2_{seed}:{uid(r)}", scorable=True, in_test=False,
                          in_validation=False, source_ids=[uid(r)], source_file=TRAIN_FILES["multitq"]))
ids={r["source"]["id"] for r in added}
texts={key(r) for r in added}
check(len(ids)==len(texts)==480 and not ids & avoid_ids and not texts & avoid_text, "Invalid expansion")
print("Sampled",dict(Counter(map(bucket, added))),"from", {b:len(p) for b,p in pools.items()})
del pools
with TemporaryDirectory(dir=root, prefix=".expand-") as tmp:
    candidate=Path(tmp)
    dest=candidate/"strict"
    dest.mkdir()
    for path in locked_files(root):
        if path.name.startswith("multitq.") and path.parent.name=="strict":
            continue
        shutil.copyfile(path, candidate/path.relative_to(root))
    path=dest/"multitq.sft.jsonl"
    shutil.copyfile(old/path.name,path)
    with path.open('a',encoding='utf-8') as out:
        for r in added:
            print(json.dumps(r,ensure_ascii=False,separators=(",",":")),file=out)
    check(path.read_bytes().startswith((old/path.name).read_bytes()),"Prefix changed")
    records=list(jsonlines(path))
    check(len(records)==len({r["sft_key"] for r in records})==1111,"SFT key collision")
    cuts={}
    for stage in ["rl_s1","rl_s2"]:
        name=f"multitq.{stage}.jsonl"
        removed=Counter()
        with (old/name).open("rb") as source, (dest/name).open("wb") as out:
            for line in source:
                item=json.loads(line)
                by_id=item["source"]["id"] in ids
                by_text=key(item) in texts
                if by_id or by_text:
                    removed["id"]+=int(by_id)
                    removed["text"]+=int(by_text)
                    removed["union"]+=1
                else:
                    out.write(line)
        cuts[stage]=dict(removed)
        print(stage, cuts[stage])
        check(removed["id"]==removed["text"]==removed["union"]==(330 if stage=="rl_s1" else 480),
              "Unexpected stage overlap")
    info=read(old/"multitq.audit.json")
    info.update(rows=len(records),manifest_sha256=fingerprint(path),by_type=Counter(map(bucket,records)),
        extension=dict(seed=seed,added=480,prior_rows=631,prior_sha256=fingerprint(old/path.name),
                       by_type=quotas,from_manifest_sha256=fingerprint(old/"multitq.rl_s2.jsonl"),
                       removed_from_grpo=cuts,source_ids=[uid(x) for x in added]))
    save_json(dest/"multitq.audit.json",info)
    qs=list(load_questions(path,split="train"))
    # Reconstruct the restart from a private copy before publishing the new tables.
    for k in ("eligible","attempts"):
        name=f"multitq.{k}.jsonl"
        shutil.copyfile(v1/"primary"/name,candidate/name)
    left,success=resume_state(candidate/"multitq.jsonl",qs,2,3)
    check(len(success)==524 and {q.qid for q in left}==ids and len(left)==480, "Restart set differs")
    check(not any(x["question_id"] in ids for x in jsonlines(v1/"primary/multitq.requests.jsonl")),
          "A newly selected prompt was already attempted")
    subprocess.run([sys.executable,"-B","-u","-m","bi_layer_agent.zero_leakage_audit","--root",str(candidate)],check=True)
    audit=read(candidate/"zero_leakage_audit.json")
    check(audit["scope"]=="manifests" and audit["status"]=="passed" and
          not any(audit["source_id_overlap"].values()) and not any(audit["normalized_question_overlap"].values()),
          "Audit did not pass")
    check(audit["physical_files"]==prior["physical_files"],"Source files changed")
    for path in locked_files(root):
        check(fingerprint(path)==prior["files"][str(path.relative_to(root))],"Concurrent modification")
    check(not (root/"review/multitq.primary.v1_1404.json").exists(),"Already archived")
    for path in sorted(dest.glob("multitq.*")):
        path.replace(root/"strict"/path.name)
    (root/"review/multitq.primary.json").rename(root/"review/multitq.primary.v1_1404.json")
    (candidate/"zero_leakage_audit.json").replace(root/"zero_leakage_audit.json")
    save_json(root/"multitq_extension.json",info["extension"])
    print("Published 1111 MultiTQ prompts. Verified restart 631 old, 480 new. CRON unchanged.")
PY
