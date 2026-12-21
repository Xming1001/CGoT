#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-python}"
"$python_bin" -B -m bi_layer_agent.zero_leakage_audit --final --verify-only
"$python_bin" -B - <<'PY'
import gzip, hashlib, io, json, os, tarfile, tempfile
from pathlib import Path
from bi_layer_agent.zero_leakage_audit import STAGE, TRAIN_FILES, SOURCES, read
from bi_layer_agent.eval import load_test_manifest
from bi_layer_agent.datasets import BASE, CORPUS, DATA, icews_test_info, paths
from bi_layer_agent.rollout import E5

root=Path.cwd()
info=read(STAGE/"zero_leakage_audit.json")
refresh=read(STAGE/"retention.json").get("refresh")
if info["scope"]!="final" or info["status"]!="passed":
    raise RuntimeError("Final audit required")
mixed=info["default_sft"]=="with_no_answer"
if mixed == info["strict_only"]:
    raise RuntimeError("Ambiguous release scope")
destination=Path(os.environ.get("BILAYER_PACKAGE_DIR",STAGE)).expanduser()
destination.mkdir(parents=True,exist_ok=True)
target=destination/("bilayer_b200.tar.gz" if mixed else "bilayer_b200.official.tar.gz")
inventory_name="B200_FILES.json" if mixed else "B200_FILES.official.json"
manifest={}
metadata_dir = tempfile.TemporaryDirectory(prefix="bilayer-metadata-")
def include(file, archive=None):
    file=Path(file)
    if not file.is_file():
        raise FileNotFoundError(file)
    key=archive or str(file.relative_to(root))
    if key in manifest or key.startswith("/") or ".." in Path(key).parts or any(
            item in key for item in (".env", ".requests", ".attempts", ".eligible", "/logs/", ".git/")):
        raise ValueError(f"Invalid or duplicate archive entry {key}")
    manifest[key]=file

def portable_json(data, archive):
    # Old private snapshots may contain the original mount paths. Keep IDs,
    # hashes and every training lock intact, and omit host-specific locations.
    path = Path(metadata_dir.name) / Path(archive).name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    include(path, archive)
pkg=root/"bi_layer_agent"
for module in ("__init__", "schema", "datasets", "hybrid_engine", "bi_layer_graph", "bi_layer_env",
               "prompts", "readout", "reward", "rollout", "vllm_policy", "preflight", "clean_splits", "zero_leakage_audit",
               "export_sft", "train_sft", "train_grpo", "rl_refusal", "eval"):
    include(pkg / f"{module}.py")
include(pkg/"preflight.json")
include(pkg/"PROMPT_BILAYER_AGENT.md")
for fname in ("DESIGN.md","docs/TimelineKGQA-LICENSE.md","docs/bi_layer_agent_overview.jpg",
              "b200/run.sh","b200/requirements.txt","b200/README.md"):
    include(root/fname)
include(root/"b200/README.md", "README.md")
include(pkg/"derived_cron.py")
refusals = Path(os.environ.get("BILAYER_RL_REFUSAL_DIR", STAGE / "rl_refusal")).expanduser()
rl_info = None
if refusals.exists() or os.environ.get("BILAYER_RL_REFUSAL_DIR"):
    from bi_layer_agent.rl_refusal import audit as audit_rl
    rl_info = audit_rl(STAGE, refusals)
    for part in ("cron.jsonl", "proofs.jsonl", "audit.json"):
        include(refusals / part, "bi_layer_agent/runs/stage1/rl_refusal/" + part)
for physical in info["physical_files"].values():
    physical.pop("resolved", None)
portable_json(info,"bi_layer_agent/runs/stage1/zero_leakage_audit.json")
for path in info["files"]:
    if not mixed and path.split("/")[0] in ("derived","with_no_answer"):
        raise RuntimeError("Derived file listed for an official-only package")
    include(STAGE/path,"bi_layer_agent/runs/stage1/"+path)
test_counts = {}
for name in ("multitq","cron"):
    mask = load_test_manifest(name)
    mask["source_files"] = {kind: Path(file).name for kind,file in mask["source_files"].items()}
    test_counts[name] = {k: mask[k] for k in ("raw", "scored", "null_answers", "clean_scored")}
    portable_json(mask, f"bi_layer_agent/runs/tempr1_clean/test/{name}.historical.json")
icews = icews_test_info()
test_counts["icews"] = {k: icews[k] for k in ("raw", "scored", "null_answers")}
profile = read(pkg / "preflight.json")
for name, counts in test_counts.items():
    expected = profile[name]["questions"]
    if (counts["raw"] != counts["scored"] or counts["scored"] != expected["scored"]
            or counts["null_answers"] != expected["null_answers"]):
        raise ValueError(f"Full test coverage differs from preflight for {name}")
if icews["facts"] != profile["icews"]["facts"]:
    raise ValueError("ICEWS graph size differs from preflight")
print("ICEWS OOD", json.dumps(icews), flush=True)
for file in paths("icews", "test"):
    include(file, "Temp-R1-vllm085/data/" + file.relative_to(DATA).as_posix())
base=BASE
for relative in set(TRAIN_FILES.values()) | {v for d in SOURCES.values() for v in d.values()}:
    include(DATA/relative,"Temp-R1-vllm085/data/"+relative)
for fname in ("full_kg.jsonl", "unified_kg_cron.csv"):
    include(CORPUS/fname,"Temp-R1-vllm085/corpus/"+fname)
for fname in ("__init__.py", "version/version", "protocol.py", "utils/__init__.py", "utils/logging_utils.py",
              "utils/tokenizer.py", "utils/py_functional.py", "utils/torch_functional.py",
              "trainer/__init__.py", "trainer/ppo/__init__.py", "trainer/ppo/core_algos.py"):
    include(base/"verl"/fname,"Temp-R1-vllm085/verl/"+fname)
include(base/"LICENSE","Temp-R1-vllm085/LICENSE")
for fname in ("config.json","model.safetensors","special_tokens_map.json","tokenizer.json","tokenizer_config.json","vocab.txt"):
    include(E5/fname,"models/e5-base-v2/"+fname)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

sums=[]
inventory=[]
with target.with_suffix(".partial").open("wb") as stream, gzip.GzipFile(
        mode="wb", fileobj=stream, compresslevel=2, mtime=0) as binary, tarfile.open(
        mode="w|",fileobj=binary, dereference=True) as package:
    for key,file in sorted(manifest.items()):
        file_sha=sha(file)
        sums.append(f"{file_sha}  {key}\n")
        inventory.append(dict(file=key, bytes=file.stat().st_size, sha256=file_sha))
        if file.is_symlink() and not file.resolve().is_file():
            raise RuntimeError("Broken source path")
        meta=tarfile.TarInfo("bilayer_b200/"+key)
        meta.size=file.stat().st_size
        meta.mode=0o700 if key.endswith(".sh") else 0o600
        with file.open("rb") as src:
            package.addfile(meta,src)
    data="".join(sums).encode()
    meta=tarfile.TarInfo("bilayer_b200/SHA256SUMS")
    meta.size=len(data)
    meta.mode=0o600
    package.addfile(meta,io.BytesIO(data))
target.with_suffix(".partial").replace(target)
archive_sha=sha(target)
(destination/inventory_name).write_text(json.dumps({"archive":target.name, "sha256":archive_sha,
    "default_sft":info["default_sft"], "rows":info["combined_sft" if mixed else "final_sft"]["rows"],
    "test_counts":test_counts,"icews":icews,"rl_refusal":rl_info,"sft_refresh":refresh,
    "bytes":target.stat().st_size,"files":inventory},indent=2)+"\n")
(destination/(target.name+".sha256")).write_text(f"{archive_sha}  {target.name}\n")
print("Packaged", len(manifest), "files plus SHA256SUMS.", target.name, target.stat().st_size, archive_sha)
PY
