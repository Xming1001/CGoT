"""Read-only local check of a worktree, the Git index or the committed tree.

Only file names, categories and sizes are printed. The scanner never prints
matched text and never sends any file to a remote service.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import ipaddress
import json
import math
import os
from collections import Counter
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 50_000_000
IMAGE = "docs/bi_layer_agent_overview.jpg"
# Byte-for-byte matches to the two student exports from the final provenance audit.
PUBLIC_SFT = {
    "sft/with_no_answer/sft.standard.jsonl": "a1b291f4ff8f58fc6a7e66cf5bb403af10280fcf3ef8f184be215f7530b1023e",
    "sft/with_no_answer/sft.compact.jsonl": "3335dfa161bd4ac4bf5569acaf66202b648eddd66aad24303d53c0b8866e43ea",
}
ALLOWED_JSON = {
    "bi_layer_agent/preflight.json",
    "reports/zero_leakage_audit.json",
    "reports/cron_operator_audit.json",
    "reports/derived_cron_summary.json",
}
BLOCKED_DIRS = {
    "runs", "primary", "delta", "review", "logs", "data", "datasets", "corpus",
    "checkpoints", "models", ".ssh", ".aws", "__pycache__", ".venv", "outputs",
}
BLOCKED_KEYS = {
    "sample_ids", "samples", "excluded_ids", "source_ids", "messages", "resolved",
    "source_files", "question", "raw_output", "request_id", "response_id", "events",
}
PATTERNS = {
    "access key": r"(?i)(?<![a-z0-9])(?:sk[-][\w-]{8,}|gh[opusr]_[a-z0-9]{20,}|github_pat_[\w]{24,}|"
                  r"hf_[a-z0-9]{18,}|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[\w-]{35}|xox[baprs]-[\w-]{12,})",
    "authorization": r"""(?i)\bbearer\s+[a-z0-9+_./=-]{10,}|\bauthorization["']?\s*[:=]\s*["']?basic\s+[a-z0-9+/=]+""",
    "credential literal": r"""(?ix)(?:api[_-]?key|client[_-]?secret|passw(?:or)?d|password|token|secret|
                              access[_-]?key|authorization)["']?\s*(?:=|:)\s*["'][^"'\n]{3,}["']""",
    "unquoted credential": r"(?im)^\s*(?:export\s+)?[A-Z_0-9]*(?:API_KEY|PASSWORD|SECRET|ACCESS_TOKEN)"
                           r"\s*=\s*[A-Z0-9+_=/.-]{6,}\s*$",
    "private key": r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "signed URL": r"(?i)[?&](?:sig|x-amz-signature|x-goog-signature|access_token|api_key)=[a-z0-9%_+-]{6,}",
    "user in URL": r"(?i)\b(?:https?|ssh|sftp|ftp|redis|postgres(?:ql)?|mongodb)://[^/\s]+@",
    "private home or mount": r"(?i)/(?:homes?|Users|data\d+|scratch|mnt|root|private|opt)/[a-z0-9_@.-]+",
    "internal host": r"(?i)\b(?:[a-z0-9-]+\.)+(?:lan|corp|intranet|internal|localdomain)\b",
    "email or login": r"(?i)\b[\w.+-]+@(?:[\w-]+\.)+[a-z]{2,}\b",
    "JWT": r"\beyJ[\w-]{10,}\.[\w-]{8,}\.[\w-]{8,}",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def members(mode):
    if mode == "worktree":
        names = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
        for raw in names.rstrip(b"\0").split(b"\0"):
            if raw:
                name = os.fsdecode(raw)
                path = ROOT / name
                if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
                    raise ValueError(f"Not a regular in-tree file: {name}")
                yield name, path.stat().st_size, lambda p=path: p.read_bytes()
        return
    data = git("ls-tree", "-rz", "HEAD") if mode == "head" else git("ls-files", "--stage", "-z")
    for entry in data.split(b"\0"):
        if not entry:
            continue
        meta, raw = entry.split(b"\t", 1)
        perm, second, third = meta.decode("ascii").split()
        name = os.fsdecode(raw)
        if perm not in ("100644", "100755") or (mode == "index" and third != "0"):
            raise ValueError(f"Link, submodule or unresolved index entry: {name}")
        oid = third if mode == "head" else second
        yield name, int(git("cat-file", "-s", oid)), lambda obj=oid: git("cat-file", "blob", obj)


def raw_fields(value):
    if isinstance(value, dict):
        return bool(BLOCKED_KEYS & value.keys()) or any(raw_fields(v) for v in value.values())
    if isinstance(value, list):
        return any(raw_fields(v) for v in value)
    return False


def suspicious_literal(text):
    for value in re.findall(r"""["']([a-zA-Z0-9+/=_-]{32,})["']""", text):
        if re.fullmatch(r"[a-fA-F0-9]{32,}", value):
            continue
        if not (re.search("[A-Z]", value) and re.search("[a-z]", value) and re.search("[0-9]", value)):
            continue
        entropy = -sum(v * math.log2(v) for v in (n / len(value) for n in Counter(value).values()))
        if entropy >= 4.4:
            return True
    return False


def basic_credentials(text):
    # Bare HTTP Basic values encode a user, a colon and a password. The word
    # "Basic" also occurs in public names and titles in the temporal corpus.
    for value in re.findall(r"(?i)\bbasic\s+([a-z0-9+/]+={0,2})", text):
        try:
            decoded = base64.b64decode(value + "=" * (-len(value) % 4), validate=True)
        except (ValueError, binascii.Error):
            continue
        if b":" in decoded:
            return True
    return False


def inspect(name, raw):
    relative = Path(name)
    if (BLOCKED_DIRS & {p.lower() for p in relative.parts} or "token" in name.lower()
            or relative.name == "codex_bridge_server.py" or ".env" in relative.name.lower()):
        yield "forbidden path"
    if name == IMAGE:
        if (not raw.startswith(b"\xff\xd8\xff") or not raw.endswith(b"\xff\xd9")
                or any(tag in raw for tag in (b"Exif\0", b"http://ns.adobe.com/xap/", b"\xff\xfe"))):
            yield "unexpected JPEG metadata"
        text = raw.decode("latin1")
    else:
        if name in PUBLIC_SFT:
            if hashlib.sha256(raw).hexdigest() != PUBLIC_SFT[name]:
                yield "SFT file differs from final audit"
        elif name not in (".gitattributes", ".gitignore", "requirements.txt", "b200/requirements.txt") and (
            relative.suffix not in (".py", ".md", ".sh", ".sbatch") and name not in ALLOWED_JSON
        ):
            yield "file type outside release policy"
        if b"\0" in raw:
            yield "unexpected binary"
            return
        text = raw.decode("utf-8")
    if relative.suffix == ".json" and raw_fields(json.loads(text)):
        yield "unredacted per-record fields"
    for category, pattern in PATTERNS.items():
        if re.search(pattern, text):
            yield category
    if basic_credentials(text):
        yield "HTTP Basic credential"
    if suspicious_literal(text):
        yield "high entropy literal"
    for addr in re.findall(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])|\b[fF][cCdD][\da-fA-F]{2}:[\da-fA-F:]+", text):
        try:
            if not ipaddress.ip_address(addr).is_global:
                yield "non-public IP"
        except ValueError:
            continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    for mode in ("worktree", "index", "head"):
        choice.add_argument("--" + mode, action="store_const", const=mode, dest="mode")
    mode = parser.parse_args().mode
    problems, sizes = [], {}
    for name, size, load in members(mode):
        sizes[name] = size
        if size > LIMIT:
            problems.append((name, "over 50 MB"))
            continue
        problems.extend((name, why) for why in inspect(name, load()))
    if not sizes:
        raise SystemExit("No files selected for scanning")
    for missing in sorted(set(PUBLIC_SFT) - sizes.keys()):
        problems.append((missing, "missing approved student export"))
    biggest = max(sizes, key=sizes.get)
    print(json.dumps(dict(source=mode, files=len(sizes), bytes=sum(sizes.values()),
                          largest=biggest, largest_bytes=sizes[biggest],
                          over_limit=sum(size > LIMIT for size in sizes.values()),
                          findings=problems), indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
