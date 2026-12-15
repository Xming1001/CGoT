#!/usr/bin/env bash
#SBATCH --job-name=bl-b200-export
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/slurm/common.sh"
export CUDA_VISIBLE_DEVICES=""
date -Iseconds
exec 8>"$stage/export.lock"
flock -n 8 || { echo 'Another export is active'; exit 1; }
case "${1:-export}" in
    supplement)
        "$PYTHON_BIN" -u -B -m bi_layer_agent.derived_cron --export
        date -Iseconds
        exit 0 ;;
    export)
        "$PYTHON_BIN" -u -B -m bi_layer_agent.export_sft --export ;;
    mixed)
        (cd "$stage" && sha256sum --check bilayer_b200.official.tar.gz.sha256)
        "$PYTHON_BIN" -u -B -m bi_layer_agent.derived_cron --merge ;;
    pack|pack-only) ;;
    *) echo 'Use supplement, export, mixed or pack-only'; exit 2 ;;
esac
if [[ -e $stage/bilayer_b200.v1_1404.tar.gz.sha256 ]]; then
    (cd "$stage" && sha256sum --check bilayer_b200.v1_1404.tar.gz.sha256)
fi
publish=$(mktemp -d "$stage/.release.XXXXXXXX")
BILAYER_PACKAGE_DIR="$publish" bash b200/pack.sh
if [[ -e $publish/bilayer_b200.official.tar.gz ]]; then
    name=bilayer_b200.official.tar.gz
    inventory=B200_FILES.official.json
else
    name=bilayer_b200.tar.gz
    inventory=B200_FILES.json
fi
(cd "$publish" && sha256sum --check "$name.sha256")
scratch=$(mktemp -d "${TMPDIR:-/tmp}/bilayer-b200.XXXXXXXX")
# A brand-new unpacked directory catches broken symlinks and missing package dependencies.
tar -xzf "$publish/$name" -C "$scratch"
cd "$scratch/bilayer_b200"
unset PYTHONPATH
bash b200/run.sh check "${BILAYER_MODEL:-}"
cd "$SLURM_SUBMIT_DIR"
if [[ $name == bilayer_b200.official.tar.gz ]]; then
    cp "$stage/zero_leakage_audit.json" "$stage/zero_leakage_audit.official.json"
    cp "$stage/retention.json" "$stage/retention.official.json"
    cp "$stage/RETENTION.md" "$stage/RETENTION.official.md"
fi
mv "$publish/$name" "$publish/$name.sha256" "$publish/$inventory" "$stage/"
rmdir "$publish"
(cd "$stage" && sha256sum --check "$name.sha256")
"$PYTHON_BIN" -B - "$scratch" <<'PY'
import shutil,sys
from pathlib import Path
tmp = Path(sys.argv[1])
if tmp.name.startswith("bilayer-b200.") and (tmp/"bilayer_b200/SHA256SUMS").exists():
    shutil.rmtree(tmp)
PY
date -Iseconds
