#!/bin/sh
# Recreate the original relative runs/ layout in a new, offline working copy.
set -eu
dest=${1:?"Supply a new directory for the replay"}
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir -p "$(dirname -- "$dest")"
mkdir "$dest"
cp "$root/hw4.py" "$root/requirements.txt" "$root/run_ablation.py" "$root/review_e2e.py" "$root/run_e2e.py" "$dest/"
cp -R "$root/experiments" "$root/public_test" "$dest/"
cd "$dest"
export PYTHON_DOTENV_DISABLED=1 PYTHONDONTWRITEBYTECODE=1
python experiments/submission/verify_scores.py runs
scripts=experiments/submission/historical_scripts
python "$scripts/V1-offline-01/table_audit.py"
mkdir runs/V2-offline-01/audit
for v in V1 V2; do
    python "$scripts/V2-offline-01/audit/inspect_structure.py" "$v" runs/V2-offline-01/audit
done
python "$scripts/V2-offline-01/audit/comparison.py" runs/V2-offline-01/audit
for v in V3a V3b; do python experiments/audit_v3.py "$v"; done
cp experiments/submission/evidence/V3b/first_five_scores.csv runs/V3b-live-01/ablation.csv
for v in V3b V4; do python experiments/audit_v4.py "$v" "runs/V4-offline-01/${v}_diagnosis.json"; done
python "$scripts/V4-live-01/compare_versions.py"
python experiments/audit_v5.py runs/V5-offline-01/audit
python "$scripts/V5-live-01/compare_versions.py"
python experiments/audit_v6.py runs/V6-offline-01/audit.json
python "$scripts/V6-live-01/compare_versions.py" runs/V6-live-01/comparison
cp runs/V6-live-01/comparison/ablation.csv runs/V6-live-01/ablation.csv
python experiments/audit_v7.py runs/V7-offline-01/audit
python "$scripts/V7-live-01/compare_versions.py" runs/V7-live-01/comparison
cp runs/V7-live-01/comparison/ablation.csv runs/V7-live-01/ablation.csv
python experiments/audit_v8.py runs/V8-offline-02/audit.json
python "$scripts/V8-live-01/compare_versions.py" runs/V8-live-01/comparison
