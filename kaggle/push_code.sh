#!/usr/bin/env bash
# Upload this repo's code as the PRIVATE Kaggle dataset <user>/fa-code (creates it, or adds a version).
# Run after every code change, before pushing/running notebooks:   bash kaggle/push_code.sh "message"
# Only code goes up (fa/ configs/ kaggle/ tests/ pyproject.toml) -- no data, no tokens, no paper.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MSG="${1:-code update}"
USER_NAME="${KAGGLE_USERNAME:-$(kaggle config view | awk -F': ' '/username/ {print $2}')}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/fa-code"
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude 'nb/' \
  "$ROOT/fa" "$ROOT/configs" "$ROOT/kaggle" "$ROOT/tests" "$ROOT/pyproject.toml" "$STAGE/fa-code/"
cat > "$STAGE/dataset-metadata.json" <<JSON
{"title": "fa-code", "id": "$USER_NAME/fa-code", "licenses": [{"name": "CC0-1.0"}]}
JSON
if grep -rE "KAGGLE_KEY|\"key\":|hf_[A-Za-z0-9]{20,}" "$STAGE/fa-code" | grep -v "push_code.sh:.*grep -rE" | grep -q .; then
  echo "refusing: something that looks like a secret is in the staged code"; exit 1
fi
if kaggle datasets status "$USER_NAME/fa-code" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE" -m "$MSG" --dir-mode tar
else
  kaggle datasets create -p "$STAGE" --dir-mode tar      # private by default
fi
echo "pushed code to $USER_NAME/fa-code (Kaggle needs ~1 min to process a new version)"
