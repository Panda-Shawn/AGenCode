#!/bin/bash
# Fetch the LAFAN1-derived G1 clips from upstream (not redistributed here: CC BY-NC-ND 4.0) and convert
# them to data/motions/.
# usage: PY=<env python> bash scripts/fetch_lafan1.sh [clip ...]     (default: all 40 clips of eval/clips.json)
# HF_ENDPOINT (default https://huggingface.co) can point to a mirror, e.g. https://hf-mirror.com
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$ROOT/deps/supermimic/.venv/bin/python}
REV=ce1572906efe6157840e8474d5a0d7aa87481e74
BASE=${HF_ENDPOINT:-https://huggingface.co}/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/$REV/g1
mkdir -p "$ROOT/data/lafan1_g1_csv" "$ROOT/data/motions"
CLIPS="$*"
[ -z "$CLIPS" ] && CLIPS=$("$PY" -c "import json;print(' '.join(json.load(open('$ROOT/assets_third_party.json'))['clips']))")
for c in $CLIPS; do
  curl -sfL --retry 3 "$BASE/$c.csv" -o "$ROOT/data/lafan1_g1_csv/$c.csv"
  "$PY" "$ROOT/eval/convert_lafan.py" "$ROOT/data/lafan1_g1_csv/$c.csv" "$ROOT/data/motions"
done
"$PY" "$ROOT/scripts/verify_external.py" $CLIPS
