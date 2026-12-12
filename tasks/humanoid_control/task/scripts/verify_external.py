"""Check fetched LAFAN1-derived files against assets_third_party.json (CSV sha256 + npz content hash).
usage: python scripts/verify_external.py [clip ...]   (default: every clip whose npz exists)"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
man = json.load(open(ROOT / "assets_third_party.json"))["clips"]


def sha(p):
  return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def content(p):
  h = hashlib.sha256()
  with np.load(p, allow_pickle=False) as d:
    for k in sorted(d.files):
      a = np.ascontiguousarray(d[k])
      h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
  return h.hexdigest()


clips = sys.argv[1:] or [c for c in man if (ROOT / man[c]["npz"]).exists()]
bad = 0
for c in clips:
  m = man[c]
  csv_ok = sha(ROOT / "data/lafan1_g1_csv" / f"{c}.csv") == m["csv_sha256"] if (ROOT / "data/lafan1_g1_csv" / f"{c}.csv").exists() else None
  npz_ok = content(ROOT / m["npz"]) == m["npz_content_sha256"]
  bad += (csv_ok is False) + (not npz_ok)
  print(f"{c}: csv {'ok' if csv_ok else ('n/a' if csv_ok is None else 'MISMATCH')}, npz content {'ok' if npz_ok else 'MISMATCH'}")
print("ALL OK" if bad == 0 else f"{bad} MISMATCH(ES)")
sys.exit(1 if bad else 0)
