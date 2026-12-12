"""Remove the procedural boundary walls from the environment clouds of a prepared scene root.

TROGrasp++ scene clouds contain floor samples or planar boundary blocks, followed by 512 samples per clutter
object. Only verified boundary blocks are removed (environment_without_boundaries.py); objects are never
cropped by height. The policy cloud is re-selected as the 2,048 cleaned points nearest to the target. Target
points, pose and all other fields are unchanged. Cleaned scenes are written to --output with a manifest; the
source scenes are not modified.

Usage: python remove_boundary_walls.py --root <scene_root> --output <dir> [--test-scenes <dir>]
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from environment_without_boundaries import remove_stored_boundaries, VERSION


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True, help='scene root with operator_splits.json')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--test-scenes', type=Path, help='directory of test scenes, if not under --root')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    split = json.loads((args.root / 'operator_splits.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    items = [('train', i, r) for i, r in enumerate(split['train']) if not r.get('is_padding')]
    items += [('test', i, r) for i, r in enumerate(split['test'])]

    def clean(item):
        part, index, row = item
        name = Path(row['data_path']).name
        source = args.test_scenes / name if part == 'test' and args.test_scenes else args.root / row['data_path']
        with np.load(source, allow_pickle=False) as f:
            data = {k: f[k].copy() for k in f.files}
        points, audit = remove_stored_boundaries(data['full_env'], len(row['clutter']),
                                                 data.get('source_environment_raw_count'))
        order = np.argsort(((points - data['points'].mean(0)) ** 2).sum(1), kind='stable')[:2048]
        data['full_env'] = points
        data['environment'] = points[np.resize(order, 2048)]
        output = args.output / name
        tmp = output.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **data)
        tmp.replace(output)
        return dict(split=part, index=index, filename=name, source_sha256=sha(source), clean_sha256=sha(output), **audit)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        audits = list(pool.map(clean, items))
    counts = Counter((a['split'], a['kind']) for a in audits)
    (args.output / 'manifest.json').write_text(json.dumps(audits, indent=2) + '\n')
    print(json.dumps(dict(scenes=len(audits), environment_geometry=VERSION,
                          scene_types={str(k): v for k, v in counts.items()},
                          removed_points=sum(a['removed'] for a in audits))), flush=True)


if __name__ == '__main__':
    main()
