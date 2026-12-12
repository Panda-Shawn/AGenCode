"""Index standard XHand rows in the frozen published training-object manifest.

Read-only source access. Per-object receipts make the potentially large NFS
scan resumable. Grasp labels are never read or copied by this indexer.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import zarr


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=24)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    receipts = args.output / 'objects'
    receipts.mkdir(exist_ok=True)
    names = sorted(set(line.strip() for line in args.manifest.read_text().splitlines() if line.strip().endswith('.zarr')))
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    identity = dict(source=str(args.source.resolve()), manifest_sha256=manifest_sha,
                    hand='xhand', version='tro_official_xhand_index_v1')
    ident_path = args.output / 'identity.json'
    if ident_path.exists():
        assert json.loads(ident_path.read_text()) == identity, 'Index inputs changed'
    else:
        write(ident_path, identity)

    def one(name):
        oid = name[:-5]
        receipt = receipts / (oid + '.json')
        if receipt.exists():
            return json.loads(receipt.read_text())
        outer = args.source / name
        path = outer / name if (outer / name / '.zgroup').exists() else outer
        store = zarr.open_group(str(path), mode='r')
        hands = list(store['lookup/hand_name'][:])
        assert 'xhand' in hands
        ids = np.asarray(store['meta/hand_id'][:])
        rows = np.flatnonzero(ids == hands.index('xhand')).astype(np.int64)
        assert len(ids) == store['data/pc'].shape[0] == store['meta/meta_json'].shape[0]
        target = receipts / (oid + '.npz')
        temporary = target.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, rows=rows)
        temporary.replace(target)
        row = dict(object_id=oid, base_object_id=oid.rsplit('_scale_', 1)[0],
                   store=str(path), total_rows=len(ids), xhand_rows=len(rows),
                   xhand_id=hands.index('xhand'), row_indices=str(target),
                   row_indices_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                   observation_shape=list(store['data/pc'].shape[1:]),
                   source_metadata_sha256=hashlib.sha256((path / '.zattrs').read_bytes()).hexdigest())
        write(receipt, row)
        return row

    started = time.time()
    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, name): name for name in names}
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as exc:
                errors.append(dict(name=futures[future], error=repr(exc)))
            done = len(rows) + len(errors)
            if done % 100 == 0 or done == len(names):
                status = dict(status='indexing', completed=done, total=len(names),
                              objects_with_xhand=sum(r['xhand_rows'] > 0 for r in rows),
                              xhand_rows=sum(r['xhand_rows'] for r in rows),
                              errors=len(errors), elapsed_seconds=time.time() - started)
                write(args.output / 'status.json', status)
                print(json.dumps(status), flush=True)
    rows.sort(key=lambda row: row['object_id'])
    write(args.output / 'errors.json', errors)
    report = dict(**identity, objects=rows, object_count=len(rows),
                  xhand_object_count=sum(r['xhand_rows'] > 0 for r in rows),
                  xhand_row_count=sum(r['xhand_rows'] for r in rows),
                  source_row_count=sum(r['total_rows'] for r in rows),
                  no_grasp_labels_read=True, completed_at=time.time())
    if errors:
        report.update(status='incomplete_source', official_object_count=len(names),
                      failed_objects=len(errors), official_total_known=False)
        write(args.output / 'available_index.json', report)
        write(args.output / 'status.json', dict(status='incomplete_source', completed=len(names),
                  total=len(names), readable_objects=len(rows), objects_with_xhand=report['xhand_object_count'],
                  xhand_rows=report['xhand_row_count'], errors=len(errors), official_total_known=False))
        raise RuntimeError(f'{len(errors)} stores could not be indexed; available_index.json is partial only')
    write(args.output / 'index.json', report)
    write(args.output / 'status.json', dict(status='complete', objects=report['xhand_object_count'],
                                          xhand_rows=report['xhand_row_count'], errors=0, time=time.time()))


if __name__ == '__main__':
    main()
