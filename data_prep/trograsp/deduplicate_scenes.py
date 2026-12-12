"""Deduplicate XHand training scenes without loading grasp configurations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import zarr


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def deduplicate_object(record, dest):
    oid = record['object_id']
    receipt = dest / (oid + '.json')
    if receipt.exists():
        return json.loads(receipt.read_text())
    rows = np.load(record['row_indices'], allow_pickle=False)['rows']
    store = zarr.open_group(record['store'], mode='r')
    meta_array = store['meta/meta_json']
    unique = {}
    # Read one source chunk at a time, avoiding duplicate decompression and
    # very large object-string arrays on heavily annotated objects.
    chunk = meta_array.chunks[0]
    seen_serializations = set()
    for start in np.unique(rows // chunk) * chunk:
        data = meta_array[int(start):int(start + chunk)]
        lo, hi = np.searchsorted(rows, [start, start + chunk])
        chosen = rows[lo:hi]
        for row in chosen:
            value = data[int(row - start)]
            serialized = value if isinstance(value, bytes) else str(value).encode()
            raw_hash = hashlib.sha256(serialized).digest()
            if raw_hash in seen_serializations:
                continue
            seen_serializations.add(raw_hash)
            meta = json.loads(serialized)
            if not isinstance(meta, dict) or 'target' not in meta:
                raise ValueError(f'Invalid scene meta: {oid}/{row}')
            for name, pose in meta.items():
                xyzq = np.asarray(pose, dtype=float)
                if xyzq.shape != (7,) or not np.isfinite(xyzq).all():
                    raise ValueError(f'Invalid scene transform: {oid}/{row}/{name}')
            key = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(',', ':')).encode()).digest()
            if key not in unique:
                unique[key] = int(row)
    ordered = sorted(unique.items(), key=lambda pair: pair[1])
    path = dest / (oid + '.npz')
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, rows=np.array([r for _, r in ordered], np.int64),
                        scene_hashes=np.array([h.hex() for h, _ in ordered], dtype='<U64'))
    tmp.replace(path)
    result = dict(record, unique_scenes=len(ordered), unique_rows=str(path),
                  unique_rows_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save(receipt, result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--processes', action='store_true', help='Use independent Python workers for metadata parsing')
    ap.add_argument('--incremental', action='store_true',
                    help='Process completed annotation receipts while the source index is still running')
    args = ap.parse_args()
    index = json.loads(args.index.read_text()) if args.index.exists() else None
    if index is None and not args.incremental:
        raise FileNotFoundError(args.index)
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / 'objects'
    dest.mkdir(exist_ok=True)
    source_identity = args.index.parent / 'identity.json'
    identity = dict(source_identity_sha256=hashlib.sha256(
                        (source_identity if source_identity.exists() else args.index).read_bytes()).hexdigest(),
                    source_index=str(args.index.resolve()),
                    version='tro_standard_xhand_unique_scenes_v1',
                    key='object_id + canonical full scene meta, including target and every clutter pose; no grasp labels')
    if (args.output / 'identity.json').exists():
        assert json.loads((args.output / 'identity.json').read_text()) == identity
    else:
        save(args.output / 'identity.json', identity)

    started = time.time()
    rows, errors = [], []
    seen, pending = set(), {}
    last_scan = last_report = 0
    executor = ProcessPoolExecutor if args.processes else ThreadPoolExecutor
    extra = {'mp_context': get_context('spawn')} if args.processes else {}
    with executor(max_workers=args.workers, **extra) as pool:
        while True:
            now = time.time()
            if now - last_scan >= 15 or (not pending and index is not None):
                last_scan = now
                if index is None and args.index.exists():
                    index = json.loads(args.index.read_text())
                if index is not None:
                    candidates = index['objects']
                else:
                    receipts = [p for p in (args.index.parent / 'objects').glob('*.json')
                                if p.stem not in seen]
                    with ThreadPoolExecutor(max_workers=args.workers) as readers:
                        candidates = list(readers.map(lambda p: json.loads(p.read_text()), receipts))
                    error_file = args.index.parent / 'errors.json'
                    if error_file.exists() and json.loads(error_file.read_text()):
                        raise RuntimeError('Source annotation index failed; no launch permitted')
                for record in candidates:
                    oid = record['object_id']
                    if oid not in seen:
                        seen.add(oid)
                        if record['xhand_rows']:
                            pending[pool.submit(deduplicate_object, record, dest)] = oid
            if pending:
                ready, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                for future in ready:
                    oid = pending.pop(future)
                    try:
                        rows.append(future.result())
                    except Exception as exc:
                        errors.append(dict(object_id=oid, error=repr(exc)))
            done = len(rows) + len(errors)
            complete = index is not None and not pending and len(seen) == len(index['objects'])
            if time.time() - last_report >= 30 or complete:
                last_report = time.time()
                state = dict(status='deduplicating', completed=done,
                             queued_objects=done + len(pending), annotation_index_complete=index is not None,
                             unique_scenes=sum(r['unique_scenes'] for r in rows), errors=len(errors),
                             elapsed_seconds=time.time() - started)
                save(args.output / 'status.json', state)
                print(json.dumps(state), flush=True)
            if complete:
                break
            if not pending:
                time.sleep(10)
    save(args.output / 'errors.json', errors)
    if errors:
        raise RuntimeError(f'{len(errors)} stores failed scene audit; no launch permitted')
    rows.sort(key=lambda r: r['object_id'])
    offset = 0
    for row in rows:
        row['index_start'] = offset
        offset += row['unique_scenes']
    source_complete = index.get('status') != 'incomplete_source'
    report = dict(**identity, source_index_sha256=hashlib.sha256(args.index.read_bytes()).hexdigest(),
                  objects=rows, scenes=offset, xhand_annotation_rows=index['xhand_row_count'],
                  hand='xhand', grasp_labels_excluded=True, completed_at=time.time(),
                  official_total_known=source_complete, missing_source_objects=index.get('failed_objects', 0))
    save(args.output / 'index.json', report)
    save(args.output / 'status.json', dict(status='complete' if source_complete else 'complete_available_subset',
             scenes=offset, errors=0, official_total_known=source_complete, time=time.time()))


if __name__ == '__main__':
    main()
