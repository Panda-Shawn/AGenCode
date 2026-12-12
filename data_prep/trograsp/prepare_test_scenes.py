"""Rebuild all official test observations; no success-based filtering."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shared', type=Path, required=True)
    ap.add_argument('--old-root', type=Path, required=True)
    ap.add_argument('--raw-test', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(1)
    base = args.shared
    dest = base / 'test_scenes'
    receipts = base / 'test_receipts'
    dest.mkdir(exist_ok=True)
    receipts.mkdir(exist_ok=True)
    data = dict(np.load(base / 'observation_centers.npz', allow_pickle=False))
    expected = {r['object_id']: r['sorted_environment_sha256'] for r in json.loads((base / 'environment_set_hashes.json').read_text())}
    split = json.loads((args.old_root / 'operator_splits.json').read_text())
    original = {(r['object_id'], r['source_scene_id']): r for rows in split.values() for r in rows}
    assert len(original) == 20000 and len(data['object_ids']) == 1000
    records = []
    for oi, oid in enumerate(data['object_ids']):
        for si in range(20):
            old = original[(str(oid), si)]
            index = oi * 20 + si
            records.append(dict(old, sample_id='official_test_%05d' % index,
                                data_path='operator_data/scenes/official_test_%05d.npz' % index,
                                has_teacher=False, official_test_index=index))
    write(base / 'official_test_records.json', records)

    def one(oi):
        oid = str(data['object_ids'][oi])
        receipt = receipts / (oid + '.json')
        if receipt.exists():
            return json.loads(receipt.read_text())
        raw = torch.load(args.raw_test / (oid + '.pt'), map_location='cpu', weights_only=False)
        assert len(raw['meta']) == len(raw['env_pc']) == 20
        object_pc = torch.load(args.raw_test.parents[1] / 'object_pc' / (oid + '.pt'),
                               map_location='cpu', weights_only=False)
        object_count = len(object_pc)
        generator = torch.Generator().manual_seed(0)
        h = hashlib.sha256()
        staged = []
        for si in range(20):
            # Match the original dataset's generator consumption before any
            # environment padding. Hull observations are independent of this.
            if object_count >= 512:
                torch.randperm(object_count, generator=generator)
            else:
                torch.randint(object_count, (512-object_count,), generator=generator)
            record = records[oi * 20 + si]
            full_env = np.asarray(raw['env_pc'][si], dtype=np.float32)
            center = torch.from_numpy(data['centers'][oi, si])
            environment = torch.from_numpy(full_env)
            distances = ((environment - center[None, :]) ** 2).sum(1)
            if len(environment) >= 2048:
                chosen = torch.topk(distances, k=2048, largest=False).indices
                environment = environment[chosen].numpy()
            else:
                chosen = torch.randint(len(environment), (2048-len(environment),), generator=generator)
                environment = torch.cat([environment, environment[chosen]], dim=0).numpy()
            h.update(environment[np.lexsort((environment[:,2], environment[:,1], environment[:,0]))].tobytes())
            old = original[(oid, si)]
            with np.load(args.old_root / old['data_path'], allow_pickle=False) as source:
                points = source['points'].copy()
                pose = source['pose'].copy()
            np.testing.assert_allclose(pose, raw['meta'][si]['target'], atol=1e-7, rtol=0)
            assert points.shape == (512, 3)
            path = dest / Path(record['data_path']).name
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, points=points, pose=pose, environment=environment,
                                full_env=full_env)
            staged.append((tmp, path))
        if h.hexdigest() != expected[oid]:
            raise ValueError('Official checkpoint environment input set mismatch: ' + oid)
        for tmp, path in staged:
            tmp.replace(path)
        result = dict(object_id=oid, scenes=20, input_environment_set_sha256=h.hexdigest(),
                      official_input_verified=True, no_teacher_or_prediction_fields=True)
        write(receipt, result)
        return result

    started = time.time()
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(one, i): str(oid) for i, oid in enumerate(data['object_ids'])}
        for future in as_completed(pending):
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append(dict(object_id=pending[future], error=repr(exc)))
            done = len(results) + len(errors)
            if done % 25 == 0 or done == 1000:
                state = dict(status='preparing_official_test', completed_objects=done,
                             verified_scenes=20*len(results), errors=len(errors), elapsed=time.time()-started)
                write(base / 'test_preparation_status.json', state)
                print(json.dumps(state), flush=True)
    write(base / 'test_preparation_errors.json', errors)
    if errors:
        raise RuntimeError(f'{len(errors)} test objects failed input verification')
    write(base / 'test_manifest.json', dict(scenes=20000, objects=1000, errors=0,
          official_split_unchanged=True, original_environment_input_sets_verified=True,
          object_observation='existing exact collision-hull512, identical to prior hull condition',
          full_environment='original complete official test scene env_pc',
          no_outcome_filtering=True, completed_at=time.time()))


if __name__ == '__main__':
    main()
