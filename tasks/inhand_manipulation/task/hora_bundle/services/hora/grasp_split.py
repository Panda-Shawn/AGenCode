"""Operator-only, immutable cache-index partition (never a policy input)."""
import hashlib
import numpy as np


def make_split(cache_path, seed=20261124):
    cache = np.load(cache_path, allow_pickle=False)
    if cache.shape != (50000, 23) or not np.isfinite(cache).all():
        raise ValueError('Expected the native internal Allegro scale-.8 50k cache')
    if len(np.unique(cache, axis=0)) != len(cache):
        raise ValueError('Duplicate cached states require group-based splitting')
    order = np.random.default_rng(seed).permutation(len(cache)).tolist()
    return dict(version='hora_cache_index_split_v1', split_seed=seed,
                cache_sha256=hashlib.sha256(cache_path.read_bytes()).hexdigest(),
                development_pool=order[:40000], test_pool=order[40000:],
                development_indices=order[:4096], test_indices=order[40000:40128],
                selection='fixed subsets, identical across methods and iterations')


def scenes(split, kind, layouts):
    indices = split[kind + '_indices']
    return [dict(layout=int(i), grasp_index=int(indices[i]),
                 seed=(1000000 if kind == 'development' else 2000000) + int(i))
            for i in layouts]
