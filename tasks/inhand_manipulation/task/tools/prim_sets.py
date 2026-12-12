"""Scene sets for the primitive fixtures (one mapping for every arm; import it, do not copy it).
A scene = (family, j) inside a set -> (fixture name, source scene: split layout or raw seed). Variant = sha256(set|fam|j) mod K.
  set     pool  scenes per family                         source scene for scene j of family f (f = index in FAMS)
  PANEL   tr    128   dev layouts f*128 + j               choose between candidates
  DEV     tr    1024  dev layouts f*1024 + j              gate, once per candidate
  TEST    tr    32    test layouts f*32 + j               once after freezing
  EXTRA   tr    1024  seeds 4,000,000 + f*1024 + j        once after freezing
  HELD    ho    1024  seeds 4,100,000 + f*1024 + j        once after freezing (held pool: edge sizes + pyramid n = 5)
  TUNE    tr    any   seeds 3,000,000 + f*100,000 + j     fast backend / search only (callers may use their own seed base >= 3,000,000)
Batches (official): one variant per bundle env (the class loads one asset); chunks <= 256 envs, never 16-21 mod 32 (sim quirk)."""
import hashlib, json, os
from pathlib import Path
W = Path(__file__).resolve().parents[1]
FAMS = ('sph', 'box', 'cyl', 'pyr')
K = dict(tr=64, ho=32)
PREFIX = os.environ.get('PRIM_FX', 'p2')    # final fixture set (p2 = p + pre-squeeze targets); PRIM_FX=p -> r0 set
SETS = dict(PANEL=('tr', 128, 'development'), DEV=('tr', 1024, 'development'), TEST=('tr', 32, 'test'),
            EXTRA=('tr', 1024, 4000000), HELD=('ho', 1024, 4100000), TUNE=('tr', 100000, 3000000))


def variant(set_name, fam, j, pool=None):
    pool = pool or SETS[set_name][0]
    h = hashlib.sha256(f'{set_name}|{fam}|{j}'.encode()).digest()
    return int.from_bytes(h[:8], 'little') % K[pool]


def fixture_name(fam, pool, k): return f'{PREFIX}_{fam}_{pool}_{k:02d}'


def scenes(set_name, fam, n=None, j0=0):
    """-> list of dict(j, fixture, kind ('layout'|'seed'), split, id) for scenes j0..j0+n-1 of family fam."""
    pool, N, src = SETS[set_name]; f = FAMS.index(fam); n = N if n is None else n
    out = []
    for j in range(j0, j0 + n):
        assert j < N, (set_name, j, N)
        k = variant(set_name, fam, j, pool)
        if isinstance(src, str): out.append(dict(j=j, fixture=fixture_name(fam, pool, k), kind='layout', split=src, id=f * N + j))
        else: out.append(dict(j=j, fixture=fixture_name(fam, pool, k), kind='seed', split='development', id=src + (f * 100000 if set_name == 'TUNE' else f * N) + j))
    return out


def chunks(ids, cap=256):
    """split a list into batches <= cap whose sizes avoid 16-21 mod 32."""
    out = []; i = 0
    while i < len(ids):
        m = min(cap, len(ids) - i)
        if 16 <= m % 32 <= 21: m = m - 8 if m > 8 else m
        out.append(ids[i:i + m]); i += m
    for c in out: assert not (16 <= len(c) % 32 <= 21), len(c)
    return out


def jobs(set_name, fams=FAMS, n=None):
    """-> list of (fixture, kind, split, [ids], [js]) batches for the official runner."""
    res = []
    for fam in fams:
        by = {}
        for s in scenes(set_name, fam, n):
            by.setdefault((s['fixture'], s['kind'], s['split']), []).append((s['id'], s['j']))
        for (fx, kind, split), lst in sorted(by.items()):
            for c in chunks(lst):
                res.append((fx, kind, split, [x[0] for x in c], [x[1] for x in c]))
    return res


if __name__ == '__main__':
    import sys
    for st in (sys.argv[1:] or ['PANEL', 'DEV', 'TEST', 'EXTRA', 'HELD']):
        J = jobs(st); sizes = [len(x[3]) for x in J]
        print(st, 'batches', len(J), 'scenes', sum(sizes), 'max batch', max(sizes), 'variants used per family',
              {fam: len({x[0] for x in J if x[0].startswith(f'{PREFIX}_{fam}_')}) for fam in FAMS})
