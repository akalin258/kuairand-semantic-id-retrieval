"""Time-safe KuaiRand-Pure input pipeline. No monthly aggregate features."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

N, L = 7583, 20
BOUNDS = [1649347200000, 1650211200000, 1650556800000, 1652025600000]
KEY = ['user_id', 'time_ms', 'video_id']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def sequences(events, start, end, warm=None):
    """Select targets then gather strictly earlier events, right-pad with N."""
    e = events.sort_values(KEY[:2]).reset_index(drop=True)
    u, t, v = (e[k].to_numpy(dtype=np.int64) for k in KEY)
    count = e.groupby('user_id').cumcount().to_numpy()
    select = (t >= start) & (t < end) & (count >= 3)
    if warm is not None:
        select &= e.user_id.isin(warm).to_numpy()
        select &= ~e.loc[t >= start].duplicated('user_id').reindex(e.index, fill_value=False).to_numpy()
    i = np.flatnonzero(select)
    length = np.minimum(count[i], L)
    idx = i[:, None] - length[:, None] + np.arange(L)
    keep = idx < i[:, None]
    idx = np.minimum(idx, i[:, None])
    cutoff = t[i, None] if warm is None else start
    assert ((u[idx] == u[i, None]) & ((t[idx] < cutoff) | ~keep)).all()
    return dict(x=np.where(keep, v[idx], N).astype('int16'), y=v[i].astype('int16'),
                user_id=u[i].astype('int32'), time_ms=t[i])


def prepare(root, out, smoke):
    base = root / 'data/processed/pure'
    audit = json.loads((root / 'experiments/preflight_20261215/audit.json').read_text())
    assert BOUNDS == audit['boundaries_ms']
    report = dict(bounds_ms=BOUNDS, sha256={})
    def read(name, columns):
        file = base / (name+'.parquet')
        sha = digest(file)
        assert sha == audit['sha256'][file.name]
        report['sha256'][file.name] = sha
        return pd.read_parquet(file, columns=columns)

    cat = read('video_basic', ['video_id','tag_0','author_id']).sort_values('video_id')
    assert np.array_equal(cat.video_id, np.arange(N))
    cat.to_csv(out/'catalog.csv', index=False)
    pos, samples = {}, {}
    for name, j in [('train',0), ('val',1), ('test_std',2), ('test_rand',2)]:
        if smoke and j == 2:
            break
        a = read(name, KEY+['long_view','is_rand'])
        assert a.is_rand.eq(int(name=='test_rand')).all()
        lo, hi = BOUNDS[j:j+2]
        take = (a.time_ms >= lo) & (a.time_ms < hi)
        b = a.loc[take].groupby(KEY, sort=False, as_index=False).long_view.max()
        assert len(b)==audit[name]['exposures'] and b.long_view.isin([0,1]).all()
        report[name] = dict(raw=len(a), outside=int((~take).sum()), exposures=len(b),
                            positives=int(b.long_view.sum()), users=int(b.user_id.nunique()))
        b.to_parquet(out/(name+'_exposures.parquet'), index=False)
        del a, take
        if name != 'test_rand':
            p = b.loc[b.long_view.eq(1),KEY]
            pos[name] = p.loc[~p.duplicated(KEY[:2], keep=False)]
            report[name]['clean_positive'] = len(pos[name])
            if j == 0:
                counts = pos[name].user_id.value_counts()
                warm = counts[counts>=3].index
            seq = sequences(pd.concat(list(pos.values())), lo, hi, warm if j else None)
            report[name]['samples'] = len(seq['y'])
            assert len(seq['y']) == audit[name]['eligible' if j else 'pairs']
            if j:
                assert len(np.unique(seq['user_id'])) == len(seq['y'])
            if smoke:
                seq = {k:v[:(25600 if not j else 512)] for k,v in seq.items()}
            np.savez(out/(name+'.npz'), **seq)
            samples[name] = seq
            del p
        del b
    save(out/'manifest.json', report)
    return cat, samples


def mapping(tag, seed, randomize):
    _, group, sizes = np.unique(tag, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    slot = np.empty(N, dtype=np.int64)
    for g, n in enumerate(sizes):
        slot[group==g] = rng.permutation(n)
    if randomize:
        perm = rng.permutation(N)
        group, slot = group[perm], slot[perm]
    legal = np.arange(sizes.max()) < sizes[:,None]
    inverse = np.full(legal.shape, -1)
    inverse[group,slot] = np.arange(N)
    assert legal.sum()==N and np.array_equal(inverse>=0, legal)
    assert np.array_equal(inverse[group,slot], np.arange(N))
    return group, slot, sizes

