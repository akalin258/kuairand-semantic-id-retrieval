"""Build kr1k_v2 (strict-earlier-timestamp sequences + rich video features + scaling_core).

Preserves kr1k_v1 untouched. Eliminates same-timestamp sibling leakage and avoids
fabricating intra-timestamp display order while recovering ~6.8x more training samples.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import pandas as pd

BOUNDS = [1649347200000, 1650211200000, 1650556800000, 1652025600000]
HIST = 20


def build_video_features(raw_csv: Path, raw_ids: np.ndarray, tag: np.ndarray, author: np.ndarray) -> dict[str, np.ndarray]:
    n = len(raw_ids)
    duration = np.zeros(n, dtype=np.float32)
    width = np.zeros(n, dtype=np.float32)
    height = np.zeros(n, dtype=np.float32)
    aspect = np.ones(n, dtype=np.float32)
    vtype = np.zeros(n, dtype=np.int8)
    mtype = np.zeros(n, dtype=np.int8)
    utype_raw = np.empty(n, dtype=object)

    vtype_map: dict[str, int] = {}
    utype_counts: dict[str, int] = {}
    usecols = ['video_id', 'video_type', 'upload_type', 'video_duration', 'server_width', 'server_height', 'music_type']
    for chunk in pd.read_csv(raw_csv, usecols=usecols, chunksize=250000, low_memory=False):
        idx = np.searchsorted(raw_ids, chunk['video_id'].to_numpy(np.int32))
        assert np.array_equal(raw_ids[idx], chunk['video_id'].to_numpy(np.int32))

        dur_raw = pd.to_numeric(chunk['video_duration'], errors='coerce').fillna(0.0).to_numpy(np.float64)
        w_raw = pd.to_numeric(chunk['server_width'], errors='coerce').fillna(0.0).to_numpy(np.float64)
        h_raw = pd.to_numeric(chunk['server_height'], errors='coerce').fillna(0.0).to_numpy(np.float64)

        duration[idx] = np.log1p(np.maximum(dur_raw, 0.0)).astype(np.float32)
        width[idx] = np.log1p(np.maximum(w_raw, 0.0)).astype(np.float32)
        height[idx] = np.log1p(np.maximum(h_raw, 0.0)).astype(np.float32)
        valid_dim = (w_raw > 0) & (h_raw > 0)
        asp = np.where(valid_dim, w_raw / np.maximum(h_raw, 1.0), 1.0)
        aspect[idx] = np.clip(asp, 0.2, 5.0).astype(np.float32)

        vt_s = chunk['video_type'].fillna('UNK').astype(str)
        vt_codes = np.empty(len(vt_s), dtype=np.int8)
        for j, val in enumerate(vt_s):
            c = vtype_map.get(val)
            if c is None:
                c = len(vtype_map)
                vtype_map[val] = c
            vt_codes[j] = c
        vtype[idx] = vt_codes

        ut_s = chunk['upload_type'].fillna('UNK').astype(str).tolist()
        for j, val in enumerate(ut_s):
            utype_counts[val] = utype_counts.get(val, 0) + 1
            utype_raw[idx[j]] = val

        mt_num = pd.to_numeric(chunk['music_type'], errors='coerce').fillna(-1).to_numpy(np.int32)
        # Shift -1 -> 0, others -> +1 (clip to int8)
        mtype[idx] = np.clip(mt_num + 1, 0, 120).astype(np.int8)

    top_ut = [k for k, _ in sorted(utype_counts.items(), key=lambda kv: -kv[1])[:15]]
    ut_map = {k: i for i, k in enumerate(top_ut)}
    upload_type = np.array([ut_map.get(v, 15) for v in utype_raw], dtype=np.int8)

    # Remap mtype densely 0..M-1
    _, mtype_dense = np.unique(mtype, return_inverse=True)
    mtype = mtype_dense.astype(np.int8)

    feats = {
        'tag': tag.astype(np.int16),
        'author': author.astype(np.int32),
        'duration': duration,
        'width': width,
        'height': height,
        'aspect': aspect,
        'video_type': vtype,
        'upload_type': upload_type,
        'music_type': mtype,
    }
    for k, arr in feats.items():
        assert len(arr) == n, k
        if np.issubdtype(arr.dtype, np.floating):
            assert np.isfinite(arr).all(), k
    return feats


def extract_sequences(v1_dir: Path, n: int):
    parts_u, parts_t, parts_v, parts_s = [], [], [], []
    for s_idx, name in enumerate(['train', 'val', 'test_std']):
        with np.load(v1_dir / f'{name}_exposure.npz') as d:
            m = d['long_view'] == 1
            parts_u.append(d['user'][m].astype(np.int32))
            parts_t.append(d['time'][m].astype(np.int64))
            parts_v.append(d['video'][m].astype(np.int32))
            parts_s.append(np.full(int(m.sum()), s_idx, dtype=np.int8))

    u = np.concatenate(parts_u)
    t = np.concatenate(parts_t)
    v = np.concatenate(parts_v)
    s = np.concatenate(parts_s)

    order = np.lexsort((v, t, u))
    u, t, v, s = u[order], t[order], v[order], s[order]

    # Verify split boundary consistency
    for s_idx in range(3):
        ms = s == s_idx
        assert (t[ms] >= BOUNDS[s_idx]).all() and (t[ms] < BOUNDS[s_idx + 1]).all()

    user_starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    user_ends = np.r_[user_starts[1:], len(u)]

    tr_rows_x, tr_rows_y, tr_rows_u, tr_rows_t = [], [], [], []
    val_rows = []   # (u, t, y, x_arr)
    test1_rows = []
    test5_rows = []

    # First pass collects per-user sequences; we filter val/test to warm_users after train pass
    user_pos_records = []
    for us, ue in zip(user_starts, user_ends):
        tu = t[us:ue]
        vu = v[us:ue]
        su = s[us:ue]
        uid = int(u[us])

        # Group by distinct time_ms
        grp_starts = np.flatnonzero(np.r_[True, tu[1:] != tu[:-1]])
        grp_ends = np.r_[grp_starts[1:], len(tu)]

        val_taken = False
        test_taken = 0
        for gs, ge in zip(grp_starts, grp_ends):
            if gs < 3:
                continue  # require >= 3 strictly earlier positives
            # Strictly earlier positives: indices [:gs]
            h_start = max(0, gs - HIST)
            hist_v = vu[h_start:gs]
            hist_t = tu[h_start:gs]
            target_t = int(tu[gs])
            assert (hist_t < target_t).all()
            x_row = np.full(HIST, n, dtype=np.int32)
            x_row[:len(hist_v)] = hist_v

            split_id = int(su[gs])
            assert (su[gs:ge] == split_id).all()
            if split_id == 0:
                k = ge - gs
                tr_rows_x.append(np.broadcast_to(x_row, (k, HIST)).copy())
                tr_rows_y.append(vu[gs:ge])
                tr_rows_u.append(np.full(k, uid, dtype=np.int32))
                tr_rows_t.append(tu[gs:ge])
            elif split_id == 1:
                if not val_taken:
                    val_rows.append((uid, target_t, int(vu[gs]), x_row))
                    val_taken = True
            elif split_id == 2:
                if test_taken == 0:
                    test1_rows.append((uid, target_t, int(vu[gs]), x_row))
                if test_taken < 5:
                    test5_rows.append((uid, target_t, int(vu[gs]), x_row))
                    test_taken += 1

        # Save user slice pointer for scaling_core extraction
        user_pos_records.append((uid, tu, vu, su, grp_starts, grp_ends))

    train = {
        'x': np.vstack(tr_rows_x),
        'y': np.concatenate(tr_rows_y).astype(np.int32),
        'user': np.concatenate(tr_rows_u).astype(np.int32),
        'time': np.concatenate(tr_rows_t).astype(np.int64),
    }
    train_y_uniq = np.unique(train['y'])
    train['warm'] = np.ones(len(train['y']), dtype=bool)
    warm_users = set(np.unique(train['user']).tolist())

    def pack_eval(rows):
        filtered = [r for r in rows if r[0] in warm_users]
        x_arr = np.stack([r[3] for r in filtered]).astype(np.int32)
        y_arr = np.array([r[2] for r in filtered], dtype=np.int32)
        u_arr = np.array([r[0] for r in filtered], dtype=np.int32)
        t_arr = np.array([r[1] for r in filtered], dtype=np.int64)
        return {'x': x_arr, 'y': y_arr, 'user': u_arr, 'time': t_arr, 'warm': np.isin(y_arr, train_y_uniq)}

    val = pack_eval(val_rows)
    test_std = pack_eval(test1_rows)
    test_std_5x = pack_eval(test5_rows)
    return train, val, test_std, test_std_5x, train_y_uniq, user_pos_records


def build_scaling_core(v1_dir: Path, train: dict, user_pos_records, n: int):
    rng = np.random.default_rng(2026)
    cnt = np.bincount(train['y'], minlength=n)
    top45 = np.argsort(-cnt, kind='stable')[:45000].astype(np.int32)
    top45_mask = np.zeros(n, dtype=bool)
    top45_mask[top45] = True

    with np.load(v1_dir / 'train_exposure.npz') as d:
        tr_exp_uniq = np.unique(d['video'].astype(np.int32))
    cold_pool = tr_exp_uniq[~top45_mask[tr_exp_uniq]]
    rand5 = rng.choice(cold_pool, size=5000, replace=False).astype(np.int32)
    core_items = np.concatenate([top45, rand5]).astype(np.int32)

    core_mask = np.zeros(n, dtype=bool)
    core_mask[core_items] = True
    rest = np.flatnonzero(~core_mask).astype(np.int32)
    catalog_order = np.concatenate([core_items, rng.permutation(rest)]).astype(np.int32)
    assert len(catalog_order) == n and len(np.unique(catalog_order)) == n

    tr_keep = core_mask[train['y']]
    train_core = {k: arr[tr_keep] for k, arr in train.items()}
    core_train_y = np.unique(train_core['y'])
    core_users = set(np.unique(train_core['user']).tolist())

    val_rows, test_rows = [], []
    for uid, tu, vu, su, grp_starts, grp_ends in user_pos_records:
        if uid not in core_users:
            continue
        val_done = False
        test_done = False
        for gs, ge in zip(grp_starts, grp_ends):
            if gs < 3:
                continue
            split_id = int(su[gs])
            if split_id == 1 and val_done:
                continue
            if split_id == 2 and test_done:
                continue
            if split_id not in (1, 2):
                continue
            in_core = core_mask[vu[gs:ge]]
            if not in_core.any():
                continue
            target_v = int(vu[gs:ge][in_core][0])
            target_t = int(tu[gs])
            h_start = max(0, gs - HIST)
            hist_v = vu[h_start:gs]
            x_row = np.full(HIST, n, dtype=np.int32)
            x_row[:len(hist_v)] = hist_v
            if split_id == 1:
                val_rows.append((uid, target_t, target_v, x_row))
                val_done = True
            else:
                test_rows.append((uid, target_t, target_v, x_row))
                test_done = True

    def pack(rows):
        return {
            'x': np.stack([r[3] for r in rows]).astype(np.int32),
            'y': np.array([r[2] for r in rows], dtype=np.int32),
            'user': np.array([r[0] for r in rows], dtype=np.int32),
            'time': np.array([r[1] for r in rows], dtype=np.int64),
            'warm': np.isin(np.array([r[2] for r in rows], dtype=np.int32), core_train_y),
        }

    return core_items, catalog_order, train_core, pack(val_rows), pack(test_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--v1', type=Path, default=Path('data/processed/kr1k_v1'))
    p.add_argument('--raw-cat', type=Path, default=Path('data/raw/KuaiRand-1K/data/video_features_basic_1k.csv'))
    p.add_argument('--out', type=Path, default=Path('data/processed/kr1k_v2'))
    args = p.parse_args()

    t0 = time.time()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    core_dir = out / 'scaling_core'
    core_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.v1 / 'catalog.npz') as cat:
        raw_ids = cat['raw_id'].astype(np.int32)
        tag = cat['tag'].astype(np.int16)
        author = cat['author'].astype(np.int32)
    n = len(raw_ids)
    print(f'Catalog N={n}', flush=True)

    feats = build_video_features(args.raw_cat, raw_ids, tag, author)
    np.savez_compressed(out / 'video_features.npz', **feats)
    print(f'Saved video_features.npz ({time.time()-t0:.1f}s)', flush=True)

    train, val, test_std, test_std_5x, train_y_uniq, user_pos_records = extract_sequences(args.v1, n)
    splits_meta = {}
    for name, d in [('train', train), ('val', val), ('test_std', test_std), ('test_std_5x', test_std_5x)]:
        np.savez_compressed(out / f'{name}.npz', **d)
        splits_meta[name] = {
            'samples': int(len(d['y'])),
            'users': int(np.unique(d['user']).size),
            'targets': int(np.unique(d['y']).size),
            'warm': int(d['warm'].sum()),
            'warm_rate': round(float(d['warm'].mean()), 6),
        }
        print(name, splits_meta[name], flush=True)

    core_items, catalog_order, train_core, val_core, test_core = build_scaling_core(args.v1, train, user_pos_records, n)
    np.save(core_dir / 'core_items.npy', core_items)
    np.save(core_dir / 'catalog_order.npy', catalog_order)
    core_meta = {}
    for name, d in [('train_core', train_core), ('val_core', val_core), ('test_core', test_core)]:
        np.savez_compressed(core_dir / f'{name}.npz', **d)
        core_meta[name] = {
            'samples': int(len(d['y'])),
            'users': int(np.unique(d['user']).size),
            'targets': int(np.unique(d['y']).size),
            'warm': int(d['warm'].sum()),
            'warm_rate': round(float(d['warm'].mean()), 6),
        }
        print(name, core_meta[name], flush=True)

    manifest = {
        'version': '1k-v2',
        'history': HIST,
        'bounds': BOUNDS,
        'n': n,
        'strictly_earlier_verified': True,
        'splits': splits_meta,
        'scaling_core': core_meta,
        'seconds': round(time.time() - t0, 2),
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    print(f'Prepared {out} in {manifest["seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
