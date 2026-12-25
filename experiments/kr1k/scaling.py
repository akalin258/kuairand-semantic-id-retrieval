"""Priority 3 Catalog Scaling Experiments on KuaiRand-1K:
--part pool:    Sub-Exp 3A - Fixed full_v2 checkpoints evaluated on nested pools K in [50K, 100K, 500K, 1M, 4.37M].
--part retrain: Sub-Exp 3B - Retrained models on fixed core samples as target vocabulary N scales 50K -> 4.37M.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F

from train_v2 import (
    Retriever,
    build_trie_tables,
    codebook_2level,
    eval_val_loss,
    evaluate,
    fit_rqkmeans,
    pack,
    retrieve_rqkmeans_beam,
)

SCALES = [50000, 100000, 500000, 1000000, 4371868]


@torch.no_grad()
def retrieve_pool_subset(net, kind, sample, pool_ids_t, pool_mask_t, inv, trie, pop_in_pool, n_full, chunk=64, limit=100, beam=128):
    if kind == 'rqkmeans':
        # Filter leaf_items to items inside pool_mask_t
        li = trie['leaf_items']
        lp = trie['leaf_item_logp']
        valid_pool = torch.zeros(n_full + 1, device=pool_mask_t.device, dtype=torch.bool)
        valid_pool[:n_full] = pool_mask_t
        in_pool = valid_pool[li]
        trie_sub = dict(trie)
        trie_sub['leaf_items'] = torch.where(in_pool, li, n_full)
        trie_sub['leaf_item_logp'] = torch.where(in_pool, lp, torch.tensor(-1e9, device=lp.device))
        preds, leaf_hit = retrieve_rqkmeans_beam(net, sample, n_full, trie_sub, pop_in_pool, beam=beam, chunk=chunk, limit=limit)
        return preds, {'leaf_hit_beam': round(leaf_hit, 6)}

    net.eval()
    xs, ls, _ = sample
    dev = xs.device
    answer = []
    if inv is None:
        # Dense dot product strictly over the K items in pool_ids_t
        item_w = net.item.weight[pool_ids_t]
        k_len = len(pool_ids_t)
        for x, length in zip(xs.split(chunk), ls.split(chunk)):
            h = net.encode(x, length)
            score = torch.full((len(x), limit), -torch.inf, device=dev)
            pred = torch.full_like(score, n_full, dtype=torch.long)
            for left in range(0, k_len, 65536):
                val = h @ item_w[left:left + 65536].T
                b, j = val.topk(min(limit, val.shape[1]))
                score, idx = torch.cat([score, b], 1).topk(limit)
                pred = torch.cat([pred, pool_ids_t[j + left]], 1).gather(1, idx)
            assert score.isfinite().all() and pred.max() < n_full
            answer.append(pred.cpu().numpy().astype('int32'))
    else:
        # 2-level SID: full codebook conditional log-probs, candidate selection masked to pool_mask_t
        valid_pool = torch.zeros(n_full + 1, device=dev, dtype=torch.bool)
        valid_pool[:n_full] = pool_mask_t
        inv_masked = valid_pool[inv]
        group_has_pool = inv_masked.any(1)
        active_groups = group_has_pool.nonzero(as_tuple=True)[0]
        for x, length in zip(xs.split(chunk), ls.split(chunk)):
            h = net.encode(x, length)
            logg = net.group(h).log_softmax(-1)
            score = torch.full((len(x), limit), -torch.inf, device=dev)
            pred = torch.full_like(score, n_full, dtype=torch.long)
            for left in range(0, len(active_groups), 32):
                g = active_groups[left:left + 32]
                lib = inv[g]
                z = net.slots(h[:, None].expand(-1, len(g), -1), g.expand(len(x), -1))
                z = z.masked_fill(lib.eq(n_full)[None], -torch.inf)
                val = logg[:, g, None] + z.log_softmax(-1)
                val = val.masked_fill(~inv_masked[g][None], -torch.inf)
                b, j = val.flatten(1).topk(min(limit, val.shape[1] * val.shape[2]))
                score, idx = torch.cat([score, b], 1).topk(limit)
                pred = torch.cat([pred, lib.flatten()[j]], 1).gather(1, idx)
            assert score.isfinite().all() and pred.max() < n_full
            answer.append(pred.cpu().numpy().astype('int32'))
    return np.vstack(answer), {}


def run_pool_scaling(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    root = args.data
    ckpt = args.ckpt_dir

    with np.load(root / 'video_features.npz') as vf:
        tags = vf['tag']
    n_full = len(tags)

    history = np.load(ckpt / 'history_ids.npy')
    lookup = np.full(n_full + 1, len(history), np.int32)
    lookup[history] = np.arange(len(history), dtype=np.int32)

    with np.load(root / 'train.npz') as d:
        freq_cpu = np.bincount(d['y'], minlength=n_full)
    train_y_mask = freq_cpu > 0
    pop_order = np.argsort(-freq_cpu, kind='stable').astype(np.int32)

    data = {}
    for split in ('val', 'test_std'):
        with np.load(root / f'{split}.npz') as d:
            data[split] = {k: d[k] for k in d.files}
    batches = {split: pack(d, lookup, dev) for split, d in data.items()}

    # Build deterministic nested pools S_50K < S_100K < S_500K < S_1M < S_4.37M containing all val+test targets
    eval_targets = np.unique(np.concatenate([data['val']['y'], data['test_std']['y']])).astype(np.int32)
    in_eval = np.zeros(n_full, dtype=bool)
    in_eval[eval_targets] = True
    rest = np.flatnonzero(~in_eval).astype(np.int32)
    rng = np.random.default_rng(2026)
    nested_order = np.concatenate([eval_targets, rng.permutation(rest)]).astype(np.int32)

    models_spec = [
        ('tower', 'tower_2026'),
        ('seq', 'seq_2026'),
        ('hstu', 'hstu_2026'),
        ('tag', 'tag_2026'),
        ('tag_author', 'tag_author_2026'),
        ('random', 'random_2026'),
        ('rqkmeans', 'rqkmeans_2026'),
    ]

    def record(row):
        with (out / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(row, flush=True)

    for kind, mname in models_spec:
        pt_path = ckpt / f'{mname}.pt'
        if not pt_path.exists():
            print('Skip missing checkpoint:', pt_path)
            continue
        inv = trie = None
        if kind in ('tag', 'tag_author', 'random'):
            with np.load(ckpt / f'{mname}_map.npz') as m:
                g_np, s_np = m['group'].astype(np.int32), m['slot'].astype(np.int32)
            groups = int(g_np.max()) + 1
            width = int(s_np.max()) + 1
            # Reconstruct exact inv shape (groups, 2048)
            width = max(width, 2048) if (ckpt / 'config.json').exists() else width
            cfg = json.loads((ckpt / 'config.json').read_text())
            width = cfg.get('slots', 2048)
            inv_np = np.full((groups, width), n_full, np.int32)
            inv_np[g_np, s_np] = np.arange(n_full, dtype=np.int32)
            inv = torch.tensor(inv_np, device=dev, dtype=torch.long)
            net = Retriever(kind, n_full, len(history), groups=groups, width=width, d=64).to(dev)
        elif kind == 'rqkmeans':
            with np.load(ckpt / f'{mname}_codes.npz') as c:
                rq_codes = c['codes']
            trie = build_trie_tables(rq_codes, freq_cpu, k=64, max_per_leaf=100, dev=dev)
            net = Retriever(kind, n_full, len(history), k_rq=64, d=64).to(dev)
        else:
            net = Retriever(kind, n_full, len(history), d=64).to(dev)

        net.load_state_dict(torch.load(pt_path, map_location=dev))
        net.eval()
        params = sum(p.numel() for p in net.parameters())

        for K in SCALES:
            pool_ids = np.sort(nested_order[:K])
            pool_mask = np.zeros(n_full, dtype=bool)
            pool_mask[pool_ids] = True
            pool_ids_t = torch.tensor(pool_ids, device=dev, dtype=torch.long)
            pool_mask_t = torch.tensor(pool_mask, device=dev, dtype=torch.bool)
            pop_in_pool = pop_order[pool_mask[pop_order]][:100]

            for split in ('val', 'test_std'):
                if dev == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                preds, extra = retrieve_pool_subset(net, kind, batches[split], pool_ids_t, pool_mask_t, inv, trie, pop_in_pool, n_full)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                row = dict(
                    part='pool', K=K, model=mname, kind=kind, split=split, params=params,
                    **evaluate(preds, data[split], tags, train_y_mask),
                    infer_sec=round(t1 - t0, 4),
                    ms_per_user=round((t1 - t0) * 1000.0 / len(data[split]['y']), 4),
                    peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == 'cuda' else None,
                    **extra,
                )
                record(row)

        del net
        if inv is not None:
            del inv
        if trie is not None:
            del trie
        if dev == 'cuda':
            torch.cuda.empty_cache()
    print('POOL_SCALING_DONE', flush=True)


def run_retrain_scaling(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    root = args.data
    core_dir = root / 'scaling_core'

    catalog_order = np.load(core_dir / 'catalog_order.npy')
    with np.load(root / 'video_features.npz') as vf:
        feats_full = {k: vf[k] for k in vf.files}
    n_full = len(feats_full['tag'])

    data_orig = {}
    for s_key, fn in [('train', 'train_core.npz'), ('val', 'val_core.npz'), ('test_std', 'test_core.npz')]:
        with np.load(core_dir / fn) as d:
            data_orig[s_key] = {k: d[k] for k in d.files}

    # Keep history vocabulary invariant across all target catalog scales N_k
    history = np.unique(data_orig['train']['x'])
    history = history[history < n_full]
    lookup = np.full(n_full + 1, len(history), np.int32)
    lookup[history] = np.arange(len(history), dtype=np.int32)

    def record(row):
        with (out / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(row, flush=True)

    seed = 2026
    for N_k in SCALES:
        act_ids = catalog_order[:N_k]
        inv_map = np.full(n_full + 1, N_k, dtype=np.int32)
        inv_map[act_ids] = np.arange(N_k, dtype=np.int32)

        feats_k = {k: arr[act_ids] for k, arr in feats_full.items()}
        tags_k = feats_k['tag']
        data_k = {}
        for sk, d in data_orig.items():
            dk = {k: v.copy() for k, v in d.items()}
            dk['y'] = inv_map[d['y']]
            assert (dk['y'] < N_k).all()
            data_k[sk] = dk

        # Keep history indices invariant via fixed lookup on original IDs
        batches = {sk: pack(data_k[sk], lookup, dev) for sk in ('train', 'val', 'test_std')}
        x, length, y = batches['train']
        freq = torch.bincount(y, minlength=N_k)
        freq_cpu = freq.cpu().numpy()
        train_y_mask = freq_cpu > 0
        pop = np.argsort(-freq_cpu, kind='stable')[:100].astype(np.int32)

        for sk in ('val', 'test_std'):
            record(dict(
                part='retrain', N=N_k, model='pop', kind='pop', split=sk, params=0,
                **evaluate(np.tile(pop, (len(data_k[sk]['y']), 1)), data_k[sk], tags_k, train_y_mask),
            ))

        slots_k = max(256, min(2048, int(round((N_k ** 0.5) / 64.0) * 64)))
        for kind in ('tower', 'seq', 'tag', 'random', 'rqkmeans'):
            torch.manual_seed(seed)
            if dev == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            t_start = time.perf_counter()
            inv = g = s = trie = None
            if kind in ('tag', 'random'):
                codes = codebook_2level(tags_k, seed, kind, slots_k)
                g, s, inv = [torch.tensor(z, device=dev, dtype=torch.long) for z in codes]
            elif kind == 'rqkmeans':
                rq_codes = fit_rqkmeans(feats_k, seed, dev, levels=3, k=64, iters=20)
                trie = build_trie_tables(rq_codes, freq_cpu, k=64, max_per_leaf=100, dev=dev)

            net = Retriever(
                kind, N_k, len(history),
                groups=len(inv) if inv is not None else 0,
                width=inv.shape[1] if inv is not None else 0,
                k_rq=64, d=64,
            ).to(dev)
            params = sum(p.numel() for p in net.parameters())
            opt = torch.optim.AdamW(net.parameters(), lr=args.lr, fused=(dev == 'cuda'))
            rng = torch.Generator(device=dev).manual_seed(seed)

            last_train_loss = last_val_loss = 0.0
            for epoch in range(args.epochs):
                net.train()
                losses = []
                for rows in torch.randperm(len(y), device=dev, generator=rng).split(args.batch):
                    opt.zero_grad(set_to_none=True)
                    h = net.encode(x[rows], length[rows])
                    target = y[rows]
                    if kind == 'rqkmeans':
                        t1, t2, t3 = trie['c1'][target], trie['c2'][target], trie['c3'][target]
                        l1 = net.head1(h).masked_fill(~trie['valid_c1'][None], -torch.inf)
                        l2 = net.head2(torch.cat([h, net.e1(t1)], -1)).masked_fill(~trie['valid_c2'][t1], -torch.inf)
                        l3 = net.head3(torch.cat([h, net.e1(t1), net.e2(t2)], -1)).masked_fill(~trie['valid_c3'][t1, t2], -torch.inf)
                        loss = F.cross_entropy(l1, t1) + F.cross_entropy(l2, t2) + F.cross_entropy(l3, t3)
                    elif inv is not None:
                        groups = g[target]
                        z = net.slots(h, groups).masked_fill(inv[groups] == N_k, -torch.inf)
                        loss = F.cross_entropy(net.group(h), groups) + F.cross_entropy(z, s[target])
                    else:
                        candidates = torch.cat([target, torch.randint(N_k, (args.neg_k,), device=dev, generator=rng)])
                        q = ((len(rows) - 1) * freq[candidates] / len(y) + args.neg_k / N_k) / (len(rows) - 1 + args.neg_k)
                        scores = h @ net.item(candidates).T - q.log()
                        dup = (target[:, None] == candidates[None, :]).fill_diagonal_(False)
                        loss = F.cross_entropy(scores.masked_fill(dup, -torch.inf), torch.arange(len(rows), device=dev))
                    loss.backward()
                    opt.step()
                    losses.append(loss.detach())
                vals = torch.stack(losses).cpu().numpy()
                assert np.isfinite(vals).all()
                last_train_loss = float(vals.mean())
                last_val_loss = eval_val_loss(net, batches['val'], N_k, freq, len(y), kind, g, s, inv, trie, args.batch, args.neg_k, seed + 10000 + epoch, dev)

            train_sec = round(time.perf_counter() - t_start, 2)
            peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == 'cuda' else None

            from train_v2 import retrieve_2level_or_dense
            for sk in ('val', 'test_std'):
                if dev == 'cuda':
                    torch.cuda.synchronize()
                it0 = time.perf_counter()
                extra = {}
                if kind == 'rqkmeans':
                    preds, leaf_hit = retrieve_rqkmeans_beam(net, batches[sk], N_k, trie, pop, beam=128)
                    extra['leaf_hit_beam'] = round(leaf_hit, 6)
                else:
                    preds = retrieve_2level_or_dense(net, batches[sk], N_k, inv)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                it1 = time.perf_counter()
                row = dict(
                    part='retrain', N=N_k, model=f'{kind}_{seed}', kind=kind, split=sk,
                    params=params, groups=len(inv) if inv is not None else 0, slots=slots_k if inv is not None else 0,
                    train_loss=round(last_train_loss, 6), val_loss=round(last_val_loss, 6),
                    train_sec=train_sec, peak_MiB=peak_mib,
                    **evaluate(preds, data_k[sk], tags_k, train_y_mask),
                    infer_sec=round(it1 - it0, 4),
                    ms_per_user=round((it1 - it0) * 1000.0 / len(data_k[sk]['y']), 4),
                    **extra,
                )
                record(row)

            del net, opt
            if inv is not None:
                del g, s, inv
            if trie is not None:
                del trie
            if dev == 'cuda':
                torch.cuda.empty_cache()

    print('RETRAIN_SCALING_DONE', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--part', choices=['pool', 'retrain'], required=True)
    p.add_argument('--data', type=Path, default=Path('data/processed/kr1k_v2'))
    p.add_argument('--ckpt-dir', type=Path, default=Path('outputs/kr1k/full_v2'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=0.0015)
    p.add_argument('--neg-k', type=int, default=512)
    args = p.parse_args()
    if args.part == 'pool':
        run_pool_scaling(args)
    else:
        run_retrain_scaling(args)


if __name__ == '__main__':
    main()
