"""Train baselines, HSTU, paired 2-level SIDs, and 3-level RQ-KMeans + Trie Beam Search on KuaiRand-1K."""
from pathlib import Path
import argparse, json, shutil, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def codebook_2level(tag, seed, mode, width=2048, author=None, duration=None):
    rng = np.random.default_rng(seed)
    n = len(tag)
    perm = rng.permutation(n)
    if mode == 'tag_author' and author is not None and duration is not None:
        dur_bin = np.clip((duration * 4.0).astype(np.int32), 0, 64)
        # Lexsort by (tag, author, dur_bin, perm) -> perm is tie-breaker
        idx = np.lexsort((perm, dur_bin, author, tag))
        order = idx
    else:
        order = perm[np.argsort(tag[perm], kind='stable')]
    _, counts = np.unique(tag, return_counts=True)
    sizes = np.concatenate([np.minimum(width, c - np.arange(0, c, width)) for c in counts])
    if mode == 'random':
        order = rng.permutation(order)
    g = np.empty(n, np.int32)
    s = np.empty(n, np.int32)
    g[order] = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    s[order] = np.arange(n, dtype=np.int32) - np.repeat(sizes.cumsum() - sizes, sizes)
    inv = np.full((len(sizes), width), n, np.int32)
    inv[g, s] = np.arange(n, dtype=np.int32)
    assert np.array_equal(inv[g, s], np.arange(n))
    return g, s, inv


def build_feature_matrix(feats: dict[str, np.ndarray], seed: int) -> np.ndarray:
    tag = feats['tag'].astype(np.int32)
    n = len(tag)
    n_tag = int(tag.max()) + 1
    parts = []

    def onehot(arr, num_cls, weight):
        out = np.zeros((n, num_cls), dtype=np.float32)
        out[np.arange(n), np.clip(arr, 0, num_cls - 1)] = weight
        return out

    parts.append(onehot(tag, n_tag, 2.0))
    for key in ('video_type', 'upload_type', 'music_type'):
        if key in feats:
            arr = feats[key].astype(np.int32)
            parts.append(onehot(arr, int(arr.max()) + 1, 0.5))

    num_cols = []
    for key in ('duration', 'width', 'height', 'aspect'):
        if key in feats:
            v = feats[key].astype(np.float32)
            v = (v - v.mean()) / max(float(v.std()), 1e-4)
            num_cols.append(v * 0.5)
    if num_cols:
        parts.append(np.stack(num_cols, axis=1))

    if 'author' in feats:
        x64 = feats['author'].astype(np.uint64) + np.uint64((seed * 0x9E3779B97F4A7C15 + 1) & 0xFFFFFFFFFFFFFFFF)
        cols = []
        for k in range(16):
            z = (x64 ^ np.uint64(((k + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
            cols.append(((z & np.uint64(0xFFFFFF)).astype(np.float32) / 16777216.0) * 2.0 - 1.0)
        av = np.stack(cols, axis=1)
        av /= np.maximum(np.linalg.norm(av, axis=1, keepdims=True), 1e-6)
        parts.append(av * 1.2)

    X = np.concatenate(parts, axis=1).astype(np.float32)
    return X


@torch.no_grad()
def fit_rqkmeans(feats: dict[str, np.ndarray], seed: int, dev: str, levels=3, k=64, iters=20):
    X_cpu = build_feature_matrix(feats, seed)
    n, d = X_cpu.shape
    rng = np.random.default_rng(seed)
    codes = np.empty((n, levels), dtype=np.uint8)
    sample_n = min(n, 200000)
    chunk = 500000

    for lvl in range(levels):
        s_idx = rng.choice(n, size=sample_n, replace=False)
        S = torch.from_numpy(X_cpu[s_idx]).to(dev)
        c_idx = torch.randperm(sample_n, device=dev, generator=torch.Generator(device=dev).manual_seed(seed + lvl))[:k]
        C = S[c_idx].clone()
        s_sq = (S * S).sum(1, keepdim=True)
        for _ in range(iters):
            c_sq = (C * C).sum(1).unsqueeze(0)
            dist = s_sq + c_sq - 2.0 * (S @ C.T)
            assign = dist.argmin(1)
            new_C = torch.zeros_like(C)
            counts = torch.bincount(assign, minlength=k)
            new_C.index_add_(0, assign, S)
            empty = counts == 0
            if empty.any():
                n_empty = int(empty.sum())
                fallback = S[torch.randint(sample_n, (n_empty,), device=dev)]
                new_C[empty] = fallback
                counts[empty] = 1
            C = new_C / counts.unsqueeze(1).float()

        c_sq = (C * C).sum(1).unsqueeze(0)
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            B = torch.from_numpy(X_cpu[start:end]).to(dev)
            b_sq = (B * B).sum(1, keepdim=True)
            assign = (b_sq + c_sq - 2.0 * (B @ C.T)).argmin(1)
            codes[start:end, lvl] = assign.cpu().numpy().astype(np.uint8)
            X_cpu[start:end] = (B - C[assign]).cpu().numpy()
        del S, C, s_sq, c_sq
    del X_cpu
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return codes


def build_trie_tables(codes: np.ndarray, freq_cpu: np.ndarray, k=64, max_per_leaf=100, dev='cpu'):
    n = len(codes)
    c1 = codes[:, 0].astype(np.int32)
    c2 = codes[:, 1].astype(np.int32)
    c3 = codes[:, 2].astype(np.int32)
    num_leaves = k * k * k

    valid_c1 = np.zeros(k, dtype=bool)
    valid_c2 = np.zeros((k, k), dtype=bool)
    valid_c3 = np.zeros((k, k, k), dtype=bool)
    valid_c1[c1] = True
    valid_c2[c1, c2] = True
    valid_c3[c1, c2, c3] = True

    leaf_id = c1 * (k * k) + c2 * k + c3
    item_ids = np.arange(n, dtype=np.int32)
    # Sort by (leaf_id asc, freq desc, item_id asc)
    order = np.lexsort((item_ids, -freq_cpu, leaf_id))
    sorted_leaf = leaf_id[order]
    sorted_item = item_ids[order]
    sorted_freq = freq_cpu[order].astype(np.float64)

    leaf_size = np.bincount(sorted_leaf, minlength=num_leaves)
    leaf_total_freq = np.bincount(sorted_leaf, weights=sorted_freq, minlength=num_leaves)

    leaf_items = np.full((num_leaves, max_per_leaf), n, dtype=np.int32)
    leaf_item_logp = np.full((num_leaves, max_per_leaf), -1e9, dtype=np.float32)

    grp_starts = np.flatnonzero(np.r_[True, sorted_leaf[1:] != sorted_leaf[:-1]])
    grp_ends = np.r_[grp_starts[1:], n]
    for gs, ge in zip(grp_starts, grp_ends):
        lid = int(sorted_leaf[gs])
        take = min(ge - gs, max_per_leaf)
        denom = leaf_total_freq[lid] + 0.1 * leaf_size[lid]
        probs = (sorted_freq[gs:gs + take] + 0.1) / max(denom, 1e-9)
        leaf_items[lid, :take] = sorted_item[gs:gs + take]
        leaf_item_logp[lid, :take] = np.log(probs).astype(np.float32)

    return {
        'c1': torch.tensor(c1, device=dev, dtype=torch.long),
        'c2': torch.tensor(c2, device=dev, dtype=torch.long),
        'c3': torch.tensor(c3, device=dev, dtype=torch.long),
        'valid_c1': torch.tensor(valid_c1, device=dev, dtype=torch.bool),
        'valid_c2': torch.tensor(valid_c2, device=dev, dtype=torch.bool),
        'valid_c3': torch.tensor(valid_c3, device=dev, dtype=torch.bool),
        'leaf_items': torch.tensor(leaf_items, device=dev, dtype=torch.long),
        'leaf_item_logp': torch.tensor(leaf_item_logp, device=dev, dtype=torch.float32),
        'leaf_id_cpu': leaf_id,
    }


class HSTUBlock(nn.Module):
    def __init__(self, d=64, heads=2, max_len=20, drop=0.1):
        super().__init__()
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.max_len = max_len
        self.norm1 = nn.LayerNorm(d)
        self.uvqk = nn.Linear(d, d * 4)
        self.rel_bias = nn.Parameter(torch.zeros(heads, max_len))
        dist = (torch.arange(max_len)[:, None] - torch.arange(max_len)[None, :]).clamp(min=0)
        self.register_buffer('rel_idx', dist)
        self.norm2 = nn.LayerNorm(d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, causal):
        B, L, _ = x.shape
        h = self.norm1(x)
        u, v, q, k = self.uvqk(h).chunk(4, dim=-1)
        q = q.view(B, L, self.heads, self.dh).transpose(1, 2)
        k = k.view(B, L, self.heads, self.dh).transpose(1, 2)
        v = v.view(B, L, self.heads, self.dh).transpose(1, 2)
        bias = self.rel_bias[:, self.rel_idx].unsqueeze(0)  # (1, H, L, L)
        attn = F.silu((q @ k.transpose(-2, -1)) * (self.dh ** -0.5) + bias)
        attn = attn.masked_fill(causal, 0.0) / L
        y = (attn @ v).transpose(1, 2).contiguous().view(B, L, self.d)
        y = self.norm2(y) * F.silu(u)
        return x + self.drop(self.proj(y))


class Retriever(nn.Module):
    def __init__(self, kind, n, history_n, groups=0, width=0, k_rq=64, d=64):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(history_n + 1, d, padding_idx=history_n)
        if kind == 'tower':
            self.user = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        elif kind == 'hstu':
            self.pos = nn.Embedding(20, d)
            self.layers = nn.ModuleList(HSTUBlock(d, 2, 20, 0.1) for _ in range(2))
            self.register_buffer('causal', torch.ones(20, 20, dtype=torch.bool).triu(1))
        else:
            self.pos = nn.Embedding(20, d)
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(d, 2, 128, 0.1, activation='gelu', batch_first=True) for _ in range(2)
            )
            self.register_buffer('causal', torch.ones(20, 20, dtype=torch.bool).triu(1))

        if kind == 'rqkmeans':
            self.e1 = nn.Embedding(k_rq, d)
            self.e2 = nn.Embedding(k_rq, d)
            self.head1 = nn.Linear(d, k_rq)
            self.head2 = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, k_rq))
            self.head3 = nn.Sequential(nn.Linear(d * 3, d), nn.GELU(), nn.Linear(d, k_rq))
        elif groups:
            self.group = nn.Linear(d, groups)
            self.gemb = nn.Embedding(groups, d)
            self.slot = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, width))
        else:
            self.item = nn.Embedding(n, d)
            nn.init.normal_(self.item.weight, std=0.02)

    def encode(self, x, length):
        z = self.emb(x)
        if self.kind == 'tower':
            return self.user(z.sum(1) / length[:, None])
        z = z + self.pos.weight
        for block in self.layers:
            if self.kind == 'hstu':
                z = block(z, self.causal)
            else:
                z = block(z, src_mask=self.causal)
        return z[torch.arange(len(x), device=x.device), length - 1]

    def slots(self, h, g):
        return self.slot(torch.cat([h, self.gemb(g)], dim=-1))


def pack(data, lookup, dev):
    x = data['x']
    return (
        torch.tensor(lookup[x], device=dev, dtype=torch.long),
        torch.tensor((x < len(lookup) - 1).sum(1), device=dev),
        torch.tensor(data['y'], device=dev, dtype=torch.long),
    )


@torch.no_grad()
def retrieve_2level_or_dense(net, sample, n, inv=None, chunk=64, limit=100):
    net.eval()
    xs, ls, _ = sample
    dev = xs.device
    answer = []
    for x, length in zip(xs.split(chunk), ls.split(chunk)):
        h = net.encode(x, length)
        score = torch.full((len(x), limit), -torch.inf, device=dev)
        pred = torch.full_like(score, n, dtype=torch.long)
        if inv is None:
            for left in range(0, n, 65536):
                val = h @ net.item.weight[left:left + 65536].T
                b, j = val.topk(min(limit, val.shape[1]))
                score, idx = torch.cat([score, b], 1).topk(limit)
                pred = torch.cat([pred, j + left], 1).gather(1, idx)
        else:
            logg = net.group(h).log_softmax(-1)
            for left in range(0, len(inv), 32):
                lib = inv[left:left + 32]
                g = torch.arange(left, left + len(lib), device=dev)
                z = net.slots(h[:, None].expand(-1, len(g), -1), g.expand(len(x), -1))
                z = z.masked_fill(lib.eq(n)[None], -torch.inf)
                val = logg[:, g, None] + z.log_softmax(-1)
                b, j = val.flatten(1).topk(min(limit, val.shape[1] * val.shape[2]))
                score, idx = torch.cat([score, b], 1).topk(limit)
                pred = torch.cat([pred, lib.flatten()[j]], 1).gather(1, idx)
        assert score.isfinite().all() and pred.max() < n
        answer.append(pred.cpu().numpy().astype('int32'))
    return np.vstack(answer)


@torch.no_grad()
def retrieve_rqkmeans_beam(net, sample, n, trie, pop_top100, beam=128, k_rq=64, chunk=64, limit=100):
    net.eval()
    xs, ls, ys = sample
    dev = xs.device
    valid_c1 = trie['valid_c1']
    valid_c2 = trie['valid_c2']
    valid_c3 = trie['valid_c3']
    leaf_items = trie['leaf_items']
    leaf_item_logp = trie['leaf_item_logp']

    all_preds = []
    leaf_hits = 0
    for x, length, y_true in zip(xs.split(chunk), ls.split(chunk), ys.split(chunk)):
        B = len(x)
        h = net.encode(x, length)  # (B, d)
        # Step 1
        lp1 = net.head1(h).masked_fill(~valid_c1[None], -torch.inf).log_softmax(-1)  # (B, 64)
        b1 = min(beam, k_rq)
        s1, c1 = lp1.topk(b1, dim=-1)  # (B, b1)

        # Step 2
        h_exp1 = h[:, None, :].expand(B, b1, -1)
        e1_tok = net.e1(c1)
        logits2 = net.head2(torch.cat([h_exp1, e1_tok], dim=-1))  # (B, b1, 64)
        mask2 = valid_c2[c1]  # (B, b1, 64)
        lp2 = logits2.masked_fill(~mask2, -torch.inf).log_softmax(-1)
        cand2_s = (s1.unsqueeze(-1) + lp2).view(B, b1 * k_rq)
        b2 = min(beam, b1 * k_rq)
        s2, idx2 = cand2_s.topk(b2, dim=-1)
        prev1 = idx2 // k_rq
        c2 = idx2 % k_rq
        c1_2 = c1.gather(1, prev1)

        # Step 3
        h_exp2 = h[:, None, :].expand(B, b2, -1)
        e1_2 = net.e1(c1_2)
        e2_2 = net.e2(c2)
        logits3 = net.head3(torch.cat([h_exp2, e1_2, e2_2], dim=-1))  # (B, b2, 64)
        mask3 = valid_c3[c1_2, c2]  # (B, b2, 64)
        lp3 = logits3.masked_fill(~mask3, -torch.inf).log_softmax(-1)
        cand3_s = (s2.unsqueeze(-1) + lp3).view(B, b2 * k_rq)
        s3, idx3 = cand3_s.topk(beam, dim=-1)
        prev2 = idx3 // k_rq
        c3 = idx3 % k_rq
        c1_3 = c1_2.gather(1, prev2)
        c2_3 = c2.gather(1, prev2)

        leaves = c1_3 * (k_rq * k_rq) + c2_3 * k_rq + c3  # (B, beam)
        true_leaves = trie['c1'][y_true] * (k_rq * k_rq) + trie['c2'][y_true] * k_rq + trie['c3'][y_true]
        leaf_hits += int((leaves == true_leaves[:, None]).any(1).sum())

        cands = leaf_items[leaves]  # (B, beam, 100)
        cand_scores = s3.unsqueeze(-1) + leaf_item_logp[leaves]  # (B, beam, 100)
        cand_scores = cand_scores.masked_fill(cands == n, -torch.inf)
        top_scores, top_idx = cand_scores.view(B, -1).topk(limit, dim=-1)
        preds = cands.view(B, -1).gather(1, top_idx)

        # Guarantee >= 100 valid unique items if top-beam leaves collectively hold < 100 items
        bad = ~top_scores.isfinite() | (preds >= n)
        if bad.any():
            preds_np = preds.cpu().numpy().astype('int32')
            bad_np = bad.cpu().numpy()
            for r in np.flatnonzero(bad_np.any(1)):
                valid_row = [int(v) for v, bflag in zip(preds_np[r], bad_np[r]) if not bflag and v < n]
                seen = set(valid_row)
                for pv in pop_top100:
                    if int(pv) not in seen:
                        valid_row.append(int(pv))
                        seen.add(int(pv))
                    if len(valid_row) == limit:
                        break
                preds_np[r] = np.array(valid_row[:limit], dtype=np.int32)
            all_preds.append(preds_np)
        else:
            all_preds.append(preds.cpu().numpy().astype('int32'))
    return np.vstack(all_preds), leaf_hits / max(len(ys), 1)


@torch.no_grad()
def eval_val_loss(net, val_batch, n, freq, train_len, kind, g, s, inv, trie, batch_size, neg_k, seed_val, dev):
    net.eval()
    vx, vlen, vy = val_batch
    rng_val = torch.Generator(device=dev).manual_seed(seed_val)
    total_loss = 0.0
    total_count = 0
    for start in range(0, len(vy), batch_size):
        bx = vx[start:start + batch_size]
        bl = vlen[start:start + batch_size]
        target = vy[start:start + batch_size]
        h = net.encode(bx, bl)
        if kind == 'rqkmeans':
            t1, t2, t3 = trie['c1'][target], trie['c2'][target], trie['c3'][target]
            l1 = net.head1(h).masked_fill(~trie['valid_c1'][None], -torch.inf)
            l2 = net.head2(torch.cat([h, net.e1(t1)], -1)).masked_fill(~trie['valid_c2'][t1], -torch.inf)
            l3 = net.head3(torch.cat([h, net.e1(t1), net.e2(t2)], -1)).masked_fill(~trie['valid_c3'][t1, t2], -torch.inf)
            loss = F.cross_entropy(l1, t1) + F.cross_entropy(l2, t2) + F.cross_entropy(l3, t3)
        elif inv is not None:
            groups = g[target]
            z = net.slots(h, groups).masked_fill(inv[groups] == n, -torch.inf)
            loss = F.cross_entropy(net.group(h), groups) + F.cross_entropy(z, s[target])
        else:
            candidates = torch.cat([target, torch.randint(n, (neg_k,), device=dev, generator=rng_val)])
            q = ((len(target) - 1) * freq[candidates] / train_len + neg_k / n) / (len(target) - 1 + neg_k)
            scores = h @ net.item(candidates).T - q.log()
            dup = (target[:, None] == candidates[None, :]).fill_diagonal_(False)
            loss = F.cross_entropy(scores.masked_fill(dup, -torch.inf), torch.arange(len(target), device=dev))
        total_loss += float(loss) * len(target)
        total_count += len(target)
    return total_loss / max(total_count, 1)


def evaluate(ids, d, tags, train_y_mask):
    hit = ids == d['y'][:, None]
    assert not np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
    out = {
        'users': len(ids),
        'HR10': float(hit[:, :10].any(1).mean()),
        'NDCG10': float((hit[:, :10] / np.log2(np.arange(2, 12))).sum(1).mean()),
        'HR100': float(hit.any(1).mean()),
        'top1_tag_acc': float((tags[ids[:, 0]] == tags[d['y']]).mean()),
        'top10_tag_hit': float((tags[ids[:, :10]] == tags[d['y']][:, None]).any(1).mean()),
        'top10_in_train_y': float(train_y_mask[ids[:, :10]].mean()),
    }
    for name, mask in [('warm', d['warm']), ('cold', ~d['warm'])]:
        cnt = int(mask.sum())
        out[name + '_n'] = cnt
        out[name + '_hits100'] = int(hit[mask].any(1).sum())
        if cnt:
            sub = hit[mask]
            out[name + '_HR10'] = float(sub[:, :10].any(1).mean())
            out[name + '_NDCG10'] = float((sub[:, :10] / np.log2(np.arange(2, 12))).sum(1).mean())
            out[name + '_HR100'] = float(sub.any(1).mean())
        else:
            out[name + '_HR10'] = 0.0
            out[name + '_NDCG10'] = 0.0
            out[name + '_HR100'] = 0.0
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data/processed/kr1k_v2'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch', type=int, default=None)
    parser.add_argument('--lr', type=float, default=0.0015)
    parser.add_argument('--neg-k', type=int, default=512)
    parser.add_argument('--slots', type=int, default=None)
    parser.add_argument('--beams', type=int, nargs='+', default=[32, 64, 128])
    parser.add_argument(
        '--models',
        nargs='+',
        choices=['tower', 'seq', 'hstu', 'tag', 'tag_author', 'random', 'rqkmeans'],
        default=['tower', 'seq', 'hstu', 'tag', 'tag_author', 'random', 'rqkmeans'],
    )
    parser.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028])
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    root = args.data
    smoke = args.smoke
    epochs = args.epochs if args.epochs is not None else (1 if smoke else 4)
    batch_size = args.batch if args.batch is not None else (256 if smoke else 512)
    slots = args.slots if args.slots is not None else (64 if smoke else 2048)

    feat_path = root / 'video_features.npz'
    if feat_path.exists():
        with np.load(feat_path) as vf:
            feats = {k: vf[k] for k in vf.files}
    else:
        with np.load(root / 'catalog.npz') as cat:
            feats = {k: cat[k] for k in ('tag', 'author', 'duration') if k in cat.files}
    n = len(feats['tag'])

    split_names = ['train', 'val', 'test_std']
    if (root / 'test_std_5x.npz').exists() and not smoke:
        split_names.append('test_std_5x')
    data = {}
    for part in split_names:
        with np.load(root / f'{part}.npz') as d:
            data[part] = {k: d[k] for k in d.files}

    if smoke:
        for split, d in data.items():
            lim = 2048 if split == 'train' else 64
            for k in d:
                d[k] = d[k][:lim]
        active = np.unique(np.concatenate([np.arange(4096)] + [v for d in data.values() for v in [d['x'].ravel(), d['y']]]))
        assert active[-1] == n
        idx_map = active[:-1]
        feats = {k: arr[idx_map] for k, arr in feats.items()}
        n = len(feats['tag'])
        for d in data.values():
            for k in ['x', 'y']:
                d[k] = np.searchsorted(active, d[k])
            d['warm'] = np.isin(d['y'], data['train']['y'])

    tags = feats['tag']
    tr = data['train']
    history = np.unique(tr['x'])
    history = history[history < n]
    lookup = np.full(n + 1, len(history), np.int32)
    lookup[history] = np.arange(len(history), dtype=np.int32)
    np.save(out / 'history_ids.npy', history)

    batches = {k: pack(v, lookup, dev) for k, v in data.items()}
    x, length, y = batches['train']
    freq = torch.bincount(y, minlength=n)
    freq_cpu = freq.cpu().numpy()
    train_y_mask = freq_cpu > 0

    config = dict(
        models=args.models,
        seeds=args.seeds,
        smoke=smoke,
        N=n,
        history_items=len(history),
        device=torch.cuda.get_device_name() if dev == 'cuda' else dev,
        torch=torch.__version__,
        epochs=epochs,
        batch=batch_size,
        lr=args.lr,
        neg_k=args.neg_k,
        slots=slots,
        beams=args.beams,
    )
    print(config, flush=True)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    shutil.copyfile(__file__, out / 'train_v2.py')
    if (root / 'manifest.json').exists():
        shutil.copyfile(root / 'manifest.json', out / 'input.json')

    def record(row):
        with (out / 'metrics.jsonl').open('a') as log:
            log.write(json.dumps(row) + '\n')
        print(row, flush=True)

    def save_preds(name, split, top, infer_sec=None, extra=None):
        sample = data[split]
        np.savez_compressed(out / f'{name}_{split}.npz', ids=top, target=sample['y'], user=sample['user'], warm=sample['warm'])
        row = dict(name=name, split=split, **evaluate(top, sample, tags, train_y_mask))
        if infer_sec is not None:
            row['infer_sec'] = round(infer_sec, 4)
            row['ms_per_user'] = round(infer_sec * 1000.0 / max(len(sample['y']), 1), 4)
        if extra:
            row.update(extra)
        record(row)

    pop = np.argsort(-freq_cpu, kind='stable')[:100].astype(np.int32)
    for split in [s for s in split_names if s != 'train']:
        save_preds('pop', split, np.tile(pop, (len(data[split]['y']), 1)))

    eval_splits = [s for s in split_names if s != 'train']
    for kind in args.models:
        multi_seed = kind in ('tag', 'tag_author', 'random', 'rqkmeans')
        seeds_to_run = args.seeds if (multi_seed and not smoke) else args.seeds[:1]
        for seed in seeds_to_run:
            name = f'{kind}_{seed}'
            torch.manual_seed(seed)
            if dev == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            inv = g = s = trie = None
            if kind in ('tag', 'tag_author', 'random'):
                codes = codebook_2level(tags, seed, kind, slots, feats.get('author'), feats.get('duration'))
                np.savez_compressed(out / f'{name}_map.npz', group=codes[0], slot=codes[1])
                g, s, inv = [torch.tensor(z, device=dev, dtype=torch.long) for z in codes]
            elif kind == 'rqkmeans':
                rq_codes = fit_rqkmeans(feats, seed, dev, levels=3, k=64, iters=20)
                np.savez_compressed(out / f'{name}_codes.npz', codes=rq_codes)
                trie = build_trie_tables(rq_codes, freq_cpu, k=64, max_per_leaf=100, dev=dev)

            net = Retriever(
                kind, n, len(history),
                groups=len(inv) if inv is not None else 0,
                width=inv.shape[1] if inv is not None else 0,
                k_rq=64, d=64,
            ).to(dev)
            params = sum(p.numel() for p in net.parameters())
            opt = torch.optim.AdamW(net.parameters(), lr=args.lr, fused=(dev == 'cuda'))
            rng = torch.Generator(device=dev).manual_seed(seed)

            for epoch in range(epochs):
                ep_start = time.perf_counter()
                net.train()
                losses = []
                for rows in torch.randperm(len(y), device=dev, generator=rng).split(batch_size):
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
                        z = net.slots(h, groups).masked_fill(inv[groups] == n, -torch.inf)
                        loss = F.cross_entropy(net.group(h), groups) + F.cross_entropy(z, s[target])
                    else:
                        candidates = torch.cat([target, torch.randint(n, (args.neg_k,), device=dev, generator=rng)])
                        q = ((len(rows) - 1) * freq[candidates] / len(y) + args.neg_k / n) / (len(rows) - 1 + args.neg_k)
                        scores = h @ net.item(candidates).T - q.log()
                        dup = (target[:, None] == candidates[None, :]).fill_diagonal_(False)
                        loss = F.cross_entropy(scores.masked_fill(dup, -torch.inf), torch.arange(len(rows), device=dev))
                    loss.backward()
                    opt.step()
                    losses.append(loss.detach())

                vals = torch.stack(losses).cpu().numpy()
                assert np.isfinite(vals).all()
                np.save(out / f'{name}_{epoch}_loss.npy', vals)
                val_loss = eval_val_loss(net, batches['val'], n, freq, len(y), kind, g, s, inv, trie, batch_size, args.neg_k, seed + 10000 + epoch, dev)
                record(dict(
                    name=name, epoch=epoch + 1, loss=float(vals.mean()), val_loss=round(val_loss, 6),
                    epoch_sec=round(time.perf_counter() - ep_start, 2), sec=round(time.perf_counter() - start, 2)
                ))

            train_sec = round(time.perf_counter() - start, 2)
            torch.save(net.state_dict(), out / f'{name}.pt')

            if kind == 'rqkmeans':
                max_beam = max(args.beams)
                for split in eval_splits:
                    for bsz in args.beams:
                        if dev == 'cuda':
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        top, leaf_hit = retrieve_rqkmeans_beam(net, batches[split], n, trie, pop, beam=bsz)
                        if dev == 'cuda':
                            torch.cuda.synchronize()
                        t1 = time.perf_counter()
                        if bsz == max_beam:
                            save_preds(name, split, top, infer_sec=t1 - t0, extra={'beam': bsz, 'leaf_hit_beam': round(leaf_hit, 6)})
                        else:
                            row = dict(
                                name=f'{name}_beam{bsz}', split=split,
                                **evaluate(top, data[split], tags, train_y_mask),
                                beam=bsz, leaf_hit_beam=round(leaf_hit, 6),
                                infer_sec=round(t1 - t0, 4),
                                ms_per_user=round((t1 - t0) * 1000.0 / max(len(data[split]['y']), 1), 4),
                            )
                            record(row)
            else:
                for split in eval_splits:
                    if dev == 'cuda':
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    top = retrieve_2level_or_dense(net, batches[split], n, inv)
                    if dev == 'cuda':
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    save_preds(name, split, top, infer_sec=t1 - t0)

            record(dict(
                name=name, params=params, train_sec=train_sec, sec=round(time.perf_counter() - start, 2),
                peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == 'cuda' else None,
            ))
            del net, opt
            if inv is not None:
                del g, s, inv
            if trie is not None:
                del trie
            if dev == 'cuda':
                torch.cuda.empty_cache()

    print('DONE', flush=True)


if __name__ == '__main__':
    main()
