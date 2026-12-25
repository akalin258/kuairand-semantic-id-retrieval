"""Regression checks independent of the training loop. Requires a full prepared run."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


from pure_data import L, N, mapping
from pure_models import SID, Tower
from pure_eval import diversify, metrics


def histories(folder):
    # Independent reconstruction from exposures, no sequence preprocessing helpers.
    by_window = {}
    for split in ('train','val','test_std'):
        frame = pd.read_parquet(folder/f'{split}_exposures.parquet')
        frame = frame.loc[frame.long_view==1].sort_values(['user_id','time_ms'])
        single = frame.groupby(['user_id','time_ms']).video_id.transform('size').eq(1)
        seqs = {}
        for u,t,v in frame.loc[single,['user_id','time_ms','video_id']].itertuples(index=False,name=None):
            seqs.setdefault(u,[]).append((t,v))
        by_window[split] = seqs
        with np.load(folder/f'{split}.npz') as seq:
            actual = dict(seq)
        count = 0
        hist = np.full_like(actual['x'],N)
        for u,events in sorted(seqs.items()):
            tr = by_window['train'].get(u,[])
            if len(tr)<3:
                continue
            if split=='train':
                prior,targets = tr[:3],tr[3:]
            else:
                prior,targets = tr[:],events[:1]
                if split=='test_std':
                    prior.extend(by_window['val'].get(u,[]))
            for t,v in targets:
                assert t>prior[-1][0]
                assert (u,t,v)==(actual['user_id'][count],actual['time_ms'][count],actual['y'][count])
                ids = [x[1] for x in prior[-L:]]
                hist[count,:len(ids)] = ids
                prior.append((t,v))
                count += 1
        assert count==len(hist) and np.array_equal(hist,actual['x'])
        print(split,count,'histories and targets OK')


@torch.inference_mode()
def models(folder):
    torch.set_num_threads(2)
    torch.manual_seed(77)
    tag = pd.read_csv(folder/'catalog.csv').tag_0.to_numpy()
    x = torch.randint(0,N,(5,L))
    x[0,3:] = N
    x[1,9:] = N
    x[2,15:] = N
    y = torch.tensor([1,5,1,6,6])
    for randomize in [False,True]:
        model = SID(mapping(tag,2026,randomize)).eval()
        scores,groups = model.decode(x)
        assert scores.shape==(len(y),N)
        assert torch.allclose(scores.exp().sum(1),torch.ones(len(x)),atol=1e-5)
        # Teacher-forced CE must match the marginal joint NLL under exact enumeration.
        torch.testing.assert_close(model.loss(x,y),-scores[torch.arange(len(y)),y].mean())
        left,_ = model.append_group(x,torch.zeros_like(y))
        right,slots = model.append_group(x,torch.ones_like(y))
        torch.testing.assert_close(left,right)
        assert (slots.exp()[:,~model.valid[1]]==0).all()
        for j in range(len(y)):
            prefix = x[j,x[j]!=N]
            a = model.head(model.encode(prefix[None])[:,-1])
            torch.testing.assert_close(a[0],left[j],atol=1e-5,rtol=1e-5)
    print('causality, padding, legality, teacher forcing and joint NLL OK')
    net = Tower().eval()
    m = net.query(x) @ net.item(y).T
    manual = torch.stack([torch.logsumexp(torch.cat((row[j:j+1],row[y!=y[j]])),0)-row[j] for j,row in enumerate(m)])
    torch.testing.assert_close(net.loss(x,y),manual.mean())
    print('in-batch duplicate mask OK')
    ids = np.array([list(range(10)),list(range(10))])
    m = metrics(ids,np.array([1,12]))
    assert m['hr10']==.5 and np.isclose(m['ndcg10'],.5/np.log2(3))
    values = np.arange(10,0,-1)[None].astype(float)*.05
    tag = np.array([[1,1,2,0,0,0,0,0,0,0]])
    author = np.array([[1,2,1,0,0,0,0,0,0,0]])
    assert diversify(values,tag,author)[0,:3].tolist()==[0,3,4]
    print('hand-computed HR/NDCG and repeated tag/author penalties OK')


def check_mns(folder):
    from pure_mns import mixture, mixed_logits, MixedSampler
    import tempfile
    torch.manual_seed(77)
    net = Tower()
    labels = np.array([0,1,1,1,4,4,1])
    emp = np.bincount(labels,minlength=N)/len(labels)
    for b in [1,4,24,256]:
        p = mixture(emp,b)
        assert (p>0).all() and np.isclose(p.sum(),1)
        np.testing.assert_allclose(p,((b-1)*emp+256/N)/(b+255))
    x = torch.randint(0,N,(4,L))
    y = torch.tensor([1,1,0,4])
    u = torch.tensor([1,0,4,N-1,N-1,7])
    cand = torch.cat([y,u])
    q = torch.tensor(mixture(emp,len(y),len(u)),dtype=torch.float32)
    scores = net.scores(x)
    actual = mixed_logits(net,x,y,u,q.log())
    for i in range(len(y)):
        for j,v in enumerate(cand):
            if j!=i and v==y[i]:
                assert actual[i,j].isneginf()
            else:
                torch.testing.assert_close(actual[i,j],scores[i,v]-q[v].log(),atol=2e-5,rtol=1e-5)
    loss = torch.nn.functional.cross_entropy(actual,torch.arange(len(y)))
    loss.backward()
    assert all(t.grad.isfinite().all() for t in net.parameters())
    assert net.item[0].weight.grad[N-1].abs().sum()>0
    with tempfile.TemporaryDirectory() as tmp:
        sampler = MixedSampler(labels,4,1,2026,'cpu',Path(tmp)/'toy.npz')
        tail = torch.tensor(labels[4:])
        draw = sampler.draws[0,1]
        expected = net.scores(x[:3])[:,torch.cat([tail,draw])]
        probs = torch.tensor((2*emp+256/N)/258,dtype=torch.float32)
        expected -= probs[torch.cat([tail,draw])].log()
        mask = tail[:,None]==torch.cat([tail,draw])[None,:]
        mask.diagonal().fill_(False)
        expected = torch.nn.functional.cross_entropy(expected.masked_fill(mask,-torch.inf),torch.arange(3))
        torch.testing.assert_close(sampler.loss(net,x[:3],tail,1,1),expected)
    print('mixed logQ, positive masks, retained repeats, zero-count gradient and last batch OK')
    if (folder/'mns_sampling.npz').exists():
        labels = np.load(folder/'train.npz')['y']
        freq = np.bincount(labels,minlength=N)/len(labels)
        with np.load(folder/'mns_sampling.npz') as f:
            np.testing.assert_array_equal(freq,f['empirical'])
            draws = f['draws']
            assert draws.shape==(4,1016,256)
            np.testing.assert_array_equal(draws,np.random.default_rng(2026).integers(N,size=draws.shape,dtype=np.int32))
            for b in [256,len(labels)%256]:
                np.testing.assert_allclose(f[f'q_{b}'],((b-1)*freq+256/N)/(b+255))
            assert np.unique(draws).size==N
            print('sampling replay and per-batch q verified, min uniform count', np.bincount(draws.ravel()).min())


if __name__=='__main__':
    folder = Path(sys.argv[1])
    histories(folder)
    models(folder)
    check_mns(folder)

