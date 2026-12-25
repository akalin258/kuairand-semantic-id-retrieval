"""Recompute from saved predictions. No training, no model selection."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pure_data import save, digest, N


def score(ids,y):
    rank = np.where(ids==y[:,None],np.arange(1,ids.shape[1]+1),N+1).min(axis=1)
    return rank,dict(hr10=np.mean(rank<=10),ndcg10=np.mean((rank<=10)/np.log2(1+rank)),
                     recall100=np.mean(rank<=100))


def check(row,expected):
    for k,value in expected.items():
        assert np.isclose(row[k],value,rtol=0,atol=1e-10),(k,row[k],value)


def paired(out,split,pred,seq,cfg,dest):
    folder = out/split
    deltas = []
    rows = []
    diagnostics = []
    failures = []
    for seed in cfg['seeds']:
        ranks = {}
        sizes = []
        for key in ['tag','random']:
            name = f'{key}_{seed}'
            with np.load(out/(name+'_map.npz')) as code:
                group,slot,size = (code[k] for k in ('group','slot','sizes'))
            assert np.array_equal(np.bincount(group),size)
            assert (slot>=0).all() and (slot<size[group]).all()
            assert len(np.unique(group*size.max()+slot))==N
            sizes.append(size)
            if key=='tag':
                tag = pd.read_csv(out/'catalog.csv').tag_0.to_numpy()
                assert np.array_equal(np.unique(tag)[group],tag)
            with np.load(folder/(name+'.npz')) as data:
                ids,logp = data['ids'],data['group_logp']
                err = float(data['max_logsum_error'])
            assert err<1e-4 and np.allclose(np.exp(logp).sum(1),1,atol=1e-5)
            y = seq['y']
            ranks[key] = pred[name]
            miss = pred[name]>10
            prefix = logp.argmax(1)
            correct = prefix==group[y]
            diagnostics.append(dict(model=key,seed=seed,group_top1=correct.mean(),
                 misses_wrong_prefix=int((miss & ~correct).sum()),
                 misses_right_prefix=int((miss & correct).sum()),max_logsum_error=err))
            # Joint top 10 is exhaustive. Wrong prefix is diagnostic, not a pruned branch.
            if seed==cfg['seeds'][0]:
                for label,mask in [('prefix',~correct & (group[ids[:,0]]==prefix)),
                                   ('slot',correct & (group[ids[:,0]]==prefix))]:
                    matches = np.flatnonzero(mask & miss)
                    if not len(matches):
                        continue
                    i = matches[0]
                    failures.append(dict(model=key,seed=seed,type=label,index=int(i),
                        user=int(seq['user_id'][i]),history=seq['x'][i][seq['x'][i]!=N].tolist(),
                        target=int(y[i]),target_group=int(group[y[i]]),target_slot=int(slot[y[i]]),
                        target_group_p=float(np.exp(logp[i,group[y[i]]])),
                        top_group=int(prefix[i]),top_group_p=float(np.exp(logp[i,prefix[i]])),
                        top10=ids[i,:10].tolist(),top10_groups=group[ids[i,:10]].tolist(),
                        top10_slots=slot[ids[i,:10]].tolist()))
        assert np.array_equal(*sizes)
        a,b = [ranks[k]<=10 for k in ['tag','random']]
        d = a.astype(int)-b.astype(int)
        rows.append(dict(seed=seed,tag_hits=int(a.sum()),random_hits=int(b.sum()),
             both=int((a&b).sum()),tag_only=int((d>0).sum()),random_only=int((d<0).sum()),
             neither=int((~a&~b).sum()),delta_pp=100*d.mean()))
        deltas.append(d)
    pd.DataFrame(rows).to_csv(dest/'paired.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(dest/'diagnostics.csv',index=False)
    save(dest/'failure_examples.json',failures)
    d = np.mean(deltas,axis=0)
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    reps = np.array([100*d[rng.integers(len(d),size=len(d))].mean() for _ in range(cfg['bootstrap_reps'])])
    pd.DataFrame(dict(delta_pp=reps)).to_csv(dest/'bootstrap.csv',index=False)
    primary = dict(users=len(d),seeds=cfg['seeds'],delta_pp=100*d.mean(),
                   user_percentile95_pp=np.quantile(reps,[.025,.975]).tolist())
    save(dest/'primary.json',primary)
    print(split,primary)


def lists(out,split,seq):
    folder = out/split
    cat = pd.read_csv(out/'catalog.csv')
    source = json.loads((out/'config.json').read_text()).get('mns',{}).get('candidate_source','tower_2026')
    with np.load(folder/(source+'.npz')) as f:
        orig = f['ids']
    with np.load(folder/'lists.npz') as data:
        assert np.array_equal(data['tower'],orig[:,:10])
        assert np.array_equal(data['candidates'],np.sort(orig,axis=1))
        for _,row in pd.read_csv(folder/'reranking.csv').iterrows():
            ids = data[row.model]
            _,vals = score(ids,seq['y'])
            vals.pop('recall100')
            for field,col in [('tags10','tag_0'),('authors10','author_id')]:
                vals[field] = np.mean([len(set(v)-{0}) for v in cat[col].to_numpy()[ids]])
            check(row,vals)


def summarize(out,dest):
    assert (out/'done.json').is_file()
    cfg = json.loads((out/'config.json').read_text())
    hashes = json.loads((out/'locked.json').read_text())
    for name,sha in hashes.items():
        path = out/'source'/name if name.endswith('.py') else out/name
        assert digest(path)==sha
    logs = pd.read_json(out/'events.jsonl',lines=True,precise_float=True)
    logs.to_csv(dest/'timings.csv',index=False)
    train = logs[logs.stage=='train']
    train.to_csv(dest/'learning.csv',index=False)
    assert len(train)==cfg['epochs']*(3+int('mns' in cfg)+2*len(cfg['seeds']))
    if 'mns' in cfg:
        assert cfg['mns']['candidate_source']=='tower_mns_2026'
        if not cfg['smoke']:
            assert json.loads((out/'validation_gate.json').read_text())['passed']
        cols = ['epoch','init','order','rng_end','steps']
        assert train[train.name=='tower_mns_2026'][cols].reset_index(drop=True).equals(
            train[train.name=='tower_2026'][cols].reset_index(drop=True))
    for row in train.itertuples():
        vals = np.load(out/f'{row.name}_e{int(row.epoch)}_loss.npy')
        assert len(vals)==row.steps and np.isfinite(vals).all()
        if row.name.startswith('tag_'):
            twin = train[(train.name==row.name.replace('tag','random'))&(train.epoch==row.epoch)].iloc[0]
            for key in ['init','order','rng_end','steps']:
                assert twin[key]==getattr(row,key)
    for split in (['val'] if cfg['smoke'] else ['val','test_std','test_rand']):
        folder = out/split
        sub = dest/split
        sub.mkdir()
        e = pd.read_parquet(folder/'exposure.parquet')
        truth = pd.read_parquet(out/(split+'_exposures.parquet')).iloc[:len(e)]
        assert truth.equals(e[truth.columns])
        for _,row in pd.read_csv(folder/'ranking.csv').iterrows():
            p = e[row.model].to_numpy(dtype=float)
            label = e.long_view.to_numpy()
            assert np.all((p>0)&(p<1))
            check(row,dict(auc=roc_auc_score(label,p),logloss=-np.log(np.where(label,p,1-p)).mean()))
        del e,truth
        if split=='test_rand':
            continue
        with np.load(out/(split+'.npz')) as f:
            seq = dict(f)
        pred = {}
        table = pd.read_csv(folder/'retrieval.csv')
        for row in table.to_dict(orient='records'):
            name = f"{row['model']}_{row['seed']}"
            with np.load(folder/(name+'.npz')) as f:
                assert np.array_equal(f['user_id'],seq['user_id'])
                assert np.array_equal(f['target'],seq['y'])
                ids,scores = f['ids'],f['scores']
            assert ids.shape==(len(seq['y']),100) and ids.min()>=0 and ids.max()<N
            assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
            diff = np.diff(scores,axis=1)
            assert np.all(diff<=0) and np.all(np.diff(ids,axis=1)[diff==0]>0)
            pred[name],values = score(ids,seq['y'])
            check(row,values)
        pd.DataFrame(dict(user_id=seq['user_id'],target=seq['y'],**pred)).to_csv(sub/'ranks.csv',index=False)
        summary = table.groupby('model',sort=False)[['hr10','ndcg10','recall100']].mean()
        summary['runs'] = table.groupby('model').size()
        summary.to_csv(sub/'means.csv')
        paired(out,split,pred,seq,cfg,sub)
        lists(out,split,seq)
    save(dest/'verified.json',dict(weights_and_source=len(hashes),training_epochs=len(train),
              train_seconds=train.seconds.sum(),peak_mib=logs.peak_alloc_mib.max(),
              max_rss_mib=logs.rss_mib.max(),min_available_mib=logs.available_mib.min()))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('--dest',default='analysis')
    args = ap.parse_args()
    dest = args.run/args.dest
    dest.mkdir()
    shutil.copy2(__file__,dest/'summarize_pure.py')
    summarize(args.run,dest)

