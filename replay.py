"""Replay the full Pure test set with fixed models. No training, no network."""
import sys, json, argparse, csv
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
local=here/'snapshot'
root=local if local.exists() else here.parents[1]/'outputs/pure/20261215_155202_086440_full'
parser=argparse.ArgumentParser()
parser.add_argument('--predict',action='store_true',help='load weights and recompute scores for every test user')
args=parser.parse_args()
if args.predict:
    import torch
    sys.path.insert(0,str(root/'source'))
    from infer_pure import load_model
    torch.set_num_threads(4)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    print('Full inference',torch.__version__,dev,flush=True)
    if not (root/'test_std.npz').exists():
        parser.error("Run prepare_pure.py with the extracted KuaiRand-Pure data directory first.")
    test=np.load(root/'test_std.npz')
    X=torch.as_tensor(test['x'],device=dev,dtype=torch.long)
    @torch.inference_mode()
    def predict(name):
        m=load_model(root,name,dev)
        arr=[]
        for x in X.split(64 if name.startswith(('tag','random')) else 256):
            z=m.expand(len(x),-1) if torch.is_tensor(m) else m.scores(x)
            arr.append(torch.argsort(z,dim=1,descending=True,stable=True)[:,:100].cpu().numpy())
        return np.concatenate(arr)
small=here/'ranks.npz'
ref=np.load(small) if small.is_file() else None
out={}
metrics={}
for kind in ['pop','tower','tower_mns','sasrec','tag','random']:
    values=[]
    for seed in ([0] if kind=='pop' else [2026,2027,2028] if kind in ('tag','random') else [2026]):
        name=f'{kind}_{seed}'
        if ref is not None:
            expected=ref[name]
        else:
            with np.load(root/'test_std'/(name+'.npz')) as f:
                y=f['target']
                expected=np.where(f['ids']==y[:,None],np.arange(1,101),101).min(1)
                if args.predict: assert np.array_equal(y,test['y'])
        if args.predict:
            ids=predict(name)
            rank=np.where(ids==test['y'][:,None],np.arange(1,101),101).min(1)
            print(name,'different capped ranks:',int((rank!=expected).sum()),flush=True)
        else:rank=expected
        out[name]=rank.astype('uint8')
        values.append([(rank<=10).mean(),np.mean((rank<=10)/np.log2(rank.astype(float)+1)),(rank<=100).mean()])
    metrics[kind]=np.mean(values,axis=0)
    print(kind,*[round(v,9) for v in metrics[kind]],flush=True)
if not args.predict and ref is None:np.savez_compressed(small,**out)
assert len(out['tag_2026'])==17800
for k in [10,100]:
    d=np.stack([(out['tag_'+str(i)]<=k)*1.-(out['random_'+str(i)]<=k) for i in (2026,2027,2028)])
    x=d.mean(axis=0)
    rng=np.random.default_rng(42)
    res=[100*x[rng.integers(len(x),size=len(x))].mean() for _ in range(2000)]
    print('K',k,'net by seed',d.sum(axis=1),'delta pp',x.mean()*100,'95% CI',np.percentile(res,[2.5,97.5]),flush=True)
    if k==10: assert abs(x.mean()*100-0.11235955)<1e-5
table=here/'means.csv'
if not table.exists():table=here.parents[1]/'teaching/pure_20261215/data/means.csv'
for row in csv.DictReader(table.open(encoding='utf-8-sig')):
    np.testing.assert_allclose(metrics[row['model']],[float(row[k]) for k in ['hr10','ndcg10','recall100']],atol=1e-9,rtol=0)
print('PASS: all 18 table entries match the archived means.')
if (here/'logs').exists():
    rows=[json.loads(l) for l in (here/'logs/scaling_pool/metrics.jsonl').read_text().splitlines()]
    by_model={r['kind']:r for r in rows if r['split']=='test_std' and r['K']==4371868}
    a,b=by_model['tower'],by_model['rqkmeans']
    print('Archived timings, ms/user', a['ms_per_user'],b['ms_per_user'],'ratio',round(a['ms_per_user']/b['ms_per_user'],2))
    print('Hits@100, tower and RQ',*[round(x['users']*x['HR100']) for x in (a,b)])
    beam=[json.loads(l) for l in (here/'logs/full_v2/metrics.jsonl').read_text().splitlines()]
    for row in beam:
        if row.get('split')=='test_std' and row['name'].startswith('rqkmeans'):
            print(row['name'],'leaf and item hits',round(970*row['leaf_hit_beam']),round(970*row['HR100']))

