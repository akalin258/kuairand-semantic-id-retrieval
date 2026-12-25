"""Run from project root using the dl-venv interpreter. Each invocation is immutable."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import psutil
import torch

from pure_data import prepare, mapping, save, digest, N
from pure_models import SID, Sequence, Tower, Ranker
from pure_mns import MixedSampler, K
from support_pure import validate
from pure_eval import retrieve, exposure, fit_fields, rerank

ROOT = Path.cwd()
SEEDS = [2026,2027,2028]
DEV = 'cuda'


def fingerprint(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def begin():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def log(start,stage,**fields):
    torch.cuda.synchronize()
    row = dict(stage=stage,**fields,seconds=round(time.perf_counter()-start,4),
               peak_alloc_mib=round(torch.cuda.max_memory_allocated()/2**20,2),
               peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2),
               rss_mib=round(psutil.Process().memory_info().rss/2**20,1),
               available_mib=round(psutil.virtual_memory().available/2**20,1))
    with (out/'events.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')
    print(stage,fields.get('name',''),fields.get('epoch',''),fields.get('loss',''),
          row['seconds'],'s', row['peak_alloc_mib'],'MiB',flush=True)


def fit(net,train,name,seed,batch,epochs,sampler=None):
    x,y = [torch.as_tensor(a,dtype=torch.long,device=DEV) for a in train]
    net.to(DEV)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=True)
    init = fingerprint(net.parameters())
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed+10000)
    proof = []
    for epoch in range(1,epochs+1):
        net.train()
        t = begin()
        order = torch.randperm(len(x),generator=generator).to(DEV)
        losses = []
        for step,idx in enumerate(order.split(batch)):
            opt.zero_grad(set_to_none=True)
            if sampler is None:
                loss = net.loss(x[idx],y[idx])
            else:
                loss = sampler.loss(net,x[idx],y[idx],epoch,step)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        values = torch.stack(losses).cpu().numpy()
        assert np.isfinite(values).all()
        weights = np.full(len(values),batch)
        weights[-1] = len(x)-(len(values)-1)*batch
        audit = dict(init=init, order=fingerprint([order]), rng_end=fingerprint([torch.cuda.get_rng_state()]))
        proof.append(audit)
        log(t,'train',name=name,seed=seed,epoch=epoch,steps=len(values),
            loss=float(np.average(values,weights=weights)),**audit)
        np.save(out/f'{name}_e{epoch}_loss.npy',values)
    net.eval()
    torch.save(net.state_dict(),out/(name+'.pt'))
    return proof


def restore(net,name):
    net.load_state_dict(torch.load(out/(name+'.pt'),weights_only=True,map_location='cpu'))
    return net.to(DEV).eval()


def build(key,codes=None):
    if key in ('tower','tower_mns'):
        return Tower()
    if key=='sasrec':
        return Sequence()
    return SID(codes)


def run(smoke):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    seeds = SEEDS[:1] if smoke else SEEDS
    epochs = 1 if smoke else 4
    cfg = dict(mns=dict(k=K,seed=2026,uniform='PCG64 with replacement',q='train target + uniform',
                        logq='train only, actual batch size',candidate_source='tower_mns_2026'),
               smoke=smoke,seeds=seeds,baseline_seed=2026,epochs=epochs,batch=256,
               decode_batch=64,mlp_batch=1024,optimizer='fused AdamW',lr=.001,weight_decay=.01,
               dim=64,layers=2,heads=2,ff=128,dropout=.1,dtype='fp32',max_history=20,min_history=3,
               prior_strength=20,fusion=[.7,.3],penalties=[.16,.35],primary='tag - random HR@10',
               bootstrap_seed=42,bootstrap_reps=2000,selection='last epoch',
               smoke_limits=dict(train=25600,val=512,mlp=102400,exposure_eval=8192) if smoke else None)
    save(out/'config.json',cfg)
    snap = out/'source'
    snap.mkdir()
    for path in Path(__file__).parent.glob('*pure*.py'):
        shutil.copy2(path,snap/path.name)
    for path in ['audit.json','设计.md']:
        shutil.copy2(ROOT/'experiments/preflight_20261215'/path,snap/path)
    cmd = f"Set-Location -LiteralPath '{ROOT}'\n& '{sys.executable}' -u '{snap/'run_pure.py'}' "+('--smoke' if smoke else '--full')
    (out/'reproduce.ps1').write_text(cmd+'\n',encoding='utf-8-sig')
    save(out/'environment.json',dict(python=sys.version,executable=sys.executable,os=platform.platform(),
         torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
         device=str(torch.cuda.get_device_properties(0)),command=sys.argv,
         packages={d.metadata['Name']:d.version for d in __import__('importlib.metadata').metadata.distributions()},
         gpu_state=subprocess.check_output(['nvidia-smi'],text=True,errors='replace')))
    t = begin()
    cat,samples = prepare(ROOT,out,smoke)
    log(t,'prepare')
    train = samples['train']

    tr = pd.read_parquet(out/'train_exposures.parquet')
    if smoke:
        tr = tr.iloc[:102400]
    # Count every unambiguous training long view, including short histories.
    pos = tr.loc[tr.long_view.eq(1)]
    pos = pos.loc[~pos.duplicated(['user_id','time_ms'],keep=False)]
    pop = np.bincount(pos.video_id,minlength=N)
    np.save(out/'pop.npy',pop)
    raw,seen,rate = fit_fields(tr,cat)
    np.savez(out/'features.npz',rate=rate,**{f'known{j}':s for j,s in enumerate(seen)})
    torch.manual_seed(2026)
    ranker = Ranker([len(s) for s in seen])
    fit(ranker,(raw,tr.long_view.to_numpy(copy=True)),'mlp',2026,1024,epochs)
    del raw,tr,pos
    restore(ranker,'mlp')
    models = [('tower',2026),('sasrec',2026)]+[(k,s) for s in seeds for k in ('tag','random')]
    models.append(('tower_mns',2026))
    pair = {}
    for key,seed in models:
        name = f'{key}_{seed}'
        codes = None
        if key in ['tag','random']:
            codes = mapping(cat.tag_0.to_numpy(),seed,key=='random')
            np.savez(out/(name+'_map.npz'),group=codes[0],slot=codes[1],sizes=codes[2])
        torch.manual_seed(seed)
        net = build(key,codes)
        sampler = None
        if key=='tower_mns':
            sampler = MixedSampler(train['y'],256,epochs,seed,DEV,out/'mns_sampling.npz')
        proof = fit(net,(train['x'],train['y']),name,seed,256,epochs,sampler)
        if key=='tower':
            ablation = proof
        if key=='tower_mns':
            assert proof==ablation
            del sampler
        if key=='tag':
            pair[seed] = proof
        if key=='random':
            assert pair[seed]==proof
        del net
    save(out/'locked.json',{p.name:digest(p) for p in [*out.glob('*.pt'),*out.glob('*map.npz'),
         *snap.glob('*.py'),out/'mns_sampling.npz',out/'config.json',out/'features.npz',out/'pop.npy']})
    for split in ['val'] if smoke else ['val','test_std','test_rand']:
        folder = out/split
        folder.mkdir()
        t = begin()
        frame = pd.read_parquet(out/(split+'_exposures.parquet'))
        if smoke:
            frame = frame.iloc[:8192]
        ranks = exposure(ranker,seen,rate,cat,frame,folder/'exposure.parquet')
        pd.DataFrame(ranks).to_csv(folder/'ranking.csv',index=False)
        del frame
        log(t,'rank',name=split)
        if split=='test_rand':
            continue
        sample = samples[split]
        recall = []
        for key,seed in [('pop',0)]+models:
            name = f'{key}_{seed}'
            t = begin()
            if key=='pop':
                net = pop
            else:
                codes = None
                if key in ['tag','random']:
                    with np.load(out/(name+'_map.npz')) as f:
                        codes = tuple(f[k] for k in ('group','slot','sizes'))
                net = restore(build(key,codes),name)
                if isinstance(net,SID):
                    with torch.inference_mode():
                        x = torch.as_tensor(sample['x'][:32],device=DEV,dtype=torch.long)
                        a,_ = net.append_group(x,torch.arange(len(x),device=DEV))
                        assert torch.allclose(a,Sequence.scores(net,x),atol=2e-5,rtol=1e-5)
            m = retrieve(net,sample,folder/(name+'.npz'))
            recall.append(dict(model=key,seed=seed,**m))
            log(t,'retrieve',name=name,split=split,**m)
            del net
        pd.DataFrame(recall).to_csv(folder/'retrieval.csv',index=False)
        t = begin()
        lists = rerank(ranker,seen,cat,folder/'tower_mns_2026.npz',folder/'lists.npz')
        pd.DataFrame(lists).to_csv(folder/'reranking.csv',index=False)
        log(t,'rerank',name=split)
        if split=='val':
            validate(out,smoke)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--full',action='store_true')
    args = ap.parse_args()
    out = ROOT/'outputs/pure'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+('_smoke' if args.smoke else '_full'))
    out.mkdir(parents=True)
    print(out,flush=True)
    start = time.perf_counter()
    try:
        run(args.smoke)
        save(out/'done.json',dict(elapsed_s=time.perf_counter()-start))
        print('DONE')
    except BaseException:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise


