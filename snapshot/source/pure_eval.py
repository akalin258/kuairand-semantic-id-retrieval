"""Prediction exports and metrics. All IDs below refer to the processed catalog."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, log_loss
from pure_data import N
from pure_models import SID


def metrics(ids, target):
    hit = ids == target[:,None]
    top = hit[:,:10]
    return dict(users=len(ids), hr10=float(top.any(1).mean()),
                ndcg10=float((top/np.log2(np.arange(2,12))).sum(1).mean()),
                recall100=float(hit.any(1).mean()))


@torch.inference_mode()
def retrieve(model, sample, path):
    sid = isinstance(model,SID)
    result = []
    preds = []
    errors = []
    batch = 64 if sid else 256
    x = torch.as_tensor(sample['x'],device='cuda',dtype=torch.long)
    for chunk in x.split(batch):
        if sid:
            scores, a = model.decode(chunk)
            preds.append(a.cpu().numpy())
            errors.append(scores.logsumexp(1).abs().max().item())
        elif isinstance(model,np.ndarray):
            scores = torch.as_tensor(model,device=x.device).expand(len(chunk),N)
        else:
            scores = model.scores(chunk)
        assert scores.isfinite().all()
        # Input column index equals video ID, stable sort gives ID-ascending ties.
        ids = torch.argsort(scores,dim=1,descending=True,stable=True)[:,:100]
        result.append((ids.cpu().numpy(),scores.gather(1,ids).cpu().numpy()))
    ids, values = (np.concatenate(t) for t in zip(*result))
    extra = {}
    if sid:
        assert max(errors)<1e-4
        extra = dict(group_logp=np.concatenate(preds), max_logsum_error=max(errors))
    np.savez(path, ids=ids.astype('int16'), scores=values, user_id=sample['user_id'],
             target=sample['y'], **extra)
    return metrics(ids,sample['y'])


def raw_fields(user,video,cat):
    return np.stack([user,video,cat.tag_0.to_numpy()[video],cat.author_id.to_numpy()[video]],1).astype('int64')


def fit_fields(train,cat):
    raw = raw_fields(train.user_id,train.video_id,cat)
    seen = [np.bincount(c)>0 for c in raw.T]
    count = np.bincount(train.video_id,minlength=N)
    total = np.bincount(train.video_id,weights=train.long_view,minlength=N)
    return raw, seen, (total+20*train.long_view.mean())/(count+20)


@torch.inference_mode()
def predict_ranker(net,seen,raw):
    x = raw.copy()
    for col,known in zip(x.T,seen):
        col[~np.r_[known,False][np.minimum(col,len(known))]] = len(known)
    tensor = torch.as_tensor(x,device='cuda')
    return torch.cat([net.scores(t).sigmoid() for t in tensor.split(8192)]).cpu().numpy()


def exposure(net,seen,rate,cat,frame,path):
    raw = raw_fields(frame.user_id,frame.video_id,cat)
    frame = frame.assign(smoothed=rate[frame.video_id], mlp=predict_ranker(net,seen,raw))
    frame.to_parquet(path,index=False)
    return [dict(model=m,rows=len(frame),positive_rate=frame.long_view.mean(),
                 auc=roc_auc_score(frame.long_view,frame[m]),
                 logloss=log_loss(frame.long_view,frame[m].astype(float)))
            for m in ['smoothed','mlp']]


def diversify(fused,tag,author):
    # Columns are sorted by ID. Greedy ties therefore select the smallest ID.
    score = fused.copy()
    rows = np.arange(len(score))
    selected = []
    for _ in range(10):
        i = score.argmax(1)
        selected.append(i)
        score[rows,i] = -np.inf
        for attr,penalty in [(tag,.16),(author,.35)]:
            a = attr[rows,i,None]
            score -= penalty*((attr==a)&(a!=0))
    return np.stack(selected,1)


def distinct(v):
    v = np.sort(v,axis=1)
    return (np.diff(v,axis=1,prepend=0)!=0).sum(1).mean()


def rerank(net,seen,cat,tower,path):
    result, parts = [], []
    with np.load(tower) as f:
        ids,users,y = f['ids'], f['user_id'], f['target']
    for j in range(0,len(ids),2048):
        original = ids[j:j+2048]
        order = original.argsort(axis=1)
        rows = np.arange(len(original))[:,None]
        videos = original[rows,order]
        raw = raw_fields(users[j:j+len(original)].repeat(100),videos.flatten(),cat)
        p = predict_ranker(net,seen,raw).reshape(videos.shape)
        rank = (-p).argsort(axis=1,kind='stable').argsort(axis=1)
        fused = 1-(7*order+3*rank)/990.
        top = (-fused).argsort(axis=1,kind='stable')[:,:10]
        diverse = diversify(fused,*[a.reshape(videos.shape) for a in raw.T[2:]])
        parts.append((videos,p,fused, videos[rows,top],videos[rows,diverse]))
    videos,p,fused,top,div = (np.concatenate(t) for t in zip(*parts))
    lists = dict(tower=ids[:,:10],fusion=top,diverse=div)
    np.savez(path,user_id=users,target=y,candidates=videos,mlp=p,fused=fused,**lists)
    for key,values in lists.items():
        assert np.all(np.diff(np.sort(values,axis=1),axis=1)>0)
        assert np.all((values[:,:,None]==videos[:,None,:]).any(2))
        m = metrics(values,y)
        m.pop('recall100')
        result.append(dict(model=key,**m,tags10=distinct(cat.tag_0.to_numpy()[values]),
                           authors10=distinct(cat.author_id.to_numpy()[values])))
    return result

