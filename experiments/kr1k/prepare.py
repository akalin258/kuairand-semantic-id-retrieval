"""Build a portable KuaiRand-1K archive. Only public raw logs and basic features."""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import pandas as pd

BOUNDS = [1649347200000, 1650211200000, 1650556800000, 1652025600000]
HIST = 20
KEY = ['user_id','time_ms','video_id']

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('--raw',type=Path,default=Path('data/raw/KuaiRand-1K/data'))
    arg.add_argument('--out',type=Path,default=Path('data/processed/kr1k_v1'))
    a=arg.parse_args()
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    t=time.time()
    cat=a.raw/'video_features_basic_1k.csv'
    info=dict(version='1k-v1', history=HIST,bounds=BOUNDS,source={},splits={})
    info['source'][cat.name]=sha(cat)
    ids=[];tags=[];authors=[];duration=[]
    for f in pd.read_csv(cat,usecols=['video_id','tag','author_id','video_duration'],chunksize=150000,dtype={'tag':'string'}):
        ids.append(f.video_id.to_numpy(np.int32))
        tags.append(pd.to_numeric(f.tag.str.extract(r'^([^,]+)',expand=False),errors='coerce').fillna(-1).to_numpy(np.int32))
        authors.append(f.author_id.fillna(-1).to_numpy(np.int32))
        duration.append(f.video_duration.fillna(-1).to_numpy(np.int32))
    ids=np.concatenate(ids); tags=np.concatenate(tags)
    n=len(ids)
    assert (np.diff(ids)>0).all() and n==4371868
    lookup=np.full(int(ids.max())+1,-1,np.int32)
    lookup[ids]=np.arange(n,dtype=np.int32)
    levels,tag=np.unique(tags,return_inverse=True)
    info.update(n=n,groups=len(levels),max_id=int(ids.max()),holes=int((lookup<0).sum()))
    print('catalog',n,'groups',len(levels),'ID gaps',info['holes'],flush=True)
    np.savez_compressed(out/'catalog.npz',raw_id=ids,tag=tag.astype(np.int16),tag_levels=levels,
                        author=np.concatenate(authors),duration=np.concatenate(duration))
    seen=np.zeros(n,bool)
    logs=[[],[],[],[]]
    for path in sorted(a.raw.glob('log_*_1k.csv')):
        info['source'][path.name]=sha(path)
        random='random' in path.name
        for df in pd.read_csv(path,usecols=KEY+['long_view','is_rand'],chunksize=250000,
                              dtype={'user_id':'int16','time_ms':'int64','video_id':'int32','long_view':'int8','is_rand':'int8'}):
            assert (df.is_rand==int(random)).all()
            v=lookup[df.video_id.to_numpy()]
            assert (v>=0).all()
            seen[v]=True
            df['video_id']=v
            for i in ([3] if random else [0,1,2]):
                j=min(i,2)
                m=(df.time_ms>=BOUNDS[j]) & (df.time_ms<BOUNDS[j+1])
                if m.any(): logs[i].append(df.loc[m, KEY+['long_view']])
        print('read',path.name,flush=True)
    assert seen.all()
    positives=[]
    for i,name in enumerate(['train','val','test_std','test_rand']):
        df=pd.concat(logs[i],ignore_index=True)
        logs[i].clear()
        raw=len(df)
        df=df.groupby(KEY,as_index=False,sort=False).long_view.max()
        df=df.sort_values(KEY,ignore_index=True)
        stats=dict(rows=raw,exposures=len(df),users=df.user_id.nunique(),videos=df.video_id.nunique())
        info['splits'][name]=stats
        np.savez_compressed(out/(name+'_exposure.npz'),user=df.user_id.to_numpy(np.int16),
              video=df.video_id.to_numpy(np.int32),time=df.time_ms.to_numpy(np.int64),long_view=df.long_view.to_numpy(np.int8))
        if i==3: continue
        pos=df.loc[df.long_view==1,KEY]
        # Strict sensitivity benchmark shared with Pure: do not invent order within tied timestamps.
        clean=pos.drop_duplicates(KEY[:2],keep=False)
        stats.update(long_after_dedup=len(pos),unambiguous=len(clean))
        positives.append(clean)
        if i==0:
            cnt=clean.groupby('user_id').size()
            warm=cnt[cnt>=3].index
        e=pd.concat(positives).sort_values(KEY,ignore_index=True)
        u,times,v=[e[k].to_numpy() for k in KEY]
        counts=e.groupby('user_id').cumcount().to_numpy()
        in_window=times>=BOUNDS[i]
        take=in_window & (counts>=3)
        if i:
            first=np.flatnonzero(in_window & np.r_[True,(u[1:]!=u[:-1])|(~in_window[:-1])])
            take[:]=False
            take[first]=np.isin(u[first],warm)
        rows=np.flatnonzero(take)
        length=np.minimum(counts[rows],HIST)
        idx=rows[:,None]-length[:,None]+np.arange(HIST)
        keep=idx<rows[:,None]
        idx=np.minimum(idx,rows[:,None])
        cutoff=BOUNDS[i] if i else times[rows,None]
        assert ((u[idx]==u[rows,None])&((times[idx]<cutoff)|~keep)).all()
        x=np.where(keep,v[idx],n).astype(np.int32)
        y=v[rows].astype(np.int32)
        if not i: train_y=np.unique(y)
        stats.update(samples=len(y),targets=np.unique(y).size,seen_as_target=int(np.isin(y,train_y).sum()))
        assert not i or np.unique(u[rows]).size==len(y)
        np.savez_compressed(out/(name+'.npz'),x=x,y=y,user=u[rows],time=times[rows],warm=np.isin(y,train_y))
        print(name,stats,flush=True)
    info['seconds']=round(time.time()-t,3)
    info['files']={p.name:sha(p) for p in out.glob('*.npz')}
    (out/'manifest.json').write_text(json.dumps(info,indent=2,default=int),encoding='utf8')
    print('Prepared',out,info['seconds'],'s')

if __name__=='__main__':
    main()
