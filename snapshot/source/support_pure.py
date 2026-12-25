"""Coverage of retrieved and reranked items. No filtering or scoring changes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pure_data import N, save


def coverage(run,split):
    counts = np.bincount(np.load(run/'train.npz')['y'],minlength=N)
    exposed = np.bincount(pd.read_parquet(run/'train_exposures.parquet',columns=['video_id']).video_id,minlength=N)
    rows = []
    for path in sorted((run/split).glob('*.npz')):
        if path.stem=='lists':
            continue
        with np.load(path) as data:
            ids,y = data['ids'],data['target']
        for k in (10,100):
            videos = ids[:,:k]
            rows.append(dict(split=split,model=path.stem,k=k,
                distinct=int(np.unique(videos).size),zero_train_targets=(counts[videos]==0).mean(),
                zero_train_exposures=(exposed[videos]==0).mean(),median_train_targets=np.median(counts[videos]),
                target_zero_train_targets=(counts[y]==0).mean(),catalog_zero_train_targets=(counts==0).mean()))
    return pd.DataFrame(rows)


def list_coverage(run,split):
    counts = np.bincount(np.load(run/'train.npz')['y'],minlength=N)
    with np.load(run/split/'lists.npz') as f:
        return [dict(split=split,stage=k,zero_train_targets=(counts[f[k]]==0).mean())
                for k in ('tower','fusion','diverse')]


def validate(run, smoke):
    df = coverage(run,'val')
    df.to_csv(run/'val/support.csv',index=False,mode='x')
    stats = df[df.k==10].set_index('model')
    metrics = pd.read_csv(run/'val/retrieval.csv').set_index('model')
    old,new = metrics.loc['tower'],metrics.loc['tower_mns']
    a,b = stats.loc['tower_2026'],stats.loc['tower_mns_2026']
    ok = bool(new.hr10>old.hr10 and new.recall100>old.recall100 and
              b.zero_train_targets<min(a.zero_train_targets,b.catalog_zero_train_targets))
    gate = dict(smoke=smoke,passed=ok,split='val',
                inbatch=[old.hr10,old.recall100,a.zero_train_targets],
                mns=[new.hr10,new.recall100,b.zero_train_targets],
                fields=['hr10','recall100','zero_train_targets_at10'])
    save(run/'validation_gate.json',gate)
    print('Validation',gate,flush=True)
    if not smoke and not ok:
        raise RuntimeError('Validation coverage or recall check failed, stopping before test')


if __name__=='__main__':
    run = Path(sys.argv[1])
    assert (run/'done.json').is_file()
    splits = ['val','test_std']
    pd.concat([coverage(run,s) for s in splits]).to_csv(run/'support.csv',mode='x',index=False)
    pd.DataFrame([r for s in splits for r in list_coverage(run,s)]).to_csv(
        run/'list_support.csv',mode='x',index=False)

