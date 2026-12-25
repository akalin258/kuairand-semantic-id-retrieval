"""Replay a single history on CPU by default. The target is never passed to predict()."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pure_data import N, L, digest
from pure_models import SID, Sequence, Tower


def load_model(run, name, device='cpu'):
    locked = json.loads((run/'locked.json').read_text())
    def checked(filename):
        path = run/filename
        assert digest(path)==locked[filename]
        return path

    if name=='pop_0':
        return torch.as_tensor(np.load(checked('pop.npy')),device=device)
    if name.startswith(('tag_', 'random_')):
        with np.load(checked(name+'_map.npz')) as data:
            model = SID(tuple(data[k] for k in ['group','slot','sizes']))
    else:
        model = {'tower_2026':Tower,'tower_mns_2026':Tower,'sasrec_2026':Sequence}[name]()
    state = torch.load(checked(name+'.pt'),map_location='cpu',weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.inference_mode()
def predict(model,history):
    if len(history)<3 or not all(0<=v<N for v in history):
        raise ValueError('Expected >=3 processed video IDs from 0 through 7582')
    ids = list(history[-L:])
    if isinstance(model, torch.Tensor):
        scores = model
    else:
        x = torch.tensor([ids+[N]*(L-len(ids))],device=next(model.parameters()).device)
        if isinstance(model,SID):
            scores,g_logp = model.decode(x)
            scores = scores[0]
        else:
            scores = model.scores(x)[0]
    df = pd.DataFrame(dict(video_id=np.arange(N),score=scores.cpu().numpy()))
    if isinstance(model,SID):
        df['group'] = model.group.cpu().numpy()
        df['slot'] = model.slot.cpu().numpy()
        df['p_group'] = g_logp[0,model.group].exp().cpu().numpy()
        df['p_slot_given_group'] = (scores-g_logp[0,model.group]).exp().cpu().numpy()
        df['joint'] = scores.exp().cpu().numpy()
        assert np.isclose(df.joint.sum(),1.)
    df = df.sort_values('score',ascending=False,kind='stable').reset_index(drop=True)
    df.index += 1
    df.index.name = 'rank'
    return df


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('--name',default='tag_2026')
    ap.add_argument('--split',choices=['val','test_std'],default='val')
    ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--history',nargs='+',type=int)
    ap.add_argument('--top',type=int,default=10)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model = load_model(args.run,args.name)
    history = args.history
    if history is None:
        with np.load(args.run/(args.split+'.npz')) as seq:
            x = seq['x'][args.index]
            history = x[x!=N].tolist()
    print('history',history)
    df = predict(model,history)
    print(df.head(args.top).to_string())
    if args.history is None:
        with np.load(args.run/(args.split+'.npz')) as seq:
            target = seq['y'][args.index]
        print('held-out target')
        print(df.loc[df.video_id==target].to_string())
        with np.load(args.run/args.split/(args.name+'.npz')) as predictions:
            match = (predictions['ids'][args.index]==df.video_id.to_numpy()[:100]).sum()
            print('CPU vs saved GPU ordering: matching positions',match,'/ 100')

