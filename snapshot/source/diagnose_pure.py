"""Secondary diagnostics, computed only after locking all models.
Use the true first token ONLY for likelihood accounting, never to build a recommendation.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from pure_data import N
from infer_pure import load_model


@torch.inference_mode()
def token_losses(net,x,y):
    result = []
    for inputs,targets in zip(x.split(256),y.split(256)):
        group = net.group[targets]
        a,b = net.append_group(inputs,group)
        first = F.cross_entropy(a,group,reduction='none')
        second = F.cross_entropy(b,net.slot[targets],reduction='none')
        result.append(torch.stack([first,second],dim=1))
    return torch.cat(result).cpu().numpy().astype(float)


def diagnostic(out,folder):
    assert (out/'done.json').is_file()
    torch.set_num_threads(2)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    tr = np.load(out/'train.npz')['y'].astype('int64')
    # Same add-one item prior across every mapping, decomposed two different ways.
    prior = np.bincount(tr,minlength=N)+1.
    prior /= prior.sum()
    token_rows, slices, group_rows = [], [], []
    for split in ['val','test_std']:
        f = out/split
        with np.load(out/(split+'.npz')) as seq:
            x,y = (torch.as_tensor(seq[k],dtype=torch.long,device=dev) for k in ['x','y'])
            target,users = seq['y'],seq['user_id']
            repeated = (seq['x']==target[:,None]).any(axis=1)
        for row in pd.read_csv(f/'retrieval.csv').itertuples():
            name = f'{row.model}_{row.seed}'
            with np.load(f/(name+'.npz')) as preds:
                hit = (preds['ids'][:,:10]==target[:,None]).any(axis=1)
            for label,mask in [('repeat',repeated),('new_to_last20',~repeated)]:
                slices.append(dict(split=split,name=name,segment=label,users=int(mask.sum()),
                                    hits=int(hit[mask].sum()),hr10=hit[mask].mean()))
            if row.model not in ['tag','random']:
                continue
            net = load_model(out,name,dev)
            group = net.group.cpu().numpy()
            group_p = np.bincount(group,weights=prior)
            true_group = group[target]
            prefix_prior = -np.log(group_p[true_group])
            joint_prior = -np.log(prior[target])
            first,second = token_losses(net,x,y).T
            with np.load(f/(name+'.npz')) as preds:
                check = -preds['group_logp'][np.arange(len(y)),true_group]
                np.testing.assert_allclose(first,check,atol=2e-5,rtol=1e-5)
            for g,n in enumerate(np.bincount(group)):
                group_rows.append(dict(split=split,name=name,group=g,capacity=n,
                        train_targets=(group[tr]==g).sum(),eval_targets=(true_group==g).sum(),
                        hits=((true_group==g)&hit).sum()))
            for level,learned,base in [('group',first,prefix_prior),
                                      ('slot_given_group',second,joint_prior-prefix_prior),
                                      ('joint',first+second,joint_prior)]:
                token_rows.append(dict(split=split,model=row.model,seed=row.seed,level=level,
                              nll=learned.mean(),prior_nll=base.mean(),gain_nats=(base-learned).mean()))
            pd.DataFrame(dict(user_id=users,group_nll=first,conditional_slot_nll=second,
                              prior_group_nll=prefix_prior,prior_joint_nll=joint_prior)).to_parquet(
                                  folder/f'{split}_{name}.parquet',index=False)
        print(split,len(y),'users',int(repeated.sum()),'repeats')
    for rows,file in [(token_rows,'likelihood'),(slices,'repeats'),(group_rows,'capacity')]:
        pd.DataFrame(rows).to_csv(folder/(file+'.csv'),index=False)


if __name__=='__main__':
    out = Path(sys.argv[1])
    folder = out/(sys.argv[2] if len(sys.argv)>2 else 'diagnostic')
    folder.mkdir()
    diagnostic(out,folder)

