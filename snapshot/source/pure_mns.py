"""Training-only mixed negative sampling. Checkpoints use the original Tower class."""
import numpy as np
import torch
from torch.nn import functional as F
from pure_data import N

K = 256


def mixture(empirical, batch, k=K):
    return ((batch-1)*empirical+k/N)/(batch-1+k)


def mixed_logits(net, x, y, uniform, logq):
    # The diagonal is the labelled positive. Keep repeated non-target draws.
    cand = torch.cat([y,uniform])
    logits = net.query(x) @ net.item(cand).T
    duplicate = y[:,None].eq(cand[None,:])
    duplicate.diagonal().fill_(False)
    return (logits-logq[cand]).masked_fill(duplicate,-torch.inf)


class MixedSampler:
    def __init__(self, labels, batch, epochs, seed, device, path):
        emp = np.bincount(labels,minlength=N)/len(labels)
        batches = sorted({batch,len(labels)%batch or batch})
        qs = {b:mixture(emp,b) for b in batches}
        assert all(np.isclose(q.sum(),1.) and np.all(q>0) for q in qs.values())
        self.logq = {b:torch.tensor(np.log(q),dtype=torch.float32,device=device) for b,q in qs.items()}
        steps = (len(labels)+batch-1)//batch
        # Separate PCG64 stream. Shared K samples per step, drawn with replacement.
        draws = np.random.default_rng(seed).integers(N,size=(epochs,steps,K),dtype=np.int32)
        np.savez(path,empirical=emp,draws=draws,**{f'q_{b}':q for b,q in qs.items()})
        self.draws = torch.as_tensor(draws,dtype=torch.long,device=device)

    def loss(self, net, x, y, epoch, step):
        logits = mixed_logits(net,x,y,self.draws[epoch-1,step],self.logq[len(y)])
        return F.cross_entropy(logits,torch.arange(len(y),device=y.device))

