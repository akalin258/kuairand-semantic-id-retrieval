"""Scorers accept histories or feature IDs only. Padding index N is on the right."""
import torch
from torch import nn
from torch.nn import functional as F
from pure_data import N, L

D = 64


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D,3*D)
        self.out = nn.Linear(D,D)
        self.drop = nn.Dropout(.1)
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D,128), nn.GELU(), nn.Dropout(.1), nn.Linear(128,D))

    def forward(self, x):
        b,t,_ = x.shape
        q,k,v = self.qkv(x).view(b,t,3,2,D//2).permute(2,0,3,1,4).unbind()
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=.1 if self.training else 0.)
        x = self.ln1(x+self.drop(self.out(h.transpose(1,2).reshape(b,t,D))))
        return self.ln2(x+self.drop(self.ff(x)))


class Sequence(nn.Module):
    def __init__(self, groups=0):
        super().__init__()
        self.token = nn.Embedding(N+1+groups,D,padding_idx=N)
        self.position = nn.Embedding(L+1,D)
        self.blocks = nn.Sequential(Block(), Block())
        self.head = nn.Linear(D,groups or N)

    def encode(self,x):
        return self.blocks(self.token(x)+self.position.weight[:x.size(1)])

    def scores(self,x):
        row = torch.arange(len(x),device=x.device)
        return self.head(self.encode(x)[row,(x!=N).sum(1)-1])

    def loss(self,x,y):
        return F.cross_entropy(self.scores(x),y)


class SID(Sequence):
    def __init__(self, codes):
        g,s,sizes = map(torch.as_tensor,codes)
        super().__init__(len(sizes))
        self.G = len(sizes)
        self.slot_head = nn.Linear(D,int(sizes.max()))
        self.register_buffer('group',g.long())
        self.register_buffer('slot',s.long())
        self.register_buffer('valid',torch.arange(int(sizes.max())) < sizes[:,None])

    def append_group(self,x,g):
        t = (x!=N).sum(1)
        seq = F.pad(x,(0,1),value=N).scatter(1,t[:,None],(N+1+g)[:,None])
        h = self.encode(seq)
        r = torch.arange(len(x),device=x.device)
        return self.head(h[r,t-1]), self.slot_head(h[r,t]).masked_fill(~self.valid[g],-torch.inf)

    def loss(self,x,y):
        g = self.group[y]
        a,b = self.append_group(x,g)
        return F.cross_entropy(a,g)+F.cross_entropy(b,self.slot[y])

    def decode(self,x):
        # Enumerate every first token. Every branch shares the same causal prefix.
        a = super().scores(x).log_softmax(1)
        g = torch.arange(self.G,device=x.device).repeat(len(x))
        _,b = self.append_group(x.repeat_interleave(self.G,0),g)
        b = b.log_softmax(1).view(len(x),self.G,-1)
        return a[:,self.group] + b[:,self.group,self.slot], a

    def scores(self,x):
        return self.decode(x)[0]


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.hist = nn.Embedding(N+1,D,padding_idx=N)
        self.user = nn.Sequential(nn.Linear(D,D),nn.ReLU(),nn.Linear(D,D))
        self.item = nn.Sequential(nn.Embedding(N,D),nn.Linear(D,D))

    def query(self,x):
        return self.user(self.hist(x).sum(1)/(x!=N).sum(1,keepdim=True))

    def loss(self,x,y):
        logits = self.query(x) @ self.item(y).T
        dup = (y[:,None]==y[None,:]).fill_diagonal_(False)
        return F.cross_entropy(logits.masked_fill(dup,-torch.inf),torch.arange(len(y),device=x.device))

    def scores(self,x):
        return self.query(x) @ self.item(torch.arange(N,device=x.device)).T


class Ranker(nn.Module):
    """User, video, first tag, author. Last ID per field reserved for unseen values."""
    def __init__(self, cardinalities):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(n+1,d,padding_idx=n)
                                    for n,d in zip(cardinalities,(16,16,8,8)))
        self.net = nn.Sequential(nn.Linear(48,64),nn.ReLU(),nn.Dropout(.1),
                                 nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    def scores(self,x):
        return self.net(torch.cat([m(x[:,j]) for j,m in enumerate(self.tables)],1)).flatten()

    def loss(self,x,y):
        return F.binary_cross_entropy_with_logits(self.scores(x),y.float())

