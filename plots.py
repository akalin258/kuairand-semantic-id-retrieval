"""Rebuild the camera-ready figures from the frozen KuaiRand experiments."""
import numpy as np
from pathlib import Path
import csv, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import ticker

O=Path(__file__).resolve().parent
R=O.parent
D=O/'figures'
D.mkdir(exist_ok=True)

S=O/'logs/scaling_pool/metrics.jsonl'
ink='#172B40'; blue='#24578C'; rust='#B54118'; teal='#00675B'; light='#DCE4EC'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#9CABB7','xtick.major.size':0,'ytick.major.size':0,'axes.titlelocation':'left','axes.titlesize':9.2,'axes.titleweight':'bold','pdf.fonttype':42,'axes.axisbelow':True})
def export(fig,n):
 fig.savefig(D/(n+'.pdf'),bbox_inches='tight',pad_inches=.035)
 plt.close(fig)
r=np.load(O/'ranks.npz')
tim=list(csv.DictReader(open(O/'logs/learning.csv')))
fig,(a,b)=plt.subplots(1,2,figsize=(6.4,1.82),gridspec_kw={'width_ratios':[1,1.25]})
fig.subplots_adjust(wspace=.4)
for k,cl,lab,mk in [('random',rust,'Shuffled','s'),('tag',blue,'Tag','o')]:
 v=np.array([float(t['loss']) for t in tim if t['stage']=='train' and t['name'].startswith(k)]).reshape(3,4)
 a.plot(range(1,5),v.mean(0),color=cl,marker=mk,lw=1.5,ms=4,label=lab)
 a.fill_between(range(1,5),v.min(0),v.max(0),alpha=.18,color=cl)
a.grid(axis='y',color=light,lw=.6)
a.set(xticks=[1,2,3,4],xlabel='Epoch',ylabel='Joint loss (nats)')
a.set_title('(a)  Training on Pure',pad=8)
a.legend(frameon=False,fontsize=8,loc='upper right',handlelength=1.5,borderaxespad=.2)
k=np.arange(1,101)
g=np.stack([np.array([100*((r['tag_'+str(s)]<=i)*1.-(r['random_'+str(s)]<=i)).mean() for i in k]) for s in [2026,2027,2028]])
b.fill_between(k,g.min(0),g.max(0),color='#D6E7F3')
b.axhline(0,color=ink,lw=.8,ls='--')
b.plot(k,g.mean(0),color=blue,lw=1.65)
for x,offset in [(10,(-5,17)),(100,(-37,-26))]:
 y=g.mean(0)[x-1];b.scatter(x,y,s=15,color=rust,zorder=4)
 b.annotate(f'{y:+.3f}',(x,y),xytext=offset,textcoords='offset points',fontsize=8.3,color=ink,fontweight='bold',bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=.4))
b.set(xlim=(0,103),ylim=(-.35,1.89),xticks=[1,10,25,50,75,100],xlabel='List length K',ylabel='Hit-rate gap (pp)')
b.set_title('(b)  Tag minus shuffled IDs',pad=8)
export(fig,'cutoffs')
# Conditional loss decomposition and rank grid, using exactly the saved 100 predictions.
fig,(a,b)=plt.subplots(1,2,figsize=(6.4,1.7),gridspec_kw={'width_ratios':[1,1.75]})
fig.subplots_adjust(wspace=.23)
ll=list(csv.DictReader(open(O/'logs/likelihood.csv')))
for k,lab,col,dx in [('tag','Tag',blue,-.19),('random','Shuffled','#9EAFC0',.19)]:
 vals=[np.mean([float(t['gain_nats']) for t in ll if t['model']==k and t['split']=='test_std' and t['level']==lev]) for lev in ['group','slot_given_group']]
 for j,v in enumerate(vals):
  a.bar(j+dx,v,width=.34,color=col,label=lab if j==0 else None)
  a.text(j+dx,v+(.009 if v>=0 else -.009),f'{v:.3f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=7.25)
a.set(ylim=(-.057,.46),xlim=(-.55,1.55),xticks=[0,1],xticklabels=['Group','Slot | group'],yticks=[])
a.spines['bottom'].set_visible(False);a.axhline(0,color=ink,lw=.7)
a.legend(ncol=2,loc='upper center',frameon=False,handlelength=.9,handletextpad=.35,borderaxespad=0,columnspacing=.85,fontsize=7.7)
a.set_title('(a)  Gain over prior (nats)',pad=7)
groups=np.load(O/'logs/case_47.npy')
assert groups[77]==23 and sum(groups[:78]==23)==32 and sum(groups==23)==40
for j,group in enumerate(groups):
 x,y=j%20,j//20
 b.add_patch(patches.Rectangle((x,y),.86,.86,color=rust if j==77 else blue if group==23 else light,lw=0))
b.add_patch(patches.Rectangle((-.12,-.13),10.11,1.11,fill=False,ec=ink,lw=1.4))
b.text(17.43,3.43,'78',ha='center',va='center',color='white',fontsize=6.25,weight='bold')
for j in range(5):b.text(20.18,j+.43,str(20*(j+1)),fontsize=7,va='center')
b.set(xlim=(-.28,21.9),ylim=(5.17,-1.16))
b.axis('off');b.set_title('(b)  Case 47: target video 977 ranks 78th',pad=7)
for x,lab,col in [(0,'Group 23',blue),(7.1,'Other groups',light),(16,'Target',rust)]:
 b.add_patch(patches.Rectangle((x,-1.02),.63,.55,color=col,lw=0))
 b.text(x+.9,-.74,lab,fontsize=7.7,va='center')
export(fig,'failure')
fig,(a,b)=plt.subplots(1,2,figsize=(6.35,1.94),gridspec_kw={'width_ratios':[1.44,1]})
fig.subplots_adjust(wspace=.40)
raw=[json.loads(l) for l in S.read_text().splitlines()]
for k,label,cl,mark in [('tag','Tag enumeration','#596572','s'),('tower','Two-tower',rust,'o'),('rqkmeans','RQ + beam',teal,'D')]:
 rows=sorted([v for v in raw if v['split']=='test_std' and v['kind']==k],key=lambda v:v['K'])
 a.plot([v['K'] for v in rows],[v['ms_per_user'] for v in rows],color=cl,marker=mark,ms=4,lw=1.5,ls='--' if k=='tag' else '-')
a.set_xscale('log');a.set_yscale('log')
a.set(xlim=(40000,5500000),ylim=(.004,.56),xlabel='Candidate videos',ylabel='ms per user')
a.set_xticks([50000,100000,500000,1000000,4371868],['50K','100K','500K','1M','4.37M'])
a.set_yticks([.005,.01,.02,.05,.1,.2],['.005','.01','.02','.05','.10','.20'])
a.minorticks_off();a.grid(axis='y',color=light,lw=.6)
a.text(52800,.33,'Tag enumeration',color='#465260',fontsize=7.5)
a.text(55000,.028,'RQ + beam',color=teal,fontsize=8)
a.text(225000,.006,'Two-tower',color=rust,fontsize=8)
a.set_title('(a)  Fixed weights, nested catalogs',pad=7)
raw=[json.loads(l) for l in (O/'logs/full_v2/metrics.jsonl').read_text().splitlines()]
for seed,col,mark in [(2026,blue,'o'),(2027,teal,'s'),(2028,rust,'^')]:
 vals=[next(r for r in raw if r.get('split')=='test_std' and r['name']==f'rqkmeans_{seed}'+(f'_beam{k}' if k<128 else '')) for k in [32,64,128]]
 v=[round(q['leaf_hit_beam']*970) for q in vals]
 b.plot([0,1,2],v,color=col,lw=1.5,marker=mark,ms=4)
 b.text(2.08,v[-1]+(1 if seed==2026 else -1 if seed==2028 else 0),str(seed),fontsize=7.4,va='center',color=col)
b.set(xticks=[0,1,2],xticklabels=['32','64','128'],xlim=(-.1,2.7),ylim=(0,49),xlabel='Beam width',ylabel='Targets reached (of 970)')
b.grid(axis='y',color=light,lw=.6)
b.set_title('(b)  Correct leaf in beam',pad=7)
export(fig,'speed')

