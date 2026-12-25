"""Offline V4J teacher-set distillation at 11% and 22% visual retention."""

import numpy as np
import torch
import torch.nn.functional as F

from .._integrity import check as ensure
from ..pruning import k_for


J=dict(seed=20261218,epochs=5,patience=2,batch=16,lr=3e-5,weight_decay=.01,
       budgets=[11,22],evaluate=[43,22,11],hard=40,boundary=20,random=20,question=20,
       band_fraction=.10,question_cap_per_qa=48,
       selector='mean accuracy 11/22; epoch 0 wins ties, then overlap, mass and earlier epoch',
       fixed_train_probe_pairs=150,fixed_train_probe_singles=212)

def cross(rng,x,y,count):
    # Uniform without replacement over Cartesian product. Do not replicate a rare hard error.
    m=min(count,len(x)*len(y))
    if not m:return np.empty((0,2),np.int64)
    idx=rng.choice(len(x)*len(y),size=m,replace=False)
    return np.stack((x[idx//len(y)],y[idx%len(y)]),1)

def sample(rows,pairs,scores,b,seed):
    """Return (QA,positive,negative,kind) rows. Fixed total per batch per budget."""
    rng=np.random.default_rng(seed)
    batch=len(rows)
    buckets=[[] for _ in range(4)]
    labels=[]
    def add(q,kind,ij):
        if len(ij):
            buckets[kind].append(np.column_stack((np.full(len(ij),q),ij,np.full(len(ij),kind))))
    for q,r in enumerate(rows):
        a=r['a'].numpy()
        n=len(a)
        k=k_for(n,b)
        ensure(0<k<n,'invalid K')
        t=np.argsort(-a,kind='stable')
        pos,neg=t[:k],t[k:]
        w=max(1,round(k*J['band_fraction']))
        selected=np.zeros(n,bool)
        selected[np.argsort(-scores[q,:n],kind='stable')[:k]]=True
        hard=cross(rng,pos[~selected[pos]],neg[selected[neg]],J['hard'])
        edge=cross(rng,pos[-w:],neg[:w],J['boundary'])
        add(q,0,hard)
        add(q,1,edge)
        labels.append((pos,neg,J['hard']+J['boundary']-len(hard)-len(edge)))
    # Spend 20% of the batch on matched reverse comparisons, only for real paired QA.
    eligible=[]
    for u,v in pairs:
        ensure(rows[u]['iid']==rows[v]['iid'] and rows[u]['alignment']==rows[v]['alignment']
               and len(rows[u]['a'])==len(rows[v]['a']),'pair alignment')
        x,y=labels[u][0],labels[v][0]
        aa=np.setdiff1d(x,y,assume_unique=True)
        bb=np.setdiff1d(y,x,assume_unique=True)
        if len(aa):eligible.append((u,v,aa,bb))
    rng.shuffle(eligible)
    remain=batch*J['question']//2
    for j,(u,v,x,y) in enumerate(eligible):
        count=min(J['question_cap_per_qa'],(remain+len(eligible)-j-1)//(len(eligible)-j))
        ij=cross(rng,x,y,count)
        add(u,3,ij)
        add(v,3,ij[:,::-1])
        remain-=len(ij)
    # Spread unfilled question slots over all questions. Never invent a paired label.
    for q,(pos,neg,missing) in enumerate(labels):
        count=J['random']+missing+(2*remain)//batch+int(q<(2*remain)%batch)
        ij=cross(rng,pos,neg,count)
        if len(ij)<count: # tiny synthetic sequences
            d=count-len(ij)
            ij=np.vstack((ij,np.stack((rng.choice(pos,d),rng.choice(neg,d)),1)))
        add(q,2,ij)
    result=np.concatenate([a for bucket in buckets for a in bucket]).astype(np.int64)
    ensure(result.shape==(100*batch,4),'draw count')
    return result

def objective(s,rows,pairs,ep,step):
    # Only the discrete sampling policy is detached. Score differences carry gradients.
    current=s.detach().float().cpu().numpy()
    ensure(np.isfinite(current).all(),'nonfinite predictor')
    plans=[sample(rows,pairs,current,b,[J['seed'],ep,step,b]) for b in J['budgets']]
    batch=torch.as_tensor(np.stack(plans),device=s.device)
    q,i,j,_=batch.unbind(-1)
    costs=F.softplus(s[q,j]-s[q,i])
    return costs.mean(),np.stack([np.bincount(x[:,3],minlength=4) for x in plans])

def complete_loss(z,a,pct):
    """Exact all-boundary-pair loss so probes do not depend on training draws."""
    idx=np.argsort(-np.asarray(a),kind='stable')
    k=k_for(len(idx),pct)
    z=np.asarray(z,dtype=np.float64)
    return float(np.logaddexp(0.,z[idx[k:]][None,:]-z[idx[:k]][:,None]).mean())
