"""CPU implementation of the archived two-layer GCN and 100-step FP."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

RECORD=Path(__file__).resolve().parents[1]
ROOT=RECORD.parents[1]
OUT=Path(os.environ.get('MASK_REPLAY_RESULTS',RECORD))
OUT.mkdir(parents=True,exist_ok=True)
BAY=ROOT/'work/pems_bay'
ARCH=BAY/'fit/runs'
STAGES={'stable':.6,'mild':-.3,'reverse':-.6}
torch.set_num_threads(2)

def load(p):
    with np.load(p,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def matrix(edges,weights,n):
    i,j=edges
    return sp.csr_matrix((weights,(j,i)),shape=(n,n),dtype=np.float32)

def normalize(a,loops=True):
    a=a.tocsr()
    if loops: a=a+sp.eye(a.shape[0],format='csr',dtype=np.float32)
    d=np.asarray(a.sum(axis=1)).ravel()
    inv=np.zeros_like(d); inv[d>0]=1/np.sqrt(d[d>0])
    return (sp.diags(inv)@a@sp.diags(inv)).tocsr()

def packed(a):
    return torch.sparse_csr_tensor(a.indptr.astype('int64'),a.indices.astype('int64'),a.data,size=a.shape)

def fp(x,m,a):
    known=~m
    union=a.maximum(a.T).astype(bool).astype('float32')
    prop=normalize(union,False)
    v=np.where(m,0,x)
    for _ in range(100):
        v=prop@v
        np.copyto(v,x,where=known)
    return v

def score(y,logits):
    pred=logits.argmax(1) if logits.ndim==2 else logits
    keep=y>=0; cm=np.bincount(2*y[keep]+pred[keep],minlength=4)
    return float(f1cm(cm))

def f1cm(cm):
    tn,fpos,fn,tp=np.moveaxis(cm,-1,0)
    return tn/np.maximum(2*tn+fpos+fn,1)+tp/np.maximum(2*tp+fpos+fn,1)

def weights(ctx,mode):
    state=torch.load(ARCH/f'{ctx}__fp__{mode}'/'best.pt',map_location='cpu',weights_only=True)
    return [state[f'convs.{j}.{name}'].numpy() for j in (0,1) for name in ('lin.weight','bias')]

def forward(x,p,w):
    w0,b0,w1,b1=w
    z=x if p is None else p@x
    h=np.maximum(z@w0.T+b0,0)@w1.T
    return (h if p is None else p@h)+b1

def bayfiles():
    scales=json.loads((BAY/'public/complete/scale.json').read_text())
    result={}
    for period in ('train','val','may','june'):
        x=load(BAY/f'public/complete/{period}.npz')['x']*np.array(scales['std'],'f')+np.array(scales['mean'],'f')
        graph=load(BAY/f'public/{period}_graph.npz')
        result[period]=(x,load(BAY/f'labels/{period}.npz')['y'],matrix(graph['edge_index'],graph['edge_weight'],len(x)))
    return result

def baymask(y,a,seed):
    n=len(y); n1=sum(y==1); n0=n-n1; k=n//2
    k1=round(n1*(k/n+a*n0/n)); bit=np.zeros(n,bool); rng=np.random.default_rng(seed)
    for label,count in ((0,k-k1),(1,k1)):
        bit[rng.permutation(np.flatnonzero(y==label))[:count]]=True
    return np.repeat(np.column_stack((~bit,bit)),6,axis=1)

def observed_scale(x,m):
    mean=np.array([x[~m[:,j],j].mean() for j in range(x.shape[1])])
    std=np.array([x[~m[:,j],j].std() for j in range(x.shape[1])])
    return mean,np.maximum(std,1e-6)

def view(x,m,y,a):
    return dict(x=x,m=m,y=y,a=a,filled=fp(x,m,a))

def tensorview(v,mode):
    x=v['filled']; m=v['m'].astype('float32')
    features={'content':x,'local':m,'native':m,'mask':m,'joint':np.column_stack((x,m)),
              'gnnmim':np.column_stack((np.where(v['m'],0,v['x']),m))}
    p=None if mode=='local' else v['propagation'] if 'propagation' in v else normalize(v['a'])
    z=features[mode]
    return torch.from_numpy(z if p is None else p@z), (None if p is None else packed(p))

def fit(views,mode,seed,base=None,return_state=False,initial=None,trace=None):
    torch.manual_seed(seed)
    train, val=(tensorview(views[k],mode) for k in ('train','val'))
    w0=nn.Linear(train[0].shape[1],128);w1=nn.Linear(128,2)
    for w in (w0,w1):nn.init.xavier_uniform_(w.weight);nn.init.zeros_(w.bias)
    if initial is not None:
        # Copy after the usual draws so the CPU dropout stream is identical.
        with torch.no_grad():
            for dst,src in zip((*w0.parameters(),*w1.parameters()),initial,strict=True):
                assert dst.shape == src.shape and dst.dtype == src.dtype
                dst.copy_(src)
    def logits(k,t,training):
        z,p=t; h=F.dropout(F.relu(w0(z)),.5,training)
        z=F.linear(h,w1.weight)
        return (z if p is None else p@z)+w1.bias+(0 if base is None else torch.as_tensor(base[k]))
    opt=torch.optim.Adam([*w0.parameters(),*w1.parameters()],lr=.01)
    y=torch.from_numpy(views['train']['y'].astype('int64')); keep=y>=0
    best=-1
    for epoch in range(500):
        opt.zero_grad();F.cross_entropy(logits('train',train,True)[keep],y[keep]).backward();opt.step()
        with torch.no_grad(): f=score(views['val']['y'],logits('val',val,False).numpy())
        if f>best+1e-8:
            best,chosen=f,epoch
            state=[w.detach().clone() for w in (*w0.parameters(),*w1.parameters())]
        elif epoch-chosen>=50: break
    if trace is not None:
        trace.update(best_epoch=chosen+1, epochs_ran=epoch+1, validation_f1=best)
    with torch.no_grad():
        for dst,src in zip((*w0.parameters(),*w1.parameters()),state):dst.copy_(src)
        pred={k:logits(k,tensorview(v,mode),False).numpy() for k,v in views.items()}
        return (pred,[w.numpy().copy() for w in state]) if return_state else pred
