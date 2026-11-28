"""Date-isolated imputation and classification, matched retrospective comparator."""
from shared import *
from functools import lru_cache

def distances(m):
    return (~m & m.any(axis=1,keepdims=True)).astype('float32')

def sparse_diffuse(x,obs,dist,virtual=None):
    # Flatten separate feature-specific cliques. Preserve the published sparse
    # accumulation order because a variance tie can change the injected channel.
    batch,n,d=x.shape
    b,h,r,s=np.indices((batch,d,n,n))
    keep=r!=s;b,h,r,s=[t[keep] for t in (b,h,r,s)]
    rows=torch.from_numpy((b*d+h)*n+r);cols=torch.from_numpy((b*d+h)*n+s)
    dd=torch.from_numpy(dist)
    if virtual is None:
        w=.9**(dd[b,s,h]-dd[b,r,h]+1)
    else:
        pc=(.9**dd)*(.9**torch.from_numpy(virtual))
        w=.9*pc[b,s,h]/pc[b,r,h]
    deg=torch.zeros(batch*d*n).scatter_add_(0,rows,w);inv=deg.reciprocal();inv[~torch.isfinite(inv)]=0
    op=torch.sparse_coo_tensor(torch.stack([rows,cols]),w*inv[rows],(len(deg),len(deg))).coalesce().to_sparse_csr()
    values=torch.from_numpy(x.transpose(0,2,1).copy().reshape(-1,1));observed=torch.from_numpy(obs.transpose(0,2,1).copy().reshape(-1,1))
    out=torch.where(observed,values,0)
    for _ in range(100):
        out=torch.where(observed,values,torch.sparse.mm(op,out))
    return out.numpy().reshape(batch,d,n).transpose(0,2,1)

def fisf_block(x,known):
    n=x.shape[1];d=x.shape[2];low=int(.7*d)
    first=sparse_diffuse(x,known,distances(known))
    # Singleton variances tie in the upstream sample variance. topk has
    # the same order for equal zeros and for all NaNs on the verified CPU.
    var=np.stack([torch.from_numpy(y.copy()).var(0,unbiased=n>1).numpy() for y in first])
    idx=torch.topk(torch.from_numpy(var),low,largest=False).indices.numpy()
    generator=torch.Generator().manual_seed(0)
    rv=torch.rand(low,generator=generator).numpy();rng=np.random.RandomState(0)
    vals=x.copy();obs=known.copy();virt=np.zeros_like(obs)
    batch=np.arange(len(vals))
    for j in range(low):
        row=rng.choice(n,1,replace=False)[0];ch=idx[:,j]
        vals[batch,row,ch]=rv[j];obs[batch,row,ch]=True;virt[batch,row,ch]=True
    combined=sparse_diffuse(vals,obs,distances(obs),distances(virt))
    # Upstream uses compute_edge_weight_c for the high-variance channels.
    high=sparse_diffuse(vals,obs,distances(obs))
    return np.where(virt.any(1,keepdims=True),combined,high)

@lru_cache(None)
def day_graph(year):
    raw=c.load(ROOT/f'work/beijing/raw/private_raw/period{year}.npz')
    i,j=raw['edge_index'];day=raw['day'];ok=day[i]==day[j];i=i[ok];j=j[ok]
    a=c.matrix((i,j),np.ones(len(i),'f'),len(day))
    batches={}
    for date in np.unique(day):
        ix=np.flatnonzero(day==date); n=len(ix)
        batches.setdefault(n,[]).append(ix)
    assert not np.any(i==j) and np.all(a.data==1) and a.nnz==sum(len(v)*n*(n-1) for n,v in batches.items())
    return a,[np.stack(v) for v in batches.values()]

def main():
    for o in (int(sys.argv[1]),) if len(sys.argv)>1 else (0,1):
        for seed in range(310,320):
            ctx=f'air_o{o}_s{seed}'
            for imputer in ('fp','fisf'):
                for timing in ('date','retrospective'):
                    name=f'beijing/{ctx}_{imputer}_{timing}.csv'
                    if (OUT/name).exists():continue
                    root=ROOT/'work/beijing';views={}
                    for path in sorted((root/'views/data'/ctx).glob('*.npz')):
                        k=path.stem;q=c.load(path);y=q.get('y') if k in ('train','val') else c.load(path.parent/'private'/path.name)['y']
                        year={'train':'2013','val':'2014'}.get(k,k[8:12]);x=q['x'];m=q['missing']
                        if timing=='retrospective':
                            a=c.matrix(q['edge_index'],np.ones(q['edge_index'].shape[1],'f'),len(y))
                            filled=c.load(root/'runs/preprocessed'/ctx/imputer/path.name)['x']
                        else:
                            a,batches=day_graph(year)
                            if imputer=='fp':filled=c.fp(x,m,a)
                            else:
                                filled=np.empty_like(x)
                                for ix in batches:filled[ix]=fisf_block(x[ix],~m[ix])
                        assert np.isfinite(filled).all()
                        views[k]=dict(a=a,x=x,m=m,y=y,filled=filled)
                    base=c.fit(views,'content',seed)
                    pred={mode:c.fit(views,mode,seed+40000,base) for mode in ('local','native')}
                    rows=[]
                    for k,q in views.items():
                        if not k.startswith('target'):continue
                        a0,a1=[c.score(q['y'],pred[mode][k]) for mode in ('local','native')]
                        rows.append(dict(filler=imputer,orientation=o,seed=seed,graph=timing,view=k,content=c.score(q['y'],base[k]),local=a0,native=a1,delta=100*(a1-a0)))
                    save(rows,name);print(name,flush=True)
if __name__=='__main__':main()
