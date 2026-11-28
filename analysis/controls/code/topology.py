"""PEMS-BAY crossed random graphs and degree-normalization sensitivity."""
from shared import *
from baselines import archived
from replay import comparisons

def operators(a):
    b=(a+sp.eye(a.shape[0],dtype='f',format='csr')).tocsr()
    din=np.asarray(b.sum(1)).ravel();dout=np.asarray(b.sum(0)).ravel()
    assert min(din.min(),dout.min())>=1
    for name,left,right in [('in-in',din**-.5,din**-.5),('out-in',din**-.5,dout**-.5),
                            ('receiver',1/din,np.ones_like(dout)),('sender',np.ones_like(din),1/dout)]:
        p=(sp.diags(left)@b@sp.diags(right)).tocsr()
        assert np.isfinite(p.data).all()
        if name=='receiver':np.testing.assert_allclose(np.ravel(p.sum(1)),1,atol=1e-6)
        if name=='sender':np.testing.assert_allclose(np.ravel(p.sum(0)),1,atol=1e-6)
        yield name,p

def run(i):
    seed=500+i;dest=f'topology/{seed}.csv'
    if (OUT/dest).exists():return
    v={k:q for k,q in archived('Bay',i).items() if k in ('train','val','may_reverse','june_reverse')}
    a=v['train']['a'][:325,:325].tocsr();native=c.normalize(a)
    base=c.load(c.ARCH/f'o0_s{seed}__fp__content/logits.npz')
    local=c.fit(v,'local',seed+40000,base)
    candidates=[(name,0,p) for name,p in operators(a)]
    for d in range(8):
        draws=dict(comparisons(a,12000+d));shuffled=a.copy()
        shuffled.data=np.random.default_rng(19000+d).permutation(a.data)
        for name,g in [('degree-swapped',draws['degree-swapped']),('random',draws['random']),('weights',shuffled)]:
            assert g.nnz==a.nnz;np.testing.assert_array_equal(np.sort(g.data),np.sort(a.data))
            candidates.append((name,d,c.normalize(g)))
    rows=[]
    for name,d,p in candidates:
        q={k:dict(b,propagation=sp.block_diag([p]*(len(b['y'])//325),format='csr')) for k,b in v.items()}
        pred,w=c.fit(q,'native',seed+40000,base,return_state=True)
        if name=='in-in': ref=w
        drift=[np.linalg.norm(w[j]-ref[j])/np.linalg.norm(ref[j]) for j in (0,2)]
        for k in ('may_reverse','june_reverse'):
            b=v[k];y=b['y'];g=sp.block_diag([native]*(len(y)//325),format='csr')
            branch=c.forward(b['m'].astype('f'),g,w)
            margin=(2*y-1)*(branch[:,1]-branch[:,0]);common=base[k]+branch
            correct=base[k].argmax(1)==y
            rows.append(dict(seed=seed,draw=d,graph=name,month=k.split('_')[0],
                             delta=100*(c.score(y,pred[k])-c.score(y,local[k])),
                             common_delta=100*(c.score(y,common)-c.score(y,local[k])),
                             damage=(correct & (common.argmax(1)!=y)).mean(),margin=margin.mean(),
                             relative_W0=drift[0],relative_W1=drift[1]))
    save(rows,dest);print(seed,flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:] or range(5)):run(i)
