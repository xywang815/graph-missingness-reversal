"""Challenge aligned-fit FP checkpoints without fitting to either target month."""
from common import *

def mechanisms(x,y,rate,seed,split_id,sensor_ids=None,n_sensors=325,label_bit=None):
    rng=np.random.default_rng(seed+split_id*1000)
    n,d=x.shape
    uniform=rng.uniform(size=x.shape).clip(1e-10,1)
    def select(keys):
        k=round(rate*n*d); flat=np.argpartition(keys.ravel(),k-1)[:k]
        m=np.zeros(n*d,bool);m[flat]=True
        return m.reshape(n,d)
    yield 'MCAR',select(uniform)
    # Larger sampling weights preferentially remove lower speeds. Protect the anchor of MAR.
    scale=(60-x)/12
    for key,lograte in [('MAR-last',scale[:,[-1]]),('MNAR-low',scale),('MNAR-extreme',abs(scale))]:
        keys=-np.log(uniform)*np.exp(-np.clip(lograte,-4,4))
        if key=='MAR-last':keys[:,-1]=np.inf
        m=select(keys)
        if key=='MAR-last': assert not m[:,-1].any()
        yield key,m
    length=np.full(n,int(np.floor(rate*d)),int)
    length[rng.permutation(n)[:round(n*(rate*d-length[0]))]]+=1
    c=np.arange(d)[None,:]
    start=(rng.random(n)*(d+1-length)).astype(int)
    yield 'time-block',(c>=start[:,None])&(c<(start+length)[:,None])
    # Fixed sensors fail on every date in the target month.
    bad=rng.permutation(n_sensors)[:round(rate*n_sensors)]
    yield 'sensor-outage',np.broadcast_to(np.isin(np.arange(n)%n_sensors if sensor_ids is None else sensor_ids,bad)[:,None],(n,d)).copy()
    bit=baymask(y,-.6,seed+split_id*1000)[:,-1] if label_bit is None else label_bit
    yield 'label-block',np.where(bit[:,None],c>=d-length[:,None],c<length[:,None])

def comparisons(a,seed):
    n=a.shape[0]; a=a[:325,:325].copy();sym=a.maximum(a.T)
    src,r=a.nonzero()[1],a.nonzero()[0]; vals=a.data.copy(); E=a.nnz;rng=np.random.default_rng(seed)
    # Endpoint swaps keep each sensor's in/out degree exactly, without loops or duplicate arcs.
    pairs=list(zip(src.tolist(),r.tolist())); occupied=set(pairs); moved=0
    for _ in range(100*E):
        i,j=rng.integers(0,E,2); u,v=pairs[i];t,h=pairs[j]
        if u==t or v==h or u==h or t==v or (u,h) in occupied or (t,v) in occupied:continue
        occupied.difference_update((pairs[i],pairs[j]));pairs[i]=(u,h);pairs[j]=(t,v);occupied.update((pairs[i],pairs[j]))
        moved+=1
        if moved==10*E:break
    assert moved==10*E
    swapped=matrix(np.array(pairs).T,vals,325)
    assert np.array_equal(np.diff(a.indptr),np.diff(swapped.indptr)) and np.array_equal(a.getnnz(0),swapped.getnnz(0))
    slots=rng.choice(325*324,E,replace=False);u=slots//324;v=slots%324;v=v+(v>=u)
    random=matrix((u,v),rng.permutation(vals),325)
    for k,g in [('native',a),('transpose',a.T),('symmetric',sym),('mass-matched',sym*(a.sum()/sym.sum())),('degree-swapped',swapped),('random',random)]:
        yield k,sp.block_diag([g]*(n//325),format='csr')

def main():
    raw=bayfiles(); path=OUT/'replays';path.mkdir(exist_ok=True)
    for seed in range(500,505):
        ctx=f'o0_s{seed}'; sc=json.loads((BAY/'public'/ctx/'scale.json').read_text())
        mu,sd=[np.asarray(sc[k],dtype='f') for k in ('mean','std')]
        w={mode:weights(ctx,mode) for mode in ('content','branch_local','branch_native','branch_symmetric')}
        rows=[]; topo=[]
        for split,month in [(3,'may'),(4,'june')]:
            x,y,a=raw[month]; p=normalize(a); z=(x-mu)/sd
            m=load(BAY/'public'/ctx/(month+'_reverse.npz'))['missing'];filled=fp(z,m,a)
            original=load(BAY/'fit/cache'/ctx/'fp'/(month+'_reverse.npz'))['x']
            np.testing.assert_allclose(filled,original,atol=2e-5,rtol=2e-5)
            c=forward(filled,p,w['content']);l=forward(m.astype('f'),None,w['branch_local'])
            for mode in ('content','branch_local','branch_native','branch_symmetric'):
                pm=None if mode=='branch_local' else normalize(a.maximum(a.T)) if mode=='branch_symmetric' else p
                calculated=c if mode=='content' else c+forward(m.astype('f'),pm,w[mode])
                expected=load(ARCH/f'{ctx}__fp__{mode}'/'logits.npz')[month+'_reverse']
                np.testing.assert_allclose(calculated,expected,atol=1e-4,rtol=1e-4)
            node=np.arange(len(y))
            for name,g in comparisons(a,seed):
                edge=g.tocoo();same=(y[edge.row]==y[edge.col]).mean()
                branch=forward(m.astype('f'),normalize(g),w['branch_native'])
                margin=branch[node,y]-branch[node,1-y]
                good=(c.argmax(1)==y); after=(c+branch).argmax(1)==y
                topo.append(dict(seed=seed,month=month,graph=name,edges_day=g.nnz/(len(y)//325),mass_day=float(g.sum())/(len(y)//325),
                     in_median=np.median(g.getnnz(1)),out_median=np.median(g.getnnz(0)),label_agreement=same,
                     mask_agreement=(m[edge.row,0]==m[edge.col,0]).mean(),correct_margin=margin.mean(),
                     correction=np.mean(~good&after),damage=np.mean(good&~after),delta=100*(score(y,c+branch)-score(y,c+l))))
            for rate in (.1,.2,.3,.5,.7):
                for kind,mask in mechanisms(x,y,rate,seed,split):
                    fill=fp(z,mask,a)
                    content=forward(fill,p,w['content']);maskf=mask.astype('f')
                    loc=score(y,content+forward(maskf,None,w['branch_local']))
                    native=score(y,content+forward(maskf,p,w['branch_native']))
                    symmetric=score(y,content+forward(maskf,normalize(a.maximum(a.T)),w['branch_symmetric']))
                    rows.append((seed,month,rate,kind,mask.mean(),score(y,content),loc,native,symmetric,100*(native-loc)))
        pd.DataFrame(rows,columns=['seed','month','rate','mechanism','realized','content','local','native','symmetric','delta']).to_csv(path/f'masks{seed}.csv',index=False)
        pd.DataFrame(topo).to_csv(path/f'graphs{seed}.csv',index=False)
        print(seed,flush=True)
if __name__=='__main__': main()
