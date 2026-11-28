"""Uniform input ablations and a binary, graph-free StableMiss adaptation."""
from common import *
import h5py

def stablemiss(v,seed,loss='bce',reweight=True):
    # Double parameterization: coefficients of observed features depend on the visibility pattern.
    torch.manual_seed(seed)
    def tensors(q):
        return torch.as_tensor(np.where(q['m'],0,q['x'])),torch.from_numpy((~q['m']).astype('f'))
    x,m=tensors(v['train']); known=v['train']['y']>=0
    x=x[known];m=m[known]; y=torch.as_tensor(v['train']['y'][known],dtype=torch.float32)
    d=m.shape[1]
    # Off-diagonal marginal and cross-covariances for Fourier-transformed values and masks.
    phi=torch.cos(x*torch.randn(d)+2*np.pi*torch.rand(d))*m
    psi=torch.cos(m*torch.randn(d)+2*np.pi*torch.rand(d))
    off=1-torch.eye(d)
    a=nn.Parameter(torch.zeros(len(y))); optim=torch.optim.Adam([a],lr=.01)
    for _ in range(150):
        w=a.softmax(0); f=phi-(w@phi); g=psi-(w@psi)
        penalty=sum((((u*w[:,None]).T@h*off)**2).sum() for u,h in ((f,f),(g,g),(f,g)))
        optim.zero_grad();(penalty+10*(len(y)*w).std(unbiased=False)).backward();optim.step()
    w=a.detach().softmax(0) if reweight else torch.full_like(a,1/len(a)).detach()
    threshold=0.5 if loss=='square' else 0.0
    net=nn.Sequential(nn.Linear(d+1,d+1,bias=False),nn.ReLU(),nn.Linear(d+1,d+1,bias=False),nn.ReLU(),nn.Linear(d+1,d+1,bias=False))
    def pred(x,m):
        ones=torch.ones(len(x),1)
        return (net(torch.cat((ones,m),1))*torch.cat((ones,x*m),1)).sum(1)
    opt=torch.optim.Adam(net.parameters(),lr=.001); best=-1
    for epoch in range(500):
        opt.zero_grad();z=pred(x,m)
        errors=(z-y).square() if loss=='square' else F.binary_cross_entropy_with_logits(z,y,reduction='none')
        (w*errors).sum().backward();opt.step()
        with torch.no_grad(): z=pred(*tensors(v['val'])).numpy()
        val=score(v['val']['y'],(z>=threshold).astype(int))
        if val>best+1e-8:
            best,chosen=val,epoch; state={k:t.clone() for k,t in net.state_dict().items()}
        elif epoch-chosen>=50:break
    net.load_state_dict(state)
    with torch.no_grad():return {k:(pred(*tensors(q)).numpy()>=threshold).astype(int) for k,q in v.items()}

def archived(task,s):
    pack={}; air=task=='Beijing'
    if task=='Bay':
        ctx=f'o0_s{500+s}'; base=BAY/'public'/ctx
        for k in ['train','val']+[m+'_'+e for m in ('may','june') for e in STAGES]:
            period=k.split('_')[0]; b=load(base/(k+'.npz')); graph=load(BAY/f'public/{period}_graph.npz')
            a=matrix(graph['edge_index'],graph['edge_weight'],len(b['x']))
            pack[k]=dict(x=b['x'],m=b['missing'],a=a,y=load(BAY/f'labels/{period}.npz')['y'],filled=load(BAY/'fit/cache'/ctx/'fp'/(k+'.npz'))['x'])
    else:
        root=ROOT/'experiments/metr_la/bundle'
        base=ROOT/'work/beijing/views/data'/f'air_o0_s{310+s}' if air else root/'data'/f'o0_s{400+s}'
        for path in sorted(base.glob('*.npz')):
            k=path.stem; b=load(path)
            if air:
                y=b.get('y') if k in ('train','val') else load(base/'private'/path.name)['y']
            else:
                y=b['y'] if k in ('train','val') else load(root/'private'/(k.rsplit('_a',1)[0]+'.npz'))['y']
            a=matrix(b['edge_index'],b.get('edge_weight',np.ones(b['edge_index'].shape[1],'f')),len(y))
            pack[k]=view(b['x'],b['missing'],y,a)
    return pack

def observed():
    file=ROOT/'work/metr_la'
    a=sp.csr_matrix(load(file/'audited_arrays.npz')['adjacency'].T)
    a.setdiag(0);a.eliminate_zeros()
    if not (file/'metr-la.h5').exists():
        pack={}
        for k in ('train','val','may','june'):
            q=load(RECORD/'inputs'/f'natural-{k}.npz'); assert len(q['y'])%a.shape[0]==0
            pack[k]=view(**q,a=sp.block_diag([a]*(len(q['y'])//a.shape[0]),format='csr'))
        return pack
    with h5py.File(file/'metr-la.h5') as h:
        g=h['df']; t=pd.DatetimeIndex(g['axis1'][:]); speed=g['block0_values'][:]
    pack={}
    for period,month in zip(('train','val','may','june'),(3,4,5,6)):
        ix=np.flatnonzero((t.month==month)&(t.hour==16)&(t.minute==55))
        assert all(np.all(np.diff(t[i-11:i+13].asi8)==300_000_000_000) for i in ix)
        x=np.concatenate([speed[i-11:i+1].T for i in ix]).astype('f');m=x<=0
        future=speed[ix+12].ravel()
        y=np.where(future>0,future<60,-1).astype(int)
        if period=='train':mu,sd=observed_scale(x,m)
        pack[period]=view(np.where(m,0,(x-mu)/sd),m,y,sp.block_diag([a]*len(ix),format='csr'))
    return pack

def main():
    directory=OUT/'baselines';directory.mkdir(exist_ok=True)
    for task in ('Natural-LA','Bay','Beijing','LA'):
        for i in range(5):
            path=directory/f'{task}-{i}.csv'
            if path.exists():continue
            pack=observed() if task=='Natural-LA' else archived(task,i)
            rows=[];s=820+i
            for mode in ('content','local','native','mask','joint','gnnmim','stablemiss'):
                if mode=='stablemiss':res=stablemiss(pack,s)
                else:res=fit(pack,mode,s,base if mode in ('local','native') else None)
                if mode=='content':base=res
                for k,v in pack.items():
                    if k in ('train','val'):continue
                    for subgroup in (('all','incomplete') if task=='Natural-LA' else ('all',)):
                        keep=(v['y']>=0)
                        if subgroup=='incomplete':keep&=v['m'].any(1)
                        rows.append((task,s,k,mode,subgroup,keep.sum(),score(v['y'][keep],res[k][keep])))
            pd.DataFrame(rows,columns=['task','seed','view','model','subset','n','f1']).to_csv(path,index=False)
            print(task,s,flush=True)
if __name__=='__main__':main()
