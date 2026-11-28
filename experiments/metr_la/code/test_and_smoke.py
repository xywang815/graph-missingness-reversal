"""Meaningful regression checks and two-epoch real-source GPU smoke; no target scoring."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from core import WeightedGCN,GCNFull,read,sha,dump,f1,fit,prepare,impute,graph,verify_sources

def main(bundle,out):
    bundle,out=Path(bundle),Path(out); out.mkdir(parents=True,exist_ok=False); torch.set_num_threads(4); verify_sources()
    torch.manual_seed(17); x=torch.randn(5,3); e=torch.tensor([[0,1,2,3,4,0],[1,2,3,4,0,3]]); w=torch.tensor([.2,.4,.6,.8,1.,.9])
    official=GCNFull(3,8,2,2,.5).eval(); weighted=WeightedGCN(3,8,2,2,.5).eval(); weighted.load_state_dict(official.state_dict())
    assert torch.allclose(official(x,e),weighted(x,e,torch.ones(e.shape[1])),atol=1e-6)
    empty=torch.empty((2,0),dtype=torch.long); local=weighted(x,empty,torch.empty(0))
    affine=weighted.convs[1].lin((weighted.convs[0].lin(x)+weighted.convs[0].bias).relu())+weighted.convs[1].bias
    assert torch.allclose(local,affine,atol=1e-6)
    a=torch.eye(5); a[e[1],e[0]]=w; deg=a.sum(1); norm=deg.rsqrt()[:,None]*a*deg.rsqrt()[None,:]
    manual=norm@weighted.convs[1].lin((norm@weighted.convs[0].lin(x)+weighted.convs[0].bias).relu())+weighted.convs[1].bias
    assert torch.allclose(weighted(x,e,w),manual,atol=1e-6)
    assert not torch.allclose(weighted(x,e,w),weighted(x,e.flip(0),w))
    assert f1(np.array([[1.,0],[0,1],[0,1]]),np.array([0,1,-1]))==1.
    # Official FISF and accelerated distance implementation must agree on a connected toy.
    ring=torch.tensor([[0,1,1,2,2,3,3,4,4,0],[1,0,2,1,3,2,4,3,0,4]])
    xx=np.arange(20,dtype=np.float32).reshape(5,4)/10; missing=np.array([[0,1,0,1],[1,0,1,0],[0,1,1,0],[1,0,0,1],[0,0,1,1]],bool); xx[missing]=0
    slow=impute('fisf',xx,ring,missing,iterations=10,fast=False); fast=impute('fisf',xx,ring,missing,iterations=10,fast=True)
    assert np.allclose(slow,fast,atol=1e-6)
    public=list((bundle/'data').rglob('*.npz')); assert len(public)==244
    for path in public:
        b=read(path); n=len(b['x']); assert np.isfinite(b['x']).all(); assert b['missing'].shape==(n,12)
        assert 'future' not in b and (not path.stem.startswith('target') or 'y' not in b)
        for prefix in ['', 'sym_']:
            edge=b[prefix+'edge_index']; weight=b[prefix+'edge_weight']; assert edge.shape[1]==len(weight) and (weight>0).all() and edge.min()>=0 and edge.max()<n
            assert np.all(b['day'][edge[0]]==b['day'][edge[1]]) and not np.any(edge[0]==edge[1])
        if path.parent.name!='complete': assert np.all(b['missing'].sum(1)==6) and np.all(b['x'][b['missing']]==0)
    data={k:read(bundle/'data/o0_s400'/f'{k}.npz') for k in ['train','val']}; smoke=[]
    for filler in ['fp','fisf']:
        pack,seconds=prepare(data,filler,out/'cache'/filler)
        cp=out/filler/'content'; r=fit(pack,cp,'content',400,epochs=2); smoke.append(r); base=read(cp/'logits.npz'); rh={}
        for mode in ['content_local','concat_zero','concat_true','branch_local','branch_native','branch_symmetric']:
            branch=mode.startswith('branch_'); r=fit(pack,out/filler/mode,mode,40400 if branch else 400,base if branch else None,cp if branch else None,epochs=2)
            smoke.append(r); rh[mode]=r['initial_state_sha256']
            if branch:
                raw=read(out/filler/mode/'logits.npz'); br=read(out/filler/mode/'branch_logits.npz'); assert np.array_equal(raw['val'],base['val']+br['val'])
        assert rh['content_local']==smoke[-7]['initial_state_sha256']
        assert rh['concat_zero']==rh['concat_true'] and len({rh[k] for k in rh if k.startswith('branch_')})==1
    dump(out/'tests.json',{'weighted_ones_matches_upstream':True,'weighted_incoming_normalization_matches_manual':True,'direction_is_preserved':True,'self_only_equals_two_affine_layers':True,'unknown_labels_excluded':True,
        'fisf_acceleration_matches_official_toy':True,'audited_public_views':244,'real_source_smoke_fits':14,'paired_initialization_and_frozen_logits':True,'target_labels_read':False,'smoke':smoke})
    print(json.dumps({'passed':True,'public_views':244,'smoke_fits':14,'target_labels_read':False}))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--bundle',required=True); p.add_argument('--out',required=True); a=p.parse_args(); main(a.bundle,a.out)
