"""Weighted adapter to pinned GCNFull, source-only fitting, and exact artifacts."""
import copy, hashlib, json, os, random, subprocess, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from official import GCNFull, impute, verify_sources, SOURCES

def read(p):
    with np.load(p,allow_pickle=False) as z: return {k:z[k] for k in z.files}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v): Path(p).parent.mkdir(parents=True,exist_ok=True); Path(p).write_text(json.dumps(v,indent=2))
def state_hash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def f1(p,y):
    known=y>=0; pred=np.asarray(p)[known].argmax(1); y=y[known]
    return float(np.mean([2*((pred==k)&(y==k)).sum()/max((pred==k).sum()+(y==k).sum(),1) for k in [0,1]]))
def check_gpu():
    p=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    other=[int(x) for x in p.splitlines() if x.strip().isdigit() and int(x)!=os.getpid()]
    if other: raise RuntimeError(f'Other GPU jobs present: {other}')
class WeightedGCN(GCNFull):
    def forward(self,x,edge_index,edge_weight=None):
        assert self.num_layers==2
        for conv in self.convs[:-1]:
            x=F.relu(conv(x,edge_index,edge_weight=edge_weight)); x=F.dropout(x,p=self.dropout,training=self.training)
        return self.convs[-1](x,edge_index,edge_weight=edge_weight)
def graph(b,mode):
    if mode in ['content_local','branch_local']: return np.empty((2,0),np.int64),np.empty(0,np.float32)
    if mode=='branch_symmetric': return b['sym_edge_index'],b['sym_edge_weight']
    return b['edge_index'],b['edge_weight']
def features(b,mode):
    if mode.startswith('branch_'): return b['missing'].astype(np.float32)
    if mode=='concat_true': return np.concatenate([b['x'],b['missing'].astype(np.float32)],1)
    if mode=='concat_zero': return np.concatenate([b['x'],np.zeros_like(b['x'])],1)
    return b['x']
def prepare(data,filler,cache):
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=False); start=time.monotonic(); pack={}
    for k,b in data.items():
        # FP/FISF API has no weights: symmetric binary union, shared by all models.
        x=impute(filler,b['x'],b['sym_edge_index'],b['missing'])
        np.savez_compressed(cache/f'{k}.npz',x=x); pack[k]={**b,'x':x}
    return pack,time.monotonic()-start
def fit(pack,out,mode,seed,base=None,content_path=None,device='cuda',epochs=500,patience=50):
    out=Path(out); out.mkdir(parents=True,exist_ok=False); torch.set_num_threads(4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device=='cuda': check_gpu(); torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.benchmark=False; torch.use_deterministic_algorithms(True,warn_only=True)
    m=WeightedGCN(features(pack['train'],mode).shape[1],128,2,2,.5).to(device); initial=state_hash(m)
    if base is not None:
        assert mode.startswith('branch_') and content_path is not None
        ch=sha(Path(content_path)/'best.pt'); lh=sha(Path(content_path)/'logits.npz')
    def tensors(k):
        b=pack[k]; e,w=graph(b,mode)
        x=torch.from_numpy(features(b,mode)).to(device); e=torch.from_numpy(e).to(device); w=torch.from_numpy(w).to(device)
        z=torch.from_numpy(base[k]).to(device) if base is not None else torch.zeros((len(x),2),device=device)
        assert not z.requires_grad; return x,e,w,z
    tx,te,tw,tz=tensors('train'); vx,ve,vw,vz=tensors('val'); ty=torch.from_numpy(pack['train']['y']).to(device); known=ty>=0
    opt=torch.optim.Adam(m.parameters(),lr=.01); best=-1; stale=0; history=[]; start=time.monotonic()
    for epoch in range(epochs):
        if time.monotonic()-start>300: raise TimeoutError('300-second fit limit')
        m.train(); opt.zero_grad(); logits=tz+m(tx,te,tw); loss=F.cross_entropy(logits[known],ty[known])
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite source loss')
        loss.backward(); opt.step(); m.eval()
        with torch.no_grad(): score=f1((vz+m(vx,ve,vw)).softmax(1).cpu().numpy(),pack['val']['y'])
        history.append({'epoch':epoch+1,'loss':float(loss),'source_f1':score})
        if score>best+1e-8: best=score; state=copy.deepcopy(m.state_dict()); best_epoch=epoch+1; stale=0
        else: stale+=1
        if stale>=patience: break
    m.load_state_dict(state); m.eval(); torch.save(state,out/'best.pt'); pred={}; raw={}; branch={}
    with torch.no_grad():
        for k in pack:
            x,e,w,z=tensors(k); v=m(x,e,w); raw[k]=(z+v).cpu().numpy()
            if k!='train': pred[k]=(z+v).softmax(1).cpu().numpy()
            if base is not None and k!='train': branch[k]=v.cpu().numpy()
    np.savez_compressed(out/'predictions.npz',**pred); np.savez_compressed(out/'logits.npz',**raw)
    if base is not None:
        np.savez_compressed(out/'branch_logits.npz',**branch)
        assert ch==sha(Path(content_path)/'best.pt') and lh==sha(Path(content_path)/'logits.npz')
    record={'mode':mode,'seed':seed,'initial_state_sha256':initial,'parameters':sum(p.numel() for p in m.parameters()),'best_epoch':best_epoch,'epochs_ran':len(history),'source_f1':best,
        'checkpoint_sha256':sha(out/'best.pt'),'predictions_sha256':sha(out/'predictions.npz'),'logits_sha256':sha(out/'logits.npz'),'elapsed_seconds':time.monotonic()-start,
        'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,'target_labels_read':False,'supervised_train_nodes':int(known.sum())}
    if base is not None: record.update(content_checkpoint_sha256=ch,content_logits_sha256=lh,content_gradient_updates=0)
    dump(out/'run.json',record); dump(out/'history.json',history)
    del m,opt,state,tx,te,tw,tz,vx,ve,vw,vz,ty
    if device=='cuda': torch.cuda.empty_cache()
    return record
