"""Frozen-content baselines and training utilities for the Beijing graph."""
import argparse,copy,fcntl,hashlib,json,os,random,subprocess,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from official import GCNFull,impute,verify_sources,SOURCES

GRID=[{'hidden':64,'lr':.005},{'hidden':64,'lr':.01},{'hidden':128,'lr':.01}]
def read(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2))
def f1(p,y):
 pred=np.asarray(p).argmax(1);return float(np.mean([2*((pred==k)&(y==k)).sum()/max((pred==k).sum()+(y==k).sum(),1) for k in [0,1]]))
def check_gpu():
 p=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
 other=[int(x) for x in p.splitlines() if x.strip().isdigit() and int(x)!=os.getpid()]
 if other:raise RuntimeError(f'Other GPU jobs present: {other}')
class MLP(nn.Module):
 def __init__(self,d,h):super().__init__();self.l1=nn.Linear(d,h);self.l2=nn.Linear(h,2)
 def forward(self,x,edge):return self.l2(nn.functional.dropout(self.l1(x).relu(),p=.5,training=self.training))
class Branch(nn.Module):
 def __init__(self,d,h):super().__init__();self.content=GCNFull(d,h,2,2,.5);self.mask=GCNFull(d,h,2,2,.5)
 def forward(self,x,e):
  d=x.shape[1]//2;c=self.content(x[:,:d],e);m=self.mask(x[:,d:],e)
  if self.training:m=m*(torch.rand((),device=x.device)>=.75)/.25
  return c+m

def prepare(data,method,cache):
 """Features-only preprocessing, including unlabeled target graph adaptation."""
 cache=Path(cache);cache.mkdir(exist_ok=True,parents=True);pack={};t0=time.monotonic()
 for p in sorted(Path(data).glob('*.npz')):
  b=read(p);x=b['x'];missing=b['missing']
  if method in ['fp','fisf']:
   dest=cache/(p.stem+'.npz')
   if dest.exists():x=read(dest)['x']
   else:
    x=impute(method,x,b['edge_index'],missing);np.savez_compressed(dest,x=x)
  if method in ['gnnmim','mlp_mask','branchdrop0.75']:x=np.concatenate([x,missing.astype(np.float32)],1)
  pack[p.stem]={'x':x,'edge_index':b['edge_index']}
  if 'y' in b:pack[p.stem]['y']=b['y']
 return pack,time.monotonic()-t0

def fit(pack,out,method,cfg,seed,device='cuda',epochs=500,patience=50):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if device=='cuda':check_gpu();torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats()
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
 torch.use_deterministic_algorithms(True,warn_only=True)
 d=pack['train']['x'].shape[1];h=cfg['hidden']
 model=(MLP(d,h) if method.startswith('mlp') else Branch(d//2,h) if method.startswith('branch') else GCNFull(d,h,2,2,.5)).to(device)
 def tensors(b):return torch.from_numpy(b['x']).to(device),torch.from_numpy(b['edge_index']).to(device)
 tx,te=tensors(pack['train']);vx,ve=tensors(pack['val']);ty=torch.from_numpy(pack['train']['y']).to(device);vy=pack['val']['y']
 opt=torch.optim.Adam(model.parameters(),lr=cfg['lr']);best=-1;stale=0;history=[];start=time.monotonic()
 for epoch in range(epochs):
  if time.monotonic()-start>300:raise TimeoutError('300-second fit bound')
  model.train();opt.zero_grad();loss=nn.functional.cross_entropy(model(tx,te),ty)
  if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
  loss.backward();opt.step();model.eval()
  with torch.no_grad():score=f1(model(vx,ve).softmax(1).cpu().numpy(),vy)
  history.append({'epoch':epoch+1,'loss':float(loss),'source_f1':score})
  if score>best+1e-8:best=score;state=copy.deepcopy(model.state_dict());best_epoch=epoch+1;stale=0
  else:stale+=1
  if stale>=patience:break
 model.load_state_dict(state);model.eval();torch.save(state,out/'best.pt');pred={}
 with torch.no_grad():
  for name,b in pack.items():
   if name=='train':continue
   x,e=tensors(b);pred[name]=model(x,e).softmax(1).cpu().numpy()
 np.savez_compressed(out/'predictions.npz',**pred)
 record={'method':method,'cfg':cfg,'seed':seed,'best_epoch':best_epoch,'epochs_ran':len(history),'source_f1':best,
  'checkpoint_sha256':sha(out/'best.pt'),'parameters':sum(p.numel() for p in model.parameters()),'elapsed_seconds':time.monotonic()-start,
  'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,'target_labels_read':False}
 dump(out/'run.json',record);dump(out/'history.json',history)
 del model,opt,state,tx,te,vx,ve,ty
 if device=='cuda':torch.cuda.empty_cache()
 return record
