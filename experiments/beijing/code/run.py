"""P4 additive mask-branch controls with byte-identical frozen content logits."""
import argparse,copy,fcntl,hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from official import GCNFull,verify_sources,SOURCES
from p2_core import GRID,read,sha,dump,f1,fit,prepare,check_gpu

CFG=GRID[2]
def state_hash(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()

def content_logits(pack,run,device='cuda'):
 m=GCNFull(pack['train']['x'].shape[1],128,2,2,.5).to(device)
 m.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True));m.eval();m.requires_grad_(False)
 with torch.no_grad():
  z={k:m(torch.from_numpy(b['x']).to(device),torch.from_numpy(b['edge_index']).to(device)).cpu().numpy() for k,b in pack.items()}
 np.savez_compressed(run/'content_logits.npz',**z)
 del m
 if device=='cuda':torch.cuda.empty_cache()
 return z

def fit_branch(data,base,out,mode,seed,content_path,device='cuda',epochs=500,patience=50):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if device=='cuda':check_gpu();torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats()
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True,warn_only=True)
 content_path=Path(content_path);content_hash=sha(content_path/'best.pt');logits_hash=sha(content_path/'content_logits.npz')
 d=data['train']['missing'].shape[1];m=GCNFull(d,128,2,2,.5).to(device);initial=state_hash(m)
 def tensor(k):
  b=data[k];edge=b['edge_index'] if mode=='graph' else np.empty((2,0),np.int64)
  return torch.from_numpy(b['missing'].astype(np.float32)).to(device),torch.from_numpy(edge).to(device),torch.from_numpy(base[k]).to(device)
 tx,te,tz=tensor('train');vx,ve,vz=tensor('val');ty=torch.from_numpy(data['train']['y']).to(device)
 assert not tz.requires_grad and not vz.requires_grad
 opt=torch.optim.Adam(m.parameters(),lr=.01);best=-1;stale=0;history=[];start=time.monotonic()
 for epoch in range(epochs):
  if time.monotonic()-start>300:raise TimeoutError('300-second branch bound')
  m.train();opt.zero_grad();loss=nn.functional.cross_entropy(tz+m(tx,te),ty)
  if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
  loss.backward();opt.step();m.eval()
  with torch.no_grad():score=f1((vz+m(vx,ve)).softmax(1).cpu().numpy(),data['val']['y'])
  history.append({'epoch':epoch+1,'loss':float(loss),'source_f1':score})
  if score>best+1e-8:best=score;state=copy.deepcopy(m.state_dict());best_epoch=epoch+1;stale=0
  else:stale+=1
  if stale>=patience:break
 m.load_state_dict(state);m.eval();torch.save(state,out/'best.pt');pred={};branch={}
 with torch.no_grad():
  for k in data:
   if k=='train':continue
   x,e,z=tensor(k);v=m(x,e);branch[k]=v.cpu().numpy();pred[k]=(z+v).softmax(1).cpu().numpy()
 np.savez_compressed(out/'predictions.npz',**pred);np.savez_compressed(out/'branch_logits.npz',**branch)
 assert content_hash==sha(content_path/'best.pt') and logits_hash==sha(content_path/'content_logits.npz')
 record={'mode':mode,'seed':seed,'cfg':CFG,'initial_state_sha256':initial,'parameters':sum(p.numel() for p in m.parameters()),
  'content_checkpoint_sha256':content_hash,'content_logits_sha256':logits_hash,'content_gradient_updates':0,
  'best_epoch':best_epoch,'epochs_ran':len(history),'source_f1':best,'checkpoint_sha256':sha(out/'best.pt'),
  'elapsed_seconds':time.monotonic()-start,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,'target_labels_read':False}
 dump(out/'run.json',record);dump(out/'history.json',history)
 del m,opt,state,tx,te,tz,vx,ve,vz,ty
 if device=='cuda':torch.cuda.empty_cache()
 return record

def main(bundle,root):
 bundle,root=Path(bundle).resolve(),Path(root).resolve();root.mkdir(parents=True,exist_ok=False);code=Path(__file__).parent
 contexts=json.loads((bundle/'contexts.json').read_text());assert len(contexts)==20;verify_sources()
 plan={'version':'p4-v1','expected_fits':120,'cfg':CFG,'contexts':contexts,'branch_seed_offset':40000,
  'epochs':500,'patience':50,'source_selection':'source val macro-F1 checkpoint, fixed c2 only',
  'code_sha256':{p.name:sha(p) for p in code.glob('*.py')},'source_manifests':{n:sha(SOURCES/n/'manifest.json') for n in ['gnnmim','fp','fisf']},
  'public_input_sha256':{str(p.relative_to(bundle)):sha(p) for p in (bundle/'data').glob('*/*.npz')},
  'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 dump(root/'frozen_plan.json',plan);jobs=[];preprocessing=[];start=time.monotonic()
 for c in contexts:
  data_path=bundle/'data'/c['context'];data={p.stem:read(p) for p in sorted(data_path.glob('*.npz'))}
  assert all('y' not in b for k,b in data.items() if k.startswith('target'))
  for filler in ['fp','fisf']:
   if time.monotonic()-start>7200:raise TimeoutError('two-hour suite bound')
   pack,seconds=prepare(data_path,filler,root/'preprocessed'/c['context']/filler)
   preprocessing.append(c|{'filler':filler,'seconds':seconds});dump(root/'preprocessing.json',preprocessing)
   name=f"{c['context']}__{filler}__content";content=root/'runs'/name;r=fit(pack,content,filler,CFG,c['seed'])
   base=content_logits(pack,content)
   jobs.append(c|{'filler':filler,'mode':'content','run':name,'source_f1':r['source_f1']});dump(root/'jobs.json',jobs)
   print(json.dumps({'completed':len(jobs),'total':120,'run':name,'target_labels_read':False}),flush=True)
   for mode in ['local','graph']:
    name=f"{c['context']}__{filler}__{mode}";r=fit_branch(data,base,root/'runs'/name,mode,c['seed']+40000,content)
    jobs.append(c|{'filler':filler,'mode':mode,'run':name,'source_f1':r['source_f1']});dump(root/'jobs.json',jobs)
    print(json.dumps({'completed':len(jobs),'total':120,'run':name,'target_labels_read':False}),flush=True)
   del pack,base
 assert len(jobs)==120 and plan['code_sha256']=={p.name:sha(p) for p in code.glob('*.py')};verify_sources()
 dump(root/'cache_sha256.json',{str(p.relative_to(root)):sha(p) for p in (root/'preprocessed').rglob('*.npz')})
 dump(root/'TRAINING_COMPLETE.json',{'fits':120,'elapsed_seconds':time.monotonic()-start,'target_labels_read':False,
  'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--root',required=True);a=p.parse_args()
 os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
 with open(Path(__file__).resolve().parents[3]/'work/training.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);check_gpu();main(a.bundle,a.root)
