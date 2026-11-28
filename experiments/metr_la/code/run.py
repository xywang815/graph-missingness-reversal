"""Execute 300 preregistered fits; private target labels are never opened here."""
import argparse, fcntl, json, os, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4'); os.environ.setdefault('MKL_NUM_THREADS','4'); os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from core import read,sha,dump,fit,prepare,check_gpu,verify_sources,SOURCES

def load_data(path):
    data={p.stem:read(p) for p in sorted(path.glob('*.npz'))}
    assert all('y' not in b and 'future' not in b for k,b in data.items() if k.startswith('target'))
    return data
def persistence(pack,normalization,threshold,dest):
    mean=normalization['mean'][-1]; std=normalization['std'][-1]; preds={}
    for k,b in pack.items():
        if k=='train': continue
        # Compare in normalized coordinates to preserve ties at the source median.
        boundary=np.float32((np.float32(threshold)-np.float32(mean))/np.float32(std))
        pred=(b['x'][:,-1]<boundary).astype(np.int64); preds[k]=np.eye(2,dtype=np.float32)[pred]
    dest.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(dest,**preds)
def main(bundle,root):
    bundle,root=Path(bundle).resolve(),Path(root).resolve(); root.mkdir(parents=True,exist_ok=False); code=Path(__file__).parent
    torch.set_num_threads(4); verify_sources(); contexts=json.loads((bundle/'contexts.json').read_text()); assert len(contexts)==20
    norm=json.loads((bundle/'normalizations.json').read_text()); task=json.loads((bundle/'task.json').read_text())
    public_hash={str(p.relative_to(bundle)):sha(p) for p in sorted((bundle/'data').rglob('*.npz'))}; assert len(public_hash)==244
    metadata_hash={p:sha(bundle/p) for p in ['contexts.json','normalizations.json','task.json','manifest.json']}
    plan={'expected_fits':300,'contexts':contexts,'protocol_sha256':sha(code.parent/'protocol.json'),'code_sha256':{p.name:sha(p) for p in sorted(code.glob('*.py'))},'metadata_sha256':metadata_hash,
        'source_manifests':{n:sha(SOURCES/n/'manifest.json') for n in ['gnnmim','fp','fisf','dcrnn']},'public_input_sha256':public_hash,'source_selection':'fixed c2, best April macro-F1, first epoch on ties',
        'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'torch':torch.__version__,'numpy':np.__version__,'cuda':torch.version.cuda}
    dump(root/'frozen_plan.json',plan); jobs=[]; prep=[]; start=time.monotonic()
    def job(c,filler,pack,mode,seed,base=None,content=None):
        if time.monotonic()-start>10800: raise TimeoutError('Three-hour suite limit')
        name=f"{c['context']}__{filler}__{mode}"; path=root/'runs'/name; r=fit(pack,path,mode,seed,base,content)
        jobs.append({**c,'filler':filler,'mode':mode,'run':name,'source_f1':r['source_f1']}); dump(root/'jobs.json',jobs)
        print(json.dumps({'completed':len(jobs),'total':300,'run':name,'source_f1':r['source_f1'],'seconds':r['elapsed_seconds'],'target_labels_read':False}),flush=True)
        return path
    for c in contexts:
        data=load_data(bundle/'data'/c['context'])
        for filler in ['fp','fisf']:
            pack,seconds=prepare(data,filler,root/'preprocessed'/c['context']/filler); prep.append({**c,'filler':filler,'seconds':seconds}); dump(root/'preprocessing.json',prep)
            persistence(pack,norm[c['context']],task['threshold'],root/'persistence'/f"{c['context']}__{filler}.npz")
            content=job(c,filler,pack,'content',c['seed']); base=read(content/'logits.npz')
            for mode in ['content_local','concat_zero','concat_true']: job(c,filler,pack,mode,c['seed'])
            for mode in ['branch_local','branch_native','branch_symmetric']: job(c,filler,pack,mode,c['seed']+40000,base,content)
            del pack,base
    complete=load_data(bundle/'data/complete'); persistence(complete,norm['complete'],task['threshold'],root/'persistence/complete.npz')
    for seed in range(400,410):
        c={'context':f'complete_s{seed}','orientation':-1,'seed':seed}
        for mode in ['content','content_local']: job(c,'complete',complete,mode,seed)
    assert len(jobs)==300 and plan['code_sha256']=={p.name:sha(p) for p in sorted(code.glob('*.py'))}; verify_sources()
    assert public_hash=={str(p.relative_to(bundle)):sha(p) for p in sorted((bundle/'data').rglob('*.npz'))}
    assert metadata_hash=={p:sha(bundle/p) for p in metadata_hash}
    dump(root/'cache_sha256.json',{str(p.relative_to(root)):sha(p) for p in sorted((root/'preprocessed').rglob('*.npz'))})
    dump(root/'source_decisions_frozen.json',{'jobs_sha256':sha(root/'jobs.json'),'predictions':{j['run']:sha(root/'runs'/j['run']/'predictions.npz') for j in jobs},'target_labels_read':False})
    dump(root/'TRAINING_COMPLETE.json',{'fits':300,'elapsed_seconds':time.monotonic()-start,'target_labels_read':False,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--bundle',required=True); p.add_argument('--root',required=True); a=p.parse_args()
    with open(Path(__file__).resolve().parents[3]/'work/training.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); check_gpu(); main(a.bundle,a.root)
