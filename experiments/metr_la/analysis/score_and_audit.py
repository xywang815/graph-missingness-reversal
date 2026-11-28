"""Local, post-freeze scoring and independent saved-artifact checks. Never select models."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2))
def softmax(x):
 v=np.exp(x.astype(np.float64)-x.max(1,keepdims=True));return v/v.sum(1,keepdims=True)
def metric(p,y):
 valid=y>=0;y=y[valid];p=p[valid];pred=p.argmax(1);cm=np.bincount(2*y+pred,minlength=4).reshape(2,2)
 return {'macro_f1':float(np.mean(2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1))),'accuracy':float(np.trace(cm)/cm.sum()),'n':len(y),'confusion':json.dumps(cm.tolist())}
def main(root,results):
 root,results=Path(root),Path(results); bundle=root/'bundle'; out=root/'analysis';complete=json.loads((results/'TRAINING_COMPLETE.json').read_text());assert complete['fits']==300
 out.mkdir(exist_ok=True)
 jobs=json.loads((results/'jobs.json').read_text());assert len(jobs)==300;plan=json.loads((results/'frozen_plan.json').read_text());decisions=json.loads((results/'source_decisions_frozen.json').read_text())
 assert sha(results/'jobs.json')==decisions['jobs_sha256'] and sha(root/'protocol.json')==plan['protocol_sha256']
 assert plan['code_sha256']=={p.name:sha(p) for p in sorted((root/'code').glob('*.py'))}
 for rel,h in plan['public_input_sha256'].items():assert sha(bundle/rel)==h
 for rel,h in plan['metadata_sha256'].items():assert sha(bundle/rel)==h
 caches=json.loads((results/'cache_sha256.json').read_text());assert len(caches)==480
 cache_details=[]
 for rel,h in caches.items():
  assert sha(results/rel)==h
  _,context,filler,filename=Path(rel).parts;filled=read(results/rel)['x'];public=read(bundle/'data'/context/filename);obs=~public['missing']
  assert filled.shape==public['x'].shape and np.isfinite(filled).all()
  changed=int(np.count_nonzero(filled[obs]!=public['x'][obs]));assert changed==0 if filler=='fp' else changed<=8
  cache_details.append({'context':context,'filler':filler,'view':Path(filename).stem,'observed_cells_changed':changed})
 pd.DataFrame(cache_details).to_csv(out/'imputation_observed_value_audit.csv',index=False)
 # Private labels are opened only after all source decisions and artifacts pass their freeze checks.
 labels={k:read(bundle/'private'/f'{k}.npz')['y'] for k in ['target_may','target_june']};rows=[];source_checks=0;additive_checks=0;probability_checks=0;runs={}
 for j in jobs:
  path=results/'runs'/j['run'];r=json.loads((path/'run.json').read_text());hist=json.loads((path/'history.json').read_text());runs[j['run']]=r
  assert r['target_labels_read'] is False and sha(path/'best.pt')==r['checkpoint_sha256']
  assert sha(path/'predictions.npz')==r['predictions_sha256']==decisions['predictions'][j['run']] and sha(path/'logits.npz')==r['logits_sha256']
  p=read(path/'predictions.npz');raw=read(path/'logits.npz');datafolder='complete' if j['filler']=='complete' else j['context'];vy=read(bundle/'data'/datafolder/'val.npz')['y']
  assert abs(metric(p['val'],vy)['macro_f1']-r['source_f1'])<1e-12 and abs(r['source_f1']-j['source_f1'])<1e-12
  assert abs(max(h['source_f1'] for h in hist)-r['source_f1'])<1e-8 and hist[r['best_epoch']-1]['source_f1']==r['source_f1'];source_checks+=1
  if j['mode'].startswith('branch_'):
   content=results/'runs'/f"{j['context']}__{j['filler']}__content";assert r['content_gradient_updates']==0 and r['content_checkpoint_sha256']==sha(content/'best.pt') and r['content_logits_sha256']==sha(content/'logits.npz')
   base=read(content/'logits.npz');br=read(path/'branch_logits.npz')
   for k in br:assert np.array_equal(raw[k],base[k]+br[k]);additive_checks+=1
  for k,v in p.items():
   assert np.isfinite(v).all() and (v>=0).all() and np.allclose(v.sum(1),1,atol=2e-7) and np.allclose(v,softmax(raw[k]),atol=2e-7);probability_checks+=1
   if k=='val':continue
   period=k.rsplit('_a',1)[0] if '_a' in k else k; a=[.6,.3,0,-.3,-.6][int(k[-1])] if '_a' in k else np.nan
   rows.append({**j,'period':period,'association':a,'view':k,**metric(v,labels[period])})
 paired_groups=0
 for c in json.loads((bundle/'contexts.json').read_text()):
  for filler in ['fp','fisf']:
   group={m:runs[f"{c['context']}__{filler}__{m}"] for m in ['content','content_local','concat_zero','concat_true','branch_local','branch_native','branch_symmetric']}
   for pair in [('content','content_local'),('concat_zero','concat_true'),('branch_local','branch_native','branch_symmetric')]:
    assert len({group[k]['initial_state_sha256'] for k in pair})==1 and len({group[k]['parameters'] for k in pair})==1
   paired_groups+=1
 for seed in range(400,410):assert runs[f'complete_s{seed}__complete__content']['initial_state_sha256']==runs[f'complete_s{seed}__complete__content_local']['initial_state_sha256']
 assert len(rows)==2840 and source_checks==300 and additive_checks==1320
 refs=[];persistence_checks=0;normalizations=json.loads((bundle/'normalizations.json').read_text());threshold=json.loads((bundle/'task.json').read_text())['threshold']
 for path in sorted((results/'persistence').glob('*.npz')):
  if path.stem=='complete':c={'context':'complete','orientation':-1,'seed':-1,'filler':'complete'}
  else:
   context,filler=path.stem.split('__');o,s=context.split('_');c={'context':context,'orientation':int(o[1:]),'seed':int(s[1:]),'filler':filler}
  for k,v in read(path).items():
   n=normalizations[c['context']];boundary=np.float32((np.float32(threshold)-np.float32(n['mean'][-1]))/np.float32(n['std'][-1]))
   cache_path=bundle/'data/complete'/f'{k}.npz' if c['filler']=='complete' else results/'preprocessed'/c['context']/c['filler']/f'{k}.npz'
   assert np.array_equal(v.argmax(1),(read(cache_path)['x'][:,-1]<boundary).astype(np.int64));persistence_checks+=1
   if k=='val':continue
   period=k.rsplit('_a',1)[0] if '_a' in k else k;a=[.6,.3,0,-.3,-.6][int(k[-1])] if '_a' in k else np.nan
   refs.append({**c,'mode':'persistence','period':period,'association':a,'view':k,**metric(v,labels[period])})
 assert len(refs)==402
 df=pd.DataFrame(rows);df.to_csv(out/'target_scores.csv',index=False);pd.DataFrame(refs).to_csv(out/'persistence_scores.csv',index=False)
 active=df[df.filler!='complete'];pairs=[];idx=['context','orientation','seed','filler','period','association']
 pivot=active.pivot(index=idx,columns='mode',values='macro_f1').reset_index()
 for _,r in pivot.iterrows():
  for mode,ref in [('branch_native','branch_local'),('branch_symmetric','branch_local'),('concat_true','concat_zero'),('content_local','content')]:pairs.append({k:r[k] for k in idx}|{'contrast':mode+'-minus-'+ref,'delta':r[mode]-r[ref]})
 paired=pd.DataFrame(pairs);paired.to_csv(out/'paired_deltas.csv',index=False);summary=[]
 for keys,g in paired.groupby(['filler','orientation','period','association','contrast']):
  summary.append(dict(zip(['filler','orientation','period','association','contrast'],keys))|{'mean':g.delta.mean(),'sd':g.delta.std(ddof=1),'n':len(g),'negative_seeds':int((g.delta<0).sum()),'positive_seeds':int((g.delta>0).sum())})
 summary=pd.DataFrame(summary);summary.to_csv(out/'contrast_summary.csv',index=False)
 primary=summary[(summary.association==-.6)&(summary.contrast=='branch_native-minus-branch_local')].copy();primary['passes_work_criterion']=(primary['mean']<=-.05)&(primary.negative_seeds>=8);assert len(primary)==8;primary.to_csv(out/'primary_replication.csv',index=False)
 counts=primary.groupby('filler').passes_work_criterion.sum().to_dict();replication={'criterion':'mean <= -0.05 and >=8/10 negative; >=3/4 cells per filler; both fillers for broad replication','passing_cells':{k:int(v) for k,v in counts.items()},'broad_replication':all(v>=3 for v in counts.values()),'target_selection_performed':False}
 dump(out/'replication_decision.json',replication)
 audit={'passed':True,'source_f1_recomputed':source_checks,'model_target_rows':len(rows),'persistence_rows':len(refs),'persistence_reconstructed_views':persistence_checks,'paired_groups':paired_groups,'complete_paired_groups':10,'frozen_additive_checks':additive_checks,'softmax_checks':probability_checks,'imputation_cache_hashes':len(caches),'public_input_hashes':len(plan['public_input_sha256']),'code_hashes_match':True,'source_decisions_frozen_before_private_labels_read':True}
 dump(root/'evidence/result_audit.json',audit);print(json.dumps({'audit':audit,'replication':replication,'primary':primary.to_dict('records')},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--results',required=True);a=p.parse_args();main(a.root,a.results)
