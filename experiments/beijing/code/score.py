import argparse,csv,json
from pathlib import Path
import numpy as np
from p2_core import read,sha,dump,f1

def main(bundle,root):
 bundle,root=Path(bundle),Path(root);assert (root/'TRAINING_COMPLETE.json').exists()
 if (root/'SCORING_COMPLETE.json').exists():raise FileExistsError('already scored')
 jobs=json.loads((root/'jobs.json').read_text());assert len(jobs)==120
 for j in jobs:
  run=root/'runs'/j['run'];r=json.loads((run/'run.json').read_text())
  assert abs(f1(read(run/'predictions.npz')['val'],read(bundle/'data'/j['context']/'val.npz')['y'])-j['source_f1'])<1e-12
  assert sha(run/'best.pt')==r['checkpoint_sha256']
 dump(root/'source_decisions.json',jobs);decision_hash=sha(root/'source_decisions.json')
 # All source decisions are committed before the first target-label read.
 rows=[]
 for j in jobs:
  preds=read(root/'runs'/j['run']/'predictions.npz');scores={}
  for env,p in preds.items():
   if env=='val':continue
   y=read(bundle/'data'/j['context']/'private'/(env+'.npz'))['y'];scores[env]={'macro_f1':f1(p,y),'accuracy':float((p.argmax(1)==y).mean()),
    'nll':float(-np.log(p[np.arange(len(y)),y].clip(1e-12,1)).mean()),'brier':float(((p-np.eye(2)[y])**2).sum(1).mean())}
  for env,v in scores.items():
   period=env.split('_')[1];worst=min(s['macro_f1'] for k,s in scores.items() if k.split('_')[1]==period)
   rows.append(j|{'environment':env,'period':period,**v,'period_worst_f1':worst})
 assert len(rows)==1200
 with (root/'results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 dump(root/'SCORING_COMPLETE.json',{'rows':1200,'source_decisions_sha256':decision_hash,'source_decisions_before_target_labels':True})
 print(json.dumps({'rows':1200}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--root',required=True);a=p.parse_args();main(a.bundle,a.root)
