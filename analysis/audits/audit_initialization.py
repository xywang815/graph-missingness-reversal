"""Compare initialization bytes across implementations using the original parameter names."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp

out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'analysis/replay/code'))
import common
class Captured(Exception):
    pass

def fingerprint(parameters,lr):
    names=['convs.0.lin.weight','convs.0.bias','convs.1.lin.weight','convs.1.bias']
    pairs=list(zip(names,parameters,strict=True))
    digest=hashlib.sha256()
    for name,parameter in sorted(pairs):
        digest.update(name.encode());digest.update(parameter.detach().cpu().numpy().tobytes())
    raise Captured(digest.hexdigest())

def main():
    dummy=np.zeros((2,12),'f')
    q={'x':dummy,'m':dummy.astype(bool),'a':sp.eye(2,format='csr',dtype='f'),'filled':dummy}
    views={'train':q,'val':q};rows=[]
    with patch.object(common.torch.optim,'Adam',side_effect=fingerprint):
        for s in range(500,505):
            for mode in ('local','native'):
                run=common.ARCH/f'o0_s{s}__fp__branch_{mode}/run.json'
                actual=json.loads(run.read_text())
                assert actual['seed']==s+40000 and not actual['target_labels_read']
                try:common.fit(views,mode,actual['seed'])
                except Captured as captured:
                    gpu=actual['initial_state_sha256'];cpu=str(captured)
                    rows.append(dict(seed=actual['seed'],mode=mode,gpu_sha256=gpu,cpu_sha256=cpu,equal=gpu==cpu))
    df=pd.DataFrame(rows);assert len(df)==10
    assert (df.groupby('seed')[['gpu_sha256','cpu_sha256']].nunique()==1).all().all()
    df.to_csv(out/'initial_states.csv',index=False)
    print('Equal across implementations:',int(df.equal.sum()),'of',len(df))
if __name__=='__main__':main()
