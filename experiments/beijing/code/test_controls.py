"""Meaningful controls: source/target boundary, identical branch init, frozen-content/additivity."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from p2_core import fit,read,sha
from run import fit_branch,content_logits,CFG
from build_core import mask

class Controls(unittest.TestCase):
 def test_new_mask_pair_budget_and_determinism(self):
  y=np.array([0,1]*50);a,au=mask(y,.6,310,0);b,bu=mask(y,.6,310,1)
  np.testing.assert_array_equal(a.sum(1),4);np.testing.assert_array_equal(a,mask(y,.6,310,0)[0])
  self.assertTrue(np.all(a[:,:8]!=b[:,:8]));self.assertEqual(au['pattern_one_count'],50)
 def test_frozen_additive_branches(self):
  rng=np.random.default_rng(3);n=20;d=10;edge=np.array([list(range(n-1))+list(range(1,n)),list(range(1,n))+list(range(n-1))])
  data={};pack={}
  for k in ['train','val','target_y2015_a-0.6']:
   x=rng.normal(size=(n,d)).astype(np.float32);m=rng.random((n,d))<.4
   data[k]={'missing':m,'edge_index':edge};pack[k]={'x':x,'edge_index':edge}
   if k in ['train','val']:data[k]['y']=pack[k]['y']=np.arange(n)%2
  with tempfile.TemporaryDirectory() as t:
   t=Path(t);content=t/'content';fit(pack,content,'fp',CFG,310,device='cpu',epochs=2,patience=2)
   base=content_logits(pack,content,device='cpu');saved=sha(content/'best.pt');records=[]
   for mode in ['local','graph']:
    r=fit_branch(data,base,t/mode,mode,40310,content,device='cpu',epochs=2,patience=2);records.append(r)
    self.assertEqual(sha(content/'best.pt'),saved);self.assertEqual(r['content_gradient_updates'],0);self.assertFalse(r['target_labels_read'])
    pred=read(t/mode/'predictions.npz');branch=read(t/mode/'branch_logits.npz')
    for k,p in pred.items():np.testing.assert_allclose(torch.from_numpy(base[k]+branch[k]).softmax(1).numpy(),p,atol=1e-7)
   self.assertEqual(records[0]['initial_state_sha256'],records[1]['initial_state_sha256'])
   self.assertEqual(records[0]['parameters'],records[1]['parameters'])
   self.assertEqual(records[0]['content_logits_sha256'],records[1]['content_logits_sha256'])
if __name__=='__main__':unittest.main()
