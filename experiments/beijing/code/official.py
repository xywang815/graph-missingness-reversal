"""Load reviewed, pinned official algorithm bodies; isolate unrelated repo imports.
FP/FISF: Apache-2.0; GNNmim: MIT. The setup script retrieves the original files and licenses.
Only FISF distance search is accelerated; tests compare the upstream result.
"""
import ast,collections,contextlib,hashlib,importlib.util,io,json,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from torch_geometric.nn import GCNConv
from torch_geometric.typing import Adj,OptTensor
from torch_scatter import scatter_add

SOURCES=Path(__file__).resolve().parents[3]/'work/sources'
def verify_sources():
 for name in ['gnnmim','fp','fisf']:
  m=json.loads((SOURCES/name/'manifest.json').read_text())
  for rel,expected in m['files'].items():
   assert hashlib.sha256((SOURCES/name/rel).read_bytes()).hexdigest()==expected
def extract(path,names,ns):
 tree=ast.parse(Path(path).read_text());nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
 assert {n.name for n in nodes}==set(names)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
verify_sources()
ns={'torch':torch,'F':F,'GCNConv':GCNConv}
extract(SOURCES/'gnnmim/models.py',['GCNFull'],ns);GCNFull=ns['GCNFull']
fp_ns={'torch':torch,'Tensor':torch.Tensor,'Adj':Adj,'OptTensor':OptTensor,'scatter_add':scatter_add}
extract(SOURCES/'fp/src/utils.py',['get_symmetrically_normalized_adjacency'],fp_ns)
extract(SOURCES/'fp/src/feature_propagation.py',['FeaturePropagation'],fp_ns);FeaturePropagation=fp_ns['FeaturePropagation']
spec=importlib.util.spec_from_file_location('official_fisf_core',SOURCES/'fisf/fisf.py')
upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
OriginalFISF=upstream.FISF

def fast_distance(self,edge_index,feature_mask,mask_type,pre=None,feat_dim=None,virtual_idx=None):
 n=len(feature_mask);incoming=[[] for _ in range(n)]
 for a,b in edge_index.T.tolist():incoming[b].append(a)
 def bfs(seeds):
  dist=np.full(n,-1,np.int64);q=collections.deque(map(int,seeds));dist[list(q)]=0
  while q:
   u=q.popleft()
   for v in incoming[u]:
    if dist[v]<0:dist[v]=dist[u]+1;q.append(v)
  dist[dist<0]=0 # Preserve upstream unreachable-node convention.
  return torch.from_numpy(dist)
 if mask_type=='structural':return bfs(torch.nonzero(feature_mask[:,0 if pre is None else pre]).view(-1).tolist()).int()
 out=torch.zeros(feat_dim,n)
 indices=range(feat_dim) if mask_type=='uniform' else torch.as_tensor(virtual_idx).flatten().tolist()
 for j in indices:out[j]=bfs(torch.nonzero(feature_mask[:,j]).view(-1).tolist())
 return out
class FastFISF(OriginalFISF):
 compute_f_n2d=fast_distance

def impute(kind,x,edge,missing,iterations=100,fast=True):
 """CPU only; fork RNG so official seed resets cannot alter downstream training."""
 x=torch.as_tensor(x,dtype=torch.float32).cpu().clone();observed=~torch.as_tensor(missing,dtype=torch.bool).cpu().clone()
 edge=torch.as_tensor(edge,dtype=torch.long).cpu();nstate=np.random.get_state();rstate=random.getstate()
 with torch.random.fork_rng(devices=[]):
  try:
   if kind=='fp':out=FeaturePropagation(iterations).propagate(x,edge,observed)
   else:
    # Upstream wrapper resets all three RNGs; preserve its exact injection rule.
    torch.manual_seed(0);np.random.seed(0);random.seed(0)
    cls=FastFISF if fast else OriginalFISF
    with contextlib.redirect_stdout(io.StringIO()):out=cls(iterations,.9,.9,.7).propagate(x,edge,observed,'uniform')
   assert torch.isfinite(out).all(),f'nonfinite {kind} imputation'
   return out.numpy().copy()
  finally:np.random.set_state(nstate);random.setstate(rstate)
