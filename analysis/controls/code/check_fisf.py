"""Cross-check the batched clique computation against upstream FISF on individual dates."""
from shared import *
from beijing import fisf_block,day_graph
import ast,contextlib,io,types,typing
def hops(start,k,edge_index,num_nodes):
    seen=set(start.tolist());r,s=edge_index.numpy()
    for _ in range(k):seen.update(r[np.isin(s,list(seen))].tolist())
    return torch.tensor(sorted(seen),dtype=torch.long),
def scatter(x,i,dim_size):return torch.zeros(dim_size,dtype=x.dtype).scatter_add_(0,i,x)
def main():
    src=ROOT/'work/sources/fisf/fisf.py'
    tree=ast.parse(src.read_text());tree.body=[q for q in tree.body if isinstance(q,ast.ClassDef) and q.name=='FISF']
    env=dict(torch=torch,np=np,Tensor=torch.Tensor,Adj=torch.Tensor,OptTensor=typing.Optional[torch.Tensor],scatter_add=scatter,torch_geometric=types.SimpleNamespace(utils=types.SimpleNamespace(k_hop_subgraph=hops)))
    exec(compile(tree,str(src),'exec'),env);model=env['FISF'](100,.9,.9,.7)
    out=[];b=c.load(ROOT/'work/beijing/views/data/air_o0_s310/train.npz')
    a,batches=day_graph('2013')
    for group in batches:
        ix=group[len(group)//2];n=len(ix);x=b['x'][ix];known=~b['missing'][ix]
        edges=torch.tensor(np.array(np.where(~np.eye(n,dtype=bool))),dtype=torch.long)
        np.random.seed(0);torch.manual_seed(0)
        with contextlib.redirect_stdout(io.StringIO()):
            ref=model.propagate(torch.tensor(x),edges,torch.tensor(known),'uniform').numpy()
        got=fisf_block(x[None],known[None])[0];err=np.max(abs(ref-got));out.append(dict(stations=n,max_abs=float(err)))
        np.testing.assert_allclose(got,ref,atol=2e-5,rtol=2e-5)
    save(out,'date_fisf_check.csv')
if __name__=='__main__':main()
