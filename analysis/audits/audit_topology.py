"""Regenerate the original random draws and summarize paired CPU scores."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'analysis/replay/code'))
from common import BAY,load,matrix
from replay import comparisons
def degree_record(name,draw,g):
    incoming=np.diff(g.indptr);outgoing=g.getnnz(0)
    return dict(graph=name,draw=draw,arcs=g.nnz,mean=incoming.mean(),
                in_sd=incoming.std(),out_sd=outgoing.std(),in_min=incoming.min(),in_max=incoming.max(),
                out_min=outgoing.min(),out_max=outgoing.max(),r=np.corrcoef(incoming,outgoing)[0,1])
def main():
    graph=load(BAY/'public/train_graph.npz')
    a=matrix(graph['edge_index'],graph['edge_weight'],19175)[:325,:325].tocsr()
    rows=[]
    for draw in range(8):
        draws=dict(comparisons(a,12000+draw))
        weights=a.copy();weights.data=np.random.default_rng(19000+draw).permutation(a.data)
        for name,g in [('native',a),('weight-shuffle',weights),('swap',draws['degree-swapped']),('random',draws['random'])]:
            assert not g.diagonal().any() and g.nnz==a.nnz and g.has_canonical_format
            np.testing.assert_array_equal(np.sort(a.data),np.sort(g.data))
            if name!='random':
                np.testing.assert_array_equal(a.getnnz(0),g.getnnz(0))
                np.testing.assert_array_equal(a.getnnz(1),g.getnnz(1))
            rows.append(degree_record(name,draw,g))
    df=pd.DataFrame(rows);df.to_csv(out/'degree_draws.csv',index=False)
    print(df.groupby('graph')[['arcs','mean','in_sd','out_sd','r']].mean().round(4))
    old=root/'analysis/controls/topology'
    series=pd.concat([pd.read_csv(p) for p in sorted(old.glob('*.csv'))])
    norm=series[series.graph.isin(('in-in','out-in','receiver','sender'))]
    assert (norm.groupby(['graph','seed']).size()==2).all()
    scores=norm.groupby(['graph','seed']).delta.mean().groupby('graph').agg(['mean','std','count'])
    assert (scores['count']==5).all()
    scores.to_csv(out/'normalization.csv');print(scores.round(3))
    print('Random graph matched and common inference')
    print(series.groupby(['graph','draw'])[['delta','common_delta']].mean().groupby('graph').agg(['mean','std']).round(2))
if __name__=='__main__':main()
