"""A date-local Beijing comparator using exactly the original assignment and labels."""
from common import *
from baselines import archived
rows=[]
for i in range(5):
    v=archived('Beijing',i)
    for k,q in v.items():
        yr='2013' if k=='train' else '2014' if k=='val' else k.split('_')[1][1:]
        raw=load(ROOT/f'work/beijing/raw/private_raw/period{yr}.npz')
        assert np.array_equal(q['y'],raw['y'])
        day=raw['day'];g=q['a'].tocoo(); keep=day[g.row]==day[g.col]
        mat=sp.csr_matrix((g.data[keep],(g.row[keep],g.col[keep])),shape=g.shape)
        q['a']=mat;q['filled']=fp(q['x'],q['m'],mat)
    base=fit(v,'content',820+i)
    for kind in ('local','native'):
        pred=fit(v,kind,820+i,base)
        for k,q in v.items():
            if 'target' in k:rows.append((820+i,k,kind,score(q['y'],pred[k])))
pd.DataFrame(rows,columns=['seed','view','mode','f1']).to_csv(OUT/'beijing_same_day.csv',index=False)
