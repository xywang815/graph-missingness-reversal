"""Binary StableMiss-inspired comparator sensitivity; fixed source validation."""
from shared import *
from baselines import archived,stablemiss
from report import level

def main():
    for task in ('LA','Beijing','Bay'):
        for i in range(5):
            dest=f'stable/{task}-{i}.csv'
            if (OUT/dest).exists():continue
            v=archived(task,i);rows=[]
            for name,loss,rw in [('weighted-square','square',True),('uniform-BCE','bce',False),('weighted-BCE','bce',True)]:
                p=stablemiss(v,820+i,loss,rw)
                for k,q in v.items():
                    if k in ('train','val'):continue
                    rows.append(dict(task=task,seed=820+i,view=k,model=name,f1=c.score(q['y'],p[k])))
            df=pd.DataFrame(rows);original=pd.read_csv(c.RECORD/f'baselines/{task}-{i}.csv').query("model=='stablemiss'").set_index('view')
            check=df.query("model=='weighted-BCE'").set_index('view')
            np.testing.assert_allclose(check.loc[original.index,'f1'],original.f1,atol=1e-8)
            save(rows,dest);print(task,i,flush=True)
if __name__=='__main__':main()
