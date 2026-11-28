from shared import *
from resample import intervals
from report import level

def readset(pattern,expected):
    paths=sorted(OUT.glob(pattern));assert len(paths)==expected,(pattern,len(paths))
    return pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)

def mech():
    rr=[]
    for city,lo,hi in [('Bay',500,505),('LA',400,410)]:
        z=[[c.load(OUT/f'mechanisms/{city}-{seed}-{m}.npz') for seed in range(lo,hi)] for m in ('may','june')]
        for key in z[0][0]:
            if key=='realized':continue
            name,rate=key.rsplit('_',1)
            mid,rep=intervals([np.stack([s[key] for s in month]) for month in z]);delta=100*(mid[2]-mid[1])
            vals=100*(rep[:,2]-rep[:,1]);ci=np.quantile(vals,[.025,.975])
            rr.append(dict(city=city,mechanism=name,rate=float(rate),delta=delta,lo=ci[0],hi=ci[1],content=mid[0],local=mid[1],native=mid[2]))
    save(rr,'mechanism_intervals.csv')
    orig=pd.concat([pd.read_csv(p) for p in (c.RECORD/'replays').glob('masks*.csv')]).groupby(['mechanism','rate']).delta.mean()
    val=pd.DataFrame(rr).query("city=='Bay'").set_index(['mechanism','rate']).delta
    np.testing.assert_allclose(val.loc[orig.index],orig,atol=.003)

def baseline():
    raw=pd.concat([pd.read_csv(p) for p in (c.RECORD/'baselines').glob('*.csv')]).query("task!='Natural-LA'").copy()
    raw['a']=[level(row) for row in raw.itertuples()]
    summary=raw.groupby(['task','a','model','seed']).f1.mean().groupby(level=[0,1,2]).agg(['mean','std']).reset_index()
    assert len(summary)==91;summary.to_csv(OUT/'baseline_sd.csv',index=False)
    b=readset('stable/*.csv',15);b['a']=[level(row) for row in b.itertuples()]
    b.groupby(['task','a','model','seed']).f1.mean().groupby(level=[0,1,2]).agg(['mean','std']).to_csv(OUT/'stable_summary.csv')
def topo():
    t=readset('topology/*.csv',5)
    assert len(t)==5*28*2
    t.groupby(['graph','draw'])[['delta','common_delta','margin','damage','relative_W0','relative_W1']].mean().groupby('graph').agg(['mean','std']).to_csv(OUT/'topology_summary.csv')
def beijing():
    t=readset('beijing/*.csv',80);assert len(t)==800
    rng=np.random.default_rng(2602);indices=rng.integers(0,10,(4000,10));rows=[]
    strong=t[t['view'].str.endswith('a-0.6')]
    for (f,o,k),q in strong.groupby(['filler','orientation','view']):
        paired=q.pivot(index='seed',columns='graph',values='delta').sort_index()
        assert paired.shape==(10,2)
        diff=(paired.date-paired.retrospective).to_numpy()
        lo,hi=np.quantile(diff[indices].mean(1),[.025,.975])
        rows.append(dict(filler=f,orientation=o,view=k,date=paired.date.mean(),retrospective=paired.retrospective.mean(),difference=diff.mean(),seed_lo=lo,seed_hi=hi))
    save(rows,'beijing_paired.csv')
    t.groupby(['graph','filler','orientation','view']).delta.agg(['mean','std','min','max']).to_csv(OUT/'beijing_summary.csv')
if __name__=='__main__':
    for task in sys.argv[1:] or ['mech','baseline','topo','beijing']:globals()[task]()
