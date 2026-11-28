"""Target availability, subgroup scores and paired contrasts on observed LA outages."""
from shared import *
from baselines import observed
from resample import counts,intervals
def main():
    v=observed();models=['content','local','native'];pred={}
    for i in range(5):
        base=c.fit(v,'content',820+i)
        result={mode:c.fit(v,mode,820+i,base) if mode!='content' else base for mode in models}
        old=pd.read_csv(c.RECORD/f'baselines/Natural-LA-{i}.csv').query("subset=='incomplete'")
        for k in ('may','june'):
            m=v[k]['m'].any(1);y=v[k]['y']
            pred[i,k]=np.stack([result[mode][k].argmax(1) for mode in models])
            for j,mode in enumerate(models):
                reported=old.query('view==@k and model==@mode').f1.iloc[0]
                np.testing.assert_allclose(c.score(y[m],pred[i,k][j,m]),reported,atol=1e-7)
    stats=[];strata=[];ids=c.load(ROOT/'work/metr_la/audited_arrays.npz')['sensor_ids']
    for k in ('may','june'):
        q=v[k];y=q['y'];m=q['m'];gap=m.sum(1);incomplete=gap>0
        sensor=np.arange(len(y))%207;day=np.arange(len(y))//207;nd=day.max()+1
        arr=np.stack([np.stack([counts(y,p,day,nd,incomplete) for p in pred[i,k]],1) for i in range(5)])
        mid,reps=intervals([arr])
        for j,l in [(2,1),(2,0),(1,0)]:
            diff=100*(reps[:,j]-reps[:,l]);assert np.isfinite(diff).all()
            lo,hi=np.quantile(diff,[.025,.975]);stats.append(dict(month=k,comparison=models[j]+'-'+models[l],delta=100*(mid[j]-mid[l]),lo=lo,hi=hi))
        groups={'all':incomplete,'gap1-3':(gap>=1)&(gap<=3),'gap4-8':(gap>=4)&(gap<=8),'gap9-12':gap>=9,
                'first-only':m[:,:6].any(1)&~m[:,6:].any(1),'last-only':~m[:,:6].any(1)&m[:,6:].any(1),
                'both-halves':m[:,:6].any(1)&m[:,6:].any(1)}
        groups.update({f'sensor-{j}':sensor==j for j in np.unique(sensor[incomplete])})
        for key,g in groups.items():
            s=g&incomplete;obs=s&(y>=0)
            row=dict(month=k,stratum=key,total=s.sum(),visible=obs.sum(),unavailable=(s&~obs).sum(),positive=(y[obs]==1).sum(),sensors=len(set(sensor[obs])))
            row['sensor_id']=str(ids[int(key[7:])]) if key.startswith('sensor-') else ''
            for j,mode in enumerate(models):row[mode]=np.mean([c.score(y[obs],pred[i,k][j,obs]) for i in range(5)]) if len(set(y[obs]))==2 else np.nan
            strata.append(row)
    save(stats,'natural_intervals.csv');save(strata,'natural_strata.csv')
if __name__=='__main__':main()
