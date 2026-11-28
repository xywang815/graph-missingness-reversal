from common import *
from itertools import product

def daily(y,z,day,n):
    return np.bincount(4*day+2*y+z.argmax(1),minlength=n*4).reshape(n,4)

def main():
    decisions=json.loads((ROOT/'experiments/pems_bay/source_decisions.json').read_text())['choices']
    intervals=[]; errors=[]
    for month in ('may','june'):
        lab=load(BAY/f'labels/{month}.npz');_,days=np.unique(lab['day'],return_inverse=True);n=days.max()+1;y=lab['y']
        assert (y>=0).all()
        rng=np.random.default_rng(261126)
        B=4000
        starts=rng.integers(n,size=(B,(n+4)//5))
        ix=((starts[:,:,None]+np.arange(5))%n).reshape(B,-1)[:,:n]
        blocks=np.array([np.bincount(i,minlength=n) for i in ix])
        ids=rng.integers(5,size=(B,5))
        obs=[]; draws=[]
        def summarize(label,f,o,array,b):
            point=array.mean(); sampled=np.take_along_axis(b,ids,axis=1).mean(1)
            lo,hi=np.quantile(sampled,[.025,.975])
            signs=np.array(list(product([-1,1],repeat=5)))
            p=(np.abs((signs*array).mean(1))>=abs(point)-1e-12).mean()
            intervals.append((month,label,f,o,100*point,100*array.std(ddof=1),100*lo,100*hi,p))
        truth,_,_=bayfiles()[month]
        for f in ('fp','fisf'):
            for o in (0,1):
                cell={};boot={}
                for s in range(500,505):
                    ctx=f'o{o}_s{s}';dec=next(q for q in decisions if q['context']==ctx and q['filler']==f)
                    keys={'native':'branch_native','local':'branch_local','joint':'concat_true','zero':'concat_zero','selected':dec['stress'],'fixed':'content_local'}
                    metrics={};bs={}
                    for name,mode in keys.items():
                        cms=[]
                        with np.load(ARCH/f'{ctx}__{f}__{mode}'/'predictions.npz') as probs:
                            for stage in STAGES:
                                cms.append(daily(y,probs[f'{month}_{stage}'],days,n))
                        metrics[name]=np.array([f1cm(c.sum(0)) for c in cms])
                        bs[name]=np.stack([f1cm(blocks@c) for c in cms],1)
                    for key,names in [('native-local',('native','local')),('true-zero',('joint','zero')),('selected-fixed',('selected','fixed'))]:
                        first,second=names
                        one=(metrics[first].min()-metrics[second].min()) if key=='selected-fixed' else metrics[first][-1]-metrics[second][-1]
                        bb=(bs[first].min(1)-bs[second].min(1)) if key=='selected-fixed' else bs[first][:,-1]-bs[second][:,-1]
                        cell.setdefault(key,[]).append(one);boot.setdefault(key,[]).append(bb)
                    sc=json.loads((BAY/'public'/ctx/'scale.json').read_text())
                    for stage in STAGES:
                        k=month+'_'+stage
                        m=load(BAY/'public'/ctx/(k+'.npz'))['missing']
                        xf=load(BAY/'fit/cache'/ctx/f/(k+'.npz'))['x']*np.array(sc['std'])+np.array(sc['mean'])
                        err=(xf-truth)[m]
                        errors.append((month,stage,f,o,s,len(err),abs(err).mean(),np.sqrt(np.mean(err**2))))
                for key in cell:
                    v=np.asarray(cell[key]);b=np.stack(boot[key],1)
                    summarize(key,f,o,v,b)
                    if key=='selected-fixed':obs.append(v);draws.append(b)
        summarize('selected-fixed','all','both',np.mean(obs,0),np.mean(draws,0))
    pd.DataFrame(intervals,columns=['month','contrast','filler','orientation','mean_pp','seed_sd_pp','lo','hi','paired_signflip_p']).to_csv(OUT/'crossed_intervals.csv',index=False)
    pd.DataFrame(errors,columns=['month','stage','filler','orientation','seed','n','mae','rmse']).to_csv(OUT/'reconstruction.csv',index=False)
if __name__=='__main__':main()
