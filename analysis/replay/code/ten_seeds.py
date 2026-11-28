from common import *
raw=bayfiles()
directory=OUT/'independent';directory.mkdir(exist_ok=True)
for s in range(700,710):
    dest=directory/f'seed{s}.csv'
    if dest.exists():continue
    views={}; rows=[]
    for period,(x,y,a) in raw.items():
        idx={'train':0,'val':1,'may':3,'june':4}[period]
        for env,strength in (STAGES.items() if idx>=3 else [('stable',.6)]):
            mask=baymask(y,strength,s+1000*idx)
            if period=='train':mu,sd=observed_scale(x,mask)
            k=period if idx<3 else period+'_'+env
            views[k]=view((x-mu)/sd,mask,y,a)
    base=fit(views,'content',s)
    for mode in ('content','local','native'):
        pred=base if mode=='content' else fit(views,mode,40000+s,base)
        for k in views:
            if '_' in k: rows.append((s,mode,k,score(views[k]['y'],pred[k])))
    pd.DataFrame(rows,columns=['seed','model','view','macro_f1']).to_csv(dest,index=False)
    print(s,flush=True)
