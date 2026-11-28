"""Retrain under each block width, keeping the source association aligned."""
from common import *
def main():
    raw=bayfiles();directory=OUT/'rate_refits';directory.mkdir(exist_ok=True)
    for s in range(700,705):
        rows=[]
        for rate in (.1,.2,.3,.5,.7):
            views={}
            for period,(x,y,a) in raw.items():
                idx={'train':0,'val':1,'may':3,'june':4}[period]
                rng=np.random.default_rng(90000+s+1000*idx);n,d=x.shape
                length=np.full(n,int(np.floor(rate*d)))
                length[rng.permutation(n)[:round(n*(rate*d-length[0]))]]+=1
                bit=baymask(y,.6 if idx<3 else -.6,s+1000*idx)[:,-1]
                col=np.arange(d)[None,:]
                m=np.where(bit[:,None],col>=d-length[:,None],col<length[:,None])
                if not idx:mu,sd=observed_scale(x,m)
                views[period]=view((x-mu)/sd,m,y,a)
            base=fit(views,'content',s)
            for mode in ('local','native'):
                pred=fit(views,mode,s+40000,base)
                for month in ('may','june'):rows.append((s,rate,month,mode,score(views[month]['y'],pred[month])))
        pd.DataFrame(rows,columns=['seed','rate','month','mode','f1']).to_csv(directory/f'{s}.csv',index=False)
        print(s,flush=True)
if __name__=='__main__':main()
