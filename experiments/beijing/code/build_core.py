"""UCI501 raw CSV -> reproducible daily relation graphs and masked learner bundles."""
import argparse,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES=['PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']
A=[0,2,5,7];B=[1,3,4,6]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savejson(p,v):Path(p).write_text(json.dumps(v,indent=2))
def edges(station,day):
 pairs=set();byday={};keys={}
 for i,(s,d) in enumerate(zip(station,day)):
  byday.setdefault(int(d),[]).append(i);keys[(str(s),int(d))]=i
 for group in byday.values():
  for a in group:
   for b in group:
    if a<b:pairs.add((a,b))
 for (s,d),i in keys.items():
  if (s,d+1) in keys:pairs.add(tuple(sorted((i,keys[(s,d+1)]))))
 e=np.array(sorted(pairs),dtype=np.int64).T
 return np.concatenate([e,e[::-1]],axis=1)
def mask(y,a,seed,orientation):
 n=len(y);one=np.flatnonzero(y==1);zero=np.flatnonzero(y==0);m=n//2
 k1=int(np.floor(len(one)*(m/n+a*len(zero)/n)+.5));k0=m-k1
 if not (0<=k1<=len(one) and 0<=k0<=len(zero)):raise ValueError('unattainable association')
 rng=np.random.default_rng(seed);z=np.zeros(n,bool);z[rng.permutation(one)[:k1]]=1;z[rng.permutation(zero)[:k0]]=1
 missing=np.zeros((n,10),bool);aa,bb=(A,B) if orientation==0 else (B,A)
 missing[np.ix_(np.flatnonzero(z),aa)]=True;missing[np.ix_(np.flatnonzero(~z),bb)]=True
 assert np.all(missing.sum(1)==4)
 return missing,{'requested_a':a,'actual_a':float(z[y==1].mean()-z[y==0].mean()),'pattern_one_count':int(z.sum()),'missing_rate':float(missing.mean()),'column_missing':missing.mean(0).tolist()}
def normalize_fit(x,m):
 obs=np.where(m,np.nan,x);mu=np.nanmean(obs,axis=0);sd=np.nanstd(obs,axis=0)
 assert np.isfinite(mu).all() and np.isfinite(sd).all();sd=np.where(sd<1e-8,1,sd)
 return mu,sd
def view(path,g,m,mu,sd,labelled):
 x=np.where(m,0,(g['x']-mu)/sd).astype(np.float32)
 d={'x':x,'missing':m,'edge_index':g['edge_index']}
 if labelled:d['y']=g['y']
 np.savez_compressed(path,**d)

def main(archive,out):
 if sha(archive) != 'b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4':
  raise ValueError('Unexpected UCI archive checksum')
 out=Path(out);out.mkdir(exist_ok=False,parents=True);(out/'private_raw').mkdir()
 frames=[];raw_files=[]
 with zipfile.ZipFile(archive) as outer:
  with zipfile.ZipFile(io.BytesIO(outer.read('PRSA2017_Data_20130301-20170228.zip'))) as z:
   for name in sorted(z.namelist()):
    if name.endswith('.csv'):
     b=z.read(name);frame=pd.read_csv(io.BytesIO(b));frames.append(frame)
     raw_files.append({'file':name,'rows':len(frame),'sha256':hashlib.sha256(b).hexdigest()})
 df=pd.concat(frames,ignore_index=True);assert len(frames)==12 and len(df)==420768
 assert not df.duplicated(['station','year','month','day','hour']).any()
 df['date']=pd.to_datetime(df[['year','month','day']]);cols=['PM2.5']+FEATURES
 groups=df.groupby(['date','station'])[cols];means=groups.mean();counts=groups.count();keep=(counts>=18).all(axis=1)
 daily=means[keep].reset_index().sort_values(['date','station']).reset_index(drop=True)
 daily['period']=daily.date.dt.year-(daily.date.dt.month<3)
 threshold=float(daily.loc[daily.period==2013,'PM2.5'].median());daily.to_csv(out/'private_raw/daily_records.csv',index=False)
 counts.to_csv(out/'private_raw/hourly_valid_counts.csv')
 graphs={};stats={}
 for year in [2013,2014,2015,2016]:
  s=daily[daily.period==year];day=(s.date.to_numpy().astype('datetime64[D]').astype(np.int64));station=s.station.to_numpy(dtype=str)
  x=s[FEATURES].to_numpy();y=(s['PM2.5'].to_numpy()>threshold).astype(np.int64);e=edges(station,day)
  assert np.isfinite(x).all();graphs[year]={'x':x,'y':y,'edge_index':e,'station':station,'day':day}
  np.savez_compressed(out/'private_raw'/f'period{year}.npz',**graphs[year])
  stats[year]={'nodes':len(y),'directed_edges':e.shape[1],'class_counts':np.bincount(y).tolist(),
   'date_min':str(s.date.min().date()),'date_max':str(s.date.max().date()),
   'same_label_edge_fraction':float((y[e[0]]==y[e[1]]).mean()),
   'feature_min':x.min(0).tolist(),'feature_max':x.max(0).tolist()}
 audit={'raw_files':raw_files,'archive_sha256':sha(archive),'raw_rows':len(df),'days_before_filter':len(means),
  'days_after_filter':len(daily),'days_removed':int((~keep).sum()),'raw_missing_fraction':df[cols].isna().mean().to_dict(),
  'feature_names':FEATURES,'target':'daily mean PM2.5 > source training median','target_threshold':threshold,
  'graph_rule':'same day all sites; same site consecutive calendar days; no cross-period edges',
  'periods':stats,'source_only_normalization':'actual observed source-training entries, separately per mask realization'}
 savejson(out/'dataset_audit.json',audit)

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--archive',required=True)
 parser.add_argument('--out',required=True)
 args=parser.parse_args()
 main(args.archive,args.out)
