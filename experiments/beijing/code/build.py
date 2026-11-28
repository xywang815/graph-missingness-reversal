"""Fresh masks on unchanged, audited P2 daily graphs; labels excluded from learner targets."""
import argparse,json
from pathlib import Path
import numpy as np
from build_core import mask,normalize_fit,view
from build_core import sha,savejson as dump

def read(path):
 with np.load(path, allow_pickle=False) as data:
  return dict(data)

def main(old,out,screen=False):
 seeds=range(300,305) if screen else range(310,320)
 orientations=[0] if screen else [0,1]
 old,out=Path(old),Path(out);out.mkdir(parents=True,exist_ok=False);(out/'data').mkdir()
 raw={y:read(old/'private_raw'/f'period{y}.npz') for y in [2013,2014,2015,2016]}
 dump(out/'provenance.json',{'p2_dataset_audit_sha256':sha(old/'dataset_audit.json'),
  'raw_sha256':{f'period{y}.npz':sha(old/'private_raw'/f'period{y}.npz') for y in raw},
  'new_seeds':list(seeds),'limits':'same records, new missingness/model seeds only'})
 contexts=[]
 for orientation in orientations:
  for seed in seeds:
   ctx=f'air_o{orientation}_s{seed}';d=out/'data'/ctx;d.mkdir();(d/'private').mkdir();audit={}
   m,audit['train']=mask(raw[2013]['y'],.6,seed+201300,orientation)
   mu,sd=normalize_fit(raw[2013]['x'],m);view(d/'train.npz',raw[2013],m,mu,sd,True)
   m,audit['val']=mask(raw[2014]['y'],.6,seed+201400,orientation);view(d/'val.npz',raw[2014],m,mu,sd,True)
   for year in [2015,2016]:
    for a in [.6,.3,0.,-.3,-.6]:
     env=f'target_y{year}_a{a:+.1f}';m,audit[env]=mask(raw[year]['y'],a,seed+year*100,orientation)
     view(d/(env+'.npz'),raw[year],m,mu,sd,False);np.savez_compressed(d/'private'/(env+'.npz'),y=raw[year]['y'])
   dump(d/'audit.json',{'masks':audit,'mean':mu.tolist(),'std':sd.tolist(),'fit_split':'observed train only'})
   contexts.append({'context':ctx,'orientation':orientation,'seed':seed})
 dump(out/'contexts.json',contexts)
 print(json.dumps({'contexts':len(contexts),'public_views':12*len(contexts),'new_mask_seeds':list(seeds)}))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--old',required=True);p.add_argument('--out',required=True);p.add_argument('--screen',action='store_true');a=p.parse_args();main(a.old,a.out,a.screen)
