"""Build the preregistered METR-LA task. Only this generator and score.py read target y."""
import argparse, ast, hashlib, json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).parent.mkdir(parents=True,exist_ok=True); Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def edges(a):
    i,j=np.nonzero(a); return np.asarray([i,j],dtype=np.int64), a[i,j].astype(np.float32)
def mask_for(y,a,seed,orientation):
    rng=np.random.default_rng(seed); n=len(y); known=y>=0; nk=int(known.sum()); n1=int((y==1).sum()); n0=int((y==0).sum())
    mk=nk//2; k1=int(np.rint(n1*(mk/nk+a*n0/nk))); k0=mk-k1
    assert 0<=k0<=n0 and 0<=k1<=n1, (n0,n1,k0,k1,a)
    p=np.zeros(n,bool)
    for label,k in [(0,k0),(1,k1),(-1,n//2-mk)]:
        ix=rng.permutation(np.flatnonzero(y==label)); assert 0<=k<=len(ix); p[ix[:k]]=True
    missing=np.zeros((n,12),bool)
    for bit in [False,True]: missing[np.ix_(p==bit,np.arange(6)+(6 if int(bit)^orientation else 0))]=True
    assert np.all(missing.sum(1)==6) and p.sum()==n//2
    return missing, {'requested_a':a,'realized_a':float(p[y==1].mean()-p[y==0].mean()),'pattern_one_count':int(p.sum()),'known_pattern_one_count':int(p[known].sum()),'column_missing_counts':missing.sum(0).tolist()}

def main(raw,root):
    root=Path(root); protocol=json.loads((root/'protocol.json').read_text()); source=Path(__file__).resolve().parents[3]/'work/sources/dcrnn'; out=root/'bundle'; out.mkdir(exist_ok=False)
    assert sha(raw)==protocol['raw_sha256']
    manifest=json.loads((source/'manifest.json').read_text())
    for k,v in manifest['files'].items(): assert sha(source/k)==v['sha256']
    with h5py.File(raw,'r') as f:
        speed=f['df/block0_values'][:]; timestamps=pd.DatetimeIndex(f['df/axis1'][:]); ids=[s.decode() for s in f['df/axis0'][:]]
        assert ids==[s.decode() for s in f['df/block0_items'][:]]
    assert speed.shape==(34272,207) and np.isfinite(speed).all() and speed.min()==0
    assert ids==(source/'data/sensor_graph/graph_sensor_ids.txt').read_text().strip().split(',')
    path=source/'scripts/gen_adj_mx.py'; tree=ast.parse(path.read_text()); ns={'np':np}
    node=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_adjacency_matrix']; assert len(node)==1
    exec(compile(ast.Module(body=node,type_ignores=[]),str(path),'exec'),ns)
    _,_,adj=ns['get_adjacency_matrix'](pd.read_csv(source/'data/sensor_graph/distances_la_2012.csv',dtype={'from':str,'to':str}),ids,.1)
    audit_dir=Path(__file__).resolve().parents[3]/'work/metr_la'
    audit_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(audit_dir/'audited_arrays.npz',adjacency=adj,sensor_ids=np.asarray(ids))
    assert not np.array_equal(adj,adj.T); np.fill_diagonal(adj,0)
    packs={}; audit={}; day_rows=[]
    for name,month in protocol['periods'].items():
        anchors=np.flatnonzero((timestamps.strftime('%Y-%m')==month)&(timestamps.hour==16)&(timestamps.minute==55))
        allx=[]; future=[]; sensor=[]; days=[]; ei=[]; ew=[]; si=[]; sw=[]; offset=0; retention=np.zeros(207,int)
        for t in anchors:
            assert timestamps[t-11].month==timestamps[t].month==timestamps[t+12].month
            x=speed[t+np.arange(-11,1)].T; keep=np.all(x>0,axis=1); ix=np.flatnonzero(keep)
            # CRITICAL: no future speed enters node/edge retention.
            a=adj[np.ix_(ix,ix)]; e,w=edges(a); s,v=edges(np.maximum(a,a.T)); ei.append(e+offset); ew.append(w); si.append(s+offset); sw.append(v)
            allx.append(x[ix]); future.append(speed[t+12,ix]); sensor.extend(ix.tolist()); days.extend([str(timestamps[t].date())]*len(ix)); offset+=len(ix); retention+=keep
            day_rows.append({'period':name,'date':str(timestamps[t].date()),'retained':len(ix),'excluded_history':207-len(ix),'unknown_future':int((speed[t+12,ix]==0).sum())})
        packs[name]={'raw_x':np.concatenate(allx).astype(np.float32),'future':np.concatenate(future),'sensor':np.asarray(sensor,np.int64),'day':np.asarray(days),
            'edge_index':np.concatenate(ei,1),'edge_weight':np.concatenate(ew),'sym_edge_index':np.concatenate(si,1),'sym_edge_weight':np.concatenate(sw)}
        audit[name]={'days':len(anchors),'eligible_sensor_days':len(anchors)*207,'retained_nodes':offset,'excluded_history':len(anchors)*207-offset,'retention_fraction':offset/(len(anchors)*207),'per_sensor_retained_days':dict(zip(ids,retention.tolist()))}
    train_future=packs['train']['future']; threshold=float(np.median(train_future[train_future>0]))
    private=out/'private'; private.mkdir(); public=out/'data'; public.mkdir()
    for name,b in packs.items():
        y=np.where(b['future']>0,(b['future']<threshold).astype(np.int64),-1); b['y']=y
        a,bidx=b['edge_index']; known_edge=(y[a]>=0)&(y[bidx]>=0)
        audit[name].update({'unknown_labels':int((y<0).sum()),'class_counts':[int((y==k).sum()) for k in [0,1]],'native_edges':len(a),'sym_edges':b['sym_edge_index'].shape[1],
            'known_edge_homophily_descriptive':float((y[a[known_edge]]==y[bidx[known_edge]]).mean()),'all_nodes_have_complete_history':bool((b['raw_x']>0).all())})
        if name.startswith('target'): np.savez_compressed(private/f'{name}.npz',y=y,future=b['future'],sensor=b['sensor'],day=b['day'])
    mask_audit=[]; normalizations={}; contexts=[]
    def write_view(folder,name,b,missing,mean,std):
        payload={k:b[k] for k in ['edge_index','edge_weight','sym_edge_index','sym_edge_weight','sensor','day']}
        z=(b['raw_x']-mean)/std; payload.update(x=np.where(missing,0,z).astype(np.float32),missing=missing)
        if not name.startswith('target'): payload['y']=b['y']
        assert not name.startswith('target') or 'y' not in payload
        np.savez_compressed(folder/f'{name}.npz',**payload)
    for orientation in protocol['orientations']:
        for seed in protocol['seeds']:
            context=f'o{orientation}_s{seed}'; contexts.append({'context':context,'orientation':orientation,'seed':seed}); folder=public/context; folder.mkdir()
            masks={}
            for idx,(name,b) in enumerate(packs.items()):
                alist=protocol['target_a'] if name.startswith('target') else [protocol['source_a']]
                for j,a in enumerate(alist):
                    view=f'{name}_a{j}' if name.startswith('target') else name
                    m,meta=mask_for(b['y'],a,seed+idx*1000,orientation); masks[view]=m; mask_audit.append({'context':context,'view':view,**meta})
            x=packs['train']['raw_x']; observed=~masks['train']; mean=np.array([x[observed[:,j],j].mean() for j in range(12)],np.float32); std=np.array([x[observed[:,j],j].std() for j in range(12)],np.float32)
            assert (std>1e-8).all(); normalizations[context]={'mean':mean.tolist(),'std':std.tolist(),'source_observed_counts':observed.sum(0).tolist()}
            for view,m in masks.items():
                name=view.rsplit('_a',1)[0] if view.startswith('target') else view
                write_view(folder,view,packs[name],m,mean,std)
    complete=public/'complete'; complete.mkdir(); x=packs['train']['raw_x']; mean=x.mean(0); std=x.std(0)
    normalizations['complete']={'mean':mean.tolist(),'std':std.tolist(),'source_observed_counts':[len(x)]*12}
    for name,b in packs.items(): write_view(complete,name,b,np.zeros_like(b['raw_x'],bool),mean,std)
    dump(out/'contexts.json',contexts); dump(out/'normalizations.json',normalizations); dump(out/'task.json',{'threshold':threshold,'threshold_scope':'valid future speed of retained March training nodes only','target_a':protocol['target_a']})
    dump(root/'evidence/task_data_audit.json',{'protocol_sha256':sha(root/'protocol.json'),'raw_sha256':sha(raw),'source_threshold':threshold,'periods':audit,'daily':day_rows,'mask_views':mask_audit,
        'limitations':['Original benchmark preprocessing and unit metadata incomplete; no physical congestion threshold claimed.','Zero denotes invalid under pinned official evaluation convention.','Complete historical windows induce selection; invalid futures retain graph nodes but have label -1.','Twelve lags are correlated readings of one quantity; synthetic masks do not establish natural reversal.']})
    dump(out/'manifest.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps({'threshold':threshold,'periods':{k:{q:v for q,v in b.items() if q!='per_sensor_retained_days'} for k,b in audit.items()},'contexts':len(contexts),'public_views':len(list(public.rglob('*.npz')))},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--raw',required=True); p.add_argument('--root',required=True); a=p.parse_args(); main(a.raw,a.root)
