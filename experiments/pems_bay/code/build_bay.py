"""Construct model-facing views and keep target labels in a separate local directory."""
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
P5 = ROOT / "experiments/metr_la"
sys.path.insert(0, str(P5 / "code"))
from build import mask_for, edges

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))

def read_graph(raw, ids):
    source = ROOT / "work/sources/dcrnn/scripts/gen_adj_mx.py"
    tree = ast.parse(source.read_text())
    func, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_adjacency_matrix"]
    namespace = {"np": np}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(source), "exec"), namespace)
    dist = pd.read_csv(raw / "distances_bay_2017.csv", header=None, names=["from","to","distance"], dtype={"from":str,"to":str})
    reconstructed = namespace[func.name](dist, ids, .1)[2]
    # Parse just the ASCII protocol-0 ID and float32 byte literals. No pickle execution.
    archive = (raw / "adj_mx_bay.pkl").read_bytes()
    listed = re.findall(rb"S'(\d{6})'\n", archive)
    assert [s.decode() for s in listed] == ids
    literal, = [s for s in archive.split(b'\n') if len(s)>100000]
    pos = literal.index(b"S'")
    value = ast.literal_eval((b'b'+literal[pos+1:]).decode("ascii"))
    published = np.frombuffer(value,dtype="<f4").reshape(len(ids), len(ids)).copy()
    assert np.isfinite(published).all() and np.all(np.diag(published)==1)
    locations = pd.read_csv(raw/"graph_sensor_locations_bay.csv",header=None)
    assert set(locations[0].astype(str)) == set(ids)
    diff = {"csv_vs_release_max_abs":float(abs(reconstructed-published).max()),
            "csv_vs_release_differing_entries":int(np.count_nonzero(reconstructed!=published)),
            "weights_allclose_1e-6":bool(np.allclose(reconstructed,published,atol=1e-6,rtol=0))}
    np.fill_diagonal(published,0)
    diff.update(native_edges=int(np.count_nonzero(published)), symmetric_edges=int(np.count_nonzero(np.maximum(published,published.T))))
    return published, diff

def main():
    raw=ROOT/"work/pems_bay/data"; base=ROOT/"work/pems_bay"; public=base/"public"; private=base/"labels"
    if hashlib.sha256((raw/"bay_author.h5").read_bytes()).hexdigest() != "65d69fb0a2323dba9867179eb7af47c8b814186bc459ff0a4937d21614153c8f":
        raise ValueError("Unexpected PEMS-BAY HDF5 checksum")
    public.mkdir(exist_ok=True); private.mkdir(exist_ok=True)
    with h5py.File(raw/"bay_author.h5") as f:
        g=f["speed"]; times=pd.DatetimeIndex(g["axis1"][:]); speed=g["block0_values"][:]
        ids=list(map(str,g["axis0"][:])); assert np.array_equal(g["axis0"][:],g["block0_items"][:])
    assert speed.shape==(len(times),325) and np.isfinite(speed).all() and speed.min()>=0 and times.is_monotonic_increasing and times.is_unique
    adj, audit_graph=read_graph(raw,ids)
    periods={"train":[1,2],"val":[3],"april":[4],"may":[5],"june":[6]}; packs={}; classes={}; metadata={}
    for name,months in periods.items():
        ix=np.flatnonzero(times.month.isin(months)&(times.hour==16)&(times.minute==55))
        xx=[]; ff=[]; dates=[]; sensors=[]; offset=0; ee=[]; ww=[]; se=[]; sw=[]
        for t in ix:
            assert np.all(np.diff(times[t-11:t+13].asi8)==300_000_000_000) and times[t-11].date()==times[t+12].date()
            x=speed[t-11:t+1].T; keep=np.all(x>0,axis=1); local=np.flatnonzero(keep)
            a=adj[np.ix_(local,local)]; e,w=edges(a); es,ws=edges(np.maximum(a,a.T))
            ee.append(offset+e); se.append(offset+es); ww.append(w); sw.append(ws)
            xx.append(x[keep]); ff.append(speed[t+12,keep]); dates.extend([times[t].dayofyear]*len(local)); sensors.extend(local); offset+=len(local)
        x=np.concatenate(xx).astype("float32"); future=np.concatenate(ff)
        if name=="train": threshold=float(np.median(future[future>0]))
        y=np.where(future>0,future<threshold,-1).astype("int64"); classes[name]=y
        days=np.array(dates); sensor=np.array(sensors)
        structure=dict(edge_index=np.concatenate(ee,1),edge_weight=np.concatenate(ww),sym_edge_index=np.concatenate(se,1),sym_edge_weight=np.concatenate(sw))
        for prefix in ["","sym_"]:
            i,j=structure[prefix+"edge_index"]; assert np.all(days[i]==days[j]) and not np.any(i==j)
        np.savez_compressed(public/(name+"_graph.npz"),**structure)
        np.savez_compressed(private/(name+".npz"),y=y,day=days,sensor=sensor)
        packs[name]=x; metadata[name]=dict(calendar_days=len(ix),retained=len(x),candidate=len(ix)*325,
            unknown=int(sum(y<0)),counts=np.bincount(y[y>=0],minlength=2).tolist(),native_edges=len(structure["edge_weight"]))
    mask_audit=[]
    for seed in range(500,505):
        for o in (0,1):
            ctx=public/f"o{o}_s{seed}";ctx.mkdir(exist_ok=True)
            for idx,(name,x) in enumerate(packs.items()):
                levels=[("stable",.6)] if name in ("train","val") else [("stable",.6),("mild",-.3),("reverse",-.6)]
                counts=None
                for level,a in levels:
                    m,info=mask_for(classes[name],a,seed+idx*1000,o)
                    assert abs(info["realized_a"]-a)<.002
                    if counts is None: counts=m.sum(0)
                    assert np.array_equal(counts,m.sum(0))
                    if name=="train":
                        mean=np.array([x[~m[:,j],j].mean() for j in range(12)]);std=np.array([x[~m[:,j],j].std() for j in range(12)])
                        assert np.all(std>0)
                        write_json(ctx/"scale.json",dict(mean=mean.tolist(),std=std.tolist(),threshold=threshold))
                    view=name if len(levels)==1 else name+"_"+level
                    d=dict(x=np.where(m,0,(x-mean)/std).astype("float32"),missing=m)
                    if name in ("train","val"):d["y"]=classes[name]
                    np.savez_compressed(ctx/(view+".npz"),**d)
                    mask_audit.append(dict(context=ctx.name,view=view,**info))
    ctx=public/"complete";ctx.mkdir(exist_ok=True);mean=packs["train"].mean(0);std=packs["train"].std(0)
    write_json(ctx/"scale.json",dict(mean=mean.tolist(),std=std.tolist(),threshold=threshold))
    for name,x in packs.items():
        d=dict(x=(x-mean)/std,missing=np.zeros_like(x,dtype=bool))
        if name in ("train","val"):d["y"]=classes[name]
        np.savez_compressed(ctx/(name+".npz"),**d)
    report=ROOT/"experiments/pems_bay"
    write_json(report/"input_audit.json",dict(raw_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.glob("*") if p.name in ("bay_author.h5","adj_mx_bay.pkl","distances_bay_2017.csv","graph_sensor_locations_bay.csv")},shape=list(speed.shape),first=str(times.min()),last=str(times.max()),zeros=int((speed==0).sum()),missing_five_minute_intervals=int(np.sum(np.diff(times.asi8)//300_000_000_000-1)),threshold=threshold,graph=audit_graph,periods=metadata))
    write_json(report/"mask_audit.json",mask_audit)
    write_json(report/"input_hashes.json",{str(p.relative_to(base)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in (public,private) for p in sorted(folder.rglob("*")) if p.is_file()})
    print("completed",metadata,audit_graph,threshold)
if __name__=="__main__": main()
