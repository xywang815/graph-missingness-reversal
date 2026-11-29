"""Untrained source-only, two-hop diagnostic on all three graph tasks."""
from pathlib import Path
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[3]
OUT=R/"experiments/pems_bay"

def auc(y,x):
    k=y>=0;y=y[k];rank=pd.Series(x[k]).rank().to_numpy();n1=(y==1).sum()
    return (rank[y==1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))

def compute(y,mask,e,w,row=False):
    p=mask[:,0].astype(float)*2-1
    if p[y==1].mean()<p[y==0].mean():p=-p
    n=len(y);src=np.r_[e[0],np.arange(n)];dst=np.r_[e[1],np.arange(n)]
    weights=np.r_[w,np.ones(n)];deg=np.bincount(dst,weights)
    v=weights/(deg[dst] if row else np.sqrt(deg[src]*deg[dst]))
    u=p.copy()
    for _ in range(2):u=np.bincount(dst,weights=v*u[src],minlength=n)
    return auc(y,p),auc(y,u)

def main():
    rows=[]
    for domain,root in [("Beijing",R/"work/beijing/views/data"),("METR-LA",R/"experiments/metr_la/bundle/data"),("PEMS-BAY",R/"work/pems_bay/public")]:
        for p in sorted(root.glob("*/val.npz")):
            ctx=p.parent.name
            if ctx=="complete":continue
            with np.load(p) as f:b=dict(f)
            if domain=="PEMS-BAY":
                with np.load(root/"val_graph.npz") as f:b.update(dict(f))
            e=b["edge_index"];w=b.get("edge_weight",np.ones(e.shape[1]))
            ops={"branch_native":(e,w,False)}
            if domain!="Beijing":
                s=b["sym_edge_index"];sw=b["sym_edge_weight"];ops["branch_symmetric"]=(s,sw,False)
                if domain=="PEMS-BAY":ops.update(branch_unit=(e,np.ones_like(w),False),branch_symunit=(s,np.ones_like(sw),False),branch_row=(e,w,True),branch_transpose=(e[::-1],w,False))
            for mode,(edge,weight,row) in ops.items():
                local,graph=compute(b["y"],b["missing"],edge,weight,row)
                rows.append(dict(dataset=domain,context=ctx,mode=mode,source_local_auc=local,source_graph_auc=graph,prediction=local-graph))
    pd.DataFrame(rows).to_csv(OUT/"source_structure_predictions.csv",index=False)


def compare():
    dev=pd.read_csv(R/"work/beijing/runs/results.csv");dev=dev[dev.environment.str.endswith("a-0.6")]
    wide=dev.pivot(index=["context","filler","period"],columns="mode",values="macro_f1")
    beijing=(wide["graph"]-wide["local"]).rename("actual").reset_index().assign(dataset="Beijing",mode="branch_native")
    la=pd.read_csv(R/"experiments/metr_la/analysis/paired_deltas.csv");la=la[(la.association==-.6)&la.contrast.isin(["branch_native-minus-branch_local","branch_symmetric-minus-branch_local"])].copy()
    la["mode"]=la.contrast.str.split("-minus").str[0];la=la.rename(columns={"delta":"actual"}).assign(dataset="METR-LA")
    bay=pd.read_csv(OUT/"paired.csv");bay=bay[(bay.stage=="reverse")&bay.contrast.str.endswith("_minus_local")].copy();bay["mode"]=bay.contrast.str.replace("_minus_local","",regex=False)
    bay=bay.rename(columns={"delta":"actual","month":"period"}).assign(dataset="PEMS-BAY")
    keys=["dataset","context","mode","filler","period","actual"]
    all_rows=pd.concat([frame[keys] for frame in (beijing,la,bay)],ignore_index=True)
    features=pd.read_csv(OUT/"source_structure_predictions.csv")
    cross=all_rows.merge(features,on=["context","dataset","mode"],validate="many_to_one")
    assert len(cross)==len(all_rows)==480
    cross["correct"]=cross.actual*cross.prediction>0
    cross.to_csv(OUT/"source_structure_check.csv",index=False)
    cross.groupby(["dataset","mode"]).agg(mean_source_graph_auc=("source_graph_auc","mean"),mean_source_local_auc=("source_local_auc","mean"),sign_accuracy=("correct","mean"),n_paired_comparisons=("correct","size")).to_csv(OUT/"source_structure_summary.csv")

if __name__=="__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=("source", "compare"))
    args = ap.parse_args()
    if args.step == "source":
        main()
    else:
        compare()
