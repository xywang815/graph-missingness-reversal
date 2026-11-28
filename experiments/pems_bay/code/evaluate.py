"""Score historical diagnostics first and persist decisions, then unlock target scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
PACK=ROOT/"work/pems_bay"
RUN=PACK/"fit"
OUT=ROOT/"experiments/pems_bay"
MODES=["content","content_local","concat_zero","concat_true","branch_local","branch_native","branch_transpose","branch_unit","branch_symmetric","branch_symunit","branch_row"]
BRANCHES=MODES[5:]
STAGES=("stable","mild","reverse")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False))

def from_confusion(cm):
    tn,fp,fn,tp=np.moveaxis(cm,-1,0)
    return (tn/np.maximum(2*tn+fp+fn,1)+tp/np.maximum(2*tp+fp+fn,1))

def metric(scores,y):
    valid=y>=0;pred=scores[valid].argmax(1);lab=y[valid]
    cm=np.bincount(2*lab+pred,minlength=4); f1=from_confusion(cm)
    alt=np.mean([2*np.sum((lab==c)&(pred==c))/max(1,np.sum(lab==c)+np.sum(pred==c)) for c in (0,1)])
    assert abs(f1-alt)<1e-12
    return float(f1),float(np.mean(lab==pred))

def verify():
    jobs=json.loads((RUN/"frozen_predictions.json").read_text()); done=json.loads((RUN/"finished.json").read_text())
    assert len(jobs)==done["fits"]==230 and sha(RUN/"frozen_predictions.json")==done["jobs"]
    assert done["protocol"]==sha(Path(__file__)) and sha(OUT/"code/run_bay.py")==json.loads((RUN/"preflight.json").read_text())["code"]
    upstream=json.loads((RUN/"preflight.json").read_text())["imports"]
    for name,h in upstream.items():assert sha(ROOT/"experiments/metr_la/code"/name)==h
    for path,h in json.loads((OUT/"input_hashes.json").read_text()).items():assert sha(PACK/path)==h
    records={};additive=pred_checks=0
    for j in jobs:
        folder=RUN/"runs"/j["run"];r=json.loads((folder/"run.json").read_text())
        assert sha(folder/"predictions.npz")==r["predictions_sha256"]==j["sha"]
        assert sha(folder/"best.pt")==r["checkpoint_sha256"] and sha(folder/"logits.npz")==r["logits_sha256"]
        public="complete" if j["filler"]=="complete" else j["context"]
        with np.load(PACK/"public"/public/"val.npz") as z: y=z["y"]
        with np.load(folder/"predictions.npz") as prob,np.load(folder/"logits.npz") as raw:
            assert abs(metric(prob["val"],y)[0]-r["source_f1"])<1e-10
            for view in prob.files:
                logits=raw[view].astype("float64");ex=np.exp(logits-logits.max(1,keepdims=True))
                assert np.allclose(prob[view],ex/ex.sum(1,keepdims=True),rtol=1e-6,atol=2e-7);pred_checks+=1
        records[j["run"]]=r
        if j["mode"].startswith("branch"):
            content=folder.with_name(j["context"]+"__"+j["filler"]+"__content")
            assert r["content_gradient_updates"]==0 and r["content_logits_sha256"]==sha(content/"logits.npz") and r["content_checkpoint_sha256"]==sha(content/"best.pt")
            with np.load(content/"logits.npz") as base,np.load(folder/"branch_logits.npz") as branch,np.load(folder/"logits.npz") as raw:
                for k in branch.files:assert np.array_equal(base[k]+branch[k],raw[k]);additive+=1
    d=pd.DataFrame(jobs)
    for (_,filler),g in d.groupby(["context","filler"]):
        groups=[MODES[:2]] if filler=="complete" else [MODES[:2],MODES[2:4],MODES[4:]]
        for group in groups:
            rr=[records[row.run] for row in g.itertuples() if row.mode in group]
            assert len(rr)==len(group) and len({(m["parameters"],m["initial_state_sha256"]) for m in rr})==1
    cache_rows=[]
    for p in sorted((RUN/"cache").rglob("*.npz")):
        ctx,filler,filename=p.relative_to(RUN/"cache").parts
        with np.load(p) as fill,np.load(PACK/"public"/ctx/filename) as observed:
            x=fill["x"];o=~observed["missing"];changes=np.count_nonzero(x[o]!=observed["x"][o]);assert x.shape==o.shape and np.isfinite(x).all() and changes<=(8 if filler=="fisf" else 0)
            cache_rows.append(dict(context=ctx,filler=filler,view=p.stem,observed_changes=changes))
    assert len(cache_rows)==220 and additive==1400
    pd.DataFrame(cache_rows).to_csv(OUT/"cache_audit.csv",index=False)
    write("result_audit.json",dict(fits=len(jobs),cache_views=len(cache_rows),additive=additive,softmax=pred_checks,source_f1_recomputed=230,verified_actual_initialization=True))
    return d

def scores(jobs,months):
    labels={};rows=[];days={}
    for month in months:
        with np.load(PACK/"labels"/(month+".npz")) as z:
            labels[month]=z["y"];days[month]=np.unique(z["day"],return_inverse=True)[1]
    daily={}
    def score_views(j,pred):
        complete=j["filler"]=="complete"
        for month in months:
            for stage in (["complete"] if complete else STAGES):
                k=month if complete else month+"_"+stage;v=pred[k];y=labels[month]
                f,acc=metric(v,y);rows.append(dict(**j,month=month,stage=stage,f1=f,accuracy=acc))
                if stage=="reverse" and j["mode"] in ("branch_local","branch_native","concat_zero","concat_true"):
                    keep=y>=0;cells=2*y[keep]+v.argmax(1)[keep];idx=days[month][keep]*4+cells
                    daily[j["context"],j["filler"],j["mode"],month]=np.bincount(idx,minlength=(days[month].max()+1)*4).reshape(-1,4)
    for j in jobs.to_dict("records"):
        with np.load(RUN/"runs"/j["run"]/"predictions.npz") as pred:score_views({k:j[k] for k in ("context","seed","filler","mode")},pred)
    for p in sorted((RUN/"persistence").glob("*.npz")):
        ctx,f=p.stem.split("__");s=-1 if ctx=="complete" else int(ctx.split("_s")[1])
        scale=json.loads((PACK/"public"/ctx/"scale.json").read_text());boundary=np.float32((np.float32(scale["threshold"])-np.float32(scale["mean"][-1]))/np.float32(scale["std"][-1]))
        with np.load(p) as pred:
            for k in pred.files:
                if not any(k.startswith(m) for m in months):continue
                path=(PACK/"public/complete" if f=="complete" else RUN/"cache"/ctx/f)/(k+".npz")
                with np.load(path) as z:assert np.array_equal(z["x"][:,-1]<boundary,pred[k].argmax(1))
            score_views(dict(context=ctx,filler=f,seed=s,mode="persistence"),pred)
    d=pd.DataFrame(rows);d["orientation"]=d.context.str.extract(r"^o(\d)")[0].fillna(-1).astype(int)
    return d,daily

def source():
    jobs=verify()
    d,_=scores(jobs,["april"]);d.to_csv(OUT/"april_scores.csv",index=False)
    dec=[];choices=[]
    for (ctx,f),g in d[d.filler!="complete"].groupby(["context","filler"]):
        matrix=g.pivot(index="mode",columns="stage",values="f1").loc[MODES]
        choices.append(dict(context=ctx,filler=f,stress=matrix.min(axis=1).idxmax(),stable=matrix.stable.idxmax()))
        for m in BRANCHES:
            delta=matrix.loc[m]-matrix.loc["branch_local"]
            dec.append(dict(context=ctx,filler=f,mode=m,stable=float(delta.stable),mild=float(delta.mild),reverse=float(delta.reverse)))
    write("source_decisions.json",dict(direction=dec,choices=choices,jobs_sha=sha(RUN/"frozen_predictions.json")))
    write("source_freeze.json",dict(decision_hash=sha(OUT/"source_decisions.json"),scorer_hash=sha(Path(__file__))))

def boot_interval(daily,f,o,month,first,second):
    cms=np.stack([[daily[f"o{o}_s{s}",f,mode,month] for s in range(500,505)] for mode in (first,second)])
    days=cms.shape[2];rng=np.random.default_rng(47051);starts=rng.integers(days,size=(1000,(days+4)//5))
    day_ix=((starts[:,:,None]+np.arange(5))%days).reshape(1000,-1)[:,:days]
    weights=np.array([np.bincount(ix,minlength=days) for ix in day_ix])
    f1=from_confusion(np.einsum("bd,msdk->bmsk",weights,cms));values=(f1[:,0]-f1[:,1]).mean(1)
    return tuple(np.quantile(values,[.025,.975]))

def target():
    frozen=json.loads((OUT/"source_freeze.json").read_text());assert sha(Path(__file__))==frozen["scorer_hash"] and sha(OUT/"source_decisions.json")==frozen["decision_hash"]
    dec=json.loads((OUT/"source_decisions.json").read_text());jobs=pd.DataFrame(json.loads((RUN/"frozen_predictions.json").read_text()));assert dec["jobs_sha"]==sha(RUN/"frozen_predictions.json")
    d,daily=scores(jobs,["may","june"]);d.to_csv(OUT/"target_scores.csv",index=False)
    assert len(d)==220*6+10*2+20*6+2
    p=d[d.filler!="complete"].pivot(index=["context","seed","orientation","filler","month","stage"],columns="mode",values="f1")
    contrasts={m+"_minus_local":p[m]-p.branch_local for m in BRANCHES}
    contrasts.update(concat=p.concat_true-p.concat_zero,topology_weighted=p.branch_symmetric-p.branch_native,topology_unit=p.branch_symunit-p.branch_unit,weight_native=p.branch_native-p.branch_unit,weight_symmetric=p.branch_symmetric-p.branch_symunit,transpose=p.branch_transpose-p.branch_native,row=p.branch_row-p.branch_native)
    delta=pd.DataFrame(contrasts).reset_index().melt(id_vars=p.index.names,var_name="contrast",value_name="delta")
    delta.to_csv(OUT/"paired.csv",index=False)
    cells=delta.groupby(["filler","orientation","month","stage","contrast"]).delta.agg(mean="mean",sd="std",positive=lambda a:sum(a>0),negative=lambda a:sum(a<0)).reset_index()
    cells.to_csv(OUT/"cells.csv",index=False)
    primary=cells[(cells.stage=="reverse")&cells.contrast.isin(["concat","branch_native_minus_local"])].copy()
    for idx,k in primary.iterrows():
        pair=("concat_true","concat_zero") if k.contrast=="concat" else ("branch_native","branch_local")
        lo,hi=boot_interval(daily,k.filler,k.orientation,k.month,*pair);primary.loc[idx,["ci_low","ci_high"]]=[lo,hi]
    primary["passes"]=np.where(primary.contrast=="concat",(primary["mean"]<=-.03)&(primary.negative>=4),(primary["mean"]>=.03)&(primary.positive>=4));primary.to_csv(OUT/"primary.csv",index=False)
    decisions=pd.DataFrame(dec["direction"]);directions=[];selection=[]
    for (ctx,f,month),g in d[(d.filler!="complete")].groupby(["context","filler","month"]):
        mat=g.pivot(index="mode",columns="stage",values="f1")
        for r in decisions[(decisions.context==ctx)&(decisions.filler==f)].itertuples():
            actual=mat.loc[r.mode,"reverse"]-mat.loc["branch_local","reverse"]
            modes=dict(mild=r.mild,stable=r.stable,opposite=-r.stable,matched_reverse=r.reverse,always_positive=1.,always_negative=-1.)
            for rule,v in modes.items():directions.append(dict(context=ctx,filler=f,month=month,mode=r.mode,rule=rule,predicted=v,actual=actual,correct=bool(v*actual>0)))
        choice=next(x for x in dec["choices"] if x["context"]==ctx and x["filler"]==f)
        for rule,m in [("stress",choice["stress"]),("stable",choice["stable"]),("fixed_native","content"),("fixed_local","content_local"),("persistence","persistence")]:
            selection.append(dict(context=ctx,filler=f,month=month,rule=rule,mode=m,worst=mat.loc[m].min(),stable=mat.loc[m,"stable"],reverse=mat.loc[m,"reverse"]))
    h=pd.DataFrame(directions);h.to_csv(OUT/"diagnostic.csv",index=False);pd.DataFrame(selection).to_csv(OUT/"selection.csv",index=False)
    rates=h.groupby(["month","rule"]).correct.mean().unstack();passed=bool(((rates.mild>=.70)&(rates.mild-rates[["always_positive","always_negative"]].max(axis=1)>=.10-1e-12)).all())
    write("decision.json",dict(primary=primary.groupby(["contrast","filler"]).passes.sum().astype(int).unstack().to_dict(),direction_rates=rates.T.to_dict(),direction_gate=passed,scored_model_rows=1340,scored_reference_rows=122))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("step",choices=["source","target"]);step=parser.parse_args().step
    {"source":source,"target":target}[step]()
