"""Use the archived P5 training loop, initialization, FP and FISF. Only public views are read."""
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE=Path(__file__).resolve().parents[3]
ROOT=BASE/"work/pems_bay/fit"
P5=BASE/"experiments/metr_la/code"
sys.path.insert(0,str(P5))
import core
import official
from run import persistence

MODES=("content","content_local","concat_zero","concat_true","branch_local","branch_native",
       "branch_transpose","branch_unit","branch_symmetric","branch_symunit","branch_row")
BASE_GRAPH=core.graph
BASE_FISF=official.FastFISF

class CSRImputer(BASE_FISF):
    """Only the representation of sparse matrices changes; iterations and masks stay identical."""
    def compute_edge_weight_c(self,*args):
        return super().compute_edge_weight_c(*args).coalesce().to_sparse_csr()

    def compute_edge_weight_from_pc(self,*args):
        return super().compute_edge_weight_from_pc(*args).coalesce().to_sparse_csr()

def operator(b,mode):
    if mode=="branch_transpose":
        return b["edge_index"][::-1].copy(),b["edge_weight"]
    if mode in ("branch_unit","branch_symunit"):
        prefix="sym_" if mode=="branch_symunit" else ""
        return b[prefix+"edge_index"],np.ones_like(b[prefix+"edge_weight"])
    if mode=="branch_row":
        # Include self loops before incoming row normalization. GCNConv preserves these
        # because incoming sums are one (up to floating point error).
        edges=b["edge_index"];weights=b["edge_weight"];ids=np.arange(len(b["x"]))
        edges=np.hstack((edges,np.stack((ids,ids))));weights=np.r_[weights,np.ones(len(ids),"float32")]
        degree=np.bincount(edges[1],weights=weights,minlength=len(ids))
        return edges,(weights/degree[edges[1]]).astype("float32")
    return BASE_GRAPH(b,mode)

def load(folder,graphs):
    pack={}
    for path in sorted(folder.glob("*.npz")):
        view=path.stem;data=core.read(path)
        assert set(data)==({"x","missing","y"} if view in ("train","val") else {"x","missing"})
        pack[view]={**graphs[view.split("_")[0]],**data}
    return pack

def smoke(pack):
    from torch_geometric.nn.conv.gcn_conv import gcn_norm
    b=pack["val"];n=325
    assert (b["edge_index"][0]//325==b["edge_index"][1]//325).all()
    mini={k:v[:n] for k,v in b.items() if k in ("x","missing")}
    for prefix in ("","sym_"):
        e=b[prefix+"edge_index"];keep=e[0]<n
        mini[prefix+"edge_index"]=e[:,keep];mini[prefix+"edge_weight"]=b[prefix+"edge_weight"][keep]
    e,w=operator(mini,"branch_row")
    _,normalized=gcn_norm(torch.from_numpy(e),torch.from_numpy(w),num_nodes=n)
    assert np.allclose(w,normalized.numpy(),atol=2e-7) and np.allclose(np.bincount(e[1],weights=w),1,atol=1e-6)
    assert np.array_equal(operator(mini,"branch_transpose")[0],mini["edge_index"][::-1])
    args=("fisf",mini["x"],mini["sym_edge_index"],mini["missing"])
    reference=official.impute(*args);official.FastFISF=CSRImputer
    result=official.impute(*args);err=float(np.max(abs(result-reference)))
    if not np.allclose(reference,result,atol=1e-5,rtol=1e-5):official.FastFISF=BASE_FISF
    return {"one_day_100step_fisf_max_difference":err,"csr_used":official.FastFISF is CSRImputer,"row_normalization_checked":True}

def main():
    torch.set_num_threads(4);core.check_gpu();official.verify_sources();core.graph=operator
    public=ROOT.parent/"public";out=ROOT/"runs";out.mkdir(parents=True,exist_ok=True)
    hashes=json.loads((BASE/"experiments/pems_bay/input_hashes.json").read_text())
    for p in public.rglob("*"):
        if p.is_file():assert core.sha(p)==hashes[str(p.relative_to(ROOT.parent))]
    protocol_digest=core.sha(BASE/"experiments/pems_bay/code/evaluate.py")
    graph_files=sorted(public.glob("*_graph.npz"))
    graphs={p.stem.split("_")[0]:core.read(p) for p in graph_files}
    start=time.time()
    tests=smoke(load(public/"o0_s500",graphs))
    core.dump(ROOT/"preflight.json",dict(tests=tests,code=core.sha(__file__),imports={p.name:core.sha(p) for p in [P5/"official.py",P5/"core.py",P5/"run.py"]},started=start,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    jobs=[]
    for folder in [*sorted(public.glob("o*_s*")),public/"complete"]:
        data=load(folder,graphs);scale=json.loads((folder/"scale.json").read_text());complete=folder.name=="complete"
        for filler in (["complete"] if complete else ["fp","fisf"]):
            if complete:pack=data
            else:
                cache=ROOT/"cache"/folder.name/filler;cache.mkdir(parents=True,exist_ok=True);pack={}
                for view,b in data.items():
                    dest=cache/(view+".npz")
                    if not dest.exists():
                        filled=official.impute(filler,b["x"],b["sym_edge_index"],b["missing"])
                        tmp=dest.with_suffix(".tmp.npz");np.savez_compressed(tmp,x=filled);os.replace(tmp,dest)
                    filled=core.read(dest)["x"];assert np.isfinite(filled).all()
                    pack[view]={**b,"x":filled}
            persistence(pack,scale,scale["threshold"],ROOT/"persistence"/(folder.name+"__"+filler+".npz"))
            for seed in (range(500,505) if complete else [int(folder.name.split("_s")[1])]):
                ctx=f"complete_s{seed}" if complete else folder.name
                base=None;content=None
                for mode in (MODES[:2] if complete else MODES):
                    directory=out/f"{ctx}__{filler}__{mode}";is_branch=mode.startswith("branch_")
                    if not (directory/"run.json").exists():
                        if directory.exists():
                            directory.rename(directory.with_name(directory.name+".interrupted."+str(time.time_ns())))
                        core.fit(pack,directory,mode,seed+40000 if is_branch else seed,base if is_branch else None,content if is_branch else None)
                    record=json.loads((directory/"run.json").read_text())
                    assert record["predictions_sha256"]==core.sha(directory/"predictions.npz") and record["checkpoint_sha256"]==core.sha(directory/"best.pt")
                    if mode=="content":content=directory;base=core.read(content/"logits.npz")
                    jobs.append(dict(context=ctx,filler=filler,mode=mode,seed=seed,run=directory.name,sha=record["predictions_sha256"],source_f1=record["source_f1"]))
                    print(len(jobs),directory.name,flush=True)
    assert len(jobs)==230 and len({j["run"] for j in jobs})==230
    core.dump(ROOT/"frozen_predictions.json",jobs)
    core.dump(ROOT/"finished.json",dict(seconds=time.time()-start,fits=len(jobs),target_labels_available=False,protocol=protocol_digest,jobs=core.sha(ROOT/"frozen_predictions.json")))
if __name__=="__main__":
    with open(BASE/"work/training.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
