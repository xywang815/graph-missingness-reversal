"""Cross the temporal boundary of frozen content with that of the mask branch."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from beijing import day_graph, fisf_block
from shared import ROOT, c

BOUNDARIES = ("retro", "day")
TARGETS = ("target_y2015_a-0.6", "target_y2016_a-0.6")


def make_views(folder, context, filler):
    views = {key: {} for key in BOUNDARIES}
    for key, year in zip(("train", "val", *TARGETS), (2013, 2014, 2015, 2016)):
        name = key + ".npz"
        source = folder / "views/data" / context
        sample = c.load(source / name)
        values, mask = sample["x"], sample["missing"]
        labels = sample.get("y")
        if labels is None:
            labels = c.load(source / "private" / name)["y"]
        edges = sample["edge_index"]
        retro = c.matrix(edges, np.ones(edges.shape[1], dtype="f"), len(mask))
        day, batches = day_graph(year)
        stored = c.load(folder / "runs/preprocessed" / context / filler / name)["x"]
        if filler == "fp":
            daily = c.fp(values, mask, day)
        else:
            daily = np.empty_like(values)
            for ix in batches:
                daily[ix] = fisf_block(values[ix], ~mask[ix])
        for boundary, graph, filled in (("retro", retro, stored), ("day", day, daily)):
            assert np.isfinite(filled).all()
            views[boundary][key] = dict(a=graph, filled=filled, x=values, m=mask, y=labels)
    return views


def run(seed, orientation, filler):
    context = f"air_o{orientation}_s{seed}"
    views = make_views(ROOT / "work/beijing", context, filler)
    rows = []
    for content in BOUNDARIES:
        inputs = views[content]
        base = c.fit(inputs, "content", seed)
        local = c.fit(inputs, "local", seed + 40000, base)
        for mask in BOUNDARIES:
            # Only the adjacency changes. Mask features and every base logit remain fixed.
            mask_inputs = {k: dict(v, a=views[mask][k]["a"]) for k, v in inputs.items()}
            graph = c.fit(mask_inputs, "native", seed + 40000, base)
            for key in TARGETS:
                y = inputs[key]["y"]
                g, l = c.score(y, graph[key]), c.score(y, local[key])
                rows.append(dict(seed=seed, orientation=orientation, filler=filler, target=key,
                                 content=content, mask=mask, graph_f1=g, local_f1=l,
                                 content_f1=c.score(y, base[key]), delta=100 * (g-l)))
    return pd.DataFrame(rows)


def summarize(folder):
    files = [folder / f"{o}-{f}-{s}.csv" for o in (0, 1)
             for f in ("fp", "fisf") for s in range(310, 320)]
    data = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    rng = np.random.default_rng(2602)
    ix = rng.integers(0, 10, (4000, 10))
    rows = []
    for (f, o, target), group in data.groupby(["filler", "orientation", "target"]):
        mat = group.pivot(index="seed", columns=["content", "mask"], values="delta").sort_index()
        assert mat.shape == (10, 4) and np.isfinite(mat).all().all()
        rr, rd, dr, dd = [mat[a, b].to_numpy() for a in BOUNDARIES for b in BOUNDARIES]
        effects = dict(RR=rr, RD=rd, DR=dr, DD=dd, joint=dd-rr, edge_retro=rd-rr,
                       edge_day=dd-dr, interaction=(dd-dr)-(rd-rr))
        for contrast, values in effects.items():
            lo, hi = np.quantile(values[ix].mean(1), [.025, .975])
            rows.append(dict(filler=f, orientation=o, target=target, contrast=contrast,
                             mean=values.mean(), lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(folder / "summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--orientation", type=int, choices=(0, 1))
    ap.add_argument("--filler", choices=("fp", "fisf"))
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.out)
    else:
        for o in (0, 1) if args.orientation is None else (args.orientation,):
            for f in ("fp", "fisf") if args.filler is None else (args.filler,):
                for s in range(310, 320):
                    p = args.out / f"{o}-{f}-{s}.csv"
                    if p.exists():
                        continue
                    tmp = p.with_suffix(".tmp")
                    run(s, o, f).to_csv(tmp, index=False)
                    tmp.replace(p)
                    print(p.name, flush=True)
