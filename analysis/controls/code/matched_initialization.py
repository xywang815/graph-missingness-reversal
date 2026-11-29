"""Compare original PyG/CUDA fits with CPU refits from the same named parameters."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from shared import c
from baselines import archived
from topology import operators

MODES = ("local", "native")
MONTHS = ("may", "june")


def pyg_start(seed, dimensions):
    # PyG 2.6.1 initializes its Linear on construction and resets it in GCNConv.
    generator = torch.Generator().manual_seed(seed)
    tensors = []
    digest = hashlib.sha256()
    named = {}
    for layer, (nin, nout) in enumerate(zip(dimensions, dimensions[1:])):
        limit = math.sqrt(6 / (nin + nout))
        weights = torch.empty(nout, nin)
        for _ in range(2):
            weights.uniform_(-limit, limit, generator=generator)
        bias = torch.zeros(nout)
        named[f"convs.{layer}.lin.weight"] = weights
        named[f"convs.{layer}.bias"] = bias
        tensors.extend((weights, bias))
    for name, tensor in sorted(named.items()):
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    return tensors, digest.hexdigest()


def run(seed):
    context = f"o0_s{seed}"
    all_views = archived("Bay", seed - 500)
    views = {k: all_views[k] for k in ("train", "val", "may_reverse", "june_reverse")}
    name, operator = next(operators(views["train"]["a"][:325, :325]))
    assert name == "in-in"
    for sample in views.values():
        ndays, remainder = divmod(len(sample["y"]), 325)
        assert remainder == 0
        sample["propagation"] = sp.block_diag([operator] * ndays, format="csr")
    base = c.load(c.ARCH / f"{context}__fp__content/logits.npz")
    tensors, digest = pyg_start(40000 + seed, (12, 128, 2))
    rows = []
    for mode in MODES:
        folder = c.ARCH / f"{context}__fp__branch_{mode}"
        gpu = json.loads((folder / "run.json").read_text())
        assert gpu["initial_state_sha256"] == digest and gpu["seed"] == seed + 40000
        assert hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest() == gpu["checkpoint_sha256"]
        assert hashlib.sha256((folder / "logits.npz").read_bytes()).hexdigest() == gpu["logits_sha256"]
        gpu_scores = c.load(folder / "logits.npz")
        weights = c.weights(context, "branch_" + mode)
        traces = {"gpu": gpu, "cpu_default": {}, "cpu_matched": {}}
        results = {"gpu": gpu_scores}
        for label, start in (("cpu_default", None), ("cpu_matched", tensors)):
            results[label] = c.fit(views, mode, seed + 40000, base, initial=start, trace=traces[label])
        for month in MONTHS:
            key = month + "_reverse"
            sample = views[key]
            prop = c.normalize(sample["a"]) if mode == "native" else None
            replay = base[key] + c.forward(sample["m"].astype("f"), prop, weights)
            difference = np.max(np.abs(replay - gpu_scores[key]))
            flips = np.count_nonzero(replay.argmax(1) != gpu_scores[key].argmax(1))
            np.testing.assert_allclose(replay, gpu_scores[key], atol=.0003, rtol=.0002)
            for series, pred in results.items():
                rows.append(dict(seed=seed, mode=mode, month=month, series=series,
                                 f1=c.score(sample["y"], pred[key]), best_epoch=traces[series]["best_epoch"],
                                 gpu_initial_sha256=digest, replay_max_abs=difference, replay_flips=flips,
                                 replay_n=len(replay)))
    return pd.DataFrame(rows)


def summarize(folder):
    data = pd.concat([pd.read_csv(folder / f"{s}.csv") for s in range(500, 505)])
    mat = data.pivot(index=["series", "seed", "month"], columns="mode", values="f1")
    diffs = (100 * (mat.native - mat.local)).rename("delta")
    diffs.to_csv(folder / "paired.csv")
    by_seed = diffs.groupby(level=["series","seed"]).mean().unstack("series")
    by_seed["gpu_minus_matched"] = by_seed.gpu - by_seed.cpu_matched
    by_seed["matched_minus_default"] = by_seed.cpu_matched - by_seed.cpu_default
    by_seed.to_csv(folder / "seeds.csv")
    print(by_seed.agg(["mean","std"]).round(4))
    replay = data.query("series=='gpu'")
    print("Fixed-weight replay:", replay.replay_max_abs.max(), "maximum absolute logit error;",
          replay.replay_flips.sum(), "changed predictions among", replay.replay_n.sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", choices=range(500, 505), default=range(500, 505))
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.summarize:
        summarize(args.out)
    else:
        for s in args.seeds:
            dest = args.out / f"{s}.csv"
            if not dest.exists():
                temp = dest.with_suffix(".tmp")
                run(s).to_csv(temp, index=False)
                temp.replace(dest)
                print(s, flush=True)
