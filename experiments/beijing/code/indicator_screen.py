"""Replay the original FP input-control cell from Beijing, year 2015, orientation 0."""
import csv
import fcntl
import hashlib
from pathlib import Path

import numpy as np

from p2_core import GRID, f1, fit, prepare, read

WORK = Path(__file__).resolve().parents[3] / "work"
VIEWS = WORK / "beijing/screen_views/data"
OUT = WORK / "beijing/indicator_screen"
TARGET = "target_y2015_a-0.6"


def input_channels(sample, context, view_name):
    mask = sample["missing"].astype(np.float32)
    key = context + "|" + view_name.split("_a")[0]
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    permuted = mask[np.random.default_rng(seed).permutation(len(mask))]
    return {"zero": np.zeros_like(mask), "true": mask, "shuffle": permuted}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for seed in range(300, 305):
        context = f"air_o0_s{seed}"
        data = VIEWS / context
        filled, _ = prepare(data, "fp", OUT / "cache" / context)
        packs = {mode: {} for mode in ("zero", "true", "shuffle")}
        for view_name in ("train", "val", TARGET):
            sample = read(data / f"{view_name}.npz")
            for mode, flags in input_channels(sample, context, view_name).items():
                values = np.concatenate((filled[view_name]["x"], flags), axis=1)
                packs[mode][view_name] = {**filled[view_name], "x": values}
        for mode, pack in packs.items():
            fit(pack, OUT / context / mode, "fp_graph_" + mode, GRID[2], seed)

    rows = []
    for seed in range(300, 305):
        context = f"air_o0_s{seed}"
        target = read(VIEWS / context / "private" / f"{TARGET}.npz")["y"]
        for mode in ("zero", "true", "shuffle"):
            predicted = read(OUT / context / mode / "predictions.npz")[TARGET]
            rows.append({"seed":seed, "indicator": mode, "macro_f1":f1(predicted, target)})
    with (OUT / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("seed", "indicator", "macro_f1"))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with (WORK / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
