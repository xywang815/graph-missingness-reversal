"""Pointwise and family-wide bands for the exploratory two-city mechanism grid."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from resample import intervals
from shared import c


def city_bands(folder, city, seeds):
    months = [[c.load(folder / f"{city}-{s}-{month}.npz") for s in seeds]
              for month in ("may", "june")]
    effects, draws, keys = [], [], []
    for key in sorted(months[0][0]):
        if key == "realized":
            continue
        # intervals() starts the same RNG for each cell; draws with the same
        # row index therefore resample the very same seed IDs and dates.
        arrays = [np.stack([run[key] for run in month]) for month in months]
        point, replicates = intervals(arrays, nboot=4000)
        effects.append(100 * (point[2] - point[1]))
        draws.append(100 * (replicates[:, 2] - replicates[:, 1]))
        keys.append(key.rsplit("_", 1))
    assert len(keys) == 35
    effect = np.asarray(effects)
    draws = np.stack(draws, axis=1)
    sd = draws.std(axis=0, ddof=1)
    assert (sd > 0).all() and np.isfinite(draws).all()
    maximum = np.max(np.abs((draws - effect) / sd), axis=1)
    critical = np.quantile(maximum, .975)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return pd.DataFrame(dict(city=city, mechanism=[k for k, _ in keys],
                             rate=[float(r) for _, r in keys], delta=effect, lo=lo, hi=hi,
                             bootstrap_sd=sd, critical=critical,
                             simultaneous_lo=effect-critical*sd, simultaneous_hi=effect+critical*sd))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = pd.concat([city_bands(args.input, "Bay", range(500, 505)),
                      city_bands(args.input, "LA", range(400, 410))])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    for city, g in data.groupby("city"):
        print(city, g.critical.iloc[0], "critical value,",
              ((g.simultaneous_lo > 0) | (g.simultaneous_hi < 0)).sum(), "bands exclude zero")
