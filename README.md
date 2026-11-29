# Mask propagation under missingness reversal

Experiment code for *A Controlled Test of Mask Propagation under Missingness Reversal on Urban Sensor Graphs*. Given the same imputed-content logits, how does macro-F1 change when a classifier can also use its neighbors' missingness indicators? The synthetic intervention reverses the association between the label and the position of a missing block at a fixed missing count. A separate METR-LA experiment uses the indicators observed during actual reporting gaps.

## Environment and data

The original fits used Linux, Python 3.12, PyTorch 2.5.1 with CUDA 12.4, PyTorch Geometric 2.6.1, torch-scatter 2.1.2 and NumPy 2.1.3 on a single RTX 4090. The scripts also use pandas, SciPy and h5py. Install a torch-scatter wheel matching your PyTorch and CUDA versions. The CPU sensitivity analyses used a separate PyTorch implementation. Identical numeric seed IDs can produce different initial weights and validation-selected checkpoints across implementations.

Run from the root of a fresh working copy. Start with the dependency setup. It downloads the pinned FP, FISF and GNNmim source files and licenses, verifies their SHA-256 digests, and retrieves the road graph metadata from DCRNN. Each dependency's repository and revision appear in the setup script.

```sh
python prepare_sources.py
```

Obtain the following original files. The script for each city checks its raw archive against the study checksum. All datasets, checkpoints, intermediate arrays and output tables are generated or obtained separately.

| Dataset | Source | Local path relative to the repository |
| --- | --- | --- |
| Beijing Multi-Site Air Quality | [UCI, DOI 10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G) | Place the original outer ZIP at `work/beijing-air.zip`. |
| METR-LA | [DCRNN authors' traffic data](https://github.com/liyaguang/DCRNN/tree/602afd9d767d3aa1c9b3eac51710d6aeee12c227#data-preparation) | `work/metr_la/metr-la.h5` |
| PEMS-BAY | [DCRNN authors' traffic data](https://github.com/liyaguang/DCRNN/tree/602afd9d767d3aa1c9b3eac51710d6aeee12c227#data-preparation) | Save the distributed `pems-bay.h5` as `work/pems_bay/data/bay_author.h5`. |

## Construct the data used by the models

```sh
python experiments/beijing/code/build_core.py --archive work/beijing-air.zip --out work/beijing/raw
python experiments/beijing/code/build.py --old work/beijing/raw --out work/beijing/views
python experiments/metr_la/code/build.py --raw work/metr_la/metr-la.h5 --root experiments/metr_la
python experiments/pems_bay/code/build_bay.py
```

The generators separate the held-out labels from the model-facing views. Labels determine the allocation of synthetic masks and are read again during scoring. Graph construction for the two traffic tasks retains nodes using historical observations. The Beijing retrospective graph can connect adjacent dates, and the same-day control removes these edges from both imputation and classification.

## Train and score

Run the suites sequentially on an available GPU. Beijing and METR-LA expect fresh destination directories for training. The PEMS-BAY trainer validates completed fits when resuming. CPU-side preprocessing and study-specific scoring are included in the times needed for a full rerun.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python experiments/beijing/code/run.py --bundle work/beijing/views --root work/beijing/runs
python experiments/beijing/code/score.py --bundle work/beijing/views --root work/beijing/runs

python experiments/metr_la/code/run.py --bundle experiments/metr_la/bundle --root work/metr_la/results
python experiments/metr_la/analysis/score_and_audit.py --root experiments/metr_la --results work/metr_la/results

python experiments/pems_bay/code/run_bay.py
python experiments/pems_bay/code/source_structure.py source
python experiments/pems_bay/code/evaluate.py source
python experiments/pems_bay/code/evaluate.py target
python experiments/pems_bay/code/source_structure.py compare
```

The Beijing five-seed input control in Section IV-A uses its own seed range (300–304) and the original FP graph classifier. Run it after constructing the Beijing daily records.

```sh
python experiments/beijing/code/build.py --old work/beijing/raw --out work/beijing/screen_views --screen
python experiments/beijing/code/indicator_screen.py
```

PEMS-BAY's source scoring step saves the April decisions and a digest before the target step opens the May and June labels. The portable release uses local checksums for its own training and scoring code. A fresh run produces its own audit trail.

## Paired analyses and controls

These commands read the local outputs of the preceding runs. The replay reconstructs predictions from the fitted weights. The controls compare graph direction, randomized edges, normalization, missingness mechanisms, observed reporting gaps and the graph-free StableMiss-inspired binary comparator.

```sh
export OPENBLAS_NUM_THREADS=1
replay=analysis/replay/code
control=analysis/controls/code

python "$replay/baselines.py"
python "$replay/replay.py"
python "$replay/margins.py"
python "$replay/uncertainty.py"
python "$replay/operator_fits.py"
python "$replay/ten_seeds.py"
python "$replay/rate_refits.py"
python "$replay/report.py"

python "$control/beijing.py"
python "$control/check_fisf.py"
python "$control/topology.py"
python "$control/mechanisms.py" Bay
python "$control/mechanisms.py" LA
python "$control/natural.py"
python "$control/stable.py"
python "$control/summarize.py"
python "$control/beijing_cross.py" --out work/checks/beijing
python "$control/beijing_cross.py" --out work/checks/beijing --summarize
python "$control/matched_initialization.py" --out work/checks/initialization
python "$control/matched_initialization.py" --out work/checks/initialization --summarize
python "$control/mechanism_bands.py" --input analysis/controls/mechanisms --out work/checks/mechanism_bands.csv
python analysis/audits/audit_topology.py
python analysis/audits/audit_initialization.py
```

| Quantity | Output produced by the scripts |
| --- | --- |
| Beijing retrospective versus same-day, eight paired estimates | `analysis/controls/beijing_paired.csv` |
| PEMS-BAY source-selected primary effects | `experiments/pems_bay/primary.csv` |
| Seven mechanisms × five rates on each road graph | `analysis/controls/mechanism_intervals.csv` |
| Training graph versus common road inference graph | `analysis/controls/topology_summary.csv` |
| Naturally incomplete histories, paired intervals and outcome availability | `analysis/controls/natural_intervals.csv` and `natural_strata.csv` |
| Degree distributions, normalization and initialization | CSVs generated in `analysis/audits/` |

The crossed Beijing run varies the boundary of the content pipeline independently of the mask graph. In `work/checks/beijing/summary.csv`, RR, RD, DR and DD index the content boundary first, then the mask boundary (R for retrospective, D for same-day). The edge contrasts keep the content logits and local comparator fixed. The interaction is (DD − DR) − (RD − RR).

The implementation check uses FP, orientation 0, and five archived CUDA fits that can also be regenerated with the training commands above. It verifies the initial parameter digest and the fitted checkpoint, replays the stored GPU weights on CPU and refits the CPU branches from the matching initial tensors. The default and matched CPU refits use the same random stream for dropout and the incoming/incoming normalization from the topology comparison. The output `work/checks/initialization/seeds.csv` reports paired two-month means by seed. The graph randomizer is the `comparisons` function in `analysis/replay/code/replay.py`, and `analysis/controls/code/topology.py` fits the resulting graphs.

The mechanism grid reports pointwise seed/date-block intervals and an approximate simultaneous band for the family of 70 cells. Within each city the 35 cells reuse the same 4,000 draws. The city-specific critical value is the 97.5th percentile of the maximum absolute centered deviation divided by the cell's bootstrap standard deviation. The two-city Bonferroni allocation targets 95% family coverage. The grid is exploratory. The natural-outage analysis can score only histories with an observable outcome.
