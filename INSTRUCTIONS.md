# Instructions

These steps rebuild the study from the datasets to the statistics. Each step can also start from the files this repository ships.

## 1. Environment

Python 3.12 or newer is required. Training needs a CUDA GPU with PyTorch 2.6 or newer.

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[train,analysis,test]"
```

The statistics and the figures need only the `analysis` extra. Tests that need a dataset or a GPU skip when those are missing.

```
python -m pytest -q tests
```

## 2. Data

Set `GEOCV_DATA` to the directory that will hold the datasets. The variable keeps its original name because the dataset configs record it, and the run ids depend on those configs. The download script fetches each dataset and verifies its checksums.

```
export GEOCV_DATA=$HOME/data/cle
tools/download_data.sh                       # HLS Burn Scars and FLAIR-2, the core datasets
tools/download_data.sh cloudsen12 spacenet2 kuro_siwo
tools/download_data.sh chesapeake enviroatlas dfc2020 openearthmap cloudsen12_real kuro_siwo_real
```

Some sources need a free account or a manual download. For those the script prints the source, the license and the exact command, and it exits with code 2. After a download, `tools/download_data.sh --manifest` rewrites `configs/manifest.json` with the checksums of the local copy.

The fixed training subsets and the tile lists of the clean subset are in `configs/datasets/` and `configs/datasets/subsets/`. They are read as they are and do not need to be regenerated.

## 3. Label Corruption

Each error type is calibrated so that the corrupted training and validation labels reach a target label mIoU against the clean labels. The targets are 0.85 at level L1 and 0.70 at level L2, with a tolerance of 0.01. The knob is found by bisection on realization 1, and realizations 1 to 8 are then generated with that knob.

The calibration records of every dataset, type and level are in `configs/noise/calibration_<dataset>.json`. The corrupted masks are not shipped because of their size. They are regenerated deterministically from the records.

```
python -m cle.noise.calibrate --help
python -m cle.noise.calibrate --dataset burn_scars --masks-dir <directory of clean .npy masks> \
    --types all --levels L1,L2 --realisations 1-8 --out $GEOCV_DATA/masks
```

Each mask is written as `<sha256>.npz` with a link named `<dataset>_<type>_<level>_r<realization>.npz`. A run reads the masks from `$GEOCV_DATA/masks`, or from `$GEOCV_MASKS` when that is set. The file `configs/hashes.txt` lists their checksums, and a run refuses a mask whose checksum does not match.

The real label pairs of the extension datasets are scored with `python -m cle.noise.real_pairs --help`. Their measured label quality is in `configs/noise/real_<dataset>_<label>.json`.

## 4. A Single Run

A run is one line of a run list, handed to the harness as a job file.

```
head -1 fleet/queues/grid.jsonl > job.json
python -m cle.run --job job.json --out results/runs/demo --smoke    # two batches, to check the setup
python -m cle.run --job job.json --out results/runs/demo            # the full run
```

The run directory receives `metrics.json`, `per_class.csv`, `curves.csv`, `config_resolved.yaml` and `manifest.json`. The run id is a hash of the job, the configs and the mask and subset checksums, so the same job always gets the same id.

## 5. The Full Grid

`configs/grid.yaml` defines every block of runs. The run lists in `fleet/queues/` are the record of the study. They hold 10,067 distinct jobs. The run table lists 10,127 finished runs, which include 60 timing probes, and 10,017 of them enter the analysis. The runs left out are the 60 probes and the 50 hardware replicates.

```
python src/cle/grid.py generate --out jobs.jsonl
```

The generator rebuilds the blocks up to N15 from `configs/grid.yaml` and checks their counts. The lists of blocks N16 to N20 are shipped as they ran. Any scheduler can work through the lists, because each line is an independent job.

## 6. Statistics

The shipped tables in `results/analysis/tables/` are the inputs and outputs of the statistics for the finished runs. `results/ours/MANIFEST.csv` has one row per run. Host, worker and commit fields are replaced by stable pseudonyms such as `host-01`. The layer ablation (block N20) also reads the per-layer diagnostics of its runs, which ship as `results/ours/<run_id>/metrics.json`.

```
python -m analysis.stats run --tables results/analysis/tables --report results/analysis/stats_report.md
```

This recomputes the confirmatory families with Holm correction, the equivalence tests at a margin of 3 points, the minimum detectable effects and the secondary analyses. Every recomputed table equals the shipped one up to rounding in the last digit. The file `results/decisions/worst_noise.json` fixes the selected error type of each dataset.

New run directories are aggregated first. The aggregation writes `cells.csv` and `paired.csv`, which the statistics read.

```
python -m analysis.aggregate --results results/runs --tables results/analysis/tables
```

The per-run results of the study are on Hugging Face at [nekosaif/calibrated-label-errors-runs](https://huggingface.co/datasets/nekosaif/calibrated-label-errors-runs). Its card shows how to aggregate them into the same tables.

## 7. Figures

```
python -m analysis.figures --tables results/analysis/tables --out results/analysis/figures --no-examples
```

The flag `--no-examples` skips the figure of example tiles, which needs the datasets and the masks.

## 8. Hardware

The runs used NVIDIA GB10, RTX 4090, RTX PRO 6000, RTX 5060 Ti, RTX 3080 Ti, RTX 3080 and H100 GPUs in BF16 mixed precision. A paired contrast whose two runs used different GPU classes carries a hardware term. The columns `gpu_name` and `gpu_variant` of the run table record the class of every run.
