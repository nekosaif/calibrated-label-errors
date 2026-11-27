# Calibrated Label Errors

Code and result tables of the paper [Benchmarking Geospatial Foundation Models under Calibrated Label Errors](https://arxiv.org/abs/2611.30215).

The study fine-tunes pretrained encoders for semantic segmentation of Earth-observation imagery with corrupted training labels. Four spatially structured error types are calibrated to the same label mIoU, so their effects can be compared at equal label quality. The types are shift, coarse, boundary and omission. Every model runs on the same corrupted masks and seeds, and every contrast is paired and read against an equivalence margin.

## What the Repository Holds

| Path | Contents |
|---|---|
| `src/cle/` | Training harness, encoders and decoder heads, data loaders, label corruption and its calibration, noise-robust losses, metrics, run grid generator |
| `analysis/` | Aggregation of run results, paired statistics with Holm correction, equivalence tests, minimum detectable effects, mixed models and figures |
| `configs/` | Experiment grid, model and dataset configs, fixed tile subsets, calibration records of every error type and level, data manifest |
| `fleet/queues/` | Run lists with one JSON line per training run |
| `results/` | Result tables of the finished runs, one row per run plus the per-cell and paired tables |
| `tools/` | Dataset download with checksums and a smoke test over every model and dataset |
| `tests/` | Unit tests of the harness, the corruption operators, the grid, the metrics and the statistics |

## Quick Start

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[train,analysis,test]"
python -m pytest -q tests
python -m analysis.stats run --tables results/analysis/tables --report results/analysis/stats_report.md
```

The last command recomputes the statistics from the shipped result tables without any training.

## Models and Datasets

The nine encoders are DINOv3-SAT, DINOv3-LVD, DOFA-L, TerraMind-L, ResNet-50, Prithvi-EO-2.0-300M-TL, ResNet-50 SSL4EO, ViT-L/16 with random initialization and DINOv3 ConvNeXt-L. The six decoder heads are UNet, SegFormer and four mask decoders. These are Mask2Former with a per-pixel loss, Mask2Former with its matching objective, and SAM trained from scratch and from its released weights.

The two core datasets are HLS Burn Scars and FLAIR-2 from GEO-Bench-2. The extension datasets are Chesapeake, CloudSEN12, DFC2020, EnviroAtlas, SpaceNet 2, Kuro Siwo and OpenEarthMap. Sen1Floods11 serves a hand-label against Otsu-label comparison.

## Run Results

The per-run results of all 10,127 runs are on Hugging Face at [nekosaif/calibrated-label-errors-runs](https://huggingface.co/datasets/nekosaif/calibrated-label-errors-runs). Each run folder holds its metrics, per-class IoU, training curves and resolved configuration. The tables in `results/` are built from these runs.

## Reproducing the Study

[INSTRUCTIONS.md](INSTRUCTIONS.md) covers the setup, the data, the label corruption, single runs, the full grid, the statistics and the figures.

## Citation

Work that uses this code or the result tables should cite the paper.

```bibtex
@misc{saif2026calibrated,
  title         = {Benchmarking Geospatial Foundation Models under Calibrated Label Errors},
  author        = {Saif, Mollah Md and Rahman, Showrin and Majumder, Anindya and Rahman, Sowad and Alam, Md. Golam Rabiul},
  year          = {2026},
  eprint        = {2611.30215},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2611.30215},
  url           = {https://arxiv.org/abs/2611.30215}
}
```

GitHub also reads the same reference from [CITATION.cff](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). Each dataset keeps the license of its source.
