"""Figures. Run: ``python -m analysis.figures --tables results/analysis/tables --out results/analysis/figures``.

Design rules: one colour per model everywhere (colour follows the entity, never its rank),
colour-blind-safe Okabe-Ito hues plus a distinct marker per model so identity never rests on
colour alone, a legend whenever there are two or more series, a hairline recessive grid, no dual
axes, text in neutral ink, one font family and size set. Uncertainty is always the 95% t-CI of
the cell (df = n - 1) from ``cells.csv``. Every figure is written as PDF + PNG together with a
``<name>.csv`` holding exactly the plotted numbers and their source (cell keys or run ids), so
each number is traceable to ``results/ours/MANIFEST.csv``.

Figures:
  noise_examples         clean vs the 4 L2 noise types, one burn_scars and one FLAIR-2 train tile
  retention_heatmap      retention (% of clean mIoU) by type x level x model, one panel per dataset
  memorisation_dinov3    train IoU vs clean / noisy target and memorisation rate per val check,
                         DINOv3 SAT and LVD at the worst L2 type
  frozen_vs_full         A3: clean -> worst-L2 mIoU, full fine-tuning vs frozen encoder
  clean25_vs_noisy       A4: 25% clean labels vs 100% noisy (worst L2) vs 100% clean
  effective_robustness   noisy vs clean mIoU per model and L2 type, with y = x (C16, descriptive)
  drop_by_type           paired drop per L2 type with 95% CI
  fig_decoder_heads      head minus UNet L2 drop per model and decoder head (N7, N9, N10, N11, N15; constants.DECODERS)
  fig_n14_mitigation     loss minus cross-entropy L2 drop per model (N14, constants.MITIGATION_LOSSES)
  fig_n12_lr             mean drop at L1, L2 and the realistic level LR per model (N12)
  fig_ext_real_noise     drop under the real labels per model and real-pair extension dataset (D blocks' REAL arms), next
                         to the same model's mean synthetic L2 drop on that dataset (open marker)
  fig_ext_synthetic      mean L2 drop per type and model on the two core datasets and the synthetic-only extension
                         datasets (D5, D7), seeds 1-5
  fig_datasets_heatmap   retention at L2 per model and type on every segmentation dataset, nine small panels (the main
                         grid and D1..D7), wide layout: provisional cells italic with a red border, cells without
                         a run grey, a red Partial / Planned tag on the panel of an unfinished block
These five read the stats rows (analysis.stats decoder_contrast, mitigation_contrast, lr_level_contrast,
extension_contrasts) or the paired runs, so a plotted value is the stats_*.csv value; a block that has not run gives a
"No runs yet" panel. fig_n12_lr, fig_ext_real_noise and fig_ext_synthetic keep their file names.

Completeness marks: a figure of a block that still has pending jobs carries a red mark in its top right corner
("PARTIAL: <done> of <planned> runs", or "PLANNED: no runs yet"), outside the axes so it never covers data, and a panel
or dataset group of an unfinished block is marked the same way (``completeness_mark``, ``_panel_mark``). The answer
comes from <tables>/completeness.csv (analysis/pairing_audit.py, the fleet DB); without it no mark is drawn.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

from . import stats as ST  # noqa: E402
from .completeness import DECODER_BLOCKS, EXT_BLOCK_OF, Completeness, real_kinds  # noqa: E402
from .constants import (CORE_MODELS, DATASETS, DECODERS, EXT_DATASETS, F3_MODELS, MITIGATION_LOSSES,  # noqa: E402
                        NOISE_TYPES, PLANNED_SEEDS)

# Okabe-Ito (Okabe & Ito 2008). Fixed per model.
OKABE_ITO = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
             "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000",
             "grey": "#999999"}
MODEL_COLOUR = {"dinov3_sat": OKABE_ITO["blue"], "dinov3_lvd": OKABE_ITO["sky"], "dofa_l": OKABE_ITO["vermillion"],
                "terramind_l": OKABE_ITO["green"], "resnet50": OKABE_ITO["black"], "prithvi_300m_tl": OKABE_ITO["purple"],
                # reserved for S4-S6
                "resnet50_ssl4eo": OKABE_ITO["orange"], "vitl_random": OKABE_ITO["yellow"], "dinov3_convnext_l": "#999999"}
MODEL_MARKER = {"dinov3_sat": "o", "dinov3_lvd": "s", "dofa_l": "^", "terramind_l": "D", "resnet50": "v",
                "prithvi_300m_tl": "P", "resnet50_ssl4eo": "X", "vitl_random": "*", "dinov3_convnext_l": "h"}
MODEL_LABEL = {"dinov3_sat": "DINOv3-SAT", "dinov3_lvd": "DINOv3-LVD", "dofa_l": "DOFA-L", "terramind_l": "TerraMind-L",
               "resnet50": "ResNet-50", "prithvi_300m_tl": "Prithvi-EO-2.0-300M-TL", "resnet50_ssl4eo": "ResNet-50 SSL4EO",
               "vitl_random": "ViT-L/16 random init", "dinov3_convnext_l": "DINOv3 ConvNeXt-L"}
TYPE_MARKER = {"shift": "o", "coarse": "s", "boundary": "^", "omission": "D"}
DATASET_LABEL = {"burn_scars": "HLS Burn Scars", "flair2": "FLAIR-2", "sen1floods11": "Sen1Floods11"}
INK, INK_MUTED, GRID = "#222222", "#666666", "#DDDDDD"
NARROW_IN, WIDE_IN = 3.25, 6.9  # figure widths in inches (narrow, wide)
# Class-map palette: Okabe-Ito first (burn_scars: background/burn = light grey / vermillion),
# then Paul Tol "muted" for FLAIR-2's remaining classes. Ignore = white.
CLASS_COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#332288",
                 "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77"]
BURN_COLOURS = ["#E8E8E8", "#D55E00"]


MARK_RED = "#C00000"
logging.getLogger("fontTools").setLevel(logging.WARNING)


def completeness_mark(fig: Any, text: str, fontsize: float = 6.5) -> None:
    """Red status mark in the top right corner of ``fig`` (PARTIAL / PLANNED). It is the figure's suptitle, so the
    constrained layout reserves its own strip above the axes and the mark never overlaps data, titles or the legend.
    Nothing is drawn for an empty text (a finished block)."""
    if text:
        fig.suptitle(text, x=0.995, ha="right", color=MARK_RED, fontsize=fontsize, fontweight="bold")


def _panel_mark(ax: Any, text: str, fontsize: float = 6.0) -> None:
    """The same mark for one panel: its x-axis label, below the tick labels and outside the axes, so it cannot cover
    data or the panel title however narrow the panel is."""
    if text:
        ax.set_xlabel(text, color=MARK_RED, fontsize=fontsize, fontweight="bold")


def apply_style(column: bool = False) -> None:
    """``column``: the type sizes of a figure drawn at NARROW_IN (7 pt, ticks and legend
    6 pt). The default sizes are those of a wide figure."""
    base, small = (7, 6) if column else (8, 7)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": small, "ytick.labelsize": small, "legend.fontsize": small, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 5, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType fonts, no Type 3
    })


def _save(fig: Any, out: Path, name: str, data: pd.DataFrame | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    if data is not None:
        data.to_csv(out / f"{name}.csv", index=False)
        paths.append(out / f"{name}.csv")
    return paths


# Every encoder of the benchmark: the core models and the
# extension encoders S3 to S6. The random-init ViT-L files its main-grid cells under its own variant.
ALL_ENCODERS = (*CORE_MODELS, "prithvi_300m_tl", "resnet50_ssl4eo", "vitl_random", "dinov3_convnext_l")
MODEL_VARIANT = {"vitl_random": "init=random"}


def _cell(cells: pd.DataFrame, m: str, ds: str, cond: str, level: str, variant: str | None = None) -> pd.Series | None:
    variant = MODEL_VARIANT.get(m, "") if variant is None else variant
    r = cells[(cells.model == m) & (cells.dataset == ds) & (cells.condition == cond) & (cells.level == level)
              & (cells.variant == variant)]
    return r.iloc[0] if len(r) else None


def _ci(v: Any) -> float:
    return 0.0 if v is None or not np.isfinite(v) else float(v)


def _model_legend(fig: Any, models: tuple[str, ...], ncols: int | None = None, **kw: Any) -> None:
    h = [Line2D([], [], ls="none", marker=MODEL_MARKER[m], color=MODEL_COLOUR[m], mec="white", mew=0.6, ms=6,
                label=MODEL_LABEL[m]) for m in models]
    fig.legend(handles=h, loc="outside lower center", ncols=ncols or len(h), handletextpad=0.3, **kw)


# ------------------------------------------------------------------ (1) noise examples

def _stretch(rgb: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=float)
    for c in range(rgb.shape[0]):
        lo, hi = np.percentile(rgb[c], [2, 98])
        out[c] = np.clip((rgb[c] - lo) / max(hi - lo, 1e-6), 0, 1)
    return out.transpose(1, 2, 0)


def _pick_tile(dataset: str, tiles: Any, ids: list[str], ignore: int) -> int:
    """Deterministic, test-free tile choice (train split): burn 15-40% burned; FLAIR most classes."""
    best, best_score = None, -1.0
    index = {t: i for i, t in enumerate(tiles.tile_ids)}
    for tid in sorted(ids, key=lambda t: (len(t), t))[:300]:
        i = index.get(tid)
        if i is None:
            continue
        m = tiles[i][1].numpy()
        valid = m != ignore
        if valid.mean() < 0.99:
            continue
        if dataset == "burn_scars":
            frac = float((m[valid] == 1).mean())
            if 0.15 <= frac <= 0.40:
                return i
            score = -abs(frac - 0.25)
        else:
            vals, counts = np.unique(m[valid], return_counts=True)
            score = float(((counts / counts.sum()) > 0.02).sum())
        if score > best_score:
            best, best_score = i, score
    if best is None:
        raise RuntimeError(f"no usable {dataset} tile among the mask file's tile ids")
    return best


def noise_examples_data(masks_dir: Path, configs: Path, datasets: tuple[str, ...] = DATASETS, level: str = "L2",
                        realisation: int = 1) -> dict[str, dict[str, Any]]:
    """Load one train tile per dataset (RGB + clean + the 4 noisy masks). CPU only, read-only."""
    import yaml

    from geocv.data.tiles import tiles_from_yaml
    from geocv.noise.pack import PackedMasks

    out: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        ds_y = yaml.safe_load((configs / "datasets" / f"{ds}.yaml").read_text())
        tiles = tiles_from_yaml(ds_y, "train", [str(b) for b in ds_y["rgb_bands"]])
        packs = {t: PackedMasks.open(masks_dir / f"{ds}_{t}_{level}_r{realisation}.npz") for t in NOISE_TYPES}
        ids = list(set.intersection(*[set(p.tile_ids) for p in packs.values()]))
        i = _pick_tile(ds, tiles, ids, int(ds_y["ignore_index"]))
        img, clean, _ = tiles[i]
        tid = tiles.tile_ids[i]
        clean = clean.numpy()
        rec = {"tile_id": tid, "rgb": _stretch(img.numpy()), "clean": clean, "ignore": int(ds_y["ignore_index"]),
               "class_names": list(ds_y.get("class_names") or []), "noisy": {}, "change": {},
               "files": {t: f"configs/masks/{ds}_{t}_{level}_r{realisation}.npz" for t in NOISE_TYPES}}
        for t, p in packs.items():
            nz = p.get(tid)
            rec["noisy"][t] = nz
            v = clean != rec["ignore"]
            rec["change"][t] = float((nz[v] != clean[v]).mean())
        out[ds] = rec
    return out


def _dilate(m: np.ndarray) -> np.ndarray:
    """1-px binary dilation (4-neighbourhood) so hairline changed regions keep a visible edge."""
    out = m.copy()
    for ax_, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        out |= np.roll(m, sh, axis=ax_)
    return out


def fig_noise_examples(data: dict[str, dict[str, Any]], level: str = "L2",
                       flair_mark: str = "hatch", mark_colour: str = "#B2182B") -> tuple[Any, pd.DataFrame]:
    """One row per dataset: RGB, clean label, the four noisy labels. Shared column titles, horizontal row
    labels, a % changed line under each corrupted panel, one legend strip. flair_mark: "edge" (1-px dilated
    magenta edge at 0.4 pt) or "hatch" (magenta hatch plus a 0.3 pt edge, the default: it marks regions, not only outlines) for the changed pixels on FLAIR-2."""
    apply_style()
    plt.rcParams.update({"hatch.color": mark_colour, "hatch.linewidth": 0.3})
    dss = list(data)
    ncol = 2 + len(NOISE_TYPES)
    # layout in inches: left label column, 6 square panels with equal gaps, title row, chip row, legend strip
    left_w, gap, ttl, chip, rgap, leg = 0.62, 0.045, 0.14, 0.12, 0.03, 0.2
    pw = (WIDE_IN - left_w - (ncol - 1) * gap) / ncol
    H = ttl + len(dss) * (pw + chip) + (len(dss) - 1) * rgap + leg
    fig = plt.figure(figsize=(WIDE_IN, H))
    magenta, scale_m = mark_colour, {"burn_scars": (30.0, 5000, "5 km"), "flair2": (0.2, 20, "20 m")}
    rows = []
    for r, ds in enumerate(dss):
        rec = data[ds]
        ncls = len(rec["class_names"]) or int(rec["clean"].max()) + 1
        cols = BURN_COLOURS if ds == "burn_scars" else CLASS_COLOURS[:ncls]
        cmap = ListedColormap(list(cols) + ["#FFFFFF"])
        y0 = H - ttl - (r + 1) * pw - r * (chip + rgap)  # panel bottom, inches

        def panel(c: int) -> Any:
            ax = fig.add_axes([(left_w + c * (pw + gap)) / WIDE_IN, y0 / H, pw / WIDE_IN, pw / H])
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():  # thin light frame, no axis spines
                s.set_visible(True), s.set_color(GRID), s.set_linewidth(0.5)
            return ax

        def show(ax: Any, m: np.ndarray) -> None:
            mm = np.where(m == rec["ignore"], ncls, m)
            ax.imshow(mm, cmap=cmap, vmin=-0.5, vmax=ncls + 0.5, interpolation="nearest")

        ax = panel(0)
        ax.imshow(rec["rgb"], interpolation="nearest")
        mpp, bar_m, bar_txt = scale_m[ds]
        n = rec["rgb"].shape[0]
        L = bar_m / mpp
        ax.plot([0.04 * n, 0.04 * n + L], [0.94 * n] * 2, color="white", lw=1.2, solid_capstyle="butt",
                path_effects=[pe.Stroke(linewidth=2.2, foreground="black"), pe.Normal()])
        ax.text(0.04 * n, 0.90 * n, bar_txt, color="white", fontsize=5.5, ha="left", va="bottom",
                path_effects=[pe.Stroke(linewidth=1.2, foreground="black"), pe.Normal()])
        ax.set_xlim(-0.5, n - 0.5), ax.set_ylim(n - 0.5, -0.5)
        show(panel(1), rec["clean"])
        valid = rec["clean"] != rec["ignore"]
        for k, t in enumerate(NOISE_TYPES):
            ax = panel(2 + k)
            show(ax, rec["noisy"][t])
            # Fill = corrupted label. Black dashes = clean boundary (binary datasets only, a 13-class outline is
            # unreadable). Magenta = pixels whose label differs from the clean label.
            changed = (rec["noisy"][t] != rec["clean"]) & valid
            if changed.any():
                if ncls == 2:
                    ax.contour(changed, levels=[0.5], colors=[magenta], linewidths=0.6, antialiased=True)
                elif flair_mark == "hatch":
                    ax.contourf(changed.astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
                    ax.contour(changed, levels=[0.5], colors=[magenta], linewidths=0.3, antialiased=True)
                else:
                    ax.contour(_dilate(changed), levels=[0.5], colors=[magenta], linewidths=0.4, antialiased=True)
            if ncls == 2:
                ax.contour(rec["clean"] == 1, levels=[0.5], colors=["#000000"], linewidths=0.5,
                           linestyles="dashed", antialiased=True)
            fig.text((left_w + (2 + k) * (pw + gap)) / WIDE_IN, (y0 - 0.03) / H,
                     f"{100 * rec['change'][t]:.1f}% px changed", fontsize=6, color=INK_MUTED, ha="left", va="top")
            rows.append(dict(dataset=ds, tile_id=rec["tile_id"], noise_type=t, level=level,
                             changed_pixel_pct=100 * rec["change"][t], mask_file=rec["files"][t]))
        # row label: dataset name, then tile size and resolution in lighter ink (tile id stays in the CSV)
        name = {"burn_scars": "HLS\nBurn Scars", "flair2": "FLAIR-2"}.get(ds, DATASET_LABEL[ds])
        yc = (y0 + pw / 2) / H
        fig.text(0.0, yc + 0.02, name, fontsize=7, color=INK, ha="left", va="bottom", linespacing=1.15)
        fig.text(0.0, yc - 0.0, f"{n} px\n{mpp:g} m/px", fontsize=6, color=INK_MUTED, ha="left", va="top",
                 linespacing=1.15)
    for c, lab in enumerate(["RGB", "Clean label"] + [f"{t.capitalize()} {level}" for t in NOISE_TYPES]):
        fig.text((left_w + c * (pw + gap) + pw / 2) / WIDE_IN, (H - ttl + 0.03) / H, lab, fontsize=7, color=INK,
                 ha="center", va="bottom")
    handles = [Patch(facecolor=BURN_COLOURS[1], edgecolor="none", label="fill: corrupted label"),
               Line2D([], [], color="black", lw=0.8, ls=(0, (3, 2)), label="clean boundary"),
               Line2D([], [], color=magenta, lw=0.8, label="changed pixels"),
               Patch(facecolor="white", edgecolor=GRID, lw=0.5, label="ignored"),
               Line2D([], [], color="white", lw=1.2, path_effects=[pe.Stroke(linewidth=2.2, foreground="black"),
                                                                    pe.Normal()], label="scale bar")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncols=len(handles), fontsize=6,
               frameon=False, handlelength=1.6, handleheight=0.8, columnspacing=1.4, handletextpad=0.5,
               borderaxespad=0.0)
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ (2) retention heatmap

def fig_retention_heatmap(cells: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS,
                          datasets: tuple[str, ...] = DATASETS, vmin: float = 65.0, vmax: float = 100.0,
                          layout: str = "wide") -> tuple[Any, pd.DataFrame]:
    """Retention (% of clean mIoU, mean of per-seed ratios) for each L1/L2 type x model, per dataset.
    layout="wide": datasets side by side at wide layout. layout="column": stacked, narrow."""
    apply_style()
    combos = [(t, lv) for t in NOISE_TYPES for lv in ("L1", "L2")]
    main = cells[(cells.variant == "") & (cells.condition != "clean")]
    present = [(t, lv) for t, lv in combos if len(main[(main.condition == t) & (main.level == lv)])]
    if layout == "column":
        fig, axes = plt.subplots(len(datasets), 1, figsize=(NARROW_IN, 3.0 * max(1.0, len(models) / 5 * 0.85)),
                                 squeeze=False, layout="constrained")
        axes = axes.T
    else:
        fig, axes = plt.subplots(1, len(datasets), figsize=(WIDE_IN, 2.8), squeeze=False, layout="constrained")
    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad("#F2F2F2")
    rows, im = [], None
    for ax, ds in zip(axes[0], datasets):
        M = np.full((len(models), len(present)), np.nan)
        for i, m in enumerate(models):
            for j, (t, lv) in enumerate(present):
                c = _cell(cells, m, ds, t, lv)
                if c is None or not np.isfinite(c.ret_mean):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=6, color=INK_MUTED)
                    continue
                M[i, j] = 100 * c.ret_mean
                light = (M[i, j] - vmin) / (vmax - vmin) > 0.6
                label = f"{M[i, j]:.0f}" if layout == "column" else f"{M[i, j]:.0f}\nn={int(c.n)}"
                ax.text(j, i, label, ha="center", va="center", fontsize=6 if layout == "column" else 5.5,
                        color=INK if light else "white", fontweight="bold" if c.n >= 5 else "normal")
                rows.append(dict(dataset=ds, model=m, condition=t, level=lv, variant="", n=int(c.n),
                                 retention_pct=M[i, j], retention_ci_pct=100 * _ci(c.ret_ci), seeds=c.seeds))
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(present)), [f"{t.capitalize()} {lv}" for t, lv in present], rotation=35, ha="right",
                      rotation_mode="anchor")
        ax.set_yticks(range(len(models)), [MODEL_LABEL[m] for m in models])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(DATASET_LABEL[ds], loc="left")
        if layout == "column" and ax is not axes[0][-1]:
            ax.set_xticks(range(len(present)), [""] * len(present))
    if layout == "column":
        cb = fig.colorbar(im, ax=axes[0].tolist(), orientation="horizontal", shrink=0.6, pad=0.02, aspect=30)
    else:
        cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.9, pad=0.01)
    cb.set_label("Retention (% of clean test mIoU)")
    cb.outline.set_visible(False)
    if layout != "column":
        fig.text(0.0, -0.03, "Cells: mean of per-seed noisy/clean test mIoU over n seeds.", fontsize=6,
                 color=INK_MUTED, ha="left", va="top")
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ (3) memorisation

def fig_memorisation(paired: pd.DataFrame, results: Path, worst: dict[str, str], level: str = "L2",
                     models: tuple[str, ...] = ("dinov3_sat", "dinov3_lvd"),
                     datasets: tuple[str, ...] = DATASETS) -> tuple[Any, pd.DataFrame]:
    """C22 curves on the fixed 64-crop train subset, one thin line per seed, best checkpoint marked.

    Narrow width: one row per quantity, one column per
    dataset, so the type keeps its nominal size."""
    apply_style(column=True)
    # the values are mIoU and the rate times 100; a label wraps so it fits the height of its row
    metrics = [("train_iou_vs_clean", "Train mIoU on clean\nlabels (points)"),
               ("train_iou_vs_noisy", "Train mIoU on corrupted\nlabels (points)"), ("memorisation_rate", "Memorization rate (%)")]
    fig, axes = plt.subplots(3, len(datasets), figsize=(NARROW_IN, 4.6), squeeze=False, layout="constrained", sharex="col")
    axes = axes.T   # axes[dataset][quantity], as the loops below index them
    rows = []
    for r, ds in enumerate(datasets):
        cond = worst.get(ds)
        sel = paired[(paired.dataset == ds) & (paired.condition == cond) & (paired.level == level)
                     & (paired.variant.fillna("") == "") & paired.model.isin(models)]
        for m in models:
            for run in sel[sel.model == m].sort_values("seed").itertuples():
                f = results / run.run_id / "curves.csv"
                if not f.exists():
                    continue
                c = pd.read_csv(f)
                for k, (col, _) in enumerate(metrics):
                    y = c[col] * 100
                    axes[r][k].plot(c["epoch"], y, color=MODEL_COLOUR[m], lw=0.7, alpha=0.85)
                    b = c[c["epoch"] == run.best_epoch]
                    if len(b):
                        axes[r][k].plot(b["epoch"], b[col] * 100, ls="none", marker=MODEL_MARKER[m],
                                        color=MODEL_COLOUR[m], mec="white", mew=0.4, ms=3.6)
                for row in c.itertuples():
                    rows.append(dict(dataset=ds, model=m, condition=cond, level=level, seed=int(run.seed),
                                     run_id=run.run_id, epoch=int(row.epoch), best_epoch=int(run.best_epoch),
                                     train_iou_vs_clean=100 * row.train_iou_vs_clean,
                                     train_iou_vs_noisy=100 * row.train_iou_vs_noisy,
                                     memorisation_rate=100 * row.memorisation_rate))
        for k, (_, lab) in enumerate(metrics):
            ax = axes[r][k]
            if r == 0:
                ax.set_ylabel(lab)
            if k == 0:
                ax.set_title(f"{DATASET_LABEL[ds]}\n{str(cond).capitalize()} {level}", loc="left")
            if k == len(metrics) - 1:
                ax.set_xlabel("Epoch")
    h = [Line2D([], [], color=MODEL_COLOUR[m], marker=MODEL_MARKER[m], mec="white", mew=0.4, ms=3.6, lw=0.7,
                label=f"{MODEL_LABEL[m]} (one line per seed / marker = best checkpoint)") for m in models]
    fig.legend(handles=h, loc="outside lower center", ncols=1)
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ (4) A3 / A4 panels

def fig_frozen_vs_full(cells: pd.DataFrame, worst: dict[str, str], models: tuple[str, ...] = F3_MODELS,
                       datasets: tuple[str, ...] = DATASETS) -> tuple[Any, pd.DataFrame]:
    """A3 slope chart: clean -> worst-L2 test mIoU, solid = full fine-tuning, dashed = frozen encoder.

    Narrow width (NARROW_IN), one panel per dataset side by side.
    """
    apply_style()
    fig, axes = plt.subplots(1, len(datasets), figsize=(NARROW_IN, 1.7), squeeze=False, layout="constrained")
    rows = []
    for ax, ds in zip(axes[0], datasets):
        w = worst.get(ds)
        for k, m in enumerate(models):
            for var, ls, x0 in (("", "-", 0.0), ("frozen_encoder=true", "--", 0.08)):
                pts = [_cell(cells, m, ds, "clean", "clean", var), _cell(cells, m, ds, w, "L2", var)]
                if any(p is None for p in pts):
                    continue
                xs = np.array([0, 1]) + x0 + (k - 1) * 0.03
                ys = [p.miou_mean for p in pts]
                ax.plot(xs, ys, ls=ls, color=MODEL_COLOUR[m], lw=1.4)
                ax.errorbar(xs, ys, yerr=[_ci(p.miou_ci) for p in pts], fmt="none", ecolor=MODEL_COLOUR[m], elinewidth=1)
                ax.plot(xs, ys, ls="none", marker=MODEL_MARKER[m], color=MODEL_COLOUR[m],
                        mfc=MODEL_COLOUR[m] if var == "" else "white", mew=1.0, ms=5)
                for p, cond in zip(pts, ("clean", f"{w} L2")):
                    rows.append(dict(dataset=ds, model=m, arm="frozen" if var else "full", condition=cond, n=int(p.n),
                                     miou=p.miou_mean, miou_ci=_ci(p.miou_ci), seeds=p.seeds))
        ax.set_xticks([0.04, 1.04], ["Clean", f"{w.capitalize()} L2"])
        ax.set_xlim(-0.3, 1.4)
        ax.grid(axis="x", visible=False)
        ax.set_title(DATASET_LABEL[ds], loc="left", fontsize=7)
    axes[0][0].set_ylabel("Test mIoU (points)")
    h = [Line2D([], [], ls="none", marker=MODEL_MARKER[m], color=MODEL_COLOUR[m], ms=5, label=MODEL_LABEL[m]) for m in models]
    h += [Line2D([], [], color=INK_MUTED, ls="-", label="Fine-tuned (filled)"),
          Line2D([], [], color=INK_MUTED, ls="--", marker="o", mfc="white", ms=4, label="Frozen (open)")]
    fig.legend(handles=h, loc="outside lower center", ncols=3, fontsize=6, columnspacing=0.8, handlelength=1.6)
    return fig, pd.DataFrame(rows)


def fig_clean25_vs_noisy(cells: pd.DataFrame, worst: dict[str, str], models: tuple[str, ...] = CORE_MODELS,
                         datasets: tuple[str, ...] = DATASETS) -> tuple[Any, pd.DataFrame]:
    """A4: per model, 100% clean, 25% clean and 100% noisy (worst L2) test mIoU with 95% CI.

    Narrow width (NARROW_IN), one panel per dataset side by side with a shared model axis.
    """
    apply_style()
    fig, axes = plt.subplots(1, len(datasets), figsize=(NARROW_IN, 1.7), squeeze=False, layout="constrained",
                             sharey=True)
    arms = [("100% clean", "clean", "clean", "", "o", "filled"), ("25% clean", "clean", "clean", "train_subset=clean25", "s", "open"),
            ("100% noisy", None, "L2", "", "X", "filled")]
    rows = []
    for ax, ds in zip(axes[0], datasets):
        w = worst.get(ds)
        for k, m in enumerate(models):
            for j, (label, cond, lv, var, mk, fill) in enumerate(arms):
                c = _cell(cells, m, ds, cond or w, lv, var)
                if c is None:
                    continue
                y = k + (j - 1) * 0.22
                ax.errorbar([c.miou_mean], [y], xerr=[_ci(c.miou_ci)], fmt="none", ecolor=MODEL_COLOUR[m], elinewidth=1)
                ax.plot([c.miou_mean], [y], ls="none", marker=mk, color=MODEL_COLOUR[m], ms=5,
                        mfc=MODEL_COLOUR[m] if fill == "filled" else "white", mew=1.0)
                rows.append(dict(dataset=ds, model=m, arm=label, condition=cond or w, level=lv, variant=var, n=int(c.n),
                                 miou=c.miou_mean, miou_ci=_ci(c.miou_ci), seeds=c.seeds))
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{DATASET_LABEL[ds]}\n{w.capitalize()} L2", loc="left", fontsize=7)
        ax.set_xlabel("Test mIoU (points)", fontsize=7)
    axes[0][0].set_yticks(range(len(models)), [MODEL_LABEL[m] for m in models])
    axes[0][0].invert_yaxis()
    h = [Line2D([], [], ls="none", marker=mk, color=INK_MUTED, mfc=INK_MUTED if f == "filled" else "white", ms=5, label=lab)
         for lab, _, _, _, mk, f in arms]
    fig.legend(handles=h, loc="outside lower center", ncols=len(h), fontsize=6)
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ (5) effective robustness

def fig_effective_robustness(cells: pd.DataFrame, level: str = "L2", models: tuple[str, ...] = CORE_MODELS,
                             datasets: tuple[str, ...] = DATASETS) -> tuple[Any, pd.DataFrame]:
    """Noisy-label vs clean-label test mIoU (cell means, 95% CI) per model and type; y = x and 90%/80% lines.

    Narrow width: the datasets are stacked, so the type
    prints at its nominal size."""
    apply_style(column=True)
    fig, axes = plt.subplots(len(datasets), 1, figsize=(NARROW_IN, 2.35 * len(datasets) + 0.75), squeeze=False,
                             layout="constrained")
    rows = []
    for ax, ds in zip(axes[:, 0], datasets):
        xs, ys = [], []
        for m in models:
            base = _cell(cells, m, ds, "clean", "clean")
            if base is None:
                continue
            for t in NOISE_TYPES:
                nz = _cell(cells, m, ds, t, level)
                if nz is None:
                    continue
                x, y = base.miou_mean, nz.miou_mean
                xs.append(x), ys.append(y)
                ax.errorbar([x], [y], xerr=[_ci(base.miou_ci)], yerr=[_ci(nz.miou_ci)], fmt="none",
                            ecolor=MODEL_COLOUR[m], elinewidth=0.8, alpha=0.7)
                ax.plot([x], [y], ls="none", marker=TYPE_MARKER[t], color=MODEL_COLOUR[m], mec="white", mew=0.5, ms=5.5)
                rows.append(dict(dataset=ds, model=m, condition=t, level=level, clean_miou=x,
                                 clean_ci=_ci(base.miou_ci), n_clean=int(base.n), noisy_miou=y, noisy_ci=_ci(nz.miou_ci),
                                 n_noisy=int(nz.n)))
        if xs:
            lo, hi = min(xs + ys) - 3, max(xs + ys) + 3
            for f, lab in ((1.0, "y = x"), (0.9, "90%"), (0.8, "80%")):
                ax.plot([lo, hi], [f * lo, f * hi], color=INK_MUTED, lw=0.8 if f == 1 else 0.6,
                        ls="-" if f == 1 else ":", zorder=0)
                ax.annotate(lab, (hi, f * hi), fontsize=6, color=INK_MUTED, ha="right", va="bottom")
            ax.set_xlim(min(xs) - 3, max(xs) + 3)
            ax.set_ylim(min(ys) - 3, max(max(ys) + 3, max(xs) + 3))
        ax.set_xlabel("Clean-label test mIoU (points)")
        ax.set_ylabel(f"Noisy-label ({level}) test mIoU (points)")
        ax.set_title(DATASET_LABEL[ds], loc="left")
    h = [Line2D([], [], ls="none", marker="o", color=MODEL_COLOUR[m], ms=5, label=MODEL_LABEL[m]) for m in models]
    h += [Line2D([], [], ls="none", marker=TYPE_MARKER[t], color=INK_MUTED, ms=4.5, label=t.capitalize()) for t in NOISE_TYPES]
    fig.legend(handles=h, loc="outside lower center", ncols=3, handletextpad=0.3, columnspacing=1.0)
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ drop by type

def fig_drop_by_type(cells: pd.DataFrame, level: str = "L2", models: tuple[str, ...] = CORE_MODELS,
                     datasets: tuple[str, ...] = DATASETS) -> tuple[Any, pd.DataFrame]:
    """Paired drop (points) per noise type: one panel per dataset, dot + 95% CI per model."""
    apply_style()
    fig, axes = plt.subplots(1, len(datasets), figsize=(WIDE_IN, 2.6), squeeze=False, layout="constrained")
    off = np.linspace(-0.3, 0.3, len(models))
    rows = []
    for ax, ds in zip(axes[0], datasets):
        for k, m in enumerate(models):
            for j, t in enumerate(NOISE_TYPES):
                c = _cell(cells, m, ds, t, level)
                if c is None or not np.isfinite(c.drop_mean):
                    continue
                ax.errorbar([j + off[k]], [c.drop_mean], yerr=[_ci(c.drop_ci)], fmt="none", ecolor=MODEL_COLOUR[m],
                            elinewidth=1.1)
                ax.plot([j + off[k]], [c.drop_mean], ls="none", marker=MODEL_MARKER[m], color=MODEL_COLOUR[m],
                        mec="white", mew=0.6)
                rows.append(dict(dataset=ds, model=m, condition=t, level=level, n=int(c.n), drop=c.drop_mean,
                                 drop_ci=_ci(c.drop_ci), seeds=c.seeds))
        ax.set_xticks(range(len(NOISE_TYPES)), [t.capitalize() for t in NOISE_TYPES])
        ax.set_title(DATASET_LABEL.get(ds, ds), loc="left")
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color=INK_MUTED, lw=0.8)
        ax.set_ylabel(f"Paired drop in test mIoU at {level} (points)")
    _model_legend(fig, models)
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ later blocks

def _dot_ci(data: pd.DataFrame, panels: list[tuple[str, str]], groups: list[tuple[str, str]], ylabel: str,
            models: tuple[str, ...] = CORE_MODELS, zero_line: bool = True, mean_bar: bool = False,
            wide: bool | None = None) -> Any:
    """One panel per (panel key, title); x = groups, dodged per model; dot + 95 % t interval of each row of ``data``
    (columns panel, group, model, est, ci_lo, ci_hi). A panel without a finite estimate says "No runs yet".
    ``mean_bar`` draws the mean over the models that have a value as a short black bar across each group. ``wide``
    forces the wide layout (default: wide layout for two or more panels, narrow layout for one)."""
    apply_style()
    is_wide = len(panels) > 1 if wide is None else wide
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDE_IN if is_wide else NARROW_IN, 2.4), squeeze=False,
                             layout="constrained", sharey=True)
    off = np.linspace(-0.3, 0.3, len(models)) if len(models) > 1 else np.zeros(1)
    for ax, (pk, title) in zip(axes[0], panels):
        sub = data[data["panel"] == pk] if len(data) else data
        drawn = 0
        for k, m in enumerate(models):
            for j, (gk, _gl) in enumerate(groups):
                r = sub[(sub["model"] == m) & (sub["group"] == gk)] if len(sub) else sub
                if not len(r) or not np.isfinite(float(r.iloc[0]["est"])):
                    continue
                r = r.iloc[0]
                lo, hi = float(r["ci_lo"]), float(r["ci_hi"])
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.errorbar([j + off[k]], [r["est"]], yerr=[[r["est"] - lo], [hi - r["est"]]], fmt="none",
                                ecolor=MODEL_COLOUR[m], elinewidth=1.1)
                ax.plot([j + off[k]], [r["est"]], ls="none", marker=MODEL_MARKER[m], color=MODEL_COLOUR[m], mec="white", mew=0.6)
                drawn += 1
        if mean_bar and len(sub):
            for j, (gk, _gl) in enumerate(groups):
                v = pd.to_numeric(sub[(sub["group"] == gk) & sub["model"].isin(list(models))]["est"], errors="coerce").dropna()
                if len(v):
                    ax.plot([j - 0.4, j + 0.4], [float(v.mean())] * 2, color=INK, lw=1.0, zorder=1)
        if not drawn:
            ax.text(0.5, 0.5, "No runs yet", transform=ax.transAxes, ha="center", va="center", color=INK_MUTED)
        ax.set_xticks(range(len(groups)), [gl for _gk, gl in groups])
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        if zero_line:
            ax.axhline(0, color=INK_MUTED, lw=0.8)
    axes[0][0].set_ylabel(ylabel)
    _model_legend(fig, models, ncols=None if is_wide else min(3, len(models)), columnspacing=1.0)
    return fig


def _contrast_data(rows: pd.DataFrame, spec: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """(panel, group, model, contrast) -> the stats row of (dataset = panel, contrast, model)."""
    out = []
    for panel, group, model, contrast in spec:
        r = rows[(rows["dataset"] == panel) & (rows["contrast"] == contrast) & (rows["model"].astype(str) == model)] if len(rows) else rows
        r0 = r.iloc[0] if len(r) else None
        out.append(dict(panel=panel, group=group, model=model, contrast=contrast,
                        n=int(r0["n"]) if r0 is not None and pd.notna(r0["n"]) else 0,
                        est=float(r0["est"]) if r0 is not None and pd.notna(r0["est"]) else float("nan"),
                        ci_lo=float(r0["ci_lo"]) if r0 is not None and pd.notna(r0["ci_lo"]) else float("nan"),
                        ci_hi=float(r0["ci_hi"]) if r0 is not None and pd.notna(r0["ci_hi"]) else float("nan"),
                        seeds=str(r0["seeds"]) if r0 is not None and isinstance(r0["seeds"], str) else ""))
    return pd.DataFrame(out)


def fig_decoder_heads(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS,
                      datasets: tuple[str, ...] = DATASETS, comp: Completeness | None = None) -> tuple[Any, pd.DataFrame]:
    """Head minus UNet L2 drop (points, mean over the four types, paired by seed) per model and decoder head."""
    rows = ST.decoder_contrast(paired, models, datasets)
    spec = [(ds, label, m, ("H5 decoder" if label == "SegFormer" else f"H5 decoder [{label}]") + f" {m}")
            for ds in datasets for _i, _b, _s, label in DECODERS for m in models]
    data = _contrast_data(rows, spec)
    groups = [(label, f"{label}\n({b})") for _i, b, _s, label in DECODERS]
    fig = _dot_ci(data, [(ds, DATASET_LABEL.get(ds, ds)) for ds in datasets], groups, "Head $-$ UNet drop at L2 (points)", models)
    completeness_mark(fig, (comp or Completeness()).mark(DECODER_BLOCKS))
    return fig, data


def fig_mitigation(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS,
                   datasets: tuple[str, ...] = DATASETS, comp: Completeness | None = None) -> tuple[Any, pd.DataFrame]:
    """N14: loss minus cross-entropy L2 drop (points) per model, paired by seed; below zero the loss loses less."""
    rows = ST.mitigation_contrast(paired, models, datasets)
    spec = [(ds, loss, m, f"mitigation {loss} {m}") for ds in datasets for loss, _t, _l in MITIGATION_LOSSES for m in models]
    data = _contrast_data(rows, spec)
    fig = _dot_ci(data, [(ds, DATASET_LABEL.get(ds, ds)) for ds in datasets], [(lo, lab) for lo, _t, lab in MITIGATION_LOSSES],
                  "Loss $-$ cross-entropy drop at L2 (points)", models, mean_bar=True)
    completeness_mark(fig, (comp or Completeness()).mark("N14"))
    return fig, data


def fig_lr_level(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS,
                 datasets: tuple[str, ...] = DATASETS, comp: Completeness | None = None) -> tuple[Any, pd.DataFrame]:
    """N12: mean drop over the four types at L1, L2 and LR per model (points, 95 % t interval over seeds)."""
    rows = ST.lr_level_contrast(paired, models, datasets)
    spec = [(ds, lv, m, f"{lv} mean drop") for ds in datasets for lv in ("L1", "L2", "LR") for m in models]
    data = _contrast_data(rows, spec)
    fig = _dot_ci(data, [(ds, DATASET_LABEL.get(ds, ds)) for ds in datasets], [(lv, {"LR": "LP"}.get(lv, lv)) for lv in ("L1", "L2", "LR")],
                  "Mean drop (points)", models, mean_bar=True, wide=False)   # a column figure
    completeness_mark(fig, (comp or Completeness()).mark("N12"))
    return fig, data


def fig_real_noise(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, comp: Completeness | None = None,
                   calib_dir: Path | None = Path("configs/noise")) -> tuple[Any, pd.DataFrame]:
    """D blocks (fig_ext_real_noise): paired drop (points) under the dataset's real labels per model (filled marker, 95 % t
    interval), one group per real-pair dataset, next to the same model's drop under the matched synthetic cell (open
    marker; columns ``drop_matched``, ``matched_cell``: the type constants.REAL_MATCHED_TYPE at the level whose label
    mIoU target is nearest to the pair's label mIoU, stats.matched_synthetic_cell, the H7 contrast of
    stats.extension_contrasts). A short black bar marks the mean over models of the real-label drop. A dataset whose
    REAL arm (or its clean baseline) is unfinished carries its status under its name, in red."""
    comp = comp or Completeness()
    real = tuple(e for e in EXT_DATASETS if e[4])
    rows = ST.extension_contrasts(paired, models, ext=real, calib_dir=calib_dir)
    data = _contrast_data(rows, [(ds, ds, m, "real drop") for _b, ds, *_ in real for m in models])
    synth = _contrast_data(rows, [(ds, ds, m, "matched drop") for _b, ds, *_ in real for m in models])
    data["drop_matched"] = synth["est"].to_numpy()
    data["n_matched"] = synth["n"].to_numpy()
    cell = {ds: str(q) for ds, q in zip(rows["dataset"], rows["quantity"]) if isinstance(q, str) and " L" in q} if len(rows) else {}
    data["matched_cell"] = [cell.get(ds, "") for ds in data["group"]]
    data["panel"] = "real"
    status = {ds: comp.mark(b, kinds=tuple(dict.fromkeys((*real_kinds(ds), "core")))) for b, ds, *_ in real}
    data["status"] = [status[ds] or "complete" for ds in data["group"]]
    fig = _dot_ci(data, [("real", "Real labels")], [(ds, label) for _b, ds, _t, label, _r in real],
                  "Drop (points)", models, mean_bar=True, wide=True)
    ax = fig.axes[0]
    off = np.linspace(-0.3, 0.3, len(models)) if len(models) > 1 else np.zeros(1)
    for j, (_b, ds, *_r) in enumerate(real):
        for k, m in enumerate(models):
            r = data[(data["group"] == ds) & (data["model"] == m)]
            if len(r) and np.isfinite(float(r.iloc[0]["drop_matched"])):
                ax.plot([j + off[k] + 0.06], [float(r.iloc[0]["drop_matched"])], ls="none", marker=MODEL_MARKER[m],
                        color=MODEL_COLOUR[m], mfc="white", mew=0.9)
    ax.set_title("Real label (filled), matched simulated type (open), mean over models (bar)", loc="left")
    ax.set_xticks(range(len(real)), [label + ("\n" + status[ds] if status[ds] else "") for _b, ds, _t, label, _r in real],
                  fontsize=6)
    for tick, (_b, ds, *_r) in zip(ax.get_xticklabels(), real):
        if status[ds]:
            tick.set_color(MARK_RED)
    completeness_mark(fig, comp.mark([b for b, *_ in real], kinds=("real", "realcov", "core")))
    return fig, data


def fig_ext_synthetic(paired: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, planned: int = PLANNED_SEEDS,
                      comp: Completeness | None = None) -> tuple[Any, pd.DataFrame]:
    """fig_ext_synthetic: mean L2 drop (points, 95 % t interval over seeds 1..``planned``) per type and model on the two core
    datasets and the extension datasets without a real pair (D5, D7), main arm (variant ''), one panel per dataset, the
    mean over models as a short black bar. The panel of an unfinished block carries its status above it, in red."""
    comp = comp or Completeness()
    panels = [(ds, DATASET_LABEL.get(ds, ds)) for ds in DATASETS] + [(ds, label) for _b, ds, _t, label, real in EXT_DATASETS
                                                                      if not real]
    sub = paired[(paired["variant"] == "") & (paired["level"] == "L2") & paired["condition"].isin(list(NOISE_TYPES))
                 & paired["model"].isin(list(models)) & (paired["seed"].astype(int) <= planned)]
    rows = []
    status = {ds: (comp.mark(EXT_BLOCK_OF[ds], kinds=("core",)) if ds in EXT_BLOCK_OF else "") for ds, _l in panels}
    for ds, _label in panels:
        for t in NOISE_TYPES:
            for m in models:
                x = sub[(sub["dataset"] == ds) & (sub["condition"] == t) & (sub["model"] == m)]["drop"].dropna().to_numpy(dtype=float)
                mean, lo, hi = ST.t_ci(x) if len(x) else (float("nan"),) * 3
                rows.append(dict(panel=ds, group=t, model=m, n=len(x), est=mean, ci_lo=lo, ci_hi=hi, status=status[ds] or "complete"))
    data = pd.DataFrame(rows)
    fig = _dot_ci(data, panels, [(t, t.capitalize()) for t in NOISE_TYPES], "Drop at L2 (points)", models, mean_bar=True)
    for ax, (ds, _l) in zip(fig.axes, panels):
        # the full type names do not fit side by side in a panel of this width, so they are set at an angle
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
        _panel_mark(ax, status[ds])
    completeness_mark(fig, comp.mark([EXT_BLOCK_OF[ds] for ds, _l in panels if ds in EXT_BLOCK_OF], kinds=("core",)))
    return fig, data


# ------------------------------------------------------------------ every dataset with equal weight

MODEL_ABBR = {"dinov3_sat": "SAT", "dinov3_lvd": "LVD", "dofa_l": "DOFA", "terramind_l": "TM", "resnet50": "RN"}
MAIN_GRID_BLOCK = "A1"
CELL_EMPTY = "#EBEBEB"   # a cell without a run: light grey, an en dash


def all_datasets() -> list[tuple[str, str, str]]:
    """(block, dataset, label) of the nine segmentation datasets in the reporting order: the main grid (A1), D1..D7."""
    return [(MAIN_GRID_BLOCK, ds, DATASET_LABEL[ds]) for ds in DATASETS] + [(b, ds, label) for b, ds, _t, label, _r in EXT_DATASETS]


def fig_datasets_heatmap(cells: pd.DataFrame, models: tuple[str, ...] = CORE_MODELS, level: str = "L2",
                         planned: int = PLANNED_SEEDS, comp: Completeness | None = None, vmin: float = 65.0,
                         vmax: float = 100.0, ncols: int = 5) -> tuple[Any, pd.DataFrame]:
    """fig_datasets_heatmap: retention at ``level`` on every segmentation dataset, one small panel per dataset (the two
    main-grid datasets, then D1..D7), wide layout. Rows are the core models (short labels, on the first panel of a row
    of panels only), columns the four noise types, a cell the mean retention in percent (mean of per-seed noisy / clean
    test mIoU, the ``ret_mean`` of cells.csv as in fig_retention_heatmap, same colour map and limits), main arm.
    A cell with fewer than ``planned`` seeds or with a pending job is provisional: its value is italic and the cell has
    a thin red border. A cell without a run is light grey with an en dash. A panel whose block is unfinished (the core
    arm of a D block, completeness.csv) carries a small red tag at the right of its title, "Partial" or, without any
    run, "Planned". The slot after the last panel holds the colour bar and the key."""
    apply_style()
    comp = comp or Completeness()
    panels = all_datasets()
    nrows = -(-(len(panels) + 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDE_IN, 1.78 * nrows), squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.02, hspace=0.03)
    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad(CELL_EMPTY)
    flat = list(axes.ravel())
    rows, im = [], None

    def value_text(ax: Any, x: float, y: float, v: float, final: bool, size: float = 6.0) -> None:
        light = (v - vmin) / (vmax - vmin) > 0.6
        ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=size, color=INK if light else "white",
                fontweight="bold" if final else "normal", fontstyle="normal" if final else "italic")

    def border(ax: Any, x: float, y: float, w: float = 1.0, h: float = 1.0) -> None:
        ax.add_patch(plt.Rectangle((x - w / 2 + 0.06 * w, y - h / 2 + 0.06 * h), 0.88 * w, 0.88 * h, fill=False,
                                   edgecolor=MARK_RED, linewidth=0.7, zorder=3))

    for k, (ax, (block, ds, label)) in enumerate(zip(flat, panels)):
        mark = "" if block == MAIN_GRID_BLOCK else comp.mark(block, kinds=("core",))
        status = "Partial" if mark.startswith("PARTIAL") else ("Planned" if mark.startswith("PLANNED") else "")
        M = np.full((len(models), len(NOISE_TYPES)), np.nan)
        for i, m in enumerate(models):
            for j, t in enumerate(NOISE_TYPES):
                c = _cell(cells, m, ds, t, level)
                if c is None or not np.isfinite(c.ret_mean):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=6, color=INK_MUTED)
                    rows.append(dict(dataset=ds, block=block, model=m, condition=t, level=level, variant="", n=0,
                                     retention_pct=float("nan"), retention_ci_pct=float("nan"), seeds="", provisional=True,
                                     status=status or "Complete"))
                    continue
                M[i, j] = 100 * c.ret_mean
                final = int(c.n) >= planned and comp.cell_complete(m, ds, t, level, "")
                value_text(ax, j, i, M[i, j], final)
                if not final:
                    border(ax, j, i)
                rows.append(dict(dataset=ds, block=block, model=m, condition=t, level=level, variant="", n=int(c.n),
                                 retention_pct=M[i, j], retention_ci_pct=100 * _ci(c.ret_ci), seeds=c.seeds,
                                 provisional=not final, status=status or "Complete"))
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(NOISE_TYPES)), [t.capitalize() for t in NOISE_TYPES], rotation=60, ha="right",
                      rotation_mode="anchor", fontsize=5.5)   # 60 degrees: the label boxes of neighbouring columns stay apart
        ax.set_yticks(range(len(models)), [MODEL_ABBR.get(m, MODEL_LABEL[m]) for m in models] if k % ncols == 0 else [""] * len(models),
                      fontsize=6)
        ax.set_xticks(np.arange(-0.5, len(NOISE_TYPES)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
        ax.grid(False)
        ax.grid(which="minor", color="white", linewidth=0.6)   # hairline cell separators
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(label, loc="left", fontsize=6.5, pad=3)
        if status:
            ax.set_title(status, loc="right", fontsize=5.5, color=MARK_RED, fontweight="bold", pad=3)
    for ax in flat[len(panels) + 1:]:
        ax.axis("off")
    # the slot after the last panel: colour bar and key (no data)
    key = flat[len(panels)]
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    key.set_xticks([])
    key.set_yticks([])
    key.grid(False)
    key.patch.set_alpha(0)
    for sp in key.spines.values():
        sp.set_visible(False)
    cax = key.inset_axes([0.06, 0.88, 0.88, 0.07])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1.5)
    cb.set_ticks([70, 80, 90, 100])
    key.text(0.5, 0.66, "Retention (% of clean\ntest mIoU), mean over seeds", ha="center", va="center", fontsize=5.5,
             color=INK, linespacing=1.15)
    w, h = 0.17, 0.13
    # a key entry only for a cell state that occurs in the figure (final, provisional, without a run)
    seen = {(not r["provisional"], r["n"] == 0) for r in rows}
    entries = [(text, final, empty) for text, final, empty in ((f"{planned} seeds or more", True, False),
               (f"Fewer than {planned} seeds", False, False), ("No run yet", False, True)) if (final, empty) in seen]
    for y, (text, final, empty) in zip((0.37, 0.20, 0.03), entries):
        v = 88.0
        key.add_patch(plt.Rectangle((0.06, y), w, h, facecolor=CELL_EMPTY if empty else cmap((v - vmin) / (vmax - vmin)),
                                    edgecolor="none"))
        if empty:
            key.text(0.06 + w / 2, y + h / 2, "–", ha="center", va="center", fontsize=6, color=INK_MUTED)
        else:
            value_text(key, 0.06 + w / 2, y + h / 2, v, final)
            if not final:
                border(key, 0.06 + w / 2, y + h / 2, w, h)
        key.text(0.06 + w + 0.05, y + h / 2, text, ha="left", va="center", fontsize=5.5, color=INK)
    return fig, pd.DataFrame(rows)


# ------------------------------------------------------------------ CLI

def _load_worst(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    return {ds: (v if isinstance(v, str) else v.get("ranking", [None])[0]) for ds, v in d.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=Path, default=Path("results/analysis/tables"))
    ap.add_argument("--results", type=Path, default=Path("results/ours"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/figures"))
    ap.add_argument("--worst", type=Path, default=Path("results/decisions/worst_noise.json"))
    ap.add_argument("--masks", type=Path, default=Path("configs/masks"))
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    ap.add_argument("--no-examples", action="store_true", help="skip the noise-example figure (needs the datasets)")
    args = ap.parse_args(argv)
    cells = pd.read_csv(args.tables / "cells.csv", keep_default_na=False, na_values=[""])
    cells["variant"] = cells["variant"].fillna("")
    paired = pd.read_csv(args.tables / "paired.csv", keep_default_na=False, na_values=[""])
    paired["variant"] = paired["variant"].fillna("")
    worst = _load_worst(args.worst)
    comp = Completeness.load(args.tables)   # which blocks are finished: PARTIAL / PLANNED marks on the later figures
    written: list[Path] = []
    skipped: list[str] = []
    written += _emit(fig_drop_by_type(cells), args.out, "drop_by_type")
    written += _emit(fig_retention_heatmap(cells), args.out, "retention_heatmap")
    written += _emit(fig_retention_heatmap(cells, layout="column"), args.out, "retention_heatmap_col")
    written += _emit(fig_effective_robustness(cells), args.out, "effective_robustness")
    # the same two views with all nine encoders (extended set; the figures above stay on the core models)
    written += _emit(fig_retention_heatmap(cells, models=ALL_ENCODERS, layout="column"), args.out, "retention_heatmap_col_all")
    written += _emit(fig_retention_heatmap(cells, models=ALL_ENCODERS), args.out, "retention_heatmap_all")
    written += _emit(fig_effective_robustness(cells, models=ALL_ENCODERS), args.out, "effective_robustness_all")
    # N7-N15 heads, N14, N12, the D blocks
    written += _emit(fig_decoder_heads(paired, comp=comp), args.out, "fig_decoder_heads")
    written += _emit(fig_mitigation(paired, comp=comp), args.out, "fig_n14_mitigation")
    written += _emit(fig_lr_level(paired, comp=comp), args.out, "fig_n12_lr")
    written += _emit(fig_real_noise(paired, comp=comp), args.out, "fig_ext_real_noise")
    written += _emit(fig_ext_synthetic(paired, comp=comp), args.out, "fig_ext_synthetic")
    written += _emit(fig_datasets_heatmap(cells, comp=comp), args.out, "fig_datasets_heatmap")   # nine datasets
    if worst:
        written += _emit(fig_memorisation(paired, args.results, worst), args.out, "memorisation_dinov3")
        written += _emit(fig_frozen_vs_full(cells, worst), args.out, "frozen_vs_full")
        written += _emit(fig_clean25_vs_noisy(cells, worst), args.out, "clean25_vs_noisy")
    else:
        skipped.append(f"memorisation / A3 / A4 panels: no worst-type file at {args.worst}")
    if args.no_examples:
        skipped.append("noise_examples: --no-examples")
    else:
        try:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
            data = noise_examples_data(args.masks, args.configs)
            written += _emit(fig_noise_examples(data), args.out, "noise_examples")
        except Exception as e:  # noqa: BLE001 - datasets/masks are optional on analysis machines
            skipped.append(f"noise_examples: {type(e).__name__}: {e}")
    for s in skipped:
        print("skipped:", s)
    print(f"wrote {len(written)} files to {args.out}")
    return 0


def _emit(fig_and_data: tuple[Any, pd.DataFrame], out: Path, name: str) -> list[Path]:
    fig, data = fig_and_data
    return _save(fig, out, name, data)


if __name__ == "__main__":
    raise SystemExit(main())
