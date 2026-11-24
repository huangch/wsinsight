"""Exploratory MCXAE factors of slide-by-cell-type bounding-box distributions.

Run with ``python -m wsinsight.factors --help``. This optional, CPU-only analysis
does not read slide pixels or modify existing inference results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from mcxae import MCXAE
    from mcxae.interpretation import FactorReport

MEASURES = ("width", "height", "box_area", "aspect_ratio")
STATISTICS = ("q10", "median", "q90", "std")
FEATURES = tuple(f"{name}_{stat}" for name in MEASURES for stat in STATISTICS)
CATEGORIES = ("common", "partially_shared", "class_enriched", "uncertain", "inactive")


def summarize_cells(path: Path, min_cells: int = 20) -> pd.DataFrame:
    """One observation per existing cell type per slide; probabilities are excluded."""
    if min_cells < 2:
        raise ValueError("min_cells must be at least 2.")
    cells = pd.read_csv(path, usecols=["width", "height", "classification"])
    sizes = cells[["width", "height"]].to_numpy(dtype=float)
    if not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError(f"{path}: bounding-box sizes must be finite and positive.")
    labels = cells["classification"]
    if labels.isna().any() or labels.astype(str).str.strip().eq("").any():
        raise ValueError(f"{path}: missing cell classifications.")
    rows = []
    for label, group in cells.groupby("classification", sort=True):
        if len(group) < min_cells:
            continue
        width = group["width"].to_numpy(dtype=float)
        height = group["height"].to_numpy(dtype=float)
        measurements = (width, height, width * height, width / height)
        row: dict[str, Any] = {
            "slide": path.stem,
            "cell_type": str(label),
            "n_cells": len(group),
        }
        for name, values in zip(MEASURES, measurements, strict=True):
            q10, median, q90 = np.quantile(values, [0.1, 0.5, 0.9])
            for stat, value in zip(
                STATISTICS, (q10, median, q90, values.std()), strict=True
            ):
                row[f"{name}_{stat}"] = float(value)
        rows.append(row)
    return pd.DataFrame(rows, columns=["slide", "cell_type", "n_cells", *FEATURES])


def prepare_data(
    table: pd.DataFrame, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Hold out entire slides and fit log-standardisation on training rows only."""
    if table["slide"].nunique() < 10:
        raise ValueError("At least 10 slides are required for held-out analysis.")
    if table["cell_type"].nunique() < 2:
        raise ValueError("At least two cell types are required.")
    x = table[list(FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Summary features must be finite and nonnegative.")
    split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    train, test = next(split.split(x, groups=table["slide"]))
    classes = set(table["cell_type"])
    if set(table.iloc[train]["cell_type"]) != classes:
        raise ValueError("Some cell types are absent from training; need more slides.")
    heldout_counts = table.iloc[test]["cell_type"].value_counts()
    if any(heldout_counts.get(label, 0) < 5 for label in classes):
        raise ValueError("Each cell type needs at least five held-out slides.")
    scaler = StandardScaler().fit(np.log1p(x[train]))
    return scaler.transform(np.log1p(x)).astype(np.float32), train, test, scaler


def factor_summary(
    model: MCXAE, report: FactorReport
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Count only open gates; strict single-class exclusivity is a separate subset."""
    active = np.asarray(model.active_components_, dtype=bool)
    rows = pd.DataFrame(report.summary())
    unknown_categories = sorted(set(rows["category"]) - set(CATEGORIES))
    if unknown_categories:
        raise ValueError(f"Unknown MCXAE factor categories: {unknown_categories}")
    rows["gate_active"] = active
    rows["gate_open_probability"] = model.gate_open_probability_
    rows["exclusive_upper_bound"] = report.exclusive_upper_bound
    rows["strict_single_class_exclusive"] = (
        rows["gate_active"]
        & rows["category"].eq("class_enriched")
        & rows["strict_exclusive_evidence"]
    )
    counts = {
        category: int((rows["gate_active"] & rows["category"].eq(category)).sum())
        for category in CATEGORIES
    }
    counts["strict_single_class_exclusive"] = int(
        rows["strict_single_class_exclusive"].sum()
    )
    counts["gate_active"] = int(active.sum())
    counts["gate_closed"] = int((~active).sum())
    return rows, counts


def _heatmap(
    values: np.ndarray,
    rows: list[str],
    columns: list[str],
    title: str,
    color_label: str,
    output: Path,
    signed: bool = False,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(max(8, len(columns) * 0.62), max(3.5, len(rows) * 0.32))
    )
    if values.size:
        limit = max(float(np.max(np.abs(values))), 1e-8)
        image = ax.imshow(
            values,
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r" if signed else "viridis",
            vmin=-limit if signed else 0,
            vmax=limit,
        )
        ax.set_xticks(np.arange(len(columns)), columns, rotation=65, ha="right")
        ax.set_yticks(np.arange(len(rows)), rows)
        fig.colorbar(image, ax=ax, label=color_label)
    else:
        ax.text(0.5, 0.5, "No active factors selected", ha="center", va="center")
        ax.set_axis_off()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_analysis(
    input_dir: Path,
    output_dir: Path,
    *,
    max_components: int = 32,
    epochs: int = 300,
    min_cells: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit automatic capacity, characterize held-out factors and persist heatmaps."""
    import torch
    from mcxae import MCXAE

    if max_components < 2 or epochs < 1:
        raise ValueError("max_components must be >= 2 and epochs must be positive.")
    if min_cells < 2:
        raise ValueError("min_cells must be at least 2.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {output_dir}")
    paths = sorted(input_dir.glob("*.csv"))
    if not paths:
        raise ValueError(f"No cell CSV files in {input_dir}")
    summaries = []
    sources = []
    for path in paths:
        print(f"Summarizing {path.name}", flush=True)
        # Hash first; reject concurrent source changes instead of misreporting provenance.
        before = path.stat()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        summary = summarize_cells(path, min_cells)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Input changed during analysis: {path}")
        summaries.append(summary)
        sources.append(
            {
                "path": str(path.resolve()),
                "sha256": digest,
                "eligible_cell_types": len(summary),
            }
        )
    table = pd.concat(summaries, ignore_index=True)
    x, train, test, scaler = prepare_data(table, seed)
    y = table["cell_type"].to_numpy()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = MCXAE(
            n_components="auto",
            max_components=max_components,
            non_negative="latent",
            decoder_type="linear",
            mode="instance",
            hidden_dims=(64,),
            max_epochs=epochs,
            random_state=seed,
            device="cpu",
        ).fit(x[train], y[train])
        report = model.characterize_factors(x[test], y[test], random_state=seed)
        factors, counts = factor_summary(model, report)
        scores = model.transform(x)
        heldout_r2 = float(model.score(x[test]))
        if not np.isfinite(scores).all() or not np.isfinite(heldout_r2):
            raise RuntimeError(
                "MCXAE produced non-finite scores or held-out R-squared."
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(output_dir / "model"))
    finally:
        torch.set_num_threads(previous_threads)
    table["split"] = "train"
    table.loc[test, "split"] = "heldout"
    table.to_csv(output_dir / "input_features.csv", index=False)
    factors.to_csv(output_dir / "factor_report.csv", index=False)
    np.savez_compressed(
        output_dir / "heldout_evidence.npz",
        classes=report.classes,
        n_units=report.n_units,
        prevalence=report.prevalence,
        prevalence_low=report.prevalence_low,
        prevalence_high=report.prevalence_high,
        mean_evidence=report.mean_evidence,
        effect_size=report.effect_size,
        p_adjusted=report.p_adjusted,
        enriched=report.enriched,
        exclusive_upper_bound=report.exclusive_upper_bound,
    )
    factor_names = [f"F{i:02d}" for i in range(scores.shape[1])]
    score_table = table[["slide", "cell_type", "split"]].copy()
    score_table[factor_names] = scores
    score_table.to_csv(output_dir / "factor_scores.csv", index=False)
    active = np.flatnonzero(model.active_components_)
    order = {category: index for index, category in enumerate(CATEGORIES)}
    active = np.array(
        sorted(active, key=lambda i: (order[report.categories[i]], i)), dtype=int
    )
    labels = [f"{factor_names[i]} ({report.categories[i]})" for i in active]
    pd.DataFrame(report.prevalence, index=report.classes, columns=factor_names).to_csv(
        output_dir / "heldout_prevalence.csv", index_label="cell_type"
    )
    pd.DataFrame(model.components_, index=factor_names, columns=FEATURES).to_csv(
        output_dir / "decoder_loadings.csv", index_label="factor"
    )
    _heatmap(
        report.prevalence[:, active],
        list(report.classes),
        labels,
        "Held-out cell types x automatically selected factors",
        "Slide prevalence",
        output_dir / "class_factor_heatmap.png",
    )
    _heatmap(
        model.components_[active],
        labels,
        list(FEATURES),
        "Factor loadings on log-standardized box morphology",
        "Signed linear decoder weight",
        output_dir / "feature_loadings_heatmap.png",
        signed=True,
    )
    heldout = score_table.iloc[test].sort_values(["cell_type", "slide"])
    scaled_scores = heldout[factor_names].to_numpy() / np.maximum(
        np.sqrt((scores[train] ** 2).mean(axis=0)), 1e-8
    )
    _heatmap(
        scaled_scores[:, active],
        [f"{r.cell_type} | {r.slide}" for r in heldout.itertuples()],
        labels,
        "Held-out slide/cell-type factor activations",
        "Activation / training RMS",
        output_dir / "sample_factor_heatmap.png",
    )
    result: dict[str, Any] = {
        "counts": counts,
        "heldout_reconstruction_r2": heldout_r2,
        "n_slides": int(table["slide"].nunique()),
        "n_observations": len(table),
        "n_train": len(train),
        "n_heldout": len(test),
        "heldout_units_per_class": dict(
            zip(report.classes.tolist(), report.n_units.tolist(), strict=True)
        ),
        "max_components": max_components,
        "epochs": epochs,
        "seed": seed,
        "capacity_at_ceiling": counts["gate_active"] == max_components,
        "features": list(FEATURES),
        "classes": report.classes.tolist(),
        "preprocessing": {
            "transform": "log1p then training-only StandardScaler",
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "characterization_parameters": report.params,
        "model_parameters": model.get_params(),
        "versions": {
            name: version(name)
            for name in ("mcxae", "numpy", "pandas", "torch", "scikit-learn")
        },
        "sources": sources,
        "limitations": [
            "Exploratory cell-type-associated box morphology, not clinical-group discovery.",
            "Cell labels come from the inference model and are not independent ground truth.",
            "Area and aspect ratio are derived from width and height, not independent measurements.",
            "Dimensions are in pixels; differing slide resolutions can confound results.",
            "Splits use slides, not patients: patient identifiers were not supplied.",
            "Class enrichment is not strict exclusivity; insufficient evidence stays uncertain.",
            "Auto capacity is gated within a ceiling, not a proven optimal factor count.",
            "Heatmaps describe distributions, not spatial overlays on slide images.",
        ],
    }
    with (output_dir / "summary.json").open("w") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-components", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--min-cells", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        result = run_analysis(**vars(args))
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"MCXAE analysis failed: {exc}\n")
    print(
        json.dumps(
            {
                "counts": result["counts"],
                "heldout_reconstruction_r2": result["heldout_reconstruction_r2"],
                "output_dir": str(args.output_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
