"""Experimental IED-Profiling (inflamed / excluded / desert) from H-Plot cell outputs."""

from __future__ import annotations

from pathlib import Path

import click

from ..insightlib.iedp_generation import THRESHOLD_NAMES
from ..insightlib.iedp_generation import IedpSettings
from ..insightlib.iedp_generation import ThresholdSettings
from ..insightlib.iedp_generation import iedp_cohort
from ..insightlib.iedp_generation import iedp_slide
from ..insightlib.insight_helpers import build_slide_mpp_lookup
from ..uri_path import URIPath
from ..uri_path import URIPathType
from ..wsi import get_avg_mpp
from ._meta import write_runtime_metadata
from ._paths import default_storage_kwargs
from ._paths import ensure_input_directory
from ._paths import list_analysis_slides

_STORAGE_KWARGS = default_storage_kwargs()


@click.command()
@click.option(
    "-o",
    "--results-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    required=True,
    help="Results directory containing patch metadata and H-Plot cell outputs.",
)
@click.option(
    "--max-neighbor-distance",
    default=26.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
    help="Maximum Delaunay edge length in µm; must match H-Plot.",
)
@click.option(
    "--k",
    default=2,
    type=click.IntRange(min=1),
    show_default=True,
    help="Neighborhood hops; must match H-Plot.",
)
@click.option(
    "--n",
    default=12,
    type=click.IntRange(min=1),
    show_default=True,
    help="Minimum number of neighborhood cells; must match H-Plot.",
)
@click.option(
    "--r",
    default=0.59,
    type=click.FloatRange(min=0, max=1),
    show_default=True,
    help="Minimum base-cell fraction; must match H-Plot.",
)
@click.option(
    "--target-types",
    multiple=True,
    help="Cell types counted as immune targets (repeatable). Defaults to the "
    "H-Plot target types.",
)
@click.option(
    "--bandwidth-um",
    default=10.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
    help="Gaussian KDE bandwidth in µm.",
)
@click.option(
    "--grid-spacing-um",
    default=5.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
    help="KDE grid spacing in µm.",
)
@click.option(
    "--step-um",
    default=5.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
    help="RK4 integration step in µm.",
)
@click.option(
    "--support-um",
    default=40.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
    help="Maximum distance from a path node to a detected cell, in µm.",
)
@click.option(
    "--inside-um",
    default=None,
    type=click.FloatRange(min=0, min_open=True),
    help="Maximum path length traced into the base region, in µm. By default "
    "paths are unlimited and end at the base-cell density maximum (or a loop).",
)
@click.option(
    "--outside-um",
    default=None,
    type=click.FloatRange(min=0, min_open=True),
    help="Maximum path length traced out of the base region, in µm. By default "
    "paths are unlimited and stop at a natural endpoint (such as a density "
    "minimum, loop, or support boundary).",
)
@click.option(
    "--outside-coast-ratio",
    default=None,
    type=click.FloatRange(min=0, min_open=True),
    help="Outward paths only: where the base-cell KDE gradient falls below this "
    "fraction of its value at the anchor, keep the previous heading instead of "
    "stopping, until a hard limit (no cells within --support-um, image edge, "
    "--outside-um) or another base-cell cluster ahead. Off by default.",
)
@click.option(
    "--profile-spacing-um",
    default=10.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
    help="Spacing in µm of the neighborhood samples along each path.",
)
@click.option(
    "--anchor-spacing-um",
    default=25.0,
    type=click.FloatRange(min=0, min_open=True),
    show_default=True,
    help="Border cells are thinned to one per grid cell of this size, in µm.",
)
@click.option(
    "--max-anchors",
    default=500,
    type=click.IntRange(min=1),
    show_default=True,
    help="Maximum number of border anchors per slide.",
)
@click.option(
    "--n-permutations",
    default=20,
    type=click.IntRange(min=1),
    show_default=True,
    help="Label permutations per slide for the null model.",
)
@click.option(
    "--min-cells",
    default=5,
    type=click.IntRange(min=1),
    show_default=True,
    help="Minimum non-base cells on each side for an anchor to be labelled.",
)
@click.option(
    "--q-high",
    default=0.95,
    type=click.FloatRange(min=0, max=1, min_open=True, max_open=True),
    show_default=True,
    help="Null quantile for tau_I and tau_E.",
)
@click.option(
    "--q-mid",
    default=0.5,
    type=click.FloatRange(min=0, max=1, min_open=True, max_open=True),
    show_default=True,
    help="Null quantile for tau_D.",
)
@click.option(
    "--n-boot",
    default=200,
    type=click.IntRange(min=0),
    show_default=True,
    help="Patient-bootstrap replicates for threshold confidence intervals.",
)
@click.option(
    "--patient-map",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="CSV with columns slide_id and patient. Thresholds weight patients "
    "equally; without a map every slide is its own patient.",
)
@click.option(
    "--thresholds",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON with tau_I, tau_E and tau_D (e.g. a previous thresholds.json) "
    "to apply instead of calibrating on this cohort.",
)
@click.option(
    "--seed",
    default=42,
    type=click.IntRange(min=0),
    show_default=True,
    help="Random seed for anchor sampling, permutations and the bootstrap.",
)
@click.option(
    "--device",
    default="cpu",
    show_default=True,
    help="Torch device for path tracing, e.g. cpu or cuda:0.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    show_default=True,
    help="Recompute existing per-slide IED-Profiling outputs.",
)
def iedp(
    *,
    results_dir: URIPath,
    max_neighbor_distance: float,
    k: int,
    n: int,
    r: float,
    target_types: tuple[str, ...],
    bandwidth_um: float,
    grid_spacing_um: float,
    step_um: float,
    support_um: float,
    inside_um: float | None,
    outside_um: float | None,
    outside_coast_ratio: float | None,
    profile_spacing_um: float,
    anchor_spacing_um: float,
    max_anchors: int,
    n_permutations: int,
    min_cells: int,
    q_high: float,
    q_mid: float,
    n_boot: int,
    patient_map: Path | None,
    thresholds: Path | None,
    seed: int,
    device: str,
    overwrite: bool,
) -> None:
    """Label H-Plot border points as inflamed, excluded or desert (IED-Profiling).

    Run H-Plot first and supply the same graph/region settings.  Anchors on the
    base-region border are traced into and out of the base region along the
    base-cell density; target and non-base cells are counted on each side.
    Each anchor gets local I/E/D scores and an I/E/D/M/U label;
    each slide gets Global-IED scores (mean local scores) and labels (label
    fractions).  Thresholds come from a label-permutation null pooled over all
    slides, never from outcomes.  Excluded is defined by CD8 T cells: with an H&E lymphocyte
    or inflammatory target, E measures a lymphocyte gradient, not CD8 exclusion.

    \b
    Outputs under iedp-outputs-csv/:
      anchors/<slide>.csv    per-anchor side counts and path terminations
      null/<slide>.csv       per-permutation target counts (null model)
      profiles/<slide>.csv   neighborhood class counts along each path
      metadata/<slide>.json  input/settings and output checksums
      thresholds.json        tau_I, tau_E, tau_D (with bootstrap CIs)
      anchor_labels.csv      local I/E/D_score and I/E/D/M/U label
      slide_summary.csv      per-slide global_I/E/D_score, global_I/E/D/M_label
                             (label fractions) and global_label (majority)
      patient_summary.csv    the same, averaged over each patient's slides
    """
    ensure_input_directory(results_dir, "--results-dir")
    hplot_cells = results_dir / "hplot-outputs-csv" / "cells"
    if not hplot_cells.exists():
        raise click.ClickException(
            "H-Plot cell outputs were not found. Run `wsinsight hplot` first."
        )
    slides = list_analysis_slides(results_dir)
    if len({slide.stem for slide in slides}) != len(slides):
        raise click.ClickException(
            "Slide names must be unique within the results directory."
        )
    try:
        settings = IedpSettings(
            max_neighbor_distance_um=max_neighbor_distance,
            k=k,
            n=n,
            r=r,
            bandwidth_um=bandwidth_um,
            grid_spacing_um=grid_spacing_um,
            step_um=step_um,
            support_um=support_um,
            inside_um=inside_um,
            outside_um=outside_um,
            outside_coast_ratio=outside_coast_ratio,
            profile_spacing_um=profile_spacing_um,
            anchor_spacing_um=anchor_spacing_um,
            max_anchors=max_anchors,
            n_permutations=n_permutations,
            target_types=tuple(target_types),
            seed=seed,
        )
        cohort_settings = ThresholdSettings(
            min_cells=min_cells, q_high=q_high, q_mid=q_mid, n_boot=n_boot, seed=seed
        )
        spacing = build_slide_mpp_lookup(results_dir)
        profiled = []
        for slide in slides:
            mpp = spacing.get(slide.stem)
            if mpp is None:
                mpp = spacing.get(str(slide))
            if mpp is None:
                mpp = get_avg_mpp(str(slide))
            counts = iedp_slide(
                results_dir,
                slide.stem,
                mpp,
                settings,
                overwrite=overwrite,
                device=device,
            )
            profiled.append(slide.stem)
            click.echo(f"{slide.stem}: {counts['anchors']} border anchors profiled.")
        calibrated = iedp_cohort(
            results_dir,
            profiled,
            cohort_settings,
            patient_map=patient_map,
            thresholds=thresholds,
        )
    except (ValueError, KeyError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        "Thresholds: "
        + ", ".join(f"{name}={calibrated[name]:.3f}" for name in THRESHOLD_NAMES)
    )
    write_runtime_metadata(
        results_dir, "iedp", params=click.get_current_context().params
    )
    click.secho("\nIED-Profiling completed successfully.\n", fg="green")
