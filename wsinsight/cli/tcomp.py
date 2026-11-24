"""Standalone CLI for triad composition (tcomp) analysis over WSInsight outputs.

For each Delaunay triad (triangle), ``wsinsight tcomp`` builds the dual graph
of the Delaunay triangulation (vertex-shared adjacency), computes k-hop
neighbors at the triad level, and records the triad-type composition of each
triad's local neighborhood, alongside per-triad geometric features.
"""

from __future__ import annotations

import click

from ..insightlib.insight_helpers import build_slide_mpp_lookup
from ..insightlib.tcomp_generation import tcomp_generation
from ..uri_path import URIPath
from ..uri_path import URIPathType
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
    help=(
        "Directory holding WSInsight inference outputs.  Must contain a "
        "``model-outputs-csv/`` subdirectory produced by ``wsinsight infer`` or "
        "``wsinsight run``."
    ),
)
@click.option(
    "--max-edge",
    "tcomp_max_edge",
    default=25.0,
    type=click.FloatRange(min=0),
    show_default=True,
    help="Maximum triad edge length (µm); triads whose longest edge exceeds this are dropped.",
)
@click.option(
    "--k",
    "tcomp_k",
    default=2,
    type=click.IntRange(min=1),
    show_default=True,
    help="Number of hops that define the triad-level neighborhood radius (k-hop on the dual graph).",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    show_default=True,
    help="Recompute and overwrite existing per-slide tcomp outputs.",
)
@click.option(
    "--num-workers",
    default=8,
    show_default=True,
    type=click.IntRange(min=1),
    help="Number of slides to process concurrently.",
)
@click.option(
    "--no-neighborhood",
    "no_neighborhood",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Skip dual-graph construction and k-hop aggregation.  Output one row per "
        "Delaunay triad with geometry, cell types, triad type, and a ``centroid_region`` "
        "column (derived from per-vertex ``region_prob_*`` columns).  Much faster; "
        "no ``neighborhood_*`` columns are written."
    ),
)
@click.option(
    "--compression",
    "tcomp_compression",
    type=click.Choice(["none", "gzip"], case_sensitive=False),
    default="none",
    show_default=True,
    help=(
        "Compression for CSV outputs (csv format only): 'none' writes <slide_id>.csv, "
        "'gzip' writes <slide_id>.csv.gz (~6x smaller). Existing "
        "outputs in either format are skipped unless --overwrite is given."
    ),
)
@click.option(
    "--format",
    "tcomp_format",
    type=click.Choice(["csv", "h5ad"], case_sensitive=False),
    default="csv",
    show_default=True,
    help=(
        "Per-slide output format: 'csv' writes tcomp-outputs-csv/<slide_id>.csv[.gz]; "
        "'h5ad' writes tcomp-outputs-h5ad/<slide_id>.h5ad (AnnData: X = neighborhood "
        "proportions, layers['counts'] = counts, obs = remaining columns)."
    ),
)
def tcomp(
    *,
    results_dir: URIPath,
    tcomp_max_edge: float = 25.0,
    tcomp_k: int = 2,
    overwrite: bool = False,
    num_workers: int = 8,
    no_neighborhood: bool = False,
    tcomp_compression: str = "none",
    tcomp_format: str = "csv",
) -> None:
    """Compute triad-level neighborhood composition for WSInsight inference outputs.

    For every Delaunay triad (triangle of three cells), the k-hop neighboring
    triads are collected from the dual graph and the proportion of each triad
    type in that neighborhood is recorded, together with per-triad geometric
    features (area, perimeter, regularity, max edge length).

    \b
    Outputs written to <results-dir>/:
      tcomp-outputs-csv/<slide_id>.csv[.gz]   (--format csv)
      tcomp-outputs-h5ad/<slide_id>.h5ad   (--format h5ad)
                                         per-triad neighborhood composition
    """

    if tcomp_format.lower() == "h5ad" and tcomp_compression.lower() != "none":
        raise click.UsageError("--compression is only supported with --format csv.")
    ensure_input_directory(results_dir, "--results-dir")
    slide_paths = list_analysis_slides(results_dir)

    model_output_dir = results_dir / "model-outputs-csv"
    if not model_output_dir.exists():
        raise click.ClickException(
            "The 'model-outputs-csv' directory was not found in the results directory. "
            "Run 'wsinsight infer' or 'wsinsight run' first."
        )

    click.secho("\nRunning triad composition (tcomp) analysis.\n", fg="green")

    failed = tcomp_generation(
        wsi_dir=None,
        slide_paths=slide_paths,
        results_dir=results_dir,
        max_edge_um=tcomp_max_edge,
        tcomp_k=tcomp_k,
        num_workers=num_workers,
        slide_mpp_lookup=build_slide_mpp_lookup(results_dir),
        overwrite=overwrite,
        no_neighborhood=no_neighborhood,
        compression=tcomp_compression,
        output_format=tcomp_format,
    )

    if failed:
        click.secho(f"\ntcomp failed for {len(failed)} slide(s):", fg="yellow")
        click.secho("\n".join(failed), fg="yellow")
    else:
        click.secho("\ntcomp completed successfully.\n", fg="green")

    write_runtime_metadata(
        results_dir,
        "tcomp",
        params=click.get_current_context().params,
    )
