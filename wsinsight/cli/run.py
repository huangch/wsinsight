"""Combined CLI entry point for WSInsight patch extraction and inference runs.

`wsinsight run` enumerates slides once, launches the patch stage, then funnels the
same arguments into the inference/export stage so users can process cohorts with a
single command.

**Completeness guarantee**: On rerun, if any requested slide is missing a patch or
inference output, the missing artifact is automatically recovered. Progress counts
reflect the requested work, not just existing files.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import List

import click
import tqdm

from ..cancel import raise_if_cancelled
from ..export_helpers import build_export_csvs
from ..modellib.models import registered_model_names
from ..qupath import make_qupath_project
from ..uri_path import URIPath
from ..uri_path import URIPathType
from ..write_geojson import write_geojsons
from ..write_h5ad import write_h5ads
from ..write_omecsv import write_omecsvs
from ._meta import write_runtime_metadata
from ._paths import default_storage_kwargs
from .agg import agg as agg_command
from .ecomp import ecomp as ecomp_command
from .hplot import hplot as hplot_command
from .infer import DEFAULT_STITCH_WORKERS as _DEFAULT_STITCH_WORKERS
from .infer import _print_command_line_arguments
from .infer import infer as infer_command
from .ncomp import ncomp as ncomp_command
from .niche import _DEFAULT_LEIDEN_RESOLUTIONS as _NICHE_DEFAULT_LEIDEN
from .niche import FLOAT_LIST as _NICHE_LEIDEN_LIST
from .niche import niche as niche_command
from .patch import patch as patch_command
from .sptx_import import sptx_import as import_command
from .tcomp import tcomp as tcomp_command

_STORAGE_KWARGS = default_storage_kwargs()

# Empty when the zoo registry is unreachable; --model then accepts free text so
# that --zoo-model-dir, which needs no registry, still works offline.
_ZOO_MODEL_NAMES = registered_model_names()


# --- Completeness reconciliation helpers -------------------------------------


@dataclass
class SlideStatus:
    """Tracks per-slide completion status across pipeline stages."""

    requested: set[str] = field(default_factory=set)
    existing_patches: set[str] = field(default_factory=set)
    existing_csvs: set[str] = field(default_factory=set)
    patched_this_run: set[str] = field(default_factory=set)
    inferred_this_run: set[str] = field(default_factory=set)

    @property
    def missing_patches(self) -> set[str]:
        return self.requested - self.existing_patches

    @property
    def needs_inference(self) -> set[str]:
        """Slides that have patches but no CSV."""
        return self.existing_patches - self.existing_csvs

    @property
    def completed(self) -> set[str]:
        """Slides that have both patch and CSV."""
        return self.existing_patches & self.existing_csvs

    @property
    def failed_patch(self) -> set[str]:
        """Slides we tried to patch but still have no patch file."""
        return self.patched_this_run - self.existing_patches

    @property
    def failed_infer(self) -> set[str]:
        """Slides we tried to infer but still have no CSV."""
        return self.inferred_this_run - self.existing_csvs


def _scan_existing_artifacts(
    slide_paths: list[URIPath],
    results_dir: URIPath,
) -> SlideStatus:
    """Scan results_dir and determine per-slide completion status.

    Returns a SlideStatus with requested stems and existing patch/csv stems.
    """
    status = SlideStatus()
    status.requested = {p.stem for p in slide_paths}

    patches_dir = results_dir / "patches"
    if patches_dir.exists():
        status.existing_patches = {
            p.stem
            for p in patches_dir.iterdir(files_only=True)
            if p.suffix.lower() == ".h5"
        }

    csv_dir = results_dir / "model-outputs-csv"
    if csv_dir.exists():
        status.existing_csvs = {
            p.stem
            for p in csv_dir.iterdir(files_only=True)
            if p.suffix.lower() == ".csv"
        }

    return status


def _log_reconciliation_summary(status: SlideStatus, stage: str = "final") -> None:
    """Log a clear summary of pipeline completeness."""
    n_requested = len(status.requested)
    n_completed = len(status.completed)
    missing_patch = status.missing_patches
    missing_csv = status.needs_inference

    if stage == "pre-patch":
        click.echo("\n" + "=" * 60)
        click.secho("Pipeline Status (before patching)", fg="cyan", bold=True)
        click.echo("=" * 60)
        click.echo(f"  Requested slides:    {n_requested}")
        click.echo(f"  Existing patches:    {len(status.existing_patches)}")
        click.echo(f"  Existing CSVs:       {len(status.existing_csvs)}")
        if missing_patch:
            click.secho(f"  Need patching:       {len(missing_patch)}", fg="yellow")
        if missing_csv:
            click.echo(f"  Need inference:      {len(missing_csv)}")
        click.echo("=" * 60 + "\n")

    elif stage == "post-patch":
        if status.patched_this_run:
            click.echo(f"\n  Patched this run: {len(status.patched_this_run)}")
        failed = status.failed_patch
        if failed:
            click.secho(
                f"\n  WARNING: {len(failed)} slide(s) failed patching:", fg="red"
            )
            for stem in sorted(failed)[:10]:
                click.echo(f"    - {stem}")
            if len(failed) > 10:
                click.echo(f"    ... and {len(failed) - 10} more")

    elif stage == "post-infer":
        if status.inferred_this_run:
            click.echo(f"\n  Inferred this run: {len(status.inferred_this_run)}")
        failed = status.failed_infer
        if failed:
            click.secho(
                f"\n  WARNING: {len(failed)} slide(s) failed inference:", fg="red"
            )
            for stem in sorted(failed)[:10]:
                click.echo(f"    - {stem}")
            if len(failed) > 10:
                click.echo(f"    ... and {len(failed) - 10} more")

    elif stage == "final":
        click.echo("\n" + "=" * 60)
        click.secho("Pipeline Summary", fg="cyan", bold=True)
        click.echo("=" * 60)
        click.echo(f"  Requested slides:    {n_requested}")
        click.echo(f"  Completed (patch+csv): {n_completed}")

        if status.patched_this_run:
            click.echo(f"  Patched this run:    {len(status.patched_this_run)}")
        if status.inferred_this_run:
            click.echo(f"  Inferred this run:   {len(status.inferred_this_run)}")

        all_failed = status.missing_patches | (
            status.existing_patches - status.existing_csvs
        )
        if all_failed:
            click.secho(f"  Still incomplete:    {len(all_failed)}", fg="red")
            for stem in sorted(all_failed)[:10]:
                has_patch = stem in status.existing_patches
                click.echo(
                    f"    - {stem} (patch={'yes' if has_patch else 'NO'}, csv=NO)"
                )
            if len(all_failed) > 10:
                click.echo(f"    ... and {len(all_failed) - 10} more")
        else:
            click.secho("  All slides completed successfully!", fg="green")
        click.echo("=" * 60 + "\n")


# --- System helpers ----------------------------------------------------------


def _num_cpus() -> int:
    """Get number of CPUs on the system."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - platform dependent
        return os.cpu_count() or 0


def _coerce_number(token: str):
    """Interpret comma-delimited CLI fragments as ints/floats when possible."""
    t = token.strip()
    if re.fullmatch(r"[+-]?\d+", t):
        try:
            return int(t)
        except ValueError:
            pass
    try:
        x = float(t)
        if math.isfinite(x):
            return x
    except ValueError:
        pass
    return t.lower()


def _csv_to_list(_: click.Context, __: click.Parameter, value: Any) -> list[Any]:
    """Parse CLI comma/space separated tokens and coerce numeric substrings."""
    if value is None:
        return []
    if isinstance(value, list):
        tokens = value
    else:
        tokens = [x for x in re.split(r"[,\s]+", str(value).strip()) if x]
    return [_coerce_number(str(x)) for x in tokens]


def _enumerate_slide_paths(wsi_dir: URIPath) -> list[URIPath]:
    """List slide files once so patch + infer reuse the same ordering."""
    from ..wsi import is_slide_file

    wsi_dir = wsi_dir.coerce_image_list()
    if not wsi_dir.exists():
        raise FileNotFoundError(f"Whole slide image directory not found: {wsi_dir}")

    is_list = wsi_dir.scheme == "image-list"
    slide_paths = sorted(
        [
            path
            for path in tqdm.tqdm(
                wsi_dir.iterdir(), desc="Count files in slide directory"
            )
            # An explicit manifest is taken verbatim; a directory is filtered so
            # sidecar files (e.g. Xenium *_outs.zip) never reach the WSI reader.
            if is_list or (path.is_file() and is_slide_file(path))
        ]
    )
    return slide_paths


_PATCH_PARAM_NAMES: tuple[str, ...] = (
    "wsi_dir",
    "slide_paths",
    "results_dir",
    "region_inference_dir",
    "qupath_measurement_detection_dir",
    "qupath_geojson_detection_dir",
    "qupath_geojson_annotation_dir",
    "qupath_detection_patch_size",
    "qupath_spacing_um_px",
    "qupath_annotation_patch_size",
    "qupath_name_as_class",
    "model_name",
    "config",
    "model_path",
    "zoo_model_dir",
    "cache_image_patches",
    "histoqc_dir",
    "seg_thumbsize",
    "seg_median_filter_size",
    "seg_binary_threshold",
    "seg_closing_kernel_size",
    "seg_min_object_size_um2",
    "seg_min_hole_size_um2",
    "patch_overlap_ratio",
    "patch_size_um",
    "patch_size_px",
    "spacing_um_px",
    "overwrite",
)

_INFER_PARAM_NAMES: tuple[str, ...] = (
    "wsi_dir",
    "slide_paths",
    "results_dir",
    "region_inference_dir",
    "qupath_measurement_detection_dir",
    "qupath_geojson_detection_dir",
    "qupath_geojson_annotation_dir",
    "qupath_detection_patch_size",
    "qupath_spacing_um_px",
    "qupath_annotation_patch_size",
    "qupath_name_as_class",
    "model_name",
    "config",
    "model_path",
    "zoo_model_dir",
    "batch_size",
    "num_workers",
    "pin_memory",
    "stitch_workers",
    # "speedup",
    "patch_overlap_ratio",
    "patch_size_um",
    "patch_size_px",
    "overwrite",
)

_HPLOT_PARAM_NAMES: tuple[str, ...] = (
    "results_dir",
    "hplot_max_neighbor_distance",
    "hplot_base_types",
    "hplot_target_types",
    "hplot_k",
    "hplot_n",
    "hplot_r",
    "hplot_range_max",
    "hplot_range_min",
    "hplot_samples_with_valid_range_only",
    "overwrite",
    "num_workers",
)

_NCOMP_PARAM_NAMES: tuple[str, ...] = (
    "results_dir",
    "ncomp_max_neighbor_distance",
    "ncomp_k",
    "ncomp_compression",
    "ncomp_format",
    "overwrite",
    "num_workers",
)

_ECOMP_PARAM_NAMES: tuple[str, ...] = (
    "results_dir",
    "ecomp_max_edge",
    "ecomp_k",
    "ecomp_compression",
    "ecomp_format",
    "overwrite",
    "num_workers",
)

_TCOMP_PARAM_NAMES: tuple[str, ...] = (
    "results_dir",
    "tcomp_max_edge",
    "tcomp_k",
    "tcomp_compression",
    "tcomp_format",
    "overwrite",
    "num_workers",
)

_NICHE_PARAM_NAMES: tuple[str, ...] = (
    "results_dir",
    "niche_hoptimus",
    "niche_hoptimus_only",
    "niche_hoptimus_pca_dim",
    "niche_hoptimus_model_dir",
    "niche_hoptimus_batch_size",
    "niche_clusters",  # param name kept for backward compat with niche_generation()
    "niche_leiden_res",
    "niche_embed_dim",
    "niche_k_hops",
    "niche_max_edge_len_um",
    "niche_max_cell_radius_um",
    "niche_soft",
    "niche_alpha",
    "overwrite",
    "export_geojson",
    "num_workers",
)

_AGG_PARAM_NAMES: tuple[str, ...] = (
    "results_dir",
    "agg_name",
    "agg_types",
    "agg_max_neighbor_distance",
    "agg_k",
    "agg_n",
    "agg_r",
    "agg_min_size",
    "overwrite",
    "num_workers",
)


def _select_kwargs(values: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Subset a locals() dict to the parameters expected by a downstream command."""
    return {name: values[name] for name in keys}


@click.command()
@click.pass_context
@click.option(
    "-i",
    "--wsi-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    required=True,
    help="Directory containing whole slide images, or an image-list:///path/to/filelist.txt"
    " URI pointing to a text file with one slide path per line (blank lines and # comments ignored).",
)
@click.option(
    "-o",
    "--results-dir",
    type=URIPathType(exists=False, **_STORAGE_KWARGS),
    required=True,
    help="Directory to store results. If directory exists, will skip"
    " whole slides for which outputs exist.",
)
@click.option(
    "-r",
    "--region-inference-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    default=None,
    help="Results directory from a prior region-level (patch-based) wsinsight run containing a model-outputs-csv/ folder. Requires --object-based: each detected object is matched to its enclosing region and the region's class probabilities are added as region_prob_* columns in the output.",
)
@click.option(
    "--qupath-measurement-detection-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    default=None,
    help="Directory of QuPath TSV detection-measurement exports (one <slide>.txt per slide"
    " containing 'Centroid X µm', 'Centroid Y µm', classification columns). Patches are"
    " extracted as fixed-size squares centered on each centroid. For GeoJSON detection"
    " exports, use --qupath-geojson-detection-dir instead.",
)
@click.option(
    "--qupath-geojson-detection-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    default=None,
    help="Directory containing geojson files generated by QuPath."
    " Coordinates are full-resolution pixels from the top-left image origin, not microns.",
)
@click.option(
    "--qupath-geojson-annotation-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    default=None,
    help="Directory of annotation GeoJSON in full-resolution pixels. Each patch receives the class covering its center; conflicting classes fail.",
)
@click.option(
    "--qupath-detection-patch-size",
    default=56,
    type=click.IntRange(min=1),
    help="The patch size of the pseudo model generated using QuPath detection files.",
)
@click.option(
    "--qupath-annotation-patch-size",
    default=224,
    type=click.IntRange(min=1),
    help="The patch size of the pseudo model generated using QuPath annotation files.",
)
@click.option(
    "--qupath-spacing-um-px",
    default=0.5,
    type=click.FloatRange(min=0),
    help="The spacing um/px of the pseudo model generated using QuPath annotation/detection files.",
)
@click.option(
    "--qupath-name-as-class",
    is_flag=True,
    default=False,
    show_default=True,
    help="When operating QuPath geojson/detection data, using name as class.",
)
@click.option(
    "-m",
    "--model",
    "model_name",
    type=click.Choice(_ZOO_MODEL_NAMES) if _ZOO_MODEL_NAMES else click.STRING,
    help="Name of the model to use from WSInsight Model Zoo. Mutually exclusive with"
    " --config.",
)
@click.option(
    "-c",
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help=(
        "Path to configuration for the trained model. Use this option if the"
        " model weights are not registered in wsinsight. Mutually exclusive with"
        "--model"
    ),
)
@click.option(
    "-p",
    "--model-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help=(
        "Path to the pretrained model. Use only when --config is passed. Mutually "
        "exclusive with --model."
    ),
)
@click.option(
    "-z",
    "--zoo-model-dir",
    "zoo_model_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help=(
        "Path to a folder containing config.json and torchscript_model.pt. "
        "Shorthand for --config + --model-path. Mutually exclusive with --model, "
        "--config, and --model-path."
    ),
)
@click.option(
    "-b",
    "--batch-size",
    type=click.IntRange(min=1),
    default=None,
    show_default=True,
    help="Batch size during model inference. When omitted (recommended), the batch "
    "size is auto-calibrated from available GPU memory at runtime.",
)
@click.option(
    "-n",
    "--num-workers",
    default=min(_num_cpus(), 8),  # Use at most 8 workers by default.
    show_default=True,
    type=click.IntRange(min=0),
    help="Number of workers to use for data loading during model inference (n=0 for"
    " single thread). Set this to the number of cores on your machine or lower.",
)
@click.option(
    "--pin-memory/--no-pin-memory",
    default=True,
    show_default=True,
    help=(
        "Pin DataLoader tensors to CUDA memory for faster host-to-device transfer.  "
        "Disable (--no-pin-memory) in memory-constrained environments where DataLoader "
        "workers are being killed by the system OOM killer."
    ),
)
# @click.option(
#     "--speedup/--no-speedup",
#     default=False,
#     show_default=True,
#     help="JIT-compile the model and apply inference optimizations. This imposes a"
#     " startup cost but may improve performance overall.",
# )
@click.option(
    "--cache-image-patches",
    is_flag=True,
    default=False,
    show_default=True,
    help="Extract image patches and save to hdf5.",
)
@click.option(
    "--qupath",
    is_flag=True,
    default=False,
    show_default=True,
    help="Create a QuPath project containing the inference results",
)
# Options for segmentation.
@click.option(
    "--histoqc-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    help="Directory containing histoqc outcomes.",
)
@click.option(
    "--seg-thumbsize",
    default=(2048, 2048),
    type=(int, int),
    help="The size of the slide thumbnail (in pixels) used for tissue segmentation."
    " The aspect ratio is preserved, and the longest side will have length"
    " max(thumbsize).",
)
@click.option(
    "--seg-median-filter-size",
    default=7,
    type=click.IntRange(min=3),
    help="The kernel size for median filtering. Must be greater than 1 and odd.",
)
@click.option(
    "--seg-binary-threshold",
    default=7,
    type=click.IntRange(min=1),
    help="The threshold for image binarization.",
)
@click.option(
    "--seg-closing-kernel-size",
    default=6,
    type=click.IntRange(min=1),
    help="The kernel size for binary closing (morphological operation).",
)
@click.option(
    "--seg-min-object-size-um2",
    default=200**2,
    type=click.FloatRange(min=0),
    help="The minimum size of an object to keep during tissue detection. If a"
    " contiguous object is smaller than this area, it replaced with background."
    " The default is 200um x 200um. The units of this argument are microns squared.",
)
@click.option(
    "--seg-min-hole-size-um2",
    default=190**2,
    type=click.FloatRange(min=0),
    help="The minimum size of a hole to keep as a hole. If a hole is smaller than this"
    " area, it is filled with foreground. The default is 190um x 190um. The units of"
    " this argument are microns squared.",
)
@click.option(
    "--patch-overlap-ratio",
    default=0.0,
    type=click.FloatRange(min=None, max=1, max_open=True),
    help="The ratio of overlap among patches. The default value of 0 produces"
    " non-overlapping patches. A value in (0, 1) will produce overlapping patches."
    " Negative values will add space between patches. A value of -1 would skip"
    " every other patch. A value of 0.5 will provide 50%% of overlap between patches."
    " Values must be in (-inf, 1).",
)
@click.option(
    "--patch-size-um",
    default=0.0,
    type=click.FloatRange(min=0.0),
    help="The size of patch in um. The default value of 0 produces"
    " full patch size of the chosen model.",
)
@click.option(
    "--patch-size-px",
    default=0,
    type=click.FloatRange(min=0),
    help="The size of patch in pixel. The default value of 0 produces"
    " full patch size of the chosen model.",
)
@click.option(
    "--spacing-um-px",
    default=0.0,
    type=click.FloatRange(min=0.0),
    help="Slide resolution in micrometres-per-pixel (MPP). The default of 0 reads"
    " the MPP from the WSI metadata, and fails if the slide carries none. Any"
    " other value overrides the metadata, for slides whose recorded spacing is"
    " wrong or missing.",
)
# @click.option(
#     "--patch-overlap-median-filter-size",
#     default=3,
#     type=click.IntRange(min=3),
#     help="The kernel size for median filtering when patch overlapping. Must be greater than 1 and odd.",
# )
# @click.option(
#     "--red-threshold",
#     default=0,
#     type=click.IntRange(min=0, max=255),
#     help="The threshold for the red channel of the image. If the red channel is greater"
#     " than this value, the pixel is considered to be tissue. (Default: 0 no filter) (Range: 0-255)",
# )
@click.option(
    "--hplot",
    is_flag=True,
    default=False,
    show_default=True,
    help="Run H-Plot analysis.",
)
@click.option(
    "--hplot-max-neighbor-distance",
    default=26.0,
    type=click.FloatRange(min=0),
    help="A parameter of float value determining maximal distance (um) to a neighboring cell.",
)
@click.option(
    "--hplot-base-types",
    callback=_csv_to_list,
    default=None,
    help="Base cell type or cell type list that form(s) the cell cluster(s), e.g., tumor cells.",
)
@click.option(
    "--hplot-target-types",
    callback=_csv_to_list,
    default=None,
    help="Target cell type or cell type list whose layer-wise proportion is computed, e.g., lymphocytes.",
)
@click.option(
    "--hplot-base-by",
    default="celltype",
    show_default=True,
    type=click.Choice(["celltype", "niche", "aggregate"]),
    help="Interpret --hplot-base-types as cell types, niche ids, or aggregate names.",
)
@click.option(
    "--hplot-target-by",
    default="celltype",
    show_default=True,
    type=click.Choice(["celltype", "niche", "aggregate"]),
    help="Interpret --hplot-target-types as cell types, niche ids, or aggregate names. "
    "Use 'niche' for a niche's layer-wise fraction (requires --niche); "
    "use 'aggregate' for an aggregate's member-cell fraction (requires 'wsinsight agg').",
)
@click.option(
    "--hplot-k",
    default=2,
    type=click.IntRange(min=0),
    help="The maximal edge distance for defining the neighborhood of a cell.",
)
@click.option(
    "--hplot-n",
    default=12,
    type=click.IntRange(min=0),
    help="The minimal neighborhood size for a cell to be computed for determining tumor regions.",
)
@click.option(
    "--hplot-r",
    default=0.59,
    type=click.FloatRange(min=0, max=1),
    help="The minimal ratio of tumor cells in the neighborhood of a cell, determining "
    "is this cell included in a tumor region.",
)
@click.option(
    "--hplot-range-max",
    default=None,
    type=click.IntRange(min=1),
    help="The maximal layer index toward OUTSIDE of tumors for the range window of H-Plot.",
)
@click.option(
    "--hplot-range-min",
    default=None,
    type=click.IntRange(max=0),
    help="The minimal layer index toward INSIDE of tumors for the range window of H-Plot.",
)
@click.option(
    "--hplot-samples-with-valid-range-only",
    is_flag=True,
    default=False,
    show_default=True,
    help="H-Plot computing uses only samples with valid range of cellular-wise layers.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    show_default=True,
    help="Overwrite existing outputs in all stages instead of skipping slides that already have results.",
)
@click.option(
    "--ncomp",
    is_flag=True,
    default=False,
    show_default=True,
    help="Run neighborhood composition (ncomp) analysis after inference.",
)
@click.option(
    "--ncomp-max-neighbor-distance",
    default=25.0,
    type=click.FloatRange(min=0),
    help="Maximum distance (µm) between neighboring cells in the Delaunay graph for ncomp.",
)
@click.option(
    "--ncomp-k",
    default=2,
    type=click.IntRange(min=1),
    show_default=True,
    help="Number of hops defining the ncomp neighborhood radius.",
)
@click.option(
    "--ncomp-compression",
    type=click.Choice(["none", "gzip"], case_sensitive=False),
    default="none",
    show_default=True,
    help="Compression for ncomp CSV outputs: 'none' (.csv) or 'gzip' (.csv.gz). CSV format only.",
)
@click.option(
    "--ncomp-format",
    type=click.Choice(["csv", "h5ad"], case_sensitive=False),
    default="csv",
    show_default=True,
    help="Output format for ncomp: 'csv' (ncomp-outputs-csv/) or 'h5ad' (ncomp-outputs-h5ad/).",
)
@click.option(
    "--ecomp",
    is_flag=True,
    default=False,
    show_default=True,
    help="Run edge-level composition (ecomp) analysis after ncomp.",
)
@click.option(
    "--ecomp-max-edge",
    default=25.0,
    type=click.FloatRange(min=0),
    show_default=True,
    help="Maximum Delaunay edge length (µm) for ecomp; longer edges are pruned.",
)
@click.option(
    "--ecomp-k",
    default=2,
    type=click.IntRange(min=1),
    show_default=True,
    help="Number of hops defining the ecomp neighborhood radius (k-hop on the line graph).",
)
@click.option(
    "--ecomp-no-neighborhood",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Skip line-graph construction and k-hop aggregation for ecomp.  Output one row "
        "per Delaunay edge; much faster, no neighborhood_* columns are written."
    ),
)
@click.option(
    "--ecomp-compression",
    type=click.Choice(["none", "gzip"], case_sensitive=False),
    default="none",
    show_default=True,
    help="Compression for ecomp CSV outputs: 'none' (.csv) or 'gzip' (.csv.gz). CSV format only.",
)
@click.option(
    "--ecomp-format",
    type=click.Choice(["csv", "h5ad"], case_sensitive=False),
    default="csv",
    show_default=True,
    help="Output format for ecomp: 'csv' (ecomp-outputs-csv/) or 'h5ad' (ecomp-outputs-h5ad/).",
)
@click.option(
    "--tcomp",
    is_flag=True,
    default=False,
    show_default=True,
    help="Run triad-level composition (tcomp) analysis after ecomp.",
)
@click.option(
    "--tcomp-max-edge",
    default=25.0,
    type=click.FloatRange(min=0),
    show_default=True,
    help="Maximum Delaunay edge length (µm) for tcomp; triads with any longer edge are pruned.",
)
@click.option(
    "--tcomp-k",
    default=2,
    type=click.IntRange(min=1),
    show_default=True,
    help="Number of hops defining the tcomp neighborhood radius (k-hop on the dual graph).",
)
@click.option(
    "--tcomp-no-neighborhood",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Skip dual-graph construction and k-hop aggregation for tcomp.  Output one row "
        "per Delaunay triad; much faster, no neighborhood_* columns are written."
    ),
)
@click.option(
    "--tcomp-compression",
    type=click.Choice(["none", "gzip"], case_sensitive=False),
    default="none",
    show_default=True,
    help="Compression for tcomp CSV outputs: 'none' (.csv) or 'gzip' (.csv.gz). CSV format only.",
)
@click.option(
    "--tcomp-format",
    type=click.Choice(["csv", "h5ad"], case_sensitive=False),
    default="csv",
    show_default=True,
    help="Output format for tcomp: 'csv' (tcomp-outputs-csv/) or 'h5ad' (tcomp-outputs-h5ad/).",
)
@click.option(
    "--niche",
    is_flag=True,
    default=False,
    show_default=True,
    help="Run niche analysis after inference.",
)
@click.option(
    "--niche-hoptimus",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Enable H-Optimus tissue morphology features for niche.  "
        "Requires a GPU and the timm package.  Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-hoptimus-only",
    "niche_hoptimus_only",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Use only H-Optimus features for niche (skip k-hop composition features). "
        "Requires --niche-hoptimus and --niche."
    ),
)
@click.option(
    "--niche-hoptimus-pca-dim",
    "niche_hoptimus_pca_dim",
    default=None,
    show_default=False,
    type=click.IntRange(min=8),
    help=(
        "Optional PCA components used to reduce H-Optimus embeddings (1536-d) "
        "before concatenation with k-hop features. If omitted, raw H-Optimus "
        "features are used (no PCA). Ignored unless --niche-hoptimus and "
        "--niche are both set."
    ),
)
@click.option(
    "--niche-hoptimus-model-dir",
    "niche_hoptimus_model_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help=(
        "Path to a local directory containing H-Optimus model weights "
        "(pytorch_model.bin or model.safetensors). When omitted, weights are "
        "downloaded from HuggingFace Hub. Ignored unless --niche-hoptimus and "
        "--niche are both set."
    ),
)
@click.option(
    "--niche-hoptimus-batch-size",
    "niche_hoptimus_batch_size",
    default=None,
    type=click.IntRange(min=1),
    help=(
        "Number of image patches per H-Optimus forward pass. When omitted "
        "(recommended), the batch size is auto-calibrated from available GPU "
        "memory at runtime and adapts via binary search if OOM occurs. Set "
        "explicitly only to override the automatic sizing. Ignored unless "
        "--niche-hoptimus and --niche are both set."
    ),
)
@click.option(
    "--niche-kmeans-clusters",
    "niche_clusters",
    default=None,
    type=click.IntRange(min=2),
    help=(
        "Number of KMeans clusters (forces KMeans clustering).  When omitted, determined "
        "automatically via Leiden community detection (see --niche-leiden-res).  Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-leiden-res",
    default=_NICHE_DEFAULT_LEIDEN,
    show_default=True,
    type=_NICHE_LEIDEN_LIST,
    help=(
        "Comma-separated Leiden resolutions to sweep when choosing the number of "
        "niches automatically (e.g. '0.2,0.5,1.0,2.0').  Ignored when "
        "--niche-kmeans-clusters is set or --niche is not set."
    ),
)
@click.option(
    "--niche-embed-dim",
    default=32,
    show_default=True,
    type=click.IntRange(min=8, max=256),
    help=(
        "Dimensionality of the niche DGI cell embedding.  Typical range: 16-64.  "
        "Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-epochs",
    default=300,
    show_default=True,
    type=click.IntRange(min=1),
    help=(
        "Upper bound on DGI encoder training epochs for niche.  Early stopping "
        "is always active, so training may finish sooner.  Ignored unless "
        "--niche is set."
    ),
)
@click.option(
    "--niche-patience",
    default=20,
    show_default=True,
    type=click.IntRange(min=1),
    help=(
        "Early-stopping patience for niche DGI training: stop after this many "
        "consecutive epochs without a mean-loss improvement greater than "
        "--niche-min-delta.  Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-min-delta",
    default=1e-4,
    show_default=True,
    type=click.FloatRange(min=0),
    help=(
        "Minimum relative mean-loss improvement required to reset the niche "
        "early-stopping patience counter.  Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-min-epochs",
    default=50,
    show_default=True,
    type=click.IntRange(min=1),
    help=(
        "Never trigger niche early stopping before this many epochs have "
        "elapsed.  Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-amp",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Enable CUDA automatic mixed precision for niche DGI training (faster, "
        "lower GPU memory).  Off by default.  No effect on CPU/MPS.  Ignored "
        "unless --niche is set."
    ),
)
@click.option(
    "--niche-k-hops",
    default=2,
    show_default=True,
    type=click.IntRange(min=0),
    help=(
        "Number of neighborhood hops for the niche composition features.  Each "
        "hop adds one ring of the Delaunay graph, so the spatial extent a niche "
        "summarises grows roughly as k-hops x the typical cell spacing.  "
        "Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-max-edge-len-um",
    default=25.0,
    show_default=True,
    type=click.FloatRange(min=0),
    help=(
        "Maximal Delaunay edge length (um) when building the niche cell graph.  "
        "Longer edges are pruned, capping how far a single hop can reach.  "
        "Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-max-cell-radius-um",
    default=15.0,
    show_default=True,
    type=click.FloatRange(min=0),
    help=(
        "Maximal cell radius (um) used when merging annotation-level niche "
        "regions.  Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-soft",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Use soft (probability) composition features for niche instead of hard "
        "argmax labels.  Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-alpha",
    default=1.0,
    show_default=True,
    type=click.FloatRange(min=0),
    help=(
        "Dirichlet/Laplace smoothing strength for the niche k-hop composition "
        "features: out = (p + alpha / n_classes) / (1 + alpha).  0 disables "
        "smoothing.  Ignored unless --niche is set."
    ),
)
@click.option(
    "--niche-seed",
    default=0,
    show_default=True,
    type=int,
    help=(
        "Random seed for the niche pipeline (DGI training, Leiden sweep and "
        "KMeans clustering), making discovered niche ids reproducible.  Ignored "
        "unless --niche is set."
    ),
)
@click.option(
    "--import",
    "run_import",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "Run 'wsinsight import' after inference to map spatial-transcriptomics "
        "expression onto the H&E cells. Requires --import-sptx-dir. "
        "Use --import-platform to select the input format."
    ),
)
@click.option(
    "--import-sptx-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    default=None,
    help=(
        "sptx-list:// manifest for 'wsinsight import'. "
        "For --import-platform=xenium: paths to Xenium output directories. "
        "For --import-platform=xenium-h5ad: paths to sptxinsight annotated.h5ad files. "
        "Required when --import is set."
    ),
)
@click.option(
    "--import-platform",
    type=click.Choice(["xenium", "xenium-h5ad"]),
    default="xenium",
    show_default=True,
    help=(
        "Input platform for 'wsinsight import'. "
        "'xenium': raw Xenium output directories (cells.parquet + cell_feature_matrix.h5). "
        "'xenium-h5ad': sptxinsight annotated.h5ad; "
        "the sptx-list 3rd column supplies the per-sample transform directory."
    ),
)
@click.option(
    "--import-spatial-key",
    default="spatial",
    show_default=True,
    help="(--import-platform=xenium-h5ad only) obsm key for cell centroids in microns.",
)
@click.option(
    "--import-include",
    default="niche",
    show_default=True,
    help=(
        "Comma-separated per-cell sources to merge into the imported h5ad "
        "(niche, hplot, ncomp). Passed as --include to 'wsinsight import'. "
        "Ignored unless --import is set."
    ),
)
@click.option(
    "--export-geojson",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "After inference, merge all per-cell analytics and export to GeoJSON files "
        "(export-geojson/).  Equivalent to running 'wsinsight export --geojson'."
    ),
)
@click.option(
    "--export-omecsv",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "After inference, merge all per-cell analytics and export to compressed "
        "OME-CSV files (export-omecsv/).  Equivalent to running "
        "'wsinsight export --omecsv'."
    ),
)
@click.option(
    "--export-h5ad",
    is_flag=True,
    default=False,
    show_default=True,
    help=(
        "After inference, merge all per-cell analytics and export to AnnData "
        ".h5ad files (export-h5ad/).  Equivalent to running "
        "'wsinsight export --h5ad'."
    ),
)
@click.option(
    "--export-shape",
    type=click.Choice(["bbox", "polygon"]),
    default="polygon",
    show_default=True,
    help=(
        "Geometry written for export-geojson / export-omecsv / export-h5ad. "
        "'polygon' emits the real segmentation contour read from patches.h5 "
        "/polygons/coords+offsets, falling back to the bbox rectangle for "
        "cells with no usable contour. 'bbox' uses each cell's "
        "minx/miny/width/height rectangle. OME-CSV / h5ad silently fall back "
        "to bbox in this commit (TODO: implement polygon emission in those "
        "writers)."
    ),
)
@click.option(
    "--stitch-workers",
    default=_DEFAULT_STITCH_WORKERS,
    show_default=True,
    type=click.IntRange(min=1),
    help="Thread pool size used when TileFuse stitches object-based detections during inference.",
)
@click.option(
    "--export-workers",
    default=None,
    type=click.IntRange(min=1),
    help=(
        "Worker processes for the merged export stage.  When omitted, defaults "
        "to min(4, CPU count)."
    ),
)
@click.option(
    "--export-object-type",
    default="detection",
    show_default=True,
    type=click.Choice(["detection", "annotation"]),
    help="Object type recorded for exported GeoJSON/h5ad features.",
)
@click.option(
    "--agg",
    is_flag=True,
    default=False,
    show_default=True,
    help="Run cell-type aggregate (agg) analysis after inference.  Requires --agg-name and --agg-types.",
)
@click.option(
    "--agg-name",
    default=None,
    help=(
        "Product label for the aggregate (lower-case [a-z0-9_]+), e.g. 'tls'.  "
        "Required when --agg is set."
    ),
)
@click.option(
    "--agg-types",
    callback=_csv_to_list,
    default=None,
    help="Comma-separated ingredient cell types for the aggregate, e.g. 't_cell,b_cell'.  Required when --agg is set.",
)
@click.option(
    "--agg-max-neighbor-distance",
    default=25.0,
    type=click.FloatRange(min=0),
    show_default=True,
    help="Maximum distance (µm) between neighboring cells in the Delaunay graph for agg.",
)
@click.option(
    "--agg-k",
    default=2,
    type=click.IntRange(min=1),
    show_default=True,
    help="k-hop neighborhood radius for the agg density gate.",
)
@click.option(
    "--agg-n",
    default=8,
    type=click.IntRange(min=0),
    show_default=True,
    help="Minimum neighborhood size for a cell to be inside an aggregate region.",
)
@click.option(
    "--agg-r",
    default=0.5,
    type=click.FloatRange(min=0, max=1),
    show_default=True,
    help="Minimum fraction of ingredient cells in the neighborhood (agg density gate).",
)
@click.option(
    "--agg-min-size",
    default=10,
    type=click.IntRange(min=1),
    show_default=True,
    help="Drop aggregates with fewer than this many cells.",
)
def run(
    ctx: click.Context,
    *,
    wsi_dir: URIPath,
    results_dir: URIPath,
    region_inference_dir: URIPath | None,
    qupath_measurement_detection_dir: URIPath | None,
    qupath_geojson_detection_dir: URIPath | None,
    qupath_geojson_annotation_dir: URIPath | None,
    qupath_detection_patch_size: int,
    qupath_spacing_um_px: float,
    qupath_annotation_patch_size: int,
    qupath_name_as_class: bool,
    model_name: str | None,
    config: Path | None,
    model_path: Path | None,
    zoo_model_dir: Path | None = None,
    batch_size: int | None = None,
    num_workers: int = 4,
    pin_memory: bool = True,
    # speedup: bool = False,
    cache_image_patches: bool = False,
    qupath: bool = False,
    histoqc_dir: URIPath | None,
    seg_thumbsize: tuple[int, int],
    seg_median_filter_size: int,
    seg_binary_threshold: int,
    seg_closing_kernel_size: int,
    seg_min_object_size_um2: float,
    seg_min_hole_size_um2: float,
    patch_overlap_ratio: float = 0.0,
    patch_size_um: float = 0.0,
    patch_size_px: int = 0,
    spacing_um_px: float = 0.0,
    hplot: bool = False,
    hplot_max_neighbor_distance: float = 26.0,
    hplot_base_types: List | None = None,
    hplot_target_types: List | None = None,
    hplot_base_by: str = "celltype",
    hplot_target_by: str = "celltype",
    hplot_k: int = 2,
    hplot_n: int = 12,
    hplot_r: float = 0.59,
    hplot_range_max: int | None = None,
    hplot_range_min: int | None = None,
    hplot_samples_with_valid_range_only: bool = False,
    overwrite: bool = False,
    ncomp: bool = False,
    ncomp_max_neighbor_distance: float = 25.0,
    ncomp_k: int = 2,
    ncomp_compression: str = "none",
    ncomp_format: str = "csv",
    ecomp: bool = False,
    ecomp_max_edge: float = 25.0,
    ecomp_k: int = 2,
    ecomp_no_neighborhood: bool = False,
    ecomp_compression: str = "none",
    ecomp_format: str = "csv",
    tcomp: bool = False,
    tcomp_max_edge: float = 25.0,
    tcomp_k: int = 2,
    tcomp_no_neighborhood: bool = False,
    tcomp_compression: str = "none",
    tcomp_format: str = "csv",
    niche: bool = False,
    niche_hoptimus: bool = False,
    niche_hoptimus_only: bool = False,
    niche_hoptimus_pca_dim: int | None = None,
    niche_hoptimus_model_dir: Path | None = None,
    niche_hoptimus_batch_size: int | None = None,
    niche_clusters: int | None = None,
    niche_leiden_res: List | None = None,
    niche_embed_dim: int = 32,
    niche_k_hops: int = 2,
    niche_max_edge_len_um: float = 25.0,
    niche_max_cell_radius_um: float = 15.0,
    niche_soft: bool = False,
    niche_alpha: float = 1.0,
    niche_epochs: int = 300,
    niche_patience: int = 20,
    niche_min_delta: float = 1e-4,
    niche_min_epochs: int = 50,
    niche_amp: bool = False,
    niche_seed: int = 0,
    stitch_workers: int = _DEFAULT_STITCH_WORKERS,
    agg: bool = False,
    agg_name: str | None = None,
    agg_types: List | None = None,
    agg_max_neighbor_distance: float = 25.0,
    agg_k: int = 2,
    agg_n: int = 8,
    agg_r: float = 0.5,
    agg_min_size: int = 10,
    run_import: bool = False,
    import_sptx_dir: URIPath | None = None,
    import_platform: str = "xenium",
    import_spatial_key: str = "spatial",
    import_include: str = "niche",
    export_geojson: bool = False,
    export_omecsv: bool = False,
    export_h5ad: bool = False,
    export_workers: int | None = None,
    export_object_type: str = "detection",
    export_shape: str = "polygon",
) -> None:
    """Run both patch extraction and inference workflows for a slide directory.

    The command enumerates slides once, caches the list, and feeds identical
    arguments into the standalone `patch` and `infer` commands. Optional QuPath
    project generation reuses the combined results directory.
    """

    # --- Resolve --zoo-model-dir shorthand into --config + --model-path ------
    if zoo_model_dir is not None:
        if model_name is not None:
            raise click.UsageError(
                "--zoo-model-dir is mutually exclusive with --model."
            )
        if config is not None or model_path is not None:
            raise click.UsageError(
                "--zoo-model-dir is mutually exclusive with --config and --model-path."
            )
        config = zoo_model_dir / "config.json"
        model_path = zoo_model_dir / "torchscript_model.pt"
        if not config.exists():
            raise click.UsageError(
                f"--zoo-model-dir folder does not contain config.json: {zoo_model_dir}"
            )
        if not model_path.exists():
            raise click.UsageError(
                f"--zoo-model-dir folder does not contain torchscript_model.pt: {zoo_model_dir}"
            )

    # --- Coerce a plain txt file into an image-list:// virtual directory ----
    wsi_dir = wsi_dir.coerce_image_list()

    params = locals().copy()
    params.pop("ctx", None)

    for _comp in ("ncomp", "ecomp", "tcomp"):
        if (
            params[f"{_comp}_format"].lower() == "h5ad"
            and params[f"{_comp}_compression"].lower() != "none"
        ):
            raise click.UsageError(
                f"--{_comp}-compression is only supported with --{_comp}-format csv."
            )

    slide_paths = _enumerate_slide_paths(wsi_dir)
    params["slide_paths"] = slide_paths

    # The expansion above exists to fail fast; hand the stages the shorthand as
    # typed and let them expand it, so what they report back is what was asked
    # for. Forwarding both forms would trip their mutual-exclusion check.
    if zoo_model_dir is not None:
        params["config"] = None
        params["model_path"] = None

    _print_command_line_arguments(params)

    # --- Preflight reconciliation: check existing artifacts ------------------
    status = _scan_existing_artifacts(slide_paths, results_dir)
    _log_reconciliation_summary(status, stage="pre-patch")

    # --- Stage 1: segmentation + patch extraction ----------------------------
    # Only patch slides that don't already have patches (unless overwrite)
    slides_needing_patch = status.missing_patches if not overwrite else status.requested
    if slides_needing_patch:
        click.secho(f"\nPatching {len(slides_needing_patch)} slide(s)...\n", fg="green")
        patch_params = params.copy()
        # Filter slide_paths to only those needing patches
        patch_params["slide_paths"] = [
            p for p in slide_paths if p.stem in slides_needing_patch
        ]
        failed_patch = ctx.invoke(
            patch_command, **_select_kwargs(patch_params, _PATCH_PARAM_NAMES)
        )
        status.patched_this_run = slides_needing_patch - set(failed_patch or [])
    else:
        click.echo("\nAll slides already have patches — skipping patch stage.\n")
    raise_if_cancelled()

    # --- Post-patch reconciliation: update status ----------------------------
    status_after_patch = _scan_existing_artifacts(slide_paths, results_dir)
    status.existing_patches = status_after_patch.existing_patches
    _log_reconciliation_summary(status, stage="post-patch")

    # --- Stage 2: inference --------------------------------------------------
    # Only infer slides that have patches but no CSV (unless overwrite)
    slides_needing_infer = (
        status.needs_inference if not overwrite else status.existing_patches
    )
    if slides_needing_infer:
        click.secho(
            f"\nRunning inference on {len(slides_needing_infer)} slide(s)...\n",
            fg="green",
        )
        infer_params = params.copy()
        # Filter slide_paths to only those needing inference
        infer_params["slide_paths"] = [
            p for p in slide_paths if p.stem in slides_needing_infer
        ]
        ctx.invoke(infer_command, **_select_kwargs(infer_params, _INFER_PARAM_NAMES))
        status.inferred_this_run = slides_needing_infer.copy()
    else:
        click.echo(
            "\nAll slides already have inference outputs — skipping inference stage.\n"
        )
    raise_if_cancelled()

    # --- Post-inference reconciliation: update status ------------------------
    status_after_infer = _scan_existing_artifacts(slide_paths, results_dir)
    status.existing_csvs = status_after_infer.existing_csvs

    # --- Stage 3 (optional): H-Plot spatial analytics ------------------------
    if hplot:
        hplot_kwargs = _select_kwargs(params, _HPLOT_PARAM_NAMES)
        hplot_kwargs["base_by"] = hplot_base_by
        hplot_kwargs["target_by"] = hplot_target_by
        ctx.invoke(hplot_command, **hplot_kwargs)
        raise_if_cancelled()

    # --- Stage 4 (optional): node-level (cell) composition analytics ---------
    if ncomp:
        ctx.invoke(ncomp_command, **_select_kwargs(params, _NCOMP_PARAM_NAMES))
        raise_if_cancelled()

    # --- Stage 4b (optional): edge-level composition analytics ---------------
    if ecomp:
        ecomp_kwargs = _select_kwargs(params, _ECOMP_PARAM_NAMES)
        ecomp_kwargs["no_neighborhood"] = ecomp_no_neighborhood
        ctx.invoke(ecomp_command, **ecomp_kwargs)
        raise_if_cancelled()

    # --- Stage 4c (optional): triad-level composition analytics --------------
    if tcomp:
        tcomp_kwargs = _select_kwargs(params, _TCOMP_PARAM_NAMES)
        tcomp_kwargs["no_neighborhood"] = tcomp_no_neighborhood
        ctx.invoke(tcomp_command, **tcomp_kwargs)
        raise_if_cancelled()

    # --- Stage 5 (optional): niche analysis --------
    if niche:
        niche_kwargs = _select_kwargs(params, _NICHE_PARAM_NAMES)
        niche_kwargs["epochs"] = niche_epochs
        niche_kwargs["early_stop_patience"] = niche_patience
        niche_kwargs["early_stop_min_delta"] = niche_min_delta
        niche_kwargs["early_stop_min_epochs"] = niche_min_epochs
        niche_kwargs["amp"] = niche_amp
        niche_kwargs["seed"] = niche_seed
        ctx.invoke(niche_command, **niche_kwargs)
        raise_if_cancelled()

    # --- Stage 5b (optional): cell-type aggregate (agg) analysis -------------
    if agg:
        if not agg_name or not agg_types:
            raise click.UsageError("--agg requires both --agg-name and --agg-types.")
        ctx.invoke(agg_command, **_select_kwargs(params, _AGG_PARAM_NAMES))
        raise_if_cancelled()

    # --- Stage 6 (optional): wsinsight import (ST expression → H&E cells) ----
    if run_import:
        if import_sptx_dir is None:
            raise click.UsageError("--import requires --import-sptx-dir.")
        click.echo("\nRunning wsinsight import...\n")
        ctx.invoke(
            import_command,
            wsi_dir=wsi_dir,
            sptx_dir=import_sptx_dir,
            results_dir=results_dir,
            platform=import_platform,
            spatial_key=import_spatial_key,
            include=import_include,
            overwrite=overwrite,
        )
        raise_if_cancelled()

    # --- Stage 7 (optional): merged export to GeoJSON / OME-CSV / h5ad -------
    if export_geojson or export_omecsv or export_h5ad:
        click.echo("\nMerging per-cell analytics into export CSVs...\n")
        build_export_csvs(results_dir, overwrite=True)

        export_dir = results_dir / "export-csv"
        export_candidates = list(export_dir.iterdir(files_only=True))
        export_csvs = [
            Path(p.materialize()) if isinstance(p, URIPath) else Path(p)
            for p in export_candidates
            if p.suffix == ".csv"
        ]

        if export_csvs:
            click.echo(f"  {len(export_csvs)} slide(s) ready for export.")
            num_export_workers = export_workers or min(4, _num_cpus() or 4)

            if export_geojson:
                click.echo("\nWriting results to GeoJSON files...\n")
                write_geojsons(
                    csvs=export_csvs,
                    overlap=patch_overlap_ratio,
                    results_dir=results_dir,
                    output_dir="export-geojson",
                    prefix="prob",
                    num_workers=num_export_workers,
                    object_type=export_object_type,
                    set_classification=True,
                    overwrite=True,
                    annotation_shape=export_shape,
                )

            if export_omecsv:
                click.echo("\nWriting results to OME-CSV files...\n")
                h5s: list[Path] = []
                patches_dir = results_dir / "patches"
                if patches_dir.exists():
                    h5s = [
                        Path(p.materialize()) if isinstance(p, URIPath) else Path(p)
                        for p in patches_dir.iterdir(files_only=True)
                        if p.suffix == ".h5"
                    ]
                write_omecsvs(
                    csvs=export_csvs,
                    h5s=h5s,
                    overlap=patch_overlap_ratio,
                    results_dir=results_dir,
                    output_dir=URIPath("export-omecsv"),
                    prefix="prob",
                    num_workers=num_export_workers,
                    overwrite=True,
                    shape=export_shape,
                )

            if export_h5ad:
                click.echo("\nWriting results to AnnData .h5ad files...\n")
                write_h5ads(
                    csvs=export_csvs,
                    results_dir=results_dir,
                    output_dir="export-h5ad",
                    prefix="prob",
                    object_type=export_object_type,
                    overwrite=True,
                    shape=export_shape,
                )

            click.echo("\nExport complete.")
        else:
            click.echo("\nNo export CSVs were produced — skipping export.")

    if qupath:
        click.echo("Creating QuPath project with results")
        make_qupath_project(wsi_dir, results_dir)

    # --- Final reconciliation summary ----------------------------------------
    _log_reconciliation_summary(status, stage="final")

    # Thin top-level orchestration log; per-stage details live in the
    # patch_metadata_*.json / infer_metadata_*.json / <analytics>_metadata_*.json
    # written by each ctx.invoke()d stage.
    write_runtime_metadata(
        results_dir,
        "run",
        params=click.get_current_context().params,
        extra={
            "note": (
                "Per-stage details are in patch_metadata_*.json, "
                "infer_metadata_*.json and any <analytics>_metadata_*.json."
            )
        },
    )

    click.secho("\nWSInsight run completed.\n", fg="green")
