# ![WSInsight logo](docs/_static/logo48.png) WSInsight: Cloud-Native Single-Cell Pathology Inference on Whole Slide Images

WSInsight is a whole-slide pathology toolkit for giga-pixel H&E images. It started as a fork of WSInfer and has since grown into an end-to-end pipeline that covers tissue segmentation, patch/object inference (region- and cell-level), and downstream spatial analytics — all driven by a single CLI and reproducible across laptops, workstations, and cloud clusters. Outputs are first-class artifacts for QuPath, GeoJSON-aware viewers, OMERO+, and notebooks.

> [!IMPORTANT]
> WSInsight is a research tool. It is not cleared for clinical workflows or patient-facing decisions.

![Workflow overview](docs/_static/diagram.drawio.png)

## Highlights

- **Two model families.** WSInfer-compatible region/patch classifiers from the WSInfer Model Zoo *and* WSInsight-native cell-level Vision Transformers (CellViT-256, CellViT-SAM-H, CellViT-Virchow, HoverNet-PanNuke) for single-cell detection and classification.
- **End-to-end CLI.** `wsinsight run` chains tissue segmentation → patch extraction → inference → downstream analytics in one resumable command; every stage is also available as a standalone subcommand (`patch`, `infer`, `reg`, `hplot`, `ncomp`, `ecomp`, `tcomp`, `niche`, `agg`, `export`).
- **Spatial analytics.** Built-in neighborhood / edge / triad composition (`ncomp` / `ecomp` / `tcomp`) on Delaunay cell graphs, H-Plot layer-wise composition curves (which can plot a cell type **or a discovered niche** across tissue layers), unsupervised niche discovery + profiling (`niche` / `niche-profile`), and density-gated cell-type aggregate detection (`agg`, e.g. T+B cells → tertiary lymphoid structures).
- **QuPath integration.** A companion extension ([`qupath-extension-wsinsight`](https://github.com/huangch/qupath-extension-wsinsight)) drives every CLI subcommand from a generated form, so adding a CLI option propagates to the GUI without Java changes.
- **Transparent URIs.** Read WSIs from local disks, S3 buckets, or GDC manifests and write outputs to local paths or S3 using the same flags. GeoJSON / OME-CSV exports interoperate with QuPath, OMERO, and standard pathology viewers.
- **Reproducible runs.** Per-run metadata capture, deterministic configuration, container-friendly execution, and an idempotent `patch → infer` split for caching expensive stages.

## Visual Overview

 Original H&E                                 | Heatmap of Tumor Probability
:--------------------------------------------:|:----------------------------------------------------------------------:
 ![H&E example](docs/_static/brca-tissue.png) | ![Tumor probability heatmap](docs/_static/brca-heatmap-neoplastic.png)

 Heatmap of Dead Cell Probability                       | Heatmap of Connective Cell Probability
:------------------------------------------------------:|:-----------------------------------------------------------------:
 ![Necrotic region](docs/_static/brca-heatmap-dead.png) | ![Connectivity heatmap](docs/_static/brca-heatmap-connective.png)

## Documentation

- [Latest user and API guides](https://wsinsight.readthedocs.io)
- [Change history and issue reporting](https://github.com/huangch/wsinsight)

### Exploratory automatic common/exclusive factor analysis

An optional analysis module uses MCXAE
to learn latent factors from the existing cell CSVs, without rerunning inference.
Install the local MCXAE package and plotting dependency in your analysis environment.
Replace the example paths with your local checkout, input, and output paths.

```bash
pip install -e /path/to/mcxae
pip install matplotlib
python -m wsinsight.factors \
  --input-dir /path/to/model-outputs-csv \
  --output-dir /path/to/mcxae-factors
```

The output directory must be new or empty. The module reads `width`, `height` and
`classification`; it summarizes width, height, box area and aspect ratio by cell
type and slide (10th/50th/90th percentiles and standard deviation). Classes with
fewer than `--min-cells 20` cells in a slide do not create an observation.
Classification probabilities are **not** input features. At least ten slides,
two classes, and five held-out slides per class are required.

MCXAE's learned hard-concrete gates select the factor count within
`--max-components 32` slots; `--epochs 300` and `--seed 42` are reproducible defaults,
not validated optimal settings. Entire slides are held out (30%), and log1p
standardisation is fitted only on training slides. No label is used at transform.
Held-out characterization automatically counts **common**, **partially shared**,
**class-enriched**, **uncertain**, and **inactive** factors. Strict single-class
exclusivity is reported separately, never inferred from enrichment alone. A count
of zero is valid; reaching the capacity ceiling is flagged in the summary.

Outputs include class/factor prevalence, signed decoder-loading and held-out sample
heatmaps (PNG), numerical CSVs, bootstrap/test evidence (NPZ), the model checkpoint,
training preprocessing, source SHA-256 hashes and settings in `summary.json`.
These are distribution heatmaps, **not spatial overlays**. This is exploratory
pixel bounding-box morphology, not discovered clinical biomarkers: derived measures
are correlated, resolution differences can confound results, labels are predictions,
and slide-disjoint evaluation is not patient-disjoint without patient identifiers.

## Quick Start

> **For all examples below**, prefer `./wsinsight.sh` over invoking the `wsinsight`
> command directly. The wrapper manages both `native` and `docker` execution
> uniformly — see [§1.5 Running WSInsight (SKILL.md)](SKILL.md) for the full surface.
> Examples that follow show the wrapper form; pass `-b docker` to run in the
> `huangchtw/wsinsight:latest` container instead of the activated conda env.

### WSInfer-compatible workflow

1. Prepare a directory of whole slide images, for example the sample data under `tests/reference`.
2. Choose a registered model name from `wsinfer-zoo ls` or provide a custom configuration.
3. Run inference (one-shot workflow that performs patch extraction + inference):

   ```bash
   ./wsinsight.sh run \
     --wsi-dir slides/ \
     --results-dir results/ \
     --model breast-tumor-resnet34.tcga-brca \
     --batch-size 32 \
     --num-workers 4
   ```

   Equivalent docker form (requires a data dir exposed via `WSINSIGHT_DATA_DIR`):

   ```bash
   export WSINSIGHT_DATA_DIR=/path/with/slides
   ./wsinsight.sh -b docker run \
     --wsi-dir slides/ \
     --results-dir results/ \
     --model breast-tumor-resnet34.tcga-brca \
     --batch-size 32 --num-workers 4
   ```

4. Inspect outputs in `results/model-outputs-*`, open the GeoJSON artifacts in QuPath or your preferred viewer, and review `run_metadata_*.json` for the captured environment details.

Prefer an explicit two-step flow? Run `./wsinsight.sh run patch …` to generate cached patches/HDF5 metadata (idempotent and resumable), then `./wsinsight.sh run infer …` against the same `--results-dir` to produce CSV/GeoJSON/OME-CSV outputs.

### WSInsight-native workflow (CellViT models)

WSInsight adds cell-centric Vision Transformer and HoverNet variants that are not part of upstream WSInfer. To run them:

1. Stage your WSIs as before and ensure the conda environment includes the CellViT dependencies (installed automatically via the instructions above).
2. Pick one of the WSInsight-native model identifiers (see list below) from the registry.
3. Launch inference, for example with `CellViT-SAM-H-x40`:

   ```bash
   ./wsinsight.sh -b docker --gpu 0 run \
     --wsi-dir slides/ \
     --results-dir results-cellvit/ \
     --model CellViT-SAM-H-x40 \
     --batch-size 16 --num-workers 8
   ```

4. Review the outputs in `results-cellvit/model-outputs-*` and downstream GeoJSON artifacts just like the compatible workflow.

### Model files

This repository ships code and configuration, not model weights, with two
exceptions. The StarDist `2D_versatile_he` weights are kept under
`keras/` (`KERAS_HOME`). Cellpose models are not bundled: the default
`cpsam_v2` (and other named models) is downloaded by Cellpose on first use
into `~/.cellpose/models`. For offline or firewalled machines, place the file
there, set `CELLPOSE_LOCAL_MODELS_PATH` to its directory, or pass its full path
as `model`. Every other model must be obtained by you:

- **Hugging Face models** (CellViT, HoVer-Net, and others in
  `zoo/wsinsight-zoo-registry.json`) download from their `hf_repo_id` and
  `hf_revision`, or work offline from a local copy via `--zoo-model-dir`.
- **HistoPLUS and CytoFormer** are license-gated. Obtain each checkpoint
  under its upstream license, then run the exporters below to build a
  WSInsight bundle. Converted bundles are not redistributed here.

### Run HistoPLUS as a native model

Export an authorized local [HistoPLUS](https://github.com/owkin/histoplus)
checkpoint once, in an environment where the upstream source is importable
(for example `PYTHONPATH=/path/to/histoplus`) together with the `timm`
version it pins (1.0.8; newer `timm` passes arguments the upstream ViT
rejects). `xformers` is optional: without it the exporter substitutes an
equivalent pure-PyTorch SwiGLU, which loads the same weights. Use `20x` for
the 0.5 µm/px checkpoint or `40x` for the 0.25 µm/px checkpoint; the selected
variant must match the weights. The exporter writes the 15 HistoPLUS classes,
784 px tiles, and Bioptimus normalization into `config.json`; do not reuse a
CellViT/PanNuke config.

```bash
HF_HUB_OFFLINE=1 python -m wsinsight.modellib.histoplus_export \
  --weights /path/to/histoplus_cellvit_segmentor_40x.pt \
  --magnification 40x --output models/histoplus-40x
```

Run the resulting `config.json` and `torchscript_model.pt` bundle just like
a local CellViT bundle. No HistoPLUS executable or Python package is needed
at inference time:

```bash
HF_HUB_OFFLINE=1 wsinsight run --wsi-dir slides/ --results-dir results-histoplus-native/ \
  --zoo-model-dir models/histoplus-40x --ncomp --export-geojson
```

WSInsight handles tiling, model execution, and stitching. Its instance
postprocessing is not the upstream HistoPLUS CLI's, so the results need not
match the upstream CLI exactly. GeoJSON export is optional and not used as
input to this inference workflow: `--export-geojson` writes nuclear contours
and classes to `export-geojson/<slide>.geojson` for QuPath, and
WSInsight-Train's `--segmenter histoplus` can read those files. No checkpoint
is bundled or downloaded by the exporter; consult the upstream license before
using or sharing any checkpoint or exported bundle.

### Classify detected nuclei with CytoFormer

[CytoFormer](https://github.com/zhihuanglab/CytoFormer) classifies one
nucleus at a time from a 56 µm crop resized to 224 px; it does not detect
nuclei. WSInsight runs it as an object-based crop classifier: a detector
(StarDist by default, or Cellpose) finds the nuclei, then WSInsight crops a
56 µm patch centred on each one and runs the model. Export an authorized local
checkpoint once per organ, in an environment with the upstream source and
`timm` importable. `--model-dir` must contain `checkpoint.pth` and
`organ_celltype_map.json`:

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=/path/to/CytoFormer python -m wsinsight.modellib.cytoformer_export \
  --model-dir /path/to/cytoformer-checkpoints --organ breast \
  --output models/cytoformer-breast
# or: --detector cellpose --cellpose-model /models/cellpose/cpsam_v2
```

The bundle keeps only the selected organ's head, so its classes are that
organ's cell types, matching upstream's organ-restricted prediction. Run it
like any other bundle; no CytoFormer package is needed at inference time:

```bash
HF_HUB_OFFLINE=1 wsinsight run --wsi-dir slides/ --results-dir results-cytoformer/ \
  --zoo-model-dir models/cytoformer-breast --export-geojson
```

Two minor differences from upstream's `crop_cells.py` remain. Crops past the
slide edge are filled by the slide reader instead of white, and resizing uses
torchvision rather than OpenCV `INTER_AREA`. The bundle is a ViT-giant
(about 2.7 GB, fp32). No checkpoint is bundled or downloaded by the exporter;
consult the upstream license before using or sharing any checkpoint or
exported bundle.

### Detect nuclei with Cellpose for a cell classifier

Object-based crop classifiers (those whose `config.json` sets
`"object_based": true` and an `object_detection` other than `end2end`) get
their nuclei from a detector that WSInsight runs before patching. Besides
`stardist`, the detector can be [Cellpose](https://github.com/MouseLand/cellpose):

```json
"object_detection": {
  "name": "cellpose",
  "model": "cpsam_v2",
  "diameter_um": null,
  "flow_threshold": 0.4,
  "cellprob_threshold": 0.0,
  "batch_size": 8
}
```

Cellpose runs on level-0 pixels inside the tissue mask, block by block
(`block_size_px`, default 2048, with a `context_px` margin, default 64), and
each nucleus is kept once by the block that contains its centroid. The
classifier then sees one `patch_size_pixels` crop centred on every nucleus,
and `--export-geojson` writes the Cellpose contours. `diameter_um` is
converted to pixels with the slide's spacing; leave it `null` to let Cellpose
estimate it. Install the extra with `pip install 'wsinsight[cellpose]'`. `model`
takes either a Cellpose name (`cpsam_v2`, downloaded on first use) or the full
path to a local checkpoint.

StarDist works the same way. Its `object_detection` block may set `model_dir` to
a local StarDist 2D folder (`config.json`, `thresholds.json`, `weights_best.h5`),
which runs fully offline. Without it, `model` names a pretrained model
(default `2D_versatile_he`) that is downloaded on first use.

Available WSInsight model names:

- `CellViT-256-x20`
- `CellViT-256-x40`
- `CellViT-256-x40-AMP`
- `CellViT-SAM-H-x20`
- `CellViT-SAM-H-x40`
- `CellViT-SAM-H-x40-AMP`
- `CellViT-Virchow-x40-AMP`
- `hovernet_fast_pannuke`

> [!TIP]
> Use the wrapper's `--gpu <ID>|all` flag (or `CUDA_VISIBLE_DEVICES=…` for native) to pin to specific GPUs. The command prints an environment summary before inference begins.

### Multi-shard / parallel workflows

For per-shard multi-GPU parallel runs (one tmux window per GPU), use `./tmux-multi-gpu.sh` — it does its own per-shard invocations and is left untouched by the wrapper unification.

## Installation

WSInsight supports both a fully reproducible conda workflow and lighter manual installs if you already manage your own environment.

### Option A: Reproducible conda setup (recommended)

Run the following commands from the repository root to recreate the tested environment. Adjust the environment name if you need to keep multiple copies side-by-side. The steps below are also captured in [`conda-setup.sh`](conda-setup.sh) for convenience.

```bash
# reset any previous environment
source /opt/anaconda3/etc/profile.d/conda.sh   # adapt if conda lives elsewhere
conda deactivate || true
conda env remove -n wsinsight -y || true

# create a clean env with Python 3.11 + GDAL 3.11.3
conda create -n wsinsight python=3.11 gdal=3.11.3 "setuptools<67" -c conda-forge -y
conda activate wsinsight
python -m pip install --upgrade pip

# pin numpy < 2 across every install step via constraints.txt
python -m pip install -c constraints.txt "numpy<2"

# install heavy ML stacks first so CUDA dependencies settle early
python -m pip install -c constraints.txt \
  torch torchvision torch-geometric tensorflow keras stardist nvidia-ml-py

# HistomicsTK wheels are hosted externally; keep numpy pinned for ABI safety
python -m pip install \
  --trusted-host github.com \
  --trusted-host raw.githubusercontent.com \
  --trusted-host girder.github.io \
  --find-links https://girder.github.io/large_image_wheels \
  -c constraints.txt "numpy<2" pyvips histomicstk

# pre-install remaining heavy deps to reduce pip resolver backtracking
python -m pip install -c constraints.txt "numpy<2" \
  scikit-learn shapely geopandas pyproj rasterio pyogrio \
  openslide-python wsidicom paquo "wsinfer-zoo>=0.6.2" \
  igraph leidenalg s3fs boto3 platformdirs timm \
  tiffslide imagecodecs opencv-python-headless orjson click

# install WSInsight itself in editable mode (--no-build-isolation speeds up resolve)
python -m pip install -c constraints.txt --no-build-isolation -e .

# safety check: ensure numpy stayed below 2.0 (stardist requires it)
python -c "import numpy; v=numpy.__version__; assert int(v.split('.')[0]) < 2, f'numpy {v} >= 2.0; re-run: pip install -c constraints.txt \"numpy<2\"'"
```

Optionally, run a smoke test to ensure the CLI starts with representative environment variables:

```bash
S3_STORAGE_OPTIONS='{"profile":"saml"}' \
WSINSIGHT_ZOO_REGISTRY_PATH='/workspace/wsinsight/wsinsight/zoo/wsinsight-zoo-registry.json' \
WSINSIGHT_REMOTE_CACHE_DIR='/tmp' \
KERAS_HOME='/workspace/wsinsight/wsinsight/keras' \
wsinsight --help
```

> [!TIP]
> Every `python -m pip install …` line honors `constraints.txt`, keeping the dependency graph deterministic even as upstream wheels evolve.

### Option C: Docker (no local installation required)

A prebuilt GPU-enabled image is published to Docker Hub.  It includes all
dependencies (conda, GDAL, PyTorch, TensorFlow, WSInsight) so **no local
installation is needed** beyond Docker and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
# Pull the published image (the wrapper does this on first run; pull manually if you want)
docker pull huangchtw/wsinsight:latest
```

Use the unified wrapper (`-b docker`) rather than running `docker` directly:

```bash
# Native backend (default; uses your activated conda env):
./wsinsight.sh run \
  --wsi-dir slides/ \
  --results-dir results/ \
  --model breast-tumor-resnet34.tcga-brca --batch-size 32

# Docker backend (mounts DATA_DIR into the container, picks GPU):
export WSINSIGHT_DATA_DIR=/path/with/slides
./wsinsight.sh -b docker --gpu 0 run \
  --wsi-dir slides/ \
  --results-dir results/ \
  --model breast-tumor-resnet34.tcga-brca --batch-size 32
```

Inside the container the conda `wsinsight` environment is pre-activated, so any
`wsinsight` subcommand (`run`, `patch`, `infer`, `ncomp`, `export`, ...) works
identically to the native backend.

The legacy `wsinsight-docker-run.sh` wrapper (which had a slightly different
argument style) has been folded into `./wsinsight.sh -b docker`; it lives in
`bak_old_scripts/wsinsight-docker-run.sh` for reference.
repositories.

The cache lives at `/app/hf-cache` inside the container. `./wsinsight.sh -b docker`
mounts a named Docker volume (`wsinsight-hf-cache`) on that path so the
downloaded weights persist across container restarts — subsequent invocations
reuse the cache and skip re-downloading. To inspect or remove the cache:

```bash
docker volume inspect wsinsight-hf-cache
docker volume rm     wsinsight-hf-cache      # force a fresh download next run
```

If you invoke `docker run` directly (without the wrapper), add
`-v wsinsight-hf-cache:/app/hf-cache` to keep the same behaviour.

Alternatively, run a one-shot command without an interactive shell using the
wrapper's `--dry-run` flag to print the exact `docker run` it would issue:

```bash
WSINSIGHT_DATA_DIR=/workspace ./wsinsight.sh -b docker --gpu 0 --dry-run run \
  --wsi-dir slides --results-dir results --model breast-tumor-resnet34.tcga-brca
```

The output is the resolved `docker run ...` invocation; copy and adjust path
mappings as needed for one-off use. (For day-to-day work, prefer the wrapper
itself.)

> [!TIP]
> `--shm-size=32g` is recommended for multi-worker dataloaders.  The image bakes in `WSINSIGHT_ZOO_REGISTRY_PATH`, `KERAS_HOME`, and `HF_HOME=/app/hf-cache` so no environment setup is needed.

### Option B: Manual installation

1. **Install deep learning backends**

- Follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) for your OS / CUDA stack.
- (Optional) Bring in TensorFlow/Keras if you plan to convert models or run StarDist.
- Verify CUDA visibility with `python -c 'import torch; print(torch.cuda.is_available())'` and confirm your driver matches the [CUDA compatibility matrix](https://docs.nvidia.com/deploy/cuda-compatibility/).

1. **Install WSInsight**

- Stable PyPI: `python -m pip install wsinsight`
- Latest main: `python -m pip install git+https://github.com/huangch/wsinsight.git`
- Conda-Forge: `conda install -c conda-forge wsinsight` (use `mamba install` for faster solving)

1. **Install from source (development)**

```bash
git clone https://github.com/huangch/wsinsight.git
cd wsinsight
python -m pip install --editable .
pre-commit install
```

The editable install enables rapid iteration on CLI commands, model definitions, and docs. `pre-commit` keeps formatting/lint guards active during `git commit`.

## CLI Overview

Stable commands are available by default.  Experimental commands (`hplot`,
`hplot-finalize`, `icpp`, `iedp`, `niche`, `niche-profile`, `ecomp`, `tcomp`, `agg`, `import`) are hidden unless the
environment variable `WSINSIGHT_EXPERIMENTAL=1` is set; see
[Experimental Features](#experimental-features) below.

 Command            | Purpose
--------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
 `wsinsight run`    | Segment tissue, extract patches, execute model inference, and optionally run ncomp analytics and export (one-shot orchestration of `patch` → `infer` → `ncomp` → `export`). Pass `--ncomp` to enable neighborhood composition and `--export-geojson` / `--export-omecsv` to write GeoJSON / OME-CSV files at the end of the run.  Pass `--agg` (with `--agg-name` / `--agg-types`) to run density-gated aggregate detection as part of the same command. Experimental analytics (`--hplot`, `--niche`) require `WSINSIGHT_EXPERIMENTAL=1`.
 `wsinsight patch`  | Perform tissue segmentation, cache/crop patches to HDF5, and prepare metadata for later inference runs. By default, slides with existing patch outputs are skipped; pass `--overwrite` to regenerate.
 `wsinsight infer`  | Load cached patches, run the selected model, and produce per-cell CSV outputs. By default, slides with existing CSV outputs are skipped; pass `--overwrite` to regenerate. Enrich object CSVs with region-level probabilities via `--region-inference-dir`. Use the standalone `ncomp`/`export` commands (or `run`) for downstream analytics. Does **not** run analytics or export — use `run` for one-shot orchestration.
 `wsinsight reg`    | Post-hoc object-to-region registration: enrich existing object-level CSV outputs with `region_prob_*` columns derived from a separate region-level inference run (`-r`). Equivalent to running `infer` with `--region-inference-dir`, but works on already-completed runs without re-running inference. Use `--overwrite` to replace existing `region_*` columns.
 `wsinsight ncomp`  | Neighborhood composition analysis on existing cell-detection outputs. For each target cell, builds a Delaunay graph, collects k-hop neighbors, and records the cell-type composition of the local neighborhood. Outputs per-cell CSVs under `ncomp-outputs-csv/`.
 `wsinsight niche-profile` | Summarise each discovered niche by its dominant cell types, writing `niche-profile-composition.csv` under the results directory. Reads the per-cell labels produced by `niche`. Whole-slide H&E cohorts have no transcriptome, so no marker-gene table is produced. Experimental (`WSINSIGHT_EXPERIMENTAL=1`).
 `wsinsight export` | Merge all available per-cell analytics (inference, ncomp, and — when enabled — H-plot / niche) into `export-csv/` and write GeoJSON and/or OME-CSV files. Can be run any time after inference without repeating the full pipeline.
 `wsinsight tosbu`  | Convert patch-prediction CSVs into the `.txt` / `.json` formats used by the Stony Brook Biomedical Informatics viewers. Takes `RESULTS_DIR` and `OUTPUT` as positional arguments plus `--wsi-dir`, `--execution-id` and `--study-id`; `--make-color-text` additionally emits per-patch colour files (slow — tune with `--num-processes`).
 `wsinsight import` | **Experimental** (`WSINSIGHT_EXPERIMENTAL=1`). Import spatial-transcriptomics expression onto WSInsight cells: map each transcriptomics cell onto the registered H&E via the ST2WSI transform, match it to the nearest `model-outputs-csv` detection, and write one AnnData `.h5ad` per slide under `imported-xenium/` (never modifies `model-outputs-csv/`). Supports `--platform xenium` (raw Xenium directories) and `--platform xenium-h5ad` (annotated `.h5ad` inputs). Each matched detection's `model-outputs-csv` columns are carried onto the cell under a `model_` prefix (plus `model_cell_id`); optional per-cell sidecars added with `--include niche,hplot,ncomp` are merged under their own `niche_`/`hplot_`/`ncomp_` prefixes (`model` is always imported). Reads a `sptx-list://` manifest via `-s`/`--sptx-dir`; format is `path<TAB>sample_id<TAB>transform_dir` (columns 2 and 3 optional). For `xenium-h5ad`, column 3 should point to each sample's transform folder containing `registration_params.json`. Supports `--transform affine\|affine+bspline\|none`, `--genes`, `--include`, `--match-max-dist`, and `--dry-run` (report the cell↔detection hit-rate only, writing nothing).

Pick `run` when you want a one-liner for single slides or small batches; switch
to the explicit `patch` → `infer` → `ncomp` → `export` flow to resume large
jobs, share patch caches across model variants, or parallelize stages on
separate machines. `run` is the only command that orchestrates all stages —
`infer` focuses solely on model inference. Use the standalone `wsinsight ncomp`
command to (re-)run neighborhood analytics on existing inference outputs
without repeating inference. All commands share global options such as
`--log-level`. Use `wsinsight <command> --help` for the full option list,
including QuPath integration flags and segmentation controls.

## AI agents (MCP)

WSInsight ships an optional [Model Context Protocol](https://modelcontextprotocol.io/)
server that exposes the same CLI surface to MCP-aware clients
(Claude Desktop, the VS Code Copilot MCP integration, custom agents).
Install with `pip install 'wsinsight[mcp]'` and run `wsinsight-mcp`
(stdio by default; `--http 127.0.0.1:8765` for Streamable HTTP).
Each stable subcommand becomes an MCP tool whose input schema mirrors
its CLI parameters; long-running tools (`run`, `patch`, `infer`, `ncomp`)
return a `job_id` and are polled via `job_status` / `job_logs` /
`cancel_job`. See [`wsinsight/mcp/README.md`](wsinsight/mcp/README.md)
for client config snippets, the full tool list, and concurrency / GPU
pinning details.

### Human-in-the-loop agentic architecture

The MCP server is the entry point for a larger human-in-the-loop stack
that lets people drive WSInsight in natural language while keeping a human
in control of every result.

![Human-in-the-loop agentic architecture](docs/_static/architecture.drawio.png)

- **Conversational interfaces** — users issue chat commands from Telegram
  or Discord, or interact directly through the Web UI.
- **Agentic AI layer (OpenClaw / Hermes)** — a planner decomposes the task,
  a tool router calls MCP/API tools, memory holds context and state, an
  orchestrator manages flow control, and a summarization step returns
  human-readable results.
- **[ClawSight](https://github.com/huangch/clawsight)** bridges the agent
  layer to WSInsight over MCP, while **ClawPyter** exposes a REST API for
  Jupyter collaboration.
- **WSInsight ecosystem** — the WSInsight engine produces results and
  artifacts that flow back to the user and into QuPath, OMERO+, and Jupyter
  for visualization and review, so a human validates the analysis at each
  step.

## Results Layout

```text
<results-dir>/
├── masks/
│   └── <slide>.jpg                 Tissue thumbnail with segmentation contours (not a binary mask)
├── patches/
│   └── <slide>.h5                  HDF5 patch files (produced by patch / run)
├── model-outputs-csv/
│   └── <slide>.csv                 Per-patch/cell inference results
├── model-outputs-geojson/
│   └── <slide>.geojson             GeoJSON from reg --export-geojson (region-registered)
├── model-outputs-omecsv/
│   └── <slide>.ome.csv.gz          OME-CSV from reg --omecsv (region-registered)
├── imported-xenium/
│   └── <sample_id>.h5ad            Spatial-transcriptomics expression mapped onto cells (wsinsight import)
├── hplot-outputs-csv/
│   ├── hplots/<slide>.csv          Per-layer H-plot curve (one row per layer)
│   └── cells/<slide>.csv           Per-cell data with spatial annotations
├── hplot-outputs.csv               Aggregated H-plot curve (all slides)
├── icpp-outputs-csv/
│   ├── paths/<slide>.csv           Path fates, termination reasons, entry and lengths
│   ├── nodes/<slide>.csv           Path coordinates and cumulative arc length in µm
│   ├── profiles/<slide>.csv        Cell-type composition along each path
│   └── metadata/<slide>.json       Input/settings and output checksums
├── iedp-outputs-csv/
│   ├── anchors/<slide>.csv         Border anchors with inside/outside target counts
│   ├── null/<slide>.csv            Label-permutation null counts per anchor
│   ├── profiles/<slide>.csv        Composition along each anchor's border profile
│   ├── metadata/<slide>.json       Input/settings and output checksums
│   ├── thresholds.json             Cohort thresholds (patient-weighted, bootstrap CIs)
│   ├── anchor_labels.csv           Per-anchor local I/E/D scores and I/E/D/M/U labels
│   ├── slide_summary.csv           Per-slide Global-IED scores and label fractions
│   └── patient_summary.csv         Per-patient mean Global-IED scores and fractions
├── ncomp-outputs-csv/
│   └── <slide>.csv                 Per-cell (node-level) composition
├── ecomp-outputs-csv/
│   └── <slide>.csv                 Per-edge composition
├── tcomp-outputs-csv/
│   └── <slide>.csv                 Per-triad composition + geometry
├── niche-outputs-csv/
│   ├── cells/<slide>.csv           Per-cell niche labels + features
│   └── niches/<slide>.csv            Annotation-level merged niche regions
├── niche-outputs-geojson/                (with --export-geojson)
│   ├── cells/<slide>.geojson        GeoJSON cell detections with niche labels
│   └── niches/<slide>.geojson         GeoJSON niche region annotations
├── graphs/
│   └── <slide>.h5                  Cached Delaunay triangulation (shared by hplot/ncomp/niche)
├── export-csv/
│   └── <slide>.csv                 Merged per-cell CSV (inference + hplot + ncomp + niche)
├── export-geojson/
│   └── <slide>.geojson             GeoJSON export (wsinsight export --geojson)
├── export-omecsv/
│   └── <slide>.ome.csv.gz          OME-CSV export (wsinsight export --omecsv)
└── <command>_metadata_*.json       Per-command run log — every subcommand (run,
                                    patch, infer, export, reg, ncomp, ecomp,
                                    tcomp, hplot, hplot-finalize, icpp, iedp,
                                    niche, niche-profile, agg, import) writes one with the
                                    same {command, params, runtime, timestamp}
                                    schema; patch/infer also record the model.
```

## Output File Formats

### `patches/<slide>.h5`

Cached patch coordinates (and optionally images) produced by `patch` or `run`. One HDF5 file per slide.

 Dataset / Attribute                        | Shape / Type       | Description
--------------------------------------------|--------------------|-----------------------------------------------------------------------
 `/coords`                                  | (N, 2) int32       | Top-left patch coordinates (x, y) at level 0
 `/coords` → `patch_size` (attr)            | int32              | Side length of each patch in pixels
 `/coords` → `patch_level` (attr)           | int32              | WSI magnification level (always 0)
 `/coords` → `patch_spacing_um_px` (attr)   | float64            | Microns-per-pixel used for coordinate calculation
 `/coords` → `tile_dim` (attr, optional)    | int32[2]           | Tiling dimensions `[width, height]` for end-to-end models
 `/images` (optional)                       | (N, H, W, 3) uint8 | RGB patch images (when `--cache-image-patches` is used)
 `/polygons/coords` (optional)              | (K, 2) float32     | Patch or detection polygon vertices (ragged array)
 `/polygons/offsets` (optional)             | (M+1,) int64       | Ragged array offsets: polygon *i* = `coords[offsets[i]:offsets[i+1]]`
 `/slide` → `slide_path` (attr, optional)   | utf-8 string       | Original WSI file path
 `/slide` → `slide_mpp` (attr, optional)    | float64            | Microns-per-pixel of the WSI
 `/slide` → `slide_width` (attr, optional)  | float64            | WSI width in pixels
 `/slide` → `slide_height` (attr, optional) | float64            | WSI height in pixels

### `model-outputs-csv/<slide>.csv`

Produced by `infer`, `run`, and `reg`.

 Column                                                        | Notes
---------------------------------------------------------------|-------------------------------------------------------------------------
 `minx`, `miny`                                                | Top-left corner of the patch/detection bounding box (pixels)
 `width`, `height`                                             | Bounding box size (pixels)
 `prob_<class>`                                                | Model probability for each class (e.g. `prob_tumor`, `prob_lymphocyte`)
 `qupath_detection_parent`                                     | Parent annotation name — only with `--qupath-measurement-detection-dir`
 `region_minx`, `region_miny`, `region_width`, `region_height` | Matched region bounding box — only with `--region-inference-dir`
 `region_prob_<class>`                                         | Region-level class probabilities — only with `--region-inference-dir`

### `hplot-outputs-csv/hplots/<slide>.csv`

Per-layer H-plot curve produced by `hplot` or `run --hplot`.

 Column              | Description
---------------------|--------------------------------------------------------------------------------------
 `layer`             | Integer layer index; 0 = base-region boundary, negative = inside, positive = outside
 `target_type_prop`  | Proportion of target cells at this layer
 `target_type_count` | Count of target cells
 `base_type_prop`    | Proportion of base cells
 `base_type_count`   | Count of base cells
 `all_type_count`    | Total cell count
 `distance`          | Cumulative µm distance from the border

### `hplot-outputs-csv/cells/<slide>.csv`

Per-cell file: the original `model-outputs-csv/<slide>.csv` extended with spatial columns.

 Column                            | Description
-----------------------------------|----------------------------------------------------------------------------------------------------------------
 `minx`, `miny`, `width`, `height` | Inherited from inference output
 `prob_<class>`                    | Inherited from inference output
 `center_x`, `center_y`            | Cell centre in pixels
 `is_base_type`                    | `True` if the cell's predicted class is a base type
 `is_target_type`                  | `True` if the cell's predicted class is a target type
 `signed_distance_to_border`       | Hop distance to the base-region boundary; negative = inside, 0 = border, positive = outside, NaN = unreachable

### `hplot-outputs.csv`

Cohort-level H-plot curve aggregated across all slides. Produced by `hplot`, `run --hplot`, or `hplot-finalize`.

Columns: `id`, `layer`, `target_prop`, `target_count`, `base_prop`, `base_count`, `all_count`, `distance`

### `ncomp-outputs-csv/<slide>.csv`

Per-cell neighborhood composition produced by `ncomp` or `run --ncomp`.

 Column                       | Description
------------------------------|-------------------------------------------------------------------
 `center_x`, `center_y`       | Cell centre in pixels
 `cell_type`                  | Predicted cell type (argmax of `prob_*` columns)
 `neighborhood_size`          | Number of k-hop graph neighbors (excluding self)
 `neighborhood_<class>_count` | Count of neighbors of each class; one column per model class
 `neighborhood_<class>_prop`  | Proportion of neighbors of each class; one column per model class

### `niche-outputs-csv/cells/<slide>.csv`

Per-cell niche labels and features produced by `niche` or `run --niche`.

 Column                               | Description
--------------------------------------|----------------------------------------------------------------
 All columns from `model-outputs-csv` | Inherited inference + region columns
 `niche_cluster`                        | Integer cluster label assigned by KMeans (or Leiden-derived k)
 `feature_normalized_*`               | Normalized DGI embedding features (one column per dimension)
 `feature_raw_*`                      | Raw DGI embedding features (one column per dimension)

### `niche-outputs-csv/niches/<slide>.csv`

Annotation-level merged niche regions produced by `niche` or `run --niche`. Adjacent cells sharing the same `niche_cluster` are dissolved into contiguous polygonal regions.

### `graphs/<slide>.h5`

Cached Delaunay triangulation shared by `hplot`, `ncomp`, and `niche`. Created on the first run and reused on subsequent runs to skip the expensive `scipy.spatial.Delaunay` computation. The cache stores **unpruned** edges; each command applies its own distance threshold at load time.

The file is automatically invalidated and rebuilt when the underlying `model-outputs-csv/<slide>.csv` changes (detected via cell count and a SHA-256 hash of cell centres).

HDF5 layout:

 Dataset / Attribute   | Shape / Type | Description
-----------------------|--------------|-----------------------------------------------------------------
 `num_cells` (attr)    | int64        | Row count — fast staleness check
 `mpp` (attr)          | float64      | Microns-per-pixel used for cell centre computation
 `centers_hash` (attr) | bytes        | SHA-256 of `cell_centers` bytes — bulletproof staleness check
 `cell_centers`        | (N, 2) int32 | Cell centres (`center_x`, `center_y`), row-aligned with the CSV
 `simplices`           | (M, 3) int32 | Raw Delaunay triangles (3 vertex indices each)
 `edges_source`        | (E,) int32   | Unique undirected edges — source vertex
 `edges_target`        | (E,) int32   | Unique undirected edges — target vertex
 `edges_length`        | (E,) float64 | Euclidean edge length in pixels

### `export-csv/<slide>.csv`

Merged per-cell CSV produced by `build_export_csvs()` (called programmatically via `wsinsight.export_helpers`). Left-joins `model-outputs-csv`, `hplot-outputs-csv/cells`, `ncomp-outputs-csv`, and `niche-outputs-csv/cells` on shared geometry keys.

 Column                                                    | Description
-----------------------------------------------------------|-------------------------------------------
 All columns from `model-outputs-csv/<slide>.csv`          | Inherited inference + region columns
 `center_x`, `center_y`                                    | Cell centre (added if absent)
 `is_base_type`, `is_target_type`                          | From H-plot cells output (when available)
 `signed_distance_to_border`                               | From H-plot cells output (when available)
 `cell_type`, `neighborhood_size`                          | From ncomp output (when available)
 `neighborhood_<class>_count`, `neighborhood_<class>_prop` | From ncomp output (when available)
 `niche_*`                                                   | From niche cell output (when available)
 `feature_normalized_*`, `feature_raw_*`                   | From niche cell output (when available)

## Key Parameters

### Pixel Spacing and Slide Inputs

 Option           | Applies to                | Description
------------------|---------------------------|--------------------------------
 `--spacing-um-px` | `run`, `patch`           | `0` (default) reads the spacing from the slide metadata and fails if the slide carries none. Any value above `0` **overrides** the metadata, for slides whose recorded spacing is wrong or missing.
 `-i / --wsi-dir`  | `run`, `patch`, `infer`, `reg`, `import` | Slide directory. Only the stages that read slide pixels take one.

`patch` records the spacing it used in `patches/<slide>.h5`. The analysis
stages — `ncomp`, `ecomp`, `tcomp`, `agg`, `hplot`, `niche` — read the slide
list and spacing back from there, so one `--spacing-um-px` governs the whole
pipeline and those commands take no `--wsi-dir` at all (as `export`,
`hplot-finalize` and `niche-profile` never have).

> `reg` has its own `--spacing-um-px`, which is a fallback: there the slide
> metadata still wins when `--wsi-dir` is supplied.

### Neighborhood Composition (`--ncomp-*` options in `run` and `wsinsight ncomp`)

 Option                          | Default | Description
---------------------------------|---------|--------------------------------------
 `--max-neighbor-distance` | `25.0`  | Maximum Delaunay edge length in µm
 `--k`                     | `2`     | k-hop neighborhood radius
 `--overwrite`                   | off     | Recompute existing per-slide outputs

### Model Selection

 Option                 | Applies to              | Description
------------------------|-------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
 `-m / --model`         | `run`, `patch`, `infer` | Name of a registered model from the WSInsight / WSInfer Model Zoo. Mutually exclusive with `--config`, `--model-path`, and `--zoo-model-dir`.
 `-c / --config`        | `run`, `patch`, `infer` | Path to a custom JSON model configuration file (see `wsinsight/schemas/model-config.schema.json`). Must be paired with `--model-path`. Mutually exclusive with `--model` and `--zoo-model-dir`.
 `-p / --model-path`    | `run`, `patch`, `infer` | Path to the custom TorchScript weights. Required when `--config` is used. Mutually exclusive with `--model` and `--zoo-model-dir`.
 `-z / --zoo-model-dir` | `run`, `patch`, `infer` | Path to a folder containing `config.json` and `torchscript_model.pt`. Shorthand for `--config` + `--model-path`. Mutually exclusive with `--model`, `--config`, and `--model-path`.

### Inference Performance

 Option               | Default | Applies to     | Description
----------------------|---------|----------------|----------------------------------------------------------------------------------------------------
 `-b / --batch-size`  | `32`    | `run`, `infer` | Batch size for model inference. Increase for multi-GPU setups.
 `-n / --num-workers` | auto    | `run`, `infer` | Dataloader workers feeding patches to PyTorch. Default heuristic: `min(2 × GPU count, CPU count)`.
 `--export-workers`   | auto    | `run`, `infer`, `export` | Worker processes for GeoJSON/OME-CSV export. Default reserves headroom for inference.
 `--export-object-type` | `detection` | `run`, `export` | Object type written to GeoJSON / OME-CSV (`detection` or `annotation`).
 `--stitch-workers`   | auto    | `run`, `infer`  | Thread pool size for TileFuse object-based detection stitching. Default: `min(8, CPU // 2)`.

## Example Workflows

### Run inference + ncomp + export in a single command

```bash
wsinsight run \
  --wsi-dir slides/ \
  --results-dir results/ \
  --model pancancer-lymphocytes-inceptionv4.tcga \
  --batch-size 32 \
  --ncomp \
  --export-geojson \
  --export-omecsv
```

### Running on a multi-GPU cluster with tmux

For large cohorts on a multi-GPU node, split your slide list into per-GPU shards and run
them in parallel inside a tmux session. Each pane pins one GPU via
`CUDA_VISIBLE_DEVICES` and processes its own shard of slides.

**1. Split slides into shards** (one file per GPU):

```bash
# Example: 8 GPUs → 8 shard files
split -n l/8 --numeric-suffixes=0 --additional-suffix=.txt \
  slides_all.txt datasets/slides_part_
```

**2. Launch a tmux session with one pane per GPU:**

```bash
#!/bin/bash
tmux new-session -d -s wsinsight

# Create a 4×2 grid (4 rows, 2 columns = 8 panes)
tmux split-window -v -t wsinsight:0.0
tmux split-window -v -t wsinsight:0.1
tmux split-window -v -t wsinsight:0.2
tmux select-layout -t wsinsight:0 even-vertical
tmux split-window -h -t wsinsight:0.0
tmux split-window -h -t wsinsight:0.4
tmux split-window -h -t wsinsight:0.6

# Layout:
# [pane 0 | pane 1]   GPU 0 / GPU 4
# [pane 2 | pane 3]   GPU 1 / GPU 5
# [pane 4 | pane 5]   GPU 2 / GPU 6
# [pane 6 | pane 7]   GPU 3 / GPU 7

ZOO=/path/to/zoo-model
OUT=results/
BATCH=20

for i in 0 1 2 3 4 5 6 7; do
    part=$(printf "%02d" "$i")
    tmux send-keys -t wsinsight:0.$i \
        "CUDA_VISIBLE_DEVICES=$i wsinsight run -b $BATCH -i datasets/slides_part_${part}.txt -z $ZOO -o $OUT" Enter
done

tmux attach -t wsinsight
```

All panes share the same `--results-dir`, so outputs merge automatically.

See `tmux-multi-gpu.sh` in the repository root for a ready-to-use script.

> [!TIP]
> Adapt the number of panes and GPU assignments to your hardware. For 4 GPUs, use a 2×2
> grid; for 2 GPUs, a simple horizontal split suffices.

### Run neighborhood composition on existing inference outputs

```bash
wsinsight ncomp \
  --results-dir results/ \
  --k 2
```

### Export merged analytics to GeoJSON / OME-CSV

```bash
wsinsight export \
  --results-dir results/ \
  --geojson \
  --omecsv \
  --export-workers 8
```

### Enrich object CSVs with region probabilities post-hoc

```bash
wsinsight reg \
  --results-dir results-cellvit/ \
  --region-inference-dir results-region/ \
  --overwrite
```

## Experimental Features

The commands and flags below are **research features under active development**.
Their CLI flags, output directory layouts, and column schemas may change without
notice in future releases.  They are hidden from `wsinsight --help` and refuse
to run unless you opt in with:

```bash
export WSINSIGHT_EXPERIMENTAL=1
```

`wsinsight schema` always emits the full schema so downstream tools (the
QuPath extension, etc.) can discover every command; only invocation is gated.

### Experimental commands

 Command                    | Purpose
----------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
 `wsinsight hplot`          | Standalone H-plot analysis on existing inference outputs. Requires cell-type-aware model outputs and both `--base-types` and `--target-types`. Computes layer-wise cell-type proportions from tumour boundary outward. Outputs under `hplot-outputs-csv/`.
 `wsinsight hplot-finalize` | Aggregate per-slide H-plot intermediates into a single `hplot-outputs.csv`. Use after running parallel `hplot` jobs that share the same `--results-dir`.
 `wsinsight icpp`           | Infer KDE-guided paths from target cells outside an H-Plot base region, and record virtual-neighborhood composition along each path.
 `wsinsight iedp`           | Label H-Plot border points as inflamed / excluded / desert from target-cell counts inside and outside the base region, with cohort thresholds from a label-permutation null.
 `wsinsight ecomp`          | Edge-level composition analysis. For each Delaunay edge, builds the line graph, collects k-hop edge neighbors, and records the composition of edge types in the local neighborhood. Outputs per-edge CSVs under `ecomp-outputs-csv/`.
 `wsinsight tcomp`          | Triad-level composition analysis. For each Delaunay triangle, builds the dual graph (triads sharing ≥1 vertex), collects k-hop triad neighbors, and records the composition of triad types plus per-triad geometry (area, perimeter, regularity). Outputs per-triad CSVs under `tcomp-outputs-csv/`.
 `wsinsight niche`            | Niche analysis across a cohort of slides. Builds per-slide Delaunay cell graphs, trains a global Deep Graph Infomax (DGI) encoder, clusters the resulting embeddings, and writes per-cell niche labels plus annotation-level region merges under `niche-outputs-csv/`. Pass `--export-geojson` to also write GeoJSON files under `niche-outputs-geojson/`. Cross-slide analysis — cannot be parallelized across GPU shards.
 `wsinsight agg`            | Cell-type aggregate analysis on existing inference outputs. Detects connected, density-gated aggregates of a chosen cell-type set (`--types`, e.g. `t_cell,b_cell` → TLS) over the cached Delaunay graph, contracts them into a quotient graph, and writes namespaced outputs under the product label `--name`: an `object_<name>_prob_<name>` per-cell membership column (upserted into `model-outputs-csv/`), a per-aggregate sidecar under `agg-<name>-outputs-csv/`, and an `agg/<name>/` subgroup in `graphs/<slide>.h5`. The name is selectable in `hplot` via `--base-by aggregate` / `--target-by aggregate`.

Experimental stages can also be invoked inline from `wsinsight run` via
`--hplot` / `--niche` (when `WSINSIGHT_EXPERIMENTAL=1`).  `icpp` / `iedp` / `ecomp` / `tcomp` / `agg` are
standalone only.

### Inferred Cellular Path Profiling (ICPP)

After inference and H-Plot, trace each target cell **outside** the H-Plot base
region along the normalized gradient of the base-cell KDE, integrated with
RK4. These paths are inferred from static cell locations; they are not observed
cell movements. The H-Plot base region is a neighborhood-enrichment rule, not
a pathologist-confirmed anatomical boundary.

```bash
export WSINSIGHT_EXPERIMENTAL=1
./wsinsight.sh hplot -o results/ --base-types neoplastic --target-types inflammatory
./wsinsight.sh icpp -o results/
```

Use the model's actual class names. ICPP reads H-Plot's per-cell base/target
flags and the patch-stage microns-per-pixel, and reconstructs the Delaunay graph
from the stored cell centers. `--k`, `--n`, `--r`, and
`--max-neighbor-distance` **must match the preceding H-Plot run**; incompatible
cell-layer results are rejected, but equal layers do not prove the parameters
were identical. For example, if H-Plot used `--n 10 --r 0.2`, pass those same
options to ICPP.

Default KDE bandwidth, grid spacing, and RK4 step are 30, 5, and 5 µm.
Tracing stops after 50 µm of arc length following first entry, at a maximum
total length of 500 µm, or earlier on stagnation, a loop, invalid virtual
neighborhood, or insufficient observation support. Support means that sampled
points along a segment are within 40 µm of a detected cell; it is **not** a
tissue mask and does not guarantee that the segment stays inside tissue.
The numerical entry point is found by testing each integration step and
bisecting the first outside-to-inside step; very narrow intervening regions
may be missed.

Profiles use a temporary Delaunay query node and the same H-Plot k-hop
enrichment rule. They are sampled every 10 µm, anchored at entry when there
is one; the final endpoint is also retained. `signed_boundary_arc_um` is
positive before entry and negative after entry, and is blank when no entry
was found. A value of −50 µm means 50 µm **along the path after entry**; it
does not guarantee that the path remained in the base region. Invalid
neighborhoods have blank proportions and an explicit failure reason.
Class proportions use the highest-probability predicted cell type. In the
outputs, `cell_index` is the zero-based row position in the H-Plot cells CSV;
coordinates in µm use the same slide origin as its pixel coordinates.

By default all eligible target cells are traced. `--max-origins N` optionally
samples at most N starting cells **per slide before tracing**, using `--seed`;
it is not a per-patient cap and does not guarantee N complete paths. Whole-slide
tracing is single-process and can require substantial time, memory, and disk
space; consider `--max-origins` for an initial pilot. For downstream mcXAE,
separately select paths that cover every desired profile
position with valid neighborhoods, group slides by patient as needed, and
apply any per-patient sampling limit there. Existing outputs are reused only
when input/settings and output checksums match; use `--overwrite` to replace
different or incomplete outputs. ICPP does not run mcXAE itself.

### IED-Profiling (inflamed / excluded / desert)

`iedp` reuses the ICP-Profiling path engine, but starts from the H-Plot border
instead of target cells. Border cells (layer 0) are thinned to one anchor per
`--anchor-spacing-um` grid cell (at most `--max-anchors` per slide). From each
anchor the base-cell KDE is ascended into the base region to its density
maximum (no length limit unless `--inside-um` is given) and descended
out of it to a natural endpoint (no length limit unless `--outside-um` is
given). With `--outside-coast-ratio r`, an outward path whose KDE gradient falls
below `r` times its value at the anchor keeps its previous heading instead of
stopping in flat stroma, until it has no cell within `--support-um`, leaves the
image, reaches `--outside-um`, or meets another base-cell cluster ahead (off by
default). Virtual H-Plot neighborhoods are sampled every
`--profile-spacing-um`. Per side, the union of neighborhood cells gives the target
count `k`, the non-base count `nb` and the total `n`.

```bash
export WSINSIGHT_EXPERIMENTAL=1
./wsinsight.sh hplot -o results/ --base-types neoplastic --target-types inflammatory
./wsinsight.sh iedp -o results/ --patient-map patients.csv
```

The H-Plot, ICPP and IEDP graph defaults (`--max-neighbor-distance 26`, `--k 2`,
`--n 12`, `--r 0.59`) and the IEDP KDE bandwidth (10 µm) were selected by
held-out tumour-border agreement on TIGER H&E ROIs. Earlier releases used 25 µm,
`n 8`, `r 0.5` and a 30 µm IEDP bandwidth; pass those options to reproduce
older results. ICPP keeps its 30 µm bandwidth.

Each anchor gets local scores, with `p~ = (k + 0.5) / (n + 1)`:
`I_score = p~(k_in, n_in)` (target / all cells inside),
`E_score = p~_out / (p~_in + p~_out)` and `D_score = 1 - max(p~_in, p~_out)`
(target / non-base cells). Labels, in order (IED rule v2): **U** if either side
has fewer than `--min-cells` non-base cells; **I** if `I_score > tau_I`; **E**
if `E_score > tau_E` and the outside is not target-scarce
(`D_score <= tau_D`); **D** if `D_score > tau_D`; **M** otherwise.
`tau_I` and `tau_E` are `--q-high` quantiles and `tau_D` the `--q-mid` quantile
of a label-permutation null (`--n-permutations` per slide; all labels permuted
within inside/outside for `tau_I`, target labels over all non-base cells for
`tau_E`/`tau_D`) that uses only cell positions and labels, never outcomes.
Every patient has equal weight; pass `--patient-map` (CSV with
`slide_id,patient`) when a patient has several slides, otherwise each
slide is its own patient. CIs come from a patient bootstrap (`--n-boot`). To
apply thresholds from another cohort, pass `--thresholds thresholds.json`
(keys `tau_I`, `tau_E`, `tau_D`).

Each slide is summarised as **Global-IED** in `slide_summary.csv`:
`global_I_score` and `global_D_score` are the mean local scores of determinate
(non-U) anchors; `global_E_score` is the mean over determinate non-D anchors
(empty if none), because without target cells on either side the smoothed E
score carries no gradient; `global_{I,E,D,M}_label` is the fraction of
determinate anchors with that label and `global_label` the most frequent label.
`patient_summary.csv` averages these over each patient's slides with equal
weight.

Per-slide anchors, null counts and profiles are cached and reused under the
same rules as ICPP (`--overwrite` to replace). The cohort stage (thresholds,
labels, summaries) is recomputed on every run. `--k`, `--n`, `--r` and
`--max-neighbor-distance` must match H-Plot; `--target-types` optionally
replaces H-Plot's target classes. `--device cuda:N` runs tracing and the null
on a GPU.

**Caveat for H&E.** The excluded phenotype is defined by CD8 T cells. H&E
classifiers pool lymphocytes (or all inflammatory nuclei), so on H&E E measures
an inside/outside lymphocyte gradient, not CD8 exclusion; I and D are less
affected. Prefer a CD8-resolved target class when one is available.

### Simplicial composition hierarchy — `ncomp` / `ecomp` / `tcomp`

WSInsight's three composition commands form a symmetric simplicial hierarchy
on the Delaunay triangulation (`ncomp` is stable; `ecomp` / `tcomp` are
experimental):

 Command  | Simplex       | Unit                      | Adjacency     | Graph        | Output dir
----------|---------------|---------------------------|---------------|--------------|----------------------
 `ncomp`  | 0-simplex (n) | cell                      | Delaunay edge | primal       | `ncomp-outputs-csv/`
 `ecomp`  | 1-simplex (e) | Delaunay edge             | shared vertex | line graph   | `ecomp-outputs-csv/`
 `tcomp`  | 2-simplex (t) | Delaunay triad (triangle) | shared vertex | dual graph   | `tcomp-outputs-csv/`

All three share the same Delaunay cache (`graphs/<slide>.h5`), the same 25 µm
default edge filter, and the same 2-hop default neighborhood radius.  Only
`tcomp` emits per-triad geometry (area µm², perimeter µm, regularity ∈ [0, 1]
where 1.0 is equilateral).  Edges and triads are **not** merged into
`export-csv/` (different primary keys).

All three accept `--format csv|h5ad` and, for CSV only, `--compression none|gzip`
(`--{ncomp,ecomp,tcomp}-format` / `-compression` in `run`). `gzip` writes
`<cmd>-outputs-csv/<slide>.csv.gz`; `h5ad` writes `<cmd>-outputs-h5ad/<slide>.h5ad`, an
AnnData with `X` = `neighborhood_<type>_prop`, `layers["counts"]` =
`neighborhood_<type>_count`, `var_names` = cell types, all other columns in `obs`, and
centroids in `obsm["spatial"]`. `--format h5ad --compression gzip` is rejected. `export`
and `import` read any of these. Without `--overwrite`, an existing output of the chosen
format (`.csv` or `.csv.gz` count as CSV) is kept.

### H-Plot parameters (`--hplot-*` options in `run` and `wsinsight hplot`)

 Option                                  | Default  | Description
-----------------------------------------|----------|-------------------------------------------------------------------------------
 `--base-types`                    | required | Comma-separated base cell types that define the tumour cluster (e.g. `tumor`)
 `--target-types`                  | required | Comma-separated target cell types to track across layers (e.g. `lymphocyte`)
 `--base-by`   | `celltype` | Interpret `--base-types` as `celltype`, `niche`, or `aggregate` names
 `--target-by` | `celltype` | Interpret `--target-types` as `celltype`, `niche`, or `aggregate` names
 `--max-neighbor-distance`         | `25.0`   | Maximum Delaunay edge length in µm
 `--k`                             | `2`      | k-hop neighborhood radius for region detection
 `--n`                             | `8`      | Minimum neighborhood size for base-region membership
 `--r`                             | `0.5`    | Minimum base-type fraction for base-region membership
 `--range-min`                     | `None`   | Innermost layer index (≤ 0) to include in metrics
 `--range-max`                     | `None`   | Outermost layer index (≥ 1) to include in metrics
 `--samples-with-valid-range-only` | off      | Exclude slides that do not fully cover `[range-min, range-max]`
 `--overwrite`                           | off      | Recompute existing per-slide outputs

### Edge Composition parameters (`--ecomp-*` options)

 Option             | Default | Description
--------------------|---------|--------------------------------------
 `--max-edge` | `25.0`  | Maximum Delaunay edge length in µm
 `--k`        | `2`     | k-hop neighborhood radius (line graph)
 `--no-neighborhood` | off | Skip k-hop aggregation; one row per edge, no `neighborhood_*` columns (much faster)
 `--format` | `csv` | `h5ad` writes `<cmd>-outputs-h5ad/<slide>.h5ad` (AnnData) instead of CSV
 `--compression` | `none` | `gzip` writes `<slide>.csv.gz` instead of `<slide>.csv` (CSV only; lossless; ~5–7× smaller)
 `--overwrite`      | off     | Recompute existing per-slide outputs

### Triad Composition parameters (`--tcomp-*` options)

 Option             | Default | Description
--------------------|---------|-------------------------------------------------------------------------
 `--max-edge` | `25.0`  | Longest-edge threshold (µm); triads with any edge above this are pruned
 `--k`        | `2`     | k-hop neighborhood radius (dual graph)
 `--no-neighborhood` | off | Skip k-hop aggregation; one row per triad, no `neighborhood_*` columns (much faster)
 `--format` | `csv` | `h5ad` writes `<cmd>-outputs-h5ad/<slide>.h5ad` (AnnData) instead of CSV
 `--compression` | `none` | `gzip` writes `<slide>.csv.gz` instead of `<slide>.csv` (CSV only; lossless; ~5–7× smaller)
 `--overwrite`      | off     | Recompute existing per-slide outputs

### niche parameters (`--niche-*` options in `run` and `wsinsight niche`)

 Option             | Default | Description
--------------------|---------|------------------------------------------------------------------------------------
 `--hoptimus`   | off     | Enable H-Optimus tissue morphology features (requires GPU + timm)
 `--hoptimus-only` | off  | Use only H-Optimus features for niche and skip k-hop composition features (requires `--hoptimus`)
 `--hoptimus-pca-dim` | raw (unset) | Optional PCA dimensionality for H-Optimus embeddings; if omitted, raw H-Optimus features are used (no PCA)
 `--clusters`   | auto    | Number of KMeans clusters; when omitted, determined via Leiden community detection
 `--leiden-res` | `0.5,1.0,2.0` | Comma-separated Leiden resolutions to sweep when `--clusters` is omitted
 `--embed-dim`  | `32`    | Dimensionality of the DGI cell embedding (8–256)
 `--epochs`     | `300`   | Upper bound on DGI encoder training epochs. Early stopping is always active, so training may finish sooner
 `--patience`   | `20`    | Early-stopping patience: stop after this many consecutive epochs without a mean-loss improvement > `--min-delta`
 `--min-delta`  | `1e-4`  | Minimum relative mean-loss improvement required to reset the early-stopping patience counter
 `--min-epochs` | `50`    | Never trigger early stopping before this many epochs have elapsed
 `--amp`        | off     | Enable CUDA automatic mixed precision for DGI training (faster, lower GPU memory; no effect on CPU/MPS)
 `--seed`       | `0`     | Random seed for the niche pipeline (DGI training, Leiden sweep, KMeans), for reproducible niche ids
 `--export-geojson` | off     | Export niche results to GeoJSON files under `niche-outputs-geojson/`
 `--overwrite`      | off     | Delete cached checkpoints and recompute from scratch

### Aggregate parameters (`--agg-*` options in `wsinsight agg`)

 Option                          | Default  | Description
---------------------------------|----------|---------------------------------------------------------------------------------
 `--name`                    | required | Product label (lower-case `[a-z0-9_]+`, e.g. `tls`); namespaces every artifact and is selectable in `hplot` via `--base-by aggregate` / `--target-by aggregate`
 `--types`                   | required | Comma-separated ingredient cell types that may join the aggregate (e.g. `t_cell,b_cell`)
 `--max-neighbor-distance`   | `25.0`   | Maximum Delaunay edge length in µm
 `--k`                       | `2`      | k-hop neighborhood radius for the density gate
 `--n`                       | `8`      | Minimum neighborhood size for region membership
 `--r`                       | `0.5`    | Minimum ingredient-type fraction for region membership
 `--min-size`                | `10`     | Drop aggregates with fewer than this many cells
 `--overwrite`                   | off      | Recompute existing per-slide outputs for this name

`agg` writes three namespaced artifacts: an `object_<name>_prob_<name>`
membership column upserted into `model-outputs-csv/<slide>.csv` (siblings
preserved, so multiple `--name` runs coexist), a per-aggregate sidecar
under `agg-<name>-outputs-csv/<slide>.csv`, and an `agg/<name>/` quotient-graph
subgroup inside `graphs/<slide>.h5`.

### Experimental example workflows

Run inference + all experimental analytics + export in a single command:

```bash
export WSINSIGHT_EXPERIMENTAL=1

wsinsight run \
  --wsi-dir slides/ \
  --results-dir results/ \
  --model pancancer-lymphocytes-inceptionv4.tcga \
  --batch-size 32 \
  --hplot \
  --hplot-base-types tumor \
  --hplot-target-types lymphocyte \
  --hplot-range-min -5 \
  --hplot-range-max 5 \
  --ncomp \
  --niche \
  --export-geojson \
  --export-omecsv
```

Run niche analysis on existing inference outputs:

```bash
wsinsight niche --results-dir results/
```

Run H-plot on existing inference outputs:

```bash
wsinsight hplot \
  --results-dir results/ \
  --base-types tumor --target-types lymphocyte \
  --range-min -5 --range-max 5
```

Detect T+B-cell aggregates (e.g. TLS) on existing inference outputs, then plot
their member-cell fraction across tumour layers:

```bash
wsinsight agg \
  --results-dir results/ \
  --name tls --types t_cell,b_cell

wsinsight hplot \
  --results-dir results/ \
  --base-types tumor --target-types tls \
  --target-by aggregate \
  --range-min -5 --range-max 5
```

After parallel `hplot` jobs, aggregate to cohort level:

```bash
wsinsight hplot-finalize --results-dir results/
```

## Models and Configurations

- Models registered in the WSInfer Zoo can be listed with `wsinfer-zoo ls`.
- Bring-your-own models by supplying `--config` (JSON schema documented in `wsinsight/schemas/model-config.schema.json`) together with `--model-path` (TorchScript weights).
- Use `--zoo-model-dir` / `-z` to point at a folder that already contains `config.json` and `torchscript_model.pt`. This is a shorthand for `--config` + `--model-path` and is mutually exclusive with `--model`, `--config`, and `--model-path`.
- QuPath-generated detections and annotations can be used to create pseudo-model runs via the `--qupath-*` options in `wsinsight run`.

## Environment Variables

WSInsight reads the following environment variables at startup. Set them in your shell profile, conda activation script, or container environment so they apply to every command automatically.

 Variable                     | Purpose                                                                                                                                                                             | Example
------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------
 `WSINSIGHT_ZOO_REGISTRY_PATH` | Path to a local `wsinsight-zoo-registry.json` file. **Required in air-gapped / restricted-SSL environments.** When set (and the file exists), no network call to HuggingFace is made. The legacy name `WSINFER_ZOO_REGISTRY_PATH` is still honored for one release (emits a `DeprecationWarning`). | `export WSINSIGHT_ZOO_REGISTRY_PATH=/workspace/wsinsight/devel/zoo/wsinsight-zoo-registry.json`
 `WSINSIGHT_EXPERIMENTAL`     | Set to `1` (or `true`/`yes`/`on`) to unhide experimental subcommands (`hplot`, `hplot-finalize`, `niche`, `niche-profile`, `ecomp`, `tcomp`, `agg`, `import`) and the `--hplot` / `--niche` flags on `wsinsight run`. Without it, experimental commands are hidden from `--help` and refuse to run.  See [Experimental Features](#experimental-features). | `export WSINSIGHT_EXPERIMENTAL=1`
 `S3_STORAGE_OPTIONS`         | JSON object passed verbatim to `s3fs` / `fsspec` (e.g. AWS profile, endpoint URL). Required to read/write S3 URIs.                                                                  | `export S3_STORAGE_OPTIONS='{"profile":"saml"}'`
 `GS_STORAGE_OPTIONS`         | JSON object passed verbatim to `gcsfs` / `fsspec` for Google Cloud Storage (`gs://`) URIs. Optional: auth defaults to Application Default Credentials (`GOOGLE_APPLICATION_CREDENTIALS`); set this only to override (e.g. a service-account key).                         | `export GS_STORAGE_OPTIONS='{"token":"/path/to/service-account.json"}'`
 `WSINSIGHT_REMOTE_CACHE_DIR` | Local directory where remote assets (S3 tiles, GDC downloads) are materialised. Defaults to `~/.cache/wsinsight`. Point it at a fast SSD for large cohorts.                         | `export WSINSIGHT_REMOTE_CACHE_DIR=/scratch/wsinsight-cache`
 `WSINSIGHT_WSI_BACKEND`      | Force the whole-slide-image reader. Accepts `openslide` or `tiffslide`. Default: `openslide` when its bindings are importable (preferred for richer Aperio metadata), otherwise `tiffslide`. When neither backend can read MPP, WSInsight falls back to Aperio `AppMag` and assumes vendor-typical µm/px (40× → 0.25, 20× → 0.50, 10× → 1.00, 4× → 2.50) — a warning is logged so you can verify the slide's true resolution. | `export WSINSIGHT_WSI_BACKEND=openslide`
 `KERAS_HOME`                 | Override the Keras configuration/weights directory, useful when the default home directory is on a slow or quota-limited filesystem.                                                | `export KERAS_HOME=/workspace/wsinsight/keras`

> [!TIP]
> If the CLI hangs or prints SSL errors on startup, you are almost certainly in an environment where `huggingface.co` is blocked.  Set `WSINSIGHT_ZOO_REGISTRY_PATH` to the local registry file and the issue will disappear.

## Remote and Large-Scale Data

- S3 URIs are supported out of the box; configure credentials via `S3_STORAGE_OPTIONS`.
- Google Cloud Storage URIs (`gs://bucket/prefix`) are supported the same way via `gcsfs`; auth uses Application Default Credentials by default (`GOOGLE_APPLICATION_CREDENTIALS`) and can be overridden with `GS_STORAGE_OPTIONS`.
- `--wsi-dir` can point to local folders, `s3://bucket/prefix` or `gs://bucket/prefix` locations, `gdc-manifest:///path/to/manifest.tsv`, or an `image-list:///path/to/filelist.txt` URI that references a text file listing one slide path per line (blank lines and `#` comments are ignored). If you pass a plain local text file, `wsinsight` now errors with a clear "use `image-list://`" message instead of silently coercing it. `--results-dir`, GeoJSON, and OME-CSV outputs can be written to local disks, S3 buckets, or GCS buckets with the same URI syntax.
- Every CLI that accepts `--wsi-dir`, `--results-dir`, `--region-inference-dir`, or QuPath directories uses the same URI resolver as `wsinsight patch`/`infer`. Local paths require `exists=True`, while remote paths honor the `S3_STORAGE_OPTIONS` / `GS_STORAGE_OPTIONS` credentials without checking for pre-existence—making it safe to point `--results-dir` at a brand-new bucket/key.
- `WSINSIGHT_REMOTE_CACHE_DIR` determines where remote assets are materialized locally (default: `~/.cache/wsinsight`). Set it to a fast SSD mount when you process tera-scale cohorts.
- GDC manifests can be referenced directly via the `gdc-manifest://` URI scheme, and the downloaded slides are cached via the same mechanism.
- **Acquiring a GDC manifest**: POST to `https://api.gdc.cancer.gov/files` with a JSON body containing `filters`, `"return_type": "manifest"`, and `"size": "99999"` to receive a TSV file listing slide UUIDs.  Filter by `cases.project.project_id` (e.g. `TCGA-BRCA`), `data_type` (`Slide Image`), and `experimental_strategy` (`Diagnostic Slide` or `Tissue Slide`).  TCGA slides are open-access — no authentication token is required.  Save the TSV and pass it as `--wsi-dir "gdc-manifest:///absolute/path/to/manifest.tsv"`.  See `SKILL.md` Section 8 for full curl examples and a table of common TCGA project IDs.
- **Clinical & molecular labels**: WSInsight slide filenames encode the TCGA patient barcode (first 12 characters, e.g. `TCGA-A7-A0CE`).  Use this as a join key to link per-slide inference outputs with clinical endpoints.  Recommended sources: **Liu et al. 2018** (*Cell* 173(2):400-416; [DOI](https://doi.org/10.1016/j.cell.2018.02.052)) for curated survival (OS, PFI, DFI, DSS); **cBioPortal** for molecular subtypes (PAM50, MSI-H/MSS, ER/PR/HER2); the **GDC `/cases` API** with `expand=diagnoses,diagnoses.treatments,demographic&format=TSV` for demographics, staging, and treatment.  See `SKILL.md` Section 9 for curl examples, source tables, and a Python joining snippet.
- For throughput, adjust `--num-workers` to match CPU availability and tune `--batch-size` per GPU memory.

## Memory Management

WSInsight's DataLoader uses **pinned (page-locked) memory** by default for faster CPU→GPU transfer. On memory-constrained systems (containers, shared servers, <16GB RAM), this can cause the Linux OOM killer to terminate DataLoader workers.

### Automatic Recovery

WSInsight automatically detects when workers are killed by the system OOM killer and recovers:

1. **First failure** — disables `pin_memory` and retries
2. **Subsequent failures** — halves `num_workers` (4→2→1→0) and retries
3. **Final fallback** — runs single-threaded (num_workers=0) with unpinned memory

Recovery progress is logged:
```
[WorkerKilled] Disabling pin_memory — retrying slide_name
[WorkerKilled] Reducing num_workers → 2 — retrying slide_name
```

### Manual Tuning

For memory-constrained environments, start with conservative settings:

```bash
# Memory-constrained preset (containers, shared servers)
wsinsight run --no-pin-memory --num-workers 2 --batch-size 16 \
  --wsi-dir slides/ --results-dir results/ --model CellViT-SAM-H-x40

# Extreme memory pressure (single-threaded)
wsinsight run --no-pin-memory --num-workers 0 --batch-size 8 \
  --wsi-dir slides/ --results-dir results/ --model CellViT-SAM-H-x40
```

| Option | Default | Effect |
|--------|---------|--------|
| `--pin-memory` | enabled | Page-locked memory for ~20% faster transfer; cannot be swapped |
| `--no-pin-memory` | — | Uses pageable memory; OS can swap if needed |
| `--num-workers N` | 8 | Fewer workers = less memory per DataLoader |
| `--batch-size N` | 32 | Smaller batches = smaller per-worker allocations |

## Development and Testing

- Ensure `ruff`, `black`, and other lint tools remain clean by running `pre-commit run --all-files`.
- Execute the test suite with `pytest` from the project root.
- Documentation lives in `docs/`; build locally with `make -C docs html`.
- Build and push the Docker image with [`docker-build-push.sh`](docker-build-push.sh).
- Pull and run the published image with `./wsinsight.sh -b docker` (data dir via `WSINSIGHT_DATA_DIR`).

## Interrupting a run

WSInsight installs a two-press Ctrl-C handler so long pipelines respond promptly while still protecting in-flight file writes.

- **First Ctrl-C** — cancellation is requested. Any queued slides are dropped and inference batch loops exit at the next batch boundary; workers that are already running are allowed to finish so their per-slide CSV / JSON saves complete cleanly. The CLI exits with code `130`.
- **Second Ctrl-C within 3 s** — escalates to an immediate hard exit. If a save is currently in progress, the message *"Save in progress, please wait…"* is shown and the hard exit is deferred until the write finishes (capped at 10 s).
- Re-running `wsinsight run` with the same `--results-dir` resumes from where the previous run left off, since per-slide outputs that were committed before the interrupt are skipped.

## Support and Feedback

- File bugs or feature requests via [GitHub issues](https://github.com/huangch/wsinsight/issues).
- For general usage questions, start a [GitHub discussion](https://github.com/huangch/wsinsight/discussions) or consult the FAQ in the documentation portal.

## Citation

If you use WSInsight or H-Plot in your research, please cite the following:

- **WSInsight** — Huang, C.-H. et al. *npj Precision Oncology* (2025). [https://www.nature.com/articles/s41698-025-00841-9](https://www.nature.com/articles/s41698-025-00841-9)
- **H-Plot** — Huang, C.-H. et al. *bioRxiv* (2025). [https://www.biorxiv.org/content/10.1101/2025.12.07.692260v1](https://www.biorxiv.org/content/10.1101/2025.12.07.692260v1)

BibTeX:

```bibtex
@article{wsinsight2025,
  title   = {WSInsight: a cloud-native, agent-callable platform for single-cell whole-slide pathology},
  author  = {Huang, Chao-Hui and Awosika, Oluwamayowa E. and Fernandez, Diane},
  journal = {npj Precision Oncology},
  year    = {2025},
  doi     = {10.1038/s41698-025-00841-9},
  url     = {https://www.nature.com/articles/s41698-025-00841-9}
}

@article{hplot2025,
  title   = {WSInsight as a cloud-native pipeline for single-cell pathology inference on whole-slide images},
  author  = {Huang, Chao-Hui and others},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.12.07.692260},
  url     = {https://www.biorxiv.org/content/10.1101/2025.12.07.692260v1}
}
```

## License

WSInsight is released under the terms of the `LICENSE` file included with this repository.

<!--
[![Continuous Integration](https://github.com/huangch/wsinsight/actions/workflows/ci.yml/badge.svg)](https://github.com/huangch/wsinsight/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/wsinsight/badge/?version=latest)](https://wsinsight.readthedocs.io/en/latest/?badge=latest)
[![Version on PyPI](https://img.shields.io/pypi/v/wsinsight.svg)](https://pypi.org/project/wsinsight/)
[![Supported Python versions](https://img.shields.io/pypi/pyversions/wsinsight)](https://pypi.org/project/wsinsight/)
[![Published in npj Precision Oncology](https://img.shields.io/badge/Published-npj_Precision_Oncology-blue)](https://doi.org/10.1038/s41698-024-00499-9)
-->
