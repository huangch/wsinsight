.. _User Guide:

User Guide
==========

This guide assumes that you have installed WSInsight (see :ref:`installing`) and that you
have at least one whole slide image (WSI) ready. Example slides are available from
https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/.

For the examples below we assume your slides sit in :code:`slides/`.

.. admonition:: Citation

   If you use WSInsight in research, please cite the WSInsight manuscript
   (Huang et al., *npj Precision Oncology*, 2025;
   https://doi.org/10.1038/s41698-025-00841-9) and the original WSInfer paper
   (Kaczmarzyk et al., *npj Precision Oncology* 8:9, 2024;
   https://doi.org/10.1038/s41698-024-00499-9).


Overview
--------

**WSInsight** is a modernized fork of WSInfer that keeps compatibility with the original
model zoo while layering in cell-centric ViT/HoverNet models, GeoJSON/OME-CSV exporters,
and reproducible CLI workflows. Key features include:

* 🔬 Cell-aware inference through WSInsight-native CellViT and HoverNet checkpoints
* ⚙️ Compatibility with WSInfer configuration/schema for legacy models
* 🧭 Deterministic output layouts (CSV + GeoJSON + OME-CSV)
* ☁️ Unified URI handling for reading WSIs from local disks, ``s3://`` buckets, ``gs://`` buckets, or ``gdc-manifest://`` manifests and writing outputs back to local paths, S3, or GCS, plus resumable runs via cached patches


Getting help
------------

Report bugs or request features via GitHub issues:
https://github.com/huangch/wsinsight/issues/new


Command line basics
-------------------

WSInsight provides a CLI. Use :code:`--help` to explore available options:

::

   wsinsight --help
   wsinsight run --help

The CLI exposes seven stable subcommands by default and nine additional
experimental subcommands that are gated by ``WSINSIGHT_EXPERIMENTAL=1`` (see
:ref:`Command reference <cli>` for the full schema).

.. note::

   **Experimental commands.** ``hplot``, ``hplot-finalize``, ``icpp``, ``ecomp``,
   ``tcomp``, ``niche``, ``niche-profile``, ``agg``, and ``import`` (together with their
   ``hplot-outputs.csv`` /
   ``ecomp-outputs-csv/`` / ``tcomp-outputs-csv/`` /
   ``niche-outputs-*/`` / ``agg-<name>-outputs-csv/`` outputs) are research
   features under active
   development.  CLI flags, output layouts, and column schemas may change
   without notice.  They are hidden from ``wsinsight --help``
   and refuse to run unless ``WSINSIGHT_EXPERIMENTAL=1`` is set.
   ``ncomp`` and ``niche-profile`` are **not** gated.

Stable commands
~~~~~~~~~~~~~~~

============================  ================================================================
Command                       Purpose
============================  ================================================================
``wsinsight run``             One-shot workflow: tissue segmentation, patch extraction, model
                              inference, and optional spatial analytics and exports.
                              Orchestrates ``patch`` → ``infer`` → ``ncomp``
                              → ``export``.  Pass ``--ncomp`` to enable
                              neighborhood composition and ``--export-geojson`` /
                              ``--export-omecsv`` to write GeoJSON / OME-CSV files at
                              the end of the run.  Experimental ``--hplot`` /
                              ``--niche`` flags require ``WSINSIGHT_EXPERIMENTAL=1``.
``wsinsight patch``           Generate tissue masks + patch caches inside ``--results-dir``.
                              By default, slides with existing patch outputs are skipped;
                              pass ``--overwrite`` to regenerate.
``wsinsight infer``           Reuse cached patches to run models and emit per-cell CSV
                              outputs. By default, slides with existing CSV outputs are
                              skipped; pass ``--overwrite`` to regenerate. Supports
                              inline region registration via ``--region-inference-dir``.
``wsinsight reg``             Post-hoc object-to-region registration on already-completed
                              runs.  Enriches object CSVs with ``region_prob_*`` columns.
``wsinsight ncomp``           Standalone neighborhood composition analysis on existing
                              inference outputs.  For each target cell, builds a Delaunay
                              graph, collects k-hop neighbors, and records per-cell type
                              counts and proportions.
``wsinsight export``          Merge all per-cell analytics (inference, ncomp, and — when
                              enabled — H-plot / niche) into ``export-csv/`` and write
                              GeoJSON and/or OME-CSV files.  Can be run after inference
                              without repeating the pipeline.
============================  ================================================================

Experimental commands
~~~~~~~~~~~~~~~~~~~~~

============================  ================================================================
Command                       Purpose
============================  ================================================================
``wsinsight hplot``           Standalone H-plot analysis on existing object-based inference
                              outputs.
``wsinsight hplot-finalize``  Aggregate per-slide H-plot intermediates into a cohort-level
                              summary.
``wsinsight icpp``            Infer KDE-guided paths from target cells outside an H-Plot
                              base region, with cell-type profiles along each path.
``wsinsight ecomp``           Edge-level composition analysis on Delaunay edges (line graph).
``wsinsight tcomp``           Triad-level composition analysis on Delaunay triangles
                              (dual graph) with per-triad geometry (area, perimeter,
                              regularity).
``wsinsight niche``             Niche analysis across a cohort of
                              slides.  Trains a global DGI encoder, clusters embeddings,
                              and writes per-cell niche labels and annotation regions.
                              Cross-slide — cannot be parallelised across GPU shards.
``wsinsight agg``             Cell-type aggregate analysis on existing inference outputs.
                              Detects connected, density-gated aggregates of a chosen
                              cell-type set (``--types``, e.g. T+B cells → TLS) over
                              the cached Delaunay graph, contracts them into a quotient
                              graph, and writes namespaced outputs under the product label
                              ``--name``: an ``object_<name>_prob_<name>`` membership
                              column, an ``agg-<name>-outputs-csv/`` sidecar, and an
                              ``agg/<name>/`` graph-cache subgroup.  The name is selectable
                              in ``hplot`` via ``--base-by aggregate`` / ``--target-by
                              aggregate``.
``wsinsight import``          Import spatial-transcriptomics (Xenium) gene expression onto
                              WSInsight cells.  Maps each transcriptomics cell onto the
                              registered H&E via the ST2WSI (SIFT affine + bUnwarpJ
                              B-spline) transform, matches it to the nearest
                              ``model-outputs-csv`` detection, and writes one AnnData
                              ``.h5ad`` per slide under ``imported-xenium/``.  ``--dry-run``
                              reports the cell↔detection hit-rate only.
============================  ================================================================

Pick ``run`` for one-shot processing. Switch to the explicit ``patch`` → ``infer`` flow
for large cohorts, resumable jobs, or when you want to reuse the same patches across
multiple model configurations. Run ``hplot`` on completed cell-detection outputs to
compute spatial tumour-microenvironment metrics, then ``hplot-finalize`` to assemble the
cohort-level summary. Use ``ncomp`` to compute per-cell neighborhood composition on
existing inference outputs. Use ``niche`` to discover recurring niches
across a cohort (note: niche is cross-slide and cannot be parallelized across GPU shards).
Use ``reg`` to enrich an earlier run with region-level
probabilities without re-running inference. All commands share the same URI-aware options
and support local folders, ``s3://`` buckets, ``gs://`` buckets, ``gdc-manifest://`` manifests, and
``image-list://`` file lists.  ``wsinsight import`` additionally accepts an
``sptx-list://`` manifest (``path``<TAB>``sample_id``<TAB>``transform_dir`` per line;
columns 2 and 3 optional) for spatial-transcriptomics samples.


Importing spatial-transcriptomics expression
--------------------------------------------

``wsinsight import`` (experimental) maps spatial-transcriptomics expression onto
the H&E cells detected by ``infer``. It supports two input platforms:

* ``--platform xenium`` (default): the manifest path points at each raw Xenium
  sample directory (``cells.parquet`` + ``cell_feature_matrix.h5``).
* ``--platform xenium-h5ad``: the manifest path points at each annotated ``.h5ad``;
  the optional third column supplies each sample's ST2WSI transform folder
  (must contain ``registration_params.json``; optional ``direct_transf.txt``).

Use an ``sptx-list://`` manifest with ``path<TAB>sample_id<TAB>transform_dir``
(columns 2 and 3 optional). ``sample_id`` must equal the H&E / model-output stem::

   # samples.txt  (TAB-separated: path<TAB>sample_id<TAB>transform_dir)
   /data/xenium/1956A_0007330	BLCA_S01
   /data/xenium_h5ad/BLCA_S02.h5ad	BLCA_S02	/data/st2wsi/BLCA_S02

Then run (set ``WSINSIGHT_EXPERIMENTAL=1`` to enable the command)::

   WSINSIGHT_EXPERIMENTAL=1 wsinsight import \
     -s  sptx-list:///data/samples.txt \
     -i  slides/ \
     -o  results/ \
     --platform xenium-h5ad \
     --transform affine+bspline \
     --include niche,hplot

(``-s`` / ``-i`` / ``-o`` are short aliases for ``--sptx-dir`` / ``--wsi-dir`` /
``--results-dir``.)

One AnnData ``.h5ad`` per sample is written under ``results/imported-xenium/`` (sparse
expression in ``X``; the Xenium centroid in µm and H&E pixels, and **every**
``model-outputs-csv`` column of the matched detection copied into ``obs`` under a
``model_`` prefix — ``model_minx``, ``model_prob_*``, … — plus ``model_cell_id``
linking to WSInsight's own export).  The ``model`` source is always imported and owns
the geometry / ``prob_*`` columns; optional per-cell sidecars requested with
``--include`` are merged the same way, each under its own prefix:

* ``niche``   → ``niche_*`` (from ``niche-outputs-csv/cells/``),
* ``hplot`` → ``hplot_*`` including ``hplot_distance_to_border`` (from ``hplot-outputs-csv/cells/``),
* ``ncomp`` → ``ncomp_*`` (from ``ncomp-outputs-csv/``).

Columns a sidecar echoes from the model output (e.g. ``minx``) are not duplicated —
``model`` is the canonical owner — and a column already carrying its own prefix
(e.g. ``niche_0``) is kept verbatim.  Unmatched cells leave every merged field ``NaN``.
The h5ad is therefore self-contained and needs no join back to the CSVs, and
``model-outputs-csv/`` is never modified.  Add ``--dry-run`` to report only the
cell↔detection hit-rate without writing anything — useful for confirming a manifest
pairing or the registration before a full import.


Model catalogs
--------------

WSInsight recognizes two families of model identifiers:

* **WSInfer-compatible IDs** (e.g., ``breast-tumor-resnet34.tcga-brca``). List them with ::

      wsinfer-zoo ls

* **WSInsight-native IDs** (e.g., ``CellViT-SAM-H-x40``). These are documented in
  :ref:`available-models <available-models>` and show up in the same registry.


Running inference
-----------------

A minimal run requires a WSI directory, an output directory, and a model name.

WSInfer-compatible model example:

::

   wsinsight run \
      --wsi-dir slides/ \
      --results-dir results/ \
      --model breast-tumor-singlecell.tcga-brca

WSInsight-native CellViT example:

::

   wsinsight run \
      --wsi-dir slides/ \
      --results-dir results-cellvit/ \
      --model CellViT-SAM-H-x40 \
      --batch-size 16 \
      --num-workers 8

Both flows handle patch extraction, batched inference, and exporter steps automatically.
Pass ``--export-geojson`` and/or ``--export-omecsv`` to ``wsinsight run`` to additionally
merge all per-cell analytics and write GeoJSON / OME-CSV files at the end of the run,
equivalent to running ``wsinsight export`` as a separate step.

Two-stage workflows
-------------------

For large cohorts or multi-model studies, separate patch extraction from inference:

::

    wsinsight patch \
         --wsi-dir slides/ \
         --results-dir results/ \
         --model breast-tumor-singlecell.tcga-brca

    wsinsight infer \
         --wsi-dir slides/ \
         --results-dir results/ \
         --model breast-tumor-singlecell.tcga-brca \
         --batch-size 64 \
         --num-workers 16

``wsinsight patch`` is idempotent: re-running it skips slides whose patches already exist,
making it safe to resume interrupted jobs or share ``--results-dir`` across machines.
``wsinsight infer`` consumes the cached patches, so you can run multiple models against
the same slides without repeating tissue segmentation.

QuPath inputs and exports
-------------------------

WSInsight can both consume and generate QuPath-compatible assets:

* Use ``--qupath-measurement-detection-dir`` and ``--qupath-geojson-*-dir`` to ingest detections or
   annotations created in QuPath. Override the pseudo-model settings via
   ``--qupath-detection-patch-size``, ``--qupath-annotation-patch-size``, and
   ``--qupath-spacing-um-px``. Pass ``--qupath-name-as-class`` if you prefer QuPath's
   annotation names over its Classification column. QuPath GeoJSON shape coordinates
   are interpreted as full-resolution image pixels with origin at the top-left; they
   are not divided by pixel spacing or treated as geographic coordinates. With
   ``--qupath-geojson-annotation-dir``, a patch receives the label of the annotation
   covering its center; patches covered by different class labels are rejected.
   Classification values may be strings or objects with a ``name`` field, as in
   GeoJSON written by WSInsight.
   Each slide is paired with ``<slide-stem>.geojson`` from the input directory, and
   annotation geometries are checked against the paired slide's pixel dimensions.
   A feature may additionally declare ``image_uri`` or ``image_name``; if present,
   it must identify the paired slide or inference fails instead of silently
   associating annotations with the wrong image.
   Inference metadata records the GeoJSON source URI and SHA-256, paired image URI,
   dimensions and pixel spacing, role, class mapping, and coordinate convention.
   A feature's optional ``review_status`` may be ``human_reviewed``,
   ``model_generated``, or ``unreviewed``; omitted values are recorded as
   ``unreviewed``. These labels are source declarations, not independently verified
   facts. The source GeoJSON is read without rewriting producer-specific properties;
   its URI and digest identify the complete input. Inputs must already use the paired
   slide's pixel coordinate frame; WSInsight does not infer or apply registration
   transforms. URI-backed inputs are read via WSInsight's filesystem abstraction.
   Remote workers need the corresponding provider and credentials to access remote
   annotation URIs; local master paths must not be assumed to exist on workers.
   Use an immutable object URI/version for remote annotations. Materialized remote
   files may be cached by URI, so editing an object in place under the same URI is
   not a supported way to publish a new annotation revision.
* Add ``--qupath`` to ``wsinsight run`` (or ``infer``) to build a QuPath project that
   links the generated layers to the original WSIs.
* ``--geojson`` and ``--omecsv`` control whether spatial outputs are emitted in those
   formats; both default to ``False`` so you only generate the artifacts you need.

Segmentation and patch controls
-------------------------------

Tissue detection can be tailored per cohort:

* ``--histoqc-dir`` points to precomputed HistoQC results that help skip low-quality
   slides.
* ``--seg-thumbsize``, ``--seg-median-filter-size``, ``--seg-binary-threshold``,
   ``--seg-closing-kernel-size``, ``--seg-min-object-size-um2``, and
   ``--seg-min-hole-size-um2`` tune the morphological pipeline.
* ``--overlap-ratio`` plus ``--size-um`` / ``--size-px`` define how the
   patch grid is created relative to the model defaults.  (On ``wsinsight run``
   the same three options are spelled ``--patch-overlap-ratio``,
   ``--patch-size-um`` and ``--patch-size-px``.)
* ``--cache-image-patches`` extracts HDF5 patch files during the ``patch`` stage so future
   ``infer`` runs can re-use them without touching the WSIs again.

Remote data sources and caching
-------------------------------

All CLI commands accept the same URI-aware options:

* ``--wsi-dir`` may point to local folders, ``s3://bucket/prefix`` paths,
  ``gs://bucket/prefix`` paths,
  ``gdc-manifest://`` manifests, or ``image-list:///path/to/filelist.txt`` URIs.
  An ``image-list://`` URI references a plain text file listing one slide path per
  line (blank lines and ``#`` comments are ignored).  Passing a plain local text file
  directly as ``--wsi-dir`` is rejected with a clear error — use the
  ``image-list://`` prefix instead.
  GDC manifests stream WSIs through the built-in cache.
* ``--results-dir`` (and the derived GeoJSON/OME outputs) may target local disks, S3
   buckets, or GCS buckets. Remote destinations do **not** need to exist beforehand; they are created as
   needed.

Environment variables tune remote behavior:

* ``S3_STORAGE_OPTIONS`` — JSON blob passed to ``fsspec`` (e.g., ``{"profile": "research"}``).
* ``GS_STORAGE_OPTIONS`` — JSON blob passed to ``gcsfs`` / ``fsspec`` for ``gs://`` URIs
   (optional; defaults to Application Default Credentials, override e.g.
   ``{"token": "/path/to/service-account.json"}``).
* ``WSINSIGHT_REMOTE_CACHE_DIR`` — directory where remote assets are materialized. Default
   is ``~/.cache/wsinsight``; point it at a fast SSD for large batches.
* ``WSINSIGHT_ZOO_REGISTRY_PATH`` — optional override for the model registry JSON if you
  mirror the zoo to local/S3 storage. (The legacy name ``WSINFER_ZOO_REGISTRY_PATH`` is
  still honored for one release and emits a ``DeprecationWarning``.)

With these options, it is common to read WSIs from S3, spill temporary files to a local
scratch volume, and write final GeoJSON/OME-CSV artifacts back to another S3 bucket
without any code changes.


Acquiring a TCGA slide manifest via the GDC API
------------------------------------------------

The NCI Genomic Data Commons hosts all TCGA whole-slide images.  Its REST API can
return a **manifest file** directly — no ``gdc-client`` binary is needed.  WSInsight
downloads the actual slides on demand during inference.

POST to ``https://api.gdc.cancer.gov/files`` with ``return_type=manifest``::

    curl --request POST \
      --header "Content-Type: application/json" \
      --data '{
        "filters": {
            "op": "and",
            "content": [
                {"op": "=", "content": {"field": "cases.project.project_id", "value": "TCGA-BRCA"}},
                {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}},
                {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}}
            ]
        },
        "return_type": "manifest",
        "size": "99999"
      }' \
      'https://api.gdc.cancer.gov/files' \
      > tcga-brca-dx-manifest.tsv

The manifest is a TSV with columns ``id``, ``filename``, ``md5``, ``size``, and
``state``.  Pass it to WSInsight with the ``gdc-manifest://`` scheme::

    wsinsight run \
        --wsi-dir "gdc-manifest:///absolute/path/to/tcga-brca-dx-manifest.tsv" \
        --results-dir results-brca/ \
        --model breast-tumor-resnet34.tcga-brca \
        --batch-size 32

Common filter fields: ``cases.project.project_id`` (e.g. ``TCGA-BRCA``, ``TCGA-LUAD``,
``TCGA-PRAD``), ``data_type`` (``Slide Image``), ``experimental_strategy``
(``Diagnostic Slide`` or ``Tissue Slide``), and ``data_format`` (``SVS``).  Always set
``"size": "99999"`` because the API default is only 10 results.

TCGA diagnostic and tissue slides are **open-access** — no authentication token is
required.

.. tip::

   See ``SKILL.md`` Section 8 for a comprehensive reference including all common TCGA
   project IDs, combining filters for specific cases, and end-to-end examples.


Acquiring TCGA clinical and molecular data
------------------------------------------

WSInsight produces per-slide morphological outputs.  To link them to clinical
endpoints (survival, treatment, molecular subtypes), obtain external clinical tables
and join on the TCGA patient barcode — the first 12 characters of the slide filename
(e.g. ``TCGA-A7-A0CE`` from ``TCGA-A7-A0CE-01Z-00-DX1.svs``).

Recommended sources:

* **GDC** ``/cases`` **API** — demographics, AJCC staging, treatment::

      curl 'https://api.gdc.cancer.gov/cases?filters={"op":"=","content":{"field":"cases.project.project_id","value":"TCGA-BRCA"}}&expand=diagnoses,diagnoses.treatments,demographic&size=99999&format=TSV' \
        > tcga-brca-clinical.tsv

  Join key: ``submitter_id`` column.

* **Liu et al. 2018** (*Cell* 173(2):400–416;
  `DOI <https://doi.org/10.1016/j.cell.2018.02.052>`_) — curated survival
  endpoints (OS, PFI, DFI, DSS) for all 33 TCGA cancer types.  Download
  Supplementary Table 1.  Join key: ``bcr_patient_barcode``.

* **cBioPortal** (`cbioportal.org <https://www.cbioportal.org/>`_) — one-stop
  download of clinical + molecular data (PAM50, MSI-H/MSS, ER/PR/HER2, mutations)
  as a single TSV.  Example for TCGA-BRCA::

      https://www.cbioportal.org/study/clinicalData?id=brca_tcga_pan_can_atlas_2018

  Join key: ``PATIENT_ID``.

.. tip::

   See ``SKILL.md`` Section 9 for a complete reference including all recommended
   sources, field tables, and a Python code snippet for joining clinical data with
   WSInsight per-slide outputs.


Multi-GPU parallel runs with tmux
----------------------------------

For large cohorts on multi-GPU nodes, split the slide list into per-GPU shards and
launch one ``wsinsight run`` per GPU inside a tmux session.

1. **Split slides into shards** (one file per GPU)::

       split -n l/8 --numeric-suffixes=0 --additional-suffix=.txt \
         slides_all.txt datasets/slides_part_

2. **Launch a tmux session** with one pane per GPU.  The repository includes a ready-made
   script for 8-GPU nodes::

       bash tmux-multi-gpu.sh

   Each pane pins a single GPU via ``CUDA_VISIBLE_DEVICES`` and processes its own shard.
   All panes write to the same ``--results-dir``, so outputs merge automatically.

3. **Finalize analytics** once all panes have finished::

       wsinsight hplot-finalize --results-dir results/

.. tip::

   Adapt the number of panes and GPU assignments to your hardware.  For 4 GPUs, use a
   2×2 grid; for 2 GPUs, a simple horizontal split suffices.  See
   ``tmux-multi-gpu.sh`` in the repository root for the full 8-GPU layout.


Region registration
-------------------

``wsinsight reg`` enriches existing object-level CSV outputs with region-level class
probabilities derived from a separate region-based inference run. This is equivalent to
running ``wsinsight infer`` with ``--region-inference-dir``, but operates on
already-completed runs without repeating inference.

Required options:

* ``-o / --results-dir`` — directory of the prior object-based run.  Must contain a
  ``model-outputs-csv/`` subfolder.
* ``-r / --region-inference-dir`` — directory of the prior region-level run.  Must
  contain its own ``model-outputs-csv/`` subfolder.

Spatial matching assigns each detected object to its enclosing region polygon.  The
output CSVs gain ``region_prob_*`` columns for every class in the region model.

Optional options:

* ``-i / --wsi-dir`` — when supplied, the slide list is derived from filenames in this
  directory (images are not opened).  This mirrors the shard-enumeration behaviour of
  ``run`` / ``infer`` / ``hplot``.
* ``--overwrite`` — by default, any slide whose object CSV already contains
  ``region_*`` columns is skipped with a warning.  Pass ``--overwrite`` to
  unconditionally overwrite those columns.
* ``--geojson`` / ``--omecsv`` — export the object CSVs to GeoJSON or OME-CSV after
  registration.
* ``--export-workers`` (default 4) — worker processes for the export step.

Example::

    wsinsight reg \
        --results-dir results/ \
        --region-inference-dir results-region/ \
        --overwrite \
        --geojson


H-plot analysis
---------------

.. note::

   **Experimental.** ``hplot`` / ``hplot-finalize`` and their
   ``hplot-outputs.csv`` outputs are under
   active development; flags and schemas may change without notice.

``wsinsight hplot`` computes H-plot spatial metrics from existing cell-detection
inference outputs inside ``--results-dir``.  It builds a proximity graph over detected
cells, identifies tumour-core regions, and calculates layer-wise abundance profiles for
the requested cell types.  The Delaunay triangulation is cached in
``graphs/<slide>.h5`` and shared with ``ncomp`` (see
:ref:`Neighborhood composition <Neighborhood composition>` for details).

Required options:

* ``-o / --results-dir`` — directory containing a ``model-outputs-csv/`` subfolder from
  a prior object-based inference run.
* ``--base-types`` — comma-separated base cell type(s) that define tumour clusters
  (e.g. ``tumor``).
* ``--target-types`` — comma-separated target cell type(s) for the layer-wise
  proportion computation (e.g. ``lymphocyte``).

Optional:

* ``--overwrite`` — recompute slides whose outputs already exist.

This command takes no ``--wsi-dir``: the slide list and µm-per-pixel spacing come
from ``patches/`` under ``--results-dir``.

Tuning options:

* ``--max-neighbor-distance`` (default 25.0 µm) — maximum distance to a
  neighbouring cell when constructing the proximity graph.
* ``--k`` (default 2) — maximum edge distance (graph hops) defining a cell's
  neighbourhood.
* ``--n`` (default 8) — minimum neighbourhood size required for a cell to be
  included in tumour-region determination.
* ``--r`` (default 0.5) — minimum fraction of base-type cells in a cell's
  neighbourhood for that cell to be counted as part of a tumour region.
* ``--range-max`` — maximum layer index outward from the tumour boundary to
  include in the range window.
* ``--range-min`` — minimum layer index inward into the tumour to include.
* ``--samples-with-valid-range-only`` — restrict H-plot computation to slides
  that have cells at every layer within the range window.
* ``--overwrite`` — overwrite existing per-slide H-plot outputs instead of
  skipping slides that already have results.
* ``--num-workers`` (default 8) — number of slides to process concurrently.

Example::

    wsinsight hplot \
        --results-dir results/ \
        --base-types tumor \
        --target-types lymphocyte \
        --k 2 \
        --n 8 \
        --r 0.5 \
        --num-workers 16


H-plot finalization
-------------------

``wsinsight hplot-finalize`` aggregates per-slide H-plot intermediates that were written
by one or more ``hplot`` jobs into a single cohort-level summary.  Run this command once
after all parallel ``hplot`` workers have finished:

* ``-o / --results-dir`` (required) — the shared ``--results-dir`` used by the ``hplot``
  jobs.  The command reads per-slide H-plot files and writes the aggregated
  file into this directory:

  * ``hplot-outputs.csv`` — cohort-level H-plot profiles

* ``--overwrite`` — overwrite the aggregated CSV if it already exists.

Example::

    wsinsight hplot-finalize \
        --results-dir results/ \
        --overwrite


Neighborhood composition
------------------------

.. note::

   **Experimental.** The simplicial composition commands
   ``ncomp`` / ``ecomp`` / ``tcomp`` and their ``*-outputs-csv/``
   directories are research features under active development; flags and
   schemas may change without notice.

``wsinsight ncomp`` computes per-cell neighborhood composition from existing
cell-detection inference outputs.  For each target cell (or every cell when no
target types are given), it builds a Delaunay proximity graph, computes k-hop
neighbors, and records the cell-type composition of each cell's local neighborhood.

``hplot``, ``ncomp``, and ``niche`` cache the Delaunay triangulation in
``graphs/<slide>.h5`` under the results directory.  The first command to run
(whichever executes first) writes the cache; subsequent commands reuse it, skipping
the expensive ``scipy.spatial.Delaunay`` computation.  The cache stores unpruned
edges so that different ``--max-neighbor-distance`` values are served from the same
file.  If the underlying inference outputs change, the cache is automatically
invalidated via a SHA-256 hash of the cell centres.

The same analysis can be run inline via ``wsinsight run --ncomp``.

Required options:

* ``-o / --results-dir`` — directory containing a ``model-outputs-csv/`` subfolder from
  a prior inference run.

This command takes no ``--wsi-dir``: the slide list and µm-per-pixel spacing come
from ``patches/`` under ``--results-dir``.

Tuning options:

* ``--max-neighbor-distance`` (default 25.0 µm) — maximum Delaunay edge length.
* ``--k`` (default 2) — k-hop neighborhood radius.
* ``--overwrite`` — overwrite existing per-slide ncomp outputs.
* ``--num-workers`` (default 8) — number of slides to process concurrently.

Example::

    wsinsight ncomp \
        --results-dir results/ \
        --k 2 \
        --num-workers 16


Niche
-------------------------------

``wsinsight niche`` discovers recurring niches across a cohort
of whole-slide images.  It builds per-slide Delaunay cell graphs, trains a global
Deep Graph Infomax (DGI) encoder across all slides, clusters the resulting
embeddings, and writes per-cell niche labels plus annotation-level region merges.

Because niche performs global DGI training and global clustering across all slides,
it cannot be parallelized across GPU shards.  In multi-GPU workflows, run ``niche``
after merging all per-shard inference outputs into a single ``--results-dir``.

The same analysis can be run inline via ``wsinsight run --niche``.

Required options:

* ``-o / --results-dir`` — directory containing a ``model-outputs-csv/`` subfolder from
  a prior inference run.

This command takes no ``--wsi-dir``: the slide list and µm-per-pixel spacing come
from ``patches/`` under ``--results-dir``.  With ``--hoptimus`` the slides are
read from the paths recorded there.

.. note::

   Standalone subcommands take unprefixed options (``--clusters``).  The same knobs
   are exposed on ``wsinsight run`` under a ``--niche-`` prefix (``--niche-clusters``),
   because ``run`` has to namespace the options of every stage it orchestrates.

Tuning options:

* ``--hoptimus`` — enable H-Optimus tissue morphology features in addition to
  k-hop cell-type composition.  Requires a GPU and the ``timm`` package.
* ``--hoptimus-only`` — use only H-Optimus features for niche and skip k-hop
  composition features. Requires ``--hoptimus``.
* ``--hoptimus-pca-dim`` — optional PCA dimensionality for H-Optimus embeddings.
  If omitted, raw H-Optimus features are used (no PCA). Set this to reduce
  feature dimensionality before concatenation with k-hop features.
* ``--clusters`` — number of KMeans clusters.  When omitted, the optimal number
  is determined automatically via a Leiden community-detection sweep.
* ``--k-hops`` (default 2) — number of neighborhood hops for the composition
  features.  Each hop adds one ring of the Delaunay graph, so the spatial extent a
  niche summarises grows roughly as ``k-hops`` × the typical cell spacing.  Raising
  it also grows the feature dimension linearly and the graph traversal cost
  superlinearly.
* ``--max-edge-len-um`` (default 25.0) — maximal Delaunay edge length in µm.  Longer
  edges are pruned, so this caps how far a single hop can reach and stops sparse
  tissue from being wired into spurious neighbourhoods.
* ``--max-cell-radius-um`` (default 15.0) — maximal cell radius in µm used when
  merging annotation-level regions.
* ``--soft`` — use soft (probability) composition features instead of hard argmax
  labels.  Soft mode keeps the classifier's uncertainty, which helps when many cells
  have ambiguous class calls.
* ``--alpha`` (default 1.0) — Dirichlet/Laplace smoothing strength for the k-hop
  composition features: ``out = (p + alpha / n_classes) / (1 + alpha)``.  Larger
  values pull sparse neighbourhoods toward a uniform composition; ``0`` disables
  smoothing and allows exact zeros.
* ``--epochs`` (default 300) — upper bound on DGI encoder training epochs.  Early
  stopping is always active, so training may finish sooner.
* ``--patience`` (default 20) — stop after this many consecutive epochs without a
  mean-loss improvement greater than ``--min-delta``.
* ``--min-delta`` (default 1e-4) — minimum relative mean-loss improvement required
  to reset the early-stopping patience counter.
* ``--min-epochs`` (default 50) — never trigger early stopping before this many
  epochs have elapsed.
* ``--amp`` — enable CUDA automatic mixed precision for DGI training (faster, lower GPU
  memory; no effect on CPU/MPS).  Off by default.
* ``--seed`` (default 0) — random seed for the niche pipeline (DGI training, Leiden
  sweep, KMeans), for reproducible niche ids.
* ``--overwrite`` — delete cached checkpoints and recompute all niche outputs.
* ``--num-workers`` (default 8) — number of workers for GeoJSON export.

Example::

    wsinsight niche \
        --results-dir results/ \
        --hoptimus \
        --clusters 10

The equivalent inline invocation, where every niche knob carries the stage prefix::

    wsinsight run \
        --wsi-dir slides/ \
        --results-dir results/ \
        --model breast-tumor-resnet34.tcga-brca \
        --niche --niche-hoptimus --niche-clusters 10


Export outputs
--------------

The ``export-csv/`` directory contains merged per-cell CSVs that left-join
all available analysis outputs into a single file per slide.  It combines columns from
``model-outputs-csv/`` (base inference + region registration), ``hplot-outputs-csv/cells/``
(H-plot per-cell features), ``ncomp-outputs-csv/`` (neighborhood composition), and
``niche-outputs-csv/cells/`` (niche labels and features) on shared geometry keys
(``minx``/``miny`` and ``center_x``/``center_y``).

This can be produced programmatically via ``wsinsight.export_helpers.build_export_csvs()``.


Inference performance tuning
----------------------------

``wsinsight infer`` (and ``wsinsight run``, which calls ``infer`` internally) expose
several knobs for throughput:

* ``-b / --batch-size`` (default 32) — batch size for model inference.  Increase for
  multi-GPU setups.
* ``-n / --num-workers`` (default: auto) — number of dataloader workers feeding patches
  to PyTorch.  The default heuristic is ``min(2 × GPU count, CPU count)``.
* ``--export-workers`` (default: auto) — worker processes for GeoJSON / OME-CSV export.
  The default reserves headroom for the OS and inference.
* ``--stitch-workers`` (default: auto) — thread pool size for TileFuse object-based
  detection stitching.  Default: ``min(8, CPU // 2)``.


Output structure
----------------

::

   results/
   ├── masks/                  # tissue masks with contours
   ├── model-outputs-csv/      # per-patch and per-cell classification tables
  ├── model-outputs-geojson/  # GeoJSON from wsinsight reg --export-geojson
   ├── model-outputs-omecsv/   # OME-CSV from wsinsight reg --omecsv
   ├── patches/                # HDF5 with patch coordinates
   ├── hplot-outputs-csv/      # per-slide H-plot intermediates
   ├── hplot-outputs.csv       # cohort-level H-plot summary (after hplot-finalize)
   ├── ncomp-outputs-csv/      # per-cell neighborhood composition
   ├── niche-outputs-csv/        # niche analysis
   │   ├── cells/              # per-cell niche labels + features
   │   └── niches/               # annotation-level niche regions
   ├── niche-outputs-geojson/    # niche GeoJSON exports
   │   ├── cells/              # cell detections with niche labels
   │   └── niches/               # niche region annotations
   ├── graphs/                 # cached Delaunay triangulations (HDF5, shared by hplot/ncomp/niche)
   ├── export-csv/             # merged per-cell CSV (inference + hplot + ncomp + niche)
   ├── export-geojson/         # GeoJSON export (wsinsight export --geojson)
   ├── export-omecsv/          # OME-CSV export (wsinsight export --omecsv)
   └── <command>_metadata_*.json  # per-command run log (run/patch/infer/export/
                               #   ncomp/hplot/niche/... each write one)

GeoJSON/OME outputs can be loaded into QuPath, napari, or GIS tools for spatial analysis.


Containers (no local installation required)
--------------------------------------------

A prebuilt GPU-enabled Docker image is published to Docker Hub.  It includes all
dependencies (conda, GDAL, PyTorch, TensorFlow, WSInsight) so **no local
installation is needed** beyond Docker and the
`NVIDIA Container Toolkit <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>`_.

::

   docker pull huangchtw/wsinsight:latest

The repository ships a helper script that pulls the image, mounts a data
directory as ``/workspace``, and supports both interactive and direct-command
modes::

   # Interactive shell — all GPUs
   bash docker-run.sh /path/to/data

   # Interactive shell — pin to GPU 2
   bash docker-run.sh /path/to/data 2

   # Direct command — all GPUs (pass "" as GPU_ID)
   bash docker-run.sh /path/to/data "" wsinsight run \
       --wsi-dir /workspace/slides --results-dir /workspace/results \
       --model breast-tumor-resnet34.tcga-brca

   # Direct command — GPU 2
   bash docker-run.sh /path/to/data 2 wsinsight run \
       --wsi-dir /workspace/slides --results-dir /workspace/results \
       --model breast-tumor-resnet34.tcga-brca

When a command is provided after the GPU argument, the container executes it
and exits.  When no command is given, you land in an interactive shell with the
conda ``wsinsight`` environment already activated.

Alternatively, run a one-shot command without the helper script::

   docker run --rm -it \
      --gpus all --shm-size=32g \
      --user $(id -u):$(id -g) \
      -v /path/to/slides:/slides \
      -v /path/to/results:/results \
      huangchtw/wsinsight:latest \
      bash -lc 'wsinsight run --wsi-dir /slides --results-dir /results \
         --model breast-tumor-resnet34.tcga-brca'

``--shm-size=32g`` is recommended for multi-worker dataloaders (PyTorch uses
``/dev/shm`` for shared memory).  The image bakes in
``WSINSIGHT_ZOO_REGISTRY_PATH`` and ``KERAS_HOME`` so the CLI works without any
environment setup.

To build the image from source (maintainers)::

   bash docker-build-push.sh


Using your own model
--------------------

Custom TorchScript models are supported via JSON configuration files that follow
``wsinsight/schemas/model-config.schema.json``. Validate the JSON with any schema-aware
editor and run inference with:

::

   wsinsight run \
      --wsi-dir slides/ \
      --results-dir results/ \
      --model-path path/to/model.ts \
      --config my-config.json

Alternatively, point ``-z / --zoo-model-dir`` at a folder that already contains
``config.json`` and ``torchscript_model.pt``. This shorthand replaces the
``--config`` + ``--model-path`` pair:

::

   wsinsight run \
      --wsi-dir slides/ \
      --results-dir results/ \
      --zoo-model-dir path/to/zoo-model/


Exporting predictions
---------------------

The :code:`model-outputs-geojson/` and :code:`model-outputs-omecsv/` folders are produced
automatically when :code:`wsinsight run` completes. They can be copied directly into
QuPath projects or ingested into downstream analytics pipelines without additional CLI
steps.

For more control, use the standalone ``wsinsight export`` command.  It merges all
available per-cell analytics — base inference CSVs, H-plot cell features, ncomp
neighborhood composition, and niche labels/features — into ``export-csv/``, then writes the merged data to
``export-geojson/`` and/or ``export-omecsv/`` depending on the flags provided.  This
command can be run at any time after inference, and optionally after ``hplot``,
``ncomp``, or ``niche``, without re-running the full pipeline.

At least one of ``--geojson`` or ``--omecsv`` must be supplied.

Required options:

* ``-o / --results-dir`` — results directory produced by a prior ``run`` / ``infer`` /
  ``hplot`` / ``ncomp`` / ``niche`` invocation.  Must contain a ``model-outputs-csv/`` subfolder.

Optional options:

* ``--geojson`` — export per-cell data to GeoJSON files (``export-geojson/``).
* ``--omecsv`` — export per-cell data to compressed OME-CSV files (``export-omecsv/``).
  Compatible with QuPath and OMERO+.
* ``--overlap-ratio`` (default 0.0) — overlap ratio used during inference (must
  match the original run).  Controls tile-box shrinkage in exported features.
* ``--object-type`` (default ``detection``) — QuPath object-type label embedded in each
  exported feature.  Choices: ``tile``, ``detection``, ``annotation``.
* ``--export-workers`` (default 4) — worker processes for parallel serialisation.
* ``--overwrite`` — re-build export CSVs even when ``export-csv/`` already contains
  up-to-date files.  Useful after re-running ``hplot``, ``ncomp``, or ``niche``.

Example::

    wsinsight export \
        --results-dir results/ \
        --geojson \
        --omecsv \
        --export-workers 8
