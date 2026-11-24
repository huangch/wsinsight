"""Per-slide output I/O shared by ncomp / ecomp / tcomp.

Two output formats are supported:

``csv`` (default)
    ``<results_dir>/<cmd>-outputs-csv/<slide_id>.csv``, or ``.csv.gz`` with
    ``compression="gzip"``.
``h5ad``
    ``<results_dir>/<cmd>-outputs-h5ad/<slide_id>.h5ad`` (AnnData; one
    observation per row of the equivalent CSV):

    * ``X``                 — ``neighborhood_<type>_prop`` (float32)
    * ``layers["counts"]``  — ``neighborhood_<type>_count`` (float32)

      Both are sparse CSR when fewer than half the entries are non-zero
      (typical for ecomp/tcomp), dense otherwise (typical for ncomp).

    * ``var_names``         — the ``<type>`` names
    * ``obs``               — every other column (ids, coordinates, types, sizes)
    * ``obsm["spatial"]``   — ``[center_x, center_y]`` (``centroid_*`` for tcomp)
    * ``uns["wsinsight"]``  — command, slide id and original CSV column order

    ``--compression`` applies to CSV only.

Readers (:func:`find_comp_output` / :func:`read_comp_table`) accept every form
and return the same DataFrame layout as the CSV.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

import numpy as np
import pandas as pd

from ..uri_path import URIPath

_logger = logging.getLogger(__name__)

FORMAT_CHOICES: tuple[str, ...] = ("csv", "h5ad")
COMPRESSION_CHOICES: tuple[str, ...] = ("none", "gzip")
_CSV_SUFFIX_BY_COMPRESSION = {"none": ".csv", "gzip": ".csv.gz"}
# Longest first so ``.csv.gz`` is matched before ``.csv``.
TABLE_SUFFIXES: tuple[str, ...] = (".csv.gz", ".csv", ".h5ad")
# Level 6 gives ~5-7x on comp outputs at ~2.5x the time of level 1; Python's
# gzip default (9) is much slower for little extra gain.
_GZIP_LEVEL = 6
_FEATURE_RE = re.compile(r"^neighborhood_(?P<type>.+)_(?P<kind>prop|count)$")
_SPATIAL_CANDIDATES = (("center_x", "center_y"), ("centroid_x", "centroid_y"))


def check_format(output_format: str, compression: str = "none") -> tuple[str, str]:
    """Validate and normalise ``(output_format, compression)``."""
    f = (output_format or "csv").lower()
    c = (compression or "none").lower()
    if f not in FORMAT_CHOICES:
        raise ValueError(
            f"format must be one of {FORMAT_CHOICES}, got {output_format!r}"
        )
    if c not in COMPRESSION_CHOICES:
        raise ValueError(
            f"compression must be one of {COMPRESSION_CHOICES}, got {compression!r}"
        )
    if f == "h5ad" and c != "none":
        raise ValueError("compression is only supported with format='csv'")
    return f, c


def output_dir(results_dir: URIPath, command: str, output_format: str) -> URIPath:
    return results_dir / f"{command}-outputs-{output_format}"


def comp_output_path(
    results_dir: URIPath,
    command: str,
    slide_id: str,
    output_format: str = "csv",
    compression: str = "none",
) -> URIPath:
    """Return the output path for *slide_id* in the requested format."""
    f, c = check_format(output_format, compression)
    suffix = ".h5ad" if f == "h5ad" else _CSV_SUFFIX_BY_COMPRESSION[c]
    return output_dir(results_dir, command, f) / f"{slide_id}{suffix}"


def slide_id_from_table_name(name: str) -> Optional[str]:
    """Strip a recognised table suffix from *name*; ``None`` otherwise."""
    for suf in TABLE_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return None


def is_comp_table(path: URIPath) -> bool:
    # Hidden names are in-progress temporary files from write_comp_output.
    return not path.name.startswith(".") and (
        slide_id_from_table_name(path.name) is not None
    )


def _candidates(
    results_dir: URIPath, command: str, slide_id: str, output_format: str | None
) -> list[URIPath]:
    out: list[URIPath] = []
    if output_format in (None, "csv"):
        d = output_dir(results_dir, command, "csv")
        out += [d / f"{slide_id}.csv", d / f"{slide_id}.csv.gz"]
    if output_format in (None, "h5ad"):
        out.append(output_dir(results_dir, command, "h5ad") / f"{slide_id}.h5ad")
    return out


def find_comp_output(
    results_dir: URIPath,
    command: str,
    slide_id: str,
    output_format: str | None = None,
) -> Optional[URIPath]:
    """Existing per-slide output (``.csv`` > ``.csv.gz`` > ``.h5ad``), or ``None``.

    *output_format* restricts the search to one format; ``csv`` matches both
    plain and gzip CSV.
    """
    for p in _candidates(results_dir, command, slide_id, output_format):
        if p.exists():
            return p
    return None


def _local_path(path: URIPath | str | os.PathLike) -> str:
    if isinstance(path, URIPath):
        return path.materialize()
    return os.fspath(path)


def read_comp_table(path: URIPath | str | os.PathLike, **kwargs) -> pd.DataFrame:
    """Read a ``.csv``, ``.csv.gz`` or ``.h5ad`` comp output as a DataFrame."""
    name = path.name if isinstance(path, URIPath) else os.fspath(path)
    if str(name).endswith(".h5ad"):
        return _h5ad_to_df(_local_path(path))
    compression = "gzip" if str(name).endswith(".gz") else None
    if isinstance(path, URIPath):
        with path.open("rb") as fp:
            return pd.read_csv(fp, compression=compression, **kwargs)
    return pd.read_csv(path, compression=compression, **kwargs)


def _df_to_anndata(df: pd.DataFrame, command: str, slide_id: str):
    import scipy.sparse as sp
    from anndata import AnnData

    df = df.reset_index(drop=True)
    types: list[str] = []
    for c in df.columns:
        m = _FEATURE_RE.match(c)
        if m and m["kind"] == "prop" and f"neighborhood_{m['type']}_count" in df:
            types.append(m["type"])
    prop_cols = [f"neighborhood_{t}_prop" for t in types]
    count_cols = [f"neighborhood_{t}_count" for t in types]
    feature_cols = set(prop_cols) | set(count_cols)

    def _matrix(cols: list[str]):
        a = df[cols].to_numpy(dtype=np.float32) if cols else np.zeros((len(df), 0))
        a = np.nan_to_num(a, nan=0.0).astype(np.float32)
        # CSR costs 8 bytes per non-zero vs 4 per entry dense.
        if a.size and np.count_nonzero(a) < a.size / 2:
            return sp.csr_matrix(a)
        return a

    obs = df[[c for c in df.columns if c not in feature_cols]].copy()
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = pd.Categorical(obs[c])
    obs.index = pd.Index([str(i) for i in range(len(df))], name="row")

    adata = AnnData(X=_matrix(prop_cols), obs=obs, var=pd.DataFrame(index=types))
    adata.layers["counts"] = _matrix(count_cols)
    for xc, yc in _SPATIAL_CANDIDATES:
        if xc in df and yc in df:
            adata.obsm["spatial"] = df[[xc, yc]].to_numpy(dtype=np.float32)
            break
    adata.uns["wsinsight"] = {
        "command": command,
        "slide_id": slide_id,
        "columns": list(df.columns),
    }
    return adata


def _h5ad_to_df(local_path: str) -> pd.DataFrame:
    import anndata

    adata = anndata.read_h5ad(local_path)
    df = adata.obs.reset_index(drop=True).copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object)
    props = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    counts = adata.layers["counts"]
    counts = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
    sizes = df["neighborhood_size"].to_numpy() if "neighborhood_size" in df else None
    extra = {}
    for j, t in enumerate(adata.var_names):
        extra[f"neighborhood_{t}_count"] = counts[:, j].astype(np.float64)
        p = props[:, j].astype(np.float64)
        if sizes is not None:
            # Proportions are undefined (NaN in CSV) for empty neighborhoods.
            p = np.where(sizes > 0, p, np.nan)
        extra[f"neighborhood_{t}_prop"] = p
    df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    order = list(adata.uns.get("wsinsight", {}).get("columns", []))
    if order and set(order) == set(df.columns):
        df = df[order]
    return df


def _remove_stale(results_dir: URIPath, command: str, slide_id: str, keep: URIPath):
    """Remove other CSV variants of the same slide (csv vs csv.gz)."""
    if not keep.name.endswith((".csv", ".csv.gz")):
        return
    for other in _candidates(results_dir, command, slide_id, "csv"):
        if other.name == keep.name or not other.exists():
            continue
        if other.is_local:
            os.remove(os.fspath(other))
        else:
            _logger.warning("Stale output left in place (remote): %s", other)


def write_comp_output(
    df: pd.DataFrame,
    results_dir: URIPath,
    command: str,
    slide_id: str,
    output_format: str = "csv",
    compression: str = "none",
) -> URIPath:
    """Write *df* in the requested format and return the written path.

    Local writes go to a temporary sibling file that is renamed into place, so
    an interrupted run never leaves a truncated file that a later run would
    mistake for a finished output.  Writing one CSV variant removes the other
    (``.csv`` vs ``.csv.gz``); CSV and h5ad outputs live in separate
    directories and do not replace each other.
    """
    f, c = check_format(output_format, compression)
    path = comp_output_path(results_dir, command, slide_id, f, c)
    path.parent.mkdir(parents=True, exist_ok=True)

    if f == "h5ad":
        adata = _df_to_anndata(df, command, slide_id)
        writer = lambda target: adata.write_h5ad(target)  # noqa: E731
    else:
        pd_compression = (
            {"method": "gzip", "compresslevel": _GZIP_LEVEL, "mtime": 0}
            if c == "gzip"
            else None
        )
        writer = lambda target: df.to_csv(  # noqa: E731
            target, index=False, compression=pd_compression
        )

    if path.is_local:
        final = os.fspath(path)
        tmp_dir, base = os.path.split(final)
        tmp = os.path.join(tmp_dir, f".{base}.partial-{os.getpid()}")
        if f == "h5ad":
            tmp += ".h5ad"
        try:
            writer(tmp)
            os.replace(tmp, final)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    else:
        import tempfile

        fd, tmp = tempfile.mkstemp(suffix=path.name)
        os.close(fd)
        try:
            writer(tmp)
            with open(tmp, "rb") as src, path.open("wb") as dst:
                dst.write(src.read())
        finally:
            os.remove(tmp)

    _remove_stale(results_dir, command, slide_id, path)
    return path
