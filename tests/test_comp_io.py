"""ncomp/ecomp/tcomp output formats (csv, csv.gz, h5ad) and their readers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from wsinsight.export_helpers import build_export_csvs
from wsinsight.insightlib.comp_io import check_format
from wsinsight.insightlib.comp_io import is_comp_table
from wsinsight.insightlib.comp_io import read_comp_table
from wsinsight.insightlib.comp_io import write_comp_output
from wsinsight.uri_path import URIPath


def _comp_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "center_x": [2, 12, 30],
            "center_y": [2, 12, 30],
            "cell_type": ["a", "b", "a"],
            "neighborhood_size": [4, 2, 0],
            "neighborhood_a_count": [1.0, 2.0, 0.0],
            "neighborhood_a_prop": [0.25, 1.0, np.nan],
            "neighborhood_b_count": [3.0, 0.0, 0.0],
            "neighborhood_b_prop": [0.75, 0.0, np.nan],
        }
    )


def test_h5ad_layout_and_round_trip(tmp_path: Path):
    import anndata

    df = _comp_df()
    out = write_comp_output(df, URIPath(str(tmp_path)), "ncomp", "s1", "h5ad")
    assert out.name == "s1.h5ad" and out.parent.name == "ncomp-outputs-h5ad"

    adata = anndata.read_h5ad(str(out))
    assert list(adata.var_names) == ["a", "b"]
    np.testing.assert_allclose(np.asarray(adata.X)[0], [0.25, 0.75])
    np.testing.assert_allclose(np.asarray(adata.layers["counts"])[:, 0], [1, 2, 0])
    np.testing.assert_array_equal(adata.obsm["spatial"][1], [12, 12])

    pd.testing.assert_frame_equal(read_comp_table(out), df, check_dtype=False)
    assert sorted(p.name for p in (tmp_path / "ncomp-outputs-h5ad").iterdir()) == [
        "s1.h5ad"
    ]


@pytest.mark.parametrize("fmt,compression", [("csv", "gzip"), ("h5ad", "none")])
def test_export_merges_ncomp_in_any_format(tmp_path: Path, fmt, compression):
    results = tmp_path / "results"
    (results / "model-outputs-csv").mkdir(parents=True)
    pd.DataFrame(
        {
            "minx": [0, 10, 28],
            "miny": [0, 10, 28],
            "width": [4, 4, 4],
            "height": [4, 4, 4],
            "prob_a": [0.9, 0.1, 0.8],
        }
    ).to_csv(results / "model-outputs-csv" / "s1.csv", index=False)
    write_comp_output(
        _comp_df(), URIPath(str(results)), "ncomp", "s1", fmt, compression
    )

    (written,) = build_export_csvs(
        results, overwrite=True, include=frozenset({"ncomp"})
    )
    merged = pd.read_csv(written)
    np.testing.assert_allclose(merged["neighborhood_a_prop"], [0.25, 1.0, np.nan])


def test_compression_rejected_for_h5ad():
    with pytest.raises(ValueError, match="only supported with format='csv'"):
        check_format("h5ad", "gzip")

    from wsinsight.cli.ncomp import ncomp

    result = CliRunner().invoke(
        ncomp, ["-o", ".", "--format", "h5ad", "--compression", "gzip"]
    )
    assert result.exit_code == 2
    assert "only supported with --format csv" in result.output


def test_is_comp_table_accepts_all_formats():
    for name in ("s1.csv", "s1.csv.gz", "s1.h5ad"):
        assert is_comp_table(URIPath(f"/x/{name}"))
    for name in ("s1.json", ".s1.h5ad.partial-1.h5ad", "s1.csv.partial-1"):
        assert not is_comp_table(URIPath(f"/x/{name}"))
