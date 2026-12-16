from wsinsight.cli.hplot import _normalize_types
from wsinsight.cli.hplot import _read_prob_columns
from wsinsight.uri_path import URIPath


def test_class_names_with_spaces_match_normalized_cli_types(tmp_path):
    csv = tmp_path / "slide.csv"
    csv.write_text("minx,miny,prob_Cancer cell,prob_Lymphocytes\n0,0,0.9,0.1\n")
    available = _read_prob_columns(URIPath(str(csv)))
    assert set(_normalize_types(["Cancer_cell", "lymphocytes"])) <= available
