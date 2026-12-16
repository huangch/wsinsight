"""Behavioral tests for IED-Profiling (inflamed / excluded / desert) border labels."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from scipy.spatial import Delaunay

from wsinsight.cli.cli import cli
from wsinsight.insightlib.icpp_generation import IcppSettings
from wsinsight.insightlib.icpp_generation import VirtualHplot
from wsinsight.insightlib.icpp_generation import _triangulation_edges
from wsinsight.insightlib.iedp_generation import TERMINATIONS
from wsinsight.insightlib.iedp_generation import DensityGrid
from wsinsight.insightlib.iedp_generation import IedpSettings
from wsinsight.insightlib.iedp_generation import ThresholdSettings
from wsinsight.insightlib.iedp_generation import classify
from wsinsight.insightlib.iedp_generation import ied_thresholds
from wsinsight.insightlib.iedp_generation import neighborhoods
from wsinsight.insightlib.iedp_generation import slide_summary
from wsinsight.insightlib.iedp_generation import trace_batch
from wsinsight.insightlib.insight_helpers import k_hop_neighbors
from wsinsight.mcp import schema


def test_outside_path_is_unlimited_by_default():
    assert IedpSettings().outside_um is None
    assert IedpSettings(outside_um=100).outside_um == 100
    outside_option = next(
        option for option in cli.commands["iedp"].params if option.name == "outside_um"
    )
    assert outside_option.default is None


@pytest.mark.parametrize(
    ("second_cluster", "ratio", "termination", "end_x"),
    [
        (False, None, "gradient_stagnation", 75.0),
        (False, 0.1, "max_distance", 150.0),
        (True, 0.1, "kde_local_min", 130.0),
    ],
)
def test_outward_coasting_keeps_heading_until_a_hard_limit(
    second_cluster, ratio, termination, end_x
):
    grid = np.mgrid[-30:31:5, -30:31:5].reshape(2, -1).T.astype(float)
    base = grid[np.hypot(*grid.T) <= 30]
    if second_cluster:
        base = np.vstack([base, base + [180.0, 0.0]])
    stroma = np.column_stack([np.arange(35.0, 260.0, 5.0), np.zeros(45)])
    settings = IedpSettings(outside_coast_ratio=ratio)
    field = DensityGrid(base, np.vstack([base, stroma]), settings)

    nodes, moves, terms, _ = trace_batch(
        np.array([[30.0, 0.0]]), -1, 120.0, field, settings, ratio
    )

    assert TERMINATIONS[terms[0]] == termination
    np.testing.assert_allclose(nodes[0, moves[0]], [end_x, 0.0], atol=0.5)


def test_batched_neighborhoods_match_virtual_hplot():
    rng = np.random.default_rng(3)
    points_px = rng.uniform(0, 200, size=(120, 2))
    settings = IcppSettings(max_neighbor_distance_um=30, k=2)
    triangulation = Delaunay(points_px)
    edges = _triangulation_edges(triangulation, points_px, 30 / 0.5)
    _, adjacency, _ = k_hop_neighbors(len(points_px), edges, settings.k)
    graph = VirtualHplot(
        points_px,
        0.5,
        np.ones(len(points_px), bool),
        triangulation,
        adjacency,
        settings,
    )
    queries = np.vstack(
        (rng.uniform(-10, 110, size=(40, 2)), graph.points_um[:5], [[-50.0, -50.0]])
    )
    batched = neighborhoods(graph, queries)
    for point, actual in zip(queries, batched, strict=True):
        expected, _ = graph.neighborhood(point)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual, expected)


def test_rule_tests_inflamed_then_excluded_then_desert():
    scores = pd.DataFrame(
        {
            "I_score": [0.9, 0.1, 0.1, 0.1, 0.1, 0.9],
            "E_score": [0.5, 0.9, 0.9, 0.5, 0.5, 0.5],
            "D_score": [0.9, 0.3, 0.8, 0.8, 0.3, 0.3],
            "valid": [True, True, True, True, True, False],
        }
    )
    thresholds = {"tau_I": 0.6, "tau_E": 0.8, "tau_D": 0.7}
    # I wins over D; E needs a non-scarce outside (D_score <= tau_D).
    assert classify(scores, thresholds).tolist() == ["I", "E", "D", "D", "M", "U"]
    with pytest.raises(ValueError, match="tau_E"):
        classify(scores, {**thresholds, "tau_E": 0.5})


def test_global_scores_average_e_over_non_desert_anchors():
    labelled = pd.DataFrame(
        {
            "slide_id": ["s"] * 5 + ["t"],
            "I_score": [0.4, 0.2, 0.0, 0.0, 0.9, 0.1],
            "E_score": [0.2, 0.8, 0.5, 0.5, 0.9, 0.5],
            "D_score": [0.1, 0.3, 0.9, 0.9, 0.0, 0.9],
            "label": ["I", "E", "D", "D", "U", "D"],
        }
    )
    slides = slide_summary(labelled).set_index("slide_id")
    assert slides.loc["s", "global_E_score"] == pytest.approx(0.5)
    assert slides.loc["s", "global_I_score"] == pytest.approx(0.15)
    assert slides.loc["s", "global_D_label"] == pytest.approx(0.5)
    assert (
        slides.loc["s", "global_label"] == "D" and slides.loc["s", "n_determinate"] == 4
    )
    assert np.isnan(slides.loc["t", "global_E_score"])


def test_thresholds_weight_patients_not_slides():
    rng = np.random.default_rng(0)

    def slide(name: str, level: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        anchors = pd.DataFrame(
            {
                "slide_id": name,
                "anchor": np.arange(50),
                "nb_in": 20,
                "nb_out": 20,
                "n_in": 40,
            }
        )
        null = pd.DataFrame(
            {
                "slide_id": name,
                "anchor": np.tile(np.arange(50), 4),
                **{
                    f"k_{side}_{variant}": rng.integers(level, level + 5, 200)
                    for side in ("in", "out")
                    for variant in ("all", "nbg")
                },
            }
        )
        return anchors, null

    (a1, n1), (a2, n2) = slide("a", 0), slide("b", 10)
    settings = ThresholdSettings(n_boot=0)
    base = ied_thresholds(
        pd.concat([a1, a2]), pd.concat([n1, n2]), {"a": "P1", "b": "P2"}, settings
    )
    # A second slide of patient P1 with the same counts must not shift the thresholds.
    a3, n3 = a1.assign(slide_id="a2"), n1.assign(slide_id="a2")
    repeated = ied_thresholds(
        pd.concat([a1, a3, a2]),
        pd.concat([n1, n3, n2]),
        {"a": "P1", "a2": "P1", "b": "P2"},
        settings,
    )
    for name in ("tau_I", "tau_E", "tau_D"):
        assert repeated[name] == pytest.approx(base[name])
    assert repeated["n_patients"] == 2 and repeated["n_slides"] == 3


@pytest.fixture()
def hplot_results(tmp_path: Path) -> Path:
    """Tumour on the right; immune cells stay in the stroma (lower half) or enter it (upper half)."""
    result = tmp_path / "results"
    (result / "patches").mkdir(parents=True)
    (result / "model-outputs-csv").mkdir()
    with h5py.File(result / "patches" / "synthetic.h5", "w") as patch:
        slide = patch.create_group("slide")
        slide.attrs["slide_path"] = "/not-needed/synthetic.svs"
        slide.attrs["slide_mpp"] = 0.5
        patch.create_dataset("coords", data=np.zeros((1, 2), dtype=np.int32))

    x, y = np.meshgrid(np.arange(0, 301, 5), np.arange(0, 301, 5))
    grid = np.column_stack((x.ravel(), y.ravel()))
    jitter = np.random.default_rng(14).uniform(-0.3, 0.3, size=grid.shape)
    centers = np.rint((grid + jitter) / 0.5).astype(int)
    labels = np.where(grid[:, 0] >= 150, 0, 2)
    lower, upper = grid[:, 1] < 140, grid[:, 1] > 160
    stroma_band = (grid[:, 0] >= 100) & (grid[:, 0] < 150)
    tumour_band = (grid[:, 0] >= 150) & (grid[:, 0] < 200) & (grid[:, 0] % 10 == 0)
    labels[lower & stroma_band & (grid[:, 0] % 10 == 0)] = 1
    labels[upper & tumour_band] = 1
    labels[upper & stroma_band & (grid[:, 0] % 20 == 0)] = 1
    probabilities = np.full((len(grid), 3), 0.02)
    probabilities[np.arange(len(grid)), labels] = 0.96
    pd.DataFrame(
        {
            "minx": centers[:, 0] - 2,
            "miny": centers[:, 1] - 2,
            "width": 4,
            "height": 4,
            "prob_tumor": probabilities[:, 0],
            "prob_immune": probabilities[:, 1],
            "prob_other": probabilities[:, 2],
        }
    ).to_csv(result / "model-outputs-csv" / "synthetic.csv", index=False)
    run = CliRunner().invoke(
        cli,
        [
            "hplot",
            "-o",
            str(result),
            "--base-types",
            "tumor",
            "--target-types",
            "immune",
            "--num-workers",
            "1",
        ],
        env={"WSINSIGHT_EXPERIMENTAL": "1"},
    )
    assert run.exit_code == 0, (run.output, run.exception)
    return result


def _invoke(result: Path, *options: str):
    return CliRunner().invoke(
        cli, ["iedp", "-o", str(result), *options], env={"WSINSIGHT_EXPERIMENTAL": "1"}
    )


def test_iedp_end_to_end(hplot_results, tmp_path):
    result = hplot_results
    run = _invoke(result, "--n-boot", "20")
    assert run.exit_code == 0, (run.output, run.exception)
    output = result / "iedp-outputs-csv"
    anchors = pd.read_csv(output / "anchors" / "synthetic.csv")
    cells = pd.read_csv(result / "hplot-outputs-csv" / "cells" / "synthetic.csv")
    assert len(anchors) > 10
    assert (cells["signed_distance_to_border"].iloc[anchors["cell_index"]] == 0).all()
    for side in ("in", "out"):
        assert (anchors[f"k_{side}"] <= anchors[f"nb_{side}"]).all()
        assert (anchors[f"nb_{side}"] <= anchors[f"n_{side}"]).all()
    null = pd.read_csv(output / "null" / "synthetic.csv")
    assert len(null) == 20 * len(anchors)

    labelled = pd.read_csv(output / "anchor_labels.csv")
    assert set(labelled["label"]) <= set("IEDMU")
    upper = labelled["y_um"] > 170
    lower = labelled["y_um"] < 130
    assert labelled.loc[lower, "E_score"].mean() > labelled.loc[upper, "E_score"].mean()
    assert labelled.loc[upper, "I_score"].mean() > labelled.loc[lower, "I_score"].mean()
    thresholds = json.loads((output / "thresholds.json").read_text())
    assert thresholds["source"] == "null" and len(thresholds["tau_E_ci"]) == 2
    slides = pd.read_csv(output / "slide_summary.csv")
    fractions = slides.filter(regex=r"^global_[IEDM]_label$").sum(axis=1)
    np.testing.assert_allclose(fractions, 1.0)

    # Fixed thresholds relabel without recalibration; per-slide outputs are reused.
    fixed = tmp_path / "fixed.json"
    fixed.write_text(json.dumps({"tau_I": 2.0, "tau_E": 2.0, "tau_D": 2.0}))
    reuse = _invoke(result, "--thresholds", str(fixed))
    assert reuse.exit_code == 0, (reuse.output, reuse.exception)
    relabelled = pd.read_csv(output / "anchor_labels.csv")
    assert set(relabelled["label"]) <= {"M", "U"}
    pd.testing.assert_frame_equal(
        pd.read_csv(output / "anchors" / "synthetic.csv"), anchors
    )

    changed = _invoke(result, "--outside-um", "100")
    assert changed.exit_code != 0 and "--overwrite" in changed.output
    unknown = _invoke(result, "--target-types", "cd8", "--overwrite")
    assert unknown.exit_code != 0 and "cd8" in unknown.output


def test_patient_map_must_cover_every_slide(hplot_results, tmp_path):
    mapping = tmp_path / "patients.csv"
    mapping.write_text("slide_id,patient\nother,P1\n")
    run = _invoke(hplot_results, "--patient-map", str(mapping))
    assert run.exit_code != 0 and "synthetic" in run.output


def test_iedp_is_experimental_background_mcp_tool(tmp_path, monkeypatch):
    monkeypatch.delenv("WSINSIGHT_EXPERIMENTAL", raising=False)
    run = CliRunner().invoke(cli, ["iedp", "-o", str(tmp_path)])
    assert run.exit_code != 0 and "experimental" in run.output.lower()
    assert "iedp" not in schema.discover_commands(experimental=False)
    assert "iedp" in schema.discover_commands(experimental=True)
    assert schema.is_long_running("iedp")
