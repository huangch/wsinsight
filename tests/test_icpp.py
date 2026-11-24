"""Behavioral tests for H-Plot-aligned, KDE-guided ICPP trajectories."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from scipy.spatial import Delaunay

from wsinsight import cancel
from wsinsight.cli.cli import cli
from wsinsight.insightlib import icpp_generation
from wsinsight.insightlib.icpp_generation import DensityField
from wsinsight.insightlib.icpp_generation import IcppSettings
from wsinsight.insightlib.icpp_generation import VirtualHplot
from wsinsight.insightlib.icpp_generation import _triangulation_edges
from wsinsight.insightlib.icpp_generation import trace_path
from wsinsight.insightlib.insight_helpers import k_hop_neighbors
from wsinsight.mcp import adapters
from wsinsight.mcp import schema


def _graph(points: np.ndarray, settings: IcppSettings) -> VirtualHplot:
    triangulation = Delaunay(points)
    edges = _triangulation_edges(
        triangulation, points, settings.max_neighbor_distance_um
    )
    _, adjacency, _ = k_hop_neighbors(len(points), edges, settings.k)
    return VirtualHplot(
        points,
        1.0,
        np.arange(len(points)) % 3 == 0,
        triangulation,
        adjacency,
        settings,
    )


@pytest.mark.parametrize("hops", [1, 2, 3])
def test_virtual_neighborhood_matches_explicit_delaunay_insertion(monkeypatch, hops):
    rng = np.random.default_rng(7)
    points = rng.uniform(0, 100, size=(65, 2))
    settings = IcppSettings(max_neighbor_distance_um=32, k=hops)
    graph = _graph(points, settings)
    samples = [
        points[triangle].T @ np.array([0.2, 0.3, 0.5])
        for triangle in graph.triangulation.simplices[:30]
    ]
    for point in samples:
        actual, reason = graph.neighborhood(point)
        augmented = np.vstack((points, point))
        triangulation = Delaunay(augmented)
        edges = _triangulation_edges(
            triangulation, augmented, settings.max_neighbor_distance_um
        )
        neighbors, _, _ = k_hop_neighbors(len(augmented), edges, settings.k)
        expected = set(neighbors[-1]) - {len(points)}
        if expected:
            assert reason == ""
            assert set(actual) == expected
        else:
            assert actual is None

    point = samples[0]
    expected, reason = graph.neighborhood(point)
    assert reason == ""
    monkeypatch.setattr(graph, "_cavity", lambda *_args: None)
    fallback, reason = graph.neighborhood(point)
    assert reason == ""
    np.testing.assert_array_equal(fallback, expected)


def test_observation_support_checks_path_segment():
    points = np.array([[0, 0], [100, 0], [0, 10], [100, 10]], dtype=float)
    graph = _graph(points, IcppSettings(support_um=10))
    assert graph.supports(points[0], points[2])
    assert not graph.supports(points[0], points[1])


def test_stagnation_and_duplicate_origins_are_not_reported_as_entries():
    points = np.array(
        [[0, 0], [10, 0], [0, 10], [10, 10], [20, 10], [20, 0]], dtype=float
    )
    settings = IcppSettings(n=8)
    graph = _graph(points, settings)
    flat = np.zeros((20, 20))
    field = DensityField(np.array([-20.0, -20.0]), 5.0, flat, flat)
    stalled = trace_path(points[0], graph, field)
    assert stalled.termination == "gradient_stagnation"
    assert stalled.entry_arc_um is None
    assert len(stalled.nodes_um) == 1

    duplicate_graph = _graph(np.vstack((points, points[0])), settings)
    duplicate = trace_path(points[0], duplicate_graph, field)
    assert duplicate.termination == "invalid_neighborhood"
    assert duplicate.detail == "duplicate_cell_centers"
    assert duplicate.entry_arc_um is None


@pytest.fixture()
def hplot_results(tmp_path: Path) -> tuple[Path, set[int], int]:
    result = tmp_path / "results"
    (result / "patches").mkdir(parents=True)
    (result / "model-outputs-csv").mkdir()
    with h5py.File(result / "patches" / "synthetic.h5", "w") as patch:
        slide = patch.create_group("slide")
        slide.attrs["slide_path"] = "/not-needed/synthetic.svs"
        slide.attrs["slide_mpp"] = 0.5
        patch.create_dataset("coords", data=np.zeros((1, 2), dtype=np.int32))

    x, y = np.meshgrid(np.arange(0, 301, 5), np.arange(0, 201, 5))
    grid = np.column_stack((x.ravel(), y.ravel()))
    jitter = np.random.default_rng(14).uniform(-0.3, 0.3, size=grid.shape)
    centers = np.rint((grid + jitter) / 0.5).astype(int)
    labels = np.where(grid[:, 0] >= 120, 0, 2)
    outside = {
        int(np.flatnonzero((grid[:, 0] == px) & (grid[:, 1] == 100))[0])
        for px in (0, 60)
    }
    inside = int(np.flatnonzero((grid[:, 0] == 180) & (grid[:, 1] == 100))[0])
    labels[list(outside) + [inside]] = 1
    probabilities = np.full((len(grid), 3), 0.02)
    probabilities[np.arange(len(grid)), labels] = 0.96
    cells = pd.DataFrame(
        {
            "minx": centers[:, 0] - 2,
            "miny": centers[:, 1] - 2,
            "width": 4,
            "height": 4,
            "prob_tumor": probabilities[:, 0],
            "prob_immune": probabilities[:, 1],
            "prob_other": probabilities[:, 2],
        }
    )
    cells.to_csv(result / "model-outputs-csv" / "synthetic.csv", index=False)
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
    assert (result / "hplot-outputs-csv" / "cells" / "synthetic.csv").exists()
    return result, outside, inside


def _invoke_icpp(result: Path, *options: str):
    return CliRunner().invoke(
        cli,
        ["icpp", "-o", str(result), *options],
        env={"WSINSIGHT_EXPERIMENTAL": "1"},
    )


def test_icpp_end_to_end_and_hplot_settings_contract(hplot_results):
    result, outside, inside = hplot_results
    run = _invoke_icpp(result)
    assert run.exit_code == 0, (run.output, run.exception)
    output = result / "icpp-outputs-csv"
    paths = pd.read_csv(output / "paths" / "synthetic.csv")
    nodes = pd.read_csv(output / "nodes" / "synthetic.csv")
    profiles = pd.read_csv(output / "profiles" / "synthetic.csv")

    assert set(paths["cell_index"]) == outside
    assert inside not in set(paths["cell_index"])
    assert paths["fate"].eq("entered_base_region").all()
    assert paths["termination"].eq("post_entry_target").all()
    np.testing.assert_allclose(paths["post_entry_arc_um"], 50, atol=1e-6)
    for _, path_nodes in nodes.groupby("cell_index"):
        assert np.all(np.diff(path_nodes["arc_um"]) > 0)
    longest = paths.sort_values("boundary_crossing_arc_um").iloc[-1]
    hplot_cells = pd.read_csv(result / "hplot-outputs-csv" / "cells" / "synthetic.csv")
    assert longest["origin_x_um"] == pytest.approx(
        hplot_cells.iloc[int(longest["cell_index"])]["center_x"] * 0.5
    )
    selected = profiles.loc[profiles["cell_index"] == longest["cell_index"]]
    signed = selected["signed_boundary_arc_um"].to_numpy()
    for distance in np.arange(-50, 101, 10):
        matching = np.flatnonzero(np.isclose(signed, distance, atol=1e-6))
        assert len(matching) == 1
        assert selected.iloc[matching[0]]["neighborhood_valid"]
    props = selected.filter(like="prop_").to_numpy()
    np.testing.assert_allclose(props.sum(axis=1), 1.0)

    repeated = _invoke_icpp(result)
    assert repeated.exit_code == 0, (repeated.output, repeated.exception)
    metadata_file = output / "metadata" / "synthetic.json"
    original_metadata = metadata_file.read_text()
    for key, value in (("paths", "invalid"), ("entered", True)):
        broken_metadata = json.loads(original_metadata)
        broken_metadata["counts"][key] = value
        metadata_file.write_text(json.dumps(broken_metadata))
        invalid_metadata = _invoke_icpp(result)
        assert invalid_metadata.exit_code != 0
        assert "--overwrite" in invalid_metadata.output
    metadata_file.write_text(original_metadata)
    hplot_file = result / "hplot-outputs-csv" / "cells" / "synthetic.csv"
    original_hplot = hplot_file.read_text()
    hplot_file.write_text(original_hplot + "\n")
    changed_input = _invoke_icpp(result)
    assert changed_input.exit_code != 0
    assert "--overwrite" in changed_input.output
    hplot_file.write_text(original_hplot)
    changed = _invoke_icpp(result, "--step-um", "7")
    assert changed.exit_code != 0
    assert "--overwrite" in changed.output
    mismatch = _invoke_icpp(result, "--r", "0.9", "--overwrite")
    assert mismatch.exit_code != 0
    assert "must match" in mismatch.output or "does not match" in mismatch.output
    with (output / "nodes" / "synthetic.csv").open("a") as stream:
        stream.write("corrupt\n")
    corrupt = _invoke_icpp(result)
    assert corrupt.exit_code != 0
    assert "--overwrite" in corrupt.output


def test_origin_sampling_is_reproducible_and_precedes_tracing(hplot_results):
    result, outside, _ = hplot_results
    options = ("--max-origins", "1", "--seed", "7")
    run = _invoke_icpp(result, *options)
    assert run.exit_code == 0, (run.output, run.exception)
    paths_file = result / "icpp-outputs-csv" / "paths" / "synthetic.csv"
    first = pd.read_csv(paths_file)
    metadata_file = result / "icpp-outputs-csv" / "metadata" / "synthetic.json"
    counts = json.loads(metadata_file.read_text())["counts"]
    assert counts["eligible_origins"] == len(outside)
    assert len(first) == 1
    assert int(first.iloc[0]["cell_index"]) in outside
    repeated = _invoke_icpp(result, *options, "--overwrite")
    assert repeated.exit_code == 0, (repeated.output, repeated.exception)
    pd.testing.assert_frame_equal(pd.read_csv(paths_file), first)


def test_cancellation_before_publication_does_not_report_success(
    hplot_results, monkeypatch
):
    result, _, _ = hplot_results
    write_slide = icpp_generation._write_slide

    def cancel_after_tracing(*args, **kwargs):
        counts = write_slide(*args, **kwargs)
        cancel.request_cancel()
        return counts

    monkeypatch.setattr(icpp_generation, "_write_slide", cancel_after_tracing)
    try:
        run = _invoke_icpp(result)
    finally:
        cancel.clear_cancel()
    assert run.exit_code != 0
    assert not (result / "icpp-outputs-csv" / "metadata" / "synthetic.json").exists()


def test_icpp_reconstructs_hplot_graph_instead_of_trusting_stale_cache(hplot_results):
    result, outside, _ = hplot_results
    with h5py.File(result / "graphs" / "synthetic.h5", "a") as graph:
        graph["edges_length"][:] = np.inf
    run = _invoke_icpp(result)
    assert run.exit_code == 0, (run.output, run.exception)
    paths = pd.read_csv(result / "icpp-outputs-csv" / "paths" / "synthetic.csv")
    assert set(paths["cell_index"]) == outside


def test_icpp_requires_experimental_opt_in(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("WSINSIGHT_EXPERIMENTAL", raising=False)
    run = CliRunner().invoke(cli, ["icpp", "-o", str(tmp_path)])
    assert run.exit_code != 0
    assert "experimental" in run.output.lower()


def test_icpp_is_experimental_background_mcp_tool():
    assert "icpp" not in schema.discover_commands(experimental=False)
    command = schema.discover_commands(experimental=True)["icpp"]
    assert schema.is_long_running("icpp")
    argv = adapters.args_to_argv(command, {"results_dir": "/results", "step_um": 3.0})
    assert argv == ["icpp", "--results-dir", "/results", "--step-um", "3.0"]


def test_wrapper_recognizes_icpp_with_a_stale_command_cache(tmp_path: Path):
    cache = tmp_path / ".cache" / "wsinsight" / "commands.txt"
    cache.parent.mkdir(parents=True)
    cache.write_text("run\nhplot\n", encoding="utf-8")
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    wrapper = Path(__file__).resolve().parents[1] / "wsinsight.sh"
    result = subprocess.run(
        ["bash", str(wrapper), "--dry-run", "icpp", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "icpp" in result.stdout


@pytest.mark.parametrize("experimental", [None, "1"])
def test_docker_wrapper_forwards_experimental_opt_in(tmp_path: Path, experimental):
    cache = tmp_path / ".cache" / "wsinsight" / "commands.txt"
    cache.parent.mkdir(parents=True)
    cache.write_text("run\nhplot\n", encoding="utf-8")
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    docker.chmod(0o755)
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    if experimental is None:
        env.pop("WSINSIGHT_EXPERIMENTAL", None)
    else:
        env["WSINSIGHT_EXPERIMENTAL"] = experimental
    wrapper = Path(__file__).resolve().parents[1] / "wsinsight.sh"
    for dry_run in (False, True):
        args = ["bash", str(wrapper), "-b", "docker", "-d", str(tmp_path), "--no-pull"]
        if dry_run:
            args.append("--dry-run")
        result = subprocess.run(
            [*args, "icpp", "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        argv = shlex.split(result.stdout) if dry_run else result.stdout.splitlines()
        if experimental is None:
            assert "WSINSIGHT_EXPERIMENTAL" not in argv
        else:
            index = argv.index("WSINSIGHT_EXPERIMENTAL")
            assert argv[index - 1] == "-e"
