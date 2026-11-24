"""MCXAE integration: no slide leakage, no circular probability features."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wsinsight.factors import FEATURES
from wsinsight.factors import factor_summary
from wsinsight.factors import prepare_data
from wsinsight.factors import run_analysis
from wsinsight.factors import summarize_cells


def _cells(path, offset=0):
    rng = np.random.default_rng(offset)
    pd.DataFrame(
        {
            "width": rng.uniform(5, 15, 60) + offset / 20,
            "height": rng.uniform(8, 20, 60),
            "classification": ["a"] * 30 + ["b"] * 30,
            "prob_a": [1.0] * 30 + [0.0] * 30,
        }
    ).to_csv(path, index=False)


def _table(tmp_path):
    frames = []
    for i in range(30):
        path = tmp_path / f"slide{i:02d}.csv"
        _cells(path, i)
        frames.append(summarize_cells(path))
    return pd.concat(frames, ignore_index=True)


def test_summaries_exclude_probabilities_and_reject_invalid_sizes(tmp_path):
    path = tmp_path / "cells.csv"
    _cells(path)
    result = summarize_cells(path)
    assert result["cell_type"].tolist() == ["a", "b"]
    assert result["n_cells"].tolist() == [30, 30]
    assert result.columns.tolist() == ["slide", "cell_type", "n_cells", *FEATURES]
    cells = pd.read_csv(path)
    assert result.loc[0, "box_area_median"] == pytest.approx(
        np.median((cells.width * cells.height)[:30])
    )
    cells.loc[0, "width"] = -1
    cells.to_csv(path, index=False)
    with pytest.raises(ValueError, match="finite and positive"):
        summarize_cells(path)


def test_preprocessing_is_train_only_and_slides_never_cross_splits(tmp_path):
    table = _table(tmp_path)
    x, train, test, scaler = prepare_data(table)
    assert set(table.iloc[train].slide).isdisjoint(table.iloc[test].slide)
    np.testing.assert_allclose(x[train].mean(axis=0), 0, atol=1e-6)
    changed = table.copy()
    changed.loc[test, list(FEATURES)] *= 100
    x2, train2, test2, scaler2 = prepare_data(changed)
    np.testing.assert_array_equal(train, train2)
    np.testing.assert_array_equal(test, test2)
    np.testing.assert_allclose(scaler.mean_, scaler2.mean_)
    np.testing.assert_allclose(x[train], x2[train])
    with pytest.raises(ValueError, match="five held-out"):
        prepare_data(table.drop(table.index[test][table.iloc[test].cell_type == "b"]))


def test_counts_exclude_closed_gates_and_partial_exclusivity():
    model = SimpleNamespace(
        active_components_=np.array([True, True, True, False]),
        gate_open_probability_=np.array([0.9, 0.9, 0.9, 0.01]),
    )
    report = SimpleNamespace(
        summary=lambda: [
            {"factor": i, "category": category, "strict_exclusive_evidence": strict}
            for i, (category, strict) in enumerate(
                [
                    ("common", False),
                    ("class_enriched", True),
                    ("partially_shared", True),
                    ("class_enriched", True),
                ]
            )
        ],
        exclusive_upper_bound=np.array([np.nan, 0.02, 0.03, 0.01]),
    )
    _, counts = factor_summary(model, report)
    assert counts == {
        "common": 1,
        "partially_shared": 1,
        "class_enriched": 1,
        "uncertain": 0,
        "inactive": 0,
        "strict_single_class_exclusive": 1,
        "gate_active": 3,
        "gate_closed": 1,
    }


def test_unknown_factor_category_is_rejected():
    model = SimpleNamespace(active_components_=np.array([True]))
    report = SimpleNamespace(summary=lambda: [{"category": "unexpected"}])
    with pytest.raises(ValueError, match="Unknown MCXAE factor categories"):
        factor_summary(model, report)


def test_end_to_end_auto_capacity_outputs_and_reload(tmp_path):
    mcxae = pytest.importorskip("mcxae")
    pytest.importorskip("matplotlib")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _table(input_dir)
    output = tmp_path / "output"
    summary = run_analysis(input_dir, output, epochs=5, max_components=8)
    assert summary["model_parameters"]["n_components"] == "auto"
    assert summary["counts"]["gate_active"] + summary["counts"]["gate_closed"] == 8
    assert (
        sum(
            summary["counts"][category]
            for category in (
                "common",
                "partially_shared",
                "class_enriched",
                "uncertain",
                "inactive",
            )
        )
        == summary["counts"]["gate_active"]
    )
    assert np.isfinite(summary["heldout_reconstruction_r2"])
    assert json.loads((output / "summary.json").read_text())["n_slides"] == 30
    for filename in (
        "class_factor_heatmap.png",
        "feature_loadings_heatmap.png",
        "sample_factor_heatmap.png",
        "heldout_evidence.npz",
    ):
        assert (output / filename).stat().st_size > 100
    table = pd.read_csv(output / "input_features.csv")
    x, _, _, _ = prepare_data(table)
    restored = mcxae.MCXAE.load(str(output / "model"))
    scores = pd.read_csv(output / "factor_scores.csv").iloc[:, 3:].to_numpy()
    np.testing.assert_allclose(restored.transform(x), scores, atol=1e-6)
    with pytest.raises(ValueError, match="not empty"):
        run_analysis(input_dir, output)
