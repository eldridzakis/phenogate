"""Scikit-learn API compatibility, Pipeline, GridSearchCV, and pandas output tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted

from phenogate import VSTClusterSelector, __version__


def test_version_exposed() -> None:
    """Package exposes expected semantic version string."""
    assert __version__ == "0.1.0"


def test_check_estimator_full_compliance() -> None:
    """VSTClusterSelector passes the full scikit-learn check_estimator suite."""
    est = VSTClusterSelector(n_permutations=20, consensus_subsamples=10)
    results = check_estimator(est, on_skip=None)
    failed = [r for r in results if r["status"] == "failed"]
    assert not failed, f"Failed estimator checks: {failed}"


def test_check_estimator_without_residual_centroid() -> None:
    """VSTClusterSelector(emit_residual_centroid=False) also passes check_estimator."""
    est = VSTClusterSelector(
        n_permutations=20,
        consensus_subsamples=10,
        emit_residual_centroid=False,
    )
    results = check_estimator(est, on_skip=None)
    failed = [r for r in results if r["status"] == "failed"]
    assert not failed, f"Failed estimator checks: {failed}"


def test_edge_cases_small_n_p1_constants_and_dtypes() -> None:
    """Handles small n, p=1, zero-variance columns, integer/float dtypes, and unfitted checks."""
    sel_unfit = VSTClusterSelector(n_permutations=15, consensus_subsamples=5, random_state=0)
    with pytest.raises(NotFittedError):
        check_is_fitted(sel_unfit)
    with pytest.raises(NotFittedError):
        sel_unfit.transform(np.zeros((4, 2)))
    with pytest.raises(NotFittedError):
        sel_unfit.get_feature_names_out()
    with pytest.raises(NotFittedError):
        sel_unfit.summary_frame()

    # Very small n=2 and p=1
    X_tiny = np.array([[1.0], [2.0]], dtype=np.float32)
    y_tiny = np.array([0, 1], dtype=np.int32)
    sel_tiny = VSTClusterSelector(n_permutations=10, consensus_subsamples=5, random_state=0)
    out_tiny = sel_tiny.fit_transform(X_tiny, y_tiny)
    assert sel_tiny.task_ == "binary"
    assert out_tiny.shape == (2, 1)
    assert sel_tiny.k_eff_ == 1
    assert np.all(np.isfinite(out_tiny))
    assert list(sel_tiny.get_feature_names_out()) == ["c00_centroid"]

    # Constant columns and integer input dtype
    rng = np.random.default_rng(11)
    X_int = np.column_stack(
        [
            rng.integers(0, 10, size=60),
            np.full(60, 7, dtype=np.int64),
            np.zeros(60, dtype=np.int64),
        ]
    )
    y_reg = X_int[:, 0].astype(np.float64) * 0.5 + rng.standard_normal(60)
    sel_const = VSTClusterSelector(n_permutations=20, consensus_subsamples=10, random_state=1)
    X_out = sel_const.fit_transform(X_int, y_reg)
    assert sel_const.task_ == "regression"
    assert X_out.shape == (60, sel_const.k_eff_)
    assert np.all(np.isfinite(X_out))
    assert sel_const.feature_stds_[1] == 0.0
    assert sel_const.feature_stds_[2] == 0.0


def test_pipeline_cross_val_score_and_zero_leakage() -> None:
    """Leak-free Pipeline works with RidgeCV and LogisticRegression inside cross_val_score."""
    rng = np.random.default_rng(42)
    n = 240
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    needle = ((z2 > np.quantile(z2, 0.85)) & (z1 > np.quantile(z1, 0.50))).astype(float)
    X = np.column_stack(
        [
            z1 + 0.15 * rng.standard_normal(n),
            z1 + 0.15 * rng.standard_normal(n),
            -z1 + 0.15 * rng.standard_normal(n),
            z2 + 0.15 * rng.standard_normal(n),
            z2 + 0.15 * rng.standard_normal(n),
            needle,
        ]
    )
    y_reg = 0.8 * z1 + 0.3 * z2 + 2.0 * needle + 0.4 * rng.standard_normal(n)
    y_bin = (y_reg > np.median(y_reg)).astype(int)

    reg_pipe = Pipeline(
        [
            (
                "gate",
                VSTClusterSelector(
                    n_permutations=40, consensus_subsamples=15, random_state=7
                ),
            ),
            ("model", RidgeCV()),
        ]
    )
    reg_scores = cross_val_score(reg_pipe, X, y_reg, cv=3, scoring="r2")
    assert reg_scores.shape == (3,)
    assert np.all(np.isfinite(reg_scores))
    assert float(np.mean(reg_scores)) > 0.5

    clf_pipe = Pipeline(
        [
            (
                "gate",
                VSTClusterSelector(
                    n_permutations=40, consensus_subsamples=15, random_state=7
                ),
            ),
            ("model", LogisticRegression(max_iter=500)),
        ]
    )
    clf_scores = cross_val_score(clf_pipe, X, y_bin, cv=3, scoring="roc_auc")
    assert clf_scores.shape == (3,)
    assert np.all(np.isfinite(clf_scores))
    assert float(np.mean(clf_scores)) > 0.8

    # Zero leakage: transforming X_train does not depend on X_test scaling
    sel = VSTClusterSelector(n_permutations=30, consensus_subsamples=15, random_state=0)
    X_tr, X_te = X[:160], X[160:]
    sel.fit(X_tr, y_reg[:160])
    out_te_1 = sel.transform(X_te)
    out_tr_before = sel.transform(X_tr)
    _ = sel.transform(X_te * 1000.0 + 500.0)
    out_tr_after = sel.transform(X_tr)
    assert np.array_equal(out_tr_before, out_tr_after)
    assert out_te_1.shape == (80, sel.k_eff_)


def test_gridsearchcv_integration() -> None:
    """VSTClusterSelector tunes cleanly inside Pipeline + GridSearchCV."""
    rng = np.random.default_rng(101)
    n = 180
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    X = np.column_stack(
        [
            z1 + 0.2 * rng.standard_normal(n),
            z1 + 0.2 * rng.standard_normal(n),
            z2 + 0.2 * rng.standard_normal(n),
            z2 + 0.2 * rng.standard_normal(n),
            rng.standard_normal(n),
        ]
    )
    y = 1.2 * z1 - 0.8 * z2 + 0.5 * rng.standard_normal(n)

    pipe = Pipeline(
        [
            (
                "gate",
                VSTClusterSelector(
                    n_permutations=25, consensus_subsamples=10, random_state=0
                ),
            ),
            ("model", RidgeCV()),
        ]
    )
    grid = GridSearchCV(
        pipe,
        param_grid={
            "gate__alpha": [0.05, 0.10],
            "gate__emit_residual_centroid": [True, False],
        },
        cv=3,
        scoring="r2",
    )
    grid.fit(X, y)
    assert np.isfinite(grid.best_score_)
    preds = grid.predict(X[:10])
    assert preds.shape == (10,)
    assert np.all(np.isfinite(preds))


def test_pandas_output_feature_names_and_summary_frame() -> None:
    """set_output(transform='pandas') emits exact descriptive names and summary_frame schema."""
    rng = np.random.default_rng(55)
    n = 600
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    z_ctx = 0.55 * z2 + np.sqrt(1.0 - 0.55**2) * rng.standard_normal(n)
    needle = ((z2 > np.quantile(z2, 0.85)) & (z_ctx > np.quantile(z_ctx, 0.50))).astype(
        float
    )

    df = pd.DataFrame(
        {
            "a0": z1 + 0.15 * rng.standard_normal(n),
            "a1": z1 + 0.15 * rng.standard_normal(n),
            "a2": -z1 + 0.15 * rng.standard_normal(n),
            "b0": z2 + 0.15 * rng.standard_normal(n),
            "b1": z2 + 0.15 * rng.standard_normal(n),
            "b2": z2 + 0.15 * rng.standard_normal(n),
            "b_needle": needle,
        }
    )
    # Give b_needle a strong extra target signal so its host cluster is flagged
    y = 0.2 * z1 + 0.1 * z2 + 2.5 * needle + 0.6 * rng.standard_normal(n)

    sel = VSTClusterSelector(
        n_permutations=80,
        consensus_subsamples=25,
        emit_residual_centroid=True,
        random_state=12,
    ).set_output(transform="pandas")

    X_out_df = sel.fit_transform(df, y)
    assert isinstance(X_out_df, pd.DataFrame)
    expected_names = list(sel.get_feature_names_out())
    assert list(X_out_df.columns) == expected_names
    assert X_out_df.shape == (n, sel.k_eff_)

    # Check naming conventions for centroids, outliers, and residual centroids
    n_flagged = sum(r["is_flagged"] for r in sel.cluster_report_)
    assert n_flagged >= 1
    assert sel.k_eff_ == len(sel.clusters_) + n_flagged
    assert any("_outlier__b_needle" in c for c in expected_names)
    assert any(c.endswith("_resid_centroid") for c in expected_names)
    assert any(c.endswith("_centroid") for c in expected_names)

    # Check summary_frame schema
    summary = sel.summary_frame()
    assert isinstance(summary, pd.DataFrame)
    expected_cols = {
        "cluster_id",
        "size",
        "medoid_feature",
        "top_feature",
        "mean_abs_rho_s",
        "obs_spread",
        "null_threshold",
        "is_flagged",
        "top_score",
        "mean_score",
    }
    assert set(summary.columns) == expected_cols
    assert len(summary) == len(sel.clusters_)

    # Verify Pipeline preserves pandas output end-to-end before model
    pipe = Pipeline(
        [
            (
                "gate",
                VSTClusterSelector(
                    n_permutations=40, consensus_subsamples=15, random_state=12
                ),
            ),
            ("model", RidgeCV()),
        ]
    ).set_output(transform="pandas")
    pipe.fit(df, y)
    gated_in_pipe = pipe[:-1].transform(df)
    assert isinstance(gated_in_pipe, pd.DataFrame)
    assert list(gated_in_pipe.columns) == list(
        pipe.named_steps["gate"].get_feature_names_out()
    )

    # emit_residual_centroid=False emits k_eff_ == K_clusters
    sel_no_resid = VSTClusterSelector(
        n_permutations=80,
        consensus_subsamples=25,
        emit_residual_centroid=False,
        random_state=12,
    ).set_output(transform="pandas")
    X_no_resid = sel_no_resid.fit_transform(df, y)
    assert sel_no_resid.k_eff_ == len(sel_no_resid.clusters_)
    assert X_no_resid.shape == (n, len(sel_no_resid.clusters_))
    assert not any(c.endswith("_resid_centroid") for c in X_no_resid.columns)


def test_invalid_hyperparameters_raise_in_fit() -> None:
    """Invalid parameters are not rejected in __init__ but raise ValueError in fit."""
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.arange(10, dtype=float)

    bad_configs = [
        {"task": "multiclass"},
        {"alpha": -0.1},
        {"alpha": 1.5},
        {"n_permutations": 0},
        {"consensus_subsamples": 0},
        {"subsample_frac": 0.0},
        {"base_distance_threshold": 1.5},
        {"consensus_threshold": -0.2},
        {"emit_residual_centroid": "yes"},
    ]
    for cfg in bad_configs:
        est = VSTClusterSelector(**cfg)
        with pytest.raises(ValueError):
            est.fit(X, y)

    # task='binary' rejects >2 classes
    est_bin = VSTClusterSelector(task="binary", n_permutations=10, consensus_subsamples=5)
    with pytest.raises(ValueError, match="at most 2"):
        est_bin.fit(X, np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0]))
