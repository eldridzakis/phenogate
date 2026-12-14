"""Unit tests for phenogate.clustering (Rank-LW recovery, constants, NaNs, sign alignment)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from phenogate import VSTClusterSelector
from phenogate.clustering import (
    _ledoit_wolf_cov_fast,
    compute_rank_lw_correlation,
    fit_rank_lw_consensus_clustering,
    rank_normal_transform,
)


def test_fast_ledoit_wolf_matches_sklearn_exact() -> None:
    """Fast O(n*p^2 + n*p) Ledoit-Wolf covariance matches sklearn to machine precision."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((150, 25))
    Xc = X - np.mean(X, axis=0, keepdims=True)

    cov_fast, shrink_fast = _ledoit_wolf_cov_fast(Xc, overwrite_x=False)
    lw = LedoitWolf(store_precision=False, assume_centered=True).fit(Xc)

    assert shrink_fast == pytest.approx(float(lw.shrinkage_), abs=1e-12)
    assert np.allclose(cov_fast, lw.covariance_, atol=1e-12)


def test_rank_normal_and_lw_correlation_with_constant_columns() -> None:
    """Rank-LW correlation is monotone-invariant, symmetric, bounded, and safe on constants."""
    rng = np.random.default_rng(13)
    n = 400
    z = rng.standard_normal(n)
    X = np.column_stack(
        [
            np.exp(z),  # heavy-tailed positive monotone
            -2.0 * z + 0.1 * rng.standard_normal(n),  # negatively correlated
            np.full(n, 3.14),  # constant column
            rng.standard_t(df=3, size=n),  # independent heavy-tailed
        ]
    )

    Z = rank_normal_transform(X)
    assert Z.shape == X.shape
    assert np.all(np.isfinite(Z))
    assert np.allclose(Z[:, 2], 0.0)

    R = compute_rank_lw_correlation(X)
    assert R.shape == (4, 4)
    assert np.all(np.isfinite(R))
    assert np.allclose(R, R.T, atol=1e-12)
    assert np.allclose(np.diag(R), 1.0, atol=1e-12)
    assert float(R.min()) >= -1.0 and float(R.max()) <= 1.0
    assert R[0, 1] < -0.90
    assert np.allclose(R[2, [0, 1, 3]], 0.0, atol=1e-12)


def test_nan_handling_in_clustering_and_selector() -> None:
    """Partial NaNs and all-NaN columns are handled safely without NaN/Inf outputs."""
    rng = np.random.default_rng(29)
    n = 400
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    X = np.column_stack(
        [
            z1 + 0.15 * rng.standard_normal(n),
            np.exp(z1 + 0.15 * rng.standard_normal(n)),
            -(z1 + 0.15 * rng.standard_normal(n)),
            z2 + 0.15 * rng.standard_normal(n),
            z2 + 0.15 * rng.standard_normal(n),
            np.full(n, np.nan),  # all-NaN column
            np.concatenate([[42.0], np.full(n - 1, np.nan)]),  # single non-NaN value
        ]
    )
    # Inject ~5% random NaNs across valid columns
    X[:, :5][rng.random((n, 5)) < 0.05] = np.nan

    Z = rank_normal_transform(X)
    assert np.all(np.isfinite(Z))
    assert np.allclose(Z[:, 5], 0.0)
    assert np.allclose(Z[:, 6], 0.0)

    R = compute_rank_lw_correlation(X)
    assert np.all(np.isfinite(R))
    assert R[0, 1] > 0.75
    assert R[0, 2] < -0.75
    assert np.allclose(R[5, [0, 1, 2, 3, 4, 6]], 0.0)

    res = fit_rank_lw_consensus_clustering(
        X, n_subsamples=25, base_distance_threshold=0.55, random_state=0
    )
    assert res.labels[0] == res.labels[1] == res.labels[2]
    assert res.labels[3] == res.labels[4]
    assert res.labels[0] != res.labels[3]
    # All-NaN and single-value columns become singletons
    assert res.cluster_sizes[int(res.labels[5])] == 1
    assert res.cluster_sizes[int(res.labels[6])] == 1

    # End-to-end VSTClusterSelector handles NaNs in both train and test
    y = 0.7 * z1 - 0.5 * z2 + 0.3 * rng.standard_normal(n)
    sel = VSTClusterSelector(n_permutations=30, consensus_subsamples=15, random_state=3)
    X_tr_out = sel.fit_transform(X[:300], y[:300])
    X_te_out = sel.transform(X[300:])
    assert np.all(np.isfinite(X_tr_out))
    assert np.all(np.isfinite(X_te_out))

    # Infinite values must raise ValueError
    X_inf = X.copy()
    X_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        rank_normal_transform(X_inf)


def test_consensus_clustering_recovers_blocks_and_sign_alignment() -> None:
    """Consensus clustering recovers monotone-transformed blocks and aligns opposite signs."""
    rng = np.random.default_rng(123)
    n = 600
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    X = np.column_stack(
        [
            z1 + 0.2 * rng.standard_normal(n),
            np.exp(z1 + 0.2 * rng.standard_normal(n)),
            -(z1 + 0.2 * rng.standard_normal(n)),
            z2 + 0.2 * rng.standard_normal(n),
            (z2 + 0.2 * rng.standard_normal(n)) ** 3,
            rng.standard_normal(n),
        ]
    )
    res = fit_rank_lw_consensus_clustering(
        X,
        n_subsamples=30,
        subsample_frac=0.80,
        base_distance_threshold=0.55,
        consensus_threshold=0.80,
        random_state=42,
    )
    assert res.n_clusters == 3
    assert res.labels[0] == res.labels[1] == res.labels[2]
    assert res.labels[3] == res.labels[4]
    assert len({res.labels[0], res.labels[3], res.labels[5]}) == 3

    # Feature 2 is negatively correlated with features 0 and 1
    c0 = int(res.labels[0])
    members_c0 = np.flatnonzero(res.labels == c0)
    pos0 = int(np.where(members_c0 == 0)[0][0])
    pos1 = int(np.where(members_c0 == 1)[0][0])
    pos2 = int(np.where(members_c0 == 2)[0][0])
    assert res.sign_alignments[c0][pos0] == res.sign_alignments[c0][pos1]
    assert res.sign_alignments[c0][pos2] == -res.sign_alignments[c0][pos0]

    # Verify VSTClusterSelector centroid does NOT cancel out sign-flipped feature 2
    y = 0.5 * z1 + 0.5 * z2 + rng.standard_normal(n)
    sel = VSTClusterSelector(
        n_permutations=40, consensus_subsamples=25, alpha=0.05, random_state=42
    )
    X_out = sel.fit_transform(X, y)
    # Find cluster containing feature 0
    for col_idx, (kind, cid, members) in enumerate(sel.output_specs_):
        if 0 in members and kind == "centroid":
            corr_with_z1 = abs(float(np.corrcoef(X_out[:, col_idx], z1)[0, 1]))
            assert corr_with_z1 > 0.90
            break


def test_single_feature_and_all_constant_clustering() -> None:
    """Edge cases: p=1 and all-constant feature matrices."""
    X_p1 = np.arange(20, dtype=np.float64)[:, None]
    res1 = fit_rank_lw_consensus_clustering(X_p1, n_subsamples=10, random_state=0)
    assert res1.n_clusters == 1
    assert np.array_equal(res1.labels, np.array([0], dtype=np.int64))
    assert res1.medoids == {0: 0}
    assert np.allclose(res1.sign_alignments[0], [1.0])

    X_const = np.ones((30, 4), dtype=np.float64)
    res_c = fit_rank_lw_consensus_clustering(X_const, n_subsamples=10, random_state=0)
    assert res_c.n_clusters == 4
    assert np.all(np.isfinite(res_c.R_lw))
