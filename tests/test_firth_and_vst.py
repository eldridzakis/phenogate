"""Statistical regression tests for Firth damping, VST calibration, and needle recall."""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr

from phenogate import VSTClusterSelector
from phenogate.permutation import (
    compute_firth_rig_permutations,
    compute_null_envelope_for_subset,
    generate_permuted_targets,
)
from phenogate.scoring import (
    compute_abs_pearson,
    compute_abs_spearman,
    compute_r2,
    compute_sqrt_firth_rig,
    compute_sqrt_mle_rig,
)


def test_firth_jeffreys_prior_damps_separated_rare_binary() -> None:
    """Firth Jeffreys-prior damping prevents separation spikes on rare binary flags (p=0.01)."""
    rng = np.random.default_rng(99)
    n = 1000
    y = (rng.random(n) < 0.25).astype(np.float64)

    # Rare binary column (p = 0.01) with complete separation (all 10 ones have y = 0)
    x_rare_sep = np.zeros(n, dtype=np.float64)
    zero_idx = np.flatnonzero(y == 0.0)[:10]
    x_rare_sep[zero_idx] = 1.0

    # Regular continuous predictor + constant column
    x_reg = 0.6 * (y - y.mean()) + rng.standard_normal(n)
    x_const = np.ones(n, dtype=np.float64)

    X = np.column_stack([x_rare_sep, x_reg, x_const])
    s_firth = compute_sqrt_firth_rig(X, y)
    s_mle = compute_sqrt_mle_rig(X, y)

    assert np.all(np.isfinite(s_firth))
    assert np.all((s_firth >= 0.0) & (s_firth <= 1.0))
    assert s_firth[2] == 0.0
    # Strict damping on completely separated rare binary indicator
    assert s_firth[0] < s_mle[0] * 0.90
    # Close agreement on regular continuous predictor
    assert abs(s_firth[1] - s_mle[1]) < 0.005

    # Hybrid permutations match exact permutations tightly
    Y_perm = generate_permuted_targets(y, n_permutations=25, rng=np.random.default_rng(5))
    P_hyb = compute_firth_rig_permutations(X, Y_perm, method="hybrid")
    P_ext = compute_firth_rig_permutations(X, Y_perm, method="exact")
    assert np.all(np.isfinite(P_hyb))
    assert np.max(np.abs(P_hyb[0] - P_ext[0])) < 1e-12
    assert np.max(np.abs(P_hyb[1] - P_ext[1])) < 5e-4


def test_continuous_metrics_match_scipy_exact() -> None:
    """Vectorized Pearson, Spearman, and R^2 match SciPy on 1D and 2D targets."""
    rng = np.random.default_rng(17)
    n, p, B = 200, 5, 10
    X = rng.standard_normal((n, p))
    X[:, 2] = np.round(X[:, 2], 1)  # ties
    X[:, 4] = 7.0  # constant
    y = 0.4 * X[:, 0] + rng.standard_normal(n)
    Y_perm = generate_permuted_targets(y, B, rng=np.random.default_rng(18))

    r_p = compute_abs_pearson(X, y)
    r_s = compute_abs_spearman(X, y)
    r2 = compute_r2(X, y)
    assert np.allclose(r2, r_p * r_p)
    assert r_p[4] == 0.0 and r_s[4] == 0.0
    for j in range(4):
        assert abs(r_p[j] - abs(pearsonr(X[:, j], y).statistic)) < 1e-12
        assert abs(r_s[j] - abs(spearmanr(X[:, j], y).statistic)) < 1e-12

    Rs_2d = compute_abs_spearman(X, Y_perm)
    assert Rs_2d.shape == (p, B)
    for b in range(3):
        assert abs(Rs_2d[0, b] - abs(spearmanr(X[:, 0], Y_perm[:, b]).statistic)) < 1e-12


def test_homogeneous_gaussian_clone_blocks_calibration_vs_quadratic() -> None:
    """Homogeneous Gaussian clone blocks flag at rate <= 0.12 under VST vs severe quadratic over-flagging."""
    n_trials = 100
    n = 800
    m = 8
    rho = 0.80
    sqrt_rho = np.sqrt(rho)
    sqrt_1m_rho = np.sqrt(1.0 - rho)

    vst_reg_flags = 0
    quad_reg_flags = 0
    vst_bin_flags = 0
    quad_bin_flags = 0

    for seed in range(n_trials):
        rng = np.random.default_rng(2000 + seed)
        latent = rng.standard_normal(n)
        X_block = (
            sqrt_rho * latent[:, None]
            + sqrt_1m_rho * rng.standard_normal((n, m))
        )
        # Shared signal across all clones (exposes quadratic variance inflation)
        y_reg = 0.8 * latent + rng.standard_normal(n)
        y_bin = (rng.random(n) < expit(0.8 * latent)).astype(np.float64)

        dec_vst_reg = compute_null_envelope_for_subset(
            X_block, y_reg, metric="abs_spearman", n_permutations=150, quantile=0.95, random_state=seed
        )
        dec_quad_reg = compute_null_envelope_for_subset(
            X_block, y_reg, metric="r2", n_permutations=150, quantile=0.95, random_state=seed
        )
        vst_reg_flags += int(dec_vst_reg.flagged)
        quad_reg_flags += int(dec_quad_reg.flagged)

        dec_vst_bin = compute_null_envelope_for_subset(
            X_block,
            y_bin,
            metric="rank_sqrt_firth_rig",
            n_permutations=150,
            quantile=0.95,
            random_state=seed,
        )
        dec_quad_bin = compute_null_envelope_for_subset(
            X_block,
            y_bin,
            metric="firth_rig",
            n_permutations=150,
            quantile=0.95,
            random_state=seed,
        )
        vst_bin_flags += int(dec_vst_bin.flagged)
        quad_bin_flags += int(dec_quad_bin.flagged)

    reg_rate = vst_reg_flags / float(n_trials)
    bin_rate = vst_bin_flags / float(n_trials)
    quad_reg_rate = quad_reg_flags / float(n_trials)
    quad_bin_rate = quad_bin_flags / float(n_trials)

    assert reg_rate <= 0.12, f"Expected regression VST false-flag rate <= 0.12, got {reg_rate:.3f}"
    assert bin_rate <= 0.12, f"Expected binary VST false-flag rate <= 0.12, got {bin_rate:.3f}"
    # Quadratic metrics suffer severe signal-dependent variance inflation
    assert quad_reg_rate > 0.70, f"Expected R^2 over-flagging > 0.70, got {quad_reg_rate:.3f}"
    assert quad_bin_rate > 0.70, f"Expected raw Firth RIG over-flagging > 0.70, got {quad_bin_rate:.3f}"


def test_threshold_needle_flagged_and_preserved_unshrunk() -> None:
    """Injected needle I(X_anchor > q85 & X_context > q50) is flagged and emitted unshrunk."""
    rng = np.random.default_rng(2026)
    n = 1500
    x_anchor = rng.standard_normal(n)
    # Correlated context variable so needle has realistic ~0.48-0.55 rank correlation with host peers
    x_context = 0.50 * x_anchor + np.sqrt(1.0 - 0.50**2) * rng.standard_normal(n)

    # Host cluster correlated with x_anchor (m = 6 peers)
    host_peers = [
        np.sqrt(0.88) * x_anchor + np.sqrt(0.12) * rng.standard_normal(n)
        for _ in range(6)
    ]
    # Separate homogeneous background block independent of x_anchor (m = 4 peers)
    z_bg = rng.standard_normal(n)
    bg_peers = [
        np.sqrt(0.85) * z_bg + np.sqrt(0.15) * rng.standard_normal(n)
        for _ in range(4)
    ]

    # Threshold interaction needle N = I(X_anchor > q85 & X_context > q50)
    q85 = float(np.quantile(x_anchor, 0.85))
    q50 = float(np.quantile(x_context, 0.50))
    needle = ((x_anchor > q85) & (x_context > q50)).astype(np.float64)
    rho_anchor = abs(float(spearmanr(needle, x_anchor).statistic))
    assert rho_anchor > 0.45

    X = np.column_stack(host_peers + [needle] + bg_peers)
    needle_col_idx = 6

    # 1. Regression target with strong needle boost
    y_reg = (
        0.15 * x_anchor
        + 0.25 * z_bg
        + 2.2 * needle
        + 0.8 * rng.standard_normal(n)
    )
    sel_reg = VSTClusterSelector(
        task="regression",
        alpha=0.05,
        n_permutations=150,
        consensus_subsamples=30,
        base_distance_threshold=0.55,
        consensus_threshold=0.80,
        emit_residual_centroid=True,
        random_state=42,
    )
    X_reg_out = sel_reg.fit_transform(X, y_reg)

    # Locate the cluster containing the needle
    needle_clusters = [
        c for c, members in enumerate(sel_reg.clusters_) if needle_col_idx in members
    ]
    assert len(needle_clusters) == 1
    nc = needle_clusters[0]
    report_nc = sel_reg.cluster_report_[nc]
    assert report_nc["size"] >= 2, "Needle should co-cluster with host peers"
    assert report_nc["is_flagged"], "Host cluster containing needle must be flagged"
    assert report_nc["top_feature"] == f"x{needle_col_idx}"

    # Verify needle is emitted unshrunk (exact standardized match)
    out_names = list(sel_reg.get_feature_names_out())
    needle_out_cols = [
        idx for idx, nm in enumerate(out_names) if nm.endswith(f"_outlier__x{needle_col_idx}")
    ]
    assert len(needle_out_cols) == 1
    needle_std = (needle - np.mean(needle)) / np.std(needle)
    assert np.allclose(X_reg_out[:, needle_out_cols[0]], needle_std, atol=1e-12)

    # Verify residual centroid is also emitted for that cluster
    resid_cols = [
        idx
        for idx, (kind, cid, _) in enumerate(sel_reg.output_specs_)
        if kind == "residual_centroid" and cid == nc
    ]
    assert len(resid_cols) == 1

    # 2. Binary target with strong needle log-odds boost
    logits = -0.8 + 0.15 * x_anchor + 0.3 * z_bg + 3.0 * needle
    y_bin = (rng.random(n) < expit(logits)).astype(np.float64)
    sel_bin = VSTClusterSelector(
        task="binary",
        alpha=0.05,
        n_permutations=150,
        consensus_subsamples=30,
        base_distance_threshold=0.55,
        consensus_threshold=0.80,
        emit_residual_centroid=True,
        random_state=42,
    )
    X_bin_out = sel_bin.fit_transform(X, y_bin)
    nc_bin = [
        c for c, members in enumerate(sel_bin.clusters_) if needle_col_idx in members
    ][0]
    rep_bin = sel_bin.cluster_report_[nc_bin]
    assert rep_bin["size"] >= 2
    assert rep_bin["is_flagged"]
    assert rep_bin["top_feature"] == f"x{needle_col_idx}"

    bin_names = list(sel_bin.get_feature_names_out())
    bin_needle_col = [
        idx for idx, nm in enumerate(bin_names) if nm.endswith(f"_outlier__x{needle_col_idx}")
    ][0]
    assert np.allclose(X_bin_out[:, bin_needle_col], needle_std, atol=1e-12)
