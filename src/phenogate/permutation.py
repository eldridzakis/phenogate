"""Hybrid Rao-score / exact Firth Y-permutation null-envelope generator.

Implements vectorized Y-permutation null envelopes for quantifying intracluster
winner's-curse spread ``max(S_C) - mean(S_C)`` under feature-target independence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from phenogate.clustering import (
    _as_rng,
    _standardize_columns_unit_var,
    rank_normal_transform,
)
from phenogate.scoring import (
    _binary_entropy,
    _detect_binary_columns,
    _fit_binary_firth_rig_closed_form,
    _fit_continuous_firth_rig_permutations_threaded,
    _fit_univariate_mle_rig_std,
    compute_abs_pearson,
    compute_firth_rig,
    compute_mle_rig,
    compute_sqrt_firth_rig,
    compute_sqrt_mle_rig,
)

SUPPORTED_METRICS: tuple[str, ...] = (
    "rank_sqrt_firth_rig",
    "rank_firth_rig",
    "sqrt_firth_rig",
    "firth_rig",
    "sqrt_mle_rig",
    "mle_rig",
    "abs_spearman",
    "abs_pearson",
    "r2",
)


@dataclass
class ClusterGateDecision:
    """Null-envelope spread statistics and gating decision for one cluster."""

    cluster_id: int
    cluster_size: int
    member_indices: np.ndarray
    top_idx: int
    top_score: float
    mean_score: float
    obs_spread: float
    null_threshold: float
    delta_mean: float
    delta_std: float
    flagged: bool
    perm_mean_score: float
    perm_max_score_mean: float


@dataclass
class NullEnvelopeResult:
    """Full cluster-wise Y-permutation null envelope and gating result."""

    metric: str
    observed_scores: np.ndarray
    cluster_stats: dict[int, ClusterGateDecision]


def generate_permuted_targets(
    y: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a matrix of independent column-wise random permutations of ``y``."""
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y_arr.shape}.")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}.")
    y_broadcast = np.broadcast_to(y_arr[:, None], (y_arr.shape[0], n_permutations))
    return rng.permuted(y_broadcast, axis=0)


def _firth_rao_score_permutations(
    X_v: np.ndarray,
    Y_arr: np.ndarray,
) -> np.ndarray:
    """Fast 2nd-order Rao-score BLAS matmul approximation for low-leverage columns."""
    n, p_v = X_v.shape
    B = Y_arr.shape[1]
    out = np.zeros((p_v, B), dtype=np.float64)
    if p_v == 0 or B == 0:
        return out

    p0 = np.mean(Y_arr, axis=0)
    H0 = np.asarray(_binary_entropy(p0), dtype=np.float64)
    p_firth = (p0 * float(n) + 1.0) / (float(n) + 2.0)
    denom = (float(n) * float(n)) * p_firth * (1.0 - p_firth) * H0
    y_valid = (p0 > 0.0) & (p0 < 1.0) & (denom > 0.0)
    if not np.any(y_valid):
        return out

    S = X_v.T @ (Y_arr[:, y_valid] - p0[None, y_valid])
    skew = np.mean(X_v * X_v * X_v, axis=0)
    S = S + skew[:, None] * (0.5 - p_firth[None, y_valid])

    rig_valid = 0.5 * (S * S) / denom[None, y_valid]
    out[:, y_valid] = np.clip(rig_valid, 0.0, 1.0)
    return out


def compute_firth_rig_permutations(
    X: np.ndarray,
    Y_perm: np.ndarray,
    method: str = "hybrid",
    leverage_threshold: float = 15.0,
    max_iter: int = 12,
    tol: float = 1e-6,
) -> np.ndarray:
    """Compute Firth-penalized RIG across ``B`` binary target permutations.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n, p)``.
    Y_perm : np.ndarray
        Binary target matrix of shape ``(n, B)``.
    method : {"hybrid", "exact", "score"}, default="hybrid"
        - ``"hybrid"``: Exact closed-form Firth RIG for all binary columns,
          exact vectorized Firth IRLS for high-leverage continuous columns
          (``max_i x_std_i^2 > leverage_threshold``), and fast 2nd-order
          Rao-score BLAS matmul for regular low-leverage continuous columns.
        - ``"exact"``: Exact Firth RIG for every valid column and permutation.
        - ``"score"``: 2nd-order Rao-score BLAS matmul for all valid columns.
    leverage_threshold : float, default=15.0
        Maximum squared standardized value threshold routing continuous columns
        to exact Firth IRLS in ``"hybrid"`` mode.
    max_iter : int, default=12
        Maximum Firth IRLS iterations for exact continuous columns.
    tol : float, default=1e-6
        Convergence tolerance for exact continuous columns.

    Returns
    -------
    np.ndarray
        Firth-penalized RIG matrix of shape ``(p, B)`` strictly in ``[0.0, 1.0]``.
    """
    if method not in ("hybrid", "exact", "score"):
        raise ValueError(
            f"Unknown method {method!r}; expected 'hybrid', 'exact', or 'score'."
        )

    X_std, valid = _standardize_columns_unit_var(X)
    Y_arr = np.asarray(Y_perm, dtype=np.float64)
    n, p = X_std.shape

    if Y_arr.ndim != 2 or Y_arr.shape[0] != n:
        raise ValueError(
            f"Expected 2D Y_perm with {n} rows, got shape {Y_arr.shape}."
        )
    B = Y_arr.shape[1]
    out = np.zeros((p, B), dtype=np.float64)
    if B == 0 or not np.any(valid):
        return out

    valid_idx = np.flatnonzero(valid)
    X_v = X_std[:, valid_idx]

    if method == "score":
        out[valid_idx, :] = _firth_rao_score_permutations(X_v, Y_arr)
        return out

    is_bin, is_max, _ = _detect_binary_columns(X_v)
    if np.any(is_bin):
        bin_global = valid_idx[is_bin]
        B_01 = is_max[:, is_bin].astype(np.float64)
        out[bin_global, :] = _fit_binary_firth_rig_closed_form(B_01, Y_arr)

    cont_mask = ~is_bin
    if not np.any(cont_mask):
        return out

    cont_global = valid_idx[cont_mask]
    X_cont = X_v[:, cont_mask]

    if method == "exact":
        out[cont_global, :] = _fit_continuous_firth_rig_permutations_threaded(
            X_cont, Y_arr, max_iter=max_iter, tol=tol
        )
        return out

    max_sq = np.max(X_cont * X_cont, axis=0)
    high_lev = max_sq > leverage_threshold
    low_lev = ~high_lev

    if np.any(low_lev):
        out[cont_global[low_lev], :] = _firth_rao_score_permutations(
            X_cont[:, low_lev], Y_arr
        )
    if np.any(high_lev):
        out[cont_global[high_lev], :] = (
            _fit_continuous_firth_rig_permutations_threaded(
                X_cont[:, high_lev], Y_arr, max_iter=max_iter, tol=tol
            )
        )

    return out


def compute_sqrt_firth_rig_permutations(
    X: np.ndarray,
    Y_perm: np.ndarray,
    method: str = "hybrid",
    **kwargs,
) -> np.ndarray:
    """Compute variance-stabilized ``sqrt(RIG_firth)`` across permutations."""
    return np.sqrt(
        np.maximum(
            0.0,
            compute_firth_rig_permutations(X, Y_perm, method=method, **kwargs),
        )
    )


def compute_mle_rig_permutations(
    X: np.ndarray,
    Y_perm: np.ndarray,
    method: str = "score",
    max_iter: int = 12,
    tol: float = 1e-8,
) -> np.ndarray:
    """Compute unpenalized MLE logistic RIG across ``B`` target permutations."""
    if method not in ("score", "exact"):
        raise ValueError(f"Unknown method {method!r}; expected 'score' or 'exact'.")

    X_std, valid = _standardize_columns_unit_var(X)
    Y_arr = np.asarray(Y_perm, dtype=np.float64)
    n, p = X_std.shape

    if Y_arr.ndim != 2 or Y_arr.shape[0] != n:
        raise ValueError(
            f"Expected 2D Y_perm with {n} rows, got shape {Y_arr.shape}."
        )
    B = Y_arr.shape[1]
    out = np.zeros((p, B), dtype=np.float64)
    if B == 0 or not np.any(valid):
        return out

    if method == "score":
        p0 = np.mean(Y_arr, axis=0)
        H0 = np.asarray(_binary_entropy(p0), dtype=np.float64)
        denom = (float(n) * float(n)) * p0 * (1.0 - p0) * H0
        y_valid = (p0 > 0.0) & (p0 < 1.0) & (denom > 0.0)
        if not np.any(y_valid):
            return out
        S = X_std.T @ (Y_arr[:, y_valid] - p0[None, y_valid])
        rig_valid = 0.5 * (S * S) / denom[None, y_valid]
        out[:, y_valid] = np.clip(rig_valid, 0.0, 1.0)
        return out

    X_v = X_std[:, valid]
    for b_idx in range(B):
        out[valid, b_idx] = _fit_univariate_mle_rig_std(
            X_v, Y_arr[:, b_idx], max_iter=max_iter, tol=tol
        )
    return out


def compute_sqrt_mle_rig_permutations(
    X: np.ndarray,
    Y_perm: np.ndarray,
    method: str = "score",
    **kwargs,
) -> np.ndarray:
    """Compute unpenalized ``sqrt(RIG_mle)`` across target permutations."""
    return np.sqrt(
        np.maximum(
            0.0,
            compute_mle_rig_permutations(X, Y_perm, method=method, **kwargs),
        )
    )


def _score_observed_and_permutations(
    X_train: np.ndarray,
    y_train: np.ndarray,
    metric: str,
    n_permutations: int,
    rng: np.random.Generator,
    firth_perm_method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute observed score vector ``(p,)`` and permutation matrix ``(p, B)``."""
    if metric == "abs_spearman":
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D X_train, got shape {X_arr.shape}.")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"Expected 1D y_train of length {X_arr.shape[0]}, got {y_arr.shape}."
            )
        X_rank = rankdata(X_arr, method="average", axis=0)
        y_rank = rankdata(y_arr, method="average")
        Y_rank_perm = generate_permuted_targets(
            y=y_rank, n_permutations=n_permutations, rng=rng
        )
        s_obs = compute_abs_pearson(X_rank, y_rank)
        S_perm = compute_abs_pearson(X_rank, Y_rank_perm)
        return s_obs, S_perm

    Y_perm = generate_permuted_targets(
        y=y_train, n_permutations=n_permutations, rng=rng
    )

    if metric == "abs_pearson":
        return compute_abs_pearson(X_train, y_train), compute_abs_pearson(
            X_train, Y_perm
        )
    if metric == "r2":
        r_obs = compute_abs_pearson(X_train, y_train)
        R_perm = compute_abs_pearson(X_train, Y_perm)
        return r_obs * r_obs, R_perm * R_perm
    if metric == "firth_rig":
        s_obs = compute_firth_rig(X_train, y_train)
        S_perm = compute_firth_rig_permutations(
            X_train, Y_perm, method=firth_perm_method
        )
        return s_obs, S_perm
    if metric == "sqrt_firth_rig":
        s_obs = compute_sqrt_firth_rig(X_train, y_train)
        S_perm = compute_sqrt_firth_rig_permutations(
            X_train, Y_perm, method=firth_perm_method
        )
        return s_obs, S_perm
    if metric == "rank_firth_rig":
        Z_train = rank_normal_transform(X_train)
        s_obs = compute_firth_rig(Z_train, y_train)
        S_perm = compute_firth_rig_permutations(
            Z_train, Y_perm, method=firth_perm_method
        )
        return s_obs, S_perm
    if metric == "rank_sqrt_firth_rig":
        Z_train = rank_normal_transform(X_train)
        s_obs = compute_sqrt_firth_rig(Z_train, y_train)
        S_perm = compute_sqrt_firth_rig_permutations(
            Z_train, Y_perm, method=firth_perm_method
        )
        return s_obs, S_perm
    if metric == "mle_rig":
        mle_method = "exact" if firth_perm_method == "exact" else "score"
        s_obs = compute_mle_rig(X_train, y_train)
        S_perm = compute_mle_rig_permutations(X_train, Y_perm, method=mle_method)
        return s_obs, S_perm
    if metric == "sqrt_mle_rig":
        mle_method = "exact" if firth_perm_method == "exact" else "score"
        s_obs = compute_sqrt_mle_rig(X_train, y_train)
        S_perm = compute_sqrt_mle_rig_permutations(
            X_train, Y_perm, method=mle_method
        )
        return s_obs, S_perm

    raise ValueError(
        f"Unsupported metric {metric!r}. Expected one of {SUPPORTED_METRICS}."
    )


def compute_cluster_null_envelope(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cluster_ids: np.ndarray,
    metric: str,
    n_permutations: int = 300,
    quantile: float = 0.95,
    random_state: int | np.random.RandomState | np.random.Generator | None = None,
    firth_perm_method: str = "hybrid",
) -> NullEnvelopeResult:
    """Compute vectorized Y-permutation null envelopes and cluster gate decisions.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix of shape ``(n, p)``.
    y_train : np.ndarray
        Training target vector of shape ``(n,)``.
    cluster_ids : np.ndarray
        Integer cluster assignments of shape ``(p,)``.
    metric : str
        One of :data:`SUPPORTED_METRICS`.
    n_permutations : int, default=300
        Number of independent target permutations ``B``.
    quantile : float, default=0.95
        Upper quantile ``1 - alpha`` of the null spread distribution.
    random_state : int, RandomState, Generator, or None, default=None
        Random seed/generator for reproducible permutation generation.
    firth_perm_method : {"hybrid", "exact", "score"}, default="hybrid"
        Permutation computation mode for Firth/MLE RIG metrics.

    Returns
    -------
    NullEnvelopeResult
        Observed scores and per-cluster :class:`ClusterGateDecision` objects.
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported metric {metric!r}. Expected one of {SUPPORTED_METRICS}."
        )
    if not (0.0 <= quantile <= 1.0):
        raise ValueError(f"quantile must be in [0, 1], got {quantile}.")

    X_arr = np.asarray(X_train, dtype=np.float64)
    cids = np.asarray(cluster_ids, dtype=np.int64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D X_train, got shape {X_arr.shape}.")
    p = X_arr.shape[1]
    if cids.ndim != 1 or cids.shape[0] != p:
        raise ValueError(
            f"cluster_ids must be 1D with length {p}, got shape {cids.shape}."
        )

    rng = _as_rng(random_state)
    s_obs, S_perm = _score_observed_and_permutations(
        X_train=X_arr,
        y_train=y_train,
        metric=metric,
        n_permutations=n_permutations,
        rng=rng,
        firth_perm_method=firth_perm_method,
    )

    cluster_stats: dict[int, ClusterGateDecision] = {}
    for c_raw in np.unique(cids):
        c = int(c_raw)
        members = np.flatnonzero(cids == c)
        c_size = int(members.size)

        obs_c = s_obs[members]
        local_top = int(np.argmax(obs_c))
        top_idx = int(members[local_top])
        top_score = float(obs_c[local_top])
        mean_score = float(np.mean(obs_c))
        obs_spread = float(max(0.0, top_score - mean_score))

        S_c = S_perm[members, :]
        perm_max = np.max(S_c, axis=0)
        perm_mean = np.mean(S_c, axis=0)
        perm_spread = np.maximum(0.0, perm_max - perm_mean)

        null_threshold = float(np.quantile(perm_spread, quantile))
        delta_mean = float(np.mean(perm_spread))
        delta_std = float(np.std(perm_spread))
        flagged = bool((c_size >= 2) and (obs_spread > null_threshold))

        cluster_stats[c] = ClusterGateDecision(
            cluster_id=c,
            cluster_size=c_size,
            member_indices=members,
            top_idx=top_idx,
            top_score=top_score,
            mean_score=mean_score,
            obs_spread=obs_spread,
            null_threshold=null_threshold,
            delta_mean=delta_mean,
            delta_std=delta_std,
            flagged=flagged,
            perm_mean_score=float(np.mean(S_c)),
            perm_max_score_mean=float(np.mean(perm_max)),
        )

    return NullEnvelopeResult(
        metric=metric,
        observed_scores=s_obs,
        cluster_stats=cluster_stats,
    )


def compute_null_envelope_for_subset(
    X_sub: np.ndarray,
    y_train: np.ndarray,
    metric: str,
    n_permutations: int = 300,
    quantile: float = 0.95,
    random_state: int | np.random.RandomState | np.random.Generator | None = None,
    firth_perm_method: str = "hybrid",
) -> ClusterGateDecision:
    """Evaluate the Y-permutation null envelope on a single cluster submatrix."""
    X_arr = np.asarray(X_sub, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] < 1:
        raise ValueError(
            f"Expected 2D X_sub with at least 1 feature, got shape {X_arr.shape}."
        )
    cids = np.zeros(X_arr.shape[1], dtype=np.int64)
    res = compute_cluster_null_envelope(
        X_train=X_arr,
        y_train=y_train,
        cluster_ids=cids,
        metric=metric,
        n_permutations=n_permutations,
        quantile=quantile,
        random_state=random_state,
        firth_perm_method=firth_perm_method,
    )
    return res.cluster_stats[0]
