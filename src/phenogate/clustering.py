"""Rank-based Ledoit-Wolf shrinkage correlation and subsampled consensus clustering.

Implements:
- Column-wise inverse-normal (van der Waerden) rank transformation with safe
  constant-column and ``NaN`` handling.
- Exact ``O(n * p^2 + n * p)`` vectorized Ledoit-Wolf shrinkage covariance and
  correlation estimation.
- Subsampled co-association consensus hierarchical clustering with cluster
  medoid selection and sign alignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm, rankdata


def _as_rng(
    random_state: int | np.random.RandomState | np.random.Generator | None = None,
) -> np.random.Generator:
    """Convert an integer, RandomState, Generator, or None into a NumPy Generator."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    if isinstance(random_state, np.random.RandomState):
        return np.random.default_rng(int(random_state.randint(0, 2**31 - 1)))
    return np.random.default_rng(random_state)


@dataclass
class ConsensusClusteringResult:
    """Output of rank-based Ledoit-Wolf consensus hierarchical clustering.

    Attributes
    ----------
    labels : np.ndarray
        Contiguous zero-indexed integer cluster assignments of shape ``(p,)``.
    n_clusters : int
        Number of recovered clusters ``K``.
    R_lw : np.ndarray
        Full-train rank-normal Ledoit-Wolf shrunk correlation matrix of shape
        ``(p, p)``, symmetric in ``[-1, 1]`` with unit diagonal.
    P_coassoc : np.ndarray
        Subsampled co-association probability matrix of shape ``(p, p)``,
        symmetric in ``[0, 1]`` with unit diagonal.
    medoids : dict[int, int]
        Mapping ``cluster_id -> feature_idx`` selecting the cluster member with
        the highest mean ``|R_lw|`` to its cluster peers.
    sign_alignments : dict[int, np.ndarray]
        Mapping ``cluster_id -> signs`` where ``signs`` is a 1D float64 array of
        ``+1.0`` / ``-1.0`` aligned to ``np.flatnonzero(labels == cluster_id)``,
        defined as ``sign(R_lw[j, medoid])`` (defaulting to ``+1.0`` if ``0.0``).
    cluster_sizes : dict[int, int]
        Mapping ``cluster_id -> number of features in cluster``.
    """

    labels: np.ndarray
    n_clusters: int
    R_lw: np.ndarray
    P_coassoc: np.ndarray
    medoids: dict[int, int]
    sign_alignments: dict[int, np.ndarray]
    cluster_sizes: dict[int, int]


def rank_normal_transform(X: np.ndarray) -> np.ndarray:
    """Apply column-wise inverse-normal rank transformation (van der Waerden).

    For each non-constant column ``x`` of length ``n`` (with ``n_obs`` non-NaN
    observations), computes average ranks ``r = rankdata(x_obs, method="average")``
    and maps ``z = norm.ppf(r / (n_obs + 1))``. Constant columns and columns
    with fewer than 2 non-NaN observations are mapped cleanly to ``0.0``.
    ``NaN`` entries are imputed to ``0.0`` (the exact rank-normal median).

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n, p)`` with ``n >= 2``.

    Returns
    -------
    np.ndarray
        Float64 rank-normal transformed matrix of shape ``(n, p)`` with zero
        ``NaN`` or ``Inf`` entries.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}.")
    n, p = X_arr.shape
    if n < 2:
        raise ValueError(f"Expected at least 2 samples for rank transform, got {n}.")
    if p == 0:
        return np.empty((n, 0), dtype=np.float64)
    if np.any(np.isinf(X_arr)):
        raise ValueError("Input X contains infinite values.")

    Z = np.zeros((n, p), dtype=np.float64)
    has_nan = bool(np.isnan(X_arr).any())

    if not has_nan:
        non_const = np.ptp(X_arr, axis=0) > 0.0
        if not np.any(non_const):
            return Z
        ranks = rankdata(X_arr[:, non_const], method="average", axis=0)
        u = ranks / float(n + 1)
        Z[:, non_const] = norm.ppf(u)
        return Z

    # NaN-safe path: vectorize fully finite columns and handle columns with NaNs individually
    col_has_nan = np.isnan(X_arr).any(axis=0)
    finite_cols = np.flatnonzero(~col_has_nan)
    if finite_cols.size > 0:
        X_fin = X_arr[:, finite_cols]
        non_const = np.ptp(X_fin, axis=0) > 0.0
        if np.any(non_const):
            nc_cols = finite_cols[non_const]
            ranks = rankdata(X_arr[:, nc_cols], method="average", axis=0)
            Z[:, nc_cols] = norm.ppf(ranks / float(n + 1))

    nan_cols = np.flatnonzero(col_has_nan)
    for j in nan_cols:
        col = X_arr[:, j]
        obs = ~np.isnan(col)
        n_obs = int(np.sum(obs))
        if n_obs < 2:
            continue
        vals = col[obs]
        if np.ptp(vals) <= 0.0:
            continue
        ranks = rankdata(vals, method="average")
        Z[obs, j] = norm.ppf(ranks / float(n_obs + 1))

    return Z


def _standardize_columns_unit_var(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center columns of X and scale non-constant columns to unit variance (ddof=0)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}.")
    n, _ = X_arr.shape
    if n == 0:
        raise ValueError("X must have at least one sample.")

    Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    x_std = np.sqrt(np.mean(Xc * Xc, axis=0))
    valid = (np.ptp(X_arr, axis=0) > 0.0) & (x_std > 0.0)

    X_std = np.zeros_like(Xc)
    if np.any(valid):
        X_std[:, valid] = Xc[:, valid] / x_std[valid]
    return X_std, valid


def _ledoit_wolf_cov_fast(
    X_centered: np.ndarray,
    overwrite_x: bool = False,
) -> tuple[np.ndarray, float]:
    r"""Compute exact Ledoit-Wolf shrinkage covariance in O(n*p^2 + n*p) time.

    Algebraically identical to
    ``sklearn.covariance.LedoitWolf(store_precision=False, assume_centered=True)``,
    avoiding the redundant ``O(n * p^2)`` ``(X**2).T @ (X**2)`` matrix
    multiplication by exploiting:

    .. math::
        \sum_{j,k} \left( (X^{\circ 2})^T X^{\circ 2} \right)_{jk}
        = \sum_{i=1}^n \left( \sum_{j=1}^p x_{ij}^2 \right)^2.
    """
    n, p = X_centered.shape
    if p == 0:
        return np.empty((0, 0), dtype=np.float64), 0.0

    inv_n = 1.0 / float(n)
    emp_cov = (X_centered.T @ X_centered) * inv_n
    if p == 1:
        return emp_cov, 0.0

    mu = float(np.trace(emp_cov)) / float(p)
    diff = emp_cov.copy()
    diff[np.diag_indices(p)] -= mu
    delta = float(np.sum(diff * diff)) / float(p)
    if delta <= 0.0:
        return emp_cov, 0.0

    if overwrite_x:
        np.square(X_centered, out=X_centered)
        row_sq_norm = np.sum(X_centered, axis=1)
    else:
        row_sq_norm = np.sum(X_centered * X_centered, axis=1)
    sum_sq_norm_sq = float(np.dot(row_sq_norm, row_sq_norm))
    emp_frob_sq = float(np.sum(emp_cov * emp_cov))
    beta_ = (sum_sq_norm_sq * inv_n - emp_frob_sq) / float(n * p)

    beta = min(beta_, delta)
    shrinkage = float(np.clip(beta / delta, 0.0, 1.0))

    cov = (1.0 - shrinkage) * emp_cov
    cov[np.diag_indices(p)] += shrinkage * mu
    return cov, shrinkage


def _cov_to_corr(
    cov: np.ndarray,
    valid_cols: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize a covariance matrix to a symmetric unit-diagonal correlation matrix."""
    p = cov.shape[0]
    if p == 0:
        return np.empty((0, 0), dtype=np.float64)

    diag = np.diag(cov)
    inv_sqrt = np.zeros(p, dtype=np.float64)
    pos = diag > 0.0
    if np.any(pos):
        inv_sqrt[pos] = 1.0 / np.sqrt(diag[pos])

    R = cov * np.outer(inv_sqrt, inv_sqrt)
    if valid_cols is not None and not np.all(valid_cols):
        invalid = ~valid_cols
        R[invalid, :] = 0.0
        R[:, invalid] = 0.0
    R = 0.5 * (R + R.T)
    R = np.clip(R, -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    return R


def _rank_lw_corr_from_standardized(
    Z_std: np.ndarray,
    valid: np.ndarray,
    overwrite_x: bool = False,
) -> np.ndarray:
    """Compute Ledoit-Wolf correlation matrix from already-standardized columns."""
    cov, _ = _ledoit_wolf_cov_fast(Z_std, overwrite_x=overwrite_x)
    return _cov_to_corr(cov, valid_cols=valid)


def compute_rank_lw_correlation(X: np.ndarray) -> np.ndarray:
    """Compute rank-normal Ledoit-Wolf shrinkage correlation matrix ``R_lw``.

    Applies :func:`rank_normal_transform`, standardizes non-constant columns to
    unit variance, estimates the Ledoit-Wolf shrinkage covariance, and
    normalizes to a symmetric correlation matrix bounded in ``[-1, 1]`` with
    unit diagonal. Constant (or all-NaN) columns have ``0.0`` off-diagonal and
    ``1.0`` diagonal entries.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n, p)`` with ``n >= 2``.

    Returns
    -------
    np.ndarray
        Float64 correlation matrix of shape ``(p, p)``.
    """
    Z = rank_normal_transform(X)
    Z_std, valid = _standardize_columns_unit_var(Z)
    return _rank_lw_corr_from_standardized(Z_std, valid)


def select_medoid_and_signs(
    members: np.ndarray,
    R_lw: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Select cluster medoid (max mean ``|R_lw|`` to peers) and sign alignment vector.

    Parameters
    ----------
    members : np.ndarray
        1D integer array of feature indices belonging to the cluster.
    R_lw : np.ndarray
        Symmetric ``(p, p)`` correlation matrix.

    Returns
    -------
    medoid_idx : int
        Global feature index of the selected cluster medoid.
    signs : np.ndarray
        Float64 array of ``+1.0`` / ``-1.0`` of length ``len(members)``, aligned
        to ``members``.
    """
    m = members.size
    if m == 1:
        return int(members[0]), np.ones(1, dtype=np.float64)

    sub_abs = np.abs(R_lw[np.ix_(members, members)])
    mean_peer_corr = (np.sum(sub_abs, axis=1) - 1.0) / float(m - 1)
    medoid_local = int(np.argmax(mean_peer_corr))
    medoid_idx = int(members[medoid_local])

    r_to_medoid = R_lw[members, medoid_idx]
    signs = np.where(r_to_medoid < 0.0, -1.0, 1.0).astype(np.float64)
    return medoid_idx, signs


def fit_rank_lw_consensus_clustering(
    X_train: np.ndarray,
    n_subsamples: int = 50,
    subsample_frac: float = 0.80,
    base_distance_threshold: float = 0.55,
    consensus_threshold: float = 0.80,
    linkage_method: str = "average",
    random_state: int | np.random.RandomState | np.random.Generator | None = None,
) -> ConsensusClusteringResult:
    """Fit rank-based Ledoit-Wolf subsampled consensus hierarchical clustering.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix of shape ``(n, p)`` with ``n >= 2, p >= 1``.
    n_subsamples : int, default=50
        Number of subsamples without replacement used to build the co-association
        matrix.
    subsample_frac : float, default=0.80
        Fraction of training rows drawn per subsample in ``(0, 1]``.
    base_distance_threshold : float, default=0.55
        Distance cut threshold applied to ``1 - |R_lw_s|`` in each subsample.
    consensus_threshold : float, default=0.80
        Minimum co-association consensus threshold; final dendrogram on
        ``1 - P_coassoc`` is cut at ``1.0 - consensus_threshold``.
    linkage_method : str, default="average"
        Hierarchical clustering linkage method passed to SciPy ``linkage``.
    random_state : int, RandomState, Generator, or None, default=None
        Random seed/generator for reproducible subsampling.

    Returns
    -------
    ConsensusClusteringResult
        Dataclass containing contiguous cluster labels ``0..K-1``, full-train
        ``R_lw``, co-association matrix ``P_coassoc``, cluster medoids, sign
        alignment vectors, and cluster sizes.
    """
    X_arr = np.asarray(X_train, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X_train, got shape {X_arr.shape}.")
    n, p = X_arr.shape
    if n < 2:
        raise ValueError(f"X_train must have at least 2 rows, got {n}.")
    if p < 1:
        raise ValueError("X_train must have at least 1 feature.")
    if n_subsamples < 1:
        raise ValueError(f"n_subsamples must be >= 1, got {n_subsamples}.")
    if not (0.0 < subsample_frac <= 1.0):
        raise ValueError(f"subsample_frac must be in (0, 1], got {subsample_frac}.")
    if not (0.0 <= base_distance_threshold <= 1.0):
        raise ValueError(
            f"base_distance_threshold must be in [0, 1], got {base_distance_threshold}."
        )
    if not (0.0 <= consensus_threshold <= 1.0):
        raise ValueError(
            f"consensus_threshold must be in [0, 1], got {consensus_threshold}."
        )

    Z_full = rank_normal_transform(X_arr)
    Z_full_std, valid_full = _standardize_columns_unit_var(Z_full)
    R_lw = _rank_lw_corr_from_standardized(Z_full_std, valid_full)

    if p == 1:
        return ConsensusClusteringResult(
            labels=np.zeros(1, dtype=np.int64),
            n_clusters=1,
            R_lw=R_lw,
            P_coassoc=np.ones((1, 1), dtype=np.float64),
            medoids={0: 0},
            sign_alignments={0: np.ones(1, dtype=np.float64)},
            cluster_sizes={0: 1},
        )

    n_sub = min(n, max(2, int(round(subsample_frac * n))))
    rng = _as_rng(random_state)
    coassoc = np.zeros((p, p), dtype=np.float64)
    tri_idx = np.triu_indices(p, k=1)

    for _ in range(n_subsamples):
        sub_idx = rng.choice(n, size=n_sub, replace=False)
        Z_sub = Z_full[sub_idx].copy()
        non_const_sub = np.any(Z_sub != Z_sub[0:1, :], axis=0)
        Z_sub -= np.mean(Z_sub, axis=0, keepdims=True)
        var_sub = np.mean(Z_sub * Z_sub, axis=0)
        valid_sub = non_const_sub & (var_sub > 0.0)
        inv_std_sub = np.where(
            valid_sub,
            1.0 / np.sqrt(np.where(valid_sub, var_sub, 1.0)),
            0.0,
        )
        Z_sub *= inv_std_sub[None, :]
        R_lw_s = _rank_lw_corr_from_standardized(Z_sub, valid_sub, overwrite_x=True)

        D_s = np.clip(1.0 - np.abs(R_lw_s), 0.0, 1.0)
        D_s = 0.5 * (D_s + D_s.T)
        np.fill_diagonal(D_s, 0.0)

        condensed_s = D_s[tri_idx]
        Z_link = linkage(condensed_s, method=linkage_method)
        labels_s = fcluster(Z_link, t=base_distance_threshold, criterion="distance")
        coassoc += labels_s[:, None] == labels_s[None, :]

    P_coassoc = coassoc / float(n_subsamples)
    P_coassoc = 0.5 * (P_coassoc + P_coassoc.T)
    P_coassoc = np.clip(P_coassoc, 0.0, 1.0)
    np.fill_diagonal(P_coassoc, 1.0)

    D_cons = np.clip(1.0 - P_coassoc, 0.0, 1.0)
    D_cons = 0.5 * (D_cons + D_cons.T)
    np.fill_diagonal(D_cons, 0.0)

    Z_cons = linkage(squareform(D_cons, checks=False), method=linkage_method)
    raw_labels = fcluster(
        Z_cons,
        t=float(1.0 - consensus_threshold),
        criterion="distance",
    )
    _, labels = np.unique(raw_labels, return_inverse=True)
    labels = labels.astype(np.int64)
    n_clusters = int(labels.max()) + 1

    medoids: dict[int, int] = {}
    sign_alignments: dict[int, np.ndarray] = {}
    cluster_sizes: dict[int, int] = {}
    for c in range(n_clusters):
        members = np.flatnonzero(labels == c)
        medoid_idx, signs = select_medoid_and_signs(members, R_lw)
        medoids[c] = medoid_idx
        sign_alignments[c] = signs
        cluster_sizes[c] = int(members.size)

    return ConsensusClusteringResult(
        labels=labels,
        n_clusters=n_clusters,
        R_lw=R_lw,
        P_coassoc=P_coassoc,
        medoids=medoids,
        sign_alignments=sign_alignments,
        cluster_sizes=cluster_sizes,
    )
