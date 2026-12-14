"""Scikit-learn compatible Variance-Stabilized (VST) Null-Envelope Feature Selector."""

from __future__ import annotations

import numbers
from typing import Any, Literal

import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import (
    _check_feature_names_in,
    check_is_fitted,
    column_or_1d,
)

try:
    from sklearn.utils.validation import validate_data as _sklearn_validate_data

    _HAS_VALIDATE_DATA = True
except ImportError:  # scikit-learn < 1.6
    _sklearn_validate_data = None
    _HAS_VALIDATE_DATA = False

from phenogate.clustering import fit_rank_lw_consensus_clustering
from phenogate.permutation import compute_cluster_null_envelope
from phenogate.scoring import _standardize_features_unit_norm

_HAS_SKLEARN_TAGS = hasattr(BaseEstimator, "__sklearn_tags__")
_NO_VALIDATION = object()


def _validate_estimator_data(
    estimator: BaseEstimator,
    X: Any,
    y: Any = _NO_VALIDATION,
    *,
    reset: bool = True,
    dtype: Any = np.float64,
    ensure_min_samples: int = 1,
    ensure_min_features: int = 1,
    allow_nan: bool = True,
    y_numeric: bool = False,
) -> Any:
    """Validate input arrays across scikit-learn 1.3 through 1.9+."""
    finite_val: Any = "allow-nan" if allow_nan else True
    has_y = y is not _NO_VALIDATION
    kwargs: dict[str, Any] = {
        "reset": reset,
        "dtype": dtype,
        "ensure_min_samples": ensure_min_samples,
        "ensure_min_features": ensure_min_features,
    }
    if has_y:
        kwargs["y_numeric"] = y_numeric

    if _HAS_VALIDATE_DATA:
        kwargs["ensure_all_finite"] = finite_val
        if not has_y:
            return _sklearn_validate_data(estimator, X, **kwargs)
        return _sklearn_validate_data(estimator, X, y, **kwargs)

    kwargs["force_all_finite"] = finite_val
    if not has_y:
        return estimator._validate_data(X, **kwargs)
    return estimator._validate_data(X, y, **kwargs)


def _compute_train_standardization_stats(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free column means, stds (ddof=0), and mean-imputed matrix."""
    _, p = X.shape
    if not np.isnan(X).any():
        means = np.mean(X, axis=0)
        xc = X - means[None, :]
        stds = np.sqrt(np.mean(xc * xc, axis=0))
        const = np.ptp(X, axis=0) <= 0.0
        stds = np.where(const, 0.0, stds)
        return means.astype(np.float64), stds.astype(np.float64), X

    means = np.zeros(p, dtype=np.float64)
    stds = np.zeros(p, dtype=np.float64)
    X_imp = X.copy()
    for j in range(p):
        col = X[:, j]
        obs = ~np.isnan(col)
        if not np.any(obs):
            X_imp[:, j] = 0.0
            continue
        vals = col[obs]
        mu = float(np.mean(vals))
        means[j] = mu
        if np.ptp(vals) > 0.0:
            xc = vals - mu
            stds[j] = float(np.sqrt(np.mean(xc * xc)))
        if not np.all(obs):
            X_imp[~obs, j] = mu
    return means, stds, X_imp


def _cluster_mean_abs_spearman(
    X_rank_unit: np.ndarray,
    members: np.ndarray,
) -> float:
    """Compute mean off-diagonal absolute Spearman correlation within a cluster."""
    m = int(members.size)
    if m <= 1:
        return 1.0
    U = X_rank_unit[:, members]
    R_abs = np.abs(U.T @ U)
    R_abs = np.clip(R_abs, 0.0, 1.0)
    off_diag_sum = float(np.sum(R_abs) - np.trace(R_abs))
    return float(np.clip(off_diag_sum / float(m * (m - 1)), 0.0, 1.0))


class VSTClusterSelector(TransformerMixin, BaseEstimator):
    """Variance-Stabilized (VST) Null-Envelope Feature Clustering & Selection.

    Groups collinear features via rank-based Ledoit-Wolf subsampled consensus
    clustering and applies a monotone-consistent, variance-stabilized
    Y-permutation null-envelope gate to each cluster:

    - **Unflagged clusters** (homogeneous collinear blocks where
      ``obs_spread <= null_threshold``) are collapsed into a single
      sign-aligned, train-standardized centroid.
    - **Flagged clusters** (heterogeneous clusters containing an exceptional
      signal outlier where ``obs_spread > null_threshold``) promote the top
      scoring feature unshrunk alongside the residual sign-aligned centroid of
      ``C \\ {top}`` (when ``emit_residual_centroid=True``).

    Parameters
    ----------
    task : {"auto", "binary", "regression"}, default="auto"
        Supervised task type controlling the VST scoring metric:
        ``"binary"`` uses ``rank_sqrt_firth_rig``; ``"regression"`` uses
        ``abs_spearman``; ``"auto"`` infers binary vs. regression from ``y``.
    alpha : float, default=0.05
        Significance level defining the upper quantile ``1 - alpha`` of the
        per-cluster permutation null spread envelope.
    n_permutations : int, default=300
        Number of independent target permutations used to estimate each
        cluster's null spread envelope.
    consensus_subsamples : int, default=50
        Number of row subsamples used to estimate the co-association matrix in
        rank-based Ledoit-Wolf consensus clustering.
    subsample_frac : float, default=0.80
        Fraction of training rows drawn without replacement per consensus
        subsample, in ``(0, 1]``.
    base_distance_threshold : float, default=0.55
        Distance cut threshold applied to ``1 - |R_lw|`` in each subsample.
    consensus_threshold : float, default=0.80
        Minimum co-association probability threshold for the final consensus
        clustering cut (distance ``1 - consensus_threshold``).
    emit_residual_centroid : bool, default=True
        When a multi-feature cluster is flagged, emit both the unshrunk
        ``outlier`` feature and the ``residual_centroid`` of ``C \\ {top}``.
        If ``False``, emit only the promoted ``outlier``.
    random_state : int, RandomState instance, or None, default=None
        Controls deterministic subsampling and Y-permutation generation.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : np.ndarray of shape (n_features_in_,)
        Names of features seen during ``fit`` (defined only when ``X`` has
        string feature names, e.g., a pandas DataFrame).
    task_ : str
        Resolved task type (``"binary"`` or ``"regression"``).
    clusters_ : list[np.ndarray]
        List of 1D int64 arrays of feature indices for each consensus cluster.
    medoids_ : np.ndarray of shape (n_clusters,)
        Canonical medoid feature index per cluster.
    signs_ : np.ndarray of shape (n_features_in_,)
        Sign alignment (``+1.0`` or ``-1.0``) of each feature relative to its
        cluster medoid.
    feature_means_ : np.ndarray of shape (n_features_in_,)
        Training-set feature means used for leak-free standardization.
    feature_stds_ : np.ndarray of shape (n_features_in_,)
        Training-set feature standard deviations (ddof=0) used for leak-free
        standardization (``0.0`` for constant columns).
    cluster_report_ : list[dict]
        Per-cluster summary records with keys ``cluster_id``, ``size``,
        ``medoid_feature``, ``top_feature``, ``mean_abs_rho_s``,
        ``obs_spread``, ``null_threshold``, ``is_flagged``, ``top_score``, and
        ``mean_score``.
    k_eff_ : int
        Effective output dimensionality: ``K_clusters + K_flagged`` when
        ``emit_residual_centroid=True``, else ``K_clusters``.
    output_specs_ : list[tuple[str, int, np.ndarray]]
        Ordered list of ``(kind, cluster_id, member_indices)`` tuples defining
        deterministic column generation in ``transform``.
    """

    def __init__(
        self,
        task: Literal["auto", "binary", "regression"] = "auto",
        alpha: float = 0.05,
        n_permutations: int = 300,
        consensus_subsamples: int = 50,
        subsample_frac: float = 0.80,
        base_distance_threshold: float = 0.55,
        consensus_threshold: float = 0.80,
        emit_residual_centroid: bool = True,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.task = task
        self.alpha = alpha
        self.n_permutations = n_permutations
        self.consensus_subsamples = consensus_subsamples
        self.subsample_frac = subsample_frac
        self.base_distance_threshold = base_distance_threshold
        self.consensus_threshold = consensus_threshold
        self.emit_residual_centroid = emit_residual_centroid
        self.random_state = random_state

    if _HAS_SKLEARN_TAGS:

        def __sklearn_tags__(self):
            tags = super().__sklearn_tags__()
            tags.target_tags.required = True
            tags.input_tags.allow_nan = True
            tags.transformer_tags.preserves_dtype = []
            return tags

    else:

        def _more_tags(self) -> dict[str, Any]:
            return {
                "requires_y": True,
                "allow_nan": True,
                "preserves_dtype": [],
            }

    def _validate_hyperparameters(self) -> None:
        """Validate estimator hyperparameters inside fit."""
        if self.task not in ("auto", "binary", "regression"):
            raise ValueError(
                f"task must be 'auto', 'binary', or 'regression'; got {self.task!r}."
            )
        if (
            isinstance(self.alpha, bool)
            or not isinstance(self.alpha, numbers.Real)
            or not (0.0 <= float(self.alpha) <= 1.0)
        ):
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha!r}.")
        if (
            isinstance(self.n_permutations, bool)
            or not isinstance(self.n_permutations, numbers.Integral)
            or int(self.n_permutations) < 1
        ):
            raise ValueError(
                f"n_permutations must be an integer >= 1, got {self.n_permutations!r}."
            )
        if (
            isinstance(self.consensus_subsamples, bool)
            or not isinstance(self.consensus_subsamples, numbers.Integral)
            or int(self.consensus_subsamples) < 1
        ):
            raise ValueError(
                "consensus_subsamples must be an integer >= 1, "
                f"got {self.consensus_subsamples!r}."
            )
        if (
            isinstance(self.subsample_frac, bool)
            or not isinstance(self.subsample_frac, numbers.Real)
            or not (0.0 < float(self.subsample_frac) <= 1.0)
        ):
            raise ValueError(
                f"subsample_frac must be in (0, 1], got {self.subsample_frac!r}."
            )
        if (
            isinstance(self.base_distance_threshold, bool)
            or not isinstance(self.base_distance_threshold, numbers.Real)
            or not (0.0 <= float(self.base_distance_threshold) <= 1.0)
        ):
            raise ValueError(
                "base_distance_threshold must be in [0, 1], "
                f"got {self.base_distance_threshold!r}."
            )
        if (
            isinstance(self.consensus_threshold, bool)
            or not isinstance(self.consensus_threshold, numbers.Real)
            or not (0.0 <= float(self.consensus_threshold) <= 1.0)
        ):
            raise ValueError(
                "consensus_threshold must be in [0, 1], "
                f"got {self.consensus_threshold!r}."
            )
        if not isinstance(self.emit_residual_centroid, (bool, np.bool_)):
            raise ValueError(
                "emit_residual_centroid must be a bool, "
                f"got {type(self.emit_residual_centroid).__name__}."
            )

    def _resolve_task_and_target(self, y: np.ndarray) -> tuple[str, np.ndarray]:
        """Resolve task type and prepare numeric/binary target vector."""
        uniq = np.unique(y)
        if self.task == "auto":
            target_kind = type_of_target(y)
            if target_kind == "binary" and uniq.size == 2:
                resolved = "binary"
            else:
                resolved = "regression"
        elif self.task == "binary":
            if uniq.size > 2:
                raise ValueError(
                    f"task='binary' requires at most 2 distinct target classes, "
                    f"got {uniq.size}."
                )
            resolved = "binary"
        else:
            resolved = "regression"

        if resolved == "binary":
            if uniq.size == 2:
                y_work = (y == uniq[1]).astype(np.float64)
            else:
                y_work = np.zeros(y.shape[0], dtype=np.float64)
        else:
            y_work = y.astype(np.float64, copy=False)
        return resolved, y_work

    def fit(self, X: Any, y: Any = None) -> "VSTClusterSelector":
        """Fit Rank-LW consensus clusters and VST Y-permutation null envelopes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training feature matrix.
        y : array-like of shape (n_samples,)
            Target vector (binary or continuous).

        Returns
        -------
        self : VSTClusterSelector
            Fitted selector instance.
        """
        self._validate_hyperparameters()
        if y is None:
            raise ValueError(
                "This VSTClusterSelector estimator requires y to be passed, "
                "but the target y is None."
            )

        y_checked = column_or_1d(y, warn=True)
        X_arr, y_arr = _validate_estimator_data(
            self,
            X,
            y_checked,
            reset=True,
            dtype=np.float64,
            ensure_min_samples=2,
            ensure_min_features=1,
            allow_nan=True,
            y_numeric=True,
        )

        rs = check_random_state(self.random_state)
        seed_cluster = int(rs.randint(0, 2**31 - 1))
        seed_perm = int(rs.randint(0, 2**31 - 1))

        task_resolved, y_work = self._resolve_task_and_target(y_arr)
        self.task_ = task_resolved

        means, stds, X_imp = _compute_train_standardization_stats(X_arr)
        self.feature_means_ = means
        self.feature_stds_ = stds

        # 1. Rank-based Ledoit-Wolf subsampled consensus clustering
        clustering = fit_rank_lw_consensus_clustering(
            X_arr,
            n_subsamples=int(self.consensus_subsamples),
            subsample_frac=float(self.subsample_frac),
            base_distance_threshold=float(self.base_distance_threshold),
            consensus_threshold=float(self.consensus_threshold),
            random_state=seed_cluster,
        )

        # 2. Monotone-consistent VST scoring and Y-permutation null envelope
        metric = (
            "rank_sqrt_firth_rig" if self.task_ == "binary" else "abs_spearman"
        )
        X_score_input = X_arr if self.task_ == "binary" else X_imp
        envelope = compute_cluster_null_envelope(
            X_train=X_score_input,
            y_train=y_work,
            cluster_ids=clustering.labels,
            metric=metric,
            n_permutations=int(self.n_permutations),
            quantile=float(1.0 - float(self.alpha)),
            random_state=seed_perm,
        )

        # 3. Populate fitted attributes and deterministic output specifications
        n_clusters = clustering.n_clusters
        clusters: list[np.ndarray] = []
        medoids = np.empty(n_clusters, dtype=np.int64)
        signs = np.ones(self.n_features_in_, dtype=np.float64)

        for c in range(n_clusters):
            members = np.flatnonzero(clustering.labels == c).astype(np.int64)
            clusters.append(members)
            medoids[c] = int(clustering.medoids[c])
            signs[members] = clustering.sign_alignments[c]

        self.clusters_ = clusters
        self.medoids_ = medoids
        self.signs_ = signs

        if hasattr(self, "feature_names_in_"):
            in_names = [str(nm) for nm in self.feature_names_in_]
        else:
            in_names = [f"x{j}" for j in range(self.n_features_in_)]

        X_rank = rankdata(X_imp, method="average", axis=0)
        X_rank_unit, _ = _standardize_features_unit_norm(X_rank)

        cluster_report: list[dict[str, Any]] = []
        output_specs: list[tuple[str, int, np.ndarray]] = []
        n_flagged = 0

        for c in range(n_clusters):
            members = clusters[c]
            decision = envelope.cluster_stats[c]
            medoid_idx = int(medoids[c])
            top_idx = int(decision.top_idx)
            is_flagged = bool(decision.flagged)

            mean_abs_rho_s = _cluster_mean_abs_spearman(X_rank_unit, members)
            cluster_report.append(
                {
                    "cluster_id": int(c),
                    "size": int(members.size),
                    "medoid_feature": in_names[medoid_idx],
                    "top_feature": in_names[top_idx],
                    "mean_abs_rho_s": mean_abs_rho_s,
                    "obs_spread": float(decision.obs_spread),
                    "null_threshold": float(decision.null_threshold),
                    "is_flagged": is_flagged,
                    "top_score": float(decision.top_score),
                    "mean_score": float(decision.mean_score),
                }
            )

            if is_flagged:
                n_flagged += 1
                output_specs.append(
                    ("outlier", int(c), np.array([top_idx], dtype=np.int64))
                )
                if self.emit_residual_centroid:
                    resid_members = members[members != top_idx]
                    output_specs.append(
                        ("residual_centroid", int(c), resid_members)
                    )
            else:
                output_specs.append(("centroid", int(c), members))

        self.cluster_report_ = cluster_report
        self.output_specs_ = output_specs
        self.k_eff_ = (
            int(n_clusters + n_flagged)
            if self.emit_residual_centroid
            else int(n_clusters)
        )
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Transform ``X`` into train-standardized centroids and promoted outliers.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input feature matrix matching ``n_features_in_``.

        Returns
        -------
        X_out : np.ndarray of shape (n_samples, k_eff_)
            Float64 transformed matrix with deterministic column ordering
            matching ``output_specs_`` and ``get_feature_names_out()``.
        """
        check_is_fitted(
            self,
            [
                "task_",
                "clusters_",
                "medoids_",
                "signs_",
                "feature_means_",
                "feature_stds_",
                "cluster_report_",
                "k_eff_",
                "output_specs_",
            ],
        )
        X_arr = _validate_estimator_data(
            self,
            X,
            reset=False,
            dtype=np.float64,
            ensure_min_samples=1,
            ensure_min_features=1,
            allow_nan=True,
        )

        n_samples = X_arr.shape[0]
        if np.isnan(X_arr).any():
            X_clean = np.where(
                np.isnan(X_arr), self.feature_means_[None, :], X_arr
            )
        else:
            X_clean = X_arr

        X_std = np.zeros_like(X_clean, dtype=np.float64)
        valid = self.feature_stds_ > 0.0
        if np.any(valid):
            X_std[:, valid] = (
                X_clean[:, valid] - self.feature_means_[valid]
            ) / self.feature_stds_[valid]

        X_out = np.empty((n_samples, self.k_eff_), dtype=np.float64)
        for col_idx, (kind, _cid, members) in enumerate(self.output_specs_):
            if kind == "outlier":
                X_out[:, col_idx] = X_std[:, int(members[0])]
            elif members.size == 1:
                j = int(members[0])
                X_out[:, col_idx] = X_std[:, j] * self.signs_[j]
            else:
                X_out[:, col_idx] = np.mean(
                    X_std[:, members] * self.signs_[members][None, :],
                    axis=1,
                )

        return X_out

    def get_feature_names_out(
        self,
        input_features: Any = None,
    ) -> np.ndarray:
        """Get output feature names for transformation.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Input feature names. Validated against ``feature_names_in_`` and
            ``n_features_in_`` via scikit-learn conventions.

        Returns
        -------
        feature_names_out : np.ndarray of str objects, shape (k_eff_,)
            Descriptive column names such as ``c00_centroid``,
            ``c03_outlier__<feat>``, and ``c03_resid_centroid``.
        """
        check_is_fitted(self, ["clusters_", "output_specs_", "k_eff_"])
        in_names = _check_feature_names_in(self, input_features)
        width = max(2, len(str(max(0, len(self.clusters_) - 1))))

        out_names: list[str] = []
        for kind, cid, members in self.output_specs_:
            prefix = f"c{cid:0{width}d}"
            if kind == "centroid":
                out_names.append(f"{prefix}_centroid")
            elif kind == "outlier":
                feat_name = str(in_names[int(members[0])])
                out_names.append(f"{prefix}_outlier__{feat_name}")
            elif kind == "residual_centroid":
                out_names.append(f"{prefix}_resid_centroid")
            else:
                raise ValueError(f"Unknown output spec kind {kind!r}.")

        return np.asarray(out_names, dtype=object)

    def summary_frame(self):
        """Return ``cluster_report_`` as a pandas DataFrame for inspection."""
        check_is_fitted(self, ["cluster_report_"])
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required to call summary_frame(). "
                "Install it with `pip install pandas`."
            ) from exc
        return pd.DataFrame(self.cluster_report_)
