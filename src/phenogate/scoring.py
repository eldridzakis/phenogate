"""Vectorized 1-df Firth logistic RIG and Spearman/Pearson univariate scoring.

Implements:
- Exact vectorized 1-df Firth (Jeffreys-prior) penalized logistic regression
  Relative Information Gain (RIG) via closed-form Haldane-Anscombe ``+0.5``-cell
  computation for binary indicators and Fisher-scoring IRLS with monotonic
  penalized log-likelihood backtracking line search for continuous features.
- Variance-stabilized ``sqrt(RIG_firth)`` and rank-normal ``rank_sqrt_firth_rig``.
- Unpenalized 1-df MLE logistic RIG (for reference/diagnostics).
- Vectorized absolute Spearman ``|r_s|``, absolute Pearson ``|r|``, and ``R^2``.

All routines handle constant features, degenerate targets, and completely
separated rare binary columns safely without producing ``NaN`` or ``Inf``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from phenogate.clustering import _standardize_columns_unit_var, rank_normal_transform


def _standardize_features_unit_norm(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center columns of X and scale valid columns to unit Euclidean norm."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}.")
    n, _ = X_arr.shape
    if n == 0:
        raise ValueError("X must have at least one sample.")

    Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    x_norm = np.sqrt(np.sum(Xc * Xc, axis=0))
    valid = (np.ptp(X_arr, axis=0) > 0.0) & (x_norm > 0.0)

    X_unit = np.zeros_like(Xc)
    if np.any(valid):
        X_unit[:, valid] = Xc[:, valid] / x_norm[valid]
    return X_unit, valid


def _binary_entropy(p: np.ndarray | float) -> np.ndarray | float:
    """Compute natural-log binary Shannon entropy ``H(p)`` safely."""
    p_arr = np.asarray(p, dtype=np.float64)
    scalar = p_arr.ndim == 0
    valid = (p_arr > 0.0) & (p_arr < 1.0)
    out = np.zeros_like(p_arr, dtype=np.float64)
    if np.any(valid):
        pv = p_arr[valid]
        out[valid] = -(pv * np.log(pv) + (1.0 - pv) * np.log(1.0 - pv))
    return float(out) if scalar else out


def _detect_binary_columns(
    X_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify two-valued (binary) columns in ``X_v`` and return 0/1 indicators.

    Returns
    -------
    is_binary : np.ndarray of bool, shape (p_v,)
        Mask of columns taking strictly two distinct values.
    is_max_mask : np.ndarray of bool, shape (n, p_v)
        Boolean indicator of the upper value for each column.
    min_frac : np.ndarray of float64, shape (p_v,)
        Minority class prevalence in ``(0, 0.5]`` for binary columns.
    """
    col_min = np.min(X_v, axis=0)
    col_max = np.max(X_v, axis=0)
    is_min = X_v == col_min[None, :]
    is_max = X_v == col_max[None, :]
    is_binary = (col_max > col_min) & np.all(is_min | is_max, axis=0)
    frac_max = np.mean(is_max, axis=0)
    min_frac = np.minimum(frac_max, 1.0 - frac_max)
    return is_binary, is_max, min_frac


def _fit_binary_firth_rig_closed_form(
    B_01: np.ndarray,
    Y_mat: np.ndarray,
) -> np.ndarray:
    """Exact closed-form 1-df Firth RIG for binary features (2x2 Jeffreys MLE).

    For any two-valued feature, reparameterizing ``(a, b)`` to stratum log-odds
    ``(eta_0, eta_1)`` diagonalizes the Fisher information matrix with constant
    Jacobian, yielding the exact Haldane-Anscombe Firth maximizer
    ``p0_hat = (n01 + 0.5) / (n0 + 1)``, ``p1_hat = (n11 + 0.5) / (n1 + 1)``.
    Numerically identical to full Firth IRLS to machine precision and strictly
    finite even under complete separation.
    """
    n, p_b = B_01.shape
    B = Y_mat.shape[1]
    out = np.zeros((p_b, B), dtype=np.float64)
    if p_b == 0 or B == 0:
        return out

    y_sum = np.sum(Y_mat, axis=0)
    p_y = y_sum / float(n)
    H0 = np.asarray(_binary_entropy(p_y), dtype=np.float64)
    y_valid = (p_y > 0.0) & (p_y < 1.0) & (H0 > 0.0)
    if not np.any(y_valid):
        return out

    Y_v = Y_mat[:, y_valid]
    ys_v = y_sum[y_valid][None, :]
    H0_v = H0[y_valid][None, :]

    n1 = np.sum(B_01, axis=0)[:, None]
    n0 = float(n) - n1

    n11 = np.clip(B_01.T @ Y_v, 0.0, n1)
    n10 = np.maximum(0.0, n1 - n11)
    n01 = np.clip(ys_v - n11, 0.0, n0)
    n00 = np.maximum(0.0, n0 - n01)

    p0_hat = (n01 + 0.5) / (n0 + 1.0)
    p1_hat = (n11 + 0.5) / (n1 + 1.0)
    p_null = (ys_v + 1.0) / (float(n) + 2.0)

    ell_hat = (
        (n01 + 0.5) * np.log(p0_hat)
        + (n00 + 0.5) * np.log(1.0 - p0_hat)
        + (n11 + 0.5) * np.log(p1_hat)
        + (n10 + 0.5) * np.log(1.0 - p1_hat)
    )
    ell_null = (ys_v + 1.0) * np.log(p_null) + (float(n) - ys_v + 1.0) * np.log(
        1.0 - p_null
    )
    rig_v = np.clip((ell_hat - ell_null) / (float(n) * H0_v), 0.0, 1.0)
    out[:, y_valid] = rig_v
    return out


def _fit_univariate_firth_rig_block(
    X_v: np.ndarray,
    X2_v: np.ndarray,
    y: np.ndarray,
    p0: float,
    H0: float,
    max_iter: int = 15,
    tol: float = 1e-8,
) -> np.ndarray:
    """Core vectorized 1-df Firth IRLS solver for one standardized feature block.

    Maximizes the Jeffreys-prior penalized log-likelihood:

    .. math::
        \\ell^*(a, b) = \\sum_{i=1}^n \\left(y_i \\eta_i - \\log(1 + e^{\\eta_i})\\right)
        + \\frac{1}{2} \\log \\det I(a, b),

    using Fisher-scoring steps ``I(a, b)^{-1} g^*(a, b)`` with step-halving
    backtracking line search so ``ell*(a, b)`` increases monotonically.
    """
    n, p_v = X_v.shape
    y_col = y[:, None]
    y_sum = float(np.sum(y))

    p_null = (y_sum + 1.0) / (float(n) + 2.0)
    a_null = float(np.log(p_null / (1.0 - p_null)))
    w_null = p_null * (1.0 - p_null)
    ell_null = (
        y_sum * a_null
        - float(n) * float(np.logaddexp(0.0, a_null))
        + float(np.log(float(n)))
        + float(np.log(w_null))
    )

    a = np.full(p_v, a_null, dtype=np.float64)
    b = np.zeros(p_v, dtype=np.float64)
    curr_ell = np.full(p_v, ell_null, dtype=np.float64)

    p_hat = np.full((n, p_v), p_null, dtype=np.float64)
    w = np.full((n, p_v), w_null, dtype=np.float64)
    h00 = np.full(p_v, float(n) * w_null, dtype=np.float64)
    h01 = np.zeros(p_v, dtype=np.float64)
    h11 = np.full(p_v, float(n) * w_null, dtype=np.float64)
    det = h00 * h11

    active = np.ones(p_v, dtype=bool)
    max_step = 5.0

    for _ in range(max_iter):
        if not np.any(active):
            break

        all_active = bool(np.all(active))
        if all_active:
            idx = np.arange(p_v)
            X_a = X_v
            X2_a = X2_v
            p_a = p_hat
            w_a = w
            h00_a = h00
            h01_a = h01
            h11_a = h11
            det_a = det
        else:
            idx = np.flatnonzero(active)
            X_a = X_v[:, idx]
            X2_a = X2_v[:, idx]
            p_a = p_hat[:, idx]
            w_a = w[:, idx]
            h00_a = h00[idx]
            h01_a = h01[idx]
            h11_a = h11[idx]
            det_a = det[idx]

        invertible = np.isfinite(det_a) & (det_a > 1e-30)
        if not np.any(invertible):
            break

        if not np.all(invertible):
            active[idx[~invertible]] = False
            idx = idx[invertible]
            X_a = X_a[:, invertible]
            X2_a = X2_a[:, invertible]
            p_a = p_a[:, invertible]
            w_a = w_a[:, invertible]
            h00_a = h00_a[invertible]
            h01_a = h01_a[invertible]
            h11_a = h11_a[invertible]
            det_a = det_a[invertible]

        h_diag = (
            w_a
            * (
                h11_a[None, :]
                - 2.0 * h01_a[None, :] * X_a
                + h00_a[None, :] * X2_a
            )
            / det_a[None, :]
        )
        r_firth = (y_col - p_a) + h_diag * (0.5 - p_a)
        g0 = np.sum(r_firth, axis=0)
        g1 = np.sum(X_a * r_firth, axis=0)

        da = (h11_a * g0 - h01_a * g1) / det_a
        db = (-h01_a * g0 + h00_a * g1) / det_a

        step_norm = np.maximum(np.abs(da), np.abs(db))
        over = step_norm > max_step
        if np.any(over):
            scale = max_step / step_norm[over]
            da[over] *= scale
            db[over] *= scale

        cand_a = a[idx] + da
        cand_b = b[idx] + db
        cand_eta = cand_a[None, :] + X_a * cand_b[None, :]
        cand_p = expit(cand_eta)
        cand_w = cand_p * (1.0 - cand_p)
        c_h00 = np.sum(cand_w, axis=0)
        c_h01 = np.sum(cand_w * X_a, axis=0)
        c_h11 = np.sum(cand_w * X2_a, axis=0)
        c_det = c_h00 * c_h11 - c_h01 * c_h01
        cand_ll = np.sum(y_col * cand_eta - np.logaddexp(0.0, cand_eta), axis=0)
        cand_valid = np.isfinite(c_det) & (c_det > 1e-300)
        cand_ell = np.full_like(cand_ll, -np.inf)
        if np.any(cand_valid):
            cand_ell[cand_valid] = cand_ll[cand_valid] + 0.5 * np.log(
                c_det[cand_valid]
            )

        worse = (~np.isfinite(cand_ell)) | (cand_ell < curr_ell[idx] - 1e-12)
        if np.any(worse):
            step = np.ones_like(da)
            for _ in range(16):
                w_sub = np.flatnonzero(worse)
                if w_sub.size == 0:
                    break
                step[w_sub] *= 0.5
                ca_sub = a[idx[w_sub]] + step[w_sub] * da[w_sub]
                cb_sub = b[idx[w_sub]] + step[w_sub] * db[w_sub]
                X_sub = X_a[:, w_sub]
                X2_sub = X2_a[:, w_sub]
                ceta_sub = ca_sub[None, :] + X_sub * cb_sub[None, :]
                cp_sub = expit(ceta_sub)
                cw_sub = cp_sub * (1.0 - cp_sub)
                ch00_sub = np.sum(cw_sub, axis=0)
                ch01_sub = np.sum(cw_sub * X_sub, axis=0)
                ch11_sub = np.sum(cw_sub * X2_sub, axis=0)
                cdet_sub = ch00_sub * ch11_sub - ch01_sub * ch01_sub
                cll_sub = np.sum(
                    y_col * ceta_sub - np.logaddexp(0.0, ceta_sub), axis=0
                )
                cval_sub = np.isfinite(cdet_sub) & (cdet_sub > 1e-300)
                cell_sub = np.full_like(cll_sub, -np.inf)
                if np.any(cval_sub):
                    cell_sub[cval_sub] = cll_sub[cval_sub] + 0.5 * np.log(
                        cdet_sub[cval_sub]
                    )

                cand_a[w_sub] = ca_sub
                cand_b[w_sub] = cb_sub
                cand_p[:, w_sub] = cp_sub
                cand_w[:, w_sub] = cw_sub
                c_h00[w_sub] = ch00_sub
                c_h01[w_sub] = ch01_sub
                c_h11[w_sub] = ch11_sub
                c_det[w_sub] = cdet_sub
                cand_ell[w_sub] = cell_sub
                worse[w_sub] = (~np.isfinite(cell_sub)) | (
                    cell_sub < curr_ell[idx[w_sub]] - 1e-12
                )
            da = step * da
            db = step * db

        accept = np.isfinite(cand_ell) & (cand_ell >= curr_ell[idx] - 1e-12)
        if np.any(accept):
            if all_active and bool(np.all(invertible)) and bool(np.all(accept)):
                a = cand_a
                b = cand_b
                p_hat = cand_p
                w = cand_w
                h00 = c_h00
                h01 = c_h01
                h11 = c_h11
                det = c_det
                curr_ell = np.maximum(curr_ell, cand_ell)
            else:
                acc_idx = idx[accept]
                a[acc_idx] = cand_a[accept]
                b[acc_idx] = cand_b[accept]
                p_hat[:, acc_idx] = cand_p[:, accept]
                w[:, acc_idx] = cand_w[:, accept]
                h00[acc_idx] = c_h00[accept]
                h01[acc_idx] = c_h01[accept]
                h11[acc_idx] = c_h11[accept]
                det[acc_idx] = c_det[accept]
                curr_ell[acc_idx] = np.maximum(
                    curr_ell[acc_idx], cand_ell[accept]
                )

        max_delta = np.maximum(np.abs(da), np.abs(db))
        done = (~accept) | (max_delta < tol)
        if np.any(done):
            active[idx[done]] = False

    rig = (curr_ell - ell_null) / (float(n) * H0)
    return np.clip(rig, 0.0, 1.0)


def _fit_univariate_firth_rig_std(
    X_v: np.ndarray,
    y: np.ndarray,
    X2_v: np.ndarray | None = None,
    max_iter: int = 15,
    tol: float = 1e-8,
) -> np.ndarray:
    """Fit 1-df Firth penalized logistic RIG on standardized non-constant features."""
    n, p_v = X_v.shape
    p0 = float(np.mean(y))
    if p0 <= 0.0 or p0 >= 1.0 or p_v == 0:
        return np.zeros(p_v, dtype=np.float64)

    H0 = float(_binary_entropy(p0))
    if H0 <= 0.0:
        return np.zeros(p_v, dtype=np.float64)

    if X2_v is None:
        X2_v = X_v * X_v

    max_block_elems = 1_500_000
    if n * p_v <= max_block_elems:
        return _fit_univariate_firth_rig_block(
            X_v, X2_v, y, p0=p0, H0=H0, max_iter=max_iter, tol=tol
        )

    block_cols = max(1, max_block_elems // n)
    out = np.empty(p_v, dtype=np.float64)
    for start in range(0, p_v, block_cols):
        end = min(start + block_cols, p_v)
        out[start:end] = _fit_univariate_firth_rig_block(
            X_v[:, start:end],
            X2_v[:, start:end],
            y,
            p0=p0,
            H0=H0,
            max_iter=max_iter,
            tol=tol,
        )
    return out


def _fit_continuous_firth_rig_permutations_threaded(
    X_v: np.ndarray,
    Y_arr: np.ndarray,
    max_iter: int = 12,
    tol: float = 1e-6,
) -> np.ndarray:
    """Exact Firth IRLS across ``B`` permutations via cache-blocked multithreading."""
    n, p_v = X_v.shape
    B = Y_arr.shape[1]
    out = np.zeros((p_v, B), dtype=np.float64)
    if p_v == 0 or B == 0:
        return out

    y_sums = np.sum(Y_arr, axis=0)
    p0s = y_sums / float(n)
    H0s = np.asarray(_binary_entropy(p0s), dtype=np.float64)
    y_valid = (p0s > 0.0) & (p0s < 1.0) & (H0s > 0.0)
    if not np.any(y_valid):
        return out

    X2_v = X_v * X_v
    X3_v = X2_v * X_v
    skew_mean = np.sum(X3_v, axis=0) / float(n)
    max_abs_x = np.max(np.abs(X_v), axis=0)
    XY_all = X_v.T @ Y_arr

    p_nulls = (y_sums + 1.0) / (float(n) + 2.0)
    a_nulls = np.log(p_nulls / (1.0 - p_nulls))
    w_nulls = p_nulls * (1.0 - p_nulls)
    ell_nulls = (
        y_sums * a_nulls
        - float(n) * np.logaddexp(0.0, a_nulls)
        + float(np.log(float(n)))
        + np.log(w_nulls)
    )

    block_cols = 16
    max_step = 5.0

    def _solve_perm_range(b_start: int, b_end: int) -> None:
        for c0 in range(0, p_v, block_cols):
            c1 = min(c0 + block_cols, p_v)
            Xv = X_v[:, c0:c1]
            X2v = X2_v[:, c0:c1]
            X3v = X3_v[:, c0:c1]
            sk = skew_mean[c0:c1]
            mx = max_abs_x[c0:c1]
            k = c1 - c0

            for b_idx in range(b_start, b_end):
                if not y_valid[b_idx]:
                    continue
                y_sum = float(y_sums[b_idx])
                p0 = float(p0s[b_idx])
                H0 = float(H0s[b_idx])
                p_null = float(p_nulls[b_idx])
                a_null = float(a_nulls[b_idx])
                w_null = float(w_nulls[b_idx])
                ell_null = float(ell_nulls[b_idx])
                xy = XY_all[c0:c1, b_idx]

                db = (xy + (0.5 - p_null) * sk) / (float(n) * w_null)
                safe = np.isfinite(db) & (np.abs(db) <= max_step)
                a = np.full(k, a_null, dtype=np.float64)
                b = np.where(safe, db, 0.0)
                converged = np.abs(db) < tol

                for _ in range(1, max_iter):
                    if bool(np.all(converged | (~safe))):
                        break
                    eta_bound = np.abs(a) + mx * np.abs(b)
                    safe &= np.isfinite(eta_bound) & (eta_bound < 28.0)
                    if not np.any(safe & (~converged)):
                        break

                    eta = a[None, :] + Xv * b[None, :]
                    e = np.exp(np.clip(eta, -35.0, 35.0))
                    op = 1.0 + e
                    p_hat = e / op
                    w = p_hat * (1.0 - p_hat)
                    h00 = np.sum(w, axis=0)
                    h01 = np.sum(w * Xv, axis=0)
                    h11 = np.sum(w * X2v, axis=0)
                    det = h00 * h11 - h01 * h01
                    safe &= np.isfinite(det) & (det > 1e-12)
                    det_safe = np.where(safe, det, 1.0)

                    q = w * (0.5 - p_hat)
                    q0 = np.sum(q, axis=0)
                    q1 = np.sum(q * Xv, axis=0)
                    q2 = np.sum(q * X2v, axis=0)
                    q3 = np.sum(q * X3v, axis=0)

                    g0 = (y_sum - np.sum(p_hat, axis=0)) + (
                        h11 * q0 - 2.0 * h01 * q1 + h00 * q2
                    ) / det_safe
                    g1 = (xy - np.sum(p_hat * Xv, axis=0)) + (
                        h11 * q1 - 2.0 * h01 * q2 + h00 * q3
                    ) / det_safe

                    da = (h11 * g0 - h01 * g1) / det_safe
                    db = (-h01 * g0 + h00 * g1) / det_safe
                    step_norm = np.maximum(np.abs(da), np.abs(db))
                    safe &= np.isfinite(step_norm) & (step_norm <= max_step)

                    upd = safe & (~converged)
                    a = np.where(upd, a + da, a)
                    b = np.where(upd, b + db, b)
                    converged = converged | (upd & (step_norm < tol))

                eta_bound = np.abs(a) + mx * np.abs(b)
                fast_ok = safe & converged & (eta_bound < 28.0)

                rig_blk = np.empty(k, dtype=np.float64)
                if np.any(fast_ok):
                    eta = a[None, :] + Xv * b[None, :]
                    e = np.exp(np.clip(eta, -35.0, 35.0))
                    op = 1.0 + e
                    p_hat = e / op
                    w = p_hat * (1.0 - p_hat)
                    h00 = np.sum(w, axis=0)
                    h01 = np.sum(w * Xv, axis=0)
                    h11 = np.sum(w * X2v, axis=0)
                    det = h00 * h11 - h01 * h01
                    ll = a * y_sum + b * xy - np.sum(np.log(op), axis=0)
                    ell = np.where(
                        np.isfinite(det) & (det > 1e-300),
                        ll + 0.5 * np.log(np.maximum(det, 1e-300)),
                        -np.inf,
                    )
                    fast_ok &= np.isfinite(ell) & (ell >= ell_null - 1e-12)
                    rig_blk = np.clip((ell - ell_null) / (float(n) * H0), 0.0, 1.0)

                if not bool(np.all(fast_ok)):
                    fb = np.flatnonzero(~fast_ok)
                    rig_blk[fb] = _fit_univariate_firth_rig_block(
                        Xv[:, fb],
                        X2v[:, fb],
                        Y_arr[:, b_idx],
                        p0=p0,
                        H0=H0,
                        max_iter=max_iter,
                        tol=tol,
                    )
                out[c0:c1, b_idx] = rig_blk

    n_workers = min(8, os.cpu_count() or 1, B)
    if n_workers <= 1 or (p_v * B < 64):
        _solve_perm_range(0, B)
    else:
        bounds = [
            (i * B // n_workers, (i + 1) * B // n_workers)
            for i in range(n_workers)
        ]
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(_solve_perm_range, s, e)
                for s, e in bounds
                if s < e
            ]
            for fut in futures:
                fut.result()

    return out


def compute_firth_rig(
    X: np.ndarray,
    y_bin: np.ndarray,
    max_iter: int = 15,
    tol: float = 1e-8,
) -> np.ndarray:
    """Compute exact 1-df Firth-penalized univariate logistic regression RIG.

    Uses Jeffreys-prior penalized logistic regression
    ``ell*(a, b) = ell(a, b) + 0.5 * log det I(a, b)`` with exact closed-form
    Haldane-Anscombe ``+0.5``-cell evaluation for two-valued binary features and
    monotonic Fisher-scoring IRLS for continuous features.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n, p)``.
    y_bin : np.ndarray
        Binary target vector of shape ``(n,)`` with values in ``{0, 1}``.
    max_iter : int, default=15
        Maximum Firth IRLS iterations.
    tol : float, default=1e-8
        Convergence tolerance on maximum absolute parameter update.

    Returns
    -------
    np.ndarray
        Firth-penalized RIG scores of shape ``(p,)`` in ``[0.0, 1.0]``.
    """
    X_std, valid = _standardize_columns_unit_var(X)
    y_arr = np.asarray(y_bin, dtype=np.float64)
    n, p = X_std.shape

    if y_arr.ndim != 1 or y_arr.shape[0] != n:
        raise ValueError(
            f"Expected 1D y_bin of length {n}, got shape {y_arr.shape}."
        )

    out = np.zeros(p, dtype=np.float64)
    if not np.any(valid):
        return out

    valid_idx = np.flatnonzero(valid)
    X_v = X_std[:, valid_idx]
    is_bin, is_max, _ = _detect_binary_columns(X_v)

    if np.any(is_bin):
        bin_global = valid_idx[is_bin]
        B_01 = is_max[:, is_bin].astype(np.float64)
        out[bin_global] = _fit_binary_firth_rig_closed_form(
            B_01, y_arr[:, None]
        )[:, 0]

    if np.any(~is_bin):
        cont_global = valid_idx[~is_bin]
        out[cont_global] = _fit_univariate_firth_rig_std(
            X_v[:, ~is_bin], y_arr, max_iter=max_iter, tol=tol
        )

    return out


def compute_sqrt_firth_rig(
    X: np.ndarray,
    y_bin: np.ndarray,
    **kwargs,
) -> np.ndarray:
    """Compute variance-stabilized ``sqrt(RIG_firth)`` for binary targets."""
    return np.sqrt(np.maximum(0.0, compute_firth_rig(X, y_bin, **kwargs)))


def compute_rank_sqrt_firth_rig(
    X: np.ndarray,
    y_bin: np.ndarray,
    **kwargs,
) -> np.ndarray:
    """Compute monotone-consistent ``sqrt(RIG_firth)`` on rank-normal features."""
    Z = rank_normal_transform(X)
    return compute_sqrt_firth_rig(Z, y_bin, **kwargs)


def _fit_univariate_mle_rig_block(
    X_v: np.ndarray,
    y: np.ndarray,
    p0: float,
    H0: float,
    max_iter: int = 12,
    tol: float = 1e-8,
) -> np.ndarray:
    """Core vectorized 2x2 Newton-Raphson IRLS solver for unpenalized MLE RIG."""
    n, p_v = X_v.shape
    y_col = y[:, None]
    a = np.full(p_v, np.log(p0 / (1.0 - p0)), dtype=np.float64)
    b = np.zeros(p_v, dtype=np.float64)

    curr_nll = np.full(p_v, n * H0, dtype=np.float64)
    eta = np.broadcast_to(a[None, :], (n, p_v)).copy()
    active = np.ones(p_v, dtype=bool)

    for _ in range(max_iter):
        if not np.any(active):
            break

        all_active = bool(np.all(active))
        if all_active:
            idx = np.arange(p_v)
            X_a = X_v
            eta_a = eta
        else:
            idx = np.flatnonzero(active)
            X_a = X_v[:, idx]
            eta_a = eta[:, idx]

        p_hat = expit(eta_a)
        resid = y_col - p_hat
        g0 = np.sum(resid, axis=0)
        g1 = np.sum(X_a * resid, axis=0)

        w = p_hat * (1.0 - p_hat)
        h00 = np.sum(w, axis=0)
        wX = w * X_a
        h01 = np.sum(wX, axis=0)
        h11 = np.sum(wX * X_a, axis=0)

        det = h00 * h11 - h01 * h01
        invertible = det > 1e-15
        if not np.any(invertible):
            break

        if not np.all(invertible):
            active[idx[~invertible]] = False
            idx = idx[invertible]
            X_a = X_a[:, invertible]
            g0 = g0[invertible]
            g1 = g1[invertible]
            h00 = h00[invertible]
            h01 = h01[invertible]
            h11 = h11[invertible]
            det = det[invertible]

        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det

        cand_a = a[idx] + da
        cand_b = b[idx] + db
        cand_eta = cand_a[None, :] + X_a * cand_b[None, :]
        cand_nll = np.sum(np.logaddexp(0.0, cand_eta) - y_col * cand_eta, axis=0)

        worse = cand_nll > curr_nll[idx] + 1e-12
        if np.any(worse):
            step = np.ones_like(da)
            for _ in range(10):
                w_sub = np.flatnonzero(worse)
                if w_sub.size == 0:
                    break
                step[w_sub] *= 0.5
                ca_sub = a[idx[w_sub]] + step[w_sub] * da[w_sub]
                cb_sub = b[idx[w_sub]] + step[w_sub] * db[w_sub]
                ceta_sub = ca_sub[None, :] + X_a[:, w_sub] * cb_sub[None, :]
                cnll_sub = np.sum(
                    np.logaddexp(0.0, ceta_sub) - y_col * ceta_sub, axis=0
                )
                cand_a[w_sub] = ca_sub
                cand_b[w_sub] = cb_sub
                cand_eta[:, w_sub] = ceta_sub
                cand_nll[w_sub] = cnll_sub
                worse[w_sub] = cnll_sub > curr_nll[idx[w_sub]] + 1e-12
            da = step * da
            db = step * db

        accept = cand_nll <= curr_nll[idx] + 1e-12
        if np.any(accept):
            if all_active and bool(np.all(invertible)) and bool(np.all(accept)):
                a = cand_a
                b = cand_b
                eta = cand_eta
                curr_nll = np.minimum(curr_nll, cand_nll)
            else:
                acc_idx = idx[accept]
                a[acc_idx] = cand_a[accept]
                b[acc_idx] = cand_b[accept]
                eta[:, acc_idx] = cand_eta[:, accept]
                curr_nll[acc_idx] = np.minimum(curr_nll[acc_idx], cand_nll[accept])

        max_delta = np.maximum(np.abs(da), np.abs(db))
        done = (~accept) | (max_delta < tol)
        if np.any(done):
            active[idx[done]] = False

    rig = 1.0 - (curr_nll / float(n)) / H0
    return np.clip(rig, 0.0, 1.0)


def _fit_univariate_mle_rig_std(
    X_v: np.ndarray,
    y: np.ndarray,
    max_iter: int = 12,
    tol: float = 1e-8,
) -> np.ndarray:
    """Fit unpenalized 1-df logistic regression RIG on standardized features."""
    n, p_v = X_v.shape
    p0 = float(np.mean(y))
    if p0 <= 0.0 or p0 >= 1.0 or p_v == 0:
        return np.zeros(p_v, dtype=np.float64)

    H0 = float(_binary_entropy(p0))
    if H0 <= 0.0:
        return np.zeros(p_v, dtype=np.float64)

    max_block_elems = 2_000_000
    if n * p_v <= max_block_elems:
        return _fit_univariate_mle_rig_block(
            X_v, y, p0=p0, H0=H0, max_iter=max_iter, tol=tol
        )

    block_cols = max(1, max_block_elems // n)
    out = np.empty(p_v, dtype=np.float64)
    for start in range(0, p_v, block_cols):
        end = min(start + block_cols, p_v)
        out[start:end] = _fit_univariate_mle_rig_block(
            X_v[:, start:end], y, p0=p0, H0=H0, max_iter=max_iter, tol=tol
        )
    return out


def compute_mle_rig(
    X: np.ndarray,
    y_bin: np.ndarray,
    max_iter: int = 12,
    tol: float = 1e-8,
) -> np.ndarray:
    """Compute unpenalized 1-df univariate logistic regression MLE RIG."""
    X_std, valid = _standardize_columns_unit_var(X)
    y_arr = np.asarray(y_bin, dtype=np.float64)
    n, p = X_std.shape

    if y_arr.ndim != 1 or y_arr.shape[0] != n:
        raise ValueError(
            f"Expected 1D y_bin of length {n}, got shape {y_arr.shape}."
        )

    out = np.zeros(p, dtype=np.float64)
    if not np.any(valid):
        return out

    out[valid] = _fit_univariate_mle_rig_std(
        X_std[:, valid], y_arr, max_iter=max_iter, tol=tol
    )
    return out


def compute_sqrt_mle_rig(
    X: np.ndarray,
    y_bin: np.ndarray,
    **kwargs,
) -> np.ndarray:
    """Compute unpenalized variance-stabilized ``sqrt(RIG_mle)``."""
    return np.sqrt(np.maximum(0.0, compute_mle_rig(X, y_bin, **kwargs)))


def compute_abs_pearson(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute vectorized absolute Pearson correlation ``|r|``.

    Supports both a 1D target ``y`` of shape ``(n,)`` and a 2D target matrix
    ``Y_perm`` of shape ``(n, B)``. Constant features or targets return ``0.0``.
    """
    X_unit, _ = _standardize_features_unit_norm(X)
    y_arr = np.asarray(y, dtype=np.float64)

    n, p = X_unit.shape
    if y_arr.ndim == 1:
        if y_arr.shape[0] != n:
            raise ValueError(
                f"Sample count mismatch: X has {n} rows, y has {y_arr.shape[0]}."
            )
        yc = y_arr - np.mean(y_arr)
        y_norm = float(np.sqrt(np.dot(yc, yc)))
        if np.ptp(y_arr) == 0.0 or y_norm == 0.0:
            return np.zeros(p, dtype=np.float64)
        r = X_unit.T @ (yc / y_norm)
        return np.clip(np.abs(r), 0.0, 1.0)

    if y_arr.ndim == 2:
        if y_arr.shape[0] != n:
            raise ValueError(
                f"Sample count mismatch: X has {n} rows, y has {y_arr.shape[0]}."
            )
        yc = y_arr - np.mean(y_arr, axis=0, keepdims=True)
        y_norm = np.sqrt(np.sum(yc * yc, axis=0))
        y_valid = (np.ptp(y_arr, axis=0) > 0.0) & (y_norm > 0.0)

        Y_unit = np.zeros_like(yc)
        if np.any(y_valid):
            Y_unit[:, y_valid] = yc[:, y_valid] / y_norm[y_valid]
        R = X_unit.T @ Y_unit
        return np.clip(np.abs(R), 0.0, 1.0)

    raise ValueError(f"Expected 1D or 2D array for y, got shape {y_arr.shape}.")


def compute_abs_spearman(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute vectorized absolute Spearman rank correlation ``|r_s|``.

    Rank-transforms columns of ``X`` once and ``y`` (1D or column-wise for 2D
    ``Y_perm``) once, then evaluates exact correlations via a single BLAS
    matrix multiplication. Constant columns or targets safely return ``0.0``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}.")
    n, p = X_arr.shape
    if n == 0:
        raise ValueError("X must have at least one sample.")

    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D array for y, got shape {y_arr.shape}.")
    if y_arr.shape[0] != n:
        raise ValueError(
            f"Sample count mismatch: X has {n} rows, y has {y_arr.shape[0]}."
        )

    if p == 0:
        return (
            np.empty(0, dtype=np.float64)
            if y_arr.ndim == 1
            else np.empty((0, y_arr.shape[1]), dtype=np.float64)
        )

    X_rank = rankdata(X_arr, method="average", axis=0)
    if y_arr.ndim == 1:
        y_rank = rankdata(y_arr, method="average")
    else:
        y_rank = rankdata(y_arr, method="average", axis=0)
    return compute_abs_pearson(X_rank, y_rank)


def compute_r2(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute exact univariate ``R^2 = |r|^2`` for 1D ``y`` or 2D ``Y_perm``."""
    r = compute_abs_pearson(X, y)
    return r * r
