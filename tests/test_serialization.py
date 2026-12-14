"""Serialization (joblib / pickle), clone, and deterministic random_state tests."""

from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from phenogate import VSTClusterSelector


def _make_mixed_dataset(seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 250
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    needle = ((z2 > np.quantile(z2, 0.85)) & (z1 > np.quantile(z1, 0.50))).astype(float)
    df = pd.DataFrame(
        {
            "f_a0": z1 + 0.15 * rng.standard_normal(n),
            "f_a1": z1 + 0.15 * rng.standard_normal(n),
            "f_a2": -z1 + 0.15 * rng.standard_normal(n),
            "f_b0": z2 + 0.15 * rng.standard_normal(n),
            "f_b1": z2 + 0.15 * rng.standard_normal(n),
            "f_needle": z2 + 0.2 * rng.standard_normal(n) + 1.8 * needle,
        }
    )
    y_reg = 0.5 * z1 + 0.2 * z2 + 2.5 * needle + 0.3 * rng.standard_normal(n)
    y_bin = (y_reg > np.median(y_reg)).astype(int)
    return df, y_reg, y_bin


def test_pickle_and_joblib_roundtrip(tmp_path: Path) -> None:
    """Fitted VSTClusterSelector survives pickle and joblib roundtrips identically."""
    df, y_reg, y_bin = _make_mixed_dataset(seed=7)
    X_tr, X_te = df.iloc[:180], df.iloc[180:]

    for task, y in (("regression", y_reg), ("binary", y_bin)):
        sel = VSTClusterSelector(
            task=task,
            n_permutations=40,
            consensus_subsamples=15,
            random_state=123,
        ).set_output(transform="pandas")
        sel.fit(X_tr, y[:180])
        expected_out = sel.transform(X_te)
        expected_names = sel.get_feature_names_out()

        # Pickle roundtrip
        sel_pkl = pickle.loads(pickle.dumps(sel))
        pkl_out = sel_pkl.transform(X_te)
        assert isinstance(pkl_out, pd.DataFrame)
        assert list(pkl_out.columns) == list(expected_names)
        assert np.allclose(pkl_out.to_numpy(), expected_out.to_numpy(), atol=0.0)
        assert sel_pkl.k_eff_ == sel.k_eff_
        assert sel_pkl.cluster_report_ == sel.cluster_report_
        assert np.array_equal(sel_pkl.medoids_, sel.medoids_)
        assert np.array_equal(sel_pkl.signs_, sel.signs_)

        # Joblib roundtrip
        out_path = tmp_path / f"selector_{task}.joblib"
        joblib.dump(sel, out_path)
        sel_jbl = joblib.load(out_path)
        jbl_out = sel_jbl.transform(X_te)
        assert isinstance(jbl_out, pd.DataFrame)
        assert list(jbl_out.columns) == list(expected_names)
        assert np.allclose(jbl_out.to_numpy(), expected_out.to_numpy(), atol=0.0)
        assert sel_jbl.k_eff_ == sel.k_eff_
        assert sel_jbl.cluster_report_ == sel.cluster_report_


def test_deterministic_random_state_and_clone() -> None:
    """Identical random_state (int or RandomState) yields bit-identical results."""
    df, y_reg, y_bin = _make_mixed_dataset(seed=19)
    X = df.to_numpy()

    for y in (y_reg, y_bin):
        s1 = VSTClusterSelector(
            n_permutations=50, consensus_subsamples=20, random_state=777
        )
        s2 = clone(s1)
        out1 = s1.fit_transform(X, y)
        out2 = s2.fit_transform(X, y)

        assert s1.task_ == s2.task_
        assert s1.k_eff_ == s2.k_eff_
        assert list(s1.get_feature_names_out()) == list(s2.get_feature_names_out())
        assert s1.cluster_report_ == s2.cluster_report_
        assert np.array_equal(out1, out2)

    # Seeded np.random.RandomState reproducibility
    s_rs1 = VSTClusterSelector(
        n_permutations=40,
        consensus_subsamples=15,
        random_state=np.random.RandomState(99),
    )
    s_rs2 = VSTClusterSelector(
        n_permutations=40,
        consensus_subsamples=15,
        random_state=np.random.RandomState(99),
    )
    assert np.array_equal(s_rs1.fit_transform(X, y_reg), s_rs2.fit_transform(X, y_reg))
