# phenogate

**Variance-Stabilized (VST) Null-Envelope Feature Clustering & Outlier-Preserving Selection for Tabular AutoML.**

`phenogate` provides `VSTClusterSelector`, a `scikit-learn`-compatible transformer designed for collinear tabular feature matrices (e.g., Automated Feature Engineering pipelines). It resolves the classic trade-off between **cluster-centroid variance reduction** (which suppresses winner's-curse noise among redundant clones) and **outlier preservation** (which rescues genuine nonlinear or interaction "needles" embedded inside correlated clusters).

## Key Components

1. **Rank-Based Ledoit-Wolf Consensus Clustering (`phenogate.clustering`)**
   - Inverse-normal (van der Waerden) rank transformation invariant to monotone marginal transforms (`log`, power, quantile binning) and heavy tails.
   - Exact $O(np^2)$ vectorized Ledoit-Wolf shrinkage correlation matrix.
   - Subsampled co-association consensus hierarchical clustering with cluster medoid and sign-alignment recovery.
2. **Monotone-Consistent Variance-Stabilized Scoring (`phenogate.scoring`)**
   - **Binary tasks (`rank_sqrt_firth_rig`):** Vectorized 1-df Firth (Jeffreys-prior) penalized logistic Relative Information Gain on the square-root VST scale, with closed-form Haldane-Anscombe $+0.5$-cell computation for binary indicators and monotonic line-search Fisher-scoring IRLS for continuous features. Prevents separation spikes on rare binary flags.
   - **Regression tasks (`abs_spearman`):** Vectorized absolute Spearman rank correlation $|r_s|$.
3. **Hybrid $Y$-Permutation Null-Envelope Gating (`phenogate.permutation`)**
   - Computes per-cluster intracluster spread $\Delta_c = \max_{j \in C} S_j - \bar{S}_C$ against its empirical $(1 - \alpha)$ permutation null envelope $\Delta_{1-\alpha, c}$.
   - Uses exact closed-form Firth permutations for binary indicators, threaded exact Firth IRLS for high-leverage continuous columns, and fast 2nd-order Rao-score BLAS matmuls for regular columns.
4. **Leak-Free `scikit-learn` Estimator (`phenogate.selector.VSTClusterSelector`)**
   - Unflagged clusters emit a single sign-aligned, train-standardized cluster centroid.
   - Flagged clusters promote the winning outlier feature unshrunk alongside the residual sign-aligned centroid of $C \setminus \{\text{top}\}$ (configurable via `emit_residual_centroid`).
   - Full `scikit-learn` `Pipeline`, `GridSearchCV`, `set_output(transform="pandas")`, `get_feature_names_out`, and `joblib` / `pickle` compatibility.

## Installation

```bash
pip install phenogate
```

For development and tests:

```bash
pip install -e ".[dev]"
pytest
```

## Quick Start

```python
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from phenogate import VSTClusterSelector

pipe = Pipeline([
    ("gate", VSTClusterSelector(alpha=0.05, n_permutations=300, random_state=42)),
    ("model", RidgeCV()),
])
pipe.fit(X_train, y_train)
preds = pipe.predict(X_test)

# Inspect discovered clusters and gating decisions (requires pandas)
report_df = pipe.named_steps["gate"].summary_frame()
```

## Pandas Output Integration

```python
selector = VSTClusterSelector(random_state=42).set_output(transform="pandas")
X_gated = selector.fit_transform(X_train_df, y_train)
# Columns follow: c00_centroid, c03_outlier__<feature_name>, c03_resid_centroid
```

## License

MIT
