"""KinSPEC ranking metrics and conditional signed-rank tests used in Table S32."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

DECIMALS = 12


def auroc(y, score):
    return roc_auc_score(y, score) if np.unique(y).size == 2 else np.nan


def rank_metrics(y, score):
    n = len(y)
    a = int(y.sum())
    order = np.argsort(score)[::-1]  # Reference uses the NumPy default tie ordering.
    ranked = y[order]
    ef = []
    for p in (1, 5, 10):
        top = max(1, int(n * p / 100))
        ef.append((ranked[:top].sum() / top) / (a / n) if a else 0.0)
    if a == 0:
        bedroc = 0.0
    elif a == n:
        bedroc = np.nan
    else:

        def rie(ranks):
            c = (1 - np.exp(-80.5)) / 80.5
            return np.exp(-80.5 * ((ranks - 0.5) / n)).mean() / c

        observed = rie(np.flatnonzero(ranked == 1) + 1)
        best = rie(np.arange(1, a + 1))
        worst = rie(np.arange(n - a + 1, n + 1))
        bedroc = (observed - worst) / (best - worst)
    return dict(
        n_pairs=n,
        n_active=a,
        n_inactive=n - a,
        AUROC=auroc(y, score),
        BEDROC=bedroc,
        EF1=ef[0],
        EF5=ef[1],
        EF10=ef[2],
    )


def test_differences(d):
    # Remove true/numerical zero differences before ranking absolute values.
    # Doubled average ranks are integers even when absolute differences tie.
    rounded = np.round(d, DECIMALS)
    nonzero = rounded[rounded != 0]
    n = len(nonzero)
    weights = np.rint(2 * rankdata(np.abs(nonzero), method="average")).astype(int)
    plus = int(weights[nonzero > 0].sum())
    minus = int(weights[nonzero < 0].sum())
    limit = min(plus, minus)
    # Count sign assignments exactly with arbitrary-precision integers. Only
    # sums up to the observed smaller rank sum contribute to this tail.
    ways = np.zeros(limit + 1, dtype=object)
    ways[0] = 1
    for w in weights:
        if w <= limit:
            ways[w:] = ways[w:] + ways[:-w]
    tail_count = sum(ways)
    p = min(1.0, (2 * tail_count) / (1 << n))
    walsh_i, walsh_j = np.triu_indices(len(d))
    return dict(
        n_positive=int((rounded > 0).sum()),
        n_negative=int((rounded < 0).sum()),
        n_zero=len(d) - n,
        n_nonzero=n,
        n_nonzero_in_abs_rank_ties=int(pd.Series(weights).duplicated(keep=False).sum()),
        W_plus=plus / 2,
        W_minus=minus / 2,
        W_min=limit / 2,
        rank_biserial=(plus - minus) / (plus + minus) if n else 0.0,
        median_paired_delta=float(np.median(d)),
        mean_paired_delta=float(np.mean(d)),
        hodges_lehmann_delta=float(np.median((d[walsh_i] + d[walsh_j]) / 2)),
        p_two_sided_raw=p,
    )


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return adjusted
