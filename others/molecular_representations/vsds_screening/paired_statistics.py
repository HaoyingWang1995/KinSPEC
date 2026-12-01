"""Exact paired signed-rank tests with tied ranks and Holm adjustment."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

DECIMALS = 12


def test_differences(d):
    # Remove true/numerical zero differences before ranking absolute values.
    # Doubled average ranks are integers even when absolute differences tie.
    rounded = np.round(d, DECIMALS)
    nonzero = rounded[rounded != 0]
    n = len(nonzero)
    weights = np.rint(2 * rankdata(np.abs(nonzero), method='average')).astype(int)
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
    p = min(1., (2 * tail_count) / (1 << n))
    walsh_i, walsh_j = np.triu_indices(len(d))
    return dict(n_positive=int((rounded > 0).sum()), n_negative=int((rounded < 0).sum()),
                n_zero=len(d)-n, n_nonzero=n,
                n_nonzero_in_abs_rank_ties=int(pd.Series(weights).duplicated(keep=False).sum()),
                W_plus=plus/2, W_minus=minus/2, W_min=limit/2,
                rank_biserial=(plus-minus)/(plus+minus) if n else 0.,
                median_paired_delta=float(np.median(d)), mean_paired_delta=float(np.mean(d)),
                hodges_lehmann_delta=float(np.median((d[walsh_i]+d[walsh_j])/2)),
                p_two_sided_raw=p)


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind='stable')
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p),0,-1)))
    return adjusted


