"""Allocate protein-MCA contributions using the changed categories of each reference kinase."""

import numpy as np


def signed_inputs(t, refs, W, latent, ref_latent, phi, groups=None):
    # Algebraic regrouping of reference_rescale / selection_totals(selection="all").
    # Work only on changed binary inputs and combine repeats of identical reference encodings.
    sums = np.zeros(len(t))
    residual = 0.0
    maxdiff = 0.0
    largest_error = 0.0
    if groups is None:
        groups = np.arange(len(phi))
        weights = phi
    else:
        weights = np.zeros((len(refs), phi.shape[1]))
        np.add.at(weights, groups, phi)
        groups = np.unique(groups)
    for i in groups:
        change = np.flatnonzero(t != refs[i])
        delta = t[change].astype(float) - refs[i, change]
        terms = W[change] * delta[:, None]
        denom = terms.sum(axis=0, dtype=np.float64)
        forward = latent.astype(float) - ref_latent[i].astype(float)
        np.testing.assert_allclose(denom, forward, rtol=2e-5, atol=2e-6)
        maxdiff = max(maxdiff, float(np.max(abs(denom - forward))))
        ratios = np.divide(
            weights[i], denom, out=np.zeros_like(denom), where=denom != 0
        )
        contrib = terms @ ratios
        missing = weights[i][denom == 0].sum()
        residual += missing
        sums[change] += contrib
        err = abs(contrib.sum() + missing - weights[i].sum())
        if err > 1e-8 * (1 + abs(contrib).sum()):
            raise ValueError(("allocation conservation", i, err))
        largest_error = max(largest_error, err)
    return sums / len(phi), dict(
        unallocated=residual / len(phi),
        max_forward_error=maxdiff,
        max_signed_conservation_error=largest_error,
    )
