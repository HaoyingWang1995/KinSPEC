"""Conservation tests using the shared 100,000 region-stratified permutations from Method S7.5."""

from collections import Counter

import numpy as np
import pandas as pd

N_PERM = 100_000


def region_permutation(sites, weights):
    """Apply the same within-region permutation to the site conservation scores for every structure."""
    x = sites.mean_five_group_agreement.to_numpy()
    rng = np.random.default_rng(42)
    actual = x @ weights
    regions = list(sites.groupby("Functional_region").indices.values())
    exceed = np.zeros(weights.shape[1], dtype=int)
    for _ in range(N_PERM // 1000):
        copies = np.tile(x, (1000, 1))
        for indices in regions:
            if len(indices) > 1:
                order = rng.random((1000, len(indices))).argsort(axis=1)
                copies[:, indices] = x[indices[order]]
        exceed += np.sum(copies @ weights >= actual[None, :] - 1e-12, axis=0)
    return exceed, (exceed + 1) / (N_PERM + 1)


def permutation_summary(structures, selected_sites, property_scores, regions):
    scores = np.array([property_scores[i] for i in range(1, len(property_scores) + 1)])
    kinase = {q["case_id"]: q["uniprot"] for q in structures}
    region_indices = [
        np.arange(int(r["Position_start"]) - 1, int(r["Position_end"])) for r in regions
    ]
    np.testing.assert_array_equal(
        np.sort(np.concatenate(region_indices)), np.arange(len(scores))
    )
    contrasts, rows = [], []
    endpoints = (
        "top10",
        "union4_3",
        "union4_sidechain_3",
        "union4_4",
        "union4_sidechain_4",
        "pi_any_native",
    )
    for endpoint in endpoints:
        sets = selected_sites[endpoint]
        counts = Counter(kinase[key] for key in sets)
        selected_weights, rest_weights = np.zeros((2, len(scores)))
        for key, (pool, sites) in sets.items():
            weight = 1 / (len(counts) * counts[kinase[key]])
            rest = pool - sites
            selected_weights[np.array(sorted(sites)) - 1] += weight / len(sites)
            rest_weights[np.array(sorted(rest)) - 1] += weight / len(rest)
        contrasts.append(selected_weights - rest_weights)
        rows.append(
            dict(
                endpoint=endpoint,
                complexes=len(sets),
                kinases=len(counts),
                observations=sum(len(sites) for _, sites in sets.values()),
                distinct_positions=len(
                    set.union(*(sites for _, sites in sets.values()))
                ),
                selected_agreement=selected_weights @ scores,
                remaining_agreement=rest_weights @ scores,
            )
        )
    # A smaller selected-minus-remaining difference is evidence for the top-ten
    # comparison. Express that single lower-tail test in the upper-tail convention.
    contrasts[0] = -contrasts[0]
    site_regions = np.empty(len(scores), dtype=object)
    for region, indices in zip(regions, region_indices):
        site_regions[indices] = region["Functional_region"]
    sites = pd.DataFrame(
        dict(mean_five_group_agreement=scores, Functional_region=site_regions)
    )
    exceedances, probabilities = region_permutation(sites, np.array(contrasts).T)
    for row, count, probability in zip(rows, exceedances, probabilities):
        row.update(
            permutations=N_PERM,
            seed=42,
            extreme_draws=int(count),
            p=probability,
            p_holm="",
        )
    contacts = [r for r in rows if r["endpoint"] != "top10"]
    previous = 0
    for rank, row in enumerate(sorted(contacts, key=lambda r: r["p"])):
        previous = max(previous, min(1, (len(contacts) - rank) * row["p"]))
        row["p_holm"] = previous
    return rows
