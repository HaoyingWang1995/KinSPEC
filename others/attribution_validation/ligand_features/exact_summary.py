"""Helpers for pooling integer-valued, pair-conditioned exact random distributions."""

from collections import Counter
from fractions import Fraction


def marginals(joint):
    hits, sites, any_hit = Counter(), Counter(), Counter()
    for (env_count, site_count), ways in joint.items():
        hits[env_count] += ways
        sites[site_count] += ways
        any_hit[int(env_count > 0)] += ways
        if bool(env_count) != bool(site_count):
            raise ValueError("Inconsistent feature and environment counts")
    return {
        "matching_environments": hits,
        "recovered": sites,
        "positive_pairs": any_hit,
    }


def summarize_exact(distribution, observed, test=True):
    total = sum(distribution.values())
    if total < 1 or observed not in distribution:
        raise ValueError(
            f"Observed {observed} absent from the conditioned random distribution"
        )
    expected = Fraction(sum(value * n for value, n in distribution.items()), total)
    lower = upper = None
    cumulative = 0
    for i, count in sorted(distribution.items()):
        cumulative += count
        if lower is None and cumulative * 40 >= total:
            lower = i
        if upper is None and cumulative * 40 >= total * 39:
            upper = i
    tail = sum(v for k, v in distribution.items() if k >= observed)
    return dict(
        observed=observed,
        expected=float(expected),
        null_q025=lower,
        null_q975=upper,
        p_upper=float(Fraction(tail, total)) if test else "",
        upper_tail_ways=tail if test else "",
        total_ways=total,
        p_holm2="",
    )


def adjust_pair(env, sites):
    keys = [env, sites]
    probs = [Fraction(r["upper_tail_ways"], r["total_ways"]) for r in keys]
    indices = sorted(range(2), key=probs.__getitem__)
    first, last = indices
    p = min(Fraction(1), probs[first] * 2)
    keys[first]["p_holm2"] = float(p)
    keys[last]["p_holm2"] = float(max(p, probs[last]))
