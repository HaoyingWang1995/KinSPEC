"""Exact joint distribution for sampling Morgan environments without replacement."""

import math
import operator
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Pair:
    metadata: dict
    feature_count: int
    sizes: list
    masks: list
    observed: tuple


def stratum_law(masks, draw):
    """Count equiprobable subsets by number of hit environments and union bit mask."""
    states = Counter({(0, 0, 0): 1})
    for signature, count in Counter(masks).items():
        updated = Counter()
        for (selected, hits, union), ways in states.items():
            for k in range(min(draw - selected, count) + 1):
                state = (
                    selected + k,
                    hits + (k if signature else 0),
                    (union | signature) if k else union,
                )
                updated[state] += ways * math.comb(count, k)
        states = updated
    result = Counter(
        {(hits, mask): ways for (k, hits, mask), ways in states.items() if k == draw}
    )
    require(
        result.total() == math.comb(len(masks), draw),
        "Stratum combination count mismatch",
    )
    return result


def combine(left, right, combine_sites):
    result = Counter()
    for (h1, s1), w1 in left.items():
        for (h2, s2), w2 in right.items():
            result[h1 + h2, combine_sites(s1, s2)] += w1 * w2
    return result


def marginal(joint, axis):
    counts = Counter()
    for outcome, ways in joint.items():
        counts[outcome[axis]] += ways
    return counts


def expectation(counts):
    return Fraction(
        sum(value * count for value, count in counts.items()), counts.total()
    )


def pair_law(pair, strata):
    joint = Counter({(0, 0): 1})
    expected_hits = Fraction(0)
    prob_missing = [Fraction(1) for _ in range(pair.feature_count)]
    domain_size = 1
    for masks, draw in strata:
        if not draw:
            continue
        n = len(masks)
        combinations = math.comb(n, draw)
        domain_size *= combinations
        joint = combine(joint, stratum_law(masks, draw), operator.or_)
        # Cross-check means via inclusion probabilities, independently of the distribution.
        expected_hits += Fraction(draw * sum(bool(m) for m in masks), n)
        for i in range(pair.feature_count):
            n_without = sum((m & (1 << i)) == 0 for m in masks)
            prob_missing[i] *= Fraction(math.comb(n_without, draw), combinations)
    counts = Counter()
    for (hits, union), ways in joint.items():
        counts[hits, union.bit_count()] += ways
    require(
        counts.total() == domain_size and counts[pair.observed] > 0,
        "Pair support/mass mismatch",
    )
    means = tuple(expectation(marginal(counts, axis)) for axis in range(2))
    require(
        means == (expected_hits, sum(1 - p for p in prob_missing)),
        "Pair expectation mismatch",
    )
    return counts, means
