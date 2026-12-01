"""Historical PSICHIC enrichment factors. For tied scores, use NumPy 1.24.4."""
import numpy as np


def calculate_ef(y_true, y_score, percentages=(0.5, 1.0, 2.0, 3.0, 4.0, 5.0)):
    labels, scores = np.asarray(y_true), np.asarray(y_score)
    if len(labels) != len(scores) or not len(labels):
        raise ValueError("Labels and scores must be nonempty arrays of equal length")
    n, active = len(labels), np.sum(labels == 1)
    ranked = labels[np.argsort(scores)[::-1]]
    result = {}
    for percentage in percentages:
        count = max(1, int(n * percentage / 100))
        hits = np.sum(ranked[:count])
        result[f"EF_{percentage}%"] = (hits / count) / (active / n) if active else 0.0
    return result
