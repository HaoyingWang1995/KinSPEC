"""Compare original KinSPEC with rawMorgan on VSDS-VD at EF1% and EF5%.

Pair five-fold means by UniProt ID within training band. Use the project's
two-sided exact Wilcoxon signed-rank test, followed by Holm correction across
all six bands and both endpoints together (12 tests; family-wise alpha 0.05).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "molecular_representations/vsds_screening"))
from paired_statistics import holm, test_differences
OUTPUT = HERE / "reproduced"
BANDS = ["10_50", "20_60", "30_70", "40_80", "50_90", "60_100"]
ENDPOINTS = {"EF1%": "EF_1.0%", "EF5%": "EF_5.0%"}
KEYS = ["band", "uniprot_id"]
COUNTS = ["n_compounds", "n_active", "n_folds"]


def load_results(directory):
    means = pd.read_csv(directory / "vsds_per_target_metrics_by_band.csv",
                        float_precision="round_trip").set_index(KEYS, verify_integrity=True).sort_index()
    folds = pd.read_csv(directory / "vsds_per_target_per_fold_metrics.csv",
                        float_precision="round_trip").set_index(KEYS + ["fold"], verify_integrity=True)
    targets = means.index.unique("uniprot_id").sort_values()
    expected = pd.MultiIndex.from_product([BANDS, targets], names=KEYS)
    expected_folds = pd.MultiIndex.from_product([BANDS, targets, range(1, 6)], names=KEYS + ["fold"])
    if len(targets) != 34 or not means.index.equals(expected) or not means.n_folds.eq(5).all():
        raise ValueError(f"Incomplete band and target means in {directory}")
    pd.testing.assert_index_equal(folds.sort_index().index, expected_folds)
    metrics = list(ENDPOINTS.values())
    recomputed = folds.groupby(level=KEYS)[metrics].mean()
    stored = means[[f"{metric}_mean" for metric in metrics]]
    if not (np.isfinite(stored).all().all() and np.isfinite(folds[metrics]).all().all()):
        raise ValueError(f"Non-finite EF in {directory}")
    np.testing.assert_allclose(stored, recomputed, rtol=0, atol=1e-12)
    means[stored.columns] = recomputed.to_numpy()
    return means


def main():
    original = load_results(HERE / "data/lsae")
    raw = load_results(HERE / "data/raw_morgan")
    pd.testing.assert_frame_equal(original[COUNTS], raw[COUNTS])
    tests, pairs = [], []
    for band in BANDS:
        for endpoint, column in ENDPOINTS.items():
            pair = original.loc[band, COUNTS].copy()
            pair["original_five_fold_mean"] = original.loc[band, f"{column}_mean"]
            pair["rawmorgan_five_fold_mean"] = raw.loc[band, f"{column}_mean"]
            pair["original_minus_rawmorgan"] = pair.original_five_fold_mean - pair.rawmorgan_five_fold_mean
            pair = pair.reset_index()
            pair.insert(0, "metric", endpoint)
            pair.insert(0, "band", band)
            pairs.append(pair)
            tests.append({
                "band": band, "metric": endpoint, "n_paired_targets": len(pair),
                "original_target_mean": pair.original_five_fold_mean.mean(),
                "rawmorgan_target_mean": pair.rawmorgan_five_fold_mean.mean(),
                **test_differences(pair.original_minus_rawmorgan.to_numpy()),
            })
    summary = pd.DataFrame(tests)
    summary["holm_family_size"] = len(summary)
    summary["p_holm"] = holm(summary.p_two_sided_raw)
    summary["significant_at_0_05"] = summary.p_holm.le(0.05)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT / "wilcoxon_holm_by_band.csv", index=False)
    pd.concat(pairs, ignore_index=True).to_csv(OUTPUT / "paired_target_ef.csv", index=False)
    print(summary[["band", "metric", "original_target_mean", "rawmorgan_target_mean",
                   "n_nonzero", "p_two_sided_raw", "p_holm", "significant_at_0_05"]].to_string(index=False))


if __name__ == "__main__":
    main()
