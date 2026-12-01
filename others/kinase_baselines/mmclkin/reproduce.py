"""Rebuild Table S28 from the matched test predictions.

Run python others/kinase_baselines/mmclkin/reproduce.py from the repository root.
Dependencies are NumPy, pandas, scikit-learn and SciPy.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
DATASETS = ("3dkdavis", "lskiba")
SCORES = {"MMCLKin": "mmclkin_predicted_affinity", "KinSPEC": "kinspec_probability"}
METRICS = ("auroc", "average_precision", "ef_0_5pct", "ef_1pct")
MODELS = ("KinSPEC", "MMCLKin")

def require(condition, message):
    if not condition:
        raise ValueError(message)

def finite(x, name):
    require(np.isfinite(x).all(), f"Nonfinite {name}")

def ranking(y, score):
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=np.float64)
    finite(score, "ranking score")
    require(len(y) == len(score) > 0 and np.isin(y, [0, 1]).all(), "Invalid ranking rows")
    n, positives = len(y), int(y.sum())
    both = 0 < positives < n
    row = dict(n_rows=n, n_active=positives, n_inactive=n - positives,
               auroc=roc_auc_score(y, score) if both else np.nan,
               average_precision=average_precision_score(y, score) if positives else np.nan)
    for tag, divisor in [("0_5pct", 200), ("1pct", 100)]:
        k = (n + divisor - 1) // divisor
        cut = np.partition(score, n - k)[n - k]
        above, tied = score > cut, score == cut
        n_above, n_tie = int(above.sum()), int(tied.sum())
        tie_active = int(y[tied].sum())
        hits = int(y[above].sum()) + (k - n_above) * tie_active / n_tie
        info = dict(k=k, cutoff_score=cut, n_above=n_above, n_tied=n_tie,
                    n_tied_active=tie_active, tie_crosses=n_above + n_tie > k,
                    expected_hits=hits, ef=hits / (k * positives / n) if positives else np.nan)
        row.update({f"{key}_{tag}": value for key, value in info.items()})
    return row

def describe(dataset, frame, model, rank):
    field = SCORES[model]
    target_rows = []
    for identity, group in frame.groupby("protein_id", sort=True):
        row = dict(dataset=dataset, model=model, protein_id=int(identity),
                   target_name=group.target_name.iloc[0], uniprot_id=group.uniprot_id.iloc[0],
                   kinspec_row_key=group.kinspec_row_key.iloc[0], has_both_classes=group.label.nunique()==2)
        row.update(rank(group.label, group[field]))
        target_rows.append(row)
    target = pd.DataFrame(target_rows)
    eligible = target[target.has_both_classes]
    summary = []
    for scope in ["pooled","per_target_mean","per_target_median"]:
        row = dict(dataset=dataset, model=model, scope=scope, n_targets=len(target),
                   n_two_class_targets=len(eligible), n_test=len(frame), active=int(frame.label.sum()))
        if scope == "pooled":
            row.update(rank(frame.label, frame[field]))
        else:
            for metric in METRICS:
                row[metric] = eligible[metric].mean() if scope == "per_target_mean" else eligible[metric].median()
        summary.append(row)
    return target_rows, summary

def paired_stats(diff):
    if np.all(diff == 0):
        statistic, p = np.nan, 1.0
    else:
        statistic, p = wilcoxon(diff, zero_method="pratt", alternative="two-sided", method="approx")
    nonzero = diff[diff != 0]
    ranks = rankdata(np.abs(nonzero))
    positive, negative = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
    r_rb = (positive - negative) / (positive + negative) if len(nonzero) else 0.0
    return dict(reference=MODELS[0], baseline=MODELS[1], n_targets=len(diff),
                n_ties=int(np.sum(diff == 0)), W=float(statistic), p_raw=float(p), rank_biserial=float(r_rb))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "reproduced")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries, targets, tests, coverages = [], [], [], []
    for dataset in DATASETS:
        frame = pd.read_csv(args.inputs / dataset / "paired_predictions.csv.gz", float_precision="round_trip")
        require(frame.source_row.is_unique and frame.upstream_sample.is_unique, "Duplicate held-out sample")
        expected = frame.affinity.gt(6) if dataset == "3dkdavis" else frame.affinity.ge(12.1)
        np.testing.assert_array_equal(expected, frame.label)
        native = pd.read_csv(args.inputs / dataset / "official_members.csv.gz", keep_default_na=False)
        matched = native.source_row.isin(frame.source_row)
        np.testing.assert_array_equal(matched, native.used_in_paired_evaluation)
        coverage = native.groupby(["protein_id", "source_uniprot_id", "exclusion"], sort=True).agg(
            n_official=("label", "size"), n_active=("label", "sum"),
            n_paired=("used_in_paired_evaluation", "sum")).reset_index()
        coverage.insert(0, "dataset", dataset)
        coverages.append(coverage)
        detail = []
        for model in SCORES:
            target, summary = describe(dataset, frame, model, ranking)
            detail.extend(target)
            summaries.extend(summary)
        targets.extend(detail)
        eligible = pd.DataFrame(detail).query("has_both_classes")
        for metric in ("auroc", "ef_1pct"):
            pairs = eligible.pivot(index="protein_id", columns="model", values=metric)
            require(pairs.notna().all().all(), "Unpaired assay")
            difference = pairs.KinSPEC - pairs.MMCLKin
            if metric == "auroc":
                # AUROC is the fraction of positive/negative pairs correctly ordered,
                # with half credit for ties. Subtract integer doubled concordance counts
                # before division so mathematically equal assay differences receive equal ranks.
                assay = eligible.loc[eligible.model.eq("KinSPEC")].set_index("protein_id")
                denominator = 2 * assay.n_active * assay.n_inactive
                difference = (np.rint(pairs.KinSPEC * denominator)
                              - np.rint(pairs.MMCLKin * denominator)) / denominator
            tests.append(dict(dataset=dataset, metric=metric, **paired_stats(difference.to_numpy())))
    tests = pd.DataFrame(tests)
    order = tests.p_raw.sort_values().index
    tests.loc[order, "p_holm"] = np.minimum(1, np.maximum.accumulate(
        tests.loc[order, "p_raw"].to_numpy() * np.arange(len(order), 0, -1)))
    tests["holm_family_size"] = len(tests)
    published = []
    summary = pd.DataFrame(summaries).set_index(["dataset", "scope", "model"])
    for row in tests.itertuples():
        entry = dict(dataset=row.dataset, metric=row.metric, paired_assays=row.n_targets,
                     ties=row.n_ties, p_raw=row.p_raw, p_holm=row.p_holm)
        for model in SCORES:
            for scope in ("pooled", "per_target_median"):
                entry[f"{model}_{scope}"] = summary.loc[(row.dataset, scope, model), row.metric]
        published.append(entry)
    pd.DataFrame(published).to_csv(args.output / "S28.csv", index=False)
    for name, table in [("paired_summary", pd.DataFrame(summaries)), ("per_target_metrics", pd.DataFrame(targets)),
                        ("assay_coverage", pd.concat(coverages)), ("S28_paired_tests", tests)]:
        table.to_csv(args.output / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
