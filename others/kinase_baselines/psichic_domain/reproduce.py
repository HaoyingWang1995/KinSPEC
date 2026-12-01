"""Rebuild Tables S26 and S27 from archived pooled and per-target results.

Run python others/kinase_baselines/psichic_domain/reproduce.py from the repository root.
Use --rescore-domain to rank the stored VSDS and KIBA probabilities again (NumPy 1.24.4).
This option also recomputes original PSICHIC pooled EF1% for the five available bands.
The 40–80% full-length PSICHIC pooled result uses the published Figure 2 mean and SD.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from training.enrichment import calculate_ef

MODULE = Path(__file__).resolve().parent
BANDS = [f"band_{i / 10:.2f}_{(i + 4) / 10:.2f}" for i in range(1, 7)]
CONDITIONS = ("seen", "unseen", "seen_lude", "unseen_lude")


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def band_name(value):
    if value.startswith("band_"):
        return value
    low, high = value.split("_")
    return f"band_{float(low) / 100:.2f}_{float(high) / 100:.2f}" if "." not in low else "band_" + value


def rescore(frame, folds, cutoffs, minimum):
    labels = frame.label.to_numpy()
    targets, pooled = [], []
    groups = frame.groupby("uniprot_id").indices
    for fold, column in enumerate(folds, 1):
        scores = frame[column].to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite predictions in {column}")
        pooled.append(dict(fold=fold, rows=len(labels), active=int(labels.sum()),
                           **calculate_ef(labels, scores, cutoffs)))
        for uid, idx in groups.items():
            if len(idx) >= minimum:
                targets.append(dict(fold=fold, uniprot_id=uid, rows=len(idx), active=int(labels[idx].sum()),
                                    **calculate_ef(labels[idx], scores[idx], cutoffs)))
    return pd.DataFrame(targets), pd.DataFrame(pooled)


def target_means(frame, bands):
    keys = (["band"] if bands else []) + ["uniprot_id"]
    if not frame.groupby(keys).fold.agg(set).map(lambda f: f == set(range(1, 6))).all():
        raise ValueError("Incomplete set of folds for a target")
    measures = [c for c in frame if c.startswith("EF_")]
    return frame.groupby(keys, as_index=False)[measures].mean()


def vsds_tables(data, output, rescore_domain):
    targets, pooled = [], []
    data = data / "vsds"
    detail = read(data / "domain_per_target_by_fold.csv")
    dom = detail.pivot(index=["band", "fold", "UniProt_ID"], columns="top_percent", values="ef")
    dom = dom.rename(columns=lambda value: f"EF_{value}%").reset_index().rename(columns={"UniProt_ID":"uniprot_id"})
    dom_pooled = read(data / "domain_pooled_by_fold.csv")
    if rescore_domain:
        scores = read(data / "domain_scores.csv.gz")
        by_target, by_fold = [], []
        for band in BANDS:
            columns = [f"{band}_fold_{f}" for f in range(1, 6)]
            td, pd_ = rescore(scores, columns, (1.0, 5.0), 1)
            by_target.append(td.assign(band=band))
            by_fold.append(pd_.assign(band=band))
        dom, dom_pooled = pd.concat(by_target), pd.concat(by_fold)
    kin = read(data / "kinspec_per_target_by_fold.csv")
    kin["band"] = kin.band.map(band_name)
    kin_pooled = read(data / "kinspec_overall_by_fold.csv").query("scope == 'pooled'").copy()
    kin_pooled["band"] = kin_pooled.band.map(band_name)
    measures = ["EF_1.0%", "EF_5.0%"]
    domain_name = "Domain PSICHIC"
    for model, per_target, per_fold in [(domain_name, dom, dom_pooled), ("KinSPEC", kin, kin_pooled)]:
        means = target_means(per_target[["band", "fold", "uniprot_id", *measures]], True)
        targets.append(means.assign(model=model))
        summary = per_fold.groupby("band")["EF_1.0%"].agg(
            folds="count", pooled_EF1="mean", pooled_EF1_sd=lambda v: v.std(ddof=0)).reset_index()
        if not summary.folds.eq(5).all():
            raise ValueError("Expected five independent pooled scores in each band")
        pooled.append(summary.assign(model=model))
    old = read(data / "original_per_target_five_fold.csv").rename(columns={
        "Target":"uniprot_id", "EF_1%_mean":measures[0], "EF_5%_mean":measures[1]})
    if not old.n_folds.eq(5).all():
        raise ValueError("Incomplete original PSICHIC targets")
    old["band"] = old.band.map(band_name)
    targets.append(old[["band", "uniprot_id", *measures]].assign(model="Original PSICHIC"))
    old_pooled = read(data / "original_figure2_pooled.csv")
    original_folds = read(data / "original_pooled_by_fold.csv")
    if rescore_domain:
        frame = read(data / "original_scores.csv.gz")
        labels = frame.label.to_numpy()
        rows = []
        for column in frame.filter(regex="^band_"):
            band, fold = column.split("_fold_")
            rows.append(dict(band=band, fold=int(fold), **calculate_ef(labels, frame[column], (1.0,))))
        original_folds = pd.DataFrame(rows)
    measured = original_folds.groupby("band")["EF_1.0%"].agg(
        folds="count", pooled_EF1="mean", pooled_EF1_sd=lambda v: v.std(ddof=0)).reset_index()
    if not measured.folds.eq(5).all():
        raise ValueError("Incomplete full-length PSICHIC folds")
    source = old_pooled.set_index("band").loc[measured.band]
    np.testing.assert_allclose(measured[["pooled_EF1","pooled_EF1_sd"]],
                               source[["pooled_EF1","pooled_EF1_sd"]], rtol=0, atol=5.1e-5)
    # The remaining band has published Figure 2 summary data only.
    original = pd.concat([measured, old_pooled[~old_pooled.band.isin(measured.band)]])
    pooled.append(original.assign(model="Original PSICHIC"))
    all_targets = pd.concat(targets, ignore_index=True)
    counts = all_targets.groupby(["band", "model"]).uniprot_id.agg(["size","nunique"])
    if len(counts) != 3 * len(BANDS) or not counts.eq(34).all().all():
        raise ValueError("Unexpected VSDS target coverage")
    all_targets.to_csv(output / "S26_target_five_fold_means.csv", index=False)
    medians = all_targets.groupby(["band", "model"])[measures].median().rename(
        columns={measures[0]:"median_target_EF1", measures[1]:"median_target_EF5"}).reset_index()
    pd.concat(pooled).merge(medians, on=["band", "model"], validate="one_to_one").sort_values(
        ["band", "model"]).to_csv(output / "S26.csv", index=False)


# Use the exact signed-rank and Holm procedures used in the KinSPEC screening controls.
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


def kiba_tables(data, output, rescore_domain):
    rows, matched, tests = [], [], []
    for condition in CONDITIONS:
        folder = data / "kiba" / condition
        if rescore_domain:
            frame = read(folder / "domain_scores.csv.gz")
            if not np.array_equal(frame.source_row_0based, np.arange(len(frame))) or not np.array_equal(
                    frame.label, frame.KIBA.le(3)):
                raise ValueError(f"KIBA row order or activity labels differ: {condition}")
            target, dom_pooled = rescore(frame, [f"prob_fold_{i}" for i in range(1, 6)], (0.5,1.0), 10)
        else:
            target = read(folder / "domain_per_target_by_fold.csv")
            dom_pooled = read(folder / "domain_pooled_by_fold.csv")
        dom = target_means(target, False).set_index("uniprot_id")
        estimates = {}
        for model, key in [("Original PSICHIC","psichic"), ("Domain PSICHIC","domain"), ("KinSPEC","kinspec")]:
            if key == "domain":
                t, p = dom, dom_pooled
            else:
                t = read(folder / f"{key}_per_target_five_fold.csv").set_index("Target", verify_integrity=True)
                t = t.rename(columns={col:col[:-5].replace("EF_1%", "EF_1.0%") for col in t if col.endswith("_mean")})
                p = read(folder / f"{key}_pooled_by_fold.csv").rename(columns={"N":"rows", "Actives":"active", "Fold":"fold"})
            if set(t.index) != set(dom.index) or set(p.fold) != set(range(1, 6)):
                raise ValueError(f"Incomplete comparison in {condition}: {model}")
            estimates[model] = t["EF_1.0%"]
            row = dict(condition=condition, model=model, n_targets=len(t), n_pairs=p.rows.iloc[0],
                       active=p.active.iloc[0], folds=len(p))
            for col in ["EF_0.5%", "EF_1.0%"]:
                row["pooled_mean_"+col] = p[col].mean()
                row["pooled_sd_population_"+col] = p[col].std(ddof=0)
                row["mean_target_"+col] = t[col].mean()
                row["median_target_"+col] = t[col].median()
            rows.append(row)
        table = pd.DataFrame(estimates).rename_axis("uniprot_id").reset_index()
        matched.append(table.assign(condition=condition))
        difference = (table["Domain PSICHIC"] - table["Original PSICHIC"]).to_numpy()
        test = test_differences(difference)
        tests.append(dict(condition=condition, n_targets=len(difference), **test))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p_two_sided_raw)
    tests.to_csv(output / "S27_paired_tests.csv", index=False)
    pd.concat(matched).to_csv(output / "S27_matched_kinases.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "S27.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=MODULE / "data")
    parser.add_argument("--output", type=Path, default=MODULE / "reproduced")
    parser.add_argument("--rescore-domain", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    vsds_tables(args.inputs, args.output, args.rescore_domain)
    kiba_tables(args.inputs, args.output, args.rescore_domain)


if __name__ == "__main__":
    main()
