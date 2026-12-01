"""Compare one whole-band nearest-neighbor ranking with five full-model rankings."""
import argparse
import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
REVIEW = Path(os.environ.get("KINSPEC_REVIEW_ROOT", Path.home() / "KinSPEC_review_2nd_round")).expanduser().resolve()
ARCHIVE = REVIEW / "R1_3b_tanimoto_baseline"
OUTPUT = ROOT / "reproduced"
RESULTS = OUTPUT / "results"
AUDIT = OUTPUT / "audit"
INPUTS = {
    "vsds_vd": ARCHIVE / "vsds/vsds_vd.csv.gz",
    **{f"kiba_{cohort}_{version}": ARCHIVE / f"kiba/kiba_{cohort}_{version}.csv.gz"
       for cohort in ("seen", "unseen") for version in ("original", "lude")},
}
NAMES = {
    "vsds_vd": "VSDS-VD TrueDecoy",
    "kiba_seen_original": "KIBA seen, original",
    "kiba_seen_lude": "KIBA seen, LUDe",
    "kiba_unseen_original": "KIBA unseen, original",
    "kiba_unseen_lude": "KIBA unseen, LUDe",
}
FOLDS = range(1, 6)
IDS = ["test_row_id", "molecule_id", "smiles", "kinase_id", "label"]
METHODS = ["NN", "KinSPEC"]
VALUES = [f"{m}_{metric}" for metric in ("AUROC", "EF1") for m in METHODS]
COUNTS = ["n_candidates", "n_active", "n_top1pct"]


def save_csv(df, path):
    tmp = path.with_name(path.name + ".partial")
    df.to_csv(tmp, index=False, na_rep="NA")
    tmp.replace(path)


def label_order(condition, kinase, y):
    changes = np.flatnonzero(y[1:] != y[:-1]) + 1
    run_limits = np.r_[0, changes, len(y)]
    return dict(condition=condition, kinase_id=kinase, n_candidates=len(y), n_active=int(y.sum()),
                n_label_runs=len(run_limits)-1, longest_same_label_run=int(np.diff(run_limits).max()),
                first_label=int(y[0]), last_label=int(y[-1]), final_run_length=len(y)-int(run_limits[-2]),
                sorted_by_label=bool(len(changes) <= 1))


def evaluate_group(y, s, method):
    """Inputs are in source CSV order, including when restricted to one kinase."""
    n, a = len(y), int(y.sum())
    k = max(1, int(n * 0.01))
    record = dict(n_candidates=n, n_active=a, n_top1pct=k)
    order = np.argsort(-s, kind="mergesort")
    boundary = s[order[k-1]]
    hits = int(y[order[:k]].sum())
    at = s == boundary
    above = int(np.count_nonzero(s > boundary))
    record.update({
        f"{method}_hits": hits,
        f"{method}_AUROC": roc_auc_score(y, s) if 0 < a < n else np.nan,
        f"{method}_EF1": (hits / k) / (a / n) if a else np.nan,
        f"{method}_cutoff_score": boundary,
        f"{method}_at_cutoff": int(at.sum()),
        f"{method}_selected_at_cutoff": k - above,
        f"{method}_actives_at_cutoff": int(y[at].sum()),
    })
    return record


def get_scores(condition, frame, nn):
    # Reindex to the full source panel, requiring exactly one whole-band score per input SMILES.
    if not nn.index.is_unique:
        dup = nn.loc[nn.index.duplicated(keep=False)].reset_index()
        save_csv(dup, AUDIT / "nn_duplicate_score_records.csv")
        raise ValueError("Duplicate NN input SMILES")
    positions = nn.index.get_indexer(frame.smiles)
    missing = positions == -1
    if missing.any():
        save_csv(frame.loc[missing, IDS], AUDIT / f"{condition}_missing_NN.csv")
        raise ValueError(f"{condition}: {sum(missing)} pair rows have no NN record")
    nearest = nn.to_numpy()[positions]  # One scalar per original pair.
    full = frame[[f"kinspec_fold_{f}" for f in FOLDS]].to_numpy()
    for method, values in zip(METHODS, [nearest[:, None], full]):
        bad = ~np.isfinite(values) | (values < 0) | (values > 1)
        if bad.any():
            r, c = np.nonzero(bad)
            errors = frame.iloc[r][IDS].copy()
            errors["score"] = values[r, c]
            if method == "KinSPEC":
                errors["fold"] = c+1
            save_csv(errors, AUDIT / f"{condition}_{method}_invalid_scores.csv")
            raise ValueError(f"{condition}: invalid {method} scores")
    return nearest, full


def summarize(pooled, per_target):
    if set(pooled.condition) != set(NAMES) or set(per_target.condition) != set(NAMES):
        raise ValueError("Expected the five original test conditions")
    if set(pooled.fold) != set(FOLDS) or set(per_target.fold) != set(FOLDS):
        raise ValueError("Expected the five original model folds")
    targets = per_target.groupby(["condition", "kinase_id"], sort=False)
    pool = pooled.groupby("condition", sort=False)
    for grouping in (targets, pool):
        if not (grouping.fold.nunique().eq(5).all() and grouping.size().eq(5).all()
                and grouping[COUNTS].nunique().eq(1).all().all()):
            raise ValueError("Incomplete five-fold panel or variable endpoint membership")
    for metric in ("AUROC", "EF1"):
        a, b = (per_target[f"{m}_{metric}"].notna() for m in METHODS)
        if not a.equals(b):
            raise ValueError(f"Inconsistent target eligibility for {metric}")
    def five_fold(grouping):
        out = grouping[COUNTS].first()
        out["n_folds"] = grouping.fold.nunique()
        for metric in ("AUROC", "EF1"):
            out[f"n_folds_{metric}"] = grouping[f"KinSPEC_{metric}"].count()
        nn_cols = ["NN_AUROC", "NN_EF1"]
        if grouping[nn_cols].nunique(dropna=False).ne(1).any().any():
            raise ValueError("A fixed NN ranking changed across full-model folds")
        out = out.join(grouping[nn_cols].first())
        full = grouping[["KinSPEC_AUROC", "KinSPEC_EF1"]]
        if not full.count().isin([0, len(FOLDS)]).all().all():
            raise ValueError("Inconsistent five-fold membership for a KinSPEC endpoint")
        out = out.join(full.mean())
        return out.join(full.std(ddof=1).add_suffix("_fold_SD")).reset_index()

    target_means = five_fold(targets)
    pooled_means = five_fold(pool)
    save_csv(target_means, RESULTS / "per_kinase_five_fold_mean.csv")
    save_csv(pooled_means, RESULTS / "pooled_five_fold_mean.csv")
    summary = []
    for condition, sub in target_means.groupby("condition", sort=False):
        pooled_row = pooled_means.set_index("condition").loc[condition]
        for kind, vals in [("Pooled", pooled_row[VALUES]), ("Per-kinase mean", sub[VALUES].mean()),
                           ("Per-kinase median", sub[VALUES].median())]:
            row = dict(condition=condition, test_condition=NAMES[condition], aggregation=kind, n_folds=5, n_NN_reference_libraries=1,
                       n_pairs_per_fold=int(pooled_row.n_candidates), n_actives_per_fold=int(pooled_row.n_active),
                       n_kinases_total=len(sub))
            for metric in ("AUROC", "EF1"):
                # Pooled estimates use every kinase's pairs in one ranking.
                row[f"n_kinases_{metric}"] = (len(sub) if kind == "Pooled"
                                               else int(sub[f"NN_{metric}"].count()))
                for method in METHODS:
                    row[f"{method}_{metric}"] = vals[f"{method}_{metric}"]
                row[f"KinSPEC_minus_NN_{metric}"] = row[f"KinSPEC_{metric}"] - row[f"NN_{metric}"]
            summary.append(row)
    # Fold variability uses the same candidate set in each fold. The reported
    # median center above is still the median of per-kinase five-fold means.
    cols = ["KinSPEC_AUROC", "KinSPEC_EF1"]
    by_fold = per_target.groupby(["condition", "fold"], sort=False)[cols]
    aggregates = pd.concat({
        "Pooled": pooled.set_index(["condition", "fold"])[cols],
        "Per-kinase mean": by_fold.mean(),
        "Per-kinase median": by_fold.median(),
    }, names=["aggregation"]).reorder_levels(["condition", "aggregation", "fold"])
    order = pd.MultiIndex.from_product([NAMES, ["Pooled", "Per-kinase mean", "Per-kinase median"], FOLDS],
                                       names=aggregates.index.names)
    if not aggregates.index.is_unique or not order.difference(aggregates.index).empty or len(order) != len(aggregates):
        raise ValueError("Missing or duplicate condition, aggregation and fold")
    aggregates = aggregates.loc[order].reset_index()
    save_csv(aggregates, RESULTS / "kinspec_fold_aggregates.csv")
    groups = aggregates.groupby(["condition", "aggregation"], sort=False)[cols]
    if not groups.count().isin([0, len(FOLDS)]).all().all():
        raise ValueError("KinSPEC fold SD requires consistent endpoint eligibility across folds")
    fold_sd = groups.std(ddof=1).add_suffix("_fold_SD")
    combined = pd.DataFrame(summary).join(fold_sd, on=["condition", "aggregation"], validate="one_to_one")
    save_csv(combined, RESULTS / "supplement_main_table.csv")
    save_csv(combined.loc[combined.aggregation.ne("Pooled")], RESULTS / "across_kinases.csv")


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    nn_path = OUTPUT / "nn/molecule_scores.csv.gz"
    if not nn_path.exists():
        nn_path = ARCHIVE / "nn/molecule_scores.csv.gz"
    nn = pd.read_csv(nn_path, usecols=["smiles", "NN_score"], keep_default_na=False,
                     float_precision="round_trip").set_index("smiles")["NN_score"]
    long_path = RESULTS / "pair_scores.csv.gz"
    tmp = long_path.with_name(long_path.name + ".partial")
    pooled, per_target, label_checks, align = [], [], [], []
    count = 0
    with gzip.open(tmp, "wt", compresslevel=1) as output:
        for condition, path in INPUTS.items():
            readtypes = {"smiles": str, "kinase_id": str, "molecule_id": str, "test_row_id": "int64"}
            frm = pd.read_csv(path, dtype=readtypes, keep_default_na=False, float_precision="round_trip")
            invalid = (frm[IDS].eq("").any(axis=1) | ~frm.label.isin([0, 1])
                       | frm.test_row_id.duplicated(keep=False))
            if invalid.any():
                save_csv(frm.loc[invalid, IDS], AUDIT / f"{condition}_invalid_pair_ids.csv")
                raise ValueError(f"{condition}: invalid panel")
            if not np.array_equal(frm.test_row_id, np.arange(len(frm))):
                save_csv(frm[IDS], AUDIT / f"{condition}_unexpected_row_order.csv")
                raise ValueError(f"{condition}: expected zero-based positions of raw CSV records")
            nearest, full = get_scores(condition, frm, nn)
            labels = frm.label.to_numpy(dtype=np.int64)
            groups = frm.groupby("kinase_id", sort=True).indices
            if any(np.any(np.diff(idx) <= 0) for idx in groups.values()):
                raise ValueError(f"{condition}: grouped rows must retain original CSV order")
            label_checks.append(label_order(condition, "ALL", labels))
            for kinase, idx in groups.items():
                label_checks.append(label_order(condition, kinase, labels[idx]))
            n_smiles = frm.smiles.nunique()
            pair = frm[IDS].copy()
            pair.insert(0, "condition", condition)
            pair.insert(1, "fold", 0)
            # Materialize the fixed baseline metrics once for each candidate set.
            nn_pool = evaluate_group(labels, nearest, "NN")
            nn_by_kinase = {kinase: evaluate_group(labels[idx], nearest[idx], "NN")
                            for kinase, idx in groups.items()}
            pair["NN_score"] = nearest
            for f in FOLDS:
                full_fold = full[:, f-1]
                prefix = dict(condition=condition, fold=f)
                pooled.append({**prefix, **nn_pool, **evaluate_group(labels, full_fold, "KinSPEC")})
                for kinase, idx in groups.items():
                    per_target.append({**prefix, "kinase_id": kinase,
                                       **nn_by_kinase[kinase],
                                       **evaluate_group(labels[idx], full_fold[idx], "KinSPEC")})
                pair["fold"] = f
                pair["KinSPEC_score"] = full_fold
                pair.to_csv(output, index=False, header=(count == 0), chunksize=65536)
                count += len(pair)
                align.append({**prefix, "n_source_rows": len(frm), "n_rows_with_both_scores": len(pair),
                              "n_row_ids": frm.test_row_id.nunique(), "n_kinases": len(groups),
                              "n_unique_input_smiles": n_smiles, "n_active": int(labels.sum()),
                              "n_missing_NN_rows": 0, "n_missing_KinSPEC_rows": 0,
                              "aligned_full_panel": str(path), "nn_scores": str(nn_path)})
            print(f"{condition}: wrote {len(frm):,} pairs x 5 folds, {len(groups)} kinases", flush=True)
    tmp.replace(long_path)
    pooled, per_target = pd.DataFrame(pooled), pd.DataFrame(per_target)
    save_csv(pooled, RESULTS / "pooled_by_fold.csv")
    save_csv(per_target, RESULTS / "per_kinase_by_fold.csv")
    save_csv(pd.DataFrame(align), AUDIT / "alignment_by_fold.csv")
    save_csv(pd.DataFrame(label_checks), AUDIT / "source_label_order.csv")
    summarize(pooled, per_target)
    print(f"Saved {count:,} paired scores, {len(pooled)} pooled and {len(per_target)} kinase/fold panels.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries-only", action="store_true",
                        help="Rebuild summaries from the saved pooled and per-kinase fold metrics.")
    if parser.parse_args().summaries_only:
        input_dir = ROOT / "results"
        pooled = pd.read_csv(input_dir / "pooled_by_fold.csv", float_precision="round_trip")
        per_target = pd.read_csv(input_dir / "per_kinase_by_fold.csv", float_precision="round_trip",
                                 dtype={"kinase_id": str})
        RESULTS.mkdir(parents=True, exist_ok=True)
        summarize(pooled, per_target)
    else:
        main()

