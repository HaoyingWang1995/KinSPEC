"""Evaluate the six retuned raw Morgan bands. Run python others/Morgan_ablation/evaluate_raw_bands.py.

The per-target metric definitions, column names and five-fold sample SD follow
the KinSPEC LSAE per-target evaluation. Every model scores the same VSDS rows.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ANALYSIS = Path(__file__).resolve().parent
PROJECT = ANALYSIS.parents[1]
OUT = ANALYSIS / "reproduced/raw_morgan_bands"
from evaluate_lsae_bands import (
    BANDS, FOLDS, METRIC_NAMES, all_metrics, klifs_map, summarise,
)

THREADS = 8


def load_input():
    vsds = pd.read_csv(
        PROJECT / "dataset/VSDS_truedecoy_integrated_data_with_protein_seq.csv",
        usecols=["small_molecule_id", "uniprot_id", "original_id", "molecule_label", "Morgan", "KLIFS"],
        dtype={"small_molecule_id": str, "Morgan": str},
    )
    if (vsds.isna().any().any() or not vsds.molecule_label.isin([0, 1]).all()
            or vsds.duplicated(["uniprot_id", "small_molecule_id"]).any()):
        raise ValueError("Incomplete or duplicate VSDS records, or nonbinary labels")

    kinase_dir = PROJECT / "feature_embedding/Kinase_test_MCA"
    kinase_ref = pd.read_csv(kinase_dir / "human_482_typical_kinase_1955bit.csv")
    kinase_values = pd.read_csv(
        kinase_dir / "MCA_klifs_482_200D_features.csv", skiprows=1, header=None
    ).to_numpy(dtype=np.float32)
    if kinase_values.shape != (len(kinase_ref), 200) or not np.isfinite(kinase_values).all():
        raise ValueError("Invalid kinase reference matrix")
    mapped = klifs_map(vsds, kinase_ref, kinase_values)
    if any(row is None for row in mapped):
        raise ValueError("Unmapped VSDS kinase sequence")

    fingerprints = vsds.pop("Morgan")
    if not fingerprints.str.len().eq(4096).all():
        raise ValueError("Expected 4096 bits per Morgan fingerprint")
    features = np.empty((len(vsds), 4296), dtype=np.float32)
    for start in range(0, len(vsds), 2048):
        chunk = fingerprints.iloc[start:start + 2048]
        bits = np.frombuffer("".join(chunk).encode("ascii"), dtype=np.uint8) - ord("0")
        if bits.max() > 1:
            raise ValueError("Unexpected character in a Morgan fingerprint")
        features[start:start + len(chunk), :4096] = bits.reshape(len(chunk), 4096)
    features[:, 4096:] = np.stack(mapped)
    matrix = xgb.DMatrix(features, feature_names=list(map(str, range(4296))), nthread=THREADS)
    return vsds.drop(columns="KLIFS"), matrix


def main():
    vsds, matrix = load_input()
    y = vsds.molecule_label.to_numpy()
    groups = vsds.groupby("uniprot_id", sort=True).indices
    if any(np.unique(y[idx]).size != 2 for idx in groups.values()):
        raise ValueError("Single-class target in VSDS")
    rows = []
    predictions = vsds.copy()
    predictions.insert(0, "source_row_0based", vsds.index)
    print(f"Loaded {len(y)} VSDS observations across {len(groups)} targets", flush=True)
    for band in BANDS:
        for fold in FOLDS:
            model = xgb.Booster()
            model.load_model(
                PROJECT / "model/Morgan_raw" /
                f"KinSPEC_MCA_training_band_{band}_fold{fold}_rawmorgan_model_v4.json"
            )
            model.set_param({"device": "cpu", "nthread": THREADS})
            scores = model.predict(matrix)
            if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
                raise ValueError(f"Invalid probabilities for {band} fold {fold}")

            # The per-target evaluator ranks float64 scores in source row order.
            scores = scores.astype(np.float64)
            predictions[f"probability_{band}_fold{fold}"] = scores
            for target, idx in groups.items():
                labels = y[idx]
                rows.append({
                    "band": band, "fold": fold, "uniprot_id": target, "n_compounds": len(idx),
                    "n_active": int(labels.sum()), "active_fraction": labels.mean(),
                    **all_metrics(labels, scores[idx]),
                })
            print(f"{band} fold {fold} completed", flush=True)

    detail = pd.DataFrame(rows)
    keys = ["band", "uniprot_id"]
    summary = summarise(detail, keys, ddof=1)
    counts = detail[keys + ["n_compounds", "n_active", "active_fraction"]].drop_duplicates()
    summary = counts.merge(summary, on=keys, validate="one_to_one")
    if (not summary.n_folds.eq(len(FOLDS)).all()
            or not np.isfinite(detail[METRIC_NAMES].to_numpy()).all()):
        raise ValueError("Incomplete five-fold metrics")

    OUT.mkdir(parents=True, exist_ok=True)
    detail.to_csv(OUT / "vsds_per_target_per_fold_metrics.csv", index=False)
    summary.to_csv(OUT / "vsds_per_target_metrics_by_band.csv", index=False)
    predictions.to_csv(OUT / "vsds_predictions.csv.gz", index=False,
               float_format="%.17g", compression={"method": "gzip", "compresslevel": 3})
    print(f"Saved {len(detail)} fold results and {len(summary)} five-fold summaries to {OUT}")


if __name__ == "__main__":
    main()
