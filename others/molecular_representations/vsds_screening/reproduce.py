"""Rebuild Table S33 from paired predictions. Run python others/molecular_representations/vsds_screening/reproduce.py.

The reference orders tied scores with NumPy 1.26.4 default argsort on float64 probabilities.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from paired_statistics import holm, test_differences

HERE = Path(__file__).resolve().parent
MODELS = ("KinSPEC417", "PCA786", "SVD732", "RP961")
METRICS = ("AUROC", "EF1", "EF5")


def by_target(frame, model):
    records = []
    for kinase, group in frame.groupby("kinase_id", sort=True):
        scores = group[model].to_numpy(dtype=np.float64)
        y = group.label.to_numpy()
        ranked = y[np.argsort(scores)[::-1]]
        n, active = len(y), int(y.sum())
        result = dict(uniprot_id=kinase, n_pairs=n, n_active=active, AUROC=roc_auc_score(y, scores))
        for pct in (1, 5):
            size = max(1, int(n * pct / 100))
            result[f"EF{pct}"] = (ranked[:size].sum()/size)/(active/n)
        records.append(result)
    return pd.DataFrame(records).set_index("uniprot_id")


def main():
    out = HERE / "reproduced"
    out.mkdir(exist_ok=True)
    frame = pd.read_csv(HERE / "data/vsds_predictions.csv.gz", float_precision="round_trip")
    if (len(frame) != 49706 or frame.label.sum() != 1198 or frame.kinase_id.nunique() != 34
            or frame.duplicated(["kinase_id", "compound_id"]).any()
            or not np.array_equal(frame.row_id, np.arange(len(frame)))
            or not frame[list(MODELS)].apply(lambda col: col.between(0, 1).all()).all()):
        raise ValueError("Unexpected full-pool VSDS-VD cohort or scores")
    baseline = by_target(frame, MODELS[0])
    details, summary, tests = [], [], []
    for model in MODELS:
        table = by_target(frame, model)
        details.append(table.assign(model=model).reset_index())
        summary.append(dict(model=model, n_kinases=len(table), **{
            f"{m}_{stat}":getattr(table[m],stat)() for m in METRICS for stat in ("mean","median")}))
        if model == MODELS[0]:
            continue
        rows = []
        for metric in METRICS:
            delta = table[metric] - baseline[metric]
            result = test_differences(delta.to_numpy())
            rows.append(dict(comparator=model, metric=metric, n_targets=len(delta), **result))
        panel = pd.DataFrame(rows)
        panel["p_holm_3_metrics"] = holm(panel.p_two_sided_raw)
        tests.append(panel)
    pd.concat(details).to_csv(out / "per_target.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "S33_summary.csv", index=False)
    pd.concat(tests).to_csv(out / "S33_paired_tests.csv", index=False)


if __name__ == "__main__":
    main()

