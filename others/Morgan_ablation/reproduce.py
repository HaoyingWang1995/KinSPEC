"""Rebuild Tables S9A, S9B and S10 from archived folds and full-pool pair scores.

Run python others/Morgan_ablation/reproduce.py. The S10 percentile intervals use 1,000
pair bootstraps (seed 42); the paired AUROC difference uses 2,000 bootstraps (seed 7).
Use NumPy 1.26.4 for the original score tie order. Training uses the existing notebooks
in others/Morgan_ablation/Morgan_test/ and the two model archives Morgan_raw.tar.gz and
KinSPEC.tar.gz from model/download_model_hf.py. Full-pool prediction for both models
is available in ../molecular_representations/vsds_screening/full_pool.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from compare_targets import main as compare_targets

HERE = Path(__file__).resolve().parent
OUT = HERE / "reproduced"
BANDS = ("10_50","20_60","30_70","40_80","50_90","60_100")
METHODS = ("raw Morgan", "LSAE")


def band_table():
    raw = pd.read_csv(HERE / "shap_radius_analysis/all_bands_v2/per_band_fold_metrics.csv", float_precision="round_trip")
    metrics = ("EF0.5%", "EF1.0%", "EF2.0%", "EF5.0%", "AUROC", "BEDROC")
    rows = []
    for band in BANDS:
        for metric in metrics:
            w = raw[raw.band == band].pivot(index="fold", columns="model", values=metric)
            if w.index.tolist() != [1,2,3,4,5] or w.isna().any().any():
                raise ValueError(f"Incomplete pair of fold scores for {band}")
            delta = w.lsae-w.morgan
            rows.append(dict(band=band,metric=metric,morgan_mean=w.morgan.mean(),morgan_sd=w.morgan.std(),
                             lsae_mean=w.lsae.mean(),lsae_sd=w.lsae.std(),diff=delta.mean(),
                             folds_lsae_higher=int((delta>0).sum()),paired_t_p=stats.ttest_rel(w.lsae,w.morgan).pvalue))
    pd.DataFrame(rows).to_csv(OUT / "per_band_summary.csv",index=False)


def metrics(y, scores):
    n, a = len(y), int(y.sum())
    ranked = y[np.argsort(scores)[::-1]]
    ranks = np.flatnonzero(ranked == 1) + 1
    alpha = 80.5
    def rie(r):
        return np.exp(-alpha * (r - 0.5) / n).mean() / ((1 - np.exp(-alpha)) / alpha)
    best, worst = rie(np.arange(1, a+1)), rie(np.arange(n-a+1,n+1))
    values = [roc_auc_score(y, scores), (rie(ranks)-worst)/(best-worst)]
    for pct in (0.5,1,2,5):
        k = max(1, int(n*pct/100))
        values.append(ranked[:k].mean()/y.mean())
    return values


def pooled_table():
    frame = pd.read_csv(HERE / "data/full_pool_pair_scores.csv.gz",float_precision="round_trip")
    y = frame.label.to_numpy(dtype=np.int8)
    if not np.array_equal(frame.row_id, np.arange(len(frame))) or len(y) != 49706 or y.sum()!=1198:
        raise ValueError("Invalid VSDS-VD rows or labels")
    scores = [frame[key].to_numpy(dtype=np.float32) for key in METHODS]
    rng = np.random.default_rng(42)
    replicates = []
    for _ in range(1000):
        b = rng.choice(len(y), len(y), replace=True)
        if y[b].min() != y[b].max():
            replicates.append([metrics(y[b], s[b]) for s in scores])
    intervals = np.percentile(replicates,[2.5,97.5],axis=0)
    table = pd.DataFrame({"metric":["AUROC","BEDROC","EF0.5%","EF1%","EF2%","EF5%"]})
    for j,key in enumerate(METHODS):
        table[key+"_value"] = metrics(y,scores[j])
        table[key+"_lo"],table[key+"_hi"] = intervals[:,j]
    table.to_csv(OUT / "pool_model_metrics.csv", index=False)

    rng = np.random.default_rng(7)
    differences = []
    for _ in range(2000):
        b = rng.choice(len(y),len(y),replace=True)
        if y[b].min() != y[b].max():
            differences.append(roc_auc_score(y[b],scores[1][b]) - roc_auc_score(y[b],scores[0][b]))
    lo,hi = np.percentile(differences,[2.5,97.5])
    pd.DataFrame([dict(contrast="LSAE minus raw Morgan",n_replicates=len(differences),seed=7,
                       observed=table["LSAE_value"][0]-table["raw Morgan_value"][0],
                       mean=np.mean(differences),lo=lo,hi=hi)]).to_csv(OUT / "paired_AUROC_difference.csv",index=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    band_table()
    compare_targets()
    pooled_table()

