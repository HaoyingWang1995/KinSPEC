"""Reproduce historical KIBA ranking metrics and unweighted per-target summaries."""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from enrichment import calculate_ef


def ranking(labels, scores):
    n = len(labels)
    active = int(labels.sum())
    ef = calculate_ef(labels, scores, (0.5, 1.0, 2.0, 5.0, 10.0))
    values = dict(ROC_AUC=np.nan, PR_AUC=np.nan, BEDROC_80_5=np.nan, **ef)
    if active == 0:
        values['BEDROC_80_5'] = 0.0
    if 0 < active < n:
        p, r, _ = precision_recall_curve(labels, scores)
        values.update(ROC_AUC=roc_auc_score(labels, scores), PR_AUC=auc(r, p))
        # Same normalized exponential rank average as the historical KIBA evaluator.
        ranks = np.flatnonzero(labels[np.argsort(scores)[::-1]]) + 0.5
        best = np.exp(-80.5 * (np.arange(active) + 0.5) / n).mean()
        worst = best * np.exp(-80.5 * (n - active) / n)
        observed = np.exp(-80.5 * ranks / n).mean()
        values['BEDROC_80_5'] = (observed - worst) / (best - worst)
    return values


def write_csv(frame, folder, filename):
    tmp = folder / (filename + '.tmp')
    frame.to_csv(tmp, index=False)
    os.replace(tmp, folder / filename)


def summarize(frame, folder):
    groups = frame.groupby('uniprot_id', sort=True).indices
    labels = frame.label.to_numpy()
    target_rows, pooled_rows = [], []
    for fold in range(1, 6):
        scores = frame[f'prob_fold_{fold}'].to_numpy()
        pooled = ranking(labels, scores)
        pooled_rows.append(dict(fold=fold, rows=len(frame), active=int(labels.sum()), **pooled))
        for uid, idx in groups.items():
            selected = labels[idx]
            if len(idx) >= 10:
                target_rows.append(dict(fold=fold, uniprot_id=uid, rows=len(idx), active=int(selected.sum()),
                                        **ranking(selected, scores[idx])))
    targets = pd.DataFrame(target_rows)
    pooled = pd.DataFrame(pooled_rows)
    keys = list(pooled.columns[3:])
    metrics = targets.groupby('fold')[keys]
    aggregations = {'pooled': pooled.set_index('fold')[keys],
                    'per_target_mean': metrics.mean(), 'per_target_median': metrics.median()}
    by_fold = pd.concat(aggregations, names=['aggregation', 'fold']).reset_index()
    long = by_fold.melt(id_vars=['aggregation', 'fold'], var_name='metric', value_name='value')
    summary = long.groupby(['aggregation', 'metric']).value.agg(
        folds='count', mean='mean', sd_sample='std', sd_population=lambda x: x.std(ddof=0)).reset_index()
    write_csv(pooled, folder, 'pooled_by_fold.csv')
    write_csv(targets, folder, 'per_target_by_fold.csv')
    write_csv(by_fold, folder, 'aggregates_by_fold.csv')
    write_csv(summary, folder, 'summary.csv')
