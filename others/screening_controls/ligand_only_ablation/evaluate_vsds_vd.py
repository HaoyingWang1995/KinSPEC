"""Evaluate 20 fixed-split KinSPEC models from their VSDS-VD pair predictions."""
from itertools import product

import numpy as np
import pandas as pd

from common import BASE, EXP1, EXP2, EXP3, EXPERIMENTS, FOLDS, RESULTS, pred_path
from evaluate import METRICS, PAIRS, audit_embedding, rank_metrics

COHORT = 'vsds_vd'
OUT = RESULTS / COHORT
COUNTS = ['n_pairs', 'n_active', 'n_inactive']
PAIR_ID = ['row_id', 'molecule_id', 'kinase_id', 'y_true', 'embedding_id']
COMPARISONS = [*PAIRS, (EXP1, EXP2)]


def save(frame, name):
    path = OUT / (name + '.csv')
    tmp = path.with_suffix('.csv.partial')
    frame.to_csv(tmp, index=False, na_rep='NA')
    tmp.replace(path)


def read_predictions(experiment, fold):
    frame = pd.read_csv(pred_path(experiment, fold, COHORT),
                        usecols=[*PAIR_ID, 'experiment', 'fold', 'cohort', 'score'],
                        dtype={'molecule_id': str, 'kinase_id': str, 'embedding_id': str,
                               'score': np.float32})
    if (frame.empty or frame[PAIR_ID].isna().any().any()
            or not np.array_equal(frame.row_id.to_numpy(), np.arange(len(frame)))
            or not frame.experiment.eq(experiment).all() or not frame.fold.eq(fold).all()
            or not frame.cohort.eq(COHORT).all() or not frame.y_true.isin([0, 1]).all()
            or not frame.score.between(0, 1).all()):
        raise ValueError(f'Invalid VSDS-VD predictions for {experiment} fold {fold}')
    return frame


def scores(frame):
    return rank_metrics(frame.y_true.to_numpy(), frame.score.to_numpy())


def average_folds(table, groups):
    by_group = table.groupby(groups, sort=False)
    if (not by_group.fold.nunique().eq(len(FOLDS)).all()
            or not by_group.size().eq(len(FOLDS)).all()
            or not by_group[COUNTS].nunique().eq(1).all().all()):
        raise ValueError('Fold membership or VSDS-VD composition differs within groups')
    result = by_group[COUNTS].first()
    result['n_folds'] = by_group.fold.nunique()
    result['n_folds_with_AUROC'] = by_group.AUROC.count()
    return result.join(by_group[METRICS].mean()).reset_index()


def target_summaries(table, groups, mean_name, median_name):
    by_group = table.groupby(groups, sort=False)
    base = by_group[COUNTS].sum()
    base['n_kinases'] = by_group.kinase_id.nunique()
    for metric in METRICS:
        base[f'n_kinases_with_{metric}'] = by_group[metric].count()
    save(base.join(by_group[METRICS].mean()).reset_index(), mean_name)
    save(base.join(by_group[METRICS].median()).reset_index(), median_name)


def paired_summaries(folds):
    keys = ['fold', 'cohort', 'kinase_id', *COUNTS]
    indexed = folds.set_index(['experiment', *keys]).sort_index()
    differences = []
    for lhs, rhs in COMPARISONS:
        a = indexed.loc[lhs, METRICS]
        b = indexed.loc[rhs, METRICS]
        if not a.index.is_unique or not a.index.equals(b.index):
            raise ValueError(f'Fold/target test composition differs between {lhs} and {rhs}')
        differences.append((a - b).reset_index().assign(lhs=lhs, rhs=rhs))
    pairs = pd.concat(differences, ignore_index=True)
    save(pairs, 'paired_differences_by_fold_kinase')
    keys = ['lhs', 'rhs', 'cohort']
    targets = average_folds(pairs, [*keys, 'kinase_id'])
    save(targets, 'paired_differences_by_kinase')
    target_summaries(targets, keys, 'paired_differences_macro', 'paired_differences_median')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target_rows, pooled_rows, audits = [], [], []
    reference = None
    for experiment, fold in product([BASE, *EXPERIMENTS], FOLDS):
        frame = read_predictions(experiment, fold)
        if reference is None:
            reference = frame[PAIR_ID].copy()
        elif not reference.equals(frame[PAIR_ID]):
            raise ValueError(f'Test row/label/feature discrepancy for {experiment} fold {fold}')
        run = dict(experiment=experiment, fold=fold, cohort=COHORT)
        for kinase, target in frame.groupby('kinase_id', sort=False):
            target_rows.append(dict(**run, kinase_id=kinase, **scores(target)))
        pooled_rows.append(dict(**run, **scores(frame)))
        if experiment in [EXP2, EXP3]:
            audits.append(dict(**run, **audit_embedding(frame, COHORT)))
    folds = pd.DataFrame(target_rows)
    save(folds, 'per_fold_per_kinase')
    groups = ['experiment', 'cohort']
    targets = average_folds(folds, [*groups, 'kinase_id'])
    save(targets, 'per_kinase_five_fold_mean')
    target_summaries(targets, groups, 'macro_summary', 'median_by_kinase')
    pooled = pd.DataFrame(pooled_rows)
    save(pooled, 'pooled_by_fold')
    save(average_folds(pooled, groups), 'pooled_five_fold_mean')
    paired_summaries(folds)
    save(pd.DataFrame(audits), 'ligand_only_score_checks')
    print(f'Scored {len(reference):,} identical pairs from {reference.kinase_id.nunique()} '
          f'kinases in each of {len(pooled)} fold-model predictions; {OUT}')


if __name__ == '__main__':
    main()
