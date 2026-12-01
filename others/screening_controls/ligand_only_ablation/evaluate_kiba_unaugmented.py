"""Calculate fixed-split per-kinase metrics on the two measured-only KIBA test sets."""
from itertools import product

import numpy as np
import pandas as pd

from common import BASE, COHORTS, EXP2, EXP3, EXPERIMENTS, FOLDS, RESULTS, pred_path
from evaluate import METRICS, audit_embedding, rank_metrics
from evaluate_vsds_vd import COMPARISONS, COUNTS, average_folds

DATASET = 'kiba_unaugmented'
OUT = RESULTS / DATASET
PAIR = ['row_id', 'augmented_row_id', 'kinase_id', 'molecule_id', 'embedding_id',
        'KIBA', 'y_true', 'source']


def save(name, frame):
    dest = OUT / (name + '.csv')
    temp = dest.with_suffix('.csv.partial')
    frame.to_csv(temp, index=False, na_rep='NA')
    temp.replace(dest)


def load_scores(experiment, fold, cohort):
    path = pred_path(experiment, fold, f'{DATASET}_{cohort}')
    frame = pd.read_csv(path, usecols=[*PAIR, 'score', 'experiment', 'fold', 'cohort', 'dataset'],
                        dtype={'score':np.float32, 'embedding_id':str, 'molecule_id':str, 'kinase_id':str})
    if (frame.empty or frame[PAIR].isna().any().any()
            or not np.array_equal(frame.row_id, np.arange(len(frame)))
            or not frame.experiment.eq(experiment).all() or not frame.fold.eq(fold).all()
            or not frame.cohort.eq(cohort).all() or not frame.dataset.eq(DATASET).all()
            or not frame.score.between(0, 1).all()
            or not frame.source.isin(['KIBA_active', 'KIBA_inactive']).all()
            or not np.array_equal(frame.y_true, frame.KIBA.le(3).astype(int))
            or not np.array_equal(frame.source.eq('KIBA_active'), frame.y_true.eq(1))):
        raise ValueError(f'Invalid identity, score or ground truth in {path}')
    return frame


def summarize_targets(table, keys, mean_name, median_name):
    groups = table.groupby(keys, sort=False)
    counts = groups[COUNTS].sum()
    counts['n_kinases'] = groups.kinase_id.nunique()
    counts['n_kinases_with_fewer_than_10_pairs'] = groups.n_pairs.agg(lambda n: int((n < 10).sum()))
    counts = counts.join(groups[METRICS].count().add_prefix('n_kinases_with_'))
    save(mean_name, counts.join(groups[METRICS].mean()).reset_index())
    save(median_name, counts.join(groups[METRICS].median()).reset_index())


def paired_results(folds):
    keys = ['fold', 'cohort', 'kinase_id', *COUNTS]
    indexed = folds.set_index(['experiment', *keys])[METRICS].sort_index()
    comparisons = []
    for lhs, rhs in COMPARISONS:
        a, b = indexed.loc[lhs], indexed.loc[rhs]
        if not a.index.is_unique or not a.index.equals(b.index):
            raise ValueError(f'Unmatched fold/kinase observations for {lhs} and {rhs}')
        comparisons.append((a - b).assign(lhs=lhs, rhs=rhs).reset_index())
    diffs = pd.concat(comparisons, ignore_index=True)
    save('paired_differences_by_fold_kinase', diffs)
    keys = ['lhs', 'rhs', 'cohort']
    paired_means = average_folds(diffs, [*keys, 'kinase_id'])
    save('paired_differences_by_kinase', paired_means)
    summarize_targets(paired_means, keys, 'paired_differences_macro', 'paired_differences_median')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kinases, pooled, score_checks = [], [], []
    for cohort in COHORTS:
        ids = None
        for exp, fold in product([BASE, *EXPERIMENTS], FOLDS):
            df = load_scores(exp, fold, cohort)
            if ids is None:
                ids = df[PAIR].copy()
            elif not df[PAIR].equals(ids):
                raise ValueError(f'Test membership, raw sequence or labels differ in {cohort}: {exp}/{fold}')
            run = dict(experiment=exp, cohort=cohort, fold=fold)
            for kinase_id, group in df.groupby('kinase_id', sort=False):
                measures = rank_metrics(group.y_true.to_numpy(), group.score.to_numpy())
                kinases.append(dict(**run, kinase_id=kinase_id, **measures))
            pooled.append(dict(**run, **rank_metrics(df.y_true.to_numpy(), df.score.to_numpy())))
            if exp in (EXP2, EXP3):
                score_checks.append(dict(**run, **audit_embedding(df, cohort)))
        print(f'{cohort}: {len(ids):,} identical pair rows, {ids.kinase_id.nunique()} targets, '
              f'{int(ids.y_true.sum()):,} actives; verified all 20 model/fold inputs.', flush=True)
    folds = pd.DataFrame(kinases)
    save('per_fold_per_kinase', folds)
    keys = ['experiment', 'cohort']
    targets = average_folds(folds, [*keys, 'kinase_id'])
    save('per_kinase_five_fold_mean', targets)
    summarize_targets(targets, keys, 'macro_summary', 'median_by_kinase')
    pooled = pd.DataFrame(pooled)
    save('pooled_by_fold', pooled)
    save('pooled_five_fold_mean', average_folds(pooled, keys))
    paired_results(folds)
    save('ligand_only_score_checks', pd.DataFrame(score_checks))
    print(f'Saved {len(folds)} per-fold/per-target rows and {len(targets)} five-fold target means to {OUT}')


if __name__ == '__main__':
    main()
