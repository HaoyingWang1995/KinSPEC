"""Rebuild all reported results from the archived validation and KIBA pair scores."""
from itertools import product
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import BASE, EXP1, EXP2, EXP3, EXPERIMENTS, FOLDS, COHORTS, RESULTS, pred_path

METRICS = ['AUROC', 'BEDROC', 'EF1', 'EF5', 'EF10']
KEYS = ['experiment','cohort','kinase_id']
PAIRS = [(BASE, EXP1), (BASE, EXP2), (EXP2, EXP3), (EXP1, EXP3)]


def save(records, name):
    pd.DataFrame(records).to_csv(RESULTS / (name + '.csv'), index=False, na_rep='NA')


def auroc(y, score):
    return roc_auc_score(y, score) if np.unique(y).size == 2 else np.nan


def rank_metrics(y, score):
    n = len(y)
    a = int(y.sum())
    order = np.argsort(score)[::-1]  # Reference uses the NumPy default tie ordering.
    ranked = y[order]
    ef = []
    for p in (1, 5, 10):
        top = max(1, int(n * p / 100))
        ef.append((ranked[:top].sum()/top)/(a/n) if a else 0.)
    if a == 0:
        bedroc = 0.
    elif a == n:
        bedroc = np.nan
    else:
        def rie(ranks):
            c = (1 - np.exp(-80.5)) / 80.5
            return np.exp(-80.5 * ((ranks - 0.5) / n)).mean() / c
        observed = rie(np.flatnonzero(ranked == 1) + 1)
        best = rie(np.arange(1, a + 1))
        worst = rie(np.arange(n - a + 1, n + 1))
        bedroc = (observed - worst) / (best - worst)
    return dict(n_pairs=n, n_active=a, n_inactive=n-a, AUROC=auroc(y, score),
                BEDROC=bedroc, EF1=ef[0], EF5=ef[1], EF10=ef[2])


def audit_embedding(frame, subsets):
    group = frame.groupby('embedding_id', sort=False)
    stats = group.score.agg(['min', 'max'])
    bad = (stats['min'] != stats['max'])
    if bad.any():
        raise RuntimeError(f'Identical ligand vectors have different scores on {subsets}')
    return {'scope':subsets, 'n_rows':len(frame), 'unique_embeddings':len(stats),
            'embeddings_across_kinases': (np.nan if subsets == 'valid+seen+unseen' else
                                          int((group.kinase_id.nunique() > 1).sum())),
            'max_abs_score_difference':float((stats['max']-stats['min']).max()),
            'inconsistent_embeddings':int(bad.sum())}


def subset_stat(frame):
    return {'n_pairs':len(frame), 'n_active':int(frame.y_true.sum()),
            'n_inactive':int((frame.y_true==0).sum()),
            'AUROC':auroc(frame.y_true, frame.score)}


def summarize_targets(folds):
    by_target = folds.groupby(KEYS, sort=False)
    if not (by_target.size() == 5).all():
        raise RuntimeError('Incomplete fold coverage')
    targets = by_target[['n_pairs','n_active','n_inactive']].first()
    targets['n_folds'] = by_target.fold.nunique()
    targets['n_folds_with_AUROC'] = by_target.AUROC.count()
    targets = targets.join(by_target[METRICS].mean()).reset_index()
    save(targets, 'per_kinase_five_fold_mean')
    by_cohort = targets.groupby(['experiment','cohort'],sort=False)
    macro = by_cohort[['n_pairs','n_active','n_inactive']].sum()
    macro['n_kinases'] = by_cohort.kinase_id.size()
    macro['n_kinases_with_AUROC'] = by_cohort.AUROC.count()
    macro = macro.join(by_cohort[METRICS].mean()).reset_index()
    save(macro, 'kiba_macro_summary')
    fold_macro = folds.groupby(['experiment','fold','cohort'],sort=False)
    table = fold_macro[METRICS].mean()
    table['n_kinases'] = fold_macro.size()
    table['n_kinases_with_AUROC'] = fold_macro.AUROC.count()
    save(table.reset_index(), 'kiba_macro_by_fold')


def paired_differences(folds):
    index = ['fold','cohort','kinase_id','n_pairs','n_active','n_inactive']
    wide = folds.set_index(['experiment',*index]).sort_index()
    dfs = []
    for lhs, rhs in PAIRS:
        a = wide.loc[lhs, METRICS]
        b = wide.loc[rhs, METRICS]
        assert a.index.equals(b.index)
        dfs.append((a-b).reset_index().assign(lhs=lhs,rhs=rhs))
    all_folds = pd.concat(dfs, ignore_index=True)
    save(all_folds, 'paired_differences_by_fold_kinase')
    keys = ['lhs','rhs','cohort']
    target = all_folds.groupby([*keys,'kinase_id'], sort=False)[METRICS].mean().reset_index()
    save(target, 'paired_differences_by_kinase')
    by_cohort = target.groupby(keys,sort=False)
    macro = by_cohort[METRICS].mean()
    macro['n_kinases'] = by_cohort.size()
    macro['n_kinases_with_AUROC'] = by_cohort.AUROC.count()
    save(macro.reset_index(), 'paired_differences_macro')


def main():
    targets, audits, special, special_targets, val_oof = [], [], [], [], []
    anchors = {}
    val_cols = ['band_row_id','source','y_true','score','embedding_id','kinase_id']
    identity = ['row_id','kinase_id','y_true','source','embedding_id']
    for fold, exp in product(FOLDS, [BASE, *EXPERIMENTS]):
        audit_parts = []
        if exp in [EXP2, EXP3]:
            valid = pd.read_csv(pred_path(exp, fold, 'valid'), usecols=val_cols,
                                dtype={'score':'float32','y_true':'uint8'})
            audit_cols = ['embedding_id','kinase_id','score']
            audits.append(dict(experiment=exp,fold=fold,**audit_embedding(valid,'valid')))
            audit_parts.append(valid[audit_cols])
            if exp == EXP2:
                val = valid[valid.source.isin(['DUDE','DUDZ'])].copy()
                val_oof.append(val)
                special.append(dict(dataset='validation_DUDE_DUDZ', fold=str(fold),
                                    aggregation='within_fold_all_pairs', **subset_stat(val)))
        for cohort in COHORTS:
            frame = pd.read_csv(pred_path(exp,fold,cohort),usecols=[*identity,'score'],
                                dtype={'score':'float32','y_true':'uint8'})
            if cohort not in anchors:
                anchors[cohort] = frame[identity].copy()
            elif not frame[identity].equals(anchors[cohort]):
                raise RuntimeError(f'Test pair, label or row order differs for {exp}/{fold}/{cohort}')
            assert np.isfinite(frame.score).all() and frame.score.between(0,1).all()
            for kinase, g in frame.groupby('kinase_id',sort=False):
                targets.append(dict(experiment=exp,fold=fold,cohort=cohort,kinase_id=kinase,
                                    **rank_metrics(g.y_true.to_numpy(),g.score.to_numpy())))
            if exp in [EXP2, EXP3]:
                audit_parts.append(frame[audit_cols])
                audits.append(dict(experiment=exp,fold=fold,**audit_embedding(frame,cohort)))
            if exp == EXP2:
                sub = frame[frame.source.isin(['KIBA_active','LUDe_decoy'])]
                assert (sub.source.eq('KIBA_active') == sub.y_true.eq(1)).all()
                special.append(dict(dataset='KIBA_'+cohort,fold=str(fold),
                                    aggregation='within_fold_all_pairs',**subset_stat(sub)))
                for kinase, g in sub.groupby('kinase_id',sort=False):
                    special_targets.append(dict(cohort=cohort,fold=fold,kinase_id=kinase,**subset_stat(g)))
        if audit_parts:
            audits.append(dict(experiment=exp,fold=fold,
                               **audit_embedding(pd.concat(audit_parts),'valid+seen+unseen')))
        print(f'Evaluated {exp} fold {fold}',flush=True)

    val = pd.concat(val_oof)
    assert val.band_row_id.is_unique
    special.append(dict(dataset='validation_DUDE_DUDZ',fold='all',
                        aggregation='pooled_out_of_fold_unique_pairs',**subset_stat(val)))
    # An arithmetic fold mean uses the per-fold AUROCs, without pooling KIBA replicates.
    detail = pd.DataFrame(special)
    for dataset,g in detail[detail.aggregation=='within_fold_all_pairs'].groupby('dataset'):
        counts = val if dataset=='validation_DUDE_DUDZ' else None
        counts_out = {c:int(g[c].sum() if counts is not None else g.iloc[0][c])
                      for c in ['n_pairs','n_active','n_inactive']}
        special.append(dict(dataset=dataset,fold='all',aggregation='mean_of_five_fold_pair_AUROCs',
                            **counts_out,AUROC=g.AUROC.mean()))
    save(special, 'decoy_separability_AUROC')
    df = pd.DataFrame(special_targets)
    save(df,'decoy_separability_KIBA_by_fold_kinase')
    groups = df.groupby(['cohort','kinase_id'])
    mean = groups[['n_pairs','n_active','n_inactive']].first().join(groups.AUROC.mean()).reset_index()
    save(mean,'decoy_separability_KIBA_by_kinase')
    macro = mean.groupby('cohort').AUROC.agg(['mean','count','size']).reset_index().rename(
        columns={'mean':'AUROC','count':'n_kinases_with_AUROC','size':'n_kinases'})
    save(macro,'decoy_separability_KIBA_macro')
    save(audits,'ligand_only_score_checks')
    folds = pd.DataFrame(targets)
    save(folds,'per_fold_per_kinase')
    summarize_targets(folds)
    paired_differences(folds)


if __name__ == '__main__':
    main()

