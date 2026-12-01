"""Compare full and ligand-only KinSPEC on the five evaluated 10–50 band panels.

From the repository root, run:
    python others/screening_controls/ligand_only_ablation/compare_full_vs_exp2.py
By default, the script reads this module's results/ and writes the S24 tables
to reproduced/full_vs_exp2/. Set KINSPEC_RESULTS_DIR to use alternative inputs
or KINSPEC_REPRODUCED_DIR to select another output root.
"""
import numpy as np
import pandas as pd

from common import BASE, EXP2
from wilcoxon_ablation import INPUT_DIR, REPRODUCED, SOURCES, holm, load_target_means, test_differences

METRICS = ('AUROC', 'EF1', 'EF5')


def export_si_tables(summary, out):
    tests = summary.set_index(['dataset', 'cohort', 'metric'], verify_integrity=True)
    # Select each complete family in SI row order. Missing tests must fail the export.
    kiba_keys = [(dataset, 'seen', metric)
                 for dataset in ('KIBA_LUDe', 'KIBA_unaugmented') for metric in METRICS]
    vsds_keys = [('VSDS-VD', 'vsds_vd', metric) for metric in METRICS]
    kiba = tests.loc[kiba_keys].reset_index()
    vsds = tests.loc[vsds_keys].reset_index()

    kiba['p_two_sided_holm_6'] = holm(kiba['p_two_sided_raw'])
    vsds['p_two_sided_holm_3'] = holm(vsds['p_two_sided_raw'])
    kiba.to_csv(out / 'kiba_seen_AUROC_EF1_EF5_holm6.csv', index=False, columns=[
        'dataset', 'cohort', 'metric', 'n_kinases', 'KinSPEC_mean', 'exp2_mean',
        'KinSPEC_median', 'exp2_median', 'p_two_sided_raw', 'p_two_sided_holm_6',
    ])
    vsds.to_csv(out / 'vsds_vd_AUROC_EF1_EF5_holm3.csv', index=False, columns=[
        'dataset', 'metric', 'n_kinases', 'KinSPEC_mean', 'KinSPEC_median',
        'exp2_mean', 'exp2_median', 'p_two_sided_raw', 'p_two_sided_holm_3',
    ])


def main():
    counts = ['n_pairs', 'n_active', 'n_inactive', 'n_folds']
    # The archived exploratory tests provide an optional cross-check of the raw statistics.
    archive_path = INPUT_DIR / 'wilcoxon/all_paired_tests.csv'
    archived = None
    if archive_path.is_file():
        archived = pd.read_csv(archive_path, float_precision='round_trip')
        archived = archived[archived.ablation.eq(EXP2)].set_index(['dataset','cohort','metric'])
    target_tables, summaries = [], []
    for dataset, directory in SOURCES.items():
        data = load_target_means(directory, dataset)
        for cohort, panel in data.groupby('cohort', sort=False):
            full = panel[panel.experiment.eq(BASE)].set_index('kinase_id').sort_index()
            ligand = panel[panel.experiment.eq(EXP2)].set_index('kinase_id').sort_index()
            pd.testing.assert_frame_equal(full[counts], ligand[counts])
            target = full[counts].copy()
            for metric in METRICS:
                a, b = full[metric], ligand[metric]
                if not (np.isfinite(a) & np.isfinite(b)).all():
                    raise ValueError(f'Incomplete pairs in {dataset}/{cohort}/{metric}')
                target[f'KinSPEC_{metric}'], target[f'exp2_{metric}'] = a, b
                delta = a-b
                target[f'KinSPEC_minus_exp2_{metric}'] = delta
                test = test_differences(delta.to_numpy())
                if archived is not None:
                    hist = archived.loc[dataset,cohort,metric]
                    for key in ['p_two_sided_raw','n_positive','n_zero','n_negative','W_plus','W_minus']:
                        np.testing.assert_allclose(hist[key], test[key], rtol=1e-13, atol=0)
                summaries.append(dict(dataset=dataset, cohort=cohort, metric=metric, n_kinases=len(target),
                                      KinSPEC_mean=a.mean(), exp2_mean=b.mean(),
                                      KinSPEC_median=a.median(), exp2_median=b.median(), **test))
            target_tables.append(target.assign(dataset=dataset,cohort=cohort).reset_index())
    out = REPRODUCED/'full_vs_exp2'
    out.mkdir(parents=True, exist_ok=True)
    detail = pd.concat(target_tables,ignore_index=True).set_index(['dataset','cohort','kinase_id'])
    if len(detail) != 394 or not detail.index.is_unique:
        raise ValueError('Unexpected number of panel/kinase pairs')
    detail.to_csv(out/'per_target.csv')
    summary = pd.DataFrame(summaries)
    summary.to_csv(out/'summary.csv',index=False)
    export_si_tables(summary, out)
    print(summary[['dataset','cohort','metric','KinSPEC_mean','exp2_mean','KinSPEC_median',
                   'exp2_median','n_positive','n_zero','n_negative','p_two_sided_raw']].to_string(
                       index=False,float_format=lambda x:f'{x:.9g}'))


if __name__ == '__main__':
    main()
