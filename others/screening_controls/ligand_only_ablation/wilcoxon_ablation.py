"""Rebuild the exploratory signed-rank tests in reproduced/wilcoxon/ from results/."""
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import shlex
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata

from common import BASE, EXPERIMENTS, save_json
from evaluate import METRICS

MODULE_DIR = Path(__file__).resolve().parent
INPUT_DIR = Path(os.environ.get('KINSPEC_RESULTS_DIR', MODULE_DIR / 'results')).expanduser().resolve()
REPRODUCED = Path(os.environ.get('KINSPEC_REPRODUCED_DIR', MODULE_DIR / 'reproduced')).expanduser().resolve()
OUTPUT = REPRODUCED / 'wilcoxon'
SOURCES = {
    'KIBA_LUDe': INPUT_DIR,
    'KIBA_unaugmented': INPUT_DIR / 'kiba_unaugmented',
    'VSDS-VD': INPUT_DIR / 'vsds_vd',
}
EXPECTED = {'seen': 172, 'unseen': 8, 'vsds_vd': 34}
DECIMALS = 12
ALPHA = .05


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


def load_target_means(directory, dataset):
    columns = ['experiment','cohort','kinase_id']
    table = pd.read_csv(directory / 'per_kinase_five_fold_mean.csv', float_precision='round_trip')
    folds = pd.read_csv(directory / 'per_fold_per_kinase.csv', float_precision='round_trip')
    if (table.duplicated(columns).any() or folds.duplicated([*columns, 'fold']).any()
            or set(table.experiment) != {BASE,*EXPERIMENTS}):
        raise ValueError(f'Invalid target or fold keys in {dataset}')
    grouped = folds.groupby(columns)
    if not grouped.fold.apply(lambda s: set(s)=={1,2,3,4,5}).all():
        raise ValueError(f'Missing fold in {dataset}')
    stored = table.set_index(columns).sort_index()
    reproduced = grouped[METRICS].mean().sort_index()
    pd.testing.assert_index_equal(stored.index, reproduced.index)
    np.testing.assert_allclose(stored[METRICS], reproduced, rtol=0, atol=1e-12, equal_nan=True)
    if not table.n_folds.eq(5).all():
        raise ValueError(f'Invalid fold count in {dataset}')
    return table


def file_sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    rows, diffs, digests = [], [], {}
    for dataset, directory in SOURCES.items():
        means = load_target_means(directory, dataset)
        for name in ['per_kinase_five_fold_mean.csv','per_fold_per_kinase.csv']:
            source = directory / name
            digests[str(source)] = file_sha256(source)
        for cohort, group in means.groupby('cohort', sort=False):
            full = group.loc[group.experiment==BASE].set_index('kinase_id').sort_index()
            if len(full) != EXPECTED[cohort]:
                raise ValueError(f'Unexpected number of kinases in {dataset}/{cohort}')
            for exp, metric in product(EXPERIMENTS, METRICS):
                other = group.loc[group.experiment==exp].set_index('kinase_id').sort_index()
                pd.testing.assert_index_equal(full.index, other.index)
                counts = ['n_pairs', 'n_active', 'n_inactive']
                pd.testing.assert_frame_equal(full[counts], other[counts])
                pair = pd.DataFrame({'full_value':full[metric], 'ablation_value':other[metric]})
                pair['delta'] = pair.full_value - pair.ablation_value
                valid = np.isfinite(pair.full_value) & np.isfinite(pair.ablation_value)
                if not valid.any():
                    raise ValueError(f'No evaluable pairs in {dataset}/{cohort}/{exp}/{metric}')
                fields = dict(dataset=dataset, cohort=cohort, ablation=exp, metric=metric)
                diffs.append(pair.reset_index().assign(**fields,included=valid.to_numpy()))
                rows.append(dict(**fields, n_kinases=len(pair), n_finite_pairs=int(valid.sum()),
                                 **test_differences(pair.delta[valid].to_numpy())))
    tests = pd.DataFrame(rows)
    if len(tests) != 75 or tests.duplicated(['dataset','cohort','ablation','metric']).any():
        raise ValueError('Expected 5 panels x 3 contrasts x 5 metrics')
    tests['holm_family'] = np.where(tests.metric.eq('AUROC'),'primary_AUROC','secondary_metrics')
    tests['family_size'] = tests.groupby('holm_family').metric.transform('size')
    tests['p_holm'] = tests.groupby('holm_family').p_two_sided_raw.transform(holm)
    tests['holm_significant_0_05'] = tests.p_holm.le(ALPHA)
    tests['conclusion'] = np.select(
        [tests.holm_significant_0_05 & (tests.W_plus>tests.W_minus),
         tests.holm_significant_0_05 & (tests.W_minus>tests.W_plus)],
        ['full_higher','full_lower'],default='not_significant')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tests.to_csv(OUTPUT/'all_paired_tests.csv',index=False)
    tests[tests.metric.eq('AUROC')].to_csv(OUTPUT/'primary_AUROC.csv',index=False)
    pd.concat(diffs,ignore_index=True).to_csv(OUTPUT/'paired_kinase_values.csv.gz',index=False,
                                              compression={'method':'gzip','mtime':0})
    for metric in ['AUROC','EF1']:
        print(tests.loc[tests.metric.eq(metric), ['dataset','cohort','ablation','metric',
                        'median_paired_delta','p_two_sided_raw','p_holm','conclusion']].to_string(index=False))
    save_json(OUTPUT/'wilcoxon_ablation.json', dict(
        command=shlex.join([sys.executable,str(Path(__file__).resolve())]),
        input_sha256=digests, script_sha256=file_sha256(Path(__file__)),
        python=sys.version, pandas=pd.__version__, numpy=np.__version__, scipy=scipy.__version__,
        n_tests=len(tests), alpha=ALPHA,
        unit='One paired observation per UniProt within a panel. Compare the five-fold means for that kinase.',
        difference='full_KinSPEC minus the ablation. Positive favors full KinSPEC; all metrics are higher-is-better.',
        test='Two-sided Wilcoxon signed rank, symmetric paired differences about zero under the null. Conditional exact sign-flip distribution using integer subset sums and doubled average ranks. W_min=min(W_plus,W_minus); p=min(1,2*inclusive smaller tail).',
        ties='Round paired differences to 12 decimals for ranks, remove zeros, average tied absolute ranks. Descriptive mean, median and Hodges-Lehmann pseudomedian use the unrounded paired differences.',
        multiplicity='Holm within 15 primary AUROC tests (5 panels by 3 ablations), separately within 60 secondary tests (BEDROC, EF1%, EF5%, EF10%).',
        design='Panel-specific inference over paired kinase results from these frozen models. The KIBA LUDe and measured panels share targets and measured pairs; their p-values are not pooled. No test treats folds or compound-kinase rows as independent biological replicates.'))


if __name__ == '__main__':
    main()
