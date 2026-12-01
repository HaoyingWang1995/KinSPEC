#!/usr/bin/env python3
"""Evaluate the 30 KinSPEC MCA v4 band models on VSDS. Run python others/Morgan_ablation/evaluate_lsae_bands.py.

Feature construction, prediction and the EF/BEDROC definitions follow
model_training/load_KinSPEC_similarity_band_training_MCA_v4.ipynb.

Each fold model is scored independently (no ensembling); metrics are then
averaged over the 5 folds within a band, per target and overall.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

BANDS = ['10_50', '20_60', '30_70', '40_80', '50_90', '60_100']
FOLDS = [1, 2, 3, 4, 5]
EF_PERCENTAGES = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0]
BEDROC_ALPHAS = [20.0, 80.5]


def calculate_bedroc(y_true, y_score, bedroc_alpha):
    """Identical to cell 9 of the reference notebook."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    N = len(y_true)
    n_act = np.sum(y_true == 1)
    if n_act == 0:
        return 0.0

    order = np.argsort(y_score)[::-1]
    ranks = np.arange(1, N + 1)[y_true[order] == 1]
    x = (ranks - 0.5) / N

    C = (1.0 - np.exp(-bedroc_alpha)) / bedroc_alpha
    rie = np.mean(np.exp(-bedroc_alpha * x)) / C

    x_max = (np.arange(1, n_act + 1) - 0.5) / N
    x_min = (np.arange(N - n_act + 1, N + 1) - 0.5) / N
    rie_max = np.mean(np.exp(-bedroc_alpha * x_max)) / C
    rie_min = np.mean(np.exp(-bedroc_alpha * x_min)) / C

    return (rie - rie_min) / (rie_max - rie_min)


def calculate_ef(y_true, y_score, percentages=EF_PERCENTAGES):
    """Identical formula to cell 10 of the reference notebook (silent)."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(y_true) != len(y_score):
        raise ValueError('y_true and y_score must have the same length')
    N = len(y_true)
    n_active = np.sum(y_true == 1)
    if n_active == 0:
        return {f'EF_{p}%': 0.0 for p in percentages}
    sorted_labels = y_true[np.argsort(y_score)[::-1]]
    results = {}
    for percentage in percentages:
        n_selected = max(1, int(N * percentage / 100))
        n_active_in_selected = np.sum(sorted_labels[:n_selected])
        results[f'EF_{percentage}%'] = (n_active_in_selected / n_selected) / (n_active / N)
    return results


def all_metrics(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_active = int((y_true == 1).sum())
    out = {'AUROC': roc_auc_score(y_true, y_score) if 0 < n_active < len(y_true) else np.nan,
           'AUPRC': average_precision_score(y_true, y_score) if n_active else np.nan}
    for alpha in BEDROC_ALPHAS:
        out[f'BEDROC_{alpha}'] = calculate_bedroc(y_true, y_score, alpha)
    out.update(calculate_ef(y_true, y_score))
    return out


METRIC_NAMES = (['AUROC', 'AUPRC'] + [f'BEDROC_{a}' for a in BEDROC_ALPHAS]
                + [f'EF_{p}%' for p in EF_PERCENTAGES])


def klifs_map(df, klifs_file, klifs_latent):
    """Same mapping as cell 3 of the reference notebook."""
    read_klifs = df['KLIFS'].astype(str).str.strip()
    keys = klifs_file['KLIFS'].astype(str).str.strip()
    klifs_dict = dict(zip(keys, klifs_latent))
    return [klifs_dict.get(x.lstrip(), None) for x in read_klifs]


def summarise(frame, group_cols, ddof):
    """mean/std over the 5 folds for every metric."""
    grouped = frame.groupby(group_cols, sort=False)[METRIC_NAMES]
    mean = grouped.mean().add_suffix('_mean')
    std = grouped.std(ddof=ddof).add_suffix('_std')
    n_folds = grouped.size().rename('n_folds')
    ordered = [c for m in METRIC_NAMES for c in (f'{m}_mean', f'{m}_std')]
    return pd.concat([mean, std], axis=1)[ordered].join(n_folds).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'reproduced/lsae_bands')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--ddof', type=int, default=1,
                        help='Degrees of freedom for the across-fold std (notebook uses 0)')
    args = parser.parse_args()
    root, out = args.root, args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        'vsds': root / 'dataset/VSDS_truedecoy_integrated_data_with_protein_seq.csv',
        'molecular_features': root / 'dataset/VSDS_truedecoy_LSAE_latent_top95_features_v4.csv',
        'kinase_reference': root / 'feature_embedding/Kinase_test_MCA/human_482_typical_kinase_1955bit.csv',
        'kinase_features': root / 'feature_embedding/Kinase_test_MCA/MCA_klifs_482_200D_features.csv',
    }
    for band in BANDS:
        for fold in FOLDS:
            paths[f'model_{band}_fold{fold}'] = (
                root / f'model/KinSPEC/KinSPEC_MCA_training_band_{band}_fold{fold}_model_v4.json')
    for path in paths.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    # ---- data & features (cell 15 of the notebook) ----
    vsds = pd.read_csv(paths['vsds'], usecols=['small_molecule_id', 'uniprot_id', 'KLIFS',
                                               'molecule_label', 'original_id'],
                       dtype={'small_molecule_id': str})
    mol_fp = pd.read_csv(paths['molecular_features'], skiprows=1, header=None)
    klifs_file = pd.read_csv(paths['kinase_reference'])
    klifs_latent = pd.read_csv(paths['kinase_features'], skiprows=1, header=None).values
    if len(vsds) != len(mol_fp):
        raise ValueError('Molecular feature rows do not match VSDS rows')
    if len(klifs_file) != len(klifs_latent):
        raise ValueError('Kinase reference rows do not match kinase feature rows')
    mapped = klifs_map(vsds, klifs_file, klifs_latent)
    if any(v is None for v in mapped):
        raise ValueError('Some KLIFS sequences could not be mapped')
    features = pd.concat([mol_fp, pd.DataFrame(mapped)], axis=1)
    features.columns = range(features.shape[1])
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError('Non-finite features')
    labels = vsds['molecule_label'].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Labels must be binary')
    dmatrix = xgb.DMatrix(features, label=labels, nthread=args.threads)
    print(f'VSDS: {len(vsds)} rows, {vsds.uniprot_id.nunique()} targets, '
          f'{int(labels.sum())} actives, {features.shape[1]} features', flush=True)

    target_index = {t: g.to_numpy() for t, g in
                    vsds.reset_index().groupby('uniprot_id', sort=True)['index']}

    # ---- predict with every fold model of every band ----
    per_fold_target_rows, per_fold_overall_rows = [], []
    predictions = {}
    for band in BANDS:
        for fold in FOLDS:
            model = xgb.Booster()
            model.load_model(paths[f'model_{band}_fold{fold}'])
            model.set_param({'device': args.device, 'nthread': args.threads})
            if model.num_features() != features.shape[1]:
                raise ValueError(f'Feature dimension mismatch for {band} fold{fold}')
            pred = np.asarray(model.predict(dmatrix), dtype=np.float64)
            if not np.isfinite(pred).all() or not ((pred >= 0) & (pred <= 1)).all():
                raise ValueError(f'Invalid probabilities for {band} fold{fold}')
            predictions[f'{band}_fold{fold}'] = pred
            per_target = []
            for target, idx in target_index.items():
                y = labels[idx]
                row = {'band': band, 'fold': fold, 'uniprot_id': target,
                       'n_compounds': len(idx), 'n_active': int(y.sum()),
                       'active_fraction': float(y.mean()), **all_metrics(y, pred[idx])}
                per_target.append(row)
            per_fold_target_rows.extend(per_target)

            per_target_frame = pd.DataFrame(per_target)
            per_fold_overall_rows.append(
                {'band': band, 'fold': fold, 'scope': 'pooled',
                 'n_compounds': len(labels), 'n_active': int(labels.sum()),
                 'n_targets': len(target_index), **all_metrics(labels, pred)})
            per_fold_overall_rows.append(
                {'band': band, 'fold': fold, 'scope': 'macro_target',
                 'n_compounds': len(labels), 'n_active': int(labels.sum()),
                 'n_targets': len(target_index),
                 **{m: per_target_frame[m].mean() for m in METRIC_NAMES}})
            del model
            print(f'band {band} fold {fold} done', flush=True)

    per_fold_target = pd.DataFrame(per_fold_target_rows)
    per_fold_overall = pd.DataFrame(per_fold_overall_rows)

    # ---- aggregate the 5 folds within each band ----
    static = (per_fold_target.groupby(['band', 'uniprot_id'], sort=False)
              [['n_compounds', 'n_active', 'active_fraction']].first().reset_index())
    per_target_summary = summarise(per_fold_target, ['band', 'uniprot_id'], args.ddof)
    per_target_summary = static.merge(per_target_summary, on=['band', 'uniprot_id'])
    per_target_summary['band'] = pd.Categorical(per_target_summary['band'], BANDS, ordered=True)
    per_target_summary = per_target_summary.sort_values(['band', 'uniprot_id'])

    overall_static = (per_fold_overall.groupby(['band', 'scope'], sort=False)
                      [['n_compounds', 'n_active', 'n_targets']].first().reset_index())
    overall_summary = summarise(per_fold_overall, ['band', 'scope'], args.ddof)
    overall_summary = overall_static.merge(overall_summary, on=['band', 'scope'])
    overall_summary['band'] = pd.Categorical(overall_summary['band'], BANDS, ordered=True)
    overall_summary['scope'] = pd.Categorical(overall_summary['scope'],
                                              ['pooled', 'macro_target'], ordered=True)
    overall_summary = overall_summary.sort_values(['band', 'scope'])

    per_target_summary.to_csv(out / 'vsds_per_target_metrics_by_band.csv', index=False)
    overall_summary.to_csv(out / 'vsds_overall_metrics_by_band.csv', index=False)
    per_fold_target.to_csv(out / 'vsds_per_target_per_fold_metrics.csv', index=False)
    per_fold_overall.to_csv(out / 'vsds_overall_per_fold_metrics.csv', index=False)

    pred_frame = vsds.drop(columns='KLIFS').copy()
    pred_frame.insert(0, 'source_row_0based', np.arange(len(vsds)))
    for key, pred in predictions.items():
        pred_frame[f'probability_{key}'] = pred
    pred_frame.to_csv(out / 'vsds_predictions.csv.gz', index=False,
                      compression='gzip', float_format='%.6g')

    show = ['band', 'scope', 'AUROC_mean', 'AUROC_std', 'AUPRC_mean',
            'BEDROC_20.0_mean', 'BEDROC_80.5_mean', 'EF_0.5%_mean', 'EF_1.0%_mean', 'EF_2.0%_mean', 'EF_5.0%_mean', 'EF_10.0%_mean']
    print(overall_summary[show].to_string(index=False), flush=True)
    print(f'Results saved to {out}', flush=True)


if __name__ == '__main__':
    main()
