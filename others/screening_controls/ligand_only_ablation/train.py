"""Train each preregistered ablation on the fixed splits and save validation predictions."""
import argparse
import gc
import json
import os
import time
import numpy as np
import pandas as pd
import xgboost as xgb

from common import (EXP1, EXP2, EXP3, EXPERIMENTS, FOLDS, LOGS, model_dir,
                    pred_path, save_json, output_gzip, write_prediction)
from reference import training_parameters, EARLY_STOPPING_ROUNDS, MAX_ROUNDS
from train_inputs import load_train_inputs
from test_inputs import embedding_ids


def train_one(fold, experiment):
    directory = model_dir(experiment, fold)
    directory.mkdir(parents=True, exist_ok=True)
    history_path = LOGS / experiment / f'fold_{fold}'
    history_path.mkdir(parents=True, exist_ok=True)
    print(f'Training {experiment} fold {fold}', flush=True)
    tic = time.monotonic()
    train, X = load_train_inputs(fold, 'train', experiment)
    valid, V = load_train_inputs(fold, 'valid', experiment)
    expected_width = 617 if experiment == EXP1 else 417
    assert X.shape == (len(train), expected_width) and V.shape == (len(valid), expected_width)
    assert train.band_row_id.is_unique and valid.band_row_id.is_unique
    assert not np.intersect1d(train.band_row_id, valid.band_row_id).size
    if experiment in [EXP1, EXP3]:
        for frame in [train, valid]:
            assert not ((frame.label == 0) & frame.source.isin(['DUDE','DUDZ'])).any()
    features = list(map(str, range(expected_width)))
    dt = xgb.DMatrix(X, label=train.label, feature_names=features)
    dv = xgb.DMatrix(V, label=valid.label, feature_names=features)
    if experiment in [EXP2, EXP3]:
        valid = valid.assign(embedding_id=embedding_ids(V))
    del X, V
    gc.collect()
    history = {}
    params = training_parameters()
    booster = xgb.train(params, dt, num_boost_round=MAX_ROUNDS,
                        evals=[(dt, 'train'), (dv, 'eval')],
                        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                        evals_result=history, verbose_eval=500)
    cfg = json.loads(booster.save_config())
    if cfg['learner']['generic_param']['device'] not in ['cuda', 'cuda:0']:
        raise RuntimeError('The original CUDA training backend is unavailable')
    tmp = directory / 'model.partial.json'
    booster.save_model(tmp)
    os.replace(tmp, directory / 'model.json')
    # The reference notebook reloads a native Booster and uses predict() on all trees.
    predicted = xgb.Booster(model_file=directory / 'model.json').predict(dv)
    assert np.isfinite(predicted).all()
    path = pred_path(experiment, fold, 'valid')
    tmp = path.with_suffix('.partial')
    with output_gzip(tmp) as out:
        write_prediction(valid.rename(columns={'label':'y_true'}), predicted, experiment, fold, 'valid', out)
    os.replace(tmp, path)
    pd.DataFrame({'round_zero_based': np.arange(booster.num_boosted_rounds()),
                  'train_auc': history['train']['auc'], 'valid_auc': history['eval']['auc']}).to_csv(
                      history_path / 'learning_curve.csv', index=False)
    save_json(history_path / 'xgboost_config.json', cfg)
    save_json(history_path / 'training.json', dict(experiment=experiment, fold=fold,
              train_rows=len(train), valid_rows=len(valid), n_features=expected_width,
              params=params, max_rounds=MAX_ROUNDS, early_stopping_rounds=EARLY_STOPPING_ROUNDS,
              best_iteration=booster.best_iteration, best_valid_auc=booster.best_score,
              prediction_rounds=booster.num_boosted_rounds(), elapsed_seconds=time.monotonic()-tic))
    print(f'Saved {directory}, {booster.num_boosted_rounds()} rounds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', nargs='+', choices=EXPERIMENTS, default=[EXP2])
    parser.add_argument('--folds', nargs='+', type=int, choices=FOLDS, default=list(FOLDS))
    args = parser.parse_args()
    for fold in args.folds:
        for experiment in args.experiments:
            train_one(fold, experiment)
            gc.collect()

