"""Shared paths, output schema and numerical conventions for the R1.1 analysis."""
from pathlib import Path
import gzip
import json
import os

# Set KINSPEC_HOME to relocate the original data and KINSPEC_REVIEW_ROOT for the review artifacts.
HOME_DIR = Path(os.environ.get('KINSPEC_HOME', Path.home())).expanduser()
ROOT = Path(os.environ.get('KINSPEC_REVIEW_ROOT', HOME_DIR / 'KinSPEC_review_2nd_round')).expanduser()
CODE, DATA, MODELS, PRED, RESULTS, LOGS = (
    ROOT / name for name in ('code', 'data', 'models', 'predictions', 'results', 'logs')
)
# Set KINSPEC_RESULTS_DIR to use a copy of the packaged results for the statistical comparison.
RESULTS = Path(os.environ.get('KINSPEC_RESULTS_DIR', RESULTS)).expanduser()
EXP1 = 'exp1_no_decoys'
EXP2 = 'exp2_ligand_only'
EXP3 = 'exp3_ligand_only_no_decoys'
BASE = 'full_KinSPEC'
EXPERIMENTS = [EXP1, EXP2, EXP3]
COHORTS = ['seen', 'unseen']
FOLDS = range(1, 6)


def pred_path(experiment, fold, subset):
    return PRED / experiment / f'fold_{fold}' / f'{subset}.csv.gz'


def model_dir(experiment, fold):
    return MODELS / experiment / f'fold_{fold}'


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def output_gzip(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, mode='wt', encoding='utf-8', newline='', compresslevel=1)


def write_prediction(frame, score, experiment, fold, subset, handle, header=True):
    if len(frame) != len(score):
        raise ValueError('Prediction count differs from input')
    out = frame.assign(experiment=experiment, fold=fold, cohort=subset, score=score)
    # Nine significant digits round-trip IEEE 754 float32 XGBoost predictions.
    out.to_csv(handle, index=False, header=header, float_format='%.9g')

