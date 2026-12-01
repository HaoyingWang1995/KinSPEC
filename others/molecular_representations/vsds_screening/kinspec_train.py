"""KinSPEC full-pool GPU hyperparameter search and final fit."""
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np
import optuna
import xgboost as xgb
from optuna.trial import TrialState
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEARCH_TRIALS = 200
CV_MAX_ROUNDS = 10_000
EARLY_STOPPING_ROUNDS = 50
N_FOLDS = 5
THREADS = int(os.getenv("KINSPEC_XGB_THREADS", "4"))

FULL_NOTEBOOK = "model_training/KinSPEC_full_data_training_MCA_v4.ipynb"


def _log(message):
    print(message, flush=True)


def _temporary(path):
    return path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")


def _write_json(path, value):
    tmp = _temporary(path)
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _save_array(path, **arrays):
    tmp = _temporary(path)
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _input_identity(X, y, names):
    if X.shape != (len(y), len(names)) or np.ndim(y) != 1 or len(set(names)) != len(names):
        raise ValueError(f"Expected ordered pair matrix (N, {len(names)}), got X={X.shape}, y={np.shape(y)}.")
    labels = np.asarray(y)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Training and validation labels must contain both 0 and 1.")
    digest = hashlib.sha256()
    for start in range(0, len(y), 8192):
        block = np.ascontiguousarray(X[start:start + 8192], dtype=np.float32)
        if not np.isfinite(block).all():
            raise ValueError(f"Nonfinite training features in rows {start}..{start + len(block) - 1}.")
        digest.update(block)
    return dict(rows=len(y), active=int(labels.sum()), feature_sha256=digest.hexdigest(),
                label_sha256=hashlib.sha256(np.ascontiguousarray(labels, dtype=np.uint8)).hexdigest(),
                feature_order_sha256=_key(names))


def _base_params():
    # Full and band fits in the notebooks leave random_state at the XGBoost default.
    return dict(objective="binary:logistic", eval_metric="auc", tree_method="hist",
                device="cuda", scale_pos_weight=14, nthread=THREADS)


def _suggest(trial):
    return dict(learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                max_depth=trial.suggest_int("max_depth", 5, 10),
                subsample=trial.suggest_float("subsample", 0.3, 0.9),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 0.8),
                **{"lambda": trial.suggest_float("lambda", 1e-3, 1e3, log=True)},
                alpha=trial.suggest_float("alpha", 1e-3, 300, log=True),
                gamma=trial.suggest_float("gamma", 0, 10),
                min_child_weight=trial.suggest_int("min_child_weight", 1, 12))


def _bedroc(labels, scores, alpha=80.5):
    # Identical centered ranks and scale normalization to cell 10 in FULL_NOTEBOOK.
    n = len(labels)
    n_active = int(labels.sum())
    ranked_active = np.flatnonzero(labels[np.argsort(scores)[::-1]] == 1) + 1
    def enrichment(ranks):
        scale = (1 - np.exp(-alpha)) / alpha
        return np.exp(-alpha * (ranks - 0.5) / n).mean() / scale
    best = enrichment(np.arange(1, n_active + 1))
    worst = enrichment(np.arange(n - n_active + 1, n + 1))
    return float((enrichment(ranked_active) - worst) / (best - worst))


class _Progress(xgb.callback.TrainingCallback):
    def __init__(self, stage):
        self.stage = stage

    def after_iteration(self, model, epoch, evals_log):
        if epoch == 0:
            device = json.loads(model.save_config())["learner"]["generic_param"]["device"]
            if not device.startswith("cuda"):
                raise RuntimeError(f"{self.stage} requires GPU histogram training but XGBoost reports {device}")
        if epoch == 0 or (epoch + 1) % 250 == 0:
            metrics = " ".join(f"{name}_auc={values['auc'][-1]:.6f}" for name, values in evals_log.items())
            _log(f"[{self.stage}] iteration={epoch + 1} {metrics}")
        return False


def _matrix(X, y, names):
    return xgb.DMatrix(X, label=y, feature_names=names, nthread=THREADS)


def _cv_trial(trial, sampler, study_dir, dpool, y, splits):
    params = {**_base_params(), "random_state": 42, **_suggest(trial)}
    # Persist the sampler state *after* parameter draws, including for an interrupted trial.
    path = study_dir / "tpe_sampler.pkl"
    tmp = _temporary(path)
    tmp.write_bytes(pickle.dumps(sampler))
    tmp.replace(path)
    _log(f"[optuna trial={trial.number}] parameters={params}")
    aucs, iters, ys, preds = [], [], [], []
    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        checkpoint = study_dir / f"current_fold_{fold}.npz"
        stage = f"optuna trial={trial.number} fold={fold}/{N_FOLDS}"
        pred = None
        if checkpoint.is_file():
            with np.load(checkpoint, allow_pickle=False) as saved:
                if int(saved["trial"]) == trial.number:
                    pred, best = saved["pred"], int(saved["best"])
                    _log(f"[{stage}] resuming from saved validation predictions")
        if pred is None:
            dtrain, dvalid = dpool.slice(train_idx), dpool.slice(valid_idx)
            booster = xgb.train(params, dtrain, num_boost_round=CV_MAX_ROUNDS,
                                evals=[(dvalid, "eval")], early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                                verbose_eval=False, callbacks=[_Progress(stage)])
            best = booster.best_iteration + 1
            pred = booster.predict(dvalid, iteration_range=(0, best))
            del booster, dtrain, dvalid
            _save_array(checkpoint, trial=trial.number, pred=pred, best=best)
        yval = y[valid_idx]
        aucs.append(float(roc_auc_score(yval, pred)))
        iters.append(best)
        ys.append(yval)
        preds.append(pred)
        trial.set_user_attr("fold_aurocs", aucs)
        trial.set_user_attr("fold_best_rounds", iters)
        trial.report(float(np.mean(aucs)), step=fold)
        _log(f"[{stage}] completed best_rounds={best} AUROC={aucs[-1]:.8f}")
        if trial.should_prune():
            raise optuna.TrialPruned()
    labels, scores = np.concatenate(ys), np.concatenate(preds)
    auc = float(roc_auc_score(labels, scores))
    trial.set_user_attr("roc_auc", auc)
    trial.set_user_attr("avg_best_iter", int(np.round(np.mean(iters))))
    trial.set_user_attr("bedroc", _bedroc(labels, scores))
    return auc


def _optimize(study_dir, dpool, y, contract):
    splits = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42).split(y, y))
    assignments = np.empty(len(y), dtype=np.uint8)
    for fold, (_, valid_idx) in enumerate(splits, start=1):
        assignments[valid_idx] = fold
    _save_array(study_dir / "cv_validation_fold_in_csv_row_order.npz", fold=assignments)

    sampler_path = study_dir / "tpe_sampler.pkl"
    sampler = pickle.loads(sampler_path.read_bytes()) if sampler_path.is_file() else optuna.samplers.TPESampler(seed=42)
    storage = optuna.storages.RDBStorage(url="sqlite:///" + str(study_dir.resolve() / "study.sqlite3"))
    study = optuna.create_study(study_name="kinspec_1024d", storage=storage, sampler=sampler,
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
                                direction="maximize", load_if_exists=True)
    study_key = _key(contract)
    if study.user_attrs.get("training_contract_sha256", study_key) != study_key:
        raise ValueError(f"Search data or protocol differs from persisted study in {study_dir}.")
    study.set_user_attr("training_contract_sha256", study_key)
    states = (TrialState.PRUNED, TrialState.COMPLETE)
    count = len(study.get_trials(deepcopy=False, states=states))
    if count > SEARCH_TRIALS:
        raise ValueError("Persisted study exceeds the requested trial budget.")
    while count < SEARCH_TRIALS:
        running = study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
        if len(running) > 1:
            raise ValueError(f"Multiple active trials in a sequential study at {study_dir}.")
        if running:
            study_id = storage.get_study_id_from_name(study.study_name)
            trial_id = storage.get_trial_id_from_study_id_trial_number(study_id, running[0].number)
            trial = optuna.trial.Trial(study, trial_id)
        else:
            trial = study.ask()
        try:
            value = _cv_trial(trial, study.sampler, study_dir, dpool, y, splits)
            finished = study.tell(trial, value)
        except optuna.TrialPruned:
            finished = study.tell(trial, state=TrialState.PRUNED)
        count += 1
        _log(f"[optuna] trial={finished.number} state={finished.state.name} budget={count}/{SEARCH_TRIALS}")
        path = study_dir / "trials.csv"
        tmp = _temporary(path)
        study.trials_dataframe().to_csv(tmp, index=False)
        tmp.replace(path)
    best = study.best_trial
    result = dict(best_params=best.params, cv_auroc=best.value, final_rounds=best.user_attrs["avg_best_iter"],
                  best_trial=best.number, best_fold_aurocs=best.user_attrs["fold_aurocs"],
                  best_fold_rounds=best.user_attrs["fold_best_rounds"], n_trials=count,
                  n_completed=len(study.get_trials(states=(TrialState.COMPLETE,))),
                  n_pruned=len(study.get_trials(states=(TrialState.PRUNED,))),
                  training_contract_sha256=study_key)
    # Regenerate the human-readable export if interrupted after SQLite committed the last trial.
    path = study_dir / "trials.csv"
    tmp = _temporary(path)
    study.trials_dataframe().to_csv(tmp, index=False)
    tmp.replace(path)
    _write_json(study_dir / "best_params.json", result)
    return result


def _cached_model(directory, contract, names):
    path, info = directory / "model.ubj", directory / "training.json"
    if not (info.is_file() and path.is_file()):
        return None
    record = json.loads(info.read_text())
    if record["contract_sha256"] != _key(contract):
        raise ValueError(f"Cached model has a different training dataset or configuration at {directory}.")
    if _file_digest(path) != record["model_sha256"]:
        raise ValueError(f"Model digest mismatch at {path}.")
    booster = xgb.Booster()
    booster.load_model(path)
    if booster.feature_names != names or booster.num_boosted_rounds() != record["saved_rounds"]:
        raise ValueError(f"Inconsistent model schema or number of trees at {path}.")
    _log(f"[reuse] verified {path}")
    return path


def _save_model(directory, booster, contract, **metadata):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.ubj"
    tmp = _temporary(path)
    booster.save_model(tmp)
    tmp.replace(path)
    _write_json(directory / "training.json", dict(contract=contract, contract_sha256=_key(contract),
                model_sha256=_file_digest(path), n_features=booster.num_features(),
                saved_rounds=booster.num_boosted_rounds(), **metadata))
    _log(f"[model saved] {path}")
    return path


def train_full(run_dir, X, y, feature_names):
    """Return the full-pool model path and this variant's independently selected parameters."""
    run_dir = Path(run_dir)
    study_dir = run_dir / "optuna"
    study_dir.mkdir(parents=True, exist_ok=True)
    y, names = np.asarray(y), list(feature_names)
    identity = _input_identity(X, y, names)
    contract = dict(pool=identity, search_trials=SEARCH_TRIALS, cv_cap=CV_MAX_ROUNDS, folds=N_FOLDS,
                    patience=EARLY_STOPPING_ROUNDS, base_params=_base_params(), seed=42,
                    objective="pooled_oof_auroc", xgboost=xgb.__version__, optuna=optuna.__version__,
                    reference=FULL_NOTEBOOK, protocol_version=2)
    spec = study_dir / "training_contract.json"
    if spec.exists() and json.loads(spec.read_text()) != contract:
        raise ValueError(f"Training data, parameters or environment changed since {spec} was written.")
    _write_json(spec, contract)
    _write_json(study_dir / "feature_order.json", names)
    selected = study_dir / "best_params.json"
    dpool = None
    if selected.is_file():
        tuned = json.loads(selected.read_text())
        if tuned["training_contract_sha256"] != _key(contract) or tuned["n_trials"] != SEARCH_TRIALS:
            raise ValueError(f"Selected trial does not match the current experiment at {selected}.")
    else:
        _log(f"[full_pool] constructing DMatrix {X.shape} for {SEARCH_TRIALS} trials")
        dpool = _matrix(X, y, names)
        tuned = _optimize(study_dir, dpool, y, contract)
    params = {**_base_params(), **tuned["best_params"]}
    fit = dict(search_sha256=_key(contract), stage="full_pool", params=params,
               best_trial=tuned["best_trial"], num_boost_round=tuned["final_rounds"])
    directory = run_dir / "models" / "full_pool"
    path = _cached_model(directory, fit, names)
    if path is None:
        if dpool is None:
            dpool = _matrix(X, y, names)
        booster = xgb.train(params, dpool, num_boost_round=tuned["final_rounds"], verbose_eval=False,
                            callbacks=[_Progress("full_pool final")])
        path = _save_model(directory, booster, fit, cv_auroc=tuned["cv_auroc"],
                           best_rounds=tuned["final_rounds"])
    return path, tuned


