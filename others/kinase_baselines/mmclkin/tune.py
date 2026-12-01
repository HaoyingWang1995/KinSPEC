"""Train the dataset-specific CUDA XGBoost model from the frozen features and split.

Run python others/kinase_baselines/mmclkin/tune.py --dataset 3dkdavis.
Use --check-only to validate the split and features without training.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import platform
import socket
import sys
from datetime import datetime, timezone

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sqlalchemy.engine import URL
import xgboost as xgb

RUN = Path(__file__).resolve().parent
SEED = 42
NTHREAD = 8
MAX_ROUNDS = 10000
PATIENCE = 50
ALPHA = 80.5
COLS = ["source_row", "protein_id", "kinase_index", "molecule_index", "unified_bio_label"]
FEATURE_NAMES = [str(i) for i in range(617)]
GZIP = {"method": "gzip", "compresslevel": 4, "mtime": 0}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def source_paths(dataset, train_csv, membership_path):
    data = RUN / "data" / dataset
    return {"train_pool": train_csv, "pool_manifest": data / "manifest.json",
            "membership": membership_path, "membership_metadata": data / "metadata.json",
            "molecule_index": data / "molecules.csv.gz", "molecule_latent": data / "lsae_417.npy",
            "protein_reference": RUN / "data/protein/kinase_reference.csv.gz",
            "protein_mca": RUN / "data/protein/mca_200.npy", "tune_script": Path(__file__).resolve()}

def load_training(dataset, train_csv, membership_path):
    paths = source_paths(dataset, train_csv, membership_path)
    certified = read_json(paths["pool_manifest"])["outputs"]["train_pool"]
    hashes = {k: digest(v) for k, v in paths.items()}
    if hashes["train_pool"] != certified["sha256"]:
        raise ValueError("Training CSV differs from the certified training pool")
    features = read_json(paths["pool_manifest"])["features"]
    for key, feature in [("molecule_index", "molecule_lookup"), ("molecule_latent", "ligand"),
                         ("protein_reference", "protein_lookup"), ("protein_mca", "protein")]:
        if hashes[key] != features[feature]["sha256"]:
            raise ValueError(f"Frozen feature input changed: {key}")

    frame = pd.read_csv(paths["train_pool"], keep_default_na=False, float_precision="round_trip")
    if len(frame) != certified["rows"] or frame.source_row.duplicated().any():
        raise ValueError("Training membership or source-row uniqueness check failed")
    if "split" in frame and not frame.split.eq("train_pool").all():
        raise ValueError("Found rows outside the approved training pool")
    for col in COLS:
        if not pd.api.types.is_integer_dtype(frame[col]) or frame[col].min() < 0:
            raise ValueError(f"Invalid integer column {col}")
    if set(frame.unified_bio_label) != {0, 1}:
        raise ValueError("Expected binary labels with both classes represented")
    if "label" in frame:
        np.testing.assert_array_equal(frame.label, frame.unified_bio_label)

    protein = pd.read_csv(paths["protein_reference"], keep_default_na=False, float_precision="round_trip")
    molecules = pd.read_csv(paths["molecule_index"], keep_default_na=False)
    mol_latent = np.load(paths["molecule_latent"], allow_pickle=False)
    mca = np.load(paths["protein_mca"], allow_pickle=False).astype(np.float32)
    if mol_latent.shape != (len(molecules), 417) or mca.shape != (482, 200):
        raise ValueError("Invalid feature matrix dimensions")
    np.testing.assert_array_equal(protein.kinase_index, np.arange(482))
    np.testing.assert_array_equal(molecules.molecule_index, np.arange(len(molecules)))
    np.testing.assert_array_equal(mca, protein[[f"mca_{i}" for i in range(1, 201)]].to_numpy(np.float32))
    ki = frame.kinase_index.to_numpy()
    mi = frame.molecule_index.to_numpy()
    if ki.max() >= len(mca) or mi.max() >= len(molecules):
        raise ValueError("Embedding index outside the frozen tables")
    pockets = protein.KLIFS.to_numpy()[ki]
    for key, expected in [("KLIFS", pockets), ("kinspec_row_key", protein.uniprot_id.to_numpy()[ki]),
                          ("SMILES", molecules.SMILES.to_numpy()[mi])]:
        if key in frame:
            np.testing.assert_array_equal(frame[key], expected)
    if frame.groupby("protein_id").kinase_index.nunique().max() != 1:
        raise ValueError("An assay protein ID maps to multiple kinase rows")
    design = np.concatenate((mol_latent[mi], mca[ki]), axis=1).astype(np.float32, copy=False)
    if not np.isfinite(design).all():
        raise ValueError("Nonfinite training features")
    return paths, hashes, frame, pockets, design


def read_partition(frame, pockets, paths, hashes):
    spec = read_json(paths["membership_metadata"])
    if spec["train_pool_sha256"] != hashes["train_pool"] or spec["membership_sha256"] != hashes["membership"]:
        raise ValueError("Frozen membership provenance differs from the certified inputs")
    part = pd.read_csv(paths["membership"], usecols=["source_row", "inner_split", "protein_id"], keep_default_na=False)
    if part.source_row.duplicated().any() or len(part) != len(frame) or set(part.inner_split) != {"inner_train", "inner_val"}:
        raise ValueError("Invalid single-holdout membership")
    aligned = frame[["source_row", "protein_id"]].merge(part, on=["source_row", "protein_id"], how="left",
                                                        validate="one_to_one", sort=False)
    if aligned.inner_split.isna().any():
        raise ValueError("Membership does not cover the exact training source-row and protein IDs")
    np.testing.assert_array_equal(frame.source_row, aligned.source_row)
    split_labels = aligned.inner_split.to_numpy()
    train_rows = np.flatnonzero(split_labels == "inner_train")
    val_rows = np.flatnonzero(split_labels == "inner_val")
    if len(train_rows) + len(val_rows) != len(frame):
        raise ValueError("Unassigned training rows")
    if set(frame.protein_id.iloc[train_rows]) & set(frame.protein_id.iloc[val_rows]):
        raise ValueError("Protein IDs overlap across the cold-kinase train/validation boundary")
    if set(pockets[train_rows]) & set(pockets[val_rows]):
        raise ValueError("Identical actual KLIFS pockets occur in inner training and validation")
    if "prepared_split" not in frame:
        raise ValueError("Original split labels required to verify reuse of the previous validation set")
    expected = np.where(frame.prepared_split.eq("train"), "inner_train", "inner_val")
    if set(frame.prepared_split) != {"train", "val"} or not np.array_equal(split_labels, expected):
        raise ValueError("Membership must reproduce the previously used internal training and validation rows")
    counts = {}
    for name, rows in (("inner_train", train_rows), ("inner_val", val_rows)):
        y = frame.unified_bio_label.iloc[rows]
        if set(y) != {0, 1}:
            raise ValueError(f"{name} lacks a class")
        counts[name] = dict(rows=len(rows), active=int(y.sum()), inactive=int(len(rows) - y.sum()),
                            targets=int(frame.protein_id.iloc[rows].nunique()))
    return train_rows, val_rows, split_labels, counts

def suggest(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 5, 10),
        "subsample": trial.suggest_float("subsample", 0.3, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.8),
        "lambda": trial.suggest_float("lambda", 1e-3, 1e3, log=True),
        "alpha": trial.suggest_float("alpha", 1e-3, 300, log=True),
        "gamma": trial.suggest_float("gamma", 0, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 12),
    }


def training_params(params, weighting, labels):
    weights = {"unweighted": 1.0, "fold": (len(labels) - labels.sum()) / labels.sum(), "fixed14": 14.0}
    return {**params, "scale_pos_weight": float(weights[weighting]), "objective": "binary:logistic",
            "eval_metric": "auc", "tree_method": "hist", "device": "cuda", "seed": SEED, "nthread": NTHREAD}


def checked_predictions(pred, expected_size):
    if pred.shape != (expected_size,) or not np.isfinite(pred).all() or np.any((pred < 0) | (pred > 1)):
        raise ValueError("Invalid binary probabilities")


def bedroc(labels, pred):
    ranks = np.arange(1, len(labels) + 1)
    positive = labels[np.argsort(pred)[::-1]] == 1
    values = np.exp(-ALPHA * (ranks - 0.5) / len(labels))
    count = int(positive.sum())
    return float((values[positive].mean() - values[-count:].mean()) /
                 (values[:count].mean() - values[-count:].mean()))


def assert_gpu(model):
    device = json.loads(model.save_config())["learner"]["generic_param"]["device"]
    if not device.startswith("cuda"):
        raise RuntimeError(f"XGBoost selected {device} for a CUDA run")


def train(args, output, paths, hashes, frame, design, train_rows, val_rows, membership, counts):
    import torch
    if not torch.cuda.is_available() or not xgb.build_info().get("USE_CUDA"):
        raise RuntimeError("A CUDA-enabled XGBoost installation and visible GPU are required")
    env = dict(python=sys.version, executable=sys.executable, platform=platform.platform(), host=socket.gethostname(),
               gpu=torch.cuda.get_device_name(0), cuda_runtime=torch.version.cuda,
               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
               xgboost_build=xgb.build_info(), packages={name: importlib.metadata.version(name) for name in
               ("numpy", "pandas", "scikit-learn", "optuna", "xgboost", "torch", "sqlalchemy")})
    info = dict(dataset=args.dataset, fold_mode="predefined_holdout", split="previous", weight_mode=args.weight_mode,
                seed=SEED, sampler="TPESampler", pruner="NopPruner", n_jobs=1, counting="COMPLETE",
                max_rounds=MAX_ROUNDS, early_stopping_rounds=PATIENCE, target_trials=args.trials,
                started_utc=datetime.now(timezone.utc).isoformat(), environment=env, input_sha256=hashes,
                input_paths={k: str(v) for k, v in paths.items()}, counts=counts)
    write_json(output / "configuration.json", info)
    columns = [k for k in [*COLS, "uniprot_id", "source_uniprot_id", "kinspec_row_key", "prepared_split"] if k in frame]
    members = frame[columns].copy()
    members["inner_split"] = membership
    members.to_csv(output / "inner_membership.csv.gz", index=False, compression=GZIP)
    labels = frame.unified_bio_label.to_numpy()
    full = xgb.DMatrix(design, label=labels, feature_names=FEATURE_NAMES, nthread=NTHREAD)
    dtrain, dval = full.slice(train_rows), full.slice(val_rows)
    val_labels = labels[val_rows]
    study_dir = output / "trials"
    study_dir.mkdir()
    database = output / "study.sqlite3"
    storage = optuna.storages.RDBStorage(url=URL.create("sqlite", database=str(database)).render_as_string(hide_password=False))
    study = optuna.create_study(storage=storage, study_name=f"{args.dataset}_previous_{args.weight_mode}",
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.NopPruner(), load_if_exists=False)

    def objective(trial):
        params = suggest(trial)
        weighting = (trial.suggest_categorical("weighting", ["unweighted", "fold"])
                     if args.weight_mode == "search" else args.weight_mode)
        cfg = training_params(params, weighting, labels[train_rows])
        history = {}
        model = xgb.train(cfg, dtrain, num_boost_round=MAX_ROUNDS, evals=[(dval, "validation")],
                          evals_result=history, early_stopping_rounds=PATIENCE, verbose_eval=False)
        assert_gpu(model)
        best_round = model.best_iteration + 1
        pred = model.predict(dval, iteration_range=(0, best_round))
        checked_predictions(pred, len(val_rows))
        auc = float(roc_auc_score(val_labels, pred))
        prefix = study_dir / f"trial_{trial.number:03d}"
        curve = history["validation"]["auc"]
        pd.DataFrame({"round": np.arange(1, len(curve) + 1), "validation_auc": curve}).to_csv(
            prefix.with_suffix(".curve.csv.gz"), index=False, compression=GZIP)
        np.save(prefix.with_suffix(".validation.npy"), pred, allow_pickle=False)
        trial.set_user_attr("best_round", best_round)
        trial.set_user_attr("evaluated_rounds", len(curve))
        trial.set_user_attr("xgboost_best_auc", float(model.best_score))
        trial.set_user_attr("validation_auroc", auc)
        trial.set_user_attr("validation_bedroc_80_5", bedroc(val_labels, pred))
        trial.set_user_attr("inner_scale_pos_weight", cfg["scale_pos_weight"])
        return auc

    def checkpoint_sampler(active_study, completed_trial):
        # RDBStorage persists completed trials but not the TPE generator's state.
        # The callback runs after the trial is committed. Keep the previous snapshot
        # too, because termination can occur between a SQLite commit and this rename.
        path = study_dir / f"trial_{completed_trial.number:03d}.sampler.pkl"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            pickle.dump({"study_name": active_study.study_name, "trial": completed_trial.number,
                         "optuna": optuna.__version__, "value": completed_trial.value,
                         "sampler": active_study.sampler}, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)

    study.optimize(objective, n_trials=args.trials, n_jobs=1, callbacks=[checkpoint_sampler])
    trials = study.get_trials(deepcopy=False)
    states = Counter(t.state.name for t in trials)
    if len(trials) != args.trials or states != {"COMPLETE": args.trials}:
        raise RuntimeError(f"Incomplete study: {states}")
    best = study.best_trial
    winner = dict(best.params)
    weighting = winner.pop("weighting", args.weight_mode)
    final_cfg = training_params(winner, weighting, labels)
    best_round = best.user_attrs["best_round"]
    best_pred = np.load(study_dir / f"trial_{best.number:03d}.validation.npy", allow_pickle=False)
    checked_predictions(best_pred, len(val_rows))
    if roc_auc_score(val_labels, best_pred) != best.value:
        raise ValueError("Winning validation scores differ from the stored objective")
    validation = members.iloc[val_rows].copy()
    validation["probability"] = best_pred
    validation.to_csv(output / "best_validation.csv.gz", index=False, compression=GZIP)

    study.trials_dataframe().to_csv(output / "trials.csv.gz", index=False, compression=GZIP)
    storage.remove_session()
    storage.engine.dispose()

    model = xgb.train(final_cfg, full, num_boost_round=best_round, verbose_eval=False)
    assert_gpu(model)
    model_path = output / "model.json"
    model.save_model(model_path)
    saved = xgb.Booster(model_file=model_path)
    saved.set_param({"device": "cuda", "nthread": NTHREAD})
    if saved.num_boosted_rounds() != best_round or saved.feature_names != FEATURE_NAMES:
        raise ValueError("Saved booster failed validation")
    original = model.predict(full)
    checked_predictions(original, len(frame))
    np.testing.assert_array_equal(saved.predict(full), original)
    if any(digest(path) != hashes[k] for k, path in paths.items()):
        raise ValueError("An input changed during training")
    files = sorted(p for p in output.rglob("*") if p.is_file() and p.name != ".lock")
    artifacts = {str(p.relative_to(output)): digest(p) for p in files}
    write_json(output / "completed.json", dict(
        status="complete", dataset=args.dataset, fold_mode="predefined_holdout", split="previous", weight_mode=args.weight_mode, seed=SEED,
        trial_count=len(trials), trial_states=dict(states), best_trial=best.number, best_round=best_round,
        best_search_params=best.params, best_trial_attrs=best.user_attrs, validation_auroc=best.value,
        final_weighting=weighting, final_scale_pos_weight=final_cfg["scale_pos_weight"], final_params=final_cfg,
        train_rows=len(frame), train_positive=int(labels.sum()), input_sha256=hashes, artifacts_sha256=artifacts,
        model_sha256=artifacts["model.json"], membership_sha256=hashes["membership"], split_membership_sha256=artifacts["inner_membership.csv.gz"],
        finished_utc=datetime.now(timezone.utc).isoformat()))
    print(f"Frozen {args.dataset} model: trial {best.number}, validation AUROC {best.value:.8f}, rounds {best_round}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["3dkdavis", "lskiba"])
    parser.add_argument("--membership", type=Path, help="Frozen previous inner-train/validation membership CSV")
    parser.add_argument("--weight-mode", default="search", choices=["search", "fold", "fixed14"])
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--train-csv", type=Path, help="Certified training-pool CSV (defaults to data/<dataset>/train_pool.csv.gz)")
    parser.add_argument("--output", type=Path, help="Empty output directory for a new study")
    parser.add_argument("--check-only", action="store_true", help="Verify training inputs and the previous inner partition, without fitting or writing")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Training requires a positive trial count and --output")
    train_csv = (args.train_csv or RUN / "data" / args.dataset / "train_pool.csv.gz").resolve()
    membership_csv = (args.membership or RUN / "data" / args.dataset / "membership.csv").resolve()
    if any(s in membership_csv.name.lower() for s in ("holdout", "test")):
        parser.error("--membership accepts the training-pool inner partition only")
    paths, hashes, frame, pockets, design = load_training(args.dataset, train_csv, membership_csv)
    train_rows, val_rows, membership, counts = read_partition(frame, pockets, paths, hashes)
    if args.check_only:
        print(json.dumps({"dataset": args.dataset, "rows": len(frame), "counts": counts, "input_sha256": hashes}, indent=2))
        return
    out = (args.output or RUN / "reproduced" / "training" / args.dataset).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"New-study output must be empty: {out}")
    with (out / ".lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(f"{socket.gethostname()} {os.getpid()}\n")
        lock.flush()
        try:
            train(args, out, paths, hashes, frame, design, train_rows, val_rows, membership, counts)
        except BaseException as error:
            if not (out / "completed.json").exists():
                write_json(out / "failed.json", {"error": repr(error), "time_utc": datetime.now(timezone.utc).isoformat()})
            raise


if __name__ == "__main__":
    main()

