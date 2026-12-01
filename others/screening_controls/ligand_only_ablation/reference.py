"""Resolved parameters and read-only reference models for the 0.10–0.50 band."""
import csv
import hashlib
import json

import xgboost as xgb

from common import HOME_DIR, ROOT

ORIGINAL = HOME_DIR / "KinSPEC_final"
PUBLISHED_NOTEBOOKS = HOME_DIR / "kinspec_benchmark/repos/KinSPEC/model_training"
TRAINING_NOTEBOOK = PUBLISHED_NOTEBOOKS / "load_KinSPEC_similarity_band_training_MCA_v4.ipynb"
EVALUATION_NOTEBOOK = PUBLISHED_NOTEBOOKS / "load_KinSPEC_MCA_KIBA_seen_LUDe_augment_v4.ipynb"
REPEAT = HOME_DIR / "KinSPEC_review/pure_PSM_workflows/validation/mca_repeat_20261010"
ARCHIVED_INDICES = REPEAT / "fold_indices.npz"

MAX_ROUNDS = 20000
EARLY_STOPPING_ROUNDS = 50
REFERENCE_XGB_VERSION = "3.0.0"
MODEL_HASHES = (
    "f126d71179675a68a20866c24dce2b256ac36f0aafbe17af21bf6cb096988361",
    "577644d2ff09b887ee430f618504edbcdda75f5ad23d423a511807d9309e9df3",
    "0505202df1c70c9c9ed8b31dc7b6eb34307cf8c64f4c0805830cd2dff7544b58",
    "871924cc1001382fd9c0e14730a4083f11e34f09da5a4e6479d2772ec465368a",
    "a675e9d0724fb2d8b8def9884b87f6f2d6aa5935d05432b602fb2c601b9fd7c7",
)


def training_parameters():
    """Band-notebook parameters and the explicitly reproduced seed/thread count."""
    return {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "device": "cuda",
        "scale_pos_weight": 14,
        "learning_rate": 0.022586518295195174,
        "max_depth": 10,
        "subsample": 0.8637291377742428,
        "colsample_bytree": 0.6676572974196741,
        "lambda": 640.1799512833429,
        "alpha": 0.07919012406718373,
        "gamma": 1.1490769558313774,
        "min_child_weight": 8,
        "seed": 0,
        "nthread": 4,
    }


def baseline_path(fold):
    if fold not in range(1, 6):
        raise ValueError(f"Expected fold 1 to 5, received {fold}")
    return ORIGINAL / f"model/KinSPEC_MCA_training_band_10_50_fold{fold}_model_v4.json"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_provenance():
    """Recheck the original artifacts and document the exact training recipe."""
    if xgb.__version__ != REFERENCE_XGB_VERSION:
        raise RuntimeError(f"Expected XGBoost {REFERENCE_XGB_VERSION}; got {xgb.__version__}")
    repeated = json.loads((REPEAT / "metadata.json").read_text())
    if repeated["params"] != training_parameters():
        raise RuntimeError("Parameter mismatch with archived five-fold reproduction.")
    with (REPEAT / "original_models_best_vs_all.csv").open() as stream:
        rounds = {int(row["fold"]): row for row in csv.DictReader(stream)}
    models = []
    for fold in range(1, 6):
        path = baseline_path(fold)
        digest = sha256(path)
        if digest != MODEL_HASHES[fold - 1]:
            raise RuntimeError(f"Archived model changed: {path}")
        model = xgb.Booster(model_file=path)
        config = json.loads(model.save_config())["learner"]
        total = model.num_boosted_rounds()
        best = model.best_iteration
        if (total != best + 1 + EARLY_STOPPING_ROUNDS or
                best != int(rounds[fold]["best_iteration"]) or
                total != int(rounds[fold]["saved_rounds"])):
            raise ValueError(f"Training history mismatch in fold {fold}")
        if (config["objective"]["reg_loss_param"]["scale_pos_weight"] != "14" or
                model.feature_names != [str(i) for i in range(617)]):
            raise ValueError(f"Unexpected feature layout or class weight in fold {fold}")
        models.append(dict(fold=fold, path=str(path), sha256=digest,
                           size_bytes=path.stat().st_size, best_iteration_zero_based=best,
                           best_validation_auc=model.best_score, saved_rounds=total,
                           num_features=model.num_features()))
    sources = [
        TRAINING_NOTEBOOK, EVALUATION_NOTEBOOK,
        ORIGINAL / "model_training/load_KinSPEC_similarity_band_training_MCA_v4.ipynb",
        ORIGINAL / "model_training/KinSPEC_full_data_training_MCA_v4_260924.log",
        ORIGINAL / "model_training/load_KinSPEC_MCA_KIBA_unseen_LUDe_augment_high_topology_v4.ipynb",
        REPEAT / "run.py", REPEAT / "metadata.json", REPEAT / "report.txt",
        REPEAT / "original_models_best_vs_all.csv", REPEAT / "version_diagnosis.txt",
        ARCHIVED_INDICES,
    ]
    record = dict(
        parameters=training_parameters(), xgboost_version=xgb.__version__,
        num_boost_round=MAX_ROUNDS, early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        early_stopping_monitor="Validation AUC, maximize; validation is last in evals.",
        prediction_range="xgb.Booster.predict(DMatrix), using all retained trees including patience rounds.",
        split_seed=42, split_seed_use="Historical only. Consume the provided fixed CSV partitions.",
        seed_source="Original band notebook omits booster seed (XGBoost default 0). The matched five-fold rerun explicitly sets seed=0.",
        thread_source="nthread=4 from the archived matched five-fold repeat. The original notebook used the runtime thread default.",
        base_score="Leave unspecified for XGBoost 3.0.0 to estimate from each fold's training data and the fixed class weight.",
        weights="No per-row DMatrix weights. Fixed scale_pos_weight=14 in all three ablations.",
        design_source="Optimized _model_v4 is the family actually loaded in the KIBA notebook. The band notebook reuses the full-model hyperparameters and sets max_iter=20000, patience=50. Its best_iter=6972 is an unused variable.",
        provenance="Zero-based cells 12–13 of the published band training notebook specify the optimized model family. Zero-based cell 1 in the KIBA evaluation notebook selects band 10_50 fold models. The archived repeat (two runs of the 10_50 band) supplies band-specific validation of those settings. The JSON files supply the actual fitted KIBA reference models.",
        sources={str(p): sha256(p) for p in sources},
        original_band_models=models,
    )
    dest = ROOT / "logs/reference_model_provenance.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(dest)


if __name__ == "__main__":
    write_provenance()
