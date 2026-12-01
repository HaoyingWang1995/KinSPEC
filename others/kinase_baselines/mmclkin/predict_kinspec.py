"""Predict the official paired holdouts with the two final KinSPEC boosters.

Run python others/kinase_baselines/mmclkin/predict_kinspec.py.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path, cols=None):
    return pd.read_csv(path, usecols=cols, keep_default_na=False, float_precision="round_trip",
                       dtype={"ligand_name": str, "source_uniprot_id": str})

def feature_matrix(frame, manifest, directory):
    paths = {key: directory / item["path"] for key, item in manifest["features"].items()}
    mol = read(paths["molecule_lookup"]).set_index("molecule_index", verify_integrity=True)
    prot = read(paths["protein_lookup"], ["kinase_index","uniprot_id","KLIFS"]).set_index(
        "kinase_index", verify_integrity=True)
    for lookup, idx, col, expected in [(mol,"molecule_index","SMILES","SMILES"),
                                       (prot,"kinase_index","uniprot_id","kinspec_row_key"),
                                       (prot,"kinase_index","KLIFS","KLIFS")]:
        require(pd.api.types.is_integer_dtype(frame[idx]) and frame[idx].ge(0).all(),
                f"Invalid {idx}")
        np.testing.assert_array_equal(lookup.loc[frame[idx],col], frame[expected])
    ligand = np.load(paths["ligand"], allow_pickle=False)
    protein = np.load(paths["protein"], allow_pickle=False)
    require(ligand.shape == (len(mol),417) and protein.shape == (482,200), "Invalid model features")
    X = np.concatenate((ligand[frame.molecule_index], protein[frame.kinase_index]), axis=1).astype(np.float32)
    require(np.isfinite(X).all(), "Nonfinite model features")
    return xgb.DMatrix(X, feature_names=list(map(str,range(617))), nthread=2)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "reproduced/inference")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for dataset in ("3dkdavis", "lskiba"):
        directory = HERE / "data" / dataset
        config = json.loads((HERE / "configs" / (dataset + ".json")).read_text())
        path = HERE / "models" / dataset / "model.json"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == config["model_sha256"], "Incorrect booster")
        frame = read(directory / "holdout.csv.gz")
        matrix = feature_matrix(frame, json.loads((directory / "manifest.json").read_text()), directory)
        model = xgb.Booster(model_file=path)
        model.set_param({"device": "cpu", "nthread": 2})
        frame["kinspec_probability"] = model.predict(matrix)
        frame[["source_row", "upstream_sample", "kinspec_probability"]].to_csv(
            args.output / (dataset + ".csv"), index=False, float_format="%.17g")

if __name__ == "__main__":
    main()
