"""Fit or score full-pool classifiers with the frozen ligand and kinase features.

Run python others/molecular_representations/vsds_screening/full_pool.py predict PCA786.
Use "fit PCA786" for the final fit with its saved Optuna parameters, or "search PCA786"
to repeat the GPU search before refitting. RP961 uses the frozen selection after 95 finished trials. Set --repository to the downloaded
KinSPEC checkout containing dataset/, model/ and feature_embedding/. File names and
checksums for supplementary weights are listed in ../artifacts.csv. LSAE and raw Morgan
training notebooks are in the main model_training/ and others/Morgan_ablation/Morgan_test/.
PCA786, SVD732 and RP961 use the D95 projections in classifier order. A checkout with
only the legacy 1,024-dimensional projections uses the original feature indices.
The published LSAE used CUDA for the online encoder (batch size 8192).
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from encoders import Encoder

METHODS = {"KinSPEC417":"LSAE", "PCA786":"PCA", "SVD732":"Truncated SVD", "RP961":"Gaussian RP", "raw_morgan":None}


def config(name, root):
    if name in ("raw_morgan", "KinSPEC417"):
        raw = name == "raw_morgan"
        indices = np.arange(4096) if raw else np.load(HERE / "config/LSAE417_indices.npy")
        file = ("Morgan_raw/xgboost_SPECTRA_ready_to_use_with_VSDS_482_kinases_4096bit_morgan_2.json" if raw
                else "KinSPEC/KinSPEC_full_training_pool_MCA_200D_v4.json")
        return indices, [str(i) for i in range(len(indices)+200)], root / "model" / file
    order = json.loads((HERE / "config" / name / "feature_order.json").read_text())
    if order[-200:] != [f"mca_{i}" for i in range(1, 201)]:
        raise ValueError("Invalid MCA feature ordering")
    indices = np.arange(len(order)-200) if name != "RP961" else np.load(HERE / "config/RP961/selected_indices.npy")
    if name == "RP961" and order[:-200] != [f"rp1024_dim_{i}" for i in indices]:
        raise ValueError("RP961 component order differs from the classifier feature order")
    return indices, order, root / "model/molecular_representations" / name / "model.ubj"


def feature_batches(args, data, indices):
    folder = args.repository / "feature_embedding/Kinase_test_MCA"
    seqs = pd.read_csv(folder / "human_482_typical_kinase_1955bit.csv").KLIFS.str.strip().tolist()
    coords = pd.read_csv(folder / "MCA_klifs_482_200D_features.csv").to_numpy(dtype=np.float32)
    kinases = dict(zip(seqs, coords))
    encoder = None
    if METHODS[args.model]:
        encoder = Encoder(METHODS[args.model], args.repository, device=args.encoder_device, retained_indices=indices)
    batch = 8192 if args.model == "KinSPEC417" else 1024
    label = "molecule_label" if args.action == "predict" else "unified_bio_label"
    columns = ["Morgan", "KLIFS", label]
    if args.action == "predict":
        columns.extend(["small_molecule_id", "original_id", "uniprot_id"])
    for group in pd.read_csv(data, chunksize=batch, usecols=columns, dtype={"Morgan":str}, nrows=args.limit):
        flat = np.frombuffer("".join(group.Morgan).encode("ascii"), dtype=np.uint8) - 48
        bits = flat.reshape(len(group), 4096)
        if bits.max() > 1:
            raise ValueError("Morgan fingerprints must be binary")
        molecular = bits if encoder is None else encoder.encode(bits)
        kinase = np.stack([kinases[key] for key in group.KLIFS.str.strip()])
        yield group, np.ascontiguousarray(np.concatenate([molecular, kinase],axis=1), dtype=np.float32)


def main(args):
    train = args.action != "predict"
    if train and args.model in ("KinSPEC417","raw_morgan"):
        raise ValueError("Use the main KinSPEC or Morgan_ablation notebook for this fit")
    out = HERE / "reproduced"
    out.mkdir(exist_ok=True)
    data = args.dataset or args.repository / "dataset" / (
        "train_ready2use_merged_4datasets_deduplicated_with_smiles.csv" if train else "VSDS_truedecoy_integrated_data_with_protein_seq.csv")
    indices, order, checkpoint = config(args.model, args.repository)
    if not train:
        booster = xgb.Booster(model_file=args.checkpoint or checkpoint)
        booster.set_param({"device":"cpu", "nthread":args.threads})
        if booster.num_features() != len(order) or (booster.feature_names is not None and booster.feature_names != order):
            raise ValueError("Unexpected model identity or feature names")
        chunks = []
        for group, features in feature_batches(args, data, indices):
            scores = booster.predict(xgb.DMatrix(features, feature_names=order, nthread=args.threads))
            rows = group[["small_molecule_id","original_id","uniprot_id","molecule_label"]].copy()
            rows["score"] = scores.astype(np.float64)
            chunks.append(rows)
        pd.concat(chunks).to_csv(out / f"{args.model}_predictions.csv.gz", index_label="row_id")
        return
    config_path = HERE / "config" / args.model / "model.json"
    final_fit = json.loads(config_path.read_text())["contract"]
    with tempfile.TemporaryDirectory(dir=out) as temp:
        directory = Path(temp)
        labels = []
        with (directory / "features.f32").open("wb") as stream:
            for group, values in feature_batches(args, data, indices):
                values.tofile(stream)
                labels.append(group.unified_bio_label.to_numpy(dtype=np.uint8))
        y = np.concatenate(labels)
        X = np.memmap(directory / "features.f32", dtype=np.float32, mode="r", shape=(len(y),len(order)))
        if args.limit is None and (len(y), int(y.sum())) != (692704,29708):
            raise ValueError("Unexpected full training pool")
        if args.action == "search":
            import kinspec_train
            kinspec_train.THREADS = args.threads
            if args.model == "RP961":
                selection = json.loads((HERE / "config/RP961/best_params.json").read_text())
                kinspec_train.SEARCH_TRIALS = selection["trials_finished_at_selection"]
            kinspec_train.train_full(out / args.model, X, y, order)
        else:
            params = dict(final_fit["params"])
            if args.device:
                params["device"] = args.device
            params["nthread"] = args.threads
            matrix = xgb.DMatrix(X, label=y, feature_names=order, nthread=args.threads)
            fitted = xgb.train(params, matrix, num_boost_round=args.rounds or final_fit["num_boost_round"])
            fitted.save_model(out / f"{args.model}_refit.ubj")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("predict", "fit", "search"))
    parser.add_argument("model", choices=METHODS)
    parser.add_argument("--repository", type=Path, default=HERE.parents[2])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limit", type=int, help="Use the first N rows for a smoke test")
    parser.add_argument("--rounds", type=int, help="Override rounds for a small fixed-parameter test fit")
    parser.add_argument("--device", choices=("cuda","cpu"), help="Override the device for a fixed-parameter fit")
    parser.add_argument("--encoder-device", choices=("cuda","cpu"), default="cuda", help="Device for the LSAE online encoder")
    parser.add_argument("--threads", type=int, default=6)
    main(parser.parse_args())

