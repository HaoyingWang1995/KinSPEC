"""Compute signed Morgan bit contributions with the full-pool XGBoost classifiers.

Run python others/attribution_validation/ligand_features/attribute.py --model LSAE417 --pair K01.
Use Python 3.11, NumPy 1.26.4, XGBoost 3.0.0, SHAP 0.49.1, a C++ compiler with OpenMP,
scikit-learn 1.7.2 when loading fitted PCA or SVD encoders,
and the model and encoder files specified in inputs/tree_shap/models.json. The frozen
13 query vectors and 2,000 joint references preserve the original encoder rounding.
The D95 projection contains the retained rows in classifier feature order. The registered
full-width projection can also be used. RP961 uses the recorded trial-86 checkpoint.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from threadpoolctl import threadpool_limits

from shap_kernel import Kernel, digest, prediction, signed_bits

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
REGISTRY = INPUT / "tree_shap"


def load_weights(model, path, cfg):
    if model == "LSAE417":
        import torch

        full = torch.load(path, weights_only=True, map_location="cpu")[
            "encoder.weight"
        ].numpy()
    elif model == "RP961":
        full = np.load(path, allow_pickle=False)
    else:
        import joblib

        full = joblib.load(path).components_
    retained = len(cfg["indices"])
    if full.shape == (retained, 4096):
        selected = full
    elif full.shape == (1024, 4096):
        selected = full[cfg["indices"]]
    else:
        raise ValueError(f"Unexpected encoder dimensions for {model}: {full.shape}")
    w = np.ascontiguousarray(selected.T, dtype=np.float64)
    if hashlib.sha256(w.tobytes()).hexdigest() != cfg["weight_array_sha256"]:
        raise ValueError(f"Encoder differs from the registered matrix for {model}")
    return w


def main():
    registry = json.loads((REGISTRY / "models.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=registry)
    parser.add_argument("--pair", help="Pair ID, or all 13 pairs when omitted")
    parser.add_argument("--repository", type=Path, default=ROOT.parents[2])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/bit_scores")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use at least one thread.")
    out = args.output.resolve()
    if out == ROOT or any(out.is_relative_to(ROOT / d) for d in ("inputs", "results")):
        parser.error("Choose an output directory outside the archive.")
    cfg = registry[args.model]
    checkpoint = args.checkpoint or args.repository / cfg["checkpoint"]
    encoder = args.encoder or args.repository / cfg["encoder"]
    if not args.encoder and not encoder.is_file() and "encoder_1024" in cfg:
        encoder = args.repository / cfg["encoder_1024"]
    if digest(checkpoint) != cfg["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {checkpoint}")
    if digest(encoder) not in (cfg["encoder_sha256"], cfg.get("encoder_1024_sha256")):
        raise ValueError(f"SHA-256 mismatch for {encoder}")
    w = load_weights(args.model, encoder, cfg)
    pairs = pd.read_csv(INPUT / "pairs.csv", encoding="utf-8")
    indices = (
        pairs.index if args.pair is None else pairs.index[pairs.pair_id == args.pair]
    )
    if len(indices) == 0:
        parser.error("Unknown pair ID")
    model = xgb.Booster(model_file=checkpoint)
    model.set_param({"device": "cpu", "nthread": 1})
    names = cfg["feature_names"]
    if model.num_features() != len(names) or model.num_boosted_rounds() != cfg["trees"]:
        raise ValueError("Incompatible XGBoost classifier")
    with np.load(REGISTRY / (args.model + ".npz")) as z:
        queries, background_z = z["queries"], z["background_z"]
    with np.load(REGISTRY / "reference_indices.npz") as z:
        background_bits, mi = z["background_bits"], z["mi"]
        refs = np.ascontiguousarray(
            np.column_stack([background_z[mi], z["background_mca"][z["ki"]]]),
            dtype=np.float32,
        )
    with np.load(INPUT / "inputs.npz") as z:
        bits = z["bits"]
    kernel = Kernel(model, refs[0], names, args.threads, out / "build")
    margins = prediction(model, queries, names, True)
    ref_margins = prediction(model, refs, names, True)
    with threadpool_limits(limits=1, user_api="blas"):
        for i in indices:
            x = queries[i]
            phi = kernel.calculate(x, refs)[:, :-1]
            kernel.native_check(x, phi[0])
            error = np.abs(phi.sum(axis=1) + ref_margins - margins[i])
            bound = (
                16
                * np.finfo(np.float32).eps
                * np.maximum(
                    abs(ref_margins) + abs(margins[i]) + abs(phi).sum(axis=1), 1.0
                )
            )
            if np.any(error > bound):
                raise ValueError("Per-reference additivity failed")
            k = w.shape[1]
            scores, _ = signed_bits(
                bits[i], background_bits, mi, w, x[:k], background_z, phi[:, :k]
            )
            folder = out / args.model / pairs.at[i, "pair_id"]
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / "morgan_bit_scores.npy", scores, allow_pickle=False)


if __name__ == "__main__":
    main()
