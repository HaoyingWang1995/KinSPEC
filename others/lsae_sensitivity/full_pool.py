"""Train a full-pool variant or predict the ordered VSDS-VD pairs.

    python others/lsae_sensitivity/full_pool.py train --variant sparse_off
    python others/lsae_sensitivity/full_pool.py predict --variant sparse_off

Training requires the full-pool source CSV, the fitted encoder, its retained
coordinates and the two MCA reference files. Inference uses the VSDS-VD source
CSV and a fitted booster. Download the published baseline with
python model/download_model_hf.py --files KinSPEC.tar.gz. See
config/variant_artifacts.csv for the final variant filenames and checksums.
A new fit writes reproduced/full_pool/<variant>/model.ubj. Pass that file as
--booster to predict with it. CUDA was used to encode both source datasets.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
MCA = REPO / "feature_embedding/Kinase_test_MCA"
TRAIN = (
    REPO
    / "dataset/train_ready2use_merged_4datasets_deduplicated_with_smiles.csv"
)
TEST = REPO / "dataset/VSDS_truedecoy_integrated_data_with_protein_seq.csv"


def read_pairs(source, training, limit, max_rows):
    label = "unified_bio_label" if training else "molecule_label"
    cols = ["KLIFS", "Morgan", label]
    if not training:
        cols += ["small_molecule_id", "original_id", "uniprot_id", "SMILES"]
    pairs, fingerprints = [], []
    for chunk in pd.read_csv(
        source,
        usecols=cols,
        dtype=str,
        keep_default_na=False,
        chunksize=4096,
        nrows=limit,
    ):
        bits = chunk.pop("Morgan")
        if not bits.str.len().eq(4096).all():
            raise ValueError("Expected one 4,096-bit fingerprint for every row")
        raw = np.frombuffer("".join(bits).encode("ascii"), dtype="uint8").reshape(
            -1, 4096
        )
        if not np.isin(raw, [48, 49]).all():
            raise ValueError("Invalid Morgan bit")
        fingerprints.append(np.packbits(raw - 48, axis=1))
        chunk["label"] = chunk.pop(label).astype("int8")
        assert chunk.label.isin([0, 1]).all()
        pairs.append(chunk)
    frame = pd.concat(pairs, ignore_index=True)
    if (limit is None and len(frame) != max_rows) or len(frame) > max_rows:
        raise ValueError("Pair count differs from the registered cohort")
    return frame, np.concatenate(fingerprints)


@torch.inference_mode()
def encode(bits, width, weights, indices, device, batch_size):
    w = weights["weight"].to(device)
    b = weights["bias"].to(device)
    keep = torch.as_tensor(indices, dtype=torch.long, device=device)
    assert len(keep.unique()) == width and w.shape == (1024, 4096)
    result = np.empty((len(bits), width), dtype="float32")
    for i in range(0, len(bits), batch_size):
        x = torch.from_numpy(np.unpackbits(bits[i : i + batch_size], axis=1)).to(
            device, dtype=torch.float32
        )
        result[i : i + len(x)] = (
            torch.nn.functional.linear(x, w, b).index_select(1, keep).cpu().numpy()
        )
    return result


def main():
    variants = json.loads((ROOT / "config/variants.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "predict"])
    p.add_argument("--variant", choices=list(variants), required=True)
    p.add_argument(
        "--pairs",
        type=Path,
        help="Full-pool or VSDS-VD source CSV in its original row order",
    )
    p.add_argument("--mca", type=Path, default=MCA / "MCA_klifs_482_200D_features.csv")
    p.add_argument(
        "--kinases", type=Path, default=MCA / "human_482_typical_kinase_1955bit.csv"
    )
    p.add_argument("--encoder", type=Path)
    p.add_argument("--indices", type=Path)
    p.add_argument("--booster", type=Path, help="Classifier for prediction")
    p.add_argument("--out", type=Path, default=ROOT / "reproduced/full_pool")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--limit", type=int, help="First N source pairs for a small-scale run"
    )
    p.add_argument(
        "--rounds", type=int, help="Override the documented full-pool fit length"
    )
    a = p.parse_args()
    training = a.stage == "train"
    if training and a.variant == "baseline":
        p.error(
            "Use model_training/KinSPEC_full_data_training_MCA_v4.ipynb for the original model"
        )
    if min(x for x in (1, a.limit, a.rounds) if x is not None) < 1:
        p.error("The row limit and number of boosting rounds must be positive")
    ref = a.variant == "baseline"
    weights_dir = REPO / "model/lsae_sensitivity" / a.variant
    default_encoder = (
        REPO / "feature_embedding/mol/LSAE_chembl_1900k_full_dataset_v4_model.pt"
        if ref
        else weights_dir / "encoder.pt"
    )
    weights = torch.load(
        a.encoder or default_encoder, map_location="cpu", weights_only=True
    )
    if "encoder.weight" in weights:
        weights = {k: weights["encoder." + k] for k in ["weight", "bias"]}
    idx = np.load(
        a.indices or ROOT / "data/coverage" / a.variant / "retained_indices.npy"
    )
    protocol = json.loads((ROOT / "config/full_pool.json").read_text())
    row_map = np.load(ROOT / "data/fingerprint_indices.npz")
    registry = row_map["train" if training else "vsds"]
    frame, bits = read_pairs(
        a.pairs or (TRAIN if training else TEST), training, a.limit, len(registry)
    )
    registry = registry[: len(frame)]
    if training:
        # Preserve the 512-row CUDA batches and the boundary between the two
        # source fingerprint registers used by the original fixed-parameter fit.
        raw = np.zeros((registry.max() + 1, 512), dtype="uint8")
        raw[registry] = bits
        if not np.array_equal(raw[registry], bits):
            raise ValueError(
                "Fingerprints disagree with the archived training row order"
            )
        prefix = int(row_map["prefix_count"])
        z = np.concatenate(
            [
                encode(
                    part, len(idx), weights, idx, a.device, protocol["encoder_batch"]
                )
                for part in [raw[:prefix], raw[prefix:]]
            ]
        )
        mol = z[registry]
    else:
        mol = encode(
            bits, len(idx), weights, idx, a.device, protocol["inference_batch"]
        )
    kinases = pd.read_csv(a.kinases).KLIFS.str.strip()
    lookup = dict(zip(kinases, range(len(kinases))))
    mca = pd.read_csv(a.mca)
    assert list(mca) == [f"mca_{i}" for i in range(1, 201)] and len(kinases) == len(mca)
    kin = frame.KLIFS.str.strip().map(lookup)
    if kin.isna().any():
        raise ValueError("Unmapped KLIFS pocket sequence")
    matrix = np.column_stack([mol, mca.to_numpy(dtype="float32")[kin]])
    dm = xgb.DMatrix(
        matrix,
        label=frame.label,
        feature_names=list(map(str, range(matrix.shape[1]))),
        nthread=4,
    )
    dest = a.out / a.variant
    dest.mkdir(parents=True, exist_ok=True)
    if training:
        params = {**protocol["params"], "device": a.device}
        model = xgb.train(
            params, dm, num_boost_round=a.rounds or protocol["num_boost_round"]
        )
        model.save_model(dest / "model.ubj")
    else:
        checkpoint = (
            REPO / "model/KinSPEC/KinSPEC_full_training_pool_MCA_200D_v4.json"
            if ref
            else weights_dir / "model.ubj"
        )
        model = xgb.Booster(model_file=a.booster or checkpoint)
        model.set_param({"device": "cpu", "nthread": 4})
        frame = frame.rename(
            columns={"small_molecule_id": "molecule_id", "SMILES": "smiles"}
        )
        frame["pair_id"] = np.arange(len(frame))
        frame["score"] = model.predict(dm).astype("float64")
        frame["config_id"] = "published_full_pool" if ref else a.variant
        cols = [
            "config_id",
            "pair_id",
            "molecule_id",
            "original_id",
            "uniprot_id",
            "label",
            "score",
        ]
        frame[cols].to_csv(
            dest / "predictions.csv.gz", index=False, float_format="%.17g"
        )


if __name__ == "__main__":
    main()
