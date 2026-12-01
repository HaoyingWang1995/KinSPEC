"""Compute the 85 signed KLIFS contributions for each selected crystal complex.

Run python others/attribution_validation/protein_contacts/attribute_residues.py --pdb 4G5J.
Uses the public KinSPEC full-pool checkpoint and the two fitted MCA tables in
feature_embedding/Kinase_test_MCA. The shared reference inputs, C++ TreeSHAP routine
and build requirements are in the adjacent ligand_features module.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from threadpoolctl import threadpool_limits

from rescale import signed_inputs

ROOT = Path(__file__).resolve().parent
LIGAND = ROOT.parent / "ligand_features"
sys.path.insert(0, str(LIGAND))
from shap_kernel import Kernel, digest, prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=ROOT.parents[2], type=Path)
    parser.add_argument("--pdb")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reproduced/residue_attribution"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or any(
        output.is_relative_to(ROOT / p) for p in ("results", "inputs")
    ):
        parser.error("Choose an output directory outside the archive.")
    registry = LIGAND / "inputs/tree_shap"
    cfg = json.loads((registry / "models.json").read_text())["LSAE417"]
    model_path = args.repository / cfg["checkpoint"]
    if digest(model_path) != cfg["sha256"]:
        raise ValueError("Wrong full-pool KinSPEC model")
    model = xgb.Booster(model_file=model_path)
    model.set_param({"device": "cpu", "nthread": 1})
    with np.load(registry / "reference_indices.npz") as data:
        mc, mi, ki = data["background_mca"], data["mi"], data["ki"]
    with np.load(registry / "LSAE417.npz") as data:
        refs = np.column_stack([data["background_z"][mi], mc[ki]])
    with np.load(ROOT / "inputs/residue_attribution.npz") as data:
        cases, queries = data["case_id"], data["queries"]
        query_indicator, ref_indicator = (
            data["query_indicators"],
            data["background_indicators"],
        )
        residue_lookup = data["residue_lookup"]
    base = args.repository / "feature_embedding/Kinase_test_MCA"
    coordinates = base / "MCA_200D_category_coordinates.csv"
    spectrum_file = base / "MCA_inertia_spectrum.csv"
    if (
        digest(coordinates)
        != "11b6884a4432493b94a5b21e4cad23bdbc842431994a0916ce0f31410327e7f8"
    ):
        raise ValueError("Incorrect MCA category coordinates")
    if (
        digest(spectrum_file)
        != "18075ce83d30088f5386b92efbd488af5121b7336bb5c71621730ea24870f92c"
    ):
        raise ValueError("Incorrect MCA inertia spectrum")
    spectrum = (
        pd.read_csv(spectrum_file)
        .sort_values("n_components")
        .raw_eigenvalue.to_numpy()[:200]
    )
    table = pd.read_csv(coordinates, index_col=0)
    columns = [f"mca_{i}" for i in range(1, 201)]
    projection = table[columns].to_numpy(float) / (85 * 5 * np.sqrt(spectrum))[None, :]
    structures = pd.read_csv(ROOT / "inputs/structures.csv")
    np.testing.assert_array_equal(cases, structures.case_id)
    selected = (
        structures
        if not args.pdb
        else structures[structures.pdb_id == args.pdb.upper()]
    )
    if selected.empty:
        parser.error("Unknown structure")
    kernel = Kernel(
        model, refs[0], cfg["feature_names"], args.threads, output / "build"
    )
    ref_margins = prediction(model, refs, cfg["feature_names"], True)
    for i, q in selected.iterrows():
        with threadpool_limits(limits=1, user_api="blas"):
            phi = kernel.calculate(queries[i], refs)[:, :-1]
            margin = prediction(model, queries[i : i + 1], cfg["feature_names"], True)[
                0
            ]
            errors = abs(ref_margins + phi.sum(axis=1) - margin)
            bounds = (
                16
                * np.finfo(np.float32).eps
                * np.maximum(abs(ref_margins) + abs(margin) + abs(phi).sum(axis=1), 1.0)
            )
            if (errors > bounds).any():
                raise ValueError("Per-reference additivity failed")
            categories, _ = signed_inputs(
                query_indicator[i],
                ref_indicator,
                projection,
                queries[i, 417:],
                mc,
                phi[:, 417:],
                ki,
            )
            contributions = np.bincount(
                residue_lookup, weights=categories, minlength=86
            )[1:]
        result = pd.DataFrame(
            dict(
                case_id=q.case_id,
                position=range(1, 86),
                model_aa=list(q.model_pocket),
                signed=contributions,
            )
        )
        result["rank_85"] = (
            result.signed.abs().rank(method="first", ascending=False).astype(int)
        )
        result.to_csv(output / (q.pdb_id + ".csv"), index=False)


if __name__ == "__main__":
    main()
