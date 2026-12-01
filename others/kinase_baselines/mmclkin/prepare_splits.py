"""Apply the frozen assay-to-domain mapping to the official new-kinase split.

Run python others/kinase_baselines/mmclkin/prepare_splits.py. Each output preserves
source-row, assay, compound, upstream sample, pocket and frozen feature-row identities.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def read(path, **kwargs):
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip", **kwargs)


def prepare(dataset, output):
    directory = HERE / "data" / dataset
    src = pd.read_csv(directory / "official_splits.tsv.gz", sep="\t",
                      dtype={"uniprot_id":str, "smiles":str}, keep_default_na=False)
    src = src.drop(columns=["uniprot_id", "assay_klifs", "assay_klifs_id", "pocket_basis"], errors="ignore")
    mapping = read(directory / "target_mapping.csv")
    keys = ["protein_id", "source_uniprot_id"]
    selected = keys + ["assay_uniprot_id", "kinspec_row_key", "kinase_index", "exclusion_reason"]
    src = src.merge(mapping[selected], on=keys, how="left", validate="many_to_one", indicator=True, sort=False)
    if not src._merge.eq("both").all():
        raise ValueError("Source assays missing from the audited domain mapping")
    src = src.drop(columns="_merge").rename(columns={"smiles": "SMILES", "label": "unified_bio_label",
                                                    "exclusion_reason": "exclusion"})
    src["uniprot_id"] = src.assay_uniprot_id
    src["kinase_index"] = pd.to_numeric(src.kinase_index, errors="coerce").astype("Int64")
    molecules = read(directory / "molecules.csv.gz")
    src = src.merge(molecules, on="SMILES", how="left", validate="many_to_one", sort=False)
    src.loc[src.molecule_index.isna() & src.exclusion.eq(""), "exclusion"] = "invalid_SMILES"
    protein = read(HERE / "data/protein/kinase_reference.csv.gz")
    np.testing.assert_array_equal(protein.kinase_index, np.arange(482))
    src["KLIFS"] = src.kinase_index.map(protein.set_index("kinase_index").KLIFS).fillna("")
    keep = src[src.exclusion.eq("")].drop(columns="exclusion").copy()
    keep[["molecule_index", "kinase_index"]] = keep[["molecule_index", "kinase_index"]].astype(int)
    np.testing.assert_array_equal(keep.kinspec_row_key, protein.uniprot_id.iloc[keep.kinase_index])
    np.testing.assert_array_equal(keep.unified_bio_label,
                                  keep.affinity.gt(6) if dataset == "3dkdavis" else keep.affinity.ge(12.1))
    if dataset == "3dkdavis" and keep.protein_id.isin([159, 312, 321, 367]).any():
        raise ValueError("A domain absent from KinSPEC was retained")
    keep = keep.rename(columns={"split":"prepared_split"})
    keep["label"] = keep.unified_bio_label
    output.mkdir(parents=True, exist_ok=True)
    for tag, part in [("train_pool", keep.loc[keep.prepared_split.ne("test")].sort_values("source_row")),
                      ("holdout", keep.loc[keep.prepared_split.eq("test")])]:
        part.assign(split=tag).to_csv(output / (tag + ".csv.gz"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "reproduced/splits")
    args = parser.parse_args()
    for dataset in ("3dkdavis", "lskiba"):
        prepare(dataset, args.output / dataset)


if __name__ == "__main__":
    main()
