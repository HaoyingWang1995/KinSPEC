"""Rebuild S30 and S34 and the pair, feature and environment data underlying Data S19.

Run python others/attribution_validation/ligand_features/reproduce.py from the repository.
Requires Python 3.10 or later and openpyxl. Add --from-bit-scores to regenerate all candidate environments and four model rankings
from the frozen input SMILES and signed bit contributions (NumPy, pandas and RDKit).
Atom indices refer to the heavy-atom order of the input SMILES parsed by RDKit.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from exact_null import Pair, pair_law
from exact_summary import adjust_pair, marginals, summarize_exact
from scoring import CUTOFFS, atoms, pair_panel, pooled, rows, table

ROOT = Path(__file__).resolve().parent
MODELS = ("LSAE417", "PCA786", "SVD732", "RP961")
ENDPOINTS = ("matching_environments", "recovered")


def rebuild_rankings(data, output, pairs, score_root):
    import numpy as np
    import pandas as pd
    from rdkit import Chem
    from morgan import candidates
    from ranking import environment_tables

    occurrences = pd.read_csv(data / "occurrences.csv", dtype={"atoms": str}, encoding="utf-8")
    candidate_frame = pd.read_csv(data / "candidates.csv", dtype={"atoms": str}, encoding="utf-8")
    with np.load(data / "inputs.npz", allow_pickle=False) as inputs:
        fingerprints = inputs["bits"]
    for i, pair in enumerate(pairs):
        pid = pair["pair_id"]
        fp, emitted, groups = candidates(pid, Chem.MolFromSmiles(pair["smiles"]))
        bits = np.array([int(v) for v in fp], dtype=np.uint8)
        np.testing.assert_array_equal(bits, fingerprints[i])
        stored = occurrences.loc[occurrences.pair_id == pid].reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.DataFrame(emitted), stored)
        if set(groups) != set(
            candidate_frame.loc[candidate_frame.pair_id == pid, "atoms"].map(atoms)
        ):
            raise ValueError(f"Candidate atom sets differ for {pid}")
        for model in MODELS:
            scores = np.load(score_root / model / pid / "morgan_bit_scores.npy")
            ranking, _ = environment_tables(
                pid, occurrences, candidate_frame, bits, scores
            )
            folder = output / "rankings" / model / pid
            folder.mkdir(exist_ok=True, parents=True)
            ranking.insert(0, "model", model)
            ranking.to_csv(folder / "environments.csv", index=False, encoding="utf-8")


def pair_distribution(mask_by_atoms, primary, selected, measurement, match_sizes):
    masks = [value & primary for value in mask_by_atoms.values()]
    sizes = [len(atoms_) for atoms_ in mask_by_atoms]
    pair = Pair(
        {}, primary.bit_count(), sizes, masks, tuple(measurement[k] for k in ENDPOINTS)
    )
    if match_sizes:
        strata = [
            ([mask for n, mask in zip(sizes, masks) if n == size], count)
            for size, count in Counter(map(len, selected)).items()
        ]
    else:
        strata = [(masks, len(selected))]
    joint, _ = pair_law(pair, strata)
    return marginals(joint)


def published_mapping(results, features):
    from openpyxl import load_workbook

    publication = results / "KinSPEC_Data_S19_Atom mappings for Table S34.xlsx"
    book = load_workbook(publication, read_only=True, data_only=True)
    try:
        sheet = iter(book["Atom_mapping"].values)
        columns = next(sheet)
        published = [dict(zip(columns, cells)) for cells in sheet]
    finally:
        book.close()
    frozen = {(r["pair_id"], r["feature_id"]): r for r in features}
    keys = {(r["pair_id"], r["feature_id"]) for r in published}
    if keys != set(frozen) or len(keys) != len(published):
        raise ValueError("Published and frozen feature IDs differ")
    for row in published:
        item = frozen[row["pair_id"], row["feature_id"]]
        if (
            row["exact_training_smiles"] != item["smiles"]
            or row["uniprot"] != item["uniprot_id"]
            or json.loads(row["alternative_atom_sets_zero_based"])
            != json.loads(item["atom_sets"])
            or row["n_candidate_environments_covering"]
            != int(item["n_covering_environments"])
            or row["coverable"] != bool(int(item["coverable"]))
        ):
            raise ValueError(f"Published atom mapping differs for {row['feature_id']}")
    return published


def score_sar_features(data, output):
    annotations = rows(data / "sar_reference_features.csv")
    environments = rows(data / "sar_top_environments.csv")
    summaries = []
    for pid in sorted({r["case_id"] for r in annotations}):
        features = [r for r in annotations if r["case_id"] == pid]
        top = [r for r in environments if r["case_id"] == pid]
        matched, recovered = set(), set()
        for r in top:
            atom_set = set(atoms(r["atoms"]))
            for f in features:
                if any(
                    set(atoms(x)) <= atom_set
                    for x in f["atom_sets_zero_based"].split("|")
                ):
                    matched.add(r["rank"])
                    recovered.add(f["feature_id"])
        summaries.append(
            dict(
                case_id=pid,
                pdb_id=top[0]["pdb_id"],
                top_environments=len(top),
                matching_environments=len(matched),
                features=len(features),
                recovered=len(recovered),
            )
        )
    table(output / "SAR_motif_sensitivity.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    parser.add_argument("--from-bit-scores", action="store_true")
    parser.add_argument(
        "--bit-scores",
        type=Path,
        default=ROOT / "inputs/bit_scores",
        help="Location of signed bit scores when rebuilding rankings",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    data = ROOT / "inputs"
    results = ROOT / "results"
    if output == ROOT or any(output.is_relative_to(p) for p in (data, results)):
        parser.error(
            "Choose an output directory outside the archived inputs and results."
        )
    pairs = rows(data / "pairs.csv")
    if args.from_bit_scores:
        rebuild_rankings(data, output, pairs, args.bit_scores)
        ranking_source = output
    else:
        ranking_source = results
    features = defaultdict(list)
    for feature in rows(data / "features.csv"):
        features[feature["pair_id"]].append(feature)
    candidates = defaultdict(set)
    for env in rows(data / "candidates.csv"):
        candidates[env["pair_id"]].add(atoms(env["atoms"]))
    meta = {(r["pair_id"], r["model"]): r for r in rows(data / "model_pairs.csv")}
    panels = {}
    pair_rows, feature_rows, env_rows = [], [], []
    shared, matched = {}, {}
    for pair in pairs:
        pid = pair["pair_id"]
        for model in MODELS:
            ks, pr, fr, er = pair_panel(
                ranking_source,
                meta[pid, model],
                pair,
                model,
                features[pid],
                candidates[pid],
            )
            pair_rows.extend(pr)
            feature_rows.extend(fr)
            env_rows.extend(er)
            for k, (measurement, _, top, masks, primary) in ks.items():
                panels[pid, model, k] = measurement
                if model == MODELS[0]:
                    shared[pid, k] = pair_distribution(
                        masks, primary, top, measurement, False
                    )
                    if pair["cohort"] == "original7" and k == 5:
                        matched[pid, k] = pair_distribution(
                            masks, primary, top, measurement, True
                        )
    for label, data_rows in (
        ("per_pair_recovery", pair_rows),
        ("per_feature_recovery", feature_rows),
        ("per_environment_hits", env_rows),
    ):
        table(output / (label + ".csv"), data_rows)
    reference = [r for f in features.values() for r in f if r["status"] == "primary"]
    published = published_mapping(results, reference)
    table(output / "Data_S19_mapped_features.csv", published)
    for panel in ("S30A", "S30C"):
        table(
            output / (panel + "_feature_definitions.csv"),
            [row for row in published if row["source_subset"] == "Table " + panel],
        )
    s34a, s34b = [], []
    ids = [p["pair_id"] for p in pairs]
    for k in CUTOFFS:
        null = {ep: pooled([shared[pid, k][ep] for pid in ids]) for ep in ENDPOINTS}
        for model in MODELS:
            observed = {
                ep: sum(panels[pid, model, k][ep] for pid in ids)
                for ep in (*ENDPOINTS, "positive_pairs")
            }
            s34a.append(
                dict(
                    model=model,
                    k=k,
                    **observed,
                    selected_environments=k * len(ids),
                    mapped_features=len(reference),
                    coverable_features=sum(int(r["coverable"]) for r in reference),
                    evaluated_pairs=len(ids),
                )
            )
            tests = [summarize_exact(null[ep], observed[ep]) for ep in ENDPOINTS]
            adjust_pair(*tests)
            for ep, test in zip(ENDPOINTS, tests):
                s34b.append(
                    dict(
                        control="uniform",
                        model=model,
                        k=k,
                        endpoint=ep,
                        denominator=len(ids) * k
                        if ep == ENDPOINTS[0]
                        else len(reference),
                        coverable_denominator=""
                        if ep == ENDPOINTS[0]
                        else sum(int(r["coverable"]) for r in reference),
                        **test,
                    )
                )
    table(output / "S34A.csv", s34a)
    table(output / "S34B.csv", s34b)
    seven = [p for p in pairs if p["cohort"] == "original7"]
    old = [panels[p["pair_id"], MODELS[0], 5] for p in seven]
    for panel in ("S30A", "S30C"):
        registry = rows(data / (panel + "_structure_sources.csv"))
        recovered = []
        for entry in registry:
            pool = [
                f
                for f in published
                if f["pdb_id"] == entry["PDB_ID"]
                and f["source_subset"] == "Table " + panel
            ]
            pid = pool[0]["pair_id"]
            measurement = panels[pid, MODELS[0], 5]
            hits = set(json.loads(measurement["matched_feature_ids"]))
            recovered.append(
                dict(
                    entry,
                    **measurement,
                    ranked_environments=5,
                    literature_features=json.dumps([f["feature_name"] for f in pool]),
                    recovered_features=json.dumps(
                        [f["feature_name"] for f in pool if f["feature_id"] in hits]
                    ),
                )
            )
        table(output / (panel + "_recovery.csv"), recovered)
    counts = [sum(r[ep] for r in old) for ep in ENDPOINTS]
    denoms = [len(old) * 5, sum(r["mapped"] for r in old)]
    rows30 = []
    for name, law in (("size_matched", matched), ("unmatched", shared)):
        tests = [
            summarize_exact(pooled([law[p["pair_id"], 5][ep] for p in seven]), obs)
            for ep, obs in zip(ENDPOINTS, counts)
        ]
        if name == "size_matched":
            adjust_pair(*tests)
        for ep, n, test in zip(
            ("matching_environments", "distinct_reference_sites"), denoms, tests
        ):
            rows30.append(dict(control=name, endpoint=ep, denominator=n, **test))
    table(output / "S30B.csv", rows30)
    score_sar_features(data, output)


if __name__ == "__main__":
    main()
