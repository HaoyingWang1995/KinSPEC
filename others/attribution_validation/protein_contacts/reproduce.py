"""Rebuild the structure contact tables and compute property agreement across training pockets.

Run python others/attribution_validation/protein_contacts/reproduce.py from the repository.
The inputs contain the measured heavy-atom distances, residue attribution ranks, and atom
and ring assignments. Use structure_tools/measure.py for the coordinate-based calculation.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "inputs"
CLASSES = ("hbond", "ionic", "covalent", "hydrophobic")


def read(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def null_tail(rows):
    """Convolve site counts for ten uniform draws without replacement per complex."""
    weights = [1]
    for row in rows:
        n, c = row["N"], row["C"]
        law = [comb(c, i) * comb(n - c, 10 - i) for i in range(11)]
        new = [0] * (len(weights) + 10)
        for i, x in enumerate(weights):
            if x:
                for j, y in enumerate(law):
                    new[i + j] += x * y
        weights = new
    total = sum(weights)
    mean = sum(Fraction(10 * r["C"], r["N"]) for r in rows)
    assert Fraction(sum(i * w for i, w in enumerate(weights)), total) == mean
    cumulative = 0
    quantiles = []
    for value, weight in enumerate(weights):
        cumulative += weight
        while len(quantiles) < 2 and 40 * cumulative >= (1, 39)[len(quantiles)] * total:
            quantiles.append(value)
    return mean, Fraction(sum(weights[sum(r["H"] for r in rows) :]), total), quantiles


def summarize(block, endpoint, cutoff, group):
    exp, tail, bounds = null_tail(block)
    return dict(
        endpoint=endpoint,
        cutoff=cutoff,
        group=group,
        complexes=len(block),
        kinases=len({r["uniprot"] for r in block}),
        complexes_with_sites=sum(r["C"] > 0 for r in block),
        mapped_positions=sum(r["N"] for r in block),
        sites=sum(r["C"] for r in block),
        top_ten_slots=10 * len(block),
        hits=sum(r["H"] for r in block),
        random_expected=float(exp),
        null_q025=bounds[0],
        null_q975=bounds[1],
        p_upper=float(tail),
        p_holm="",
    )


def contacts(structures, residues, output, raw_dir):
    groups = defaultdict(list)
    if raw_dir:
        for q in structures:
            folder = raw_dir / q["pdb_id"]
            for kind, file in [("atom", "contacts.json"), ("ring", "rings.json")]:
                records = json.loads((folder / file).read_text())
                for r in records:
                    if (r["case_id"], r["ligand_ccd"], r["ligand_resnum_icode"]) != (
                        q["case_id"],
                        q["ligand_ccd"],
                        q["ligand_resnum"],
                    ):
                        raise ValueError(
                            f"Contact assigned to a different ligand instance in {folder}"
                        )
                groups[q["case_id"], kind] = records
    else:
        for kind in ("atom", "ring"):
            for r in read(kind + "_contacts.csv"):
                groups[r["case_id"], kind].append(r)
    per = []
    selected_sites = defaultdict(dict)
    contact_parts = defaultdict(Counter)
    for q in structures:
        pid = q["case_id"]
        pool = sorted(
            (r for r in residues[pid] if r["status"] == "mapped"),
            key=lambda r: int(r["rank_85"]),
        )
        positions = {int(r["position"]) for r in pool}
        top = {int(r["position"]) for r in pool[:10]}
        assert len(positions) == int(q["pocket_mapped"]) and len(top) == 10
        sets = {}
        for cut in (3, 4):
            sets["geometry", cut] = {
                int(r["position"]) for r in pool if float(r["min_distance_A"]) <= cut
            }
            atom_rows = [
                r for r in groups[pid, "atom"] if float(r["distance_A"]) <= cut
            ]
            for cls in CLASSES:
                sets[cls, cut] = {
                    int(r["position"]) for r in atom_rows if r["interaction"] == cls
                }
            union = set.union(*(sets[cls, cut] for cls in CLASSES))
            assert union <= sets["geometry", cut]
            sets["union4", cut] = union
            for pos in union:
                parts = frozenset(
                    r["protein_part"]
                    for r in atom_rows
                    if int(r["position"]) == pos and r["interaction"] in CLASSES
                )
                contact_parts[cut][parts] += 1
            sets["union4_sidechain", cut] = {
                int(r["position"])
                for r in atom_rows
                if r["interaction"] in CLASSES and r["protein_part"] == "sidechain"
            }
        sets["pi_any", "native"] = {int(r["position"]) for r in groups[pid, "ring"]}
        selected_sites["top10"][pid] = (positions, top)
        for (endpoint, cutoff), hit_sites in sets.items():
            if endpoint in {"union4", "union4_sidechain", "pi_any"} and hit_sites:
                selected_sites[f"{endpoint}_{cutoff}"][pid] = (positions, hit_sites)
            assert hit_sites <= positions
            per.append(
                dict(
                    case_id=pid,
                    pdb_id=q["pdb_id"],
                    uniprot=q["uniprot"],
                    group=q["group"],
                    endpoint=endpoint,
                    cutoff=cutoff,
                    N=len(pool),
                    C=len(hit_sites),
                    H=len(top & hit_sites),
                )
            )
    save(output / "contact_counts_by_structure.csv", per)
    summary = []
    for endpoint, cutoff in dict.fromkeys((r["endpoint"], r["cutoff"]) for r in per):
        block = [r for r in per if (r["endpoint"], r["cutoff"]) == (endpoint, cutoff)]
        summary.append(summarize(block, endpoint, cutoff, "All"))
        if endpoint == "geometry":
            for group in sorted({r["group"] for r in block}):
                summary.append(
                    summarize(
                        [r for r in block if r["group"] == group],
                        endpoint,
                        cutoff,
                        group,
                    )
                )
    family = [
        r for r in summary if r["endpoint"] in {"union4", "union4_sidechain", "pi_any"}
    ]
    previous = 0
    for rank, row in enumerate(sorted(family, key=lambda r: r["p_upper"])):
        previous = max(previous, min(1, (len(family) - rank) * row["p_upper"]))
        row["p_holm"] = previous
    save(
        output / "S29_geometry.csv", [r for r in summary if r["endpoint"] == "geometry"]
    )
    save(
        output / "S29_chemical_contacts.csv",
        [r for r in summary if r["endpoint"] != "geometry"],
    )
    save(
        output / "S31B.csv",
        [
            dict(
                cutoff=cut,
                sites=sum(counts.values()),
                backbone_only=counts[frozenset(["backbone"])],
                sidechain_only=counts[frozenset(["sidechain"])],
                both=counts[frozenset(["backbone", "sidechain"])],
            )
            for cut, counts in contact_parts.items()
        ],
    )
    return selected_sites


def agreement(structures, selected_sites, output):
    """Count equal states at jointly non-gap positions in unordered distinct training pockets."""
    pool = read("training_pockets.csv")
    sequences = [p["KLIFS"] for p in pool]
    if len(sequences) != len(set(sequences)) or any(len(s) != 85 for s in sequences):
        raise ValueError("Invalid training pocket sequences")
    properties = {r["amino_acid"]: r for r in read("residue_properties.csv")}
    fields = list(next(iter(properties.values())).keys())
    states_by_position = []
    positions = []
    for pos, column in enumerate(zip(*sequences), start=1):
        counts = Counter(aa for aa in column if aa != "-")
        n = sum(counts.values())
        pair_count = comb(n, 2)
        states = {}
        for prop in fields:
            freq = Counter()
            for aa, count in counts.items():
                freq[properties[aa][prop]] += count
            states[prop] = freq
            equal = sum(comb(count, 2) for count in freq.values())
            positions.append(
                dict(
                    position=pos,
                    property=prop,
                    non_gap_sequences=n,
                    kinase_pairs=pair_count,
                    equal_pairs=equal,
                    agreement=equal / pair_count,
                )
            )
        states_by_position.append(states)
    save(output / "training_property_agreement_by_position.csv", positions)
    from conservation import permutation_summary

    property_scores = {}
    for position in range(1, len(states_by_position) + 1):
        state_agreements = [
            r["agreement"]
            for r in positions
            if r["position"] == position and r["property"] != "amino_acid"
        ]
        property_scores[position] = sum(state_agreements) / len(state_agreements)
    save(
        output / "S31A.csv",
        permutation_summary(
            structures, selected_sites, property_scores, read("klifs_regions.csv")
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    parser.add_argument(
        "--structure-results",
        type=Path,
        help="Directory containing all geometry, atoms and rings outputs of structure_tools/measure.py",
    )
    parser.add_argument(
        "--attribution-results",
        type=Path,
        help="Directory containing the 39 CSVs from attribute_residues.py",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or any(
        output.is_relative_to(ROOT / d) for d in ("inputs", "results")
    ):
        parser.error("Choose an output directory outside the archive.")
    output.mkdir(parents=True, exist_ok=True)
    structures = read("structures.csv")
    residues = defaultdict(list)
    for r in read("residue_mapping.csv"):
        residues[r["case_id"]].append(r)
    for q in structures:
        for folder, name, fields in [
            (
                args.structure_results,
                Path(q["pdb_id"]) / "residue_distances.csv",
                ("min_distance_A",),
            ),
            (args.attribution_results, q["pdb_id"] + ".csv", ("signed", "rank_85")),
        ]:
            if folder:
                with (folder / name).open(newline="") as stream:
                    fresh = {
                        (r["case_id"], int(r["position"])): r
                        for r in csv.DictReader(stream)
                    }
                for r in residues[q["case_id"]]:
                    r.update(
                        {k: fresh[q["case_id"], int(r["position"])][k] for k in fields}
                    )
    selected_sites = contacts(structures, residues, output, args.structure_results)
    agreement(structures, selected_sites, output)


if __name__ == "__main__":
    main()
