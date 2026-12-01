"""Extract geometric distances or native chemical contacts for a deposited complex.

Run python others/attribution_validation/protein_contacts/structure_tools/measure.py geometry --pdb 4G5J.
Select atoms with the arpeggio_requirements.txt environment, REDUCE_BIN and REDUCE_HET_DICT
to prepare the hydrogenated structure and type direct contacts. Run rings with the separate
plip_requirements.txt environment on the same output directory after atoms. The geometry
stage needs Gemmi and NumPy. Without --pdb, all selected structures are processed.
"""

import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path

from common import ROOT, check, dump, lig, model_atoms, np, read, residue_keys


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, list(dict.fromkeys(k for row in records for k in row))
        )
        writer.writeheader()
        writer.writerows(records)


def get_structure(q):
    path = ROOT / "inputs/mmcif" / (q["pdb_id"] + ".cif.gz")
    with gzip.open(path, "rb") as stream:
        check(
            hashlib.sha256(stream.read()).hexdigest() == q["mmcif_sha256"],
            "Coordinate digest differs",
        )
    return model_atoms(path)


def geometry(q, residues, folder):
    atoms = get_structure(q)
    pocket = residue_keys(q, residues, atoms)
    coords = defaultdict(list)
    for key, atom in atoms.items():
        coords[key[:3]].append(atom["xyz"])
    ligand = np.array(coords[lig(q)])
    check(ligand.size > 0, "Selected ligand instance is absent")
    distances = {
        pos: np.linalg.norm(np.array(coords[key])[:, None, :] - ligand, axis=2).min()
        for key, pos in pocket.items()
    }
    records = []
    for row in residues:
        pos = int(row["position"])
        d = distances.get(pos)
        check(
            (d is None) == (row["min_distance_A"] == ""), "Inconsistent observability"
        )
        if d is not None:
            check(
                abs(d - float(row["min_distance_A"])) < 1e-7,
                "Distance differs from frozen mapping",
            )
        records.append(dict(case_id=q["case_id"], position=pos, min_distance_A=d))
    write_csv(folder / "residue_distances.csv", records)


def chemical(q, residues, folder, mode):
    from structure_contacts import connections, prepare

    work, atoms, links, _ = prepare(q, folder)
    pocket = residue_keys(q, residues, atoms)
    if mode == "rings":
        from aromatic import plip_run

        mapped = {
            key: dict(atom, id=atom["cif_atom_id"]) for key, atom in atoms.items()
        }
        rows, _ = plip_run(
            dict(q, ligand_auth_seq_id=q["ligand_resnum"]), mapped, pocket, folder
        )
        dump(folder / "rings.json", rows)
        return
    from arpeggio_contacts import type_nonbonded
    from hydrogenate import hydrogenate
    from hydrophobic import extract

    linked, _ = connections(q, pocket, atoms, links)
    work, _, _ = hydrogenate(q, work, atoms)
    direct = type_nonbonded(q, work, atoms, pocket, folder)
    labels = {
        (*key[:2], atom["label_comp"], atom["label_atom"]): key
        for key, atom in atoms.items()
    }
    native = extract(
        q,
        {key: dict(atom, id=atom["cif_atom_id"]) for key, atom in atoms.items()},
        labels,
        pocket,
        folder,
    )
    dump(
        folder / "contacts.json",
        linked
        + direct
        + [dict(r, interaction="hydrophobic") for r in native if r["hydrophobic"]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["geometry", "atoms", "rings"])
    parser.add_argument("--pdb", help="One deposited PDB identifier")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/structures")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or any(
        output.is_relative_to(ROOT / p) for p in ("inputs", "results")
    ):
        parser.error("Choose an output directory outside the archive.")
    manifest = read(ROOT / "inputs/structures.csv")
    if args.pdb:
        manifest = [q for q in manifest if q["pdb_id"] == args.pdb.upper()]
        if not manifest:
            parser.error("Unknown structure")
    residues = defaultdict(list)
    for r in read(ROOT / "inputs/residue_mapping.csv"):
        residues[r["case_id"]].append(r)
    for q in manifest:
        folder = output / q["pdb_id"]
        folder.mkdir(parents=True, exist_ok=True)
        if args.stage == "geometry":
            geometry(q, residues[q["case_id"]], folder)
        else:
            chemical(q, residues[q["case_id"]], folder, args.stage)


if __name__ == "__main__":
    main()
