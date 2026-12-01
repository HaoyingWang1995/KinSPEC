"""Coordinate, atom-identity and file helpers for the contact calculations."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import gemmi

ROOT = Path(__file__).resolve().parents[1]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def clean(x):
    return "" if x in ("", " ", "\0", ".", "?", None, False) else str(x).strip()


def model_atoms(path):
    structure = gemmi.read_structure(str(path))
    model = structure[0]
    check(model.num == 1, f"Expected first model 1: {path}")
    atoms = {}
    for chain in model:
        for res in chain:
            heavy = [a for a in res if not a.element.is_hydrogen and a.occ > 0]
            groups = defaultdict(list)
            for atom in heavy:
                if clean(atom.altloc):
                    groups[clean(atom.altloc)].append(atom.occ)
            selected = (
                min(groups, key=lambda k: (-np.mean(groups[k]), k)) if groups else ""
            )
            for atom in heavy:
                alt = clean(atom.altloc)
                if alt and alt != selected:
                    continue
                key = (chain.name, str(res.seqid).strip(), res.name, atom.name)
                check(key not in atoms, f"Non-unique frozen atom {key}")
                atoms[key] = dict(
                    xyz=[atom.pos.x, atom.pos.y, atom.pos.z],
                    alt=alt,
                    element=atom.element.name,
                    occupancy=atom.occ,
                    serial=atom.serial,
                )
    return atoms


def lig(p):
    return (p["ligand_chain"], p["ligand_resnum"], p["ligand_ccd"])


def residue_keys(p, residues, atoms):
    result = {}
    possible = defaultdict(set)
    for chain, seq, comp, name in atoms:
        if (
            chain == p["protein_chain"]
            and gemmi.find_tabulated_residue(comp).is_amino_acid()
        ):
            possible[seq].add(comp)
    for row in residues:
        if row["status"] != "mapped":
            continue
        seq = row["auth_id"]
        (comp,) = possible[seq]
        check(
            gemmi.find_tabulated_residue(comp).one_letter_code.upper()
            == row["observed_aa"]
            == row["model_aa"],
            f"Residue identity mismatch {seq}",
        )
        key = (p["protein_chain"], seq, comp)
        check(key not in result, "Ambiguous pocket mapping")
        result[key] = int(row["position"])
    return result
