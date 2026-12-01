"""Extract native Arpeggio hydrophobic contacts using unrounded heavy-atom distances."""

import gzip
import json
import math
from common import check as ck, clean, lig as id_lig
from structure_contacts import BACKBONE


def endpoint(a):
    return (
        a["auth_asym_id"],
        str(a["auth_seq_id"]) + clean(a["pdbx_PDB_ins_code"]),
        a["label_comp_id"],
        a["auth_atom_id"],
    )


def extract(q, atoms, labels, pocket, folder):
    with gzip.open(folder / "arpeggio_raw.json.gz", "rt") as f:
        raw = json.load(f)
    out = []
    seen = set()
    for i, r in enumerate(raw):
        if r["type"] != "atom-atom":
            continue
        tags = r["contact"]
        if not {"hydrophobic", "vdw"}.intersection(tags):
            continue
        a, b = (labels[endpoint(r[e])] for e in ("bgn", "end"))
        if b[:3] == id_lig(q):
            a, b = b, a
        if a[:3] != id_lig(q) or b[:3] not in pocket:
            continue
        ck((a, b) not in seen, "Duplicate native atom pair")
        seen.add((a, b))
        d = math.dist(atoms[a]["xyz"], atoms[b]["xyz"])
        ck(
            abs(d - float(r["distance"])) <= 0.00501,
            "Rounded native/frozen pair distance mismatch",
        )
        row = dict(
            case_id=q["case_id"],
            pdb_id=q["pdb_id"],
            position=pocket[b[:3]],
            raw_record_index=i,
            native_labels="|".join(tags),
            hydrophobic=int("hydrophobic" in tags),
            vdw=int("vdw" in tags),
            protein_part="backbone" if b[3] in BACKBONE else "sidechain",
            native_distance_A=r["distance"],
            distance_A=d,
            le_3A=int(d <= 3),
            le_4A=int(d <= 4),
        )
        for tag, k in (("protein", b), ("ligand", a)):
            row.update(
                {
                    tag + "_" + s: v
                    for s, v in zip(("chain", "resnum_icode", "ccd", "atom"), k)
                }
            )
            row.update(
                {
                    tag + "_" + s: atoms[k][s]
                    for s in ("id", "label_atom", "label_asym", "element", "alt")
                }
            )
        out.append(row)
    return out
