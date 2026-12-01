"""Calculate native direct hydrogen bonds and ionic contacts for a selected ligand."""

import gzip
import json
import math
from arpeggio.core import InteractionComplex, config, utils
from common import check, clean, lig, np
from structure_contacts import atom_row


def from_bio(atom):
    r = atom.get_parent()
    return (r.get_parent().id, str(r.id[1]) + clean(r.id[2]), r.resname, atom.name)


def hydrogen_details(donor, acceptor):
    geometries = []
    for h in donor.h_coords:
        dist = float(np.linalg.norm(h - acceptor.coord))
        angle = float(utils.get_angle(donor.coord, h, acceptor.coord))
        if (
            dist <= config.VDW_RADII["H"] + acceptor.vdw_radius + 0.1
            and angle >= config.CONTACT_TYPES["hbond"]["angle rad"]
        ):
            geometries.append(
                dict(
                    h_xyz=[float(x) for x in h], HA_A=dist, DHA_deg=math.degrees(angle)
                )
            )
    check(geometries, "Native hbond geometry could not be recovered")
    return geometries


def type_nonbonded(p, work, atoms, pocket, folder):
    selection = "/" + p["ligand_chain"] + "/" + p["ligand_resnum"] + "/"
    complex_ = InteractionComplex(str(work), 0.1, 5.0, 7.4)
    complex_.structure_checks()
    complex_.initialize()
    complex_.run_arpeggio([selection], 5.0, 0.1, False)
    raw = complex_.get_contacts()
    with gzip.open(folder / "arpeggio_raw.json.gz", "wt") as handle:
        json.dump(raw, handle, separators=(",", ":"))
    # Reconcile Arpeggio's normalized atom names and selection against frozen atom identities.
    labels = {
        (k[0], k[1], a["label_comp"], a["label_atom"]): k for k, a in atoms.items()
    }
    check(len(labels) == len(atoms), "Non-unique work-to-source atom identifier")
    native = [
        (a, labels[from_bio(a)])
        for a in complex_.s_atoms
        if a.element not in {"H", "D"}
    ]
    check(
        {k for a, k in native} == set(atoms) and len(native) == len(atoms),
        "Arpeggio context lost atoms",
    )
    check(
        all(math.dist(a.coord, atoms[k]["xyz"]) < 1e-4 for a, k in native),
        "Arpeggio coordinate mismatch",
    )
    check(
        {labels[from_bio(a)] for a in complex_.selection if a.element not in {"H", "D"}}
        == {k for k in atoms if k[:3] == lig(p)},
        "Arpeggio ligand selection incomplete or ambiguous",
    )
    results = []
    for i, contact in enumerate(complex_.atom_contacts):
        a, b = contact.bgn_atom, contact.end_atom
        ka, kb = labels[from_bio(a)], labels[from_bio(b)]
        if ka[:3] == lig(p):
            lk, pk, protein, ligand = ka, kb, b, a
        elif kb[:3] == lig(p):
            lk, pk, protein, ligand = kb, ka, a, b
        else:
            continue
        if pk[:3] not in pocket:
            continue
        labels_i = raw[i]["contact"]
        for kind in ("hbond", "ionic", "metal_complex"):
            if kind not in labels_i:
                continue
            row = atom_row(
                p,
                pk,
                lk,
                pocket[pk[:3]],
                "metal_coordination" if kind == "metal_complex" else kind,
                atoms,
            )
            check(
                abs(row["distance_A"] - contact.distance) < 1e-4,
                "Specific contact distance mismatch",
            )
            row.update(
                evidence="PDBe Arpeggio direct atom-atom",
                native_label=kind,
                raw_contact_index=i,
                protein_native_types="|".join(sorted(protein.atom_types)),
                ligand_native_types="|".join(sorted(ligand.atom_types)),
                native_distance_A=raw[i]["distance"],
            )
            if kind == "hbond":
                donor, acceptor = (
                    (a, b)
                    if "hbond donor" in a.atom_types
                    and "hbond acceptor" in b.atom_types
                    else (b, a)
                )
                check(
                    "hbond donor" in donor.atom_types
                    and "hbond acceptor" in acceptor.atom_types,
                    "Native donor roles",
                )
                row.update(
                    donor="protein" if donor is protein else "ligand",
                    acceptor="ligand" if donor is protein else "protein",
                    donor_atom=donor.name,
                    acceptor_atom=acceptor.name,
                    passing_hydrogens=json.dumps(
                        hydrogen_details(donor, acceptor), separators=(",", ":")
                    ),
                )
            elif kind == "ionic":
                pos, neg = (
                    (a, b)
                    if "pos ionisable" in a.atom_types
                    and "neg ionisable" in b.atom_types
                    else (b, a)
                )
                check(
                    "pos ionisable" in pos.atom_types
                    and "neg ionisable" in neg.atom_types,
                    "Native ionic roles",
                )
                row.update(
                    positive_partner="protein" if pos is protein else "ligand",
                    positive_atom=pos.name,
                    negative_partner="protein" if neg is protein else "ligand",
                    negative_atom=neg.name,
                )
            results.append(row)
    return results
