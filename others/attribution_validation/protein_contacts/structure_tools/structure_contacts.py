"""Resolve the selected positive-occupancy conformer and deposited covalent links."""

import gzip
import hashlib
import math
from common import ROOT, check, clean, digest, dump, gemmi, lig, model_atoms

BACKBONE = {"N", "CA", "C", "O", "OXT"}


def records(block, category):
    columns = block.get_mmcif_category(category)
    return [dict(zip(columns, row)) for row in zip(*columns.values())]


def prepare(p, folder):
    pdb = p["pdb_id"]
    original = ROOT / "inputs/mmcif" / (pdb + ".cif.gz")
    with gzip.open(original, "rb") as f:
        check(
            hashlib.sha256(f.read()).hexdigest() == p["mmcif_sha256"],
            "Deposited coordinate digest differs",
        )
    atoms = model_atoms(original)
    doc = gemmi.cif.read(str(original))
    block = doc.sole_block()
    check(block.name.upper() == pdb, "CIF entry mismatch")
    at = block.get_mmcif_category("_atom_site.")
    deposited = model_atoms(original)
    check(
        set(deposited) == set(atoms),
        f"Frozen/CIF selected context differs: {list(set(atoms) ^ set(deposited))[:5]}",
    )
    rows = []
    seen = set()
    delta = 0.0
    for i in range(len(at["id"])):

        def v(k):
            return clean(at[k][i])

        if (
            v("pdbx_PDB_model_num") != "1"
            or v("type_symbol").upper() in {"H", "D"}
            or float(v("occupancy")) <= 0
        ):
            continue
        key = (
            v("auth_asym_id"),
            v("auth_seq_id") + v("pdbx_PDB_ins_code"),
            v("auth_comp_id"),
            v("auth_atom_id"),
        )
        if key not in atoms:
            continue  # e.g. an atom found solely in an unselected conformer
        a = atoms[key]
        if a["alt"] != v("label_alt_id"):
            continue
        check(key not in seen, f"Duplicate CIF atom {key}")
        seen.add(key)
        xyz = [float(v("Cartn_" + axis)) for axis in "xyz"]
        delta = max(delta, math.dist(a["xyz"], xyz))
        check(
            math.dist(a["xyz"], xyz) < 1e-6
            and a["element"].upper() == v("type_symbol").upper()
            and abs(a["occupancy"] - float(v("occupancy"))) < 1e-4,
            f"Coordinate/occupancy/element differs {key}",
        )
        rows.append(i)
        a.update(
            cif_atom_id=v("id"),
            label_asym=v("label_asym_id"),
            label_seq=v("label_seq_id"),
            label_comp=v("label_comp_id"),
            label_atom=v("label_atom_id"),
            author_seq=v("auth_seq_id"),
            icode=v("pdbx_PDB_ins_code"),
        )
    check(
        seen == set(atoms),
        f"Missing frozen context atoms {list(set(atoms) - seen)[:4]}",
    )
    la = [a for k, a in atoms.items() if k[:3] == lig(p)]
    check(
        la and {a["label_asym"] for a in la} == {p["ligand_label_asym"]},
        "Selected ligand label chain",
    )
    links = records(block, "_struct_conn.")
    # Preserve all atom labels, entity/component categories, coordinates and source IDs; clear selected altloc markers.
    filtered = {k: [values[i] for i in rows] for k, values in at.items()}
    filtered["label_alt_id"] = [False] * len(rows)
    block.set_mmcif_category("_atom_site.", filtered)
    work = folder / (pdb + ".cif")
    # Keep only links realizable in this conformer/context in the working copy.
    if links:
        good = [
            r
            for r in links
            if same_image(r) and all(resolve(r, n, atoms) is not None for n in (1, 2))
        ]
        block.set_mmcif_category(
            "_struct_conn.", {k: [r[k] for r in good] for k in links[0]}
        )
    doc.write_file(str(work))
    alternates = {"/".join(k[:3]): a["alt"] for k, a in atoms.items() if a["alt"]}
    dump(folder / "conformers.json", alternates)
    qc = dict(
        mmcif_source=p["mmcif_url"],
        mmcif_sha256=p["mmcif_sha256"],
        work_sha256=digest(work),
        model=1,
        altloc_rule="positive occupancy heavy atoms; shared + max mean occupancy per residue; alphabetical tie",
        residues_with_selected_altloc=len(alternates),
        ligand_selected_altloc=alternates.get("/".join(lig(p)), "shared"),
        context_heavy_atoms=len(atoms),
        ligand_heavy_atoms=len(la),
        context_max_coordinate_delta_A=delta,
    )
    return work, atoms, links, qc


def same_image(row):
    a, b = [clean(row.get(f"ptnr{n}_symmetry")) for n in (1, 2)]
    return bool(a and b and a == b)


def resolve(row, n, atoms):
    pre = f"ptnr{n}_"
    num = clean(row.get(pre + "auth_seq_id")) + clean(
        row.get(f"pdbx_ptnr{n}_PDB_ins_code")
    )
    comp = clean(row.get(pre + "auth_comp_id") or row.get(pre + "label_comp_id"))
    res = (clean(row.get(pre + "auth_asym_id")), num, comp)
    atom = clean(row.get(pre + "label_atom_id"))
    alt = clean(row.get(f"pdbx_ptnr{n}_label_alt_id"))
    # Author and label atom names may differ; map through the original atom_site record.
    possible = [
        k
        for k, a in atoms.items()
        if k[:3] == res
        and a["label_atom"] == atom
        and a["label_asym"] == clean(row.get(pre + "label_asym_id"))
        and a["label_comp"] == clean(row.get(pre + "label_comp_id"))
        and (
            not clean(row.get(pre + "label_seq_id"))
            or a["label_seq"] == clean(row[pre + "label_seq_id"])
        )
        and (not alt or a["alt"] == alt)
    ]
    check(len(possible) <= 1, f"Ambiguous struct_conn partner {res} {atom}")
    return possible[0] if possible else None


def atom_row(p, protein, ligand, position, kind, atoms):
    a, b = atoms[protein], atoms[ligand]
    d = math.dist(a["xyz"], b["xyz"])
    row = dict(
        case_id=p["case_id"],
        pdb_id=p["pdb_id"],
        position=position,
        interaction=kind,
        protein_part="backbone" if protein[3] in BACKBONE else "sidechain",
        distance_A=d,
        le_3A=int(d <= 3),
        le_4A=int(d <= 4),
    )
    for who, key, item in [("protein", protein, a), ("ligand", ligand, b)]:
        row.update(
            {
                who + "_" + k: v
                for k, v in zip(("chain", "resnum_icode", "ccd", "atom"), key)
            }
        )
        for k in (
            "cif_atom_id",
            "label_asym",
            "label_atom",
            "alt",
            "element",
            "serial",
            "icode",
            "author_seq",
        ):
            row[who + "_" + k] = item[k]
    return row


def connections(p, pocket, atoms, links):
    found, examined = [], []
    for r in links:
        conn = r["conn_type_id"].lower()
        if not (conn.startswith("covale") or conn in {"disulf", "modres", "metalc"}):
            continue
        aa, bb = [resolve(r, n, atoms) for n in (1, 2)]
        if not aa or not bb:
            # Resolve partial alternate locations from raw record; audit all declared links.
            examined.append(
                dict(id=r["id"], status="endpoint outside selected conformer", raw=r)
            )
            continue
        if aa[:3] != lig(p) and bb[:3] != lig(p):
            continue
        ligand, protein = (aa, bb) if aa[:3] == lig(p) else (bb, aa)
        examined.append(
            dict(
                id=r["id"],
                status="same_image" if same_image(r) else "other/unknown symmetry",
                raw=r,
            )
        )
        if protein[:3] not in pocket or not same_image(r):
            continue
        kind = "metal_coordination" if conn == "metalc" else "covalent"
        row = atom_row(p, protein, ligand, pocket[protein[:3]], kind, atoms)
        row.update(
            evidence="deposited mmCIF _struct_conn",
            connection_id=r["id"],
            native_label=conn,
            symmetry_1=r.get("ptnr1_symmetry"),
            symmetry_2=r.get("ptnr2_symmetry"),
            deposited_distance_A=r.get("pdbx_dist_value"),
        )
        found.append(row)
    return found, examined
