"""Native PLIP analysis of the full frozen structure, with CCD-validated ligand chemistry."""

import itertools
import math
from lxml import etree
from openbabel import openbabel as ob
from plip.basic import config
from plip.structure.preparation import PDBComplex
from plip.exchange.report import StructureReport
import subprocess, sys, json
from pathlib import Path
from common import check as ck, lig as id_lig, gemmi, dump, digest as sha

PROT = {
    "PHE": ["CG CD1 CE1 CZ CE2 CD2"],
    "TYR": ["CG CD1 CE1 CZ CE2 CD2"],
    "HIS": ["CG ND1 CE1 NE2 CD2"],
    "TRP": ["CG CD1 NE1 CE2 CD2", "CD2 CE2 CZ2 CH2 CZ3 CE3"],
}


def reference(ccd):
    result = subprocess.check_output(
        [sys.executable, "-Bu", str(Path(__file__).with_name("ccd_reference.py")), ccd],
        text=True,
    )
    path, edges, charges, atoms, bonds, rings = json.loads(result)
    return (
        Path(path),
        {frozenset(k): v for k, v in edges},
        charges,
        set(atoms),
        set(map(frozenset, bonds)),
        set(map(frozenset, rings)),
    )


def plip_run(q, atoms, pocket, folder):
    ccd = q["ligand_ccd"]
    ref, bonds, charges, aroma, aro_bonds, ref_rings = reference(ccd)
    oldfolder = folder
    st = gemmi.read_structure(str(oldfolder / "arpeggio_input_H.cif"))
    pdb = folder / (q["pdb_id"] + ".pdb")
    st.write_pdb(str(pdb))
    serial = {}
    elements = {}
    coordinates = {}
    for s in pdb.read_text().splitlines():
        if s.startswith(("ATOM  ", "HETATM")):
            ix = int(s[6:11])
            key = (
                s[21],
                s[22:26].strip() + s[26].strip(),
                s[17:20].strip(),
                s[12:16].strip(),
            )
            serial[ix] = key
            elements[ix] = s[76:78].strip().upper()
            coordinates[ix] = tuple(float(s[i : i + 8]) for i in (30, 38, 46))
            if elements[ix] not in {"H", "D"}:
                ck(
                    key in atoms
                    and math.dist(coordinates[ix], atoms[key]["xyz"]) < 1e-6
                    and elements[ix] == atoms[key]["element"].upper(),
                    "PDB conversion lost frozen atom",
                )
    ck(
        {k for i, k in serial.items() if elements[i] not in {"H", "D"}} == set(atoms),
        "PDB context incomplete",
    )
    config.NOHYDRO = True
    config.NOFIX = True
    config.NOPDBCANMAP = True
    config.BREAKCOMPOSITE = True
    config.MODEL = 1
    obj = PDBComplex()
    obj.output_path = str(folder) + "/"
    obj.load_pdb(str(pdb))
    (lig,) = [
        l
        for l in obj.ligands
        if (l.chain, str(l.position), l.hetid)
        == (q["ligand_chain"], q["ligand_auth_seq_id"], ccd)
    ]
    obmol = lig.mol.OBMol
    name_by_idx = {}
    ligand_atoms = {}
    for a in lig.mol.atoms:
        i = obj.Mapper.mapid(a.idx, mtype="ligand", bsid=lig.mol.title)
        k = serial[i]
        ck(
            k[:3] == id_lig(q) and math.dist(coordinates[i], a.coords) < 1e-5,
            "PLIP ligand instance/coord",
        )
        if a.atomicnum > 1:
            ck(k[3] in charges, "Unmapped ligand atom in CCD")
            name_by_idx[a.idx] = k[3]
            ligand_atoms[k[3]] = a.OBAtom
    ck(
        set(ligand_atoms) == {k[3] for k in atoms if k[:3] == id_lig(q)},
        "PLIP ligand incomplete",
    )
    ck(
        all(r <= set(ligand_atoms) for r in ref_rings),
        "Deposited aromatic ring missing heavy atoms",
    )
    # Restore deposited heavy-atom graph prior to native characterization. Alternate Kekule assignments
    # describe the same aromatic ring; preserve the actual CCD order for reproducibility.
    wanted = {b: o for b, o in bonds.items() if b <= set(ligand_atoms)}
    actual = {}
    for b in ob.OBMolBondIter(obmol):
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in name_by_idx and j in name_by_idx:
            actual[frozenset((name_by_idx[i], name_by_idx[j]))] = b.GetBondOrder()
    diff = sum(
        actual.get(key) != wanted.get(key) for key in actual.keys() | wanted.keys()
    )
    for key in actual.keys() - wanted.keys():
        a, b = [ligand_atoms[n] for n in key]
        obmol.DeleteBond(obmol.GetBond(a, b))
    for key, o in wanted.items():
        a, b = [ligand_atoms[n] for n in key]
        if key not in actual:
            obmol.AddBond(a.GetIdx(), b.GetIdx(), o)
        bond = obmol.GetBond(a, b)
        bond.SetBondOrder(o)
        bond.SetAromatic(key in aro_bonds)
    for name, a in ligand_atoms.items():
        a.SetFormalCharge(charges[name])
        a.SetAromatic(name in aroma)
    obmol.SetAromaticPerceived(True)
    for key, o in wanted.items():
        a, b = [ligand_atoms[n] for n in key]
        ck(
            obmol.GetBond(a, b).GetBondOrder() == o,
            "Cannot restore ligand CCD bond order",
        )
    dump(
        folder / "ligand_graph.json",
        dict(
            ccd=ccd,
            source_sha256=sha(ref),
            observed_heavy_atoms=sorted(ligand_atoms),
            aromatic_atoms=sorted(aroma),
            bonds=[
                dict(
                    atoms=sorted(k),
                    import_order=actual.get(k),
                    ccd_order=wanted.get(k),
                    aromatic=k in aro_bonds,
                )
                for k in sorted(
                    actual.keys() | wanted.keys(), key=lambda edge: sorted(edge)
                )
            ],
        ),
    )
    obj.characterize_complex(lig)
    (interaction,) = obj.interaction_sets.values()
    xml = StructureReport(obj)
    (folder / "plip_raw.xml").write_bytes(
        etree.tostring(
            xml.xmlreport, pretty_print=True, encoding="UTF-8", xml_declaration=True
        )
    )

    def keys(ring):
        kk = [serial[int(i)] for i in ring.atoms_orig_idx]
        ck(len(kk) == len(set(kk)) and all(k in atoms for k in kk), "Ring atom mapping")
        for k, a in zip(kk, ring.atoms):
            ck(math.dist(atoms[k]["xyz"], a.coords) < 1e-5, "Ring atom coordinates")
        return kk

    perceived = {frozenset(k[3] for k in keys(r)) for r in interaction.ligand.rings}
    details = dict(
        reference_sha256=sha(ref),
        source_PDB_sha256=sha(pdb),
        ligand_heavy_atoms=len(ligand_atoms),
        ccd_graph_order_changes=diff,
        ccd_aromatic_rings=sorted(sorted(r) for r in ref_rings),
        plip_rings=sorted(sorted(r) for r in perceived),
        full_context_heavy_atoms=len(atoms),
    )
    dump(folder / "ring_qc.json", details)
    ck(ref_rings <= perceived, "CCD aromatic rings missing from PLIP")
    # A chemically nonaromatic ring can pass PLIP's additional planarity heuristic.
    # Keep native planarity-based assignments and separately flag the CCD aromatic subset.
    # The XML exporter sorts interactions. Match both original ring atom sets, independent of order.
    xml_ids = {
        (
            frozenset(int(x.text) for x in node.findall("./prot_idx_list/idx")),
            frozenset(int(x.text) for x in node.findall("./lig_idx_list/idx")),
        ): int(node.get("id"))
        for node in xml.xmlreport.findall(".//pi_stack")
    }
    out = []
    seen = set()
    for index, hit in enumerate(interaction.pistacking, 1):
        l = keys(hit.ligandring)
        p = keys(hit.proteinring)
        ck({k[:3] for k in l} == {id_lig(q)}, "Wrong pi ligand")
        if len({k[:3] for k in p}) != 1 or p[0][:3] not in pocket:
            continue
        names = frozenset(k[3] for k in p)
        if names not in {frozenset(s.split()) for s in PROT.get(p[0][2], [])}:
            continue
        ccd_aromatic = frozenset(k[3] for k in l) in ref_rings
        mode = {"P": "parallel", "T": "T"}[hit.type]
        sig = (frozenset(p), frozenset(l))
        ck(sig not in seen, "Duplicate PLIP ring pair")
        seen.add(sig)
        nearest = min(
            math.dist(atoms[a]["xyz"], atoms[b]["xyz"])
            for a, b in itertools.product(p, l)
        )
        centroid = lambda ring: tuple(
            sum(atoms[k]["xyz"][i] for k in ring) / len(ring) for i in range(3)
        )
        d = float(hit.distance)
        ck(abs(math.dist(centroid(p), centroid(l)) - d) < 1e-6, "PLIP centroid map")
        row = dict(
            case_id=q["case_id"],
            pdb_id=q["pdb_id"],
            position=pocket[p[0][:3]],
            type=mode,
            plip_record=xml_ids[
                (
                    frozenset(hit.proteinring.atoms_orig_idx),
                    frozenset(hit.ligandring.atoms_orig_idx),
                )
            ],
            plip_native_object_index=index,
            ligand_ccd_aromatic=int(ccd_aromatic),
            ligand_ring_basis="CCD aromatic"
            if ccd_aromatic
            else "PLIP native ring, CCD nonaromatic",
            centroid_A=d,
            angle_deg=float(hit.angle),
            offset_A=float(hit.offset),
            min_ring_atom_A=nearest,
            le_3A=int(nearest <= 3),
            le_4A=int(nearest <= 4),
        )
        for label, ring in (("protein", p), ("ligand", l)):
            row.update(
                {
                    label + "_chain": ring[0][0],
                    label + "_resnum_icode": ring[0][1],
                    label + "_ccd": ring[0][2],
                    label + "_atoms": "|".join(k[3] for k in ring),
                    label + "_mmcif_ids": "|".join(atoms[k]["id"] for k in ring),
                }
            )
        out.append(row)
    return out, details
