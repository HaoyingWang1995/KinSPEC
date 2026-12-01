from common import ROOT, gemmi
from structure_contacts import records as cat
from rdkit import Chem
import sys, json


def reference(ccd):
    path = ROOT / "inputs/ccd" / (ccd + ".cif")
    block = gemmi.cif.read(str(path)).sole_block()
    aa = cat(block, "_chem_comp_atom.")
    bb = cat(block, "_chem_comp_bond.")
    mol = Chem.RWMol()
    names = []
    indices = {}
    charges = {}
    for r in aa:
        name = r["atom_id"]
        atom = Chem.Atom(r["type_symbol"].capitalize())
        atom.SetFormalCharge(int(r["charge"]))
        indices[name] = mol.AddAtom(atom)
        names.append(name)
        charges[name] = atom.GetFormalCharge()
    order = {"SING": 1, "DOUB": 2, "TRIP": 3}
    bonds = {}
    for r in bb:
        a, b = r["atom_id_1"], r["atom_id_2"]
        o = order[r["value_order"]]
        bonds[frozenset((a, b))] = o
        mol.AddBond(
            indices[a],
            indices[b],
            (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)[o - 1],
        )
    mol = mol.GetMol()
    Chem.SanitizeMol(mol)
    aromatic_atoms = {names[a.GetIdx()] for a in mol.GetAtoms() if a.GetIsAromatic()}
    aromatic_bonds = {
        frozenset((names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()]))
        for b in mol.GetBonds()
        if b.GetIsAromatic()
    }
    rings = set()
    for ring in Chem.GetSymmSSSR(mol):
        rr = [names[i] for i in ring]
        if 5 <= len(rr) <= 6 and all(
            frozenset((rr[i - 1], n)) in aromatic_bonds for i, n in enumerate(rr)
        ):
            rings.add(frozenset(rr))
    return path, bonds, charges, aromatic_atoms, aromatic_bonds, rings


if __name__ == "__main__":
    p, b, c, a, ab, r = reference(sys.argv[1])
    print(
        json.dumps(
            [
                str(p),
                [(sorted(key), v) for key, v in b.items()],
                c,
                sorted(a),
                [sorted(key) for key in ab],
                [sorted(key) for key in r],
            ]
        )
    )
