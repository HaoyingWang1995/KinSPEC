"""Add Reduce hydrogens while retaining the original mmCIF heavy-atom rows and labels."""

from collections import defaultdict
import math
import subprocess
import os
from common import check, clean, gemmi, lig


def hydrogenate(p, work, atoms):
    heavy = gemmi.read_structure(str(work))
    pdb = work.parent / "reduce_input.pdb"
    heavy.write_pdb(str(pdb))
    result = work.parent / "reduce_output.pdb"
    command = [
        os.environ.get("REDUCE_BIN", "reduce"),
        "-NOFLIP",
        "-HIS",
        "-DB",
        os.environ["REDUCE_HET_DICT"],
        str(pdb),
    ]
    with result.open("w") as out, (work.parent / "reduce.log").open("w") as err:
        print(" ".join(command), file=err, flush=True)
        proc = subprocess.run(command, stdout=out, stderr=err)
    check(proc.returncode == 0, f"Reduce exit {proc.returncode}")
    with_h = gemmi.read_structure(str(result))
    hs = defaultdict(list)
    seen = set()
    for chain in with_h[0]:
        for r in chain:
            k = (chain.name, str(r.seqid).strip(), r.name)
            for a in r:
                if a.element.is_hydrogen:
                    hs[k].append((a.name, a.pos.tolist(), a.occ, a.b_iso))
                else:
                    key = (*k, a.name)
                    check(
                        key not in seen
                        and key in atoms
                        and math.dist(atoms[key]["xyz"], a.pos.tolist()) < 1e-6,
                        f"Reduce altered heavy atom {key}",
                    )
                    seen.add(key)
    check(seen == set(atoms), "Reduce lost frozen atoms")
    check(len(hs[lig(p)]) > 0, "Reduce did not place ligand hydrogens")
    doc = gemmi.cif.read(str(work))
    block = doc.sole_block()
    site = block.get_mmcif_category("_atom_site.")
    group = defaultdict(list)
    for i in range(len(site["id"])):
        k = (
            site["auth_asym_id"][i],
            site["auth_seq_id"][i] + clean(site["pdbx_PDB_ins_code"][i]),
            site["auth_comp_id"][i],
        )
        group[k].append(i)
    check(set(hs) <= set(group), "Unmapped Reduce H residue")
    new = {name: [] for name in site}
    serial = max(map(int, site["id"]))
    for k, indices in group.items():
        for name in site:
            new[name].extend(site[name][i] for i in indices)
        for name, xyz, occ, b in hs[k]:
            serial += 1
            row = {field: site[field][indices[0]] for field in site}
            row.update(
                id=str(serial),
                label_atom_id=name,
                auth_atom_id=name,
                type_symbol="H",
                pdbx_formal_charge=None,
                occupancy=f"{occ:.2f}",
                B_iso_or_equiv=f"{b:.2f}",
                Cartn_x=str(xyz[0]),
                Cartn_y=str(xyz[1]),
                Cartn_z=str(xyz[2]),
            )
            for field in new:
                new[field].append(row[field])
    block.set_mmcif_category("_atom_site.", new)
    path = work.with_name("arpeggio_input_H.cif")
    doc.write_file(str(path))
    return path, sum(map(len, hs.values())), len(hs[lig(p)])
