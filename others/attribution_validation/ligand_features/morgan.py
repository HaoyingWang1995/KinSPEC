"""Generate distinct environments using zero-based atoms in the raw training SMILES."""

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


def candidates(key, mol):
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=4096, includeChirality=False
    )
    extra = rdFingerprintGenerator.AdditionalOutput()
    extra.AllocateBitInfoMap()
    fp = gen.GetFingerprint(mol, additionalOutput=extra)
    occ = []
    sets = set()
    for bit, positions in sorted(extra.GetBitInfoMap().items()):
        for j, (center, radius) in enumerate(positions):
            atoms = {center}
            if radius:
                for b in Chem.FindAtomEnvironmentOfRadiusN(mol, radius, center):
                    bond = mol.GetBondWithIdx(b)
                    atoms.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            ordered = tuple(sorted(atoms))
            occ.append(
                dict(
                    pair_id=key,
                    bit=bit,
                    occurrence=j,
                    center_atom=center,
                    radius=radius,
                    atoms=",".join(map(str, ordered)),
                )
            )
            sets.add(ordered)
    return fp.ToBitString(), occ, sorted(sets)
