"""Aggregate signed bit contributions over distinct Morgan atom sets."""

import json
from collections import defaultdict
import numpy as np
import pandas as pd


def environment_tables(pair_id, occurrences, candidates, binary, bit_scores):
    """Split each fingerprint-bit score over occurrences before combining identical atom sets."""
    occ = occurrences.loc[
        occurrences.pair_id.eq(pair_id),
        ["bit", "occurrence", "center_atom", "radius", "atoms"],
    ].copy()
    if occ.empty or occ[["bit", "occurrence"]].duplicated().any():
        raise ValueError(f"{pair_id}: missing or repeated emitted occurrence")
    bit_ids = occ.bit.to_numpy(dtype=np.int64)
    np.testing.assert_array_equal(np.unique(bit_ids), np.flatnonzero(binary))
    if bit_scores.shape != (4096,) or not np.isfinite(bit_scores).all():
        raise ValueError(f"{pair_id}: invalid unrounded bit scores")
    multiplicity = np.bincount(bit_ids, minlength=4096)
    # Preserve the original float64 operation order for tied atom sets.
    sizes = occ["atoms"].str.count(",").to_numpy(dtype=np.int64) + 1
    occ["per_atom_signed_net"] = bit_scores[bit_ids] / (multiplicity[bit_ids] * sizes)
    occ["environment_signed"] = occ["per_atom_signed_net"] * sizes
    occ["pair_id"] = pair_id
    groups = defaultdict(list)
    for row in occ.itertuples(index=False):
        atom_set = tuple(map(int, row.atoms.split(",")))
        if not atom_set or atom_set != tuple(sorted(set(atom_set))):
            raise ValueError(f"{pair_id}: invalid atom tuple {atom_set}")
        groups[atom_set].append(row)
    expected = set(candidates.loc[candidates.pair_id.eq(pair_id), "atoms"])
    if {",".join(map(str, g)) for g in groups} != expected:
        raise ValueError(f"{pair_id}: frozen candidate environments differ")
    rows = []
    for atoms, members in groups.items():
        # Use pandas' checked grouping sum, including compensated summation,
        # as in the original rank_environments.
        rows.append(
            dict(
                pair_id=pair_id,
                atom_tuple=atoms,
                atoms=",".join(map(str, atoms)),
                n_atoms=len(atoms),
                size=len(atoms),
                occurrences=len(members),
                source_bits=",".join(str(i) for i in sorted({m.bit for m in members})),
                source_occurrences=json.dumps(
                    [[m.bit, m.occurrence, m.center_atom, m.radius] for m in members],
                    separators=(",", ":"),
                ),
            )
        )
    env = pd.DataFrame(rows)
    net = occ.groupby("atoms", sort=False).environment_signed.sum()
    env["net"] = env.atoms.map(net)
    env["abs_net"] = env.net.abs()
    env = env.sort_values(
        ["abs_net", "atom_tuple"], ascending=[False, True]
    ).reset_index(drop=True)
    env["rank"] = np.arange(1, len(env) + 1)
    np.testing.assert_allclose(
        env.net.sum(),
        bit_scores[np.asarray(binary, dtype=bool)].sum(),
        rtol=1e-10,
        atol=1e-10,
    )
    occ["rank"] = occ.atoms.map(dict(zip(env.atoms, env["rank"])))
    return env.drop(columns="atom_tuple"), occ
