"""Reproduce the final sample from the 115 eligible training pairs and their measured labels.

Run python others/attribution_validation/protein_contacts/select_cohort.py.
The frozen structure manifest supplies the selected ligand instance for each retained PDB ID.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    pool = (
        pd.read_csv(ROOT / "inputs/eligible_pairs.csv")
        .sort_values("case_id")
        .reset_index(drop=True)
    )
    pool["group"] = np.where(
        pool.classification_label == 1, "A", np.where(pool.probability >= 0.5, "C", "B")
    )
    generator = np.random.default_rng(42)
    selected = []
    for group, limit in zip("ABC", (20, 10, 10)):
        ix = pool.index[pool.group == group].to_numpy()
        selected.extend(
            ix if len(ix) <= limit else generator.choice(ix, limit, replace=False)
        )
    remaining = np.setdiff1d(pool.index, selected)
    selected.extend(
        generator.choice(
            remaining, min(40 - len(selected), len(remaining)), replace=False
        )
    )
    drawn = pool.iloc[sorted(selected)]
    # The training material for the 3HLL ligand had unresolved axial stereochemistry.
    retained = drawn.loc[drawn.pdb_id != "3HLL"]
    structures = pd.read_csv(ROOT / "inputs/structures.csv")
    pd.testing.assert_frame_equal(
        retained[["case_id", "pdb_id", "group"]].reset_index(drop=True),
        structures[["case_id", "pdb_id", "group"]],
    )
    dest = ROOT / "reproduced"
    dest.mkdir(parents=True, exist_ok=True)
    retained.merge(
        structures[
            ["case_id", "protein_chain", "ligand_chain", "ligand_ccd", "ligand_resnum"]
        ],
        on="case_id",
        validate="one_to_one",
    ).to_csv(dest / "selected_cohort.csv", index=False)


if __name__ == "__main__":
    main()
