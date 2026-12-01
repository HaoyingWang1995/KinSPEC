"""Rebuild Table S8 and Figure S20. Run python others/molecular_representations/fingerprint_reconstruction/reproduce.py.

Table S8 uses full-width, unrounded decoder outputs with the strict threshold x_hat > 0.5.
The NPZ vectors are in the row order of dataset/LSAE_mol_test_ZINC_1000k_random.txt. Top-K recall uses
the number of on bits in each input fingerprint for K and fractional credit for boundary ties.
This export uses the archived reconstruction counts and molecule-level rankings.
For a fresh reconstruction, obtain the optional full 1,024-dimensional weights and use reconstruct.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from plot import MODELS, main as plot_figure

HERE = Path(__file__).resolve().parent


def main():
    out = HERE / "reproduced"
    out.mkdir(exist_ok=True)
    counts = pd.read_csv(HERE / "data/reconstruction_totals.csv", float_precision="round_trip").set_index("method")
    table = []
    for label, name, _ in MODELS:
        method = "Gaussian RP" if name == "RP" else name
        r = counts.loc[method]
        if r.n_bits != 4096*r.n_molecules or r.TP + r.FN != r.n_true_ones or r.TP+r.FP+r.FN+r.TN != r.n_bits:
            raise ValueError(f"Inconsistent reconstruction counts for {method}")
        row = dict(method=method, n_molecules=int(r.n_molecules), RMSE=np.sqrt(r.SSE/r.n_bits),
                   bit1_RMSE=np.sqrt(r.bit1_SSE/r.n_true_ones), precision=r.TP/(r.TP+r.FP), recall=r.TP/(r.TP+r.FN))
        with np.load(HERE / "data" / f"{label}.npz") as scores:
            for metric in ("bit_AUROC", "top_k_recall"):
                values = scores[metric]
                if len(values) != r.n_molecules or not np.all((values >= 0) & (values <= 1)):
                    raise ValueError(f"Incomplete molecular ranks for {method}")
                row[metric+"_mean"] = np.mean(values)
                row[metric+"_median"] = np.median(values)
        table.append(row)
    pd.DataFrame(table).to_csv(out / "S8.csv",index=False)
    plot_figure()


if __name__ == "__main__":
    main()

