"""Expand the exact projected training, validation and VSDS inputs.

Run python others/kinase_baselines/psichic_domain/training/prepare_training.py
then run training/embed.py --include-corrections, training/ligands.py list,
training/ligands.py build band_0.10_0.50 and training/train.py band_0.10_0.50.
The complete expansion uses about 1 GiB. Use --band to expand one band.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from paths import DATA, WORK, BANDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band", choices=BANDS)
    args = parser.parse_args()
    data = DATA / "training"
    with gzip.open(data / "unique_rows.csv.gz", "rb") as file:
        header = file.readline()
        rows = list(file)
    expected = json.loads((data / "input_sha256.json").read_text())
    with np.load(data / "fold_row_order.npz", allow_pickle=False) as source:
        for name, sha256 in expected.items():
            if args.band and name != "test.csv" and not name.startswith(args.band + "/"):
                continue
            dest = WORK / "inputs" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as file:
                file.write(header)
                file.writelines(rows[index] for index in source[name])
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha256:
                raise ValueError(f"Split reconstruction failed: {name}")
            tmp.replace(dest)


if __name__ == "__main__":
    main()
