"""Prepare the exact ZINC22 input from the two released KinSPEC dataset files.

Run python others/molecular_representations/fingerprint_reconstruction/pack_zinc.py.
First run python dataset/download_dataset_hf.py --files zinc_morgan.csv LSAE_mol_test_ZINC_1000k_random.txt.
The zero-based row of each archived NPZ vector indexes the member list after its header.
By default the derived array is placed in reproduced/zinc22/packed.npy. Use --output
to share the derived array with another run (e.g. dataset/zinc22/packed.npy).
"""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def main(args):
    dataset = args.dataset
    source, members = dataset / "zinc_morgan.csv", dataset / "LSAE_mol_test_ZINC_1000k_random.txt"
    signature = pd.read_csv(HERE / "data/zinc22_order.csv").set_index("filename").sha256
    for path in (source, members):
        if digest(path) != signature.loc[path.name]:
            raise ValueError(f"Unexpected fixed ZINC22 input {path}")
    target = args.output
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if digest(target) == signature.loc["packed.npy"]:
            return
        raise FileExistsError(f"A different file exists at {target}")
    fd,name = tempfile.mkstemp(dir=target.parent,suffix=".npy")
    os.close(fd)
    tmp = Path(name)
    try:
        values = np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint8,shape=(1_000_000,512))
        start = 0
        for chunk in pd.read_csv(source,usecols=["Morgan"],dtype=str,chunksize=2048,keep_default_na=False):
            if not chunk.Morgan.str.len().eq(4096).all():
                raise ValueError("Invalid fingerprint length")
            bits = np.frombuffer("".join(chunk.Morgan).encode("ascii"),np.uint8).reshape(-1,4096)-48
            if bits.max() > 1:
                raise ValueError("Unexpected character in a Morgan fingerprint")
            values[start:start+len(chunk)] = np.packbits(bits,axis=1,bitorder="big")
            start += len(chunk)
        values.flush()
        del values
        if start != 1_000_000 or digest(tmp) != signature.loc["packed.npy"]:
            raise ValueError("Packed fingerprints differ from the frozen input")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--dataset",type=Path,default=HERE.parents[2] / "dataset")
    cli.add_argument("--output",type=Path,default=HERE / "reproduced/zinc22/packed.npy")
    main(cli.parse_args())

