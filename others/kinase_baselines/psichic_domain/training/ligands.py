"""List required small molecules and prepare one shared ligand cache per band."""
import argparse
import fcntl
import sys

import pandas as pd

from paths import BANDS, WORK as HERE
DATA = HERE / 'inputs'
TEST = 'test.csv'


def write_lists():
    test = set(pd.read_csv(DATA / TEST, usecols=['Ligand']).Ligand)
    for band in BANDS:
        if not (DATA / band).is_dir():
            continue
        folder = HERE / 'artifacts' / band
        folder.mkdir(parents=True, exist_ok=True)
        keys = test.copy()
        # Each fold partitions the same band. The training runner also checks every fold.
        fold = DATA / band / 'train_valid_split/train_valid_1'
        for name in ['train.csv', 'valid.csv']:
            keys.update(pd.read_csv(fold / name, usecols=['Ligand']).Ligand)
        (folder / 'smiles.txt').write_text('\n'.join(sorted(keys)) + '\n')
        print(band, len(keys))


def build(band):
    import torch

    from utils import ligand_init
    folder = HERE / 'artifacts' / band
    path = folder / 'ligand.pt'
    smiles = (folder / 'smiles.txt').read_text().splitlines()
    with (folder / 'ligand.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            graphs = torch.load(path, map_location='cpu')
        else:
            graphs = ligand_init(smiles)
        if any(s not in graphs or not isinstance(graphs[s], dict) for s in smiles):
            raise ValueError('Missing ligand graphs in ' + band)
        if not path.exists():
            temp = path.with_suffix('.pt.tmp')
            torch.save(graphs, temp)
            temp.replace(path)
        print(band, len(smiles), 'ligand graphs verified', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('operation', choices=['list', 'build'])
    ap.add_argument('bands', nargs='*', choices=None)
    args = ap.parse_args()
    if args.operation == 'list':
        write_lists()
    else:
        if not args.bands or set(args.bands) - set(BANDS):
            ap.error('Specify valid band names')
        for name in args.bands:
            build(name)
