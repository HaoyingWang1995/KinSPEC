"""Compute intersections of the six original similarity bands across all sources."""
import argparse
import os
from pathlib import Path
import pandas as pd

INPUT = Path(os.environ.get("SPECTRA_SPLIT_ROOT", Path.home() / "dataset" / "SPECTRA_data" /
                            "SPECTRA_dataset" / "data_split_from_merged_true_fold"))
RESULT = Path(__file__).resolve().parent / "reproduced" / "band_pair_overlap.csv"
PAIR = ['SMILES', 'KLIFS']
ANNOTATIONS = ['source', 'unified_bio_label']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=INPUT, help='Directory containing the six band folders')
    parser.add_argument('--output', type=Path, default=RESULT, help='Destination for the overlap matrix CSV')
    args = parser.parse_args()
    frames = []
    bands = []
    for lower in range(10, 61, 10):
        upper = lower + 40
        path = args.input_root / f'band_{lower / 100:.2f}_{upper / 100:.2f}' / 'train.csv'
        frame = pd.read_csv(path, usecols=PAIR + ANNOTATIONS, dtype=str, keep_default_na=False)
        if frame.eq('').any().any() or frame.duplicated(PAIR).any():
            raise ValueError(f'Incomplete or duplicated pairs in {path}')
        band = f'{lower}-{upper}'
        bands.append(band)
        frames.append(frame.assign(band=band))
    records = pd.concat(frames, ignore_index=True)
    pairs = records.groupby(PAIR, sort=False)
    if pairs[ANNOTATIONS].nunique().gt(1).any().any():
        raise ValueError('Conflicting source or label for the same pair')
    presence = pd.crosstab(pairs.ngroup(), records.band).loc[:, bands]
    matrix = presence.T @ presence
    matrix.index.name = 'band'
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(output)
    print(matrix.to_string())
    print(f'Union: {len(presence):,}. Shared by all six: {presence.eq(1).all(axis=1).sum()}.')
    print(output)


if __name__ == '__main__':
    main()
