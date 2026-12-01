"""Run five folds per specified band using the original 100-epoch classification protocol."""
import argparse
import fcntl
import json
import hashlib
import os
import subprocess
import sys
import time

import pandas as pd

from paths import BANDS, WORK as HERE, CODE
from enrichment import calculate_ef


def run_band(band, policy, domain_keys):
    root = HERE / 'results' / policy / band
    root.mkdir(parents=True, exist_ok=True)
    summaries = []
    cache = HERE / 'artifacts'
    ligand = cache / band / 'ligand.pt'
    mol_keys = set((ligand.parent / 'smiles.txt').read_text().splitlines())
    test_path = HERE / 'inputs/test.csv'
    test = pd.read_csv(test_path)
    for i in range(1, 6):
        fold = HERE / 'inputs' / band / 'train_valid_split' / ('train_valid_' + str(i))
        expected_hashes = {}
        for f in [fold / 'train.csv', fold / 'valid.csv', test_path]:
            frame = pd.read_csv(f)
            if not (set(frame.Protein) <= domain_keys and set(frame.Ligand) <= mol_keys):
                raise ValueError('Missing graph or invalid domain in ' + str(f))
            expected_hashes[str(f.name)] = hashlib.sha256(f.read_bytes()).hexdigest()
        for name, graph in [('protein.pt', cache / 'protein.pt'), ('ligand.pt', ligand)]:
            if not graph.is_file():
                raise FileNotFoundError(graph)
            link = fold / name
            if not link.exists():
                link.symlink_to(os.path.relpath(graph, fold))
            if not link.samefile(graph):
                raise ValueError('Unexpected graph cache ' + str(link))
        dest = root / ('fold_' + str(i))
        dest.mkdir(exist_ok=True)
        completion = dest / 'completed.json'
        if completion.exists():
            record = json.loads(completion.read_text())
            if record['input_sha256'] != expected_hashes:
                raise ValueError('Previous result has different inputs: ' + str(completion))
            summaries.append(record['ef'])
            continue
        attempt = dest / ('attempt_' + time.strftime('%Y%m%d_%H%M%S'))
        attempt.mkdir()
        cmd = [sys.executable, '-u', 'main.py', '--datafolder', str(fold), '--test_file', str(test_path),
               '--epochs', '100', '--seed', '1', '--batch_size', '16', '--classification_task', 'True',
               '--result_path', str(attempt), '--config_path', str(CODE / 'config.json'), '--no-save-interpret']
        print(band, 'fold', i, 'starting', flush=True)
        with (attempt / 'train.log').open('w') as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=CODE, check=True)
        out = pd.read_csv(attempt / 'test_prediction_seed1.csv')
        scores = out.predicted_binary_interaction
        if (not out[test.columns].equals(test) or not scores.between(0, 1).all()
                or not (attempt / 'save_model_seed1/model.pt').is_file()):
            raise ValueError('Incomplete or invalid predictions for ' + str(attempt))
        ef = calculate_ef(test.classification_label, scores)
        record = {'attempt': attempt.name, 'input_sha256': expected_hashes, 'ef': ef}
        tmp = completion.with_suffix('.tmp')
        tmp.write_text(json.dumps(record, indent=2) + '\n')
        tmp.replace(completion)
        summaries.append(ef)
    frame = pd.DataFrame(summaries)
    frame.index = range(1, 6)
    frame.to_csv(root / 'ef_by_fold.csv', index_label='fold')
    pd.DataFrame({'mean': frame.mean(), 'std': frame.std(ddof=0)}).to_csv(root / 'ef_summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bands', nargs='+', choices=BANDS)
    args = parser.parse_args()
    policy = 'correct'
    if policy not in ('correct', 'exclude'):
        raise ValueError('The source accession conflicts still need a decision before training')
    import torch
    graphs = torch.load(HERE / 'artifacts/protein.pt', map_location='cpu')
    domain_keys = set(graphs)
    del graphs
    for band in args.bands:
        with (HERE / 'artifacts' / band / 'training.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_band(band, policy, domain_keys)


if __name__ == '__main__':
    main()
