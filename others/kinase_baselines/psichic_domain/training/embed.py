"""Compute the PSICHIC ESM2/contact graph once per distinct sequence, with an atomic cache."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

from paths import WORK as HERE, DOMAINS
from resolve import COLUMN


from utils import protein_init


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-corrections', action='store_true')
    args = parser.parse_args()
    rows = list(csv.DictReader((DOMAINS / 'domain_mapping.csv').open()))
    sequences = {row[COLUMN] for row in rows if args.include_corrections or not row['exception']}
    out = HERE / 'artifacts'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'embedding.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = out / 'protein.pt'
        graphs = torch.load(path, map_location='cpu') if path.exists() else {}
        for seq in sorted(set(graphs) & sequences):
            validate(seq, graphs[seq])
        missing = sorted(sequences - graphs.keys())
        if missing:
            graphs.update(protein_init(missing))
        for seq in sequences:
            validate(seq, graphs[seq])
        if missing:
            tmp = path.with_suffix('.pt.tmp')
            torch.save(graphs, tmp)
            os.replace(tmp, path)
        checkpoints = Path(torch.hub.get_dir()) / 'checkpoints'
        weights = sorted(checkpoints.glob('esm2_t33_650M_UR50D*.pt'))
        meta = {'num_graphs': len(graphs), 'sha256': sha256_file(path), 'torch': torch.__version__,
                'cuda': torch.version.cuda, 'model': 'esm2_t33_650M_UR50D', 'layer': 33,
                'weights_sha256': {f.name: sha256_file(f) for f in weights}}
        (out / 'embedding.json').write_text(json.dumps(meta, indent=2) + '\n')
        print(json.dumps(meta), flush=True)


def validate(seq, graph):
    emb, edges, weights = graph['token_representation'], graph['edge_index'], graph['edge_weight']
    if (graph['seq'] != seq or graph['num_nodes'] != len(seq)
            or tuple(emb.shape) != (len(seq), 1280) or tuple(graph['seq_feat'].shape) != (len(seq), 33)
            or not torch.isfinite(emb).all() or edges.shape[0] != 2 or edges.shape[1] != len(weights)
            or edges.min() < 0 or edges.max() >= len(seq) or not torch.isfinite(weights).all()):
        raise ValueError('Invalid protein graph for ' + hashlib.sha256(seq.encode()).hexdigest())


if __name__ == '__main__':
    main()
