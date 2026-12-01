"""Verify the four KIBA files and build only missing kinase-domain graphs."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import REPO, WORK as HERE, DOMAINS
OUT = HERE / "kiba"
from embed import sha256_file, validate
from resolve import COLUMN
from resolve import resolve_rows

SEEN_DIR = REPO / 'dataset'
BASE = 'KIBA_SPECTRA_VSDS_10_50_from_merged_remove_overlap_data_t0.80_cleavage_spectra_'
FILES = {
    'unseen': (SEEN_DIR / (BASE + 'unseen_target.csv'), '0f38cac2ec1d9d77b75c7063a66b6f85d1fbbe933b6ab238cc3fb88c6d4a4fd7'),
    'unseen_lude': (SEEN_DIR / 'KIBA_unseen_LUDe_augment_sim08.csv', 'da9386455e17adb0c6dad84a909897089f081d45d924c484c59924dfe8d6f15a'),
    'seen': (SEEN_DIR / (BASE + 'seen_target.csv'), 'f2864fde52e8fbbf1059e57d993875405dd47a430a900ee5b3570f224adffd8b'),
    'seen_lude': (SEEN_DIR / 'KIBA_seen_LUDe_augment_sim08.csv', '1613f496878db62c97d61707659f35f1dd3caaa61f45e27e2d33d3b1e9e1f731'),
}


def prepare(input_dir=None):
    import torch
    from utils import protein_init

    OUT.mkdir(parents=True, exist_ok=True)
    ids = {}
    datasets = {}
    for name, (local, expected) in FILES.items():
        path = input_dir / local.name if input_dir else local
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError((name, digest, expected))
        columns = pd.read_csv(path, nrows=0).columns
        seq_col = 'Protein' if 'Protein' in columns else 'sequence'
        identities, compounds, rows, active = set(), set(), 0, 0
        cols = ['uniprot_id', 'KLIFS', seq_col, 'SMILES', 'KIBA']
        if 'label' in columns:
            cols.append('label')
        for frame in pd.read_csv(path, usecols=cols, chunksize=32000):
            if frame.isna().any().any() or not np.isfinite(frame.KIBA).all():
                raise ValueError((name, 'missing input'))
            labels = frame.KIBA <= 3
            if 'label' in frame and not np.array_equal(labels, frame.label):
                raise ValueError((name, 'label disagreement'))
            rows += len(frame)
            active += int(labels.sum())
            compounds.update(frame.SMILES.unique())
            identities.update(frame[['uniprot_id', 'KLIFS', seq_col]].drop_duplicates().itertuples(index=False, name=None))
        for uid, pocket, full in identities:
            if ids.setdefault(pocket, (uid, full)) != (uid, full):
                raise ValueError(('conflicting identities', uid))
        datasets[name] = dict(path=str(path), sha256=digest, rows=rows, active=active,
                              targets=len(identities), ligands=len(compounds))
        print(name, datasets[name], flush=True)
    rows = resolve_rows({p: [v[1]] for p, v in sorted(ids.items())},
                        json.loads((DOMAINS / 'uniprot_snapshot.json').read_text()))
    for row in rows:
        if row['reference_UniProt_ID'] != ids[row['KLIFS']][0]:
            raise ValueError(('accession mismatch', row['kinase_name']))
    mapping = pd.DataFrame(rows)
    if mapping.reference_UniProt_ID.duplicated().any():
        raise ValueError('UniProt accession has multiple domain mappings')
    mapping.to_csv(OUT / 'domain_mapping.csv', index=False)
    source_graph = HERE / 'artifacts/protein.pt'
    embed_meta = json.loads((HERE / 'artifacts/embedding.json').read_text())
    if sha256_file(source_graph) != embed_meta['sha256']:
        raise ValueError('Training protein cache digest mismatch')
    graphs = torch.load(source_graph, map_location='cpu')
    seqs = set(mapping[COLUMN])
    missing = sorted(seqs - set(graphs))
    extra_file = OUT / 'extra_protein.pt'
    if extra_file.exists():
        extra = torch.load(extra_file, map_location='cpu')
        if set(extra) != set(missing):
            raise ValueError('Existing extra graph cache has unexpected sequence keys')
    else:
        for filename, digest in embed_meta['weights_sha256'].items():
            if sha256_file(Path(torch.hub.get_dir()) / 'checkpoints' / filename) != digest:
                raise ValueError(('ESM checkpoint mismatch', filename))
        extra = protein_init(missing) if missing else {}
    graphs.update(extra)
    for seq in seqs:
        validate(seq, graphs[seq])
    if not extra_file.exists():
        tmp = extra_file.with_suffix('.tmp')
        torch.save(extra, tmp)
        os.replace(tmp, extra_file)
    meta = dict(datasets=datasets, domain_mapping_sha256=sha256_file(OUT / 'domain_mapping.csv'),
                extra_graph_sha256=sha256_file(extra_file), training_graph_sha256=embed_meta['sha256'],
                extra_graph_count=len(extra), domains=len(seqs), esm=embed_meta['model'])
    (OUT / 'manifest.json.tmp').write_text(json.dumps(meta, indent=2) + '\n')
    os.replace(OUT / 'manifest.json.tmp', OUT / 'manifest.json')
    print('Verified', len(seqs), 'domains,', len(extra), 'new graphs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, help='Directory containing the four authoritative filenames')
    prepare(parser.parse_args().input_dir)
