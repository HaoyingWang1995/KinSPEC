"""Score KIBA with the five 10–50% domain PSICHIC checkpoints.

Prepare domain graphs with training/embed.py --include-corrections, then run
training/kiba/prepare_inputs.py --input-dir /path/to/downloaded/dataset.
Place the five model.pt files at the destinations in checkpoints.csv. For example,
run python others/kinase_baselines/psichic_domain/training/kiba/evaluate.py unseen.
"""
import argparse
import fcntl
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_geometric
from rdkit import rdBase
from torch_geometric.loader import DataLoader

from prepare_inputs import COLUMN, HERE, OUT, sha256_file
from paths import REPO, MODULE
from models.net import net
from utils.dataset import ProteinMoleculeDataset
from utils.ligand_init import smiles2graph
from metrics import summarize

BAND = 'band_0.10_0.50'
BATCH = 16
CHUNK = 2048
FOLDS = range(1, 6)


def write_json(path, payload):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def load_models(device):
    models, artifacts = [], {}
    checksums = pd.read_csv(MODULE / 'checkpoints.csv').set_index('file').sha256
    for fold in FOLDS:
        config_folder = MODULE / 'config' / BAND / f'fold_{fold}'
        weights = Path(os.environ.get('PSICHIC_MODELS', REPO / 'model/PSICHIC_domain')) / BAND / f'fold_{fold}' / 'model.pt'
        artifacts[fold] = {f: sha256_file(config_folder / f) for f in ['degree.pt', 'config.json']}
        artifacts[fold]['model.pt'] = sha256_file(weights)
        if artifacts[fold]['model.pt'] != checksums.loc[f'model/PSICHIC_domain/{BAND}/fold_{fold}/model.pt']:
            raise ValueError(f'Wrong model for fold {fold}')
        config = json.loads((config_folder / 'config.json').read_text())
        degree = torch.load(config_folder / 'degree.pt', map_location='cpu')
        tasks = config['tasks']
        model = net(degree['ligand_deg'].to(device), degree['protein_deg'].to(device),
                    **config['params'], regression_head=tasks['regression_task'],
                    classification_head=tasks['classification_task'],
                    multiclassification_head=tasks['mclassification_task'], device=device).to(device)
        model.load_state_dict(torch.load(weights, map_location='cpu'), strict=True)
        models.append(model.eval())

    return models, artifacts


ligand_graph = lru_cache(maxsize=4096)(smiles2graph)


@torch.no_grad()
def predict(pairs, graphs, models, device):
    mols = {s: ligand_graph(s) for s in pairs.Ligand.unique()}
    proteins = {s: graphs[s] for s in pairs.Protein.unique()}
    dataset = ProteinMoleculeDataset(pairs.reset_index(drop=True), mols, proteins)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=0,
                        follow_batch=['mol_x', 'clique_x', 'prot_node_aa'])
    predictions = []
    for data in loader:
        data = data.to(device)
        kwargs = dict(mol_x=data.mol_x, mol_x_feat=data.mol_x_feat, bond_x=data.mol_edge_attr,
                      atom_edge_index=data.mol_edge_index, clique_x=data.clique_x,
                      clique_edge_index=data.clique_edge_index, atom2clique_index=data.atom2clique_index,
                      residue_x=data.prot_node_aa, residue_evo_x=data.prot_node_evo,
                      residue_edge_index=data.prot_edge_index, residue_edge_weight=data.prot_edge_weight,
                      mol_batch=data.mol_x_batch, prot_batch=data.prot_node_aa_batch, clique_batch=data.clique_x_batch)
        outputs = [model(**kwargs)[1] for model in models]
        if any(tuple(y.shape) != (data.num_graphs, 1) for y in outputs):
            raise ValueError('Unexpected classification head shape')
        predictions.append(torch.cat(outputs, dim=1).sigmoid().cpu().numpy())
    scores = np.concatenate(predictions)
    check_scores(scores, len(pairs))
    return scores


def check_scores(scores, rows):
    if scores.shape != (rows, len(FOLDS)) or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError('Invalid KIBA scores')


def evaluate(name, info, mapping, graphs, models, protocol, device):
    folder = OUT / 'predictions' / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = Path(info['path'])
        if sha256_file(source) != info['sha256']:
            raise ValueError((name, 'input digest mismatch'))
        protocol = dict(protocol, input_sha256=info['sha256'], dataset=name)
        protocol_path = folder / 'protocol.json'
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError((name, 'results directory has a different inference protocol'))
        write_json(protocol_path, protocol)
        chunks = folder / 'chunks'
        chunks.mkdir(exist_ok=True)
        all_scores, count = [], 0
        cols = ['SMILES', 'uniprot_id', 'KIBA']
        start = time.monotonic()
        for frame in pd.read_csv(source, usecols=cols, chunksize=CHUNK):
            checkpoint = chunks / f'{count:08d}.npy'
            if checkpoint.exists():
                scores = np.load(checkpoint, allow_pickle=False)
                check_scores(scores, len(frame))
            else:
                pairs = pd.DataFrame({'Ligand': frame.SMILES, 'Protein': frame.uniprot_id.map(mapping)})
                if pairs.isna().any().any():
                    raise ValueError((name, 'unmapped input'))
                scores = predict(pairs, graphs, models, device)
                with checkpoint.with_suffix('.tmp').open('wb') as handle:
                    np.save(handle, scores, allow_pickle=False)
                os.replace(checkpoint.with_suffix('.tmp'), checkpoint)
            all_scores.append(scores)
            count += len(frame)
            print(f'{name} {count}/{info["rows"]} rows, {time.monotonic()-start:.1f}s', flush=True)
        if count != info['rows']:
            raise ValueError((name, 'row count mismatch'))
        frame = pd.read_csv(source, usecols=['uniprot_id', 'KIBA'])
        frame.insert(0, 'source_row_0based', np.arange(count))
        frame['label'] = (frame.KIBA <= 3).astype('int8')
        if frame.label.sum() != info['active'] or frame.uniprot_id.nunique() != info['targets']:
            raise ValueError((name, 'label or group mismatch'))
        scores = np.concatenate(all_scores)
        for fold in FOLDS:
            frame[f'prob_fold_{fold}'] = scores[:, fold-1]
        tmp = folder / 'predictions.tmp'
        frame.to_csv(tmp, index=False, compression={'method': 'gzip', 'compresslevel': 1},
                     float_format='%.17g')
        os.replace(tmp, folder / 'predictions.csv.gz')
        summarize(frame, folder)
        write_json(folder / 'completed.json', dict(rows=count, folds=len(FOLDS),
                   source_sha256=info['sha256'], predictions_sha256=sha256_file(folder / 'predictions.csv.gz')))
        print(name, 'complete', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='*')
    args = parser.parse_args()
    manifest = json.loads((OUT / 'manifest.json').read_text())
    names = args.datasets or list(manifest['datasets'])
    if set(names) - manifest['datasets'].keys():
        parser.error('Unknown dataset')
    device = 'cuda:0'
    torch.manual_seed(1)
    mapping_path = OUT / 'domain_mapping.csv'
    if sha256_file(mapping_path) != manifest['domain_mapping_sha256']:
        raise ValueError('Domain mapping digest mismatch')
    mapping = pd.read_csv(mapping_path).set_index('reference_UniProt_ID', verify_integrity=True)[COLUMN]
    graphs = {}
    for path, key in [(HERE / 'artifacts/protein.pt', 'training_graph_sha256'), (OUT / 'extra_protein.pt', 'extra_graph_sha256')]:
        if sha256_file(path) != manifest[key]:
            raise ValueError(('Incorrect graph cache', str(path)))
        graphs.update(torch.load(path, map_location='cpu'))
    models, hashes = load_models(device)
    protocol = dict(band=BAND, batch_size=BATCH, chunk_size=CHUNK,
                    model_sha256={str(k): v for k, v in hashes.items()},
                    torch=str(torch.__version__), torch_geometric=torch_geometric.__version__,
                    numpy=np.__version__, rdkit=rdBase.rdkitVersion, gpu=torch.cuda.get_device_name(),
                    domain_sha256=manifest['domain_mapping_sha256'], runner_sha256=sha256_file(Path(__file__)),
                    training_graph_sha256=manifest['training_graph_sha256'], extra_graph_sha256=manifest['extra_graph_sha256'])
    for name in names:
        evaluate(name, manifest['datasets'][name], mapping, graphs, models, protocol, device)


if __name__ == '__main__':
    main()
