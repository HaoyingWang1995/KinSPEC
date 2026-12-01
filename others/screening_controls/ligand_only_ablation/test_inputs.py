"""Stream and audit the row-aligned KIBA LUDe test sets used for R1.1.

Run as a script to create small row maps, target/source counts and alignment
evidence. Original test tables, paired embeddings and reference files are read-only.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import zip_longest

import numpy as np
import pandas as pd

from common import DATA, HOME_DIR, output_gzip, save_json

PROJECT = HOME_DIR / 'KinSPEC_final'
REPO = HOME_DIR / 'kinspec_benchmark/repos/KinSPEC'
DATASET = PROJECT / 'dataset'
MOL = PROJECT / 'feature_embedding/mol'
PROTEIN = PROJECT / 'feature_embedding/Kinase_test_MCA'
MCA_TABLE = PROTEIN / 'MCA_klifs_482_200D_features.csv'
KLIFS_TABLE = PROTEIN / 'human_482_typical_kinase_1955bit.csv'
WEIGHTS = MOL / 'LSAE_chembl_1900k_full_dataset_v4_model.pt'
INDICES = MOL / 'LSAE_chembl_1900k_full_dataset_v4_topk_of1024d_top99.pt'
DATA_FILES = {
    'seen': ('KIBA_seen_LUDe_augment_sim08', 'KIBA_seen_LUDe_augment_sim08'),
    'unseen': ('KIBA_unseen_active_filter_LUDe_augment_sim08',
               'KIBA_unseen_active_filter_LUDe_augmented_sim08'),
}
SOURCE_NAMES = ['KIBA_active', 'KIBA_inactive', 'LUDe_decoy']
ROW_KEYS = ['SMILES', 'uniprot_id']
MEASURED_COLUMNS = ROW_KEYS + ['KIBA', 'chembl_id']


def paths(cohort):
    raw, emb = DATA_FILES[cohort]
    return {
        'pairs': DATASET / (raw + '.csv'),
        'lsae': DATASET / (emb + '_LSAE_latent_top95_features_v4.csv'),
        'measured': DATASET / (
            'KIBA_SPECTRA_VSDS_10_50_from_merged_remove_overlap_data_t0.80_'
            f'cleavage_spectra_{cohort}_target.csv'),
        'generator': MOL / f'LSAE_mol_load_model_KIBA_{cohort}_LUDe_aug_v4.ipynb',
        'evaluation': (REPO / 'model_training/load_KinSPEC_MCA_KIBA_seen_LUDe_augment_v4.ipynb'
                       if cohort == 'seen' else PROJECT /
                       'model_training/load_KinSPEC_MCA_KIBA_unseen_LUDe_augment_high_topology_v4.ipynb'),
        'klifs': KLIFS_TABLE, 'mca': MCA_TABLE, 'encoder': WEIGHTS, 'selected_dimensions': INDICES,
    }


def embedding_ids(X):
    """Exact little-endian float32 vector identity, independent of target/row."""
    values = np.ascontiguousarray(X, dtype='<f4')
    return np.fromiter((hashlib.blake2b(row, digest_size=16).hexdigest()
                        for row in values), dtype='U32', count=len(values))


def _load_protein():
    keys = pd.read_csv(KLIFS_TABLE, usecols=['KLIFS']).KLIFS.str.strip()
    vectors = pd.read_csv(MCA_TABLE).to_numpy()
    if vectors.shape != (len(keys), 200) or keys.isna().any() or not np.isfinite(vectors).all():
        raise ValueError('Incomplete KLIFS/MCA reference')
    for _, dup in keys[keys.duplicated(keep=False)].groupby(keys):
        if not np.all(vectors[dup.index] == vectors[dup.index[0]]):
            raise ValueError('Ambiguous repeated KLIFS sequence')
    # The evaluation notebook zips keys and coordinates into a dict (last match).
    return dict(zip(keys, range(len(keys)))), vectors.astype('float32')


def _generation_count(files):
    notebook = json.loads(files['generator'].read_text())
    source = '\n'.join(''.join(cell['source']) for cell in notebook['cells'])
    if str(files['pairs']) not in source or str(files['lsae']) not in source:
        raise ValueError('Test paths differ from generation notebook')
    output = '\n'.join(''.join(out.get('text', [])) for cell in notebook['cells']
                        for out in cell.get('outputs', []))
    match = re.search(r'\[save\] ([\d,]+) embeddings -> ' + re.escape(str(files['lsae'])), output)
    if match is None:
        raise ValueError('No executed output confirming the embedding row count')
    return int(match.group(1).replace(',', ''))


def iter_test_batches(cohort, chunk_size=16384):
    """Yield (metadata, 417 ligand features, 200 protein features), in original order."""
    files = paths(cohort)
    expected = _generation_count(files)
    protein_rows, protein = _load_protein()
    reference = pd.read_csv(files['measured'], usecols=MEASURED_COLUMNS)
    ref_keys = pd.MultiIndex.from_frame(reference[ROW_KEYS])
    if not ref_keys.is_unique or reference.isna().any().any():
        raise ValueError('Unaugmented measured reference has missing data or duplicate pairs')
    cols = ROW_KEYS + ['KIBA', 'KLIFS']
    cols += ['chembl_id', '_in_spectra'] if cohort == 'seen' else ['label']
    dtype = {name: str for name in cols if name not in ['KIBA', 'label']}
    pairs = pd.read_csv(files['pairs'], usecols=cols, dtype=dtype, chunksize=chunk_size)
    lsae = pd.read_csv(files['lsae'], dtype='float32', chunksize=chunk_size)
    offset = 0
    with pairs, lsae:
        for raw, encoded in zip_longest(pairs, lsae):
            if raw is None or encoded is None or len(raw) != len(encoded):
                raise ValueError(f'{cohort}: row count mismatch at data row {offset}')
            if offset == 0 and list(encoded.columns) != [str(i) for i in range(417)]:
                raise ValueError('Unexpected ligand feature header')
            ligand = np.ascontiguousarray(encoded.to_numpy(), dtype='<f4')
            if not np.isfinite(ligand).all() or raw[ROW_KEYS + ['KLIFS', 'KIBA']].isna().any().any():
                raise ValueError(f'Missing or invalid test data around row {offset}')
            if not np.isfinite(raw.KIBA).all():
                raise ValueError(f'Non-finite KIBA score around row {offset}')
            ids = np.arange(offset, offset + len(raw), dtype=np.int64)
            measured_rows = ref_keys.get_indexer(pd.MultiIndex.from_frame(raw[ROW_KEYS]))
            measured = measured_rows >= 0
            if not np.array_equal(measured_rows, np.where(ids < len(reference), ids, -1)):
                raise ValueError('Measured test pairs differ from the unaugmented input/order')
            matched = reference.iloc[measured_rows[measured]]
            if not np.array_equal(raw.loc[measured, 'KIBA'].to_numpy(), matched.KIBA.to_numpy()):
                raise ValueError('A measured KIBA value differs from the unaugmented table')
            if not raw.loc[~measured, 'KIBA'].eq(10.0).all():
                raise ValueError('An augmented-only test pair has an unexpected activity value')
            chembl = np.full(len(raw), None, dtype=object)
            chembl[measured] = matched.chembl_id.to_numpy()
            label = raw.KIBA.le(3).to_numpy(dtype=np.int8)
            if cohort == 'seen':
                if (not np.array_equal(raw.loc[measured, 'chembl_id'].to_numpy(), chembl[measured])
                        or raw.loc[~measured, ['chembl_id', '_in_spectra']].notna().any().any()
                        or not raw.loc[measured, '_in_spectra'].str.lower().eq('true').all()):
                    raise ValueError('Seen test metadata disagree with measured/augmented provenance')
            elif not np.array_equal(label, raw.label.to_numpy()):
                raise ValueError('Unseen label column disagrees with original KIBA threshold')
            mca = raw.KLIFS.str.strip().map(protein_rows)
            if mca.isna().any():
                raise ValueError('Missing test KLIFS mapping at ' + str(ids[mca.isna().to_numpy()][:10]))
            mca_rows = mca.to_numpy(dtype=np.int64)
            smiles = raw.SMILES.to_numpy()
            meta = pd.DataFrame({
                'row_id': ids, 'molecule_id': np.where(measured, chembl, smiles),
                'SMILES': smiles, 'chembl_id': chembl, 'kinase_id': raw.uniprot_id.to_numpy(),
                'y_true': label, 'source': np.select([label == 1, measured], SOURCE_NAMES[:2],
                                                      default='LUDe_decoy'),
                'embedding_id': embedding_ids(ligand), 'mca_row_id': mca_rows,
                'measured_reference_row_id': measured_rows,
            })
            offset += len(raw)
            yield meta, ligand, protein[mca_rows]
    if offset != expected or offset < len(reference):
        raise ValueError(f'Observed {offset:,} rows vs generator output {expected:,}')


def verify_encoder(smiles, embedded):
    """Independently reconstruct selected saved vectors using the archived v4 encoder."""
    import torch
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    model = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    idx = torch.load(INDICES, map_location='cpu', weights_only=True).long()[:417]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    bits = np.zeros((len(smiles), 4096), dtype=np.float32)
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            raise ValueError(f'Invalid SMILES in audit: {text}')
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), bits[i])
    with torch.inference_mode():
        predicted = torch.nn.functional.linear(torch.from_numpy(bits), model['encoder.weight'][idx],
                                               model['encoder.bias'][idx]).numpy()
    error = np.abs(predicted - embedded)
    # Float32 CPU/GPU reductions may associate sums differently.
    if not np.allclose(predicted, embedded, rtol=1e-4, atol=2e-5):
        raise ValueError(f'Independent v4 encoder check failed, max absolute error {error.max()}')
    return float(error.max())


def _sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit(cohort, chunk_size):
    files = paths(cohort)
    n = _generation_count(files)
    n_meas = len(pd.read_csv(files['measured'], usecols=['uniprot_id']))
    check_rows = np.unique(np.concatenate([np.linspace(0, n-1, 128, dtype=int),
                                           [n_meas-1, n_meas, 1023, 1024, 4999, 5000]]))
    samples, smiles = [], []
    counts = Counter()
    mapping = DATA / f'kiba_{cohort}_row_map.csv.gz'
    tmp_map = mapping.with_suffix('.gz.partial')
    with output_gzip(tmp_map) as out:
        for meta, X, _ in iter_test_batches(cohort, chunk_size):
            start = int(meta.row_id.iloc[0])
            take = check_rows[(check_rows >= start) & (check_rows < start + len(meta))] - start
            samples.extend(X[take])
            smiles.extend(meta.SMILES.iloc[take])
            counts.update(meta.groupby(['kinase_id', 'source', 'y_true']).size().to_dict())
            trace = meta[['row_id', 'mca_row_id', 'measured_reference_row_id', 'embedding_id']].copy()
            trace.insert(1, 'lsae_row_id', trace.row_id)
            trace.to_csv(out, header=start == 0, index=False)
    max_error = verify_encoder(smiles, np.asarray(samples))
    tmp_map.replace(mapping)
    rows = [dict(kinase_id=k, source=s, y_true=int(y), count=int(c))
            for (k,s,y),c in sorted(counts.items())]
    pd.DataFrame(rows).to_csv(DATA / f'kiba_{cohort}_target_source_counts.csv', index=False)
    evidence = {
        'cohort': cohort, 'rows': n, 'targets': len({r['kinase_id'] for r in rows}),
        'paths': {name: str(path) for name, path in files.items()},
        'sha256': {name: _sha256(path) for name, path in files.items()},
        'lsae_row_order': ('Executed generator reads chunks of SMILES in source order, computes '
                           'one Morgan vector per item, slices consecutive batches, and appends '
                           'one embedding per source row. Cells 1 and 3 identify both paths.'),
        'index_convention': 'Zero-based data rows; excludes each CSV header; -1 means no measured reference row.',
        'encoder_audit_rows': check_rows.tolist(), 'encoder_audit_max_abs_error': max_error,
        'measured_provenance': ('All unaugmented reference (SMILES, UniProt) pairs matched one-to-one '
                                'in original order and KIBA value. Remaining pairs in the LUDe-augmented '
                                'file have no measured counterpart and all have KIBA=10.'),
        'small_molecule_identifier': ('Original measured ChEMBL ID (joined from the verified reference for '
                                      'unseen); original SMILES for LUDe. Exact SMILES retained for all.'),
        'protein_mapping': ('Stripped KLIFS sequence selects last matching row of ordered 482-row MCA '
                            'reference, as in evaluation notebook. Duplicate sequences have identical vectors.'),
        'label': '1 iff KIBA <= 3; unseen raw label verified independently',
        'group': 'uniprot_id', 'counts': {s: sum(r['count'] for r in rows if r['source']==s)
                                         for s in SOURCE_NAMES},
        'embedding_id': '128-bit BLAKE2b of 417 contiguous little-endian float32 values',
    }
    save_json(DATA / f'kiba_{cohort}_provenance.json', evidence)
    print(f"{cohort}: {n} rows, {evidence['targets']} targets, {evidence['counts']}, "
          f"{len(smiles)} independent encoder checks, max absolute error {max_error:.3g}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=DATA_FILES, action='append')
    parser.add_argument('--chunk-size', type=int, default=16384)
    args = parser.parse_args()
    for name in args.cohort or DATA_FILES:
        audit(name, args.chunk_size)
