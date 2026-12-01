"""Audit the supplied KinSPEC folds and read their original v4 features.

Run this module once before training. All row IDs are zero-based data rows,
excluding headers. No split is generated, and repeated molecules remain pairs.
"""
from functools import lru_cache
import hashlib
import json

import numpy as np
import pandas as pd

from common import DATA, HOME_DIR, ROOT as OUTPUT

KINSPEC = HOME_DIR / 'KinSPEC_final'
SPECTRA = (HOME_DIR / 'dataset/SPECTRA_data/SPECTRA_dataset' /
           'data_split_from_merged_true_fold/band_0.10_0.50')
BAND = KINSPEC / 'dataset/spectrum_data/band_0.10_0.50'
EMBEDDING = BAND / 'train_LSAE_latent_top95_features_v4.csv'
MCA_DIR = KINSPEC / 'feature_embedding/Kinase_test_MCA'
MCA_PATH = MCA_DIR / 'MCA_klifs_482_200D_features.csv'
KLIFS_PATH = MCA_DIR / 'human_482_typical_kinase_1955bit.csv'
ENCODER = KINSPEC / 'feature_embedding/mol/LSAE_chembl_1900k_full_dataset_v4_model.pt'
INDICES = KINSPEC / 'feature_embedding/mol/LSAE_chembl_1900k_full_dataset_v4_topk_of1024d_top99.pt'
PREVIOUS_FOLDS = (HOME_DIR / 'KinSPEC_review/pure_PSM_workflows/validation' /
                  'mca_repeat_20261010/fold_indices.npz')
REFERENCE_NOTEBOOK = KINSPEC / 'model_training/KinSPEC_similarity_band_training_MCA_v4.ipynb'
EXP1 = 'exp1_no_decoys'
EXP2 = 'exp2_ligand_only'
EXP3 = 'exp3_ligand_only_no_decoys'
EXPERIMENTS = (EXP1, EXP2, EXP3)
SOURCES = ('DUDE', 'DUDZ', 'Davis', 'PKIS')
PAIR = ['molecule_id', 'kinase_id', 'label', 'source']
COMPRESS = {'method': 'gzip', 'compresslevel': 2, 'mtime': 0}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def split_path(fold, partition):
    return SPECTRA / f'train_valid_split/train_valid_{fold}/{partition}.csv'


def mapping_file(fold, partition):
    return DATA / 'split_rows' / f'fold_{fold}' / f'{partition}.csv.gz'


@lru_cache(maxsize=1)
def ligand_features():
    frame = pd.read_csv(EMBEDDING, dtype=np.float32)
    require(frame.columns.tolist() == [str(i) for i in range(417)], 'Unexpected latent IDs')
    x = frame.to_numpy(copy=False)
    require(np.isfinite(x).all(), 'Nonfinite training ligand features')
    return x


@lru_cache(maxsize=1)
def kinase_features():
    frame = pd.read_csv(MCA_PATH)
    require(frame.columns.tolist() == [f'mca_{i}' for i in range(1, 201)], 'Unexpected MCA coordinates')
    x = frame.to_numpy(dtype=np.float32)
    require(x.shape == (482, 200) and np.isfinite(x).all(), 'Invalid MCA table')
    return x


@lru_cache(maxsize=1)
def band_metadata():
    return pd.read_csv(DATA / 'training_pair_feature_map.csv.gz', keep_default_na=False)


def load_train_inputs(fold, partition, experiment):
    """Return pair metadata and float32 feature matrix in the supplied split-file order."""
    require(experiment in EXPERIMENTS, f'Unknown experiment {experiment}')
    require(fold in range(1, 6) and partition in ('train', 'valid'), 'Invalid fold/partition')
    rows = pd.read_csv(mapping_file(fold, partition))
    if experiment in (EXP1, EXP3):
        rows = rows.loc[rows.keep_no_decoys == 1]
    ids = rows.band_row_id.to_numpy()
    meta = band_metadata().iloc[ids].reset_index(drop=True)
    require(np.array_equal(meta.band_row_id, ids), 'Metadata row mapping mismatch')
    meta.insert(0, 'row_id', rows.row_id.to_numpy())
    x = ligand_features()[ids]
    if experiment == EXP1:
        x = np.column_stack((x, kinase_features()[meta.protein_row_id.to_numpy()]))
    return meta, np.ascontiguousarray(x)


def verified_ligand_order(fingerprints, saved):
    """Verify every row against both generator input and the original linear encoder."""
    import torch
    from scipy.sparse import csr_matrix

    state = torch.load(ENCODER, map_location='cpu', weights_only=True)
    keep = torch.load(INDICES, map_location='cpu', weights_only=True).long()[:417].numpy()
    weight = np.ascontiguousarray(state['encoder.weight'].numpy()[keep].T)
    bias = state['encoder.bias'].numpy()[keep]
    require(saved.shape == (len(fingerprints), len(keep)), 'Latent CSV shape mismatch')
    error = 0.0
    with (BAND / 'train_morgan_one_hot.csv').open('rb') as onehot:
        for start in range(0, len(fingerprints), 1024):
            chunk = fingerprints.iloc[start:start + 1024].tolist()
            for i, fingerprint in enumerate(chunk):
                line = onehot.readline().rstrip(b'\r\n')
                require(line.replace(b',', b'') == fingerprint.encode('ascii') and
                        len(line) == 8191, f'One-hot bit order mismatch at {start + i}')
            raw = np.frombuffer(''.join(chunk).encode('ascii'), dtype=np.uint8).reshape(-1, 4096)
            require(((raw == 48) | (raw == 49)).all(), 'Nonbinary Morgan fingerprint')
            encoded = csr_matrix(raw - 48, dtype=np.float32) @ weight + bias
            error = max(error, float(np.abs(encoded - saved[start:start + len(chunk)]).max()))
        require(not onehot.readline(), 'Extra rows in encoding input')
    require(error < 5e-6, f'Embedding order/encoding mismatch: max abs error {error}')
    return error, keep


def load_source_band():
    raw = pd.read_csv(BAND / 'train.csv', dtype={'Morgan':str})
    named = pd.read_csv(SPECTRA / 'train.csv', dtype={'Morgan':str, 'SMILES':str})
    # Both files are the complete original band. Only the SPECTRA copy carries a SMILES column.
    require(raw.equals(named[raw.columns]), 'The two parent bands differ in a field or in row order')
    require(len(named) == 100000 and not named.isna().any().any(), 'Invalid training band')
    require(set(named.source) == set(SOURCES), f'Unexpected sources: {set(named.source)}')
    require(set(named.unified_bio_label) == {0, 1}, 'Unexpected labels')
    del raw
    named = named.rename(columns={'SMILES':'molecule_id', 'KLIFS':'kinase_id', 'unified_bio_label':'label'})
    require(not named.duplicated(PAIR).any(), 'Ambiguous SMILES pair key')
    require(not named.duplicated(['Morgan', 'kinase_id', 'label', 'source']).any(), 'Ambiguous fingerprint pair key')
    return named


def map_proteins(band):
    ref = pd.read_csv(KLIFS_PATH, usecols=['kinase_name','UniProt_ID','KLIFS'])
    ref['protein_row_id'] = np.arange(len(ref))
    protein = kinase_features()
    require(len(ref) == len(protein), 'Mismatch in MCA reference length')
    ref['kinase_id'] = ref.KLIFS.str.strip()
    for _, values in ref.groupby('kinase_id').protein_row_id:
        ids = values.to_numpy()
        require(np.all(protein[ids] == protein[ids[0]]), 'Duplicate KLIFS has conflicting MCA vectors')
    # The training notebook uses dict(zip(KLIFS, features)), selecting the last alias.
    ref['selected_by_original_map'] = ~ref.kinase_id.duplicated(keep='last')
    ref.to_csv(DATA / 'training_klifs_mca_map.csv', index=False)
    by_key = ref.loc[ref.selected_by_original_map].set_index('kinase_id')
    index = by_key.index.get_indexer(band.kinase_id.str.strip())
    require((index >= 0).all(), 'Unmapped training KLIFS')
    cols = ['protein_row_id','kinase_name','UniProt_ID']
    return by_key.iloc[index][cols].reset_index(drop=True)


def write_split_maps(band):
    key_index = pd.MultiIndex.from_frame(band[PAIR])
    counts, audits, conflicts = [], [], []
    validation_ids = []
    with np.load(PREVIOUS_FOLDS) as prior:
        for fold in range(1, 6):
            all_ids = []
            for partition in ('train', 'valid'):
                path = split_path(fold, partition)
                raw = pd.read_csv(path, usecols=['Ligand','Morgan','KLIFS','source','classification_label'],
                                  dtype={'Morgan':str, 'Ligand':str})
                raw = raw.rename(columns={'Ligand':'molecule_id', 'KLIFS':'kinase_id', 'classification_label':'label'})
                require(not raw.isna().any().any(), f'Missing split metadata in {path}')
                ids = key_index.get_indexer(pd.MultiIndex.from_frame(raw[PAIR]))
                require((ids >= 0).all() and len(np.unique(ids)) == len(ids), f'Ambiguous/unmapped pair in {path}')
                require(np.array_equal(raw.Morgan, band.Morgan.to_numpy()[ids]), f'Fingerprint mismatch in {path}')
                original_data_rows = np.arange(len(raw))
                keep = ~(raw.source.isin(['DUDE','DUDZ']) & raw.label.eq(0))
                rows = pd.DataFrame({'row_id':original_data_rows, 'band_row_id':ids, 'keep_no_decoys':keep.astype('int8')})
                out = mapping_file(fold, partition)
                out.parent.mkdir(parents=True, exist_ok=True)
                rows.to_csv(out, index=False, compression=COMPRESS)
                previous = prior[f'{partition}_{fold}']
                audits.append(dict(fold=fold, partition=partition, path=str(path), original_rows=len(raw),
                                   retained_no_decoys=int(keep.sum()), distinct_band_rows=len(np.unique(ids)),
                                   historical_fold_membership_equal=np.array_equal(np.sort(ids), np.sort(previous)),
                                   historical_fold_order_equal=np.array_equal(ids, previous),
                                   missing_feature_rows=0))
                for subset, df in [('original',raw), ('no_decoys',raw.loc[keep])]:
                    cross = df.groupby(['source','label']).size()
                    for source in SOURCES:
                        counts.append(dict(fold=fold, partition=partition, subset=subset, source=source,
                                           negative=int(cross.get((source,0),0)), positive=int(cross.get((source,1),0))))
                    grouped = df.groupby('molecule_id').agg(labels=('label','nunique'), kinases=('kinase_id','nunique'), rows=('label','size'))
                    both = grouped.loc[(grouped.labels > 1) & (grouped.kinases > 1)]
                    conflicts.append(dict(fold=fold, partition=partition, subset=subset,
                                          pair_rows=len(df), distinct_ligands=len(grouped),
                                          ligands_with_both_labels_and_multiple_KLIFS=len(both),
                                          retained_pair_rows_for_these_ligands=int(both.rows.sum())))
                all_ids.extend(ids)
                if partition == 'valid':
                    validation_ids.extend(ids)
                print(f'fold {fold} {partition} {len(raw)} rows, {keep.sum()} retained without decoys, '
                      f'historical row order match = {np.array_equal(ids, previous)}', flush=True)
            require(np.array_equal(np.sort(all_ids), np.arange(len(band))), f'Fold {fold} does not partition source band')
    require(np.array_equal(np.sort(validation_ids), np.arange(len(band))), 'Invalid fold holdouts (missing or repeated rows)')
    pd.DataFrame(counts).to_csv(DATA / 'source_label_counts.csv', index=False)
    pd.DataFrame(conflicts).to_csv(DATA / 'cross_kinase_label_counts.csv', index=False)
    pd.DataFrame(audits).to_csv(DATA / 'training_split_audit.csv', index=False)


def save_source_provenance(band):
    """Count each parent-band pair once and fingerprint all read-only inputs."""
    counts = band.groupby(['source', 'label']).size().unstack(fill_value=0)
    counts = counts.rename(columns={0: 'negative', 1: 'positive'})
    counts['total'] = counts.negative + counts.positive
    counts.to_csv(DATA / 'training_source_band_counts.csv')
    files = {
        'band_feature_rows': BAND / 'train.csv', 'band_smiles_rows': SPECTRA / 'train.csv',
        'ligand_embedding': EMBEDDING, 'morgan_one_hot': BAND / 'train_morgan_one_hot.csv',
        'encoder_model': ENCODER, 'encoder_latent_indices': INDICES,
        'reference_klifs_rows': KLIFS_PATH, 'reference_mca_values': MCA_PATH,
        'historical_fold_rows': PREVIOUS_FOLDS, 'training_notebook': REFERENCE_NOTEBOOK,
        'source_labels_notebook': KINSPEC / 'data_split/construct_training_pool_dataset_with_smiles.ipynb',
        'morgan_preparation_notebook': KINSPEC / 'dataset/spectrum_data/Load_morgan_parse_and_sae_training_pool.ipynb',
        'embedding_notebook': KINSPEC / 'feature_embedding/mol/LSAE_mol_load_model_spectrum_v4.ipynb',
    }
    for fold in range(1, 6):
        for partition in ('train', 'valid'):
            files[f'fold_{fold}_{partition}'] = split_path(fold, partition)
    records = []
    for role, path in files.items():
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 << 20), b''):
                digest.update(chunk)
        records.append(dict(role=role, path=str(path), size_bytes=path.stat().st_size, sha256=digest.hexdigest()))
    pd.DataFrame(records).to_csv(DATA / 'training_input_checksums.csv', index=False)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    band = load_source_band()
    save_source_provenance(band)
    write_split_maps(band)
    print('Checking every stored latent vector against source fingerprint and encoder', flush=True)
    error, selected = verified_ligand_order(band.Morgan, ligand_features())
    # Ensure that even duplicate fingerprints have exactly equal stored embeddings.
    fingerprint_groups = band.groupby('Morgan', sort=False).ngroup().to_numpy()
    _, first = np.unique(fingerprint_groups, return_index=True)
    saved = ligand_features()
    for start in range(0, len(band), 4000):
        groups = fingerprint_groups[start:start + 4000]
        require(np.array_equal(saved[start:start + len(groups)], saved[first[groups]]), 'Identical Morgan fingerprints have different embeddings')
    metadata = band[PAIR].copy()
    metadata.insert(0, 'band_row_id', np.arange(len(band)))
    metadata['morgan_sha256'] = band.Morgan.map(lambda v: hashlib.sha256(v.encode('ascii')).hexdigest())
    require(metadata.morgan_sha256.nunique() == band.Morgan.nunique(), 'Fingerprint digest collision')
    metadata = pd.concat([metadata, map_proteins(band)], axis=1)
    metadata.to_csv(DATA / 'training_pair_feature_map.csv.gz', index=False, compression=COMPRESS)
    pd.DataFrame({'matrix_column':np.arange(len(selected)), 'encoder_latent_id':selected}).to_csv(
        DATA / 'training_lsae_columns.csv', index=False)
    manifest = dict(
        official_band=str(BAND/'train.csv'), smiles_band=str(SPECTRA/'train.csv'),
        features=str(EMBEDDING), onehot_input=str(BAND/'train_morgan_one_hot.csv'),
        encoder=str(ENCODER), latent_ids=str(INDICES), kinase_rows=str(KLIFS_PATH), mca_values=str(MCA_PATH),
        prior_split_indices=str(PREVIOUS_FOLDS), training_notebook=str(REFERENCE_NOTEBOOK),
        band_preprocessing=str(KINSPEC/'dataset/spectrum_data/Load_morgan_parse_and_sae_training_pool.ipynb'),
        embedding_generator=str(KINSPEC/'feature_embedding/mol/LSAE_mol_load_model_spectrum_v4.ipynb'),
        pool_source_labels=str(KINSPEC/'data_split/construct_training_pool_dataset_with_smiles.ipynb'),
        row_index_base=0, data_rows=len(band), ligand_dimensions=len(selected), mca_dimensions=200,
        distinct_Morgan_fingerprints=int(band.Morgan.nunique()), distinct_SMILES=int(band.molecule_id.nunique()),
        distinct_kinase_KLIFS=int(band.kinase_id.nunique()), max_absolute_reencoding_error=error,
        row_alignment='All shared SPECTRA/official-band columns are equal in order. Each supplied split row matched a unique SMILES, KLIFS, original label and source in the parent band; full 4096-bit identity was verified for every matched row.',
        latent_checks='All 100000 one-hot input rows match original Morgan strings in sequence. All 100000 stored 417D features were independently compared with the original v4 linear encoder at the top 417 indices. Duplicate Morgan strings have bit-identical published embeddings.',
        filtering={EXP1:'keep_no_decoys == 1', EXP2:'all rows', EXP3:'keep_no_decoys == 1'},
        note='row_id refers to the supplied split CSV. band_row_id is both the original band CSV and the published latent row. protein_row_id indexes the 482-row MCA CSV. Row indices exclude headers. The protein key is KLIFS; the notebook selects the final occurrence of a shared KLIFS, whose MCA coordinates are identical. PKIS combines PKIS1 and PKIS2. Validation rows cover the source band exactly once.')
    (DATA/'training_input_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Verified original inputs: {len(band)} pairs, 417D ligand and 200D kinase. '
          f'Maximum absolute encoder error = {error:.8g}', flush=True)


if __name__ == '__main__':
    prepare()
