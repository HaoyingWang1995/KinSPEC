"""Calculate exact maximum Morgan Tanimoto against all positive pairs of the whole band.

The original native Morgan column takes priority for a molecular identity. Where
an identity has no native fingerprint, use the project RDKit generator. Query
labels are read only for the final, independent historical reproduction check.
"""
import hashlib
import importlib.util
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parent
REVIEW = Path(os.environ.get("KINSPEC_REVIEW_ROOT", Path.home() / "KinSPEC_review_2nd_round")).expanduser().resolve()
EXPERIMENT = REVIEW / 'R1_3b_tanimoto_baseline'
HOME_DIR = EXPERIMENT.parent.parent
OUT = ROOT / 'reproduced/nn'
DATA = HOME_DIR / 'KinSPEC_final/dataset'
BAND = HOME_DIR / 'dataset/SPECTRA_data/SPECTRA_dataset/data_split_from_merged_true_fold/band_0.10_0.50'
WHOLE_BAND = BAND / 'train.csv'
OFFICIAL = DATA / 'spectrum_data/band_0.10_0.50/train.csv'
SPLITS = {(fold, subset): BAND / f'train_valid_split/train_valid_{fold}/{subset}.csv'
          for fold in range(1, 6) for subset in ('train', 'valid')}
ORIGINAL_PREFIX = 'KIBA_SPECTRA_VSDS_10_50_from_merged_remove_overlap_data_t0.80_cleavage_spectra_'
TEST_PATHS = {
    'vsds_vd': DATA / 'VSDS_truedecoy_integrated_data.csv',
    'kiba_seen_original': DATA / (ORIGINAL_PREFIX + 'seen_target.csv'),
    'kiba_seen_lude': DATA / 'KIBA_seen_LUDe_augment_sim08.csv',
    'kiba_unseen_original': DATA / (ORIGINAL_PREFIX + 'unseen_target.csv'),
    'kiba_unseen_lude': DATA / 'KIBA_unseen_active_filter_LUDe_augment_sim08.csv',
}
FP_CACHE = EXPERIMENT.parent / 'data/kiba_seen_decoy_similarity'
NOTEBOOKS = [HOME_DIR / f'KinSPEC_final/feature_embedding/mol/LSAE_mol_load_model_KIBA_{cohort}_LUDe_aug_v4.ipynb'
             for cohort in ('seen', 'unseen')]
HISTORY = HOME_DIR / 'KinSPEC_review/Tanimoto_train_test'
HISTORICAL_CODE = ROOT / 'compute_tanimoto_metrics.py'
HISTORICAL_SUMMARY = HISTORY / 'metrics_summary.csv'
HISTORICAL_RANKED = HISTORY / 'band_0.10_0.50_test_ranked_by_max_tanimoto.csv'
COMPRESS = {'method': 'gzip', 'compresslevel': 1, 'mtime': 0}
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def encode(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f'Unparseable or empty molecule: {smiles!r}')
    return (Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
            DataStructs.BitVectToBinaryText(GEN.GetFingerprint(mol)))


def read_query_sources():
    """Only structure fields. Retain per-file counts for auditing stored Morgan bits."""
    queries, stored, counts = {}, {}, []
    for condition, path in TEST_PATHS.items():
        has_fp = 'Morgan' in pd.read_csv(path, nrows=0).columns
        cols = ['SMILES', 'Morgan'] if has_fp else ['SMILES']
        file_counts = Counter()
        source_smiles = Counter()
        n_rows = 0
        for part in pd.read_csv(path, usecols=cols, dtype=str, chunksize=10000, keep_default_na=False):
            if part.SMILES.str.strip().eq('').any():
                raise ValueError(f'Missing SMILES in {path}')
            source_smiles.update(part.SMILES)
            n_rows += len(part)
            if has_fp:
                pairs = part.loc[part.Morgan.ne(''), ['SMILES', 'Morgan']].value_counts(sort=False)
                for (s, text), count in pairs.items():
                    file_counts[(s, text)] += int(count)
        queries[condition] = source_smiles
        stored[condition] = file_counts
        counts.append(dict(condition=condition, path=str(path), test_rows=n_rows,
                           unique_smiles=len(source_smiles), rows_with_stored_fp=sum(file_counts.values())))
        print(condition, counts[-1], flush=True)
    return queries, stored, counts


def training_actives():
    """Build the library only from the positive rows of the complete SPECTRA band."""
    band = pd.read_csv(WHOLE_BAND, dtype={'Morgan': str, 'SMILES': str})
    official = pd.read_csv(OFFICIAL, dtype={'Morgan': str})
    pd.testing.assert_frame_equal(band[official.columns], official, check_exact=True)
    if band.isna().any().any() or set(band.unified_bio_label.unique()) != {0, 1}:
        raise ValueError('Missing fields or unexpected band labels')
    split_summary = json.loads((BAND / 'split_summary.json').read_text())
    if split_summary['band_range'] != [0.1, 0.5] or len(band) != split_summary['total_records']:
        raise ValueError('Whole-band row count or range does not match the original summary')
    mask = band.unified_bio_label.eq(1)
    if mask.sum() != split_summary['active_count']:
        raise ValueError('Active count differs from the original band summary')
    # The historical file contains explicit bits but has no structural keys.
    # Use the row-verified companion solely to attach input molecular identities.
    active = official.loc[official.unified_bio_label.eq(1), ['KLIFS', 'source', 'Morgan']].copy()
    active['smiles'] = band.loc[active.index, 'SMILES']
    del official
    active['train_row_id'] = active.index

    # Check how this one external library relates to every original partition.
    # The split tables do not supply any fingerprints or members for scoring.
    key_cols = ['SMILES', 'KLIFS', 'source', 'unified_bio_label']
    key = pd.MultiIndex.from_frame(band[key_cols])
    if not key.is_unique:
        raise ValueError('Ambiguous band row identity')
    active_ids = active.train_row_id.to_numpy()
    any_train = np.zeros(len(band), dtype=np.int8)
    any_valid = np.zeros(len(band), dtype=np.int8)
    checks = []
    for fold in range(1, 6):
        members = []
        for partition, coverage in [('train', any_train), ('valid', any_valid)]:
            path = SPLITS[fold, partition]
            part = pd.read_csv(path, usecols=['Ligand','KLIFS','source','classification_label','Morgan'],
                               dtype={'Morgan': str, 'Ligand': str}).rename(
                                columns={'Ligand':'SMILES', 'classification_label':'unified_bio_label'})
            ids = key.get_indexer(pd.MultiIndex.from_frame(part[key_cols]))
            if (ids < 0).any() or len(np.unique(ids)) != len(ids):
                raise ValueError(f'Missing, repeated or inconsistent band rows in {path}')
            np.testing.assert_array_equal(part.Morgan.to_numpy(), band.Morgan.to_numpy()[ids])
            pos = ids[part.unified_bio_label.eq(1)]
            members.append(ids)
            coverage[ids] += 1
            checks.append(dict(fold=fold, partition=partition, path=str(path), rows=len(ids),
                               active_rows=len(pos), distinct_raw_active_smiles=band.SMILES.iloc[pos].nunique(),
                               all_pair_keys_and_morgan_match_band=True))
        np.testing.assert_array_equal(np.sort(np.concatenate(members)), np.arange(len(band)))
    np.testing.assert_array_equal(any_train, np.full(len(band), 4))
    np.testing.assert_array_equal(any_valid, np.ones(len(band), dtype=int))
    pd.DataFrame(checks).to_csv(OUT / 'split_membership_audit.csv', index=False)
    info = dict(official_band=str(OFFICIAL), official_rowwise_match=True, band_rows=len(band),
                each_train_valid_partition_exactly_covers_full_band=True,
                active_rows_present_in_train_union=int((any_train[active_ids]>0).sum()),
                active_rows_present_in_validation_union=int((any_valid[active_ids]>0).sum()),
                training_appearances_of_each_band_row=4, validation_appearances_of_each_band_row=1)
    return active, info


def reference_fingerprints(smiles):
    """Verify cached mapping bit-for-bit for every requested entry before reuse."""
    mapping = FP_CACHE / 'molecule_map.csv.gz'
    packed_path = FP_CACHE / 'fingerprints.npy'
    have_cache = mapping.exists() and packed_path.exists()
    by_smiles, packed = {}, None
    if have_cache:
        cache = pd.read_csv(mapping, usecols=['SMILES', 'canonical_smiles', 'fp_id'])
        if cache.SMILES.duplicated().any():
            raise ValueError('Duplicate keys in prior fingerprint cache')
        by_smiles = {s: (c, i) for s, c, i in cache.itertuples(index=False, name=None)}
        packed = np.load(packed_path, mmap_mode='r')
        if packed.shape[1] != 512 or packed.dtype != np.uint8:
            raise ValueError('Unexpected stored fingerprint array')
    canon, bits = {}, {}
    n_cache = 0
    with Pool(10) as pool:
        for s, (canonical, new_bits) in zip(smiles, pool.imap(encode, smiles, chunksize=128)):
            if s in by_smiles:
                old_canonical, idx = by_smiles[s]
                old_bits = packed[idx].tobytes()
                if canonical != old_canonical or new_bits != old_bits:
                    raise ValueError(f'Inconsistent mapping in reviewed cache: {s}')
                new_bits = old_bits
                n_cache += 1
            canon[s], bits[s] = canonical, new_bits
    return canon, bits, dict(cache_paths=[str(mapping), str(packed_path)] if have_cache else [],
                             unique_smiles_verified_and_reused=n_cache,
                             unique_smiles_generated_without_cache=len(smiles)-n_cache)


def select_native(stored, names, structures, generated, queries):
    """Resolve one Morgan per canonical molecule using all available native vectors.

    Both source representations and generated vectors are checked. Multiple native
    vectors for one structure are reported and the run stops before scoring.
    """
    raw_native, native, generated_by_id = {}, {}, {}
    for smiles, canonical in structures.items():
        if generated_by_id.setdefault(canonical, generated[smiles]) != generated[smiles]:
            raise ValueError(f'Inconsistent generated vectors for {canonical}')
    discrepancies, checks, seen_native = [], [], []
    for source, rows in stored.items():
        different = 0
        for (smiles, text), quantity in rows.items():
            v = np.frombuffer(text.encode('ascii'), dtype='u1')
            if len(v) != 4096 or not np.isin(v, [48, 49]).all():
                raise ValueError(f'Malformed native Morgan in {source}: {smiles}')
            bits = np.packbits(v-48, bitorder='little').tobytes()
            canonical = structures[smiles]
            raw_native.setdefault(smiles, set()).add(bits)
            native.setdefault(canonical, set()).add(bits)
            seen_native.append((source, smiles, canonical, quantity, bits))
            if bits != generated[smiles]:
                diff = np.frombuffer(bits, 'u1') ^ np.frombuffer(generated[smiles], 'u1')
                different += quantity
                discrepancies.append(dict(input=source, smiles=smiles, canonical_smiles=canonical,
                                n_rows=quantity, n_different_bits=int(np.unpackbits(diff).sum()),
                                selected_fingerprint='native'))
        checks.append(dict(input=source, path=names[source], n_stored_rows=sum(rows.values()),
                           n_matching=sum(rows.values())-different, n_differing=different))
    ambiguous_raw = {s for s, vectors in raw_native.items() if len(vectors)>1}
    ambiguous_canonical = {s for s, vectors in native.items() if len(vectors)>1}
    conflicts = [dict(source=source, smiles=s, canonical_smiles=c, n_rows=n,
                      bit_sha256=hashlib.sha256(bits).hexdigest(), raw_smiles_has_conflict=s in ambiguous_raw)
                 for source, s, c, n, bits in seen_native if c in ambiguous_canonical]
    fields = ['source','smiles','canonical_smiles','n_rows','bit_sha256','raw_smiles_has_conflict']
    pd.DataFrame(conflicts, columns=fields).to_csv(OUT/'native_fingerprint_conflicts.csv', index=False)
    print('Native fingerprint conflicts, across all sources: raw SMILES', len(ambiguous_raw),
          'canonical structures', len(ambiguous_canonical), flush=True)
    if conflicts:
        raise ValueError('Conflicting native Morgan vectors; consult native_fingerprint_conflicts.csv')
    selected = {s: next(iter(native[c])) if c in native else generated[s] for s,c in structures.items()}
    pd.DataFrame(discrepancies, columns=['input','smiles','canonical_smiles','n_rows','n_different_bits',
                 'selected_fingerprint']).to_csv(OUT/'stored_fingerprint_discrepancies.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT/'stored_fingerprint_checks.csv', index=False)
    by_source = []
    for source, occurrence in queries.items():
        physical_native_rows = sum(stored[source].values())
        with_native = [s for s in occurrence if structures[s] in native]
        native_rows = sum(occurrence[s] for s in with_native)
        fallback_rows = sum(occurrence.values())-native_rows
        by_source.append(dict(condition=source, candidate_rows=sum(occurrence.values()),
                distinct_raw_smiles=len(occurrence), raw_smiles_using_native=len(with_native),
                raw_smiles_using_smiles_generation=len(occurrence)-len(with_native),
                rows_with_native_in_file=physical_native_rows,
                rows_reusing_native_for_same_structure=native_rows-physical_native_rows,
                rows_using_smiles_generation=fallback_rows))
    pd.DataFrame(by_source).to_csv(OUT/'fingerprint_sources_by_condition.csv', index=False)
    return selected, dict(native_raw_smiles=len(raw_native), native_canonical_structures=len(native),
                    n_raw_smiles_with_multiple_native_vectors=len(ambiguous_raw),
                    n_canonical_structures_with_multiple_native_vectors=len(ambiguous_canonical))


def reproduce_vsds(table):
    """Compare every new native score, its rank, and the pooled metrics to the old files."""
    from sklearn.metrics import roc_auc_score
    old_module = importlib.util.spec_from_file_location('legacy_tanimoto', HISTORICAL_CODE)
    legacy = importlib.util.module_from_spec(old_module)
    old_module.loader.exec_module(legacy)
    raw = pd.read_csv(TEST_PATHS['vsds_vd'], usecols=lambda name:name!='Morgan', keep_default_na=False)
    ranked = pd.read_csv(HISTORICAL_RANKED, keep_default_na=False, float_precision='round_trip')
    sorted_by_row = ranked.sort_values('source_row_index').reset_index(drop=True)
    np.testing.assert_array_equal(sorted_by_row.source_row_index, np.arange(len(raw)))
    pd.testing.assert_frame_equal(sorted_by_row[raw.columns], raw, check_exact=True)
    scores = table.set_index('smiles', verify_integrity=True).NN_score.loc[raw.SMILES].to_numpy()
    archive = sorted_by_row.max_tanimoto_to_train_active.to_numpy()
    exported = np.fromiter((float(format(x, '.10g')) for x in scores), count=len(scores), dtype=float)
    order = np.argsort(-scores, kind='mergesort')
    labels = raw.molecule_label.to_numpy(dtype=int)
    np.testing.assert_array_equal(exported, archive)
    np.testing.assert_array_equal(order, ranked.source_row_index)
    np.testing.assert_array_equal(ranked['rank'], np.arange(1,len(raw)+1))
    summary = pd.read_csv(HISTORICAL_SUMMARY, float_precision='round_trip').set_index('band').loc['band_0.10_0.50']
    auc = float(roc_auc_score(labels, scores))
    ef, k, hits = legacy.enrichment_factor_at_fraction(labels[order], 0.01)
    for value, column in [(auc,'AUROC'),(ef,'EF1%'),(k,'EF1%_top_n'),(hits,'EF1%_active_in_top_n')]:
        if float(format(value,'.10g')) != summary[column]:
            raise ValueError(f'Historical VSDS metric differs: {column}')
    return dict(n_rows=len(raw), n_active=int(labels.sum()), top=k, hits=hits, EF1=ef, AUROC=auc,
                all_raw_identity_fields_equal=True, scores_matching_at_10_significant_digits=len(raw),
                raw_rows_in_identical_rank_order=len(raw), max_difference_to_rounded_archive=float(max(abs(archive-scores))),
                historical_training_source=summary.train_csv, historical_code=str(HISTORICAL_CODE),
                historical_summary=str(HISTORICAL_SUMMARY), historical_rows=str(HISTORICAL_RANKED))


def maxima(qpack, rpack):
    """All query fingerprints use the same single whole-band positive library."""
    import torch
    rvec = [DataStructs.CreateFromBinaryText(b.tobytes()) for b in rpack]
    best = np.empty(len(qpack), np.float64)
    if torch.cuda.is_available():
        def on_device(pack):
            unpacked = np.unpackbits(pack, axis=1, bitorder='little')
            padded = np.pad(unpacked, ((0, -len(pack) % 32), (0, 0)))
            return torch.as_tensor(padded, device='cuda', dtype=torch.int8)

        refs = on_device(rpack)
        r_count = refs.sum(1, dtype=torch.int32)[:len(rpack)]
        backend = f'{torch.cuda.get_device_name()}; torch {torch.__version__}; int8 dot to int32'
        for start in range(0, len(qpack), 1024):
            q = qpack[start:start+1024]
            inputs = on_device(q)
            intersections = torch._int_mm(inputs, refs.T)[:len(q), :len(rpack)]
            denominators = inputs.sum(1, dtype=torch.int32)[:len(q), None] + r_count - intersections
            sim = intersections.double() / denominators
            scores = sim.amax(1)
            best[start:start+len(q)] = scores.cpu().numpy()
    else:
        backend = 'RDKit exhaustive CPU BulkTanimotoSimilarity'
        for row, packed in enumerate(qpack):
            query = DataStructs.CreateFromBinaryText(packed.tobytes())
            sim = np.array(DataStructs.BulkTanimotoSimilarity(query, rvec))
            best[row] = sim.max()
    if not np.isfinite(best).all() or (best < 0).any() or (best > 1).any():
        raise ValueError('Invalid maximum similarity')
    return best, backend, rvec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    actives, band_audit = training_actives()
    queries, stored, counts = read_query_sources()
    query_smiles = sorted({s for counts_by_smiles in queries.values() for s in counts_by_smiles})
    all_smiles = sorted(set(query_smiles).union(actives.smiles))
    print('Checking/generating Morgan fingerprints for', len(all_smiles), 'unique source SMILES', flush=True)
    structures, bits, cache = reference_fingerprints(all_smiles)
    names = {k: str(p) for k,p in TEST_PATHS.items()}
    stored['whole_band'] = actives.value_counts(['smiles', 'Morgan'], sort=False).to_dict()
    names['whole_band'] = str(OFFICIAL)
    bits, native_audit = select_native(stored, names, structures, bits, queries)
    del stored
    canonical_bits = {}
    for s, canonical in structures.items():
        if canonical_bits.setdefault(canonical, bits[s]) != bits[s]:
            raise ValueError(f'Divergent fingerprints for the same canonical molecule: {canonical}')
    actives['canonical_smiles'] = actives.smiles.map(structures)
    unique_active = actives.drop_duplicates('canonical_smiles')
    ref_union = list(dict.fromkeys(bits[s] for s in unique_active.smiles))
    ref_index = {b:i for i,b in enumerate(ref_union)}
    actives['ref_fp_id'] = [ref_index[bits[s]] for s in actives.smiles]
    summary = dict(active_pairs=len(actives), unique_input_smiles=actives.smiles.nunique(),
                   active_molecules=len(unique_active), active_fingerprints=len(ref_union),
                   band_rows=band_audit['band_rows'], path=str(OFFICIAL), smiles_mapping_path=str(WHOLE_BAND))
    pd.DataFrame([summary]).to_csv(OUT / 'band_reference_counts.csv', index=False)
    actives.groupby('source').size().rename('active_pairs').to_csv(OUT / 'band_source_counts.csv')
    actives[['train_row_id', 'smiles', 'canonical_smiles', 'KLIFS', 'source', 'ref_fp_id']].to_csv(
        OUT / 'active_reference_rows.csv.gz', index=False, compression=COMPRESS)
    print('Single reference library:', summary, flush=True)
    q_union = list(dict.fromkeys(bits[s] for s in query_smiles))
    q_id = {b:i for i,b in enumerate(q_union)}
    keys = np.array([q_id[bits[s]] for s in query_smiles])
    qpack = np.frombuffer(b''.join(q_union), dtype='u1').reshape(-1, 512)
    rpack = np.frombuffer(b''.join(ref_union), dtype='u1').reshape(-1, 512)
    if not qpack.any(axis=1).all() or not rpack.any(axis=1).all():
        raise ValueError('Encountered empty Morgan vector')
    scores, backend, rvec = maxima(qpack, rpack)
    # Independent exhaustive RDKit verification stratified by source (including small conditions).
    rng = np.random.default_rng(137)
    spot = []
    for condition, smiles in queries.items():
        probe = rng.choice(sorted(smiles), size=min(50,len(smiles)), replace=False)
        for s in probe:
            i = q_id[bits[s]]
            fp = DataStructs.CreateFromBinaryText(q_union[i])
            direct = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, rvec))
            expected = direct.max()
            np.testing.assert_allclose(expected, scores[i], rtol=0, atol=1e-15)
            spot.append(dict(condition=condition, smiles=s, max_absolute_error=float(abs(expected-scores[i]))))
    pd.DataFrame(spot).to_csv(OUT / 'rdkit_exhaustive_checks.csv', index=False)
    table = pd.DataFrame({'smiles':query_smiles, 'NN_score':scores[keys]})
    reproduction = reproduce_vsds(table)
    (OUT / 'vsds_historical_reproduction.json').write_text(json.dumps(reproduction, indent=2)+'\n')
    print('VSDS historical score and rank reproduction:', reproduction, flush=True)
    table.to_csv(OUT / 'molecule_scores.csv.gz', index=False, compression=COMPRESS)
    pd.DataFrame(counts).to_csv(OUT / 'test_sources.csv', index=False)
    sources = [WHOLE_BAND, OFFICIAL, HISTORICAL_CODE, HISTORICAL_RANKED, HISTORICAL_SUMMARY, BAND/'split_summary.json', *SPLITS.values(), *TEST_PATHS.values(),
               *NOTEBOOKS, *(Path(x) for x in cache['cache_paths'])]
    metadata = dict(reference_scope='All unified_bio_label=1 rows from the complete 10–50% band. '
                    'One reference library and one NN score per molecule for all conditions.',
                    band=band_audit, reference=summary, native_consistency=native_audit,
                    vsds_historical_reproduction=reproduction,
                    molecular_identity='RDKit canonical isomeric SMILES after MolFromSmiles, retaining fragments, '
                    'charges, isotopes and stereochemistry as supplied. Distinct molecules sharing an identical '
                    'Morgan vector can share dot products, with original molecule counts preserved.',
                    generation='GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False).GetFingerprint(mol)',
                    rdkit=rdBase.rdkitVersion, generator_info=GEN.GetInfoString(), notebooks=list(map(str, NOTEBOOKS)),
                    stored_policy='Use published native Morgan when present for a canonical identity in a test condition '
                    'or the reference library. Require consistency across raw aliases/conditions. When no native '
                    'vector exists use the original project SMILES generator; record reuse and fallback explicitly.',
                    backend=backend, cache=cache, unique_query_smiles=len(query_smiles),
                    unique_query_molecules=len(set(structures[s] for s in query_smiles)),
                    unique_query_fingerprints=len(qpack), whole_band_reference_fingerprints=len(rpack),
                    independent_rdkit_checks=len(spot), max_rdkit_error=max(v['max_absolute_error'] for v in spot),
                    sha256={str(p):digest(p) for p in sources})
    (OUT / 'audit.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('NN scoring complete', backend, len(table), flush=True)


if __name__ == '__main__':
    main()
