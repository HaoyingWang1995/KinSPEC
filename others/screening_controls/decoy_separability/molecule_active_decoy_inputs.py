"""Build deduplicated molecule tables and re-encode them with the KinSPEC v4 encoder."""
from multiprocessing import Pool
import json
import numpy as np
import pandas as pd
import torch
from rdkit import rdBase
from scipy.sparse import csr_matrix

from common import (DATA,KIBA_SEEN,SPECTRA,EMBEDDING,ENCODER,INDICES,
                    save_json,embedding_ids,convert,digest,STORE)

NAME = 'molecule_active_decoy_70_10_20'
OUT = DATA/NAME
SEED = 42


def selected_rows():
    band_path = SPECTRA/'train.csv'
    files = KIBA_SEEN
    band = pd.read_csv(band_path,usecols=['SMILES','source','unified_bio_label'])
    band['label'] = band.unified_bio_label.astype('int8')
    band = band.loc[band.label.eq(1) | (band.label.eq(0) & band.source.isin(['DUDE','DUDZ']))].copy()
    band['cohort'] = 'band'
    band['input_row_id'] = band.index
    seen = pd.read_csv(files['pairs'],usecols=['SMILES','KIBA','chembl_id'],dtype={'chembl_id':str})
    maps = pd.read_csv(DATA/'kiba_seen_row_map.csv.gz',usecols=['row_id','measured_reference_row_id'])
    prov = json.loads((DATA/'kiba_seen_provenance.json').read_text())
    assert digest(files['pairs'])==prov['sha256']['pairs']
    assert np.array_equal(maps.row_id,np.arange(len(seen)))
    measured = maps.measured_reference_row_id.ge(0)
    assert np.array_equal(measured,seen.chembl_id.notna()) and seen.loc[~measured,'KIBA'].eq(10).all()
    active = measured & seen.KIBA.le(3)
    seen['label'] = active.astype('int8')
    seen['source'] = np.where(measured,'KIBA_measured','LUDe')
    seen = seen.loc[active | ~measured].copy()
    seen['cohort'] = 'kiba_seen'
    seen['input_row_id'] = seen.index
    assert active.sum()==prov['counts']['KIBA_active'] and (~measured).sum()==prov['counts']['LUDe_decoy']
    cols = ['cohort','input_row_id','SMILES','source','label']
    return pd.concat([band[cols],seen[cols]],ignore_index=True)


def encode(packed):
    weights = torch.load(ENCODER,map_location='cpu',weights_only=True)
    selected = torch.load(INDICES,map_location='cpu',weights_only=True).long()[:417].numpy()
    w = np.ascontiguousarray(weights['encoder.weight'].numpy()[selected].T)
    b = weights['encoder.bias'].numpy()[selected]
    file = OUT/'lsae_v4_by_fingerprint.npy'
    out = np.lib.format.open_memmap(file,mode='w+',dtype='<f4',shape=(len(packed),417))
    for start in range(0,len(out),2048):
        sl = slice(start,start+2048)
        bits = np.unpackbits(packed[sl],axis=1,bitorder='little')
        out[sl] = csr_matrix(bits,dtype=np.float32) @ w + b
    out.flush()
    return out


def check_published(cohort,rows,matrix,path,total,output_dir=OUT):
    to_feature = np.full(total,-1,dtype=int)
    to_feature[rows.input_row_id] = rows.feature_row
    checked = 0
    max_error = 0.
    failed = []
    end = 0
    for part in pd.read_csv(path,dtype=np.float32,chunksize=4096):
        assert list(part.columns)==list(map(str,range(417)))
        ids = part.index.to_numpy()
        idx = to_feature[ids]
        keep = idx>=0
        end = int(ids[-1]+1)
        if keep.any():
            diff = np.abs(part.to_numpy()[keep]-matrix[idx[keep]]).max(axis=1)
            assert np.isfinite(diff).all()
            max_error = max(max_error,float(diff.max()))
            failed.extend(zip(ids[keep][diff>2e-5],idx[keep][diff>2e-5],diff[diff>2e-5]))
            checked += int(keep.sum())
    assert end==total and checked==len(rows)
    mismatch = pd.DataFrame(failed,columns=['input_row_id','feature_row','max_absolute_error'])
    mismatch.to_csv(output_dir/(cohort+'_published_v4_discrepancies.csv'),index=False)
    return dict(path=str(path),rows_checked=checked,max_absolute_error=max_error,
                rows_outside_tolerance=len(mismatch),features_outside_tolerance=mismatch.feature_row.nunique())


def assign_splits(band):
    rng = np.random.default_rng(SEED)
    band['split'] = ''
    for label in (0,1):
        ix = band.label.eq(label)
        sizes = band.loc[ix].groupby('embedding_id',sort=True).size()
        n = int(sizes.sum())
        # Largest remainder; break equal remainders in favor of the held-out test.
        target, remainder = np.divmod(n*np.array([70,10,20]),100)
        priority = sorted([2,0,1],key=lambda j:-remainder[j])
        target[priority[:n-target.sum()]] += 1
        remaining = target.copy()
        assigned = {}
        for key in rng.permutation(sizes[sizes>1].index):
            size = int(sizes[key])
            weights = np.where(remaining>=size,remaining,0)
            which = rng.choice(3,p=weights/weights.sum())
            assigned[key] = which
            remaining[which] -= size
        singleton = rng.permutation(sizes[sizes==1].index)
        assert len(singleton)==remaining.sum()
        for which,keys in enumerate(np.split(singleton,remaining.cumsum()[:2])):
            assigned.update(dict.fromkeys(keys,which))
        idx = band.loc[ix,'embedding_id'].map(assigned).to_numpy(dtype=int)
        assert np.array_equal(np.bincount(idx,minlength=3),target)
        band.loc[ix,'split'] = np.array(['train','validation','test'])[idx]
    assert band.groupby('embedding_id').split.nunique().max()==1
    return band


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw = selected_rows()
    print('selected row counts',raw.groupby(['cohort','label']).size().to_dict(),flush=True)
    raw_codes, texts = pd.factorize(raw.SMILES,sort=False)
    canon_smiles,feature_keys,feature_rows = [],{},[]
    with Pool(12) as pool:
        for canonical,bits in pool.imap(convert,texts,chunksize=200):
            canon_smiles.append(canonical)
            feature_rows.append(feature_keys.setdefault(bits,len(feature_keys)))
    canonical_ids,unique_structures = pd.factorize(np.asarray(canon_smiles,dtype=object),sort=False)
    raw['molecule_id'] = canonical_ids[raw_codes]
    raw['feature_row'] = np.asarray(feature_rows)[raw_codes]
    pairs = raw.drop(columns='SMILES')
    assert pairs.groupby('molecule_id').feature_row.nunique().max()==1
    packed = np.frombuffer(b''.join(feature_keys.keys()),dtype=np.uint8).reshape(-1,512)
    del feature_keys
    print('Encoding unique fingerprints',len(packed),flush=True)
    matrix = encode(packed)
    hashes = embedding_ids(matrix)
    mol = pairs[['molecule_id','feature_row']].drop_duplicates().sort_values('molecule_id')
    mol['canonical_smiles'] = unique_structures[mol.molecule_id.to_numpy()]
    mol['embedding_id'] = hashes[mol.feature_row]
    pairs.to_csv(OUT/'original_row_map.csv.gz',index=False,compression=STORE)
    print('Auditing v4 on all selected source rows',flush=True)
    checks = {}
    for cohort,path,total in [('band',EMBEDDING,100000),('kiba_seen',KIBA_SEEN['lsae'],1044260)]:
        checks[cohort] = check_published(cohort,pairs[pairs.cohort.eq(cohort)],matrix,path,total)
        print(cohort,checks[cohort],flush=True)
    stats = pairs.groupby(['cohort','molecule_id','label']).size().unstack(fill_value=0).rename(
        columns={0:'decoy_rows',1:'active_rows'}).reset_index().merge(mol,on='molecule_id',validate='many_to_one')
    stats['conflict'] = stats.active_rows.gt(0)&stats.decoy_rows.gt(0)
    stats['label'] = stats.active_rows.gt(0).astype('int8')
    band = stats.loc[stats.cohort.eq('band')].copy()
    kiba = stats.loc[stats.cohort.eq('kiba_seen')].copy()
    assert not band.conflict.any() and band.groupby('embedding_id').label.nunique().max()==1
    assert not set(band.canonical_smiles)&set(kiba.canonical_smiles)
    assert not set(band.embedding_id)&set(kiba.embedding_id)
    band = assign_splits(band)
    band.to_csv(OUT/'band_split.csv.gz',index=False,compression=STORE)
    kiba.to_csv(OUT/'kiba_molecules.csv.gz',index=False,compression=STORE)
    kiba.loc[kiba.conflict].to_csv(OUT/'kiba_conflicting_molecules.csv.gz',index=False,compression=STORE)
    stats_out = dict(split_seed=SEED,rdkit_version=rdBase.rdkitVersion,inputs={str(p):digest(p) for p in
         [SPECTRA/'train.csv',KIBA_SEEN['pairs'],DATA/'kiba_seen_row_map.csv.gz',ENCODER,INDICES]},
         dimensions=417,encoder='Original LSAE v4 linear encoder, top 417 original indices, radius 2 4096-bit nonchiral Morgan from SMILES',
         canonicalization='RDKit canonical isomeric SMILES; salts/charges/stereochemistry retained',weighting='one canonical molecule per cohort',
         class_selection='Band: all active rows, DUDE/DUDZ negative rows. KIBA: measured KIBA <= 3, LUDe augmented-only negative rows.',
         split_rule='Within each class, seed 42. Embedding hashes kept together; integer counts by largest remainder.',
         external_primary='omit molecular label conflicts',external_sensitivity='active priority',published_embedding_checks=checks,
         band_counts=band.groupby(['split','label']).size().reset_index(name='molecules').to_dict('records'),
         kiba_counts=kiba.groupby(['conflict','label']).size().reset_index(name='molecules').to_dict('records'),
         band_conflicts=int(band.conflict.sum()),kiba_conflicts=int(kiba.conflict.sum()),
         band_split_shared_embeddings=0,external_band_shared_structures=0,external_band_shared_embeddings=0,
         external_nonconflicting_structures_with_opposite_labels_sharing_an_embedding=int(
             kiba.loc[~kiba.conflict].groupby('embedding_id').label.nunique().gt(1).sum()))
    save_json(OUT/'audit.json',stats_out)
    print('Completed molecule and split audit',stats_out['band_counts'],stats_out['kiba_counts'],flush=True)


if __name__=='__main__':
    main()
