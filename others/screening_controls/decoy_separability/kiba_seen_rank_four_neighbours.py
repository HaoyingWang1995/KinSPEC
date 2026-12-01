"""Find a nearest actual band training active and decoy for each KIBA molecule."""
import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs

from common import MODELS,PRED,RESULTS,save_json
from molecule_active_decoy_inputs import NAME,OUT
from common import FP_DIR, STORE, convert, digest, unpack, ACTIVE_MAP

DEST = RESULTS/'kiba_seen_rank_four_relations'
BASE = RESULTS/'kiba_seen_decoy_similarity'
PRIOR = RESULTS/'kiba_seen_active_rank_similarity'


def nearest(query_ids,packed,ref,category):
    # Unique fingerprints give identical maxima to a search over every structure.
    rep = ref.sort_values('molecule_id').drop_duplicates('fp_id').sort_values('fp_id')
    rid = rep.fp_id.to_numpy()
    refbits = packed[rid]
    r = unpack(refbits,np.arange(len(rid)))
    rc = r.sum(1,dtype=torch.int32)
    high = np.empty(len(query_ids),dtype=np.float64)
    win = np.empty(len(query_ids),dtype=np.int32)
    for start in range(0,len(query_ids),512):
        sl = slice(start,start+512)
        ids = query_ids[sl]
        q = unpack(packed,ids)
        intersection = torch._int_mm(q,r.T)[:len(ids),:len(rid)]
        union = q.sum(1,dtype=torch.int32)[:len(ids),None]+rc[None,:len(rid)]-intersection
        max_value,which = (intersection.double()/union).max(1)
        high[sl] = max_value.cpu().numpy()
        win[sl] = which.cpu().numpy()
    counts = np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    for i in range(0,len(query_ids),4096):
        sl = slice(i,i+4096)
        a,b = packed[query_ids[sl]],refbits[win[sl]]
        truth = counts[a & b].sum(1)/counts[a | b].sum(1)
        np.testing.assert_allclose(truth,high[sl],rtol=0,atol=1e-15)
    rf = [DataStructs.CreateFromBinaryText(b.tobytes()) for b in refbits]
    for i in np.random.default_rng(42).choice(len(query_ids),size=32,replace=False):
        qfp = DataStructs.CreateFromBinaryText(packed[query_ids[i]].tobytes())
        np.testing.assert_allclose(max(DataStructs.BulkTanimotoSimilarity(qfp,rf)),high[i],rtol=0,atol=1e-15)
    print(category,len(ref),'structures,',len(rid),'fingerprints',flush=True)
    nearest_ids = rep.molecule_id.to_numpy()[win]
    return high,nearest_ids


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    predfile=PRED/NAME/'kiba_seen.csv.gz'
    cols=['molecule_id','canonical_smiles','embedding_id','label','score','conflict','in_primary_test']
    pred=pd.read_csv(predfile,usecols=cols,dtype={'score':np.float32})
    assert pred.canonical_smiles.is_unique and pred.molecule_id.is_unique and np.array_equal(pred.in_primary_test,~pred.conflict)
    band=pd.read_csv(OUT/'band_split.csv.gz')
    train=band.loc[band.split.eq('train'),['molecule_id','canonical_smiles','label']].copy()
    assert train.label.value_counts().to_dict()=={0:54220,1:939}
    assert not set(train.canonical_smiles)&set(pred.canonical_smiles)
    oldmap=pd.read_csv(FP_DIR/'molecule_map.csv.gz',usecols=['canonical_smiles','fp_id']).drop_duplicates()
    lookup=oldmap.set_index('canonical_smiles').fp_id
    assert lookup.index.is_unique
    train['fp_id']=train.canonical_smiles.map(lookup).astype(int)
    oldbits=np.load(FP_DIR/'fingerprints.npy',mmap_mode='r')
    pred['fp_id']=pred.canonical_smiles.map(lookup)
    assert pred.loc[pred.label.eq(0),'fp_id'].notna().all()
    old_active=pd.read_csv(ACTIVE_MAP,usecols=['canonical_smiles','SMILES','all_active_nearest','decoy_union_nearest'],
                           float_precision='round_trip').set_index('canonical_smiles')
    # For measured active structures absent in the LUDe map, encode original SMILES exactly as before.
    extra=[]
    for row in pred.loc[pred.label.eq(1)].itertuples():
        canonical,b=convert(old_active.at[row.canonical_smiles,'SMILES'])
        assert canonical==row.canonical_smiles
        if pd.isna(row.fp_id):
            pred.at[row.Index,'fp_id']=len(oldbits)+len(extra)
            extra.append(b)
        else:
            assert b==oldbits[int(row.fp_id)].tobytes()
    extra_bits=np.frombuffer(b''.join(extra),dtype=np.uint8).reshape(-1,512)
    packed=np.concatenate((oldbits,extra_bits))
    pred['fp_id']=pred.fp_id.astype(int)
    query_ids,inv=np.unique(pred.fp_id,return_inverse=True)
    original = pd.read_csv(BASE/'nearest_by_query_fp.csv.gz',usecols=['query_fp_id','all_active_nn','decoy_union_nn'],
                           float_precision='round_trip').set_index('query_fp_id')
    refs={}
    for category,label,full_field,old_field in [('active',1,'all_active_nearest','all_active_nn'),('decoy',0,'decoy_union_nearest','decoy_union_nn')]:
        reference=train.loc[train.label.eq(label)]
        refs[category] = dict(structures=len(reference),fingerprints=reference.fp_id.nunique())
        high,win=nearest(query_ids,packed,reference,category)
        col='sim_'+category
        pred[col]=high[inv]
        pred['nearest_train_'+category+'_id']=win[inv]
        for yes,ub in [(pred.label.eq(1),pred.canonical_smiles.map(old_active[full_field])),
                       (pred.label.eq(0),pred.fp_id.map(original[old_field]))]:
            assert ub[yes].notna().all() and (pred.loc[yes,col]<=ub[yes]+1e-14).all()
    assert pred.groupby('embedding_id')[['sim_active','sim_decoy']].nunique().max().max()==1
    previous=pd.read_csv(PRIOR/'active_priority_per_active.csv.gz',usecols=['molecule_id','max_tanimoto_train_active'],
                         float_precision='round_trip').set_index('molecule_id')
    active=pred.loc[pred.label.eq(1)]
    np.testing.assert_allclose(active.sim_active,previous.loc[active.molecule_id,'max_tanimoto_train_active'],atol=1e-15,rtol=0)
    pred.drop(columns='fp_id').to_csv(DEST/'per_molecule_nearest.csv.gz',index=False,compression=STORE)
    save_json(DEST/'nearest_audit.json',dict(model_name=NAME,reference_libraries=refs,kiba_structures=len(pred),
        raw_input_hashes={str(p):digest(p) for p in [OUT/'band_split.csv.gz',predfile,MODELS/NAME/'model.json',ACTIVE_MAP,FP_DIR/'fingerprints.npy']},
        fingerprint='4096-bit nonchiral Morgan r=2, exact maximum binary Tanimoto, one representative for ties',
        checks='Every winning score reconstructed, 32 independent exhaustive CPU RDKit checks per library, no subset maximum exceeded a whole-band maximum, all existing active-to-active scores matched',
        primary='exclude KIBA molecular label conflicts',sensitivity='active priority'))


if __name__=='__main__':
    main()
