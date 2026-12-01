"""Paths and shared operations used by the ligand-only decoy probe.

KINSPEC_REVIEW_ROOT points to the experiment workspace with its data, models,
predictions, results and logs directories. The nearest-neighbour audit reads
the archived whole-band fingerprint maps and prior active-only checks in that
workspace. KINSPEC_PROJECT_ROOT and KINSPEC_SPLIT_ROOT optionally locate the
KinSPEC project and its SPECTRA split tables outside their original layout.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

_default_root = next((p for p in Path(__file__).resolve().parents if p.name == 'KinSPEC_review_2nd_round'),
                     Path.home()/'KinSPEC_review_2nd_round')
ROOT = Path(os.environ.get('KINSPEC_REVIEW_ROOT', _default_root)).expanduser().resolve()
DATA, MODELS, PRED, RESULTS, LOGS = (ROOT / name for name in ('data','models','predictions','results','logs'))
project = Path(os.environ.get('KINSPEC_PROJECT_ROOT', ROOT.parent/'KinSPEC_final')).expanduser().resolve()
splits = Path(os.environ.get('KINSPEC_SPLIT_ROOT', ROOT.parent/'dataset/SPECTRA_data/SPECTRA_dataset/data_split_from_merged_true_fold')).expanduser().resolve()
SPECTRA = splits/'band_0.10_0.50'
EMBEDDING = project/'dataset/spectrum_data/band_0.10_0.50/train_LSAE_latent_top95_features_v4.csv'
ENCODER = project/'feature_embedding/mol/LSAE_chembl_1900k_full_dataset_v4_model.pt'
INDICES = project/'feature_embedding/mol/LSAE_chembl_1900k_full_dataset_v4_topk_of1024d_top99.pt'
KIBA_SEEN = {'pairs':project/'dataset/KIBA_seen_LUDe_augment_sim08.csv',
             'lsae':project/'dataset/KIBA_seen_LUDe_augment_sim08_LSAE_latent_top95_features_v4.csv'}
FP_DIR = DATA/'kiba_seen_decoy_similarity'
ACTIVE_MAP = RESULTS/'kiba_seen_band_similarity_2x2'/'kiba_active_nearest_by_structure.csv.gz'
BINS = [0,.3,.4,.5,1.000001]
GROUPS = ['<0.30','0.30–<0.40','0.40–<0.50','≥0.50']
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
STORE = {'method':'gzip','compresslevel':1,'mtime':0}
MAX_ROUNDS = 20000
EARLY_STOPPING_ROUNDS = 50


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def embedding_ids(X):
    """Exact little-endian float32 vector identity, independent of target/row."""
    values = np.ascontiguousarray(X, dtype='<f4')
    return np.fromiter((hashlib.blake2b(row, digest_size=16).hexdigest()
                        for row in values), dtype='U32', count=len(values))


def convert(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'RDKit could not parse SMILES: {smiles}')
    return Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True), DataStructs.BitVectToBinaryText(GEN.GetFingerprint(mol))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def unpack(packed, ids):
    bits = np.unpackbits(packed[ids],axis=1)
    padding = (-len(bits)) % 32
    if padding:
        bits = np.pad(bits,((0,padding),(0,0)))
    return torch.as_tensor(bits,device='cuda',dtype=torch.int8)


def training_parameters():
    """Band-notebook parameters and the explicitly reproduced seed/thread count."""
    return {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "device": "cuda",
        "scale_pos_weight": 14,
        "learning_rate": 0.022586518295195174,
        "max_depth": 10,
        "subsample": 0.8637291377742428,
        "colsample_bytree": 0.6676572974196741,
        "lambda": 640.1799512833429,
        "alpha": 0.07919012406718373,
        "gamma": 1.1490769558313774,
        "min_child_weight": 8,
        "seed": 0,
        "nthread": 4,
    }
