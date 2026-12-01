"""Train one ligand-only KinSPEC model; evaluate the held-out and external molecules."""
import json
import os
import time

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import xgboost as xgb

from common import MODELS, PRED, RESULTS, LOGS, save_json
from molecule_active_decoy_inputs import OUT, NAME, STORE
from common import training_parameters, EARLY_STOPPING_ROUNDS, MAX_ROUNDS, digest as sha256

FEATURES = list(map(str,range(417)))


def dmatrix(matrix,frame):
    return xgb.DMatrix(np.ascontiguousarray(matrix[frame.feature_row.to_numpy()]),
                       label=frame.label.to_numpy(),feature_names=FEATURES,nthread=4)


def predict(model,matrix,frame):
    chunks = []
    for i in range(0,len(frame),8192):
        chunks.append(model.predict(dmatrix(matrix,frame.iloc[i:i+8192])))
    frame = frame.copy()
    frame['score'] = np.concatenate(chunks)
    assert np.isfinite(frame.score).all() and frame.score.between(0,1).all()
    assert frame.molecule_id.is_unique and frame.canonical_smiles.is_unique
    assert frame.groupby('embedding_id').score.nunique().max()==1
    return frame


def evaluate(name,frame):
    n1 = int(frame.label.sum())
    n0 = len(frame)-n1
    auc = roc_auc_score(frame.label,frame.score)
    ranks = rankdata(frame.score,method='average')
    u = ranks[frame.label.eq(1)].sum()-n1*(n1+1)/2
    np.testing.assert_allclose(auc,u/(n0*n1),atol=1e-12,rtol=0)
    return dict(dataset=name,active=n1,decoy=n0,total=len(frame),AUROC=float(auc))


def fit_model(matrix,train,valid,log,models):
    dt,dv = dmatrix(matrix,train),dmatrix(matrix,valid)
    params = training_parameters()
    history = {}
    tic = time.monotonic()
    model = xgb.train(params,dt,num_boost_round=MAX_ROUNDS,evals=[(dt,'train'),(dv,'validation')],
                      early_stopping_rounds=EARLY_STOPPING_ROUNDS,maximize=True,evals_result=history,verbose_eval=250)
    cfg = json.loads(model.save_config())
    assert cfg['learner']['generic_param']['device'].startswith('cuda')
    save_json(log/'xgboost_config.json',cfg)
    tmp = models/'model.partial.json'
    model.save_model(tmp)
    saved = models/'model.json'
    os.replace(tmp,saved)
    reloaded = xgb.Booster(model_file=saved)
    assert reloaded.feature_names==FEATURES and reloaded.num_features()==417
    reloaded.set_param({'device':'cpu','nthread':4})
    gpu_valid,cpu_valid = model.predict(dv),reloaded.predict(dv)
    np.testing.assert_allclose(gpu_valid,cpu_valid,atol=3e-6,rtol=5e-5)
    # The archive restores CPU inference. Check the serialized tree ensemble itself exactly.
    assert model.get_dump()==reloaded.get_dump()
    save_json(log/'training.json',dict(params=params,xgboost_version=xgb.__version__,sklearn_version=sklearn.__version__,
        original_parameters_source=str(LOGS/'reference_model_provenance.json'),max_rounds=MAX_ROUNDS,
        patience=EARLY_STOPPING_ROUNDS,best_round_one_based=model.best_iteration+1,best_validation_AUROC=model.best_score,
        rounds_used_for_prediction=model.num_boosted_rounds(),features=FEATURES,
        prediction_rule='Native Booster.predict uses all saved trees including patience rounds, as in original band evaluation',
        inference_backend='CPU',max_gpu_vs_reloaded_cpu_validation_error=float(np.max(np.abs(gpu_valid-cpu_valid))),
        model_sha256=sha256(saved),training_seconds=time.monotonic()-tic))
    pd.DataFrame(dict(round=np.arange(len(history['train']['auc']))+1,train_auc=history['train']['auc'],
                      validation_auc=history['validation']['auc'])).to_csv(log/'learning_curve.csv',index=False)
    return reloaded


def main():
    log,models,pred,results = (p/NAME for p in [LOGS,MODELS,PRED,RESULTS])
    for directory in [log,models,pred,results]:
        directory.mkdir(parents=True,exist_ok=True)
    matrix = np.load(OUT/'lsae_v4_by_fingerprint.npy',mmap_mode='r')
    assert matrix.shape[1]==417
    band = pd.read_csv(OUT/'band_split.csv.gz')
    assert band.canonical_smiles.is_unique and not band.conflict.any()
    assert band.groupby('embedding_id').split.nunique().max()==1
    train = band.loc[band.split.eq('train')].sort_values('canonical_smiles')
    valid = band.loc[band.split.eq('validation')].sort_values('canonical_smiles')
    reloaded = fit_model(matrix,train,valid,log,models)
    rows = []
    for name,frame in [('band_validation',valid),('band_test',band.loc[band.split.eq('test')])]:
        out = predict(reloaded,matrix,frame)
        out.to_csv(pred/(name+'.csv.gz'),index=False,compression=STORE)
        rows.append(evaluate(name,out))
    external = pd.read_csv(OUT/'kiba_molecules.csv.gz')
    assert not set(band.embedding_id)&set(external.embedding_id)
    scored = predict(reloaded,matrix,external)
    scored['in_primary_test'] = ~scored.conflict
    assert (scored.loc[scored.conflict,'label']==1).all()
    scored.to_csv(pred/'kiba_seen.csv.gz',index=False,compression=STORE)
    rows.append(evaluate('kiba_seen_exclude_conflicts',scored.loc[scored.in_primary_test]))
    rows.append(evaluate('kiba_seen_active_priority',scored))
    summary = pd.DataFrame(rows)
    summary.to_csv(results/'auroc.csv',index=False)
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
