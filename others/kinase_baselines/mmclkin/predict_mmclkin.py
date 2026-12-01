"""Run an original MMCLKin affinity checkpoint with the upstream collation and metrics.

All default paths are relative to this script's directory. Clone the revision in
third_party.json into external/MMCLKin. Extract the checkpoint archive under
external/pkls and the test graph archive under external/test_datasets. The manifest
lists the exact dataset subdirectories and checkpoint filenames.
For example, run python others/kinase_baselines/mmclkin/predict_mmclkin.py 3dkdavis.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Data

HERE = Path(__file__).resolve().parent
OUT = HERE / 'reproduced' / 'mmclkin_inference'
REPO = Path(os.environ.get("MMCLKIN_REPO", HERE / "external/MMCLKin")).resolve()
sys.path.insert(0, str(REPO))
from dataset_loader import Pdbbindset
from metric import regression_metrics
from model import MMCLKin


def author_functions(name):
    # These upstream CLI modules invoke main() on import. Compile the two unchanged
    # functions needed for inference without executing their training-log/CLI code.
    src = REPO/f'test_{name}_affinity.py'
    tree = ast.parse(src.read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('setup_seed','collate')]
    assert [node.name for node in body] == ['setup_seed','collate']
    exec(compile(ast.Module(body=body,type_ignores=[]),str(src),'exec'),globals())
    return ast.literal_eval(next(node.value for node in tree.body if isinstance(node,ast.Assign) and
                                 isinstance(node.targets[0],ast.Name) and node.targets[0].id=='params'))


def record_batch(paths):
    return [Path(p).name for p in paths], collate(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['3dkdavis','lskiba'])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--filter-full-set',action='store_true')
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--order',choices=('directory','sorted'),default='directory')
    parser.add_argument('--name')
    args=parser.parse_args()
    args.name = args.name or args.dataset
    if Path(args.name).name != args.name:
        parser.error('--name must be a filename prefix')
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    warnings.filterwarnings('ignore', message='Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.*')
    torch.set_num_threads(2)
    source_asset = json.loads((HERE / 'third_party.json').read_text())['MMCLKin']['assets'][args.dataset]
    data = (args.data or HERE / source_asset['features']).resolve()
    args.checkpoint = (args.checkpoint or HERE / source_asset['checkpoint']).resolve()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != source_asset['sha256']:
        raise ValueError('Incorrect published MMCLKin checkpoint')
    dname='3dkkiba' if args.dataset=='lskiba' else args.dataset
    params=author_functions(dname)
    setup_seed(1234)
    source=pd.read_csv(HERE / 'data' / args.dataset / 'official_splits.tsv.gz',sep='\t')
    source=source[source.split.eq('test')].set_index('upstream_sample',verify_integrity=True)
    files=(HERE / 'data' / args.dataset / 'test_file_order.txt').read_text().splitlines()
    if not all((data / f).is_file() for f in files):
        raise FileNotFoundError('The official test feature archive is incomplete')
    if args.filter_full_set:
        files=[f for f in files if f in source.index]
    assert len(files)==len(source) and set(files)==set(source.index), (len(files),len(source),set(files)^set(source.index))
    if args.order=='sorted':
        files=sorted(files)
    input_order_sha=hashlib.sha256('\n'.join(files).encode()).hexdigest()
    dataset=Pdbbindset(files,str(data))
    batch=args.batch_size or params['batch_size']
    loader=torch.utils.data.DataLoader(dataset,batch_size=batch,shuffle=True,num_workers=args.workers,
                                        pin_memory=False,collate_fn=record_batch)
    device=torch.device('cuda:0')
    model=MMCLKin(0.2,0.2,2,hidden_dim=params['hidden_dim'],dropout_rate=params['dropout_rate'],
                  n_head=8,smile_vocab=63,local_rank=device)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model'],strict=True)
    print('checkpoint metadata types', {k:type(v).__name__ for k,v in checkpoint.items()},flush=True)
    checkpoint_selection_metric={k:float(checkpoint[k]) for k in ('mse','pearson') if k in checkpoint}
    del checkpoint
    model.to(device)
    model.eval()
    validation=[];t=time.time()
    print(args.dataset,'original batch',params['batch_size'],'requested',batch,'n',len(source),flush=True)
    with torch.no_grad():
        for i,(names,features) in enumerate(loader):
            source_values=source.loc[names,'affinity'].to_numpy()
            observed=features.y.view(-1).numpy()
            np.testing.assert_allclose(observed,source_values,atol=3e-6,rtol=2e-7)
            out=model(features.to(device))
            prediction=out[0].view(-1).detach().cpu().numpy()
            assert len(prediction)==len(names) and np.isfinite(prediction).all()
            validation.extend(zip(names,observed,prediction))
            if i==0 or (i+1)%5==0: print('batch',i+1,'/',len(loader),'elapsed',round(time.time()-t,2),flush=True)
            del out,features
    df=pd.DataFrame(validation,columns=['upstream_sample','observed_affinity','predicted_affinity']).set_index('upstream_sample',verify_integrity=True)
    assert set(df.index)==set(source.index)
    metrics={k:float(v) for k,v in regression_metrics(df.observed_affinity.to_numpy(),df.predicted_affinity.to_numpy()).items()}
    sha=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    metrics.update(dataset=args.dataset,split='new_kinase',n=len(df),train=False,shuffle_seed=1234,
                   file_order=args.order,input_order_sha256=input_order_sha,checkpoint_selection_metric=checkpoint_selection_metric,
                   batch_size=batch,upstream_batch_size=params['batch_size'],strict_state_dict=True,
                   checkpoint_sha256=sha,torch_version=torch.__version__,cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(),source_data=str(data),checkpoint=str(args.checkpoint.resolve()),
                   max_gpu_bytes=int(torch.cuda.max_memory_allocated()),elapsed_seconds=round(time.time()-t,2))
    df=df.join(source[['source_row','source_uniprot_id','drug_id','protein_id','ligand_name']],validate='one_to_one')
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        jobs=Path(td)
        df.to_csv(jobs/(args.name+'_predictions.csv.gz'),compression='gzip')
        (jobs/(args.name+'_metrics.json')).write_text(json.dumps(metrics,indent=2)+'\n')
        for p in jobs.iterdir():p.replace(OUT/p.name)
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':
    main()
