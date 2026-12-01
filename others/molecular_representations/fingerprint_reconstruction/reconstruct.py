"""Reconstruct fixed ZINC22 fingerprints and compute within-molecule bit rankings.

Run python others/molecular_representations/fingerprint_reconstruction/reconstruct.py --limit 128.
Omit --limit for all million molecules. Expects dataset/zinc22/packed.npy (big-endian
packbits), the LSAE checkpoint and the optional full 1,024-dimensional PCA, SVD and RP
artifacts listed in ../artifacts.csv. To export Table S8 and Figure S20 directly from
the archived molecule-level statistics, run reproduce.py.
Uses the original C++ row-ranking kernel, a C++17 compiler and OpenMP. The output rows
of each NPZ follow dataset/LSAE_mol_test_ZINC_1000k_random.txt in order. A reduced run writes a separate
sample directory.
"""
import argparse
import ctypes
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from encoders import Encoder, FULL_RP_DECODER, PROJECTIONS

MODELS = {"LSAE1024":"LSAE", "PCA1024":"PCA", "SVD1024":"Truncated SVD", "RP1024":"Gaussian RP"}


def row_kernel(directory):
    libpath = directory / "ranks.so"
    subprocess.run(["g++","-std=c++17","-O3","-fopenmp","-shared","-fPIC",
                    str(HERE / "rank_kernel.cpp"),"-o",str(libpath)],check=True)
    lib = ctypes.CDLL(str(libpath))
    for name in ("rows32","rows64"):
        fn = getattr(lib,name)
        fn.argtypes = [ctypes.c_void_p,ctypes.c_void_p,*[ctypes.c_int]*4,ctypes.c_void_p]
        fn.restype = None
    return lib


def run(args):
    models = args.repository / "model/molecular_representations"
    required = [models / template.format(width=1024) for template in PROJECTIONS.values()]
    required.append(models / FULL_RP_DECODER)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Fresh reconstruction requires the optional full 1,024-dimensional weights. "
            "For Table S8 and Figure S20 from the archived measurements, run reproduce.py. "
            "Missing files:\n" + "\n".join(missing)
        )
    packet = args.packed or args.repository / "dataset/zinc22/packed.npy"
    if not packet.exists() and args.packed is None:
        packet = HERE / "reproduced/zinc22/packed.npy"
    packed = np.load(packet,mmap_mode="r")
    if packed.shape != (1_000_000,512) or packed.dtype != np.uint8:
        raise ValueError("Expected the 1,000,000 by 512 ordered ZINC22 fingerprints")
    with packet.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            sha.update(block)
    assets = pd.read_csv(HERE.parent / "artifacts.csv").set_index("destination")
    if sha.hexdigest() != assets.loc["dataset/zinc22/packed.npy","sha256"]:
        raise ValueError("The ZINC22 fingerprint file differs from the frozen input")
    n = len(packed) if args.limit is None else args.limit
    if not 1 <= n <= len(packed):
        raise ValueError("The row limit is outside the ZINC22 cohort")
    out = HERE / "reproduced" / ("from_weights" if args.limit is None else f"sample_{n}")
    out.mkdir(parents=True,exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(dir=out) as folder:
        lib = row_kernel(Path(folder))
        for label, method in MODELS.items():
            enc = Encoder(method,args.repository,decode=True)
            ranks = np.empty((n,2),dtype=np.float64)
            ones = tp = positive = 0
            sse = on_sse = 0.0
            for start in range(0,n,args.batch_size):
                batch = packed[start:min(n,start+args.batch_size)]
                x = np.unpackbits(batch,axis=1,bitorder="big")
                y = np.ascontiguousarray(enc.reconstruct(x))
                if y.shape != x.shape or not np.isfinite(y).all() or y.dtype not in (np.float32,np.float64):
                    raise ValueError(f"Invalid reconstruction for {method}")
                on, pred = x.astype(bool), y > 0.5
                err = y.astype(np.float64) - x
                ones += int(on.sum())
                tp += int(np.count_nonzero(on & pred))
                positive += int(pred.sum())
                sse += float(np.einsum("ij,ij->",err,err))
                on_sse += float(np.square(err[on]).sum(dtype=np.float64))
                values = np.empty((len(batch),4),dtype=np.float64)
                fn = getattr(lib,"rows"+str(8*y.itemsize))
                fn(y.ctypes.data,batch.ctypes.data,len(batch),4096,0,args.threads,values.ctypes.data)
                ranks[start:start+len(batch)] = values[:,[0,2]]
            np.savez_compressed(out / f"{label}.npz",bit_AUROC=ranks[:,0],top_k_recall=ranks[:,1])
            records.append(dict(method=method,n_molecules=n,n_bits=n*4096,n_true_ones=ones,TP=tp,FP=positive-tp,
                                FN=ones-tp,TN=n*4096-ones-positive+tp,SSE=sse,bit1_SSE=on_sse))
    pd.DataFrame(records).to_csv(out / "reconstruction_totals.csv",index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--repository",type=Path,default=HERE.parents[2])
    cli.add_argument("--packed",type=Path)
    cli.add_argument("--limit",type=int)
    cli.add_argument("--batch-size",type=int,default=1024)
    cli.add_argument("--threads",type=int,default=4)
    run(cli.parse_args())

