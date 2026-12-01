"""Files used to evaluate the Karaman selectivity panel."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = Path(os.environ.get("KARAMAN_OUTPUT", ROOT / "reproduced")).resolve()
KEY = ["molecule_name", "UniProt_ID"]
MET = ["AUROC", "BEDROC", "Precision@10", "Recall@10"]


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def panel():
    frame = read(DATA / "affinity_panel.csv.gz")
    if frame.duplicated(KEY).any() or not np.isfinite(frame.bioactivity).all():
        raise ValueError("Expected one finite Kd per compound and target")
    frame["lt1000_label"] = (frame.bioactivity < 1000).astype(int)
    return frame


def scores(filename):
    return read(DATA / filename).merge(
        panel(), on=KEY, validate="many_to_one", how="left", sort=False
    )


def lts_prior():
    values = scores("figure5_scores.csv.gz").query("model == 'KinSPEC_LTS'")
    rates = read(DATA / "activity_prior.csv")
    return values.merge(rates, on="UniProt_ID", validate="many_to_one", sort=False)
