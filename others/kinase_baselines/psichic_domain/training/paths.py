"""Paths shared by the PSICHIC preparation, training and inference commands."""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
MODULE = CODE.parent
DATA = MODULE / "data"
DOMAINS = DATA / "domains"
REPO = MODULE.parents[2]
WORK = Path(os.environ.get("PSICHIC_WORK", MODULE / "reproduced/training")).resolve()
BANDS = [f"band_{i / 10:.2f}_{(i + 4) / 10:.2f}" for i in range(1, 7)]
