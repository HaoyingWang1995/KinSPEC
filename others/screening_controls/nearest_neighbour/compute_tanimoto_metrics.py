#!/usr/bin/env python3
"""Rank VSDS test rows by similarity to each SPECTRA band's active training molecules.

The script uses the precomputed 4096-bit Morgan fingerprints in the ``Morgan``
column.  For every test row and every band, it calculates the maximum Tanimoto
similarity to an active training molecule (``unified_bio_label == 1``), sorts
the test rows from high to low similarity, and reports AUROC and EF1%.

Outputs
-------
metrics_summary.csv
    One row per band with AUROC, EF1%, counts, and quality-control values.
<band>_test_ranked_by_max_tanimoto.csv
    Test rows sorted by maximum Tanimoto similarity for that band.
run_metadata.json
    Inputs and precise metric/fingerprint definitions used by this run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs
from sklearn.metrics import roc_auc_score


REVIEW = Path(os.environ.get("KINSPEC_REVIEW_ROOT", Path.home() / "KinSPEC_review_2nd_round")).expanduser().resolve()
DATA = REVIEW.parent / "KinSPEC_final/dataset"
DEFAULT_TRAIN_ROOT = DATA / "spectrum_data"
DEFAULT_TEST_CSV = DATA / "VSDS_truedecoy_integrated_data.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "reproduced/six_bands"
FP_LENGTH = 4096


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--bands",
        nargs="*",
        default=None,
        help="Optional band directory names. By default all band_* directories are used.",
    )
    parser.add_argument(
        "--train-chunksize",
        type=int,
        default=20_000,
        help="Rows read at a time from each training CSV.",
    )
    return parser.parse_args()


def validate_bit_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context}: Morgan fingerprint is not a string")
    if len(value) != FP_LENGTH:
        raise ValueError(
            f"{context}: expected a {FP_LENGTH}-bit Morgan fingerprint, got {len(value)} bits"
        )
    if set(value) - {"0", "1"}:
        raise ValueError(f"{context}: Morgan fingerprint contains values other than 0/1")
    return value


def load_test(test_csv: Path) -> tuple[pd.DataFrame, np.ndarray, list, np.ndarray]:
    test = pd.read_csv(test_csv, dtype={"Morgan": "string"})
    required = {"SMILES", "Morgan", "molecule_label"}
    missing = sorted(required - set(test.columns))
    if missing:
        raise ValueError(f"Test CSV is missing columns: {missing}")

    labels = pd.to_numeric(test["molecule_label"], errors="raise").to_numpy()
    unique_labels = set(np.unique(labels).tolist())
    if not unique_labels <= {0, 1} or len(unique_labels) != 2:
        raise ValueError(f"molecule_label must contain both 0 and 1; found {unique_labels}")

    # Compute each distinct molecular fingerprint only once, while retaining the
    # original row-level dataset for target-specific labels and final metrics.
    codes, unique_bits = pd.factorize(test["Morgan"], sort=False)
    unique_fps = []
    for i, bit_string in enumerate(unique_bits):
        valid = validate_bit_string(bit_string, f"test unique fingerprint {i}")
        unique_fps.append(DataStructs.CreateFromBitString(valid))
    return test, labels.astype(np.int8, copy=False), unique_fps, codes


def load_unique_active_fingerprints(
    train_csv: Path, chunksize: int
) -> tuple[list, list[str], int]:
    required = {"Morgan", "unified_bio_label"}
    seen: dict[str, str] = {}
    active_rows = 0

    reader = pd.read_csv(
        train_csv,
        usecols=lambda col: col in required or col == "SMILES",
        dtype={"Morgan": "string"},
        chunksize=chunksize,
    )
    for chunk_number, chunk in enumerate(reader, start=1):
        missing = sorted(required - set(chunk.columns))
        if missing:
            raise ValueError(f"{train_csv} is missing columns: {missing}")
        labels = pd.to_numeric(chunk["unified_bio_label"], errors="raise")
        if "SMILES" not in chunk.columns:
            chunk["SMILES"] = ""
        active = chunk.loc[labels.eq(1), ["SMILES", "Morgan"]]
        active_rows += len(active)
        for row_number, (smiles, bit_string) in enumerate(
            active.itertuples(index=False, name=None)
        ):
            valid = validate_bit_string(
                bit_string,
                f"{train_csv.name}, chunk {chunk_number}, active row {row_number}",
            )
            # The similarity calculation depends on the fingerprint, so exact
            # duplicate fingerprints need only one representative SMILES.
            seen.setdefault(valid, smiles)

    if active_rows == 0:
        raise ValueError(f"No active rows (unified_bio_label == 1) in {train_csv}")

    bit_strings = list(seen)
    smiles = [seen[x] for x in bit_strings]
    fps = [DataStructs.CreateFromBitString(x) for x in bit_strings]
    return fps, smiles, active_rows


def maximum_similarities(test_fps: list, train_fps: list) -> tuple[np.ndarray, np.ndarray]:
    scores = np.empty(len(test_fps), dtype=np.float64)
    nearest = np.empty(len(test_fps), dtype=np.int32)
    for i, test_fp in enumerate(test_fps):
        similarities = DataStructs.BulkTanimotoSimilarity(test_fp, train_fps)
        best_index = int(np.argmax(similarities))
        scores[i] = similarities[best_index]
        nearest[i] = best_index
    return scores, nearest


def enrichment_factor_at_fraction(
    sorted_labels: np.ndarray, fraction: float = 0.01
) -> tuple[float, int, int]:
    n_total = len(sorted_labels)
    n_active = int(np.sum(sorted_labels == 1))
    if n_total == 0 or n_active == 0:
        raise ValueError("EF requires a non-empty dataset containing active rows")
    n_selected = max(1, int(n_total * fraction))
    n_active_selected = int(np.sum(sorted_labels[:n_selected] == 1))
    ef = (n_active_selected / n_selected) / (n_active / n_total)
    return float(ef), n_selected, n_active_selected


def discover_band_files(train_root: Path, requested_bands: list[str] | None) -> list[Path]:
    if requested_bands:
        paths = [train_root / band / "train_with_smiles_protein_seq.csv" for band in requested_bands]
    else:
        paths = [p / "train_with_smiles_protein_seq.csv" for p in sorted(train_root.glob("band_*")) if p.is_dir()]
    if not paths:
        raise FileNotFoundError(f"No band_*/train_with_smiles_protein_seq.csv under {train_root}")
    paths = [p if p.is_file() else p.parent / "train.csv" for p in paths]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Training CSV(s) not found: {missing}")
    return paths


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    band_files = discover_band_files(args.train_root, args.bands)

    print(f"Loading test set: {args.test_csv}", flush=True)
    test, labels, unique_test_fps, test_fp_codes = load_test(args.test_csv)
    print(
        f"Test rows={len(test):,}, unique fingerprints={len(unique_test_fps):,}, "
        f"actives={int(labels.sum()):,}",
        flush=True,
    )

    # Morgan itself is large and redundant in the ranked reports. It remains in
    # the untouched source CSV and can be joined back by source_row_index.
    report_columns = [column for column in test.columns if column != "Morgan"]
    test_report = test.loc[:, report_columns].copy()
    test_report.insert(0, "source_row_index", np.arange(len(test), dtype=np.int64))

    summary_rows: list[dict] = []
    for band_number, train_csv in enumerate(band_files, start=1):
        band = train_csv.parent.name
        start = time.perf_counter()
        print(f"[{band_number}/{len(band_files)}] Processing {band}", flush=True)
        train_fps, train_smiles, active_rows = load_unique_active_fingerprints(
            train_csv, args.train_chunksize
        )
        unique_scores, unique_nearest = maximum_similarities(unique_test_fps, train_fps)
        row_scores = unique_scores[test_fp_codes]
        row_nearest = unique_nearest[test_fp_codes]

        # Stable sorting makes the result deterministic for equal similarities.
        order = np.argsort(-row_scores, kind="mergesort")
        sorted_labels = labels[order]
        auroc = float(roc_auc_score(labels, row_scores))
        ef1, n_top, active_top = enrichment_factor_at_fraction(sorted_labels, 0.01)

        ranked = test_report.iloc[order].copy()
        ranked.insert(0, "rank", np.arange(1, len(test) + 1, dtype=np.int64))
        ranked["max_tanimoto_to_train_active"] = row_scores[order]
        ranked["nearest_train_active_smiles"] = [train_smiles[i] for i in row_nearest[order]]
        ranked_path = args.output_dir / f"{band}_test_ranked_by_max_tanimoto.csv"
        ranked.to_csv(ranked_path, index=False, float_format="%.10g")

        elapsed = time.perf_counter() - start
        summary_rows.append(
            {
                "band": band,
                "train_csv": str(train_csv),
                "test_rows": len(test),
                "test_active_rows": int(labels.sum()),
                "test_inactive_rows": int(len(test) - labels.sum()),
                "unique_test_fingerprints": len(unique_test_fps),
                "train_active_rows": active_rows,
                "unique_train_active_fingerprints": len(train_fps),
                "AUROC": auroc,
                "EF1%": ef1,
                "EF1%_top_n": n_top,
                "EF1%_active_in_top_n": active_top,
                "max_similarity_min": float(np.min(row_scores)),
                "max_similarity_mean": float(np.mean(row_scores)),
                "max_similarity_median": float(np.median(row_scores)),
                "max_similarity_max": float(np.max(row_scores)),
                "elapsed_seconds": elapsed,
                "ranked_csv": str(ranked_path),
            }
        )
        print(f"  AUROC={auroc:.6f}, EF1%={ef1:.6f}, elapsed={elapsed:.1f}s", flush=True)

    summary = pd.DataFrame(summary_rows)
    summary_path = args.output_dir / "metrics_summary.csv"
    summary.to_csv(summary_path, index=False, float_format="%.10g")

    metadata = {
        "test_csv": str(args.test_csv),
        "train_root": str(args.train_root),
        "output_dir": str(args.output_dir),
        "bands": [path.parent.name for path in band_files],
        "fingerprint": {
            "source": "precomputed Morgan column",
            "length_bits": FP_LENGTH,
            "similarity": "Tanimoto",
            "training_reference": "unique fingerprints among unified_bio_label == 1 rows",
        },
        "evaluation_unit": "each original test CSV row",
        "ranking": "descending max Tanimoto; stable original-row order breaks ties",
        "AUROC": "sklearn.metrics.roc_auc_score(molecule_label, max_tanimoto)",
        "EF1%": {
            "formula": "(active_in_top_n / n) / (total_active / total_rows)",
            "n": "max(1, int(total_rows * 0.01))",
        },
        "excluded_from_ranked_csv": ["Morgan"],
        "nearest_smiles_note": "Empty when the training CSV has no SMILES column; similarity uses Morgan only.",
        "python": sys.version,
    }
    metadata_path = args.output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")

    print(f"Wrote summary: {summary_path}", flush=True)
    print(summary[["band", "AUROC", "EF1%", "EF1%_top_n", "EF1%_active_in_top_n"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
