"""Rebuild S32A–C from full-width reconstruction totals, coverage and frozen pair scores.

Run from the repository root: python others/lsae_sensitivity/reproduce.py
The raw-data workflows are encoder.py (training, D95 and reconstruction) and
full_pool.py (classifier training and online-encoder inference).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from screening_statistics import holm, rank_metrics, test_differences

ROOT = Path(__file__).resolve().parent
REFERENCE = "published_full_pool"
METRICS = ["AUROC", "EF1", "EF5"]
PAIR = ["pair_id", "molecule_id", "original_id", "uniprot_id", "label"]


def reconstruction(variants):
    data = pd.read_csv(
        ROOT / "data/reconstruction_totals.csv", float_precision="round_trip"
    ).set_index("config_id")
    assert data.index.is_unique and set(data.index) == set(variants)
    assert (
        data.representation.eq("full_1024").all()
        and data.n_bits.eq(data.n_molecules * 4096).all()
    )
    data["rmse"] = np.sqrt(data.sse / data.n_bits)
    data["bit1_rmse"] = np.sqrt(data.bit1_sse / data.n_ones)
    data["precision"] = data.tp / (data.tp + data.fp)
    data["recall"] = data.tp / (data.tp + data.fn)
    coverage = []
    for cid in variants:
        folder = ROOT / "data/coverage" / cid
        contributions = pd.read_csv(folder / "contributions.csv")
        kept = np.load(folder / "retained_indices.npy")
        width = np.searchsorted(contributions.cumulative_share, 0.95) + 1
        np.testing.assert_array_equal(
            kept, contributions.latent_index.to_numpy()[:width]
        )
        info = json.loads((folder / "latent.json").read_text())
        assert len(kept) == info["global_D95"]
        coverage.append(dict(config_id=cid, **variants[cid], **info))
    activations = pd.read_csv(ROOT / "data/activation.csv").set_index("config_id")
    return (
        data.join(pd.DataFrame(coverage).set_index("config_id"))
        .join(activations.drop(columns=["cohort", "n_molecules"]))
        .reset_index()
    )


def calculate(config, scores):
    y = scores.label.to_numpy()
    s = scores.score.to_numpy()
    n = len(y)
    actives = int(y.sum())
    pooled = rank_metrics(y, s)
    k = max(1, int(n * 0.5 / 100))
    top_half = int(y[np.argsort(s)[::-1][:k]].sum())
    overall = dict(
        config_id=config,
        pooled_AUROC=pooled["AUROC"],
        pooled_EF0_5pct=(top_half / k) / (actives / n),
        pooled_EF1pct=pooled["EF1"],
    )
    groups = []
    for kinase, group in scores.groupby("uniprot_id", sort=True):
        values = rank_metrics(group.label.to_numpy(), group.score.to_numpy())
        assert 0 < values["n_active"] < values["n_pairs"]
        groups.append(
            dict(
                uniprot_id=kinase,
                **{k: values[k] for k in ["n_pairs", "n_active", *METRICS]},
            )
        )
    target = pd.DataFrame(groups).set_index("uniprot_id")
    assert (
        len(target) == 34
        and target.n_pairs.sum() == 49706
        and target.n_active.sum() == 1198
    )
    for metric in METRICS:
        overall["target_median_" + metric] = target[metric].median()
    return overall, target


def table_panels(out, reconstruction, performance, tests):
    """Write the three panels with the precision and column order used in Table S32."""

    def display_name(cid):
        if cid in {"baseline", REFERENCE}:
            return "Original KinSPEC"
        group, level = cid.split("_")
        return (
            {
                "sparse": "Sparsity",
                "balance": "Decoder balance",
                "spec": "Specialisation",
            }[group]
            + " "
            + level
        )

    a = reconstruction.set_index("config_id")[
        ["global_D95", "rmse", "bit1_rmse", "precision", "recall"]
    ].copy()
    a.columns = ["Top 95% dimensions", "RMSE", "Bit=1 RMSE", "Precision", "Recall"]
    b = performance.set_index("config_id")[
        [
            "pooled_AUROC",
            "pooled_EF0_5pct",
            "pooled_EF1pct",
            "target_median_AUROC",
            "target_median_EF1",
            "target_median_EF5",
        ]
    ].copy()
    b.columns = [
        "Pooled AUROC",
        "Pooled EF0.5%",
        "Pooled EF1%",
        "Median per-kinase AUROC",
        "Median per-kinase EF1%",
        "Median per-kinase EF5%",
    ]
    c = tests.pivot(
        index="variant", columns="metric", values=["p_two_sided_raw", "p_holm_27"]
    )
    c = c.loc[
        tests.variant.drop_duplicates(),
        [(p, m) for m in METRICS for p in ["p_two_sided_raw", "p_holm_27"]],
    ]
    c.columns = [
        m
        + ("%" if m.startswith("EF") else "")
        + (" raw p-value" if p == "p_two_sided_raw" else " Holm p-value")
        for p, m in c.columns
    ]
    for letter, frame in zip("ABC", (a, b, c)):
        frame.index = frame.index.map(display_name)
        frame.index.name = (
            "Configuration"
            if letter != "C"
            else "Variant compared with original KinSPEC"
        )
        frame.to_csv(out / f"Table_S32{letter}.csv", float_format="%.4f")


def main(out):
    variants = json.loads((ROOT / "config/variants.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    reconstruction_data = reconstruction(variants)
    reconstruction_data.to_csv(out / "S32A.csv", index=False)
    tests, descriptions, targets = [], [], []
    for cid in variants:
        tag = REFERENCE if cid == "baseline" else cid
        scores = pd.read_csv(
            ROOT / "data/predictions" / (tag + ".csv.gz"),
            dtype={k: str for k in PAIR[1:4]},
            keep_default_na=False,
            float_precision="round_trip",
        )
        assert scores.config_id.eq(tag).all() and scores.pair_id.is_unique
        assert (
            scores.pair_id.is_monotonic_increasing and scores.score.between(0, 1).all()
        )
        assert scores.label.isin([0, 1]).all()
        totals, target = calculate(tag, scores)
        if cid == "baseline":
            reference, cohort = target, scores[PAIR]
        else:
            pd.testing.assert_frame_equal(scores[PAIR], cohort)
            pd.testing.assert_index_equal(target.index, reference.index)
            for metric in METRICS:
                delta = (target[metric] - reference[metric]).to_numpy()
                stats = test_differences(delta)
                tests.append(
                    dict(
                        reference=REFERENCE,
                        variant=tag,
                        metric=metric,
                        n_paired_targets=len(delta),
                        reference_median=reference[metric].median(),
                        variant_median=target[metric].median(),
                        **stats,
                    )
                )
                totals["p_two_sided_" + metric] = stats["p_two_sided_raw"]
        descriptions.append(totals)
        targets.append(target.reset_index().assign(config_id=tag))
    tests = pd.DataFrame(tests)
    assert len(tests) == (len(variants) - 1) * len(METRICS)
    tests["p_holm_27"] = holm(tests.p_two_sided_raw)
    tests.to_csv(out / "S32C.csv", index=False)
    performance = pd.DataFrame(descriptions)
    performance.to_csv(out / "S32B.csv", index=False)
    table_panels(out, reconstruction_data, performance, tests)
    pd.concat(targets)[
        ["config_id", "uniprot_id", "n_pairs", "n_active", *METRICS]
    ].to_csv(out / "per_target.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced")
    main(parser.parse_args().out)
