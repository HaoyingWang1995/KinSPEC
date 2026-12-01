"""Evaluate the two full-pool classifiers (S17) and the 269-target prior (S20)."""

import copy
from sklearn.metrics import roc_auc_score
from paths import MET, OUT, lts_prior, np, panel, pd, scores

ORDER = ["all_pairs", "concordant", "conflict", "prior_tie"]


def bedroc(y, s, a):
    y = np.asarray(y)
    N = len(y)
    na = int(y.sum())
    r = np.arange(1, N + 1)[y[np.argsort(s)[::-1]] == 1]
    x = (r - 0.5) / N
    C = (1 - np.exp(-a)) / a
    rie = np.mean(np.exp(-a * x)) / C
    rmax = np.mean(np.exp(-a * ((np.arange(1, na + 1) - 0.5) / N))) / C
    rmin = np.mean(np.exp(-a * ((np.arange(N - na + 1, N + 1) - 0.5) / N))) / C
    return (rie - rmin) / (rmax - rmin)


def pair_classes(prior_margin, model_margin):
    return {
        "conflict": prior_margin < 0,
        "concordant": prior_margin > 0,
        "prior_tie": prior_margin == 0,
    }, (model_margin > 0).astype(float) + 0.5 * (model_margin == 0)


def bootstrap_mean(values, rng, repetitions):
    values = np.asarray(values, dtype=float)
    means = np.mean(
        rng.choice(values, size=(repetitions, len(values)), replace=True), axis=1
    )
    return np.quantile(means, [0.025, 0.975])


def calculate(data, phase):
    rows = []
    conflicts = []
    auc = []
    for name, g in data.groupby("molecule_name", sort=True):
        y = g[phase + "_label"]
        a = g[y == 1]
        b = g[y == 0]
        # Every active target crossed with every inactive target of this drug.
        pm = np.subtract.outer(
            a.training_activity_rate.to_numpy(), b.training_activity_rate.to_numpy()
        )
        mm = np.subtract.outer(a.score.to_numpy(), b.score.to_numpy())
        masks, lts_credit = pair_classes(pm, mm)
        prior_credit = (pm > 0).astype(float) + 0.5 * (pm == 0)
        assert sum(int(mask.sum()) for mask in masks.values()) == len(a) * len(b)
        masks["all_pairs"] = np.ones(pm.shape, dtype=bool)
        for category in ORDER:
            mask = masks[category]
            n = int(mask.sum())
            correct = int((mm[mask] > 0).sum())
            ties = int((mm[mask] == 0).sum())
            wrong = int((mm[mask] < 0).sum())
            assert correct + ties + wrong == n
            rows.append(
                dict(
                    molecule_name=name,
                    category=category,
                    n_targets=len(g),
                    n_active=len(a),
                    n_inactive=len(b),
                    n_pairs=n,
                    correct=correct,
                    ties=ties,
                    reversed=wrong,
                    model_accuracy=lts_credit[mask].mean() if n else np.nan,
                    prior_correct=int((pm[mask] > 0).sum()),
                    prior_ties=int((pm[mask] == 0).sum()),
                    prior_reversed=int((pm[mask] < 0).sum()),
                    baseline_accuracy=prior_credit[mask].mean() if n else np.nan,
                    strict_correct_rate=correct / n if n else np.nan,
                )
            )
        if len(a) and len(b):
            auc.append(
                dict(
                    molecule_name=name,
                    LTS=roc_auc_score(y, g.score),
                    prior=roc_auc_score(y, g.training_activity_rate),
                )
            )
        i, j = np.where(masks["conflict"])
        conflicts.append(
            pd.DataFrame(
                dict(
                    molecule_name=name,
                    active_target=a.UniProt_ID.to_numpy()[i],
                    inactive_target=b.UniProt_ID.to_numpy()[j],
                    prior_margin=pm[i, j],
                    LTS_margin=mm[i, j],
                    LTS_credit=lts_credit[i, j],
                )
            )
        )
    dr = pd.DataFrame(rows)
    dr.to_csv(OUT / ("S20_per_drug_category.csv"), index=False)
    pd.concat(conflicts, ignore_index=True).to_csv(
        OUT / ("S20_conflict_pairs.csv.gz"), index=False
    )
    ac = dr[(dr.category == "all_pairs") & (dr.n_pairs > 0)].merge(
        pd.DataFrame(auc), on="molecule_name", validate="one_to_one"
    )
    ac["local_LTS_error"] = abs(ac.model_accuracy - ac.LTS)
    ac["local_prior_error"] = abs(ac.baseline_accuracy - ac.prior)
    np.testing.assert_allclose(ac.model_accuracy, ac.LTS, atol=1e-12)
    np.testing.assert_allclose(ac.baseline_accuracy, ac.prior, atol=1e-12)
    return dr


def bootstrap(dr, omitted, phase, meta):
    rng = np.random.default_rng(meta["seed"])
    reps = meta["bootstrap_repetitions"]
    assert reps == 10000 and meta["tie_credit"] == 0.5
    # Original summary visits the four legacy scope groups before the observed scope.
    # Advance the RNG by matching their draw shapes, without giving missing IDs any score.
    # Legacy prior-ties only acquire a new pair if both excluded IDs have opposite labels.
    missing = omitted.groupby("molecule_name")[phase + "_label"].agg(["sum", "size"])
    result = []
    for cat in ORDER:
        sub = dr[dr.category == cat].set_index("molecule_name").sort_index()
        ma = missing["sum"]
        mi = missing["size"] - ma
        exists = {
            "all_pairs": (sub.n_active + ma > 0) & (sub.n_inactive + mi > 0),
            "concordant": (sub.n_pairs > 0) | ((sub.n_active > 0) & (mi > 0)),
            "conflict": (sub.n_pairs > 0) | ((ma > 0) & (sub.n_inactive > 0)),
            "prior_tie": (sub.n_pairs > 0) | ((ma > 0) & (mi > 0)),
        }[cat]
        names = sub.index[exists].tolist()
        for statistic in ["model_accuracy", "paired_difference"]:
            rng.integers(0, len(names), size=(reps, len(names)))
    for cat in ORDER:
        s = dr[(dr.category == cat) & (dr.n_pairs > 0)].sort_values("molecule_name")
        # Reuse exactly the model-accuracy draw indices for the strict-rate CI.
        same_draws = copy.deepcopy(rng)
        lo, hi = bootstrap_mean(s.model_accuracy, rng, reps)
        sl, sh = bootstrap_mean(s.strict_correct_rate, same_draws, reps)
        diff = s.model_accuracy - s.baseline_accuracy
        dl, dh = bootstrap_mean(diff, rng, reps)
        result.append(
            dict(
                labels=phase,
                category=cat,
                n_molecules=len(s),
                kinase_pairs=int(s.n_pairs.sum()),
                model_accuracy=s.model_accuracy.mean(),
                ci_low=lo,
                ci_high=hi,
                prior_accuracy=s.baseline_accuracy.mean(),
                mean_difference=diff.mean(),
                difference_ci_low=dl,
                difference_ci_high=dh,
                strict_correct_rate=s.strict_correct_rate.mean(),
                strict_ci_low=sl,
                strict_ci_high=sh,
                correct_pairs=int(s.correct.sum()),
                model_ties=int(s.ties.sum()),
                reversed_pairs=int(s.reversed.sum()),
            )
        )
    return pd.DataFrame(result)


def main():
    rule = "lt1000"
    frame = panel()
    df = scores("full_pool_scores.csv.gz").sort_values("old_row_1based", kind="stable")
    assert not df.duplicated(["model", "molecule_name", "UniProt_ID"]).any()
    rows = []
    for (model, name), g in df.groupby(["model", "molecule_name"], sort=True):
        scores32 = g.score.to_numpy(dtype=np.float32)
        y = g.lt1000_label.to_numpy()
        assert len(y) == 271 and len(np.unique(y)) == 2
        rows.append(
            dict(
                molecule_name=name,
                model=model,
                n_targets=len(y),
                n_active=int(y.sum()),
                AUROC=roc_auc_score(y, scores32),
                BEDROC20=bedroc(y, scores32, 20.0),
            )
        )
    drug = pd.DataFrame(rows)
    wide = drug.pivot(
        index=["molecule_name", "n_targets", "n_active"],
        columns="model",
        values=["AUROC", "BEDROC20"],
    )
    wide.columns = [a + " " + b for a, b in wide.columns]
    wide.reset_index().to_csv(OUT / ("S17_per_drug.csv"), index=False)
    means = drug.groupby("model")[["AUROC", "BEDROC20"]].mean()
    n = drug.groupby("model").AUROC.count()
    assert n.eq(38).all()
    rows = []
    for k, metric in [
        ("AUROC", "AUROC, per compound"),
        ("BEDROC20", "BEDROC alpha = 20, per compound"),
    ]:
        a, b = means.loc["Raw PSM", k], means.loc["MCA", k]
        rows.append(
            {
                "labels": rule,
                "n_compounds": int(n.iloc[0]),
                "Dataset": "Karaman",
                "Metric": metric,
                "Raw PSM": a,
                "MCA": b,
                "Difference": b - a,
            }
        )
    pd.DataFrame(rows).to_csv(OUT / ("S17.csv"), index=False)
    observed = lts_prior()
    omitted = frame[~frame.UniProt_ID.isin(observed.UniProt_ID)]
    assert len(observed) == 10222 and len(omitted) == 76
    detail = calculate(observed, rule)
    report = bootstrap(
        detail,
        omitted,
        rule,
        dict(seed=20260923, bootstrap_repetitions=10000, tie_credit=0.5),
    )
    report.to_csv(OUT / "S20.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
