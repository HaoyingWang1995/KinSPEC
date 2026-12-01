"""Compute the five-fold drug metrics and compare LTS with the training prior."""

from sklearn.metrics import roc_auc_score
from rdkit.ML.Scoring.Scoring import CalcBEDROC
from paths import KEY, MET, OUT, lts_prior, np, pd, scores


def evaluate(y, scores):
    y = np.asarray(y, dtype=int)
    if y.min() == y.max():
        return [np.nan] * 4
    ranked = y[np.argsort(-np.asarray(scores), kind="stable")]
    hits = int(ranked[:10].sum())
    return [
        roc_auc_score(y, scores),
        CalcBEDROC([[1.0, int(i)] for i in ranked], 1, 20.0),
        hits / 10,
        hits / int(y.sum()),
    ]


def grp(n):
    """Describe the number of active targets for each compound."""
    if n == 0:
        return "no_active_targets"
    if n < 15:
        return "selective"
    if n < 30:
        return "moderate"
    if n < 94:
        return "promiscuous"
    return "94_or_more_active_targets"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = scores("figure5_scores.csv.gz")
    assert not data.duplicated(["model", "fold", *KEY]).any()
    assert data.lt1000_label.notna().all()
    rows = []
    for (model, fold, name), g in data.groupby(
        ["model", "fold", "molecule_name"], sort=False
    ):
        y = g.lt1000_label
        assert len(g) == 271 and y.nunique() == 2
        rows.append(
            dict(
                model=model,
                fold=fold,
                molecule_name=name,
                n_targets=len(g),
                n_active=int(y.sum()),
                group=grp(y.sum()),
                **dict(zip(MET, evaluate(y, g.score)))
            )
        )
    folds = pd.DataFrame(rows)
    means = folds.groupby(
        ["model", "molecule_name", "n_targets", "n_active", "group"],
        sort=False,
        as_index=False,
    )[MET].mean()
    assert len(folds) == 988 and len(means) == 228 and means[MET].notna().all().all()
    folds.to_csv(OUT / ("per_fold_per_drug.csv"), index=False)
    means.to_csv(OUT / ("per_drug.csv"), index=False)
    rows = []
    for name, g in lts_prior().groupby("molecule_name", sort=False):
        y = g.lt1000_label
        assert len(g) == 269 and y.nunique() == 2
        for k, x, z in zip(
            MET, evaluate(y, g.score), evaluate(y, g.training_activity_rate)
        ):
            rows.append(
                dict(
                    targets=len(y),
                    molecule_name=name,
                    metric=k,
                    LTS=x,
                    prior=z,
                    difference=x - z,
                    n_active=int(y.sum()),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / ("prior_per_drug.csv"), index=False)


if __name__ == "__main__":
    main()
