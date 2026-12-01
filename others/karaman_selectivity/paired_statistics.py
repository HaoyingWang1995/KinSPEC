"""Calculate paired statistics for all 38 drugs and draw the four Figure 5 panels."""

from decimal import Context, ROUND_DOWN
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests
from paths import DATA, MET, OUT, np, pd, read

CTX = Context(prec=15, rounding=ROUND_DOWN)
models = [
    "KinSPEC",
    "HitScreen",
    "PSICHIC",
    "MolTrans",
    "TransformerCPI",
    "KinSPEC_LTS",
]

colors = {
    "KinSPEC": "#4C72B0",
    "HitScreen": "#B8B8B8",
    "PSICHIC": "#9E9E9E",
    "MolTrans": "#8C8C8C",
    "TransformerCPI": "#7A7A7A",
    "KinSPEC_LTS": "#6E6E6E",
}

# The four baseline comparisons form an m=4 family; the separate LTS comparison forms an m=1 family
BASELINE_CMPS = [
    ("KinSPEC", "HitScreen"),
    ("KinSPEC", "PSICHIC"),
    ("KinSPEC", "MolTrans"),
    ("KinSPEC", "TransformerCPI"),
]
LTS_CMP = ("KinSPEC_LTS", "KinSPEC")
comparisons = BASELINE_CMPS + [LTS_CMP]

N_BOOT = 10000
SEED = 20251005
ALPHA = 0.05


def p_to_stars(p):
    if p < 1e-4:
        return "****"
    elif p < 1e-3:
        return "***"
    elif p < 1e-2:
        return "**"
    elif p < 5e-2:
        return "*"
    else:
        return "ns"


def rank_biserial(diff):
    """Matched-pairs rank-biserial correlation (W+ - W-)/(W+ + W-); zeros dropped."""
    d = np.asarray(diff, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return np.nan
    r = rankdata(np.abs(d))
    w_pos, w_neg = r[d > 0].sum(), r[d < 0].sum()
    total = w_pos + w_neg
    return (w_pos - w_neg) / total if total else np.nan


def excel_value(x):
    return float(CTX.create_decimal(str(x)))


def bootstrap_rb(b, empty_value):
    # Vectorize the original average-rank calculation, dropping zero differences within each draw.
    nz = b != 0
    ranks = (rankdata(np.abs(b), axis=1) - np.sum(~nz, axis=1)[:, None]) * nz
    den = ranks.sum(axis=1)
    return np.divide(
        (ranks * np.sign(b)).sum(axis=1),
        den,
        out=np.full(len(b), empty_value, dtype=float),
        where=den != 0,
    )


def boot_ci(d, fn, n_boot=10000, alpha=0.05, seed=20251005):
    b = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))]
    stat = np.median(b, axis=1) if fn == np.median else bootstrap_rb(b, np.nan)
    return np.nanpercentile(stat, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def analyse(df, metric):
    """Two-sided Wilcoxon; Holm over the 4 baseline comparisons, LTS left uncorrected."""
    rows, p_raw_family = [], []

    for m1, m2 in comparisons:
        diff = df[m1].to_numpy(float) - df[m2].to_numpy(float)
        in_family = (m1, m2) in BASELINE_CMPS

        if np.all(diff == 0):
            p, med, med_lo, med_hi = 1.0, 0.0, 0.0, 0.0
            r_rb = rrb_lo = rrb_hi = np.nan
            win = 0.5
        else:
            p = wilcoxon(diff, zero_method="pratt", alternative="two-sided").pvalue
            med = float(np.median(diff))
            med_lo, med_hi = boot_ci(diff, np.median)
            r_rb = rank_biserial(diff)
            rrb_lo, rrb_hi = boot_ci(diff, rank_biserial)
            win = float(np.mean(diff > 0))

        if in_family:
            p_raw_family.append(p)

        rows.append(
            {
                "metric": metric,
                "Comparison": f"{m1} vs {m2}",
                "n": int(diff.size),
                "ΔMedian": med,
                "95% CI lower": med_lo,
                "95% CI upper": med_hi,
                "r_rb": r_rb,
                "r_rb CI lower": rrb_lo,
                "r_rb CI upper": rrb_hi,
                "Win%": win,
                "p_raw": p,
                "holm_family": in_family,
            }
        )

    # Apply Holm-Bonferroni correction within the four-baseline comparison family (m=4)
    _, p_adj, _, _ = multipletests(p_raw_family, method="holm")
    it = iter(p_adj)
    for r in rows:
        if r["holm_family"]:
            r["p_holm"] = float(next(it))
            r["p_used"] = r["p_holm"]
        else:
            r["p_holm"] = (
                np.nan
            )  # This comparison forms its own m=1 family, so Holm equals p_raw
            r["p_used"] = r["p_raw"]
        r["stars"] = p_to_stars(r["p_used"])
    return rows


def add_sig_line(ax, x1, x2, y, h, text, dashed=False):
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        lw=1.0,
        c="black",
        ls="--" if dashed else "-",
    )
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", fontsize=10)


def draw(ax, df, metric, stats_rows):
    data = [df[m].to_numpy(float) for m in models]
    positions = np.arange(1, len(models) + 1)

    parts = ax.violinplot(
        data,
        positions=positions,
        widths=0.8,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(colors[models[i]])
        body.set_edgecolor("black")
        body.set_linewidth(0.8)
        body.set_alpha(0.75)

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.18,
        patch_artist=True,
        showfliers=False,
        showcaps=False,
        medianprops=dict(color="black", linewidth=1.3),
        whiskerprops=dict(color="black", linewidth=0.8),
        capprops=dict(color="black", linewidth=0.8),
        boxprops=dict(edgecolor="black", linewidth=0.8),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_alpha(0.95)

    data_min = min(d.min() for d in data)
    data_max = max(d.max() for d in data)
    rng = data_max - data_min

    for pos, d in zip(positions, data):
        med = float(np.median(d))
        ax.text(
            pos + 0.12,
            med + 0.01 * rng,
            f"{med:.3f}",
            ha="left",
            va="bottom",
            fontsize=10,
        )

    by_cmp = {r["Comparison"]: r for r in stats_rows}
    model_to_pos = {m: i + 1 for i, m in enumerate(models)}
    line_start = data_max + 0.04 * rng
    step, h = 0.085 * rng, 0.028 * rng

    for idx, (m1, m2) in enumerate(comparisons):
        r = by_cmp[f"{m1} vs {m2}"]
        # The dashed divider distinguishes test families; omit an additional dagger marker
        add_sig_line(
            ax,
            model_to_pos[m1],
            model_to_pos[m2],
            line_start + idx * step,
            h,
            r["stars"],
            dashed=not r["holm_family"],
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=11)
    ax.set_ylabel(f"Per-molecule {metric}", fontsize=12)
    ax.set_title(f"Karaman kinase selectivity test (n={len(df)})", fontsize=13, pad=10)
    ax.set_ylim(
        bottom=data_min - 0.04 * rng,
        top=line_start + (len(comparisons) - 1) * step + h + 0.09 * rng,
    )

    ticks = [
        t
        for t in ax.get_yticks()
        if data_min - 0.04 * rng <= t <= data_max + 0.01 * rng
    ]
    ax.set_yticks(ticks)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="both", width=1.0, length=4)


def figure5():
    means = read(OUT / "per_drug.csv")
    # The five CV means went through Excel's 15-digit representation. The LTS values
    # went through the default CSV parser before the paired tests in the original figure.
    lts = (
        pd.read_csv(OUT / "per_drug.csv")
        .query("model=='KinSPEC_LTS'")
        .set_index("molecule_name")
    )
    meta = means.query("model=='KinSPEC'").set_index("molecule_name")[
        ["n_active", "group"]
    ]
    order = meta.sort_values("n_active", kind="stable").index
    plot, tests = [], []
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.6), layout="constrained")
    for k, ax, letter in zip(MET, axes.flat, "ABCD"):
        a = means.pivot(index="molecule_name", columns="model", values=k)[models]
        for m in models[:-1]:
            a[m] = a[m].map(excel_value)
        a["KinSPEC_LTS"] = lts[k]
        a = a.join(meta).loc[order]
        assert len(a) == 38 and a[models].notna().all().all()
        rows = analyse(a, k)
        tests.extend(rows)
        draw(ax, a, k, rows)
        ax.text(
            -0.09, 1.045, letter, transform=ax.transAxes, fontsize=17, fontweight="bold"
        )
        frame = a.reset_index()
        frame.insert(0, "metric", k)
        plot.append(frame)
    fig.savefig(OUT / "Figure5.pdf", bbox_inches="tight")
    plt.close(fig)
    plot = pd.concat(plot, ignore_index=True)
    plot.to_csv(OUT / "plot_data.csv", index=False)
    plot.groupby("metric", sort=False)[models].median().to_csv(
        OUT / "figure5_medians.csv"
    )
    pd.DataFrame(tests).to_csv(OUT / "primary_stats.csv", index=False)


def prior_comparisons():
    values = read(OUT / "prior_per_drug.csv")
    # Resume the recorded PCG64 stream at the start of the published four intervals.
    # Each bootstrap draw resamples whole drugs and retains the LTS/prior pairing.
    rng = np.random.default_rng()
    rng.bit_generator.state = json.loads(
        (DATA / "prior_bootstrap_state.json").read_text()
    )
    rows = []
    for k in MET:
        group = values[values.metric == k]
        assert len(group) == group.molecule_name.nunique() == 38
        delta = group.difference.to_numpy()
        draws = rng.choice(delta, size=(10000, len(delta)), replace=True)
        lo, hi = np.quantile(np.median(draws, axis=1), [0.025, 0.975])
        rlo, rhi = np.quantile(bootstrap_rb(draws, 0.0), [0.025, 0.975])
        p = wilcoxon(
            delta,
            zero_method="wilcox",
            correction=False,
            method="approx",
            alternative="two-sided",
        ).pvalue
        rows.append(
            dict(
                metric=k,
                Comparison="KinSPEC_LTS vs kinase active ratio",
                n=len(group),
                targets=group.targets.iloc[0],
                **{
                    "ΔMedian": np.median(delta),
                    "95% CI lower": lo,
                    "95% CI upper": hi,
                    "r_rb": rank_biserial(delta),
                    "r_rb CI lower": rlo,
                    "r_rb CI upper": rhi,
                    "Win%": np.mean(delta > 0),
                    "p_raw": p,
                },
            )
        )
    table = pd.DataFrame(rows)
    table["p_holm"] = multipletests(table.p_raw, method="holm")[1]
    table["stars"] = table.p_holm.map(p_to_stars)
    table.to_csv(OUT / "prior_stats.csv", index=False)


if __name__ == "__main__":
    figure5()
    prior_comparisons()
