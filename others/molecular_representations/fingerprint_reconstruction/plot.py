"""Draw Figure S20 from the four full-width ZINC22 distributions. Run python plot.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
from matplotlib.colors import to_rgba
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reproduced"
MODELS = [
    ("LSAE1024", "LSAE", "#4C72B0"),
    ("PCA1024", "PCA", "#B8B8B8"),
    ("SVD1024", "Truncated SVD", "#9E9E9E"),
    ("RP1024", "RP", "#8C8C8C"),
]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 1, "axes.labelsize": 11, "axes.unicode_minus": True,
})


def density(values, upper_bound, bandwidth=None):
    # Full-cohort binned Gaussian KDE, reflected at the attainable upper bound.
    # Trim the outline at observed extrema. Recall uses a shared bandwidth in
    # percentage points to smooth the discrete hits/k values from short lists.
    counts, edges = np.histogram(values, bins=8192, range=(values.min(), upper_bound))
    assert counts.sum() == len(values)
    width = edges[1] - edges[0]
    if bandwidth is None:
        bandwidth = values.std(ddof=1) * len(values) ** (-0.2)
    sigma = bandwidth / width
    pad = int(np.ceil(4 * sigma)) + 1
    padded = np.pad(counts.astype(float), (pad, 0))
    smooth = gaussian_filter1d(padded, sigma, mode="reflect")[pad:]
    half_width = 0.4 * smooth / smooth.max()
    centers = (edges[1:] + edges[:-1]) / 2
    y = np.r_[values.min(), centers[centers < values.max()], values.max()]
    return y, np.interp(y, centers, half_width)


def draw(ax, position, color, outline, stats):
    y, half_width = outline
    ax.fill_betweenx(y, position - half_width, position + half_width,
                     facecolor=to_rgba(color, 0.75), edgecolor=to_rgba("black", 0.75),
                     linewidth=0.75)
    ax.bxp([stats], positions=[position], widths=0.18, manage_ticks=False,
           showfliers=False, showcaps=False, patch_artist=True,
           boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 0.8},
           medianprops={"color": "black", "linewidth": 1.3},
           whiskerprops={"color": "black", "linewidth": 0.8})


def main():
    OUT.mkdir(exist_ok=True)
    fig_auc, ax_auc = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
    fig_recall, ax_recall = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
    zoom = ax_auc.inset_axes([0.78, 0.15, 0.18, 0.32])
    plots = [("bit_AUROC", 0, ax_auc), ("top_k_recall", 100, ax_recall)]
    medians = {metric: [] for metric, _, _ in plots}
    ranges = {metric: [np.inf, -np.inf] for metric, _, _ in plots}

    for position, (model, name, color) in enumerate(MODELS, start=1):
        raw = np.load(ROOT / "data" / f"{model}.npz")
        for metric, upper, ax in plots:
            column = raw[metric]
            if column.shape != (1_000_000,) or not np.isfinite(column).all():
                raise ValueError(f"Invalid {model} distribution for {metric}")
            values = (column - 1) * 1000 if metric == "bit_AUROC" else column * 100
            outline = density(values, upper, bandwidth=0.8 if metric == "top_k_recall" else None)
            stats, = boxplot_stats(values)
            draw(ax, position, color, outline, stats)
            label = (f"{stats['med']:.3f}".replace("-", "−")
                     if metric == "bit_AUROC" else f"{stats['med']:.2f}%")
            medians[metric].append((position, stats["med"], label))
            limits = ranges[metric]
            limits[0] = min(limits[0], values.min())
            limits[1] = max(limits[1], values.max())
            if model == "RP1024" and metric == "bit_AUROC":
                draw(zoom, 1, color, outline, stats)

    zoom.set(xlim=(0.52, 1.48), ylim=(-0.405, 0.015), xticks=[1], xticklabels=["RP"],
             yticks=[-0.4, -0.2, 0])
    zoom.tick_params(labelsize=8, length=2.8, pad=2)
    ax_auc.set(ylabel="(Bit-AUROC − 1) × 1,000", ylim=(-87, 5), yticks=[-80, -60, -40, -20, 0])
    ax_recall.set(ylabel="Top-k recall (%)", ylim=(52, 102), yticks=[55, 65, 75, 85, 95, 100])
    ax_recall.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))

    for metric, _, ax in plots:
        ax.set_xlim(0.45, 4.76)
        ax.set_xticks(range(1, 5), [name for _, name, _ in MODELS])
        ax.tick_params(axis="x", length=3, pad=6, labelsize=10)
        ax.tick_params(axis="y", length=4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e7e7e7", lw=0.55)
        lo, hi = ranges[metric]
        for position, median, label in medians[metric]:
            ax.text(position + 0.12, median + 0.01 * (hi - lo), label,
                    ha="left", va="bottom", fontsize=10)
        stem = f"zinc22_1024_per_molecule_{metric.lower()}_violin"
        for ext in ("pdf", "svg", "png"):
            ax.figure.savefig(OUT / f"{stem}.{ext}", dpi=600, facecolor="white",
                              bbox_inches="tight", pad_inches=0.08)
        plt.close(ax.figure)


if __name__ == "__main__":
    main()
