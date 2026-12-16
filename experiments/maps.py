from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

dst = Path("results")
D = ["AIDS", "DHFR", "FRANKENSTEIN", "MSRC_21C", "PTC_FR"]
M = ["GraphRNN-S", "GDSS", "DiGress", "GruM", "Gnm", "ChungLu", "Switch", "Final"]
names = ["GraphRNN-S", "GDSS", "DiGress", "GruM", "G(n,m)", "Chung–Lu", "HH-switch", "SCOPE"]


def draw(prefix, fn, zh, control):
    folder = dst / ("zh" if zh else "en")
    folder.mkdir(exist_ok=True)

    def L(a, b):
        return b if zh else a

    x = pd.read_csv(dst / "embedding.csv")
    assert len(x) == 17454
    with mpl.rc_context(
        {
            "font.family": (["DejaVu Sans", "Microsoft YaHei"] if zh else ["DejaVu Sans"]),
            "svg.fonttype": "none",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(5, 4 if control else 5, figsize=(6.35, 7.65 if control else 6.43))
        fig.subplots_adjust(
            left=0.057,
            right=0.994,
            top=0.915 if control else 0.894,
            bottom=0.048 if control else 0.059,
            wspace=0.058,
            hspace=0.095,
        )
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    ls="",
                    marker="o",
                    markersize=4,
                    mfc="#2B617E",
                    mec="#2B617E",
                    label=L("Generated graph", "生成图"),
                ),
                Line2D(
                    [],
                    [],
                    ls="",
                    marker="x",
                    markersize=4,
                    mew=1,
                    color="#BA4918",
                    label=L("Test graph", "真实测试图"),
                ),
            ],
            loc="upper center",
            frameon=False,
            ncol=2,
            fontsize=8.5,
            handletextpad=0.35,
            columnspacing=2.5,
            bbox_to_anchor=(0.525, 0.999),
        )
        for r, d in enumerate(D):
            z = x[x.dataset == d]
            xx, yy = prefix + "1", prefix + "2"
            cent = (z[[xx, yy]].min() + z[[xx, yy]].max()) / 2
            span = (z[[xx, yy]].max() - z[[xx, yy]].min()).max() * 0.54
            for i, j in enumerate([4, 5, 6, 7] if control else [0, 1, 2, 3, 7]):
                ax = axes[r, i]
                ax.set_aspect("equal", adjustable="box")
                for side in ax.spines.values():
                    side.set_color("#BDCDD4")
                    side.set_linewidth(0.48)
                ax.set_facecolor("#F5F8FA" if j != 7 else "#EFF7F6")
                ax.set_xticks([])
                ax.set_yticks([])
                a = z[z.method == M[j]]
                real = z[z.method == "Reference"]
                ax.scatter(
                    a[xx],
                    a[yy],
                    s=4.7 if control else 4.1,
                    marker="o",
                    c="#24648A",
                    edgecolors="none",
                    alpha=0.56,
                )
                ax.scatter(
                    real[xx],
                    real[yy],
                    s=6 if control else 4.2,
                    marker="x",
                    c="#BF480E",
                    linewidths=0.56,
                    alpha=0.69,
                )
                ax.set_xlim(cent.iloc[0] - span, cent.iloc[0] + span)
                ax.set_ylim(cent.iloc[1] - span, cent.iloc[1] + span)
                if r == 0:
                    ax.set_title(names[j], color="#153C50", fontsize=7.4, weight="bold", pad=5)
                if i == 0:
                    ax.set_ylabel(d, fontsize=6.7, color="#153C50", labelpad=5, weight="bold")
        fig.text(
            0.525,
            0.015,
            ("t-SNE" if prefix == "TS" else "PCA")
            + L(
                "    /    Shared coordinates within each row    ·    384 outputs per panel",
                "   /   每行共享坐标系    ·    每个面板含 384 张生成图",
            ),
            ha="center",
            fontsize=7.4,
            color="#385368",
        )
        fig.savefig(
            folder / (fn + ".pdf"),
            metadata={
                "Title": fn,
                "Subject": "Thirteen standardized graph statistics. One fit per dataset. Same fit for both method groups.",
            },
        )
        fig.savefig(folder / (fn + ".png"), dpi=112)
        fig.savefig(folder / (fn + ".svg"))
        plt.close(fig)


if __name__ == "__main__":
    import sys

    zh = "--zh" in sys.argv
    draw("TS", "features_tsne", zh, False)
    draw("TS", "controls_tsne", zh, True)
    draw("PC", "features_pca", zh, False)
