from shared import OUT, PROGRAMS, THRESHOLDS, np, prepare_output, read, write

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "pdf.fonttype":42, "svg.fonttype":"none",
                     "axes.labelcolor":"#152739", "text.color":"#152739",
                     "xtick.color":"#152739", "ytick.color":"#152739"})
STYLES = {1000:("#616a75", "s"), 10000:("#00727c", "D"), 100000:("#9a3c2f", "o")}
LABELS = {1000:"1,000 draws", 10000:"10,000 draws", 100000:"100,000 draws"}


def save(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"figures/{stem}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


def real():
    data = read(OUT / "05_permutation_resolution_comparison.tsv")
    write(data, OUT / "source_data/Figure_A1_PC_resolution.tsv")
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(top=.82, bottom=.16, left=.11, right=.97, hspace=.36, wspace=.12)
    fig.text(.11, .952, "Patient-level support across matched-background draw counts", size=16, weight="bold")
    fig.text(.11, .905, "GSE199654  /  14 enrolled, 10 evaluable  /  seven-program Holm adjustment", size=10)
    for i, size in enumerate([50, 100]):
        for j, u in enumerate(THRESHOLDS):
            ax = axes[i, j]
            ax.set_title(f"Top{size}  ·  PC{u} (at least {u} patients)", loc="left", weight="bold", pad=8)
            ax.axvspan(.0003, .05, color="#e8f1f0", zorder=-1)
            ax.axvline(.05, color="#283d54", ls="--", lw=1)
            ax.grid(axis="y", color="#e5e9ec", lw=.6)
            for shift, B in zip([-.22, 0, .22], STYLES):
                subset = data[(data.signature_size == size) & (data.u == u) & (data.B == B)]
                if subset.empty:
                    continue
                subset = subset.set_index("program").loc[PROGRAMS]
                color, symbol = STYLES[B]
                ax.scatter(subset.Holm_P, np.arange(7)+shift, s=32, marker=symbol, facecolors=color,
                           edgecolor="white", linewidth=.35, zorder=3)
            ax.set_xscale("log")
            ax.set_xlim(.00035, 1.12)
            ax.set_ylim(6.6, -.6)
            ax.set_yticks(np.arange(7), PROGRAMS)
            if i == 1:
                ax.set_xlabel("Holm-adjusted P (log scale)", labelpad=7)
    fig.legend(handles=[Line2D([], [], marker=m, color=c, ls="none", label=LABELS[b])
                        for b, (c, m) in STYLES.items() if b in data.B.unique()],
               loc="lower left", bbox_to_anchor=(.105, .035), ncol=3, frameon=False)
    save(fig, "Figure_A1_PC_resolution")


def simulation():
    data = read(OUT / "06_simulation_power_comparison.tsv")
    standard = data[(data.scope == "STANDARD_SCOPE") & (data.u == 8) & data.B.isin(STYLES) &
                    (data.rule == "PC_HOLM")]
    source = standard[((standard.program.isin(["BROAD", "WEAK_BROAD"])) & standard.truth_target) |
                      ((standard.program == "FOCAL") & ~standard.truth_target)]
    write(source, OUT / "source_data/Figure_A2_simulation_power.tsv")
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 4.2), sharey=True)
    fig.subplots_adjust(top=.73, bottom=.23, left=.08, right=.98, wspace=.13)
    fig.text(.08, .93, "Majority-test operating characteristics in 480 simulated cohorts", size=16, weight="bold")
    fig.text(.08, .85, "Reference measurement  /  14 enrolled per cohort  /  points and 95% Wilson intervals", size=10)
    mechanisms = ["GAMMA_EXOGENOUS", "LOGNORMAL_ENDOGENOUS", "LOGNORMAL_EXOGENOUS"]
    names = ["Gamma, exogenous", "Lognormal, endogenous", "Lognormal, exogenous"]
    panels = [("BROAD", "Moderate widespread activity"), ("WEAK_BROAD", "Weak widespread activity"),
              ("FOCAL", "Focal activity without a majority")]
    for ax, (program, title) in zip(axes, panels):
        ax.set_title(title, size=10.5, weight="bold", pad=9)
        ax.set_ylim(-.018, .435)
        ax.set_xlim(-.5, 2.5)
        ax.set_yticks(np.arange(0, .41, .1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#e5e9ec", lw=.7)
        ax.set_xticks(range(3), [name.replace(", ", "\n") for name in names], fontsize=8)
        ax.axhline(0, color="#b9c6cd", linewidth=.7)
        for shift, (B, (color, symbol)) in zip([-.22, 0, .22], STYLES.items()):
            subset = source[source.program.eq(program) & source.B.eq(B)].set_index("mechanism")
            if subset.empty:
                continue
            rows = subset.loc[mechanisms]
            p = rows.proportion.to_numpy()
            lo = np.maximum(0., p - rows.Wilson_95_low.to_numpy())
            hi = np.maximum(0., rows.Wilson_95_high.to_numpy() - p)
            ax.errorbar(np.arange(3)+shift, p, yerr=(lo, hi), fmt=symbol, color=color, capsize=3,
                        markersize=5, elinewidth=1.1, linestyle="none")
        for i, n in enumerate(source[source.program.eq(program) & source.B.eq(1000)].set_index(
                "mechanism").loc[mechanisms].worlds):
            ax.text(i, .403, f"n={n}", color="#435368", ha="center", size=8)
    axes[0].set_ylabel("Worlds with a PC8 call")
    fig.legend(handles=[Line2D([], [], marker=m, color=c, ls="none", label=LABELS[b])
                        for b, (c, m) in STYLES.items() if b in source.B.unique()],
               loc="lower left", bbox_to_anchor=(.075, .04), ncol=3, frameon=False)
    save(fig, "Figure_A2_simulation_power")


if __name__ == "__main__":
    prepare_output()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    real()
    simulation()
