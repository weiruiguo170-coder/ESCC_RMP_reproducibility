"""Build the three publication figures from the Experiment C source tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from analysis import OUT

FIG = OUT / "figures"
BLUE = "#176585"
INK = "#20313b"
GRAY = "#59707e"
LIGHT = "#dce8ee"
GOLD = "#b06b1c"
BASE = "#f2f5f6"
PROGRAMS = [f"C{i:02d}" for i in range(1, 8)]


def load(name):
    return pd.read_csv(OUT / name, sep="\t")


def axis(ax, panel, title):
    ax.set_title(f"{panel}   {title}", loc="left", fontsize=11, weight="bold", pad=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, pad=4)
    ax.set_axisbelow(True)


def save(fig, filename):
    for kind in ["svg", "pdf", "png"]:
        fig.savefig(FIG / f"{filename}.{kind}", dpi=600, facecolor="white")
    plt.close(fig)


def estimates(merged, sensitivity):
    primary = merged.query("size == 50").set_index("program").loc[PROGRAMS]
    top100 = merged.query("size == 100").set_index("program").loc[PROGRAMS]
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 7.4), layout="constrained")
    a, b, c, d = axes.ravel()
    axis(a, "A", "Coherence and patient-bootstrap intervals")
    for table, marker, offset, color, label, fill in [
        (primary, "o", -.13, BLUE, "Top50", BLUE),
        (top100, "s", .13, GOLD, "Top100", "white"),
    ]:
        for j, row in enumerate(table.itertuples()):
            if row.status != "PASS":
                continue
            yy = j+offset
            a.hlines(yy, row.ci_low, row.ci_high, color=color, lw=1.2)
            a.plot(row.Q_protein, yy, marker=marker, ms=5, markerfacecolor=fill,
                   markeredgecolor=color, linestyle="None", label=label if j == 0 else None)
    a.axvline(0, color=GRAY, lw=.9, ls="--")
    a.set(yticks=np.arange(7), yticklabels=PROGRAMS, ylim=(6.5, -.5),
          xlabel=r"Excess coherence $Q_{protein}$")
    a.grid(axis="x", color=BASE)
    a.legend(loc="lower right", frameon=False, fontsize=9)
    axis(b, "B", "Agreement across signature sizes")
    combined = primary[["Q_protein"]].join(top100[["Q_protein"]], lsuffix="_50", rsuffix="_100").dropna()
    lo, hi = min(0, combined.min().min()-.025), combined.max().max()+.05
    b.plot([lo, hi], [lo, hi], color=GRAY, lw=.85, ls="--")
    b.scatter(combined.Q_protein_50, combined.Q_protein_100, color=BLUE, s=28, zorder=3)
    positions = {"C01":(4,-9), "C02":(4,5), "C03":(3,-11), "C04":(4,7), "C05":(5,3), "C06":(4,-8), "C07":(4,5)}
    for p, row in combined.iterrows():
        b.annotate(p, tuple(row), xytext=positions[p], textcoords="offset points", fontsize=8)
    b.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Top50 excess coherence", ylabel="Top100 excess coherence")
    b.grid(color=BASE)
    axis(c, "C", "Paired abundance shift and coherence")
    c.axvline(0, color=GRAY, lw=.85, ls="--")
    c.axhline(0, color=GRAY, lw=.85, ls="--")
    for j, (p, row) in enumerate(primary.dropna(subset=["Q_protein"]).iterrows()):
        c.hlines(row.Q_protein, row.dz_CI_low, row.dz_CI_high, color="#9bacb5", lw=.9)
        c.vlines(row.Cohens_dz, row.ci_low, row.ci_high, color="#9bacb5", lw=.9)
        c.scatter(row.Cohens_dz, row.Q_protein, color=BLUE, s=25, zorder=3)
        xy = (-21, 8) if p == "C03" else (5, 4 if j % 2 == 0 else -10)
        c.annotate(p, (row.Cohens_dz, row.Q_protein), xytext=xy,
                   textcoords="offset points", fontsize=8)
    c.set(xlabel=r"Paired tumor–adjacent shift $d_z$", ylabel=r"Tumor-only $Q_{protein}$")
    c.grid(color=BASE)
    axis(d, "D", "Technical sensitivity and external cohort")
    d.axvline(0, color=GRAY, lw=.85, ls="--")
    display = [
        ("Liu", "standard", "o", BLUE, "Liu standard (124)"),
        ("Liu", "plex_centered", "^", GOLD, "Liu plex-centered (124)"),
        ("Zhao", "standard", "s", GRAY, "Zhao external (60)"),
    ]
    for ix, (cohort, setting, marker, color, label) in enumerate(display):
        table = sensitivity.query("size == 50 and cohort == @cohort and setting == @setting").set_index("program").loc[PROGRAMS]
        for j, row in enumerate(table.itertuples()):
            if row.status != "PASS":
                d.text(.012, j+(.19*(ix-1)), "—", ha="center", va="center", fontsize=9, color=color)
                continue
            d.plot(row.Q_protein, j+(.19*(ix-1)), marker=marker,
                   markerfacecolor=color if row.supported else "white", markeredgecolor=color, markersize=4.5)
    handles = [Line2D([], [], marker=x[2], color=x[3], linestyle="none", label=x[4], markersize=5)
               for x in display]
    d.legend(handles=handles, loc="lower right", fontsize=7.6, frameon=True, edgecolor=BASE, facecolor="white")
    d.set(yticks=np.arange(7), yticklabels=PROGRAMS, ylim=(6.5, -.5), xlabel=r"Top50 $Q_{protein}$")
    d.grid(axis="x", color=BASE)
    save(fig, "Figure_C1_coherence_and_sensitivity")


def null_grid(primary, draws):
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.35), layout="constrained")
    primary = primary.set_index("program")
    for i, (p, ax) in enumerate(zip(PROGRAMS, axes.ravel())):
        row = primary.loc[p]
        axis(ax, chr(ord("A")+i), p)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=8)
        if row.status == "PASS":
            values = draws.loc[draws.program.eq(p), "mean_corr"]
            ax.hist(values, bins=40, color=LIGHT, edgecolor=None, density=True)
            ax.axvline(row.null_mean, lw=1.1, color=GRAY, ls="--")
            ax.axvline(row.C_observed, lw=1.5, color=BLUE)
            ax.text(.98, 1.045, f"q = {row.q:.3g}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8)
        else:
            ax.text(.5, .5, "Matched null unavailable", transform=ax.transAxes, ha="center", fontsize=8)
        ax.set_xlim(min(-.08, draws.mean_corr.min()-.02), max(.2, primary.C_observed.max()+.04))
        ax.set_xlabel("Mean signed Spearman ρ", fontsize=8)
    end = axes.ravel()[-1]
    end.axis("off")
    handles = [
        Patch(facecolor=LIGHT, label="10,000 matched draws"),
        Line2D([], [], color=GRAY, ls="--", label="Matched mean"),
        Line2D([], [], color=BLUE, label="Observed statistic"),
    ]
    end.legend(handles=handles, loc="center", frameon=False, fontsize=9)
    save(fig, "Figure_C2_matched_null_distributions")


def coverage(mapping, pairs):
    fig = plt.figure(figsize=(12.1, 8.0), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[3.5, .8, 2.55])
    ax, side, cov, avail = [fig.add_subplot(g) for g in (gs[:,0], gs[:,1], gs[0,2], gs[1,2])]
    m = mapping.query("cohort == 'Liu' and size == 50 and program == 'C07' and eligible_70").sort_values("rank")
    genes = m.gene.to_list()
    lookup = {g: i for i, g in enumerate(genes)}
    sub = pairs.query("cohort == 'Liu' and size == 50 and program == 'C07'")
    r = np.full((len(genes), len(genes)), np.nan)
    for row in sub.itertuples():
        left, right = lookup[row.gene_i], lookup[row.gene_j]
        r[left, right] = r[right, left] = row.spearman
    cmap = LinearSegmentedColormap.from_list("signed", ["#a54926", "#ffffff", "#176585"])
    cmap.set_bad("#e9edf0")
    h = ax.imshow(r, vmin=-1, vmax=1, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set_title("A   C07 Top50 member correlations", loc="left", fontsize=11, weight="bold", pad=11)
    ax.set(xticks=np.arange(len(genes)), xticklabels=genes, yticks=np.arange(len(genes)), yticklabels=genes)
    ax.tick_params(axis="x", rotation=90, length=0, labelsize=6.3)
    ax.tick_params(axis="y", length=0, labelsize=6.3)
    fig.colorbar(h, ax=[ax, side], orientation="horizontal", fraction=.041, pad=.10, label="Pairwise Spearman ρ")
    side.set_title("Missing", fontsize=9, loc="left", weight="bold", pad=11)
    side.barh(np.arange(len(genes)), 1-m.detection, color=BLUE, height=.66)
    side.set(yticks=[], ylim=(len(genes)-.5, -.5), xlim=(0, .30), xticks=[0, .15, .30],
             xticklabels=["0%", "15%", "30%"])
    side.tick_params(axis="x", labelsize=7)
    side.spines[["top", "right", "left"]].set_visible(False)
    axis(cov, "B", "Frozen-signature coverage")
    summary = mapping.query("cohort == 'Liu' and size == 50").groupby("program")[["mapped", "eligible_70", "eligible_90"]].sum().loc[PROGRAMS]
    yy = np.arange(len(summary))
    for label, color, width in [("mapped", LIGHT, .72), ("eligible_70", "#76a9bc", .54), ("eligible_90", BLUE, .28)]:
        cov.barh(yy, summary[label], color=color, height=width)
    cov.set(yticks=yy, yticklabels=PROGRAMS, ylim=(6.6, -.6), xlim=(0, 50), xlabel="Proteins per 50 frozen genes")
    cov.legend(handles=[Patch(color=color, label=label) for color, label in
                [(LIGHT, "Mapped"), ("#76a9bc", "≥70%"), (BLUE, "≥90%")]], frameon=False, fontsize=7,
                loc="upper center", bbox_to_anchor=(.5, -.25), ncol=3)
    cov.grid(axis="x", color=BASE)
    axis(avail, "C", "Common tumor observations per pair")
    liu = pairs.query("cohort == 'Liu' and size == 50")
    for j, p in enumerate(PROGRAMS):
        g = liu.loc[liu.program.eq(p), "paired_patients"]
        lo, q1, med, q3, hi = np.quantile(g, [0,.25,.5,.75,1])
        avail.hlines(j, lo, hi, color=GRAY, lw=.85)
        avail.hlines(j, q1, q3, color=BLUE, lw=3.1)
        avail.plot(med, j, "o", color=INK, ms=3)
    avail.axvline(87, color=GOLD, linestyle="--", lw=1)
    left = min(75, int(liu.paired_patients.min())-2)
    avail.set(yticks=yy, yticklabels=PROGRAMS, ylim=(6.6, -.6), xlim=(left, 126),
              xticks=[left, 87, 100, 112, 124], xlabel="Patients with both proteins observed")
    avail.grid(axis="x", color=BASE)
    save(fig, "Figure_C3_C07_correlations_and_coverage")


def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": GRAY, "pdf.fonttype": 42, "svg.fonttype": "none"})
    merged = load("09_contrast_vs_coherence.tsv")
    sensitivity = load("08_sensitivity_analysis.tsv")
    draws = load("matched_null_draws.tsv.gz").query("cohort == 'Liu' and size == 50 and setting == 'standard'")
    estimates(merged, sensitivity)
    null_grid(merged.query("size == 50"), draws)
    coverage(load("03_frozen_signature_protein_mapping.tsv"),
             load("07_protein_pairwise_correlations.tsv"))


if __name__ == "__main__":
    main()
