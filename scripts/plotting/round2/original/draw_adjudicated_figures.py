"""Generate publication-grade adjudicated Fig1, Fig9, and FigS9 directly from verified tables."""
import csv
import hashlib
import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TAB = BASE / "FIG_FINAL_SUPPLEMENTARY_TABLES"
REPLAY = HERE / "replay_outputs"
DATA = BASE / "FIG_FINAL_FIGURE_SOURCE_DATA"
MAIN = BASE / "FIG_FINAL_FIGURES"
SUPP = BASE / "FIG_FINAL_SUPPLEMENTARY_FIGURES"

DPI = 600
WIDTH_MM = 174
INK = "#172B36"
MUTED = "#425762"
BLUE = "#005C91"
AMBER = "#8D4A19"
TEAL = "#006E62"
PURPLE = "#59447F"
PDO = "#8B3E68"
FRAME = "#9CAEB6"
SOFT = "#DCE4E8"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "fig-escc-adjudicated-20261119",
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.facecolor": "white",
    })


def plate(height_mm: float, width_mm: float = WIDTH_MM):
    configure_style()
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")
    canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, width_mm), ylim=(height_mm, 0))
    canvas.set_axis_off()
    return fig, canvas


def export_figure(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out_dir / f"{stem}.svg", metadata={"Date": None})
    buf = Path(out_dir / f"{stem}.png")
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    with Image.open(buf) as im:
        rgb = im.convert("RGB")
        rgb.save(buf, dpi=(DPI, DPI))
        rgb.save(out_dir / f"{stem}.tiff", dpi=(DPI, DPI), compression="tiff_lzw")
    plt.close(fig)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def round_half_up_pct(val: float) -> str:
    d = (Decimal(str(val)) * Decimal("100")).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{d}%"


def wilson_ci(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


# ---------------------------------------------------------------------------
# Figure 1: Verified Causal & Claim-Conditioned Evidence Architecture
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Node:
    x: float
    y: float
    w: float
    h: float
    title: str
    lines: str
    color: str
    role: str = "data"


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    kind: str
    payload: str
    basis: str
    points: tuple
    net: str = ""


def prepare_fig1_inputs() -> Path:
    counts = pd.read_csv(TAB / "S1_cnmf_input_cell_counts.tsv", sep="\t")
    c_cells = counts.groupby("cohort")["n_cells"].sum()
    c_units = counts.groupby("cohort")["patient_id"].nunique()
    cnmf = pd.read_csv(TAB / "S2_formal_cnmf.tsv", sep="\t").set_index("cohort")
    pairs = pd.read_csv(TAB / "S3_all_80_pairs.tsv", sep="\t")
    margins = pd.read_csv(TAB / "S3_matching_margins.tsv", sep="\t")
    q_real = pd.read_csv(TAB / "S10_real_Q_claims_by_spec.tsv", sep="\t")
    bulk = pd.read_csv(TAB / "S6_bulk_patient_scores.tsv", sep="\t")
    states = pd.read_csv(TAB / "S6_patient_state_scores.tsv", sep="\t")
    prot = pd.read_csv(TAB / "S7_proteomic_contrasts.tsv", sep="\t")
    pdo = pd.read_csv(TAB / "S8_PDO_exact_results.tsv", sep="\t")
    sim = pd.read_csv(TAB / "S10_controlled_claim_operating_characteristics.tsv", sep="\t")

    gse199654_n = int(q_real.loc[q_real["cohort"] == "GSE199654", "n_evaluable"].iloc[0])
    gse199654_N = int(q_real.loc[q_real["cohort"] == "GSE199654", "n_original"].iloc[0])
    gse203067_n = int(q_real.loc[q_real["cohort"] == "GSE203067", "n_evaluable"].iloc[0])
    gse203067_N = int(q_real.loc[q_real["cohort"] == "GSE203067", "n_original"].iloc[0])

    rows = [
        ("GSE160269_cells", f"{int(c_cells.loc['GSE160269']):,}", "S1_cnmf_input_cell_counts.tsv"),
        ("GSE160269_units", f"{int(c_units.loc['GSE160269'])}", "S1_cnmf_input_cell_counts.tsv"),
        ("GSE160269_rank", f"{int(cnmf.loc['GSE160269', 'k'])}", "S2_formal_cnmf.tsv"),
        ("GSE188900_cells", f"{int(c_cells.loc['GSE188900']):,}", "S1_cnmf_input_cell_counts.tsv"),
        ("GSE188900_units", f"{int(c_units.loc['GSE188900'])}", "S1_cnmf_input_cell_counts.tsv"),
        ("GSE188900_rank", f"{int(cnmf.loc['GSE188900', 'k'])}", "S2_formal_cnmf.tsv"),
        ("GSE196756_cells", f"{int(c_cells.loc['GSE196756']):,}", "S1_cnmf_input_cell_counts.tsv"),
        ("GSE196756_units", f"{int(c_units.loc['GSE196756'])}", "S1_cnmf_input_cell_counts.tsv"),
        ("GSE196756_rank", f"{int(cnmf.loc['GSE196756', 'k'])}", "S2_formal_cnmf.tsv"),
        ("match_pairs", f"{len(pairs)}", "S3_all_80_pairs.tsv"),
        ("rmp_count", f"{len(margins)}", "S3_matching_margins.tsv"),
        ("shared_genes", f"{int(margins['shared_gene_universe'].iloc[0]):,}", "S3_matching_margins.tsv"),
        ("GSE199654_eligible", f"{gse199654_n}/{gse199654_N}", "S10_real_Q_claims_by_spec.tsv"),
        ("GSE203067_eligible", f"{gse203067_n}/{gse203067_N}", "S10_real_Q_claims_by_spec.tsv"),
        ("pathology_observations", f"{states[['patient_id', 'normalized_primary_state']].drop_duplicates().shape[0]}", "S6_patient_state_scores.tsv"),
        ("bulk_pairs", f"{bulk['patient_id'].nunique()}", "S6_bulk_patient_scores.tsv"),
        ("protein_pairs", f"{int(prot['N_pairs'].iloc[0])}", "S7_proteomic_contrasts.tsv"),
        ("pdo_n", f"{int(pdo.loc[pdo['subset'] == 'All10_author_AUC', 'n'].iloc[0])}", "S8_PDO_exact_results.tsv"),
        ("simulation_cohorts", f"{int(sim.groupby('mechanism')['world_n'].max().sum())}", "S10_controlled_claim_operating_characteristics.tsv"),
    ]
    out_path = DATA / "Fig1_input_data.tsv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["field", "value", "source"])
        w.writerows(rows)
    return out_path


def build_fig1_graph(d: dict[str, str]):
    a, b, c = "GSE160269", "GSE188900", "GSE196756"
    centers = (19.65, 53.30, 86.95, 120.60, 154.25)
    domains = [
        ("external", "External RNA",
         f"GSE199654 · {d['GSE199654_eligible']}\nGSE203067 · {d['GSE203067_eligible']} (descr.)\nCoordination Q and\nmajority PC8 bounds", TEAL),
        ("bulk", "Bulk tissue RNA",
         f"GSE53625\n{d['bulk_pairs']} patient pairs\nTumor-only context and\npaired RNA shift", "#405861"),
        ("pathology", "Pathology / clinical",
         f"GSE199654 reused\n{d['pathology_observations']} patient–states\nGSE53625 clinical and\nadjusted OS models", "#405861"),
        ("protein", "Tissue proteomics",
         f"Liu: {d['protein_pairs']} pairs (dz, DCI)\nMatched-null test\nZhao: 57-pair gene\nconcordance", PURPLE),
        ("pdo", "PDO cisplatin",
         f"GSE269447 · {d['pdo_n']} AUC\n12 Day-15 models\nExact 7-program test\nExploratory", PDO),
    ]
    N = dict(
        cohort_a=Node(4, 10, 52, 17, a, f"{d[a+'_cells']} tumor epithelial cells\n{d[a+'_units']} patient IDs", BLUE),
        cohort_b=Node(60, 10, 52, 17, b, f"{d[b+'_cells']} malignant squamous cells\n{d[b+'_units']} aliases (5 reported donors)", BLUE),
        auxiliary=Node(119, 10, 51, 33, c,
                       f"Auxiliary epithelium\nHistorical: {d[c+'_cells']} cells, K={d[c+'_rank']}\nRepaired 992 / constrained 625\nExcluded from discovery & Q", MUTED, "auxiliary"),
        fit_a=Node(4, 33, 52, 10, f"Independent cNMF A · K={d[a+'_rank']}", "", BLUE),
        fit_b=Node(60, 33, 52, 10, f"Independent cNMF B · K={d[b+'_rank']}", "", BLUE),
        outputs=Node(4, 49, 108, 9, "Cohort-specific fit outputs", "", BLUE),
        source_ids=Node(119, 49, 51, 9, "Patient IDs / aliases", "", AMBER),
        matching=Node(4, 67, 75, 17, "Reciprocal program matching",
                      f"{d['match_pairs']} pairs across {d['shared_genes']} shared genes\nComposite similarity, margins and q", BLUE),
        contribution=Node(95, 67, 75, 17, "Source contribution assessment",
                          "Cell-weighted (RAW) & equal-source (EQUAL)\nSource-level concentration within cohort", AMBER),
        frozen=Node(4, 92, 75, 11, f"{d['rmp_count']} recurrent programs · C01–C07",
                    "Frozen Top50 and nested Top100 signatures", BLUE, "frozen"),
        contribution_checks=Node(95, 92, 75, 11, "Weighting & grouping sensitivity",
                                 "RAW vs EQUAL · 16 donor-merge scenarios", AMBER, "method"),
        signature_split=Node(41.5, 115, 0, 0, "Frozen signature junction", "", BLUE, "junction"),
        assay_merge=Node(103.6, 152, 0, 0, "Assay result junction", "", MUTED, "junction"),
        rna_checks=Node(4, 157, 84, 15, "RNA measurement & calibration checks",
                        f"9 fixed-cell specs (depth, bg)|{d['simulation_cohorts']} simulated cohorts\nQC & signature-size checks|Mean vs PC8 operating curve", TEAL, "method"),
        profiles=Node(4, 179, 166, 17, "Claim-specific evidence profiles for C01–C07 (no single reliability rank)",
                      "Effect size & direction · uncertainty · eligible / enrolled units · measurement conditions\nEach domain keeps its own rule; EDSC deterministic 3-group audit bridge in Supplement", INK, "output"),
    )
    for x, (key, title, lines, col) in zip(centers, domains, strict=True):
        N[key] = Node(x - 15.65, 120, 31.30, 27.5, title, lines, col)
    E = [
        Edge("cohort_a", "fit_a", "data", "GSE160269 epithelial matrix", "Methods §§2.1–2.3; S1, S2", ((30, 27), (30, 33))),
        Edge("cohort_b", "fit_b", "data", "GSE188900 malignant squamous matrix", "Methods §§2.1–2.3; S1, S2", ((86, 27), (86, 33))),
        Edge("fit_a", "outputs", "data", "GSE160269 spectra and usages", "Methods §§2.1, 2.3; S2, S3", ((30, 43), (30, 49))),
        Edge("fit_b", "outputs", "data", "GSE188900 spectra and usages", "Methods §§2.1, 2.3; S2, S3", ((86, 43), (86, 49))),
        Edge("outputs", "matching", "data", "Program loadings/spectra from independent fits", "Methods §2.3; S3", ((41.5, 58), (41.5, 67))),
        Edge("outputs", "contribution", "data", "Original cell-level usages", "Methods §2.3; S3", ((97, 58), (97, 62.5), (107, 62.5), (107, 67))),
        Edge("source_ids", "contribution", "data", "Source labels for fixed-usage aggregation", "Methods §§2.2–2.3; S1, S3", ((144.5, 58), (144.5, 67))),
        Edge("matching", "frozen", "data", "Seven selected reciprocal matches", "Methods §§2.3–2.4; S2, S3", ((41.5, 84), (41.5, 92))),
        Edge("contribution", "contribution_checks", "sensitivity", "Two weightings and 16 grouping alternatives", "Methods §§2.2–2.3; S1, S3", ((132.5, 84), (132.5, 92))),
        Edge("matching", "profiles", "evidence", "Composite similarity and alternative margins", "Methods §§2.3, 2.9; S3, S10", ((4, 75.5), (1.65, 75.5), (1.65, 186.5), (4, 186.5))),
        Edge("contribution", "profiles", "evidence", "RAW/EQUAL source-concentration estimates", "Methods §§2.3, 2.9; S1, S3, S10", ((170, 75.5), (172.35, 75.5), (172.35, 186.5), (170, 186.5))),
        Edge("frozen", "signature_split", "data", "Frozen Top50/Top100 gene lists", "Methods §§2.4–2.7", ((41.5, 103), (41.5, 115)), "signature"),
        Edge("external", "rna_checks", "method link", "Measurement sensitivity & 480-cohort calibration qualify RNA claims", "Methods §§2.4, 2.9; S4, S10", ((19.65, 147.5), (19.65, 157))),
        Edge("assay_merge", "profiles", "evidence", "Five separate assay records", "Methods §§2.4–2.9; S4, S6–S8, S10", ((103.6, 152), (103.6, 179)), "assays"),
    ]
    assay_payloads = [
        ("external", "Patient RNA coordination and majority tests", "§§2.4, 2.9; S4, S10"),
        ("bulk", "Tumor-only context and paired RNA contrast", "§2.5; S6"),
        ("pathology", "Cross-sectional patient-state and clinical associations", "§2.5; S6"),
        ("protein", "Paired tissue protein effects, DCI, and Zhao gene concordance", "§2.6; S7"),
        ("pdo", "Exploratory PDO cisplatin AUC and Day-15 sensitivity", "§2.7; S8"),
    ]
    for x, (key, payload, basis) in zip(centers, assay_payloads, strict=True):
        E.append(Edge("signature_split", key, "data", "Frozen signature applied to assay", "Methods " + basis,
                      ((41.5, 115), (x, 115), (x, 120)), "signature"))
        route = ((x, 147.5), (x, 152), (103.6, 152))
        if key == "external":
            route = ((35.3, 139.2), (36.45, 139.2), (36.45, 152), (103.6, 152))
        E.append(Edge(key, "assay_merge", "evidence", payload, "Methods " + basis, route, "assays"))
    return N, E


def _segments(points):
    return [(a, b) for a, b in zip(points, points[1:]) if a != b]


def _on_border(point, n: Node) -> bool:
    x, y = point
    return (
        n.x - 1e-7 <= x <= n.x + n.w + 1e-7
        and n.y - 1e-7 <= y <= n.y + n.h + 1e-7
        and (abs(x - n.x) < 1e-7 or abs(x - n.x - n.w) < 1e-7 or abs(y - n.y) < 1e-7 or abs(y - n.y - n.h) < 1e-7)
    )


def _touches(a, b, n: Node) -> bool:
    lo_x, hi_x = sorted([a[0], b[0]])
    lo_y, hi_y = sorted([a[1], b[1]])
    return hi_x > n.x + 1e-6 and lo_x < n.x + n.w - 1e-6 and hi_y > n.y + 1e-6 and lo_y < n.y + n.h - 1e-6


def _contact(a, b, c, d) -> bool:
    return (
        max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0]))
        and max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1]))
    )


def validate_fig1_dag(nodes, edges) -> None:
    queue = [key for key in nodes if not any(e.target == key and e.kind != "method link" for e in edges)]
    seen = set()
    while queue:
        seen.add(queue.pop())
        queue.extend(
            k for k in nodes if k not in seen and k not in queue
            and all(e.source in seen for e in edges if e.target == k and e.kind != "method link")
        )
    assert seen == set(nodes), "DAG contains a cycle"
    assert not any("auxiliary" in (e.source, e.target) for e in edges)
    assert not any(e.source == "rna_checks" for e in edges)
    for e in edges:
        assert _on_border(e.points[0], nodes[e.source]), e
        assert _on_border(e.points[-1], nodes[e.target]), e
        for a, b in _segments(e.points):
            assert a[0] == b[0] or a[1] == b[1], e
            assert not any(_touches(a, b, n) for n in nodes.values() if n.role != "junction"), ("node interior", e, a, b)
    for i, e in enumerate(edges):
        for f in edges[:i]:
            if e.net and e.net == f.net:
                continue
            for a, b in _segments(e.points):
                for c, d in _segments(f.points):
                    if _contact(a, b, c, d):
                        assert ({a, b} & {c, d}) and ({e.source, e.target} & {f.source, f.target}), ("crossing", e, f)


def draw_fig1() -> None:
    in_tsv = prepare_fig1_inputs()
    facts = {r["field"]: r["value"] for r in csv.DictReader(in_tsv.open(encoding="utf-8"), delimiter="\t")}
    nodes, edges = build_fig1_graph(facts)
    validate_fig1_dag(nodes, edges)

    fig, ax = plate(200)
    labels = []

    def txt(x, y, text, size=8.0, *, c=INK, bold=False, ha="left", node=None):
        item = ax.text(x, y, text, fontsize=size, weight="bold" if bold else "normal", color=c, ha=ha, va="center",
                       linespacing=1.16, zorder=5)
        labels.append((item, node))

    def panel(x, y, mark, text):
        txt(x, y, mark, 10.2, bold=True)
        txt(x + 4.7, y, text, 9.7, bold=True)

    panel(4, 4.8, "a", "Independent discovery and source contribution")
    panel(4, 109.6, "b", "Parallel assays")
    panel(4, 175.0, "c", "Evidence synthesis")
    txt(44.5, 62.4, "Program spectra", 7.8, c=BLUE)
    txt(110.0, 64.1, "Cell usages", 7.8, c=AMBER)
    txt(44.5, 111.2, "Frozen signatures", 7.8, c=BLUE)
    txt(106.5, 160.5, "Assay-specific results", 7.8, c=MUTED)
    txt(106.5, 166.0, "Dashed links: sensitivity or method checks", 7.8, c=MUTED)
    txt(106.5, 171.5, "Solid arrows: analysis and evidence inputs", 7.8, c=MUTED)

    for key, n in nodes.items():
        if n.role == "junction":
            continue
        dashed = n.role in {"auxiliary", "method"}
        fill = "#F1F7F8" if n.role in {"frozen", "output"} else "white"
        ax.add_patch(FancyBboxPatch((n.x, n.y), n.w, n.h, boxstyle="round,pad=0,rounding_size=.8",
                                    facecolor=fill, edgecolor=n.color if n.role != "data" else FRAME,
                                    lw=.68, linestyle=(0, (3, 2)) if dashed else "-", zorder=2))
        if key == "rna_checks":
            txt(n.x + 2.2, n.y + 3.4, n.title, 8.6, c=n.color, bold=True, node=key)
            raw = n.lines.split("\n")
            for j, x_pos in enumerate((n.x + 2.2, n.x + 45.0)):
                txt(x_pos, n.y + 10.3, "\n".join(line.split("|")[j] for line in raw), 7.6, node=key)
            ax.plot([n.x + 42.5, n.x + 42.5], [n.y + 6.0, n.y + n.h - 1.2], c=SOFT, lw=.55, zorder=3)
        else:
            ratio = .25 if n.lines else .5
            if key in {"frozen", "contribution_checks", "profiles"}:
                ratio = .29
            elif key == "auxiliary":
                ratio = .17
            align = "center" if n.w < 34 else "left"
            x_pos = n.x + n.w / 2 if align == "center" else n.x + 2.1
            if key == "profiles":
                x_pos, align = n.x + n.w / 2, "center"
            y_pos = n.y + n.h * ratio
            if n.w < 34:
                y_pos = n.y + 4.3
            t_size = 8.9 if n.w >= 34 else 8.2
            if key in {"cohort_a", "cohort_b", "auxiliary", "source_ids"}:
                t_size = 8.6
            txt(x_pos, y_pos, n.title, t_size, c=n.color, bold=True, ha=align, node=key)
            if n.lines:
                body_y = n.y + n.h * (.628 if n.w >= 34 else .63)
                if key in {"frozen", "profiles", "contribution_checks"}:
                    body_y = n.y + n.h * .71
                elif key == "auxiliary":
                    body_y = n.y + n.h * .60
                b_size = 7.4 if key in {"cohort_b", "auxiliary"} else (7.5 if n.w < 34 else 7.8)
                txt(x_pos, body_y, n.lines, b_size, ha=align, node=key)

    drawn = set()
    for e in edges:
        seq = _segments(e.points)
        color = {"data": BLUE, "evidence": MUTED, "sensitivity": AMBER, "method link": TEAL}[e.kind]
        if e.target in {"contribution", "contribution_checks"}:
            color = AMBER
        ls = (0, (3, 2)) if e.kind in {"method link", "sensitivity"} else "-"
        for idx, (a, b) in enumerate(seq):
            if idx == len(seq) - 1 and e.kind != "method link" and nodes[e.target].role != "junction":
                ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, shrinkA=0, shrinkB=0,
                                             color=color, linewidth=.78, linestyle=ls, zorder=4))
            else:
                token = (e.net, tuple(sorted((a, b))), color)
                if token not in drawn:
                    ax.plot((a[0], b[0]), (a[1], b[1]), color=color, lw=.78, ls=ls, zorder=3)
                    drawn.add(token)

    for n in nodes.values():
        if n.role == "junction":
            ax.plot(n.x, n.y, "o", ms=2.8, color=n.color, zorder=4)

    fig.canvas.draw()
    inv = ax.transData.inverted()
    rendered = []
    for item, key in labels:
        bb = item.get_window_extent().transformed(inv)
        x, y, w, h = bb.xmin, bb.ymin, bb.xmax - bb.xmin, bb.ymax - bb.ymin
        region = Node(x, y, w, h, "", "", "")
        if key:
            n = nodes[key]
            assert n.x + .25 <= x and x + w <= n.x + n.w - .25 and n.y + .22 <= y and y + h <= n.y + n.h - .22, (
                "label leaves box", key, item.get_text(), x, y, w, h, n
            )
        for e in edges:
            assert not any(_touches(a, b, region) for a, b in _segments(e.points)), ("link crosses text", item.get_text(), e)
        for other, bounds in rendered:
            separated = x >= bounds.x + bounds.w or x + w <= bounds.x or y >= bounds.y + bounds.h or y + h <= bounds.y
            assert separated, ("text overlap", item.get_text(), other)
        rendered.append((item.get_text(), region))

    with (DATA / "Fig1_nodes.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "label", "role", "detail", "x_mm", "y_mm", "width_mm", "height_mm"])
        w.writerows((k, n.title, n.role, n.lines, n.x, n.y, n.w, n.h) for k, n in nodes.items())
    with (DATA / "Fig1_edges.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["source", "target", "type", "payload", "methods_or_source", "route_mm", "shared_net"])
        w.writerows((e.source, e.target, e.kind, e.payload, e.basis, " -> ".join(f"{x:g},{y:g}" for x, y in e.points), e.net) for e in edges)

    export_figure(fig, MAIN, "Fig1")
    print("Rendered Fig1 cleanly with 0 DAG or text-box collisions.")


# ---------------------------------------------------------------------------
# Figure 9: 5-Panel Native-Scale Multidimensional Evidence Profiles (Top50)
# ---------------------------------------------------------------------------
def prepare_fig9_inputs() -> Path:
    prof = pd.read_csv(TAB / "S10_seven_RMP_profiles.tsv", sep="\t")
    prof50 = prof.loc[prof["size"] == 50].sort_values("RMP").copy()
    liu_mix = pd.read_csv(TAB / "S7_Liu_mixed_directions.tsv", sep="\t")
    liu50 = liu_mix.loc[(liu_mix["signature"] == "Top50") & (liu_mix["framework"] == "raw_paired_difference")].set_index("RMP")

    themes = {
        "RMP_C01": "Proliferation",
        "RMP_C02": "Keratinization",
        "RMP_C03": "Stress / inflammation",
        "RMP_C04": "Cycling / repair",
        "RMP_C05": "Epithelial inflammation",
        "RMP_C06": "Matrix / motility",
        "RMP_C07": "IFN / MHC-II",
    }
    rows = []
    for _, r in prof50.iterrows():
        rmp = r["RMP"]
        lm = liu50.loc[rmp]
        d_min = min(float(r["D_margin_A"]), float(r["D_margin_B"]))
        prot_sup = bool((float(r["P_dz_CI_low"]) > 0 or float(r["P_dz_CI_high"]) < 0) and float(r["P_matched_q"]) < 0.05)
        rows.append({
            "RMP": rmp,
            "size": 50,
            "display_theme": themes[rmp],
            "D_match_similarity": float(r["D_match_similarity"]),
            "D_margin_A": float(r["D_margin_A"]),
            "D_margin_B": float(r["D_margin_B"]),
            "D_margin_min": d_min,
            "D_match_q": float(r["D_match_q"]),
            "GSE188900_alias_RAW": float(r["GSE188900_alias_RAW"]),
            "GSE188900_alias_EQUAL": float(r["GSE188900_alias_EQUAL"]),
            "n_evaluable": int(r["n_evaluable"]),
            "n_original": int(r["n_original"]),
            # Canonical frozen S4 bootstrap 95% CIs (matching Fig. 4 and Results 3.3)
            "Q_effect": float(r["Q_effect"]),
            "Q_CI_low": float(r["Q_CI_low"]),
            "Q_CI_high": float(r["Q_CI_high"]),
            "Q_depth_effect": float(r["Q_depth_effect"]),
            "mean_q": float(r["mean_q"]),
            "RNA_ref_mean_state": r["reference_effect_state"],
            "supported_specs_effect_state": int(r["supported_specs_effect_state"]),
            "assessed_specs_effect_state": int(r["assessed_specs_effect_state"]),
            "reference_PC8_Holm": float(r["ref_holm_majority"]),
            "Q_reference_PC8_state": r["reference_state_majority"],
            "RNA_secondary_n": 2,
            "RNA_secondary_enrolled": 4,
            "RNA_secondary_mean_state": "NOT_EVALUABLE",
            "RNA_secondary_majority_state": "NOT_EVALUABLE",
            "P_pairs": int(r["P_N_pairs"]),
            "P_measured": int(lm["mapped_proteins"]),
            "P_coverage": float(r["P_coverage"]),
            "P_dz": float(r["P_dz"]),
            "P_dz_CI_low": float(r["P_dz_CI_low"]),
            "P_dz_CI_high": float(r["P_dz_CI_high"]),
            "P_matched_q": float(r["P_matched_q"]),
            "P_positive_members": int(lm["n_pos_genes"]),
            "P_negative_members": int(lm["n_neg_genes"]),
            "P_DCI": float(lm["directional_coherence_index_DCI"]),
            "protein_measured_subset_support": prot_sup,
            "PDO_n": int(r["PDO_n"]),
            "PDO_spearman": float(r["PDO_spearman"]),
            "PDO_p": float(r["PDO_p"]),
            "PDO_q": float(r["PDO_q"]),
        })
    out_df = pd.DataFrame(rows)
    out_path = DATA / "Fig9_input_data.tsv"
    out_df.to_csv(out_path, sep="\t", index=False, float_format="%.15g")
    return out_path


def _qfmt(v: str) -> str:
    q = float(v)
    if q >= 0.001:
        return f"{q:.3f}"
    power = math.floor(math.log10(q))
    return f"{q / 10**power:.1f}e{power}".replace("-", "−")


def draw_fig9() -> None:
    data = prepare_fig9_inputs()
    with data.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert [r["RMP"] for r in rows] == [f"RMP_C0{i}" for i in range(1, 8)]

    H = 148.0
    PLOT_TOP, PLOT_BOTTOM = 19.8, 102.5
    ROWS = [26.6 + 11.25 * i for i in range(7)]
    DOT_DY, NOTE_DY = -1.1, 3.25
    OK = "SUPPORTED_WITHIN_SCOPE"
    STATES = {OK: "+", "NOT_ESTABLISHED": "−", "NOT_EVALUABLE": "×"}

    fig, layer = plate(H)
    text_checks = []

    def txt(x, y, s, *, size=7.8, color=INK, bold=False, ha="left", region=None):
        a = layer.text(x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                       ha=ha, va="center", linespacing=1.12, zorder=5)
        text_checks.append((a, region if region else (0, WIDTH_MM, 0, H)))
        return a

    def heading(edge, right, letter, title, color, line1=None, line2=None):
        txt(edge, 5.1, letter, size=9.6, color=color, bold=True, region=(edge - .2, right, 2, 8.5))
        txt(edge + 4.1, 5.1, title, size=8.4, bold=True, region=(edge + 3.8, right + .4, 1.5, 8.5))
        if line1:
            txt(edge, 11.0, line1, size=7.4, color=MUTED, region=(edge - .2, right + .8, 8.2, 13.6))
        if line2:
            txt(edge, 15.65, line2, size=7.4, color=MUTED, region=(edge - .2, right + .8, 13.3, 18.4))

    ranges = ((28.8, 51.4), (55.4, 80.8), (84.6, 114.5), (118.9, 145.8), (150.1, 172.0))
    a, b, c, d, e = ranges
    txt(2.3, 5.1, "Top50 program", size=8.5, bold=True, region=(2, 26.5, 1.5, 8.5))
    heading(*a, "a", "Recurrence", BLUE)
    heading(*b, "b", "Source use", AMBER, "6 specimen aliases")
    heading(*c, "c", "External RNA", TEAL, "GSE199654 · 10/14", "Specs · ≥8/14 test")
    heading(*d, "d", "Tissue protein", PURPLE, "124 patient pairs", "q · measured /50")
    heading(*e, "e", "Cisplatin", PDO, "10 PDOs", "Exploratory AUC")

    def symbol_key(x, y, shape, color, fill, text, right):
        layer.plot(x, y, marker=shape, ms=4.5, markerfacecolor=fill, markeredgecolor=color, mew=.9, clip_on=False)
        txt(x + 2.2, y, text, size=7.4, region=(x + 2.0, right, 8, 18.5), color=MUTED)

    symbol_key(a[0] + 1, 11.0, "o", BLUE, BLUE, "Composite", a[1])
    symbol_key(a[0] + 1, 15.65, "D", BLUE, "white", "Min. margin", a[1])
    symbol_key(b[0] + 1, 15.65, "o", AMBER, AMBER, "RAW", b[0] + 12.2)
    symbol_key(b[0] + 13.4, 15.65, "s", AMBER, "white", "EQUAL", b[1] + .4)

    layer.plot([2.1, 172], [18.8, 18.8], lw=.5, c=FRAME)
    for y in ROWS[:-1]:
        layer.plot([2.1, 172], [y + 5.5, y + 5.5], lw=.35, c=SOFT)
    themes = {
        "Stress / inflammation": "Stress /\ninflammation",
        "Epithelial inflammation": "Epithelial\ninflammation",
    }
    for y, r in zip(ROWS, rows, strict=True):
        txt(2.3, y - 1.9, r["RMP"][4:], size=8.6, bold=True, region=(2, 26.5, y - 5.2, y))
        txt(2.3, y + 2.25, themes.get(r["display_theme"], r["display_theme"]), size=7.5,
            color=MUTED, region=(2, 26.5, y - 1, y + 5.4))

    def axis(region, limits, ticks, ticklabels, label, guide=None):
        l, r = region
        ax = fig.add_axes([l / WIDTH_MM, 1 - PLOT_BOTTOM / H, (r - l) / WIDTH_MM, (PLOT_BOTTOM - PLOT_TOP) / H],
                          xlim=limits, ylim=(PLOT_BOTTOM, PLOT_TOP), facecolor="none")
        ax.set_yticks([])
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter(ticklabels))
        ax.set_xlabel(label, fontsize=7.8, labelpad=4)
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_linewidth(.62)
        ax.spines["bottom"].set_color("#4C606A")
        ax.tick_params(axis="x", labelsize=7.6, length=2.4, width=.6, pad=2)
        if guide is not None:
            ax.axvline(guide, c=FRAME, lw=.7, ls=(0, (2.5, 2.2)), zorder=1)
        return ax

    axa = axis(a, (-.034, .74), (0, .35, .70), ["0", "0.35", "0.70"], "Similarity units")
    axb = axis(b, (-.035, 1.035), (0, .5, 1), ["0", "50", "100"], "Max. share (%)", .80)
    axc = axis(c, (-.062, .248), (-.05, 0, .10, .20), ["−.05", "0", ".10", ".20"], "Excess correlation", 0)
    axd = axis(d, (-2.86, 2.30), (-2, 0, 2), ["−2", "0", "2"], r"Paired effect, $\mathregular{d_z}$", 0)
    axe = axis(e, (-1.06, 1.06), (-1, 0, 1), ["−1", "0", "+1"], "Spearman ρ", 0)

    def point(ax, x, y, shape, color, filled=True, size=4.6):
        ax.plot(x, y, shape, ms=size, markerfacecolor=color if filled else "white", markeredgecolor=color,
                markeredgewidth=.9, zorder=4)

    def estimate(ax, v, lo, hi, y, color, filled):
        assert lo <= v <= hi
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", ms=4.4, lw=.95, color=color, ecolor=color,
                    markerfacecolor=color if filled else "white", markeredgecolor=color, markeredgewidth=.9,
                    capsize=2.0, capthick=.70, zorder=4)

    def note(ax, region, y, text, *, bold=False, color=MUTED):
        item = ax.text(.5, y + NOTE_DY, text, transform=ax.get_yaxis_transform(),
                       va="center", ha="center", fontsize=7.6, color=color, fontweight="bold" if bold else "normal",
                       bbox={"facecolor": "white", "edgecolor": "none", "pad": .42}, zorder=5)
        text_checks.append((item, (*region, y + 1.0, y + 5.6)))

    for y, r in zip(ROWS, rows, strict=True):
        plot_y = y + DOT_DY
        point(axa, float(r["D_match_similarity"]), plot_y, "o", BLUE)
        point(axa, float(r["D_margin_min"]), plot_y, "D", BLUE, False)

        raw = float(r["GSE188900_alias_RAW"])
        eq = float(r["GSE188900_alias_EQUAL"])
        raw_y, eq_y = plot_y - .86, plot_y + .86
        axb.plot([raw, eq], [raw_y, eq_y], color=AMBER, lw=.91, alpha=.74, zorder=2)
        point(axb, raw, raw_y, "o", AMBER)
        point(axb, eq, eq_y, "s", AMBER, False)

        q = float(r["Q_effect"])
        qlo, qhi = float(r["Q_CI_low"]), float(r["Q_CI_high"])
        q_dep = float(r["Q_depth_effect"])
        estimate(axc, q, qlo, qhi, plot_y - .70, TEAL, r["RNA_ref_mean_state"] == OK)
        point(axc, q_dep, plot_y + .95, "D", TEAL, False, size=3.7)
        count = r["supported_specs_effect_state"] + "/" + r["assessed_specs_effect_state"]
        status = STATES[r["Q_reference_PC8_state"]]
        note(axc, c, y, f"{count}   ·   {status}")

        p, lo, hi, pq = [float(r[k]) for k in ("P_dz", "P_dz_CI_low", "P_dz_CI_high", "P_matched_q")]
        support = (lo > 0 or hi < 0) and pq < 0.05
        assert support == (r["protein_measured_subset_support"] == "True")
        estimate(axd, p, lo, hi, plot_y, PURPLE, support)
        note(axd, d, y, f'{_qfmt(pq)} · {r["P_measured"]}/50')

        rho, eqv = float(r["PDO_spearman"]), float(r["PDO_q"])
        point(axe, rho, plot_y, "o", PDO, eqv < 0.05)
        note(axe, e, y, "q = " + _qfmt(eqv), bold=eqv < 0.05, color=PDO if eqv < 0.05 else MUTED)

    layer.plot([2.1, 172], [114.2, 114.2], lw=.5, c=FRAME)
    txt(2.3, 118.2, "Keys: filled / open points = gate met / not met (panel e: 7-program BH q < 0.05); horizontal bars = 95% bootstrap CIs.", size=6.8, color=MUTED)
    txt(2.3, 123.6, "Panel b: 80% guide. Panel c: circle = reference Q (frozen Table S4 CI); open diamond = linear-depth Q; specs/9 · PC8 (+ / −).", size=6.8, color=MUTED)
    txt(2.3, 129.0, "Panel d: C07 aggregate q = 0.725 reflects 24+ vs 16− measured members (DCI = 0.012); Zhao 57-pair 21-gene d_z ρ = 0.796.", size=6.8, color=MUTED)
    txt(2.3, 134.4, "GSE203067 (2/4 evaluable): mean and majority claims not evaluable. No global rank is formed (EDSC bridge in Table S5).", size=6.8, color=MUTED)

    fig.canvas.draw()
    inv = layer.transData.inverted()
    rendered = []
    failures = []
    for item, (left, right, top, bottom) in text_checks:
        bb = item.get_window_extent().transformed(inv)
        if not (left - .05 <= bb.xmin <= bb.xmax <= right + .05 and top <= bb.ymin <= bb.ymax <= bottom):
            failures.append((item.get_text(), bb.bounds, (left, right, top, bottom)))
        for other, old in rendered:
            assert bb.xmin >= old.xmax or bb.xmax <= old.xmin or bb.ymin >= old.ymax or bb.ymax <= old.ymin, (item.get_text(), other)
        rendered.append((item.get_text(), bb))
    assert not failures, failures

    export_figure(fig, MAIN, "Fig9")
    print("Rendered Fig9 cleanly with 0 label collisions or overflows.")


# ---------------------------------------------------------------------------
# Figure S9: Simulated Operating Characteristics with Two-Sided 95% Wilson CIs
# ---------------------------------------------------------------------------
def draw_figs9() -> None:
    perf = pd.read_csv(REPLAY / "simulation_performance.tsv", sep="\t")
    sens = pd.read_csv(TAB / "S10_controlled_sensitivity_depth_predictiveness.tsv", sep="\t").sort_values("mechanism")
    mechs = ["GAMMA_EXOGENOUS", "LOGNORMAL_ENDOGENOUS", "LOGNORMAL_EXOGENOUS"]
    mlabs = ["Gamma\n(G)", "LogNormal\nEndo (LN-E)", "LogNormal\nExo (LN-X)"]

    # Export clean source TSVs
    ab_rows = []
    for prog, maj_truth, panel_label in [("FOCAL", False, "a_focal_false_majority"), ("BROAD", True, "b_broad_true_majority")]:
        g = perf[(perf["program"] == prog) & (perf["majority_truth"] == maj_truth)].set_index("mechanism").loc[mechs]
        for mech, r in g.iterrows():
            n = int(r["worlds"])
            for rule, col in [("Historical_Q", "old"), ("Direct_PC8", "pc8")]:
                p = float(r[col])
                lo, hi = wilson_ci(p, n)
                ab_rows.append({"panel": panel_label, "mechanism": mech, "rule": rule, "n": n, "rate": p, "wilson_ci_low": lo, "wilson_ci_high": hi})
    pd.DataFrame(ab_rows).to_csv(DATA / "FigS9_ab.tsv", sep="\t", index=False, float_format="%.12g")

    c_rows = []
    s_idx = sens.set_index("mechanism").loc[mechs]
    for mech, r in s_idx.iterrows():
        for grp, pcol, ncol in [("Sensitive_at_1x", "raw_switch_given_sensitive", "sensitive_n"),
                                ("Stable_at_1x", "raw_switch_given_stable", "stable_n")]:
            p = float(r[pcol])
            n = int(r[ncol])
            lo, hi = wilson_ci(p, n)
            c_rows.append({"mechanism": mech, "group": grp, "n": n, "switch_rate": p, "wilson_ci_low": lo, "wilson_ci_high": hi})
    pd.DataFrame(c_rows).to_csv(DATA / "FigS9_c.tsv", sep="\t", index=False, float_format="%.12g")

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(178 / 25.4, 88 / 25.4), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.975, top=0.81, bottom=0.31, wspace=0.40)
    x = np.arange(3)
    specs = [
        ("a  Focal false majority calls", perf[(perf["program"] == "FOCAL") & (~perf["majority_truth"])].set_index("mechanism").loc[mechs],
         "old", "pc8", "worlds", "worlds", "Historical Q gate", "Direct PC8 Holm", "Simulated cohorts (%)"),
        ("b  True broad majority detected", perf[(perf["program"] == "BROAD") & (perf["majority_truth"])].set_index("mechanism").loc[mechs],
         "old", "pc8", "worlds", "worlds", "Historical Q gate", "Direct PC8 Holm", "Simulated cohorts (%)"),
        ("c  4×-depth Q switches", s_idx,
         "raw_switch_given_sensitive", "raw_switch_given_stable", "sensitive_n", "stable_n", "Sensitive at 1×", "Stable at 1×", "Program–worlds (%)"),
    ]
    for ax, (title, df, col1, col2, n1col, n2col, l1, l2, ylab) in zip(axes, specs):
        ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", pad=8)
        for off, col, ncol, bar_col, lab in [(-0.17, col1, n1col, BLUE, l1), (0.17, col2, n2col, AMBER, l2)]:
            vals = df[col].to_numpy(float)
            ns = df[ncol].to_numpy(int)
            cis = [wilson_ci(float(v), int(n)) for v, n in zip(vals, ns)]
            lo = np.array([100.0 * (v - ci[0]) for v, ci in zip(vals, cis)])
            hi = np.array([100.0 * (ci[1] - v) for v, ci in zip(vals, cis)])
            ax.bar(x + off, 100.0 * vals, width=0.31, color=bar_col, label=lab, zorder=2)
            ax.errorbar(x + off, 100.0 * vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.75, capsize=2.0, zorder=3)
            for xi, v, h in zip(x + off, vals, hi):
                ytxt = min(107.0, 100.0 * v + h + 2.5)
                ax.text(xi, ytxt, round_half_up_pct(float(v)), ha="center", va="bottom", fontsize=5.8, color=INK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#4C606A")
        ax.spines["left"].set_color("#4C606A")
        ax.spines["bottom"].set_linewidth(0.6)
        ax.spines["left"].set_linewidth(0.6)
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(x)
        ax.set_xticklabels(mlabs, fontsize=6.8)
        ax.set_ylabel(ylab, fontsize=7.4)
        ax.grid(axis="y", color="#e6edf1", lw=0.5)
        ax.set_axisbelow(True)
        ax.legend(fontsize=6.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), handlelength=1.1)

    fig.text(
        0.075, 0.032,
        "Error bars: two-sided 95% Wilson CIs (480 cohorts, 160/mechanism; a, n=152/158/158 non-majority; b, n=160/160/160 majority; c, 560 program–worlds/mech).",
        fontsize=5.8, color=MUTED,
    )
    export_figure(fig, SUPP, "FigS9")
    print("Rendered FigS9 cleanly with exact half-up labels and Wilson 95% CIs.")


def update_source_index() -> None:
    idx_path = DATA / "FINAL_FIGURE_SOURCE_INDEX.tsv"
    with idx_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
        fieldnames = list(rows[0].keys())
    for r in rows:
        name = r["figure"]
        folder = SUPP if name.startswith("FigS") else MAIN
        png_p = folder / f"{name}.png"
        pdf_p = folder / f"{name}.pdf"
        assert png_p.exists() and pdf_p.exists(), f"Missing {name}"
        r["PNG SHA256"] = sha256_file(png_p)
        r["PDF SHA256"] = sha256_file(pdf_p)
        if name == "Fig1":
            r["source data"] = "Fig1_input_data.tsv; Fig1_nodes.tsv; Fig1_edges.tsv; S1, S2, S3, S6, S7, S8, S10"
            r["executable in FIG_FINAL_REPRODUCIBILITY"] = "draw_adjudicated_figures.py"
        elif name == "Fig9":
            r["source data"] = "Fig9_input_data.tsv; S3_matching_margins.tsv; S4_Q_summary.tsv; S7_Liu_mixed_directions.tsv; S10_seven_RMP_profiles.tsv"
            r["executable in FIG_FINAL_REPRODUCIBILITY"] = "draw_adjudicated_figures.py"
        elif name == "FigS9":
            r["source data"] = "FigS9_ab.tsv; FigS9_c.tsv; S10_controlled_claim_operating_characteristics.tsv; S10_controlled_sensitivity_depth_predictiveness.tsv"
            r["executable in FIG_FINAL_REPRODUCIBILITY"] = "draw_adjudicated_figures.py"
    with idx_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Updated FINAL_FIGURE_SOURCE_INDEX.tsv with fresh SHA-256 hashes.")


def main() -> None:
    draw_fig1()
    draw_fig9()
    draw_figs9()
    update_source_index()


if __name__ == "__main__":
    main()
