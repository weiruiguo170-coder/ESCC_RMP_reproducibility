"""Localized edits to the submitted artwork, using bundled source tables."""
from pathlib import Path
from types import ModuleType
import sys
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCES = {'Fig1/workflow.tsv': 'figures/workflow.tsv', 'Fig1/cohort_cell_counts.tsv': 'figures/round2/Fig1/cohort_cell_counts.tsv', 'Fig1/formal_cnmf.tsv': 'formal_cnmf.tsv', 'A/03_PC2_PC8_Top50.tsv': 'external_rna/round2/03_PC2_PC8_Top50.tsv', 'C/08_sensitivity_analysis.tsv': 'proteomics/round2/08_sensitivity_analysis.tsv', 'C/01_proteomic_data_admission_audit.tsv': 'proteomics/round2/01_proteomic_data_admission_audit.tsv', 'Fig6/S6_ordered_state_models.tsv': 'figures/round2/Fig6/S6_ordered_state_models.tsv', 'Fig6/S6_patient_state_scores.tsv': 'figures/round2/Fig6/S6_patient_state_scores.tsv', 'Fig6/S6_paired_state_contrasts.tsv': 'figures/round2/Fig6/S6_paired_state_contrasts.tsv', 'Fig9/Fig9_input_data.tsv': 'figures/Fig9_input_data.tsv', 'FigS8/condition_summary.tsv': 'figures/condition_summary.tsv', 'FigS8/domain_masking_summary.tsv': 'figures/round2/FigS8/domain_masking_summary.tsv', 'FigS8/program_profiles.tsv': 'figures/round2/FigS8/program_profiles.tsv', 'FigS8/strategy_counts.tsv': 'figures/strategy_counts.tsv', 'FigS8/technical_conditions.tsv': 'figures/round2/FigS8/technical_conditions.tsv', 'A/06_simulation_power_comparison.tsv': 'external_rna/round2/06_simulation_power_comparison.tsv', 'FigS9/S10_world_level_rates_recomputed.tsv': 'figures/round2/FigS9/S10_world_level_rates_recomputed.tsv', 'FigS9/S10_controlled_sensitivity_depth_predictiveness.tsv': 'figures/round2/FigS9/S10_controlled_sensitivity_depth_predictiveness.tsv', 'D/05_EDSC_rule_impact.tsv': 'figures/round2/evidence/evidence_rule_impact.tsv', 'FigS11/PATIENT_SUBSET_COUNTS.tsv': 'figures/round2/FigS11/PATIENT_SUBSET_COUNTS.tsv', 'FigS11/S1_CNV_configurations_by_patient.tsv': 'figures/round2/FigS11/S1_CNV_configurations_by_patient.tsv', 'B/03_threshold_sample_retention.tsv': 'tissue_rna/round2/03_threshold_sample_retention.tsv', 'B/05_pathology_sensitivity_Top50.tsv': 'tissue_rna/round2/05_pathology_sensitivity_Top50.tsv', 'B/06_pathology_sensitivity_Top100.tsv': 'tissue_rna/round2/06_pathology_sensitivity_Top100.tsv', 'C/09_contrast_vs_coherence.tsv': 'proteomics/round2/09_contrast_vs_coherence.tsv'}
BLUE, ORANGE, TEAL = '#205C84', '#A75430', '#176C65'

class FigureInputs:
    """Provide the archived directory lookup with explicit repository inputs."""
    def __init__(self, figure):
        self.figure = figure

    def __truediv__(self, name):
        return REPO / SOURCES[f"{self.figure}/{name}"]


def read(path, **kwargs):
    return pd.read_csv(REPO / SOURCES[path], sep='\t', **kwargs)

def load_original(filename, edits=(), **bindings):
    path = HERE / 'original' / filename
    source = path.read_text(encoding='utf-8-sig')
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f'Unexpected archived plotting code in {filename}: {old!r}')
        source = source.replace(old, new)
    name = 'r1_' + path.stem
    module = ModuleType(name)
    sys.modules[name] = module
    ns = module.__dict__
    ns.update(__file__=str(path), **bindings)
    exec(compile(source, str(path), 'exec'), ns)
    return ns

def capture(ns, function, save='save'):
    figures = []
    old = ns.get(save)
    ns[save] = lambda fig, *args: figures.append(fig)
    try:
        ns[function]()
    finally:
        ns[save] = old
    fig, = figures
    return fig

def style():
    common.use_style()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'svg.fonttype':'none','svg.hashsalt':'escc-r2','axes.spines.right':False,'axes.spines.top':False})

def figure1():
    protein = read('C/08_sensitivity_analysis.tsv').query("setting == 'standard' and size == 50").set_index('cohort').patients
    adjusted = read('C/01_proteomic_data_admission_audit.tsv').query("cohort == 'Zhao' and check == 'composition'")
    adjusted_n = int(re.search(r'\b57\b', adjusted.evidence.iloc[0]).group())
    pc = read('A/03_PC2_PC8_Top50.tsv')
    draws = int(pc.B.max())
    edits = [
        ('{n} {ALIAS_UNIT}', '{n} patient groups'),
        ('"Tumor-associated epithelium", f"Historical: {cells:,} cells, K = {k_aux}",', '"Tumor-associated epithelium", f"{cells:,} input cells (K = {k_aux})",'),
        ('CNV candidate sets: {v["cnv_whole_genome"]} / {v["cnv_constrained"]}', 'CNV sets: {v["cnv_whole_genome"]} and {v["cnv_constrained"]}'),
        ('f\'{v["match_pairs"]} pairs across {int(v["shared_genes"]):,} shared genes\',', 'f\'{v["match_pairs"]} candidate component pairs\',\n          f\'{int(v["shared_genes"]):,} shared genes · {v["program_count"]} reciprocal best matches\','),
        ('Cell-weighted RAW and equal-unit EQUAL', 'Cell-weighted / Equal-patient'),
        ('Source-level concentration within each cohort', 'Within-cohort contribution concentration'),
        ('GSE160269 patient IDs and GSE188900 aliases', 'GSE160269 patients / GSE188900 groups'),
        ('{v["program_count"]} recurrent programs ({v["program_range"]})   ·   Frozen Top50 and nested Top100 signatures', '{v["program_count"]} reciprocal best matches ({v["program_range"]}) · Frozen Top50 and nested Top100 signatures'),
        ('"GSE199654", f\'{v["GSE199654_evaluable"]} evaluable\',','f\'GSE199654: {v["GSE199654_evaluable"]}\','),
        ('''"Within-patient Q, PC8", "GSE203067", f'{v["GSE203067_evaluable"]} evaluable',
                         "Descriptive only"''',
         '''"Mean RNA coherence", "Support ≥2 / majority", f"{draws:,} draws/patient", f'GSE203067: {v["GSE203067_evaluable"]}', "Descriptive only" '''),
        ('''"observations", "GSE53625 clinical", "associations and", "adjusted OS models"''',
         '''"observations", "Minimum cell count", "sensitivity", "Clinical + survival"'''),
        ('''f'Liu: {v["liu_pairs"]} pairs', "Tumor–normal",
                                "Paired effects, DCI", f'Zhao: {v["zhao_pairs"]} pairs',
                                "Gene-level", "concordance"''',
         '''"Tumor–adjacent effects", f'Liu {v["liu_pairs"]} / Zhao {v["zhao_pairs"]} pairs',
                                "Within-tumor protein", "coherence (tumors)", f"Liu {liu} / Zhao {zhao}",
                                f"Zhao composition: {adjusted_n}"'''),
        ('No single reliability ranking · EDSC three-category audit: Supplementary Table S5', 'Evidence by domain · Fixed descriptive rules in Supplementary Table S5'),
        ('label(x+2.2, 127.95, "\\n".join(lines), 7.55, region=region).set_va("top")',
         'label(x+2.2, 127.95, "\\n".join(lines), 7.1 if title == "Tissue proteomics" else 7.55, region=region).set_va("top")'),
    ]
    ns = load_original('plot_figure1.py', edits, liu=protein['Liu'].iloc[0], zhao=protein['Zhao'].iloc[0],
                       adjusted_n=adjusted_n, draws=draws)
    return ns['draw'](*ns['load_data'](FigureInputs('Fig1')))

def figure6():
    common.use_style()
    archived = load_original('tissue.py')
    path = FigureInputs('Fig6')
    original = archived['figure_6'](path)
    ax = original.axes[0]
    texts = {round(item.get_position()[0], 2): [] for item in ax.texts}
    for item in ax.texts:
        texts[round(item.get_position()[0], 2)].append(item)
    assert len(texts[1.14]) == len(texts[1.34]) == 8
    for item in texts[1.14]:
        item.remove()
    for item in texts[1.34]:
        if item.get_text() == 'All-7 q':
            item.set_text('BH q')
        item.set_x(1.14)
    # Widen only the Panel A forest slightly while keeping the native slope range.
    x, y, w, h = ax.get_position().bounds
    ax.set_position((x,y,w+.055,h))
    return original

def pc_table():
    df = read('A/03_PC2_PC8_Top50.tsv')
    df = df.loc[df.B.eq(df.B.max())].set_index('program')
    assert len(df) == 7 and df.n_evaluable.eq(10).all() and df.n_enrolled.eq(14).all()
    mapping = {'BELOW':'+', 'ABOVE':'−', 'STRADDLES':'~'}
    return {p:(mapping[r.PC2_mc_relation_to_alpha],mapping[r.PC8_mc_relation_to_alpha])
            for p,r in df.iterrows()}

def figure9():
    edits = [
        ('"6 specimen aliases"', '"6 patient groups"'),
        ('"Specs · ≥8/14 test"', '"Specs · PC2 / PC8"'),
        ('"Exploratory AUC"', '"Explor. AUC link"'),
        ('"RAW", b[0] + 12.2', '"Cell-wt.", b[0] + 13.2'),
        ('b[0] + 13.4, 15.65', 'b[0] + 13.9, 15.65'),
        ('"EQUAL", b[1] + .4', '"Equal", b[1] + .4'),
        ('status = STATES[r["Q_reference_PC8_state"]]\n        note(axc, c, y, f"{count}   ·   {status}")',
         'pc2, pc8 = pc[r["RMP"][4:]]\n        note(axc, c, y, f"{count}  ·  {pc2} / {pc8}")'),
        ('bold=eqv < 0.05, color=PDO if eqv < 0.05 else MUTED', 'bold=False, color=MUTED'),
        ('Keys: filled / open points = gate met / not met (panel e: 7-program BH q < 0.05); horizontal bars = 95% bootstrap CIs.',
         'Filled/open circles in c–e: domain criterion met/unmet. Horizontal bars: 95% patient-bootstrap intervals.'),
        ('Panel b: 80% guide. Panel c: circle = reference Q (frozen Table S4 CI); open diamond = linear-depth Q; specs/9 · PC8 (+ / −).',
         'b: Cell-weighted / equal-patient shares. c: Reference Q (circles), linear-depth Q (diamonds), supported specs/9.'),
        ('Panel d: C07 aggregate q = 0.725 reflects 24+ vs 16− measured members (DCI = 0.012); Zhao 57-pair 21-gene d_z ρ = 0.796.',
         'c: PC2/PC8 use 100,000 matched draws per evaluable patient. + supported · − not supported · ~ MC uncertain.'),
        ('GSE203067 (2/4 evaluable): mean and majority claims not evaluable. No global rank is formed (EDSC bridge in Table S5).',
         'GSE203067 (2/4 evaluable) is descriptive. Within-tumor protein coherence is shown in Supplementary Fig. S15.'),
    ]
    ns = load_original('draw_adjudicated_figures.py', edits, pc=pc_table())
    ns['prepare_fig9_inputs'] = lambda: REPO/SOURCES['Fig9/Fig9_input_data.tsv']
    return capture(ns,'draw_fig9','export_figure')

def figure_s8():
    style()
    edits = [
        ("DATA=OUT.parent/'inputs'/'ASTRA'", "DATA=source_folder"),
        ("counts.strategy);", "['Matching only','+ Patient / RNA','+ Technical','All domains'], fontsize=7.0);"),
        ("'Questions made evaluable'", "'Evaluable claims'"),
        ("'Information exposed by masking'", "'Information by domain'"),
        ("'Cross-claim qualifications'", "'Available claim qualifications'"),
        ("'EDSC condition changes: 17 / 280 threshold records; 6 / 126 QC records.'", "'EDSC changes: 17/280 threshold records and 6/126 QC records.'"),
        ("'a-b quantify evaluability and interpretation, not accuracy. Cross-claim status changes after masking: 0.'", "'a–b describe evidence availability. Cross-domain claim status changes: 0.'"),
        ("'c uses fixed usages and original sample aliases. d uses 20 technical repeats per condition, not new patients.'", "'c uses fixed usages in six patient groups. d uses 20 technical repeats per condition.'"),
    ]
    ns = load_original('s8_original.py', edits, source_folder=FigureInputs('FigS8'))
    fig = capture(ns,'figs8')
    ax=fig.axes[0]
    x,y,w,h=ax.get_position().bounds
    ax.set_position((x+.027,y,w-.027,h))
    return fig

def legacy_supplement():
    style()
    return load_original('draw_supplement.py')

def figure_s9():
    ns=legacy_supplement()
    ns['DATA']=FigureInputs('FigS9')
    fig=capture(ns,'simulation')
    summary=read('A/06_simulation_power_comparison.tsv')
    res=summary.query("B == 100000 and u == 8 and scope == 'STANDARD_SCOPE' and method == 'RAW_RANK' and rule == 'PC_HOLM'")
    prev=read('FigS9/S10_world_level_rates_recomputed.tsv')
    order=['GAMMA_EXOGENOUS','LOGNORMAL_ENDOGENOUS','LOGNORMAL_EXOGENOUS']
    for i,ax in enumerate(fig.axes[:2]):
        ax.clear()
        ns['title'](ax,'ab'[i],['Focal nonmajority','True majority'][i])
        group='BROAD' if i else 'FOCAL'
        g=prev[prev.program.eq(group) & prev.majority_truth.eq(bool(i)) &
               prev.rule.eq('Historical mean-and-sign')].set_index('mechanism').loc[order]
        records=[(g.rename(columns={'rate':'proportion','CI_low':'Wilson_95_low','CI_high':'Wilson_95_high'}),
                  -.16 if not i else -.24,BLUE,'Mean-and-sign rule')]
        for program,off,col,label in [(group,.16 if not i else 0,ORANGE,'PC8 · moderate' if i else 'PC8 · 100,000'),
                                      ('WEAK_BROAD',.24,TEAL,'PC8 · weak')][:1+i]:
            selected=res[res.program.eq(program) & res.truth_target.eq(bool(i))].set_index('mechanism').loc[order]
            assert len(selected)==3 and selected.worlds.eq(selected.evaluable).all()
            records.append((selected,off,col,label))
        for series,offset,color,label in records:
            y=series.proportion.to_numpy()
            lo=series.Wilson_95_low.to_numpy()
            hi=series.Wilson_95_high.to_numpy()
            x=np.arange(3)+offset
            ax.bar(x,y*100,width=.21 if i else .28,color=color,label=label)
            ax.errorbar(x,y*100,yerr=[np.maximum(0,y-lo)*100,(hi-y)*100],
                        fmt='none',ecolor='#263C46',lw=.7,capsize=1.6)
        ax.set(xticks=range(3),xticklabels=['G','LN-E','LN-X'],ylim=(0,110),ylabel='Simulated worlds (%)')
        ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.17),fontsize=6.6)
    ns["title"](fig.axes[2],"c","Depth switches")
    fig.text(.08,.037,'a–b: Mean-and-sign assesses average support. Its focal calls count as errors only when interpreted as majority calls.',fontsize=6.1)
    fig.text(.08,.012,'PC8 in a–b: 100,000 draws per evaluable patient. c: Original fourfold-depth analysis.',fontsize=6.1)
    return fig

def figure_s10():
    style()
    d=read('D/05_EDSC_rule_impact.tsv')
    assert len(d)==14 and not d.changed.any()
    grouped=d.groupby('recalculated_EDSC').program.agg(lambda x:'/'.join(sorted(set(x))))
    edits=[
        ('80 pairs · BH80 · alternative margins','80 candidate pairs · BH80 · alternative margins'),
        ('Cell-weighted and equal-source contribution','Cell-weighted and equal-patient contribution'),
        ('Patient IDs or specimen aliases · concentration','Patient groups · contribution concentration'),
        ('Patient excess correlation → cohort mean','Mean RNA coherence and patient support'),
        ('Eligibility · matched background · ≥8/14 test','Matched background · ≥2 and ≥8/14 tests'),
        ('Tissue and clinical context','Pathology / clinical context'),
        ('Tumor-only correlation or paired tissue shift','Histology with minimum cell-count sensitivity'),
        ('179 pairs · 34 histology observations · Cox','Tissue RNA, grade/stage and survival models'),
        ('Paired tissue proteins','Tissue proteomics'),
        ('Signed abundance change among measured genes','Tumor–adjacent effects · 124 Liu pairs'),
        ('124 pairs · coverage · member directions','Within-tumor coherence · separate measure'),
        ('b  Decision for each claim','b  Decision for each scientific claim'),
        ('c  Program profile and descriptive audit bridge','c  Program profiles and fixed descriptive rules'),
        ('Continuous effects retain units, comparators, uncertainty and measurement conditions.',
         'Effects retain their units, comparators and uncertainty. Within-tumor coherence is outside P.'),
        ('The historical D/R/Q/P map first checks missing inputs, then D, R and Q, then P.',
         'EDSC checks missing inputs, then D, R, Q with sign-consistency rule, and paired protein P.'),
        ('''\'C01/C02/C05 · joint RNA/protein      C07 · RNA domain      C03/C04/C06 · cautioned\'''',
         'classification_line'),
        ('The bridge is conditional on the frozen signatures, reference RNA setting and six source aliases.',
         'Same descriptive categories for both signature sizes (14 outcomes). Exact rule in Table S5.'),
    ]
    line = (f'{grouped["Joint RNA and proteomic contrast support"]} · joint     '
            f'{grouped["RNA-domain support without qualified proteomic contrast support"]} · RNA     '
            f'{grouped["Concentration-cautioned or limited support"]} · cautioned')
    fig = capture(load_original('schematics_original.py', edits, classification_line=line),'framework')
    fig.axes[0].text(7,116,'Figure S8 reports limited support as a separate state.',fontsize=7.3,color='#425A66')
    return fig

def figure_s11():
    ns=legacy_supplement()
    ns['DATA']=FigureInputs('FigS11')
    fig=capture(ns,'cnv')
    counts=read('FigS11/PATIENT_SUBSET_COUNTS.tsv').set_index('patient_id')
    config=read('FigS11/S1_CNV_configurations_by_patient.tsv')
    for cfg,field in [('RAW_AUTO_C2000_W100','LEGACY_489'),('LOG_ALL_FULL_W100','REVISED_992')]:
        assert config.query("condition == @cfg").set_index('patient_id').selected_N.equals(counts[field])
    ax=fig.axes[1]
    values=counts[['LEGACY_489','REVISED_992','HC_CNV_SUPPORTED']].T.to_numpy()
    total=values.sum(axis=1)
    for bars,fraction in zip(ax.containers, (values/total[:,None]*100).T):
        assert np.allclose([bar.get_height() for bar in bars],fraction)
    labels=['Raw-count\nconfiguration','Log-normalized\nconfiguration','Marker- and\nCNV-constrained\nset']
    ax.set_xticks(range(3),[f'{name}\n({n})' for name,n in zip(labels,total)],fontsize=6.5)
    return fig



