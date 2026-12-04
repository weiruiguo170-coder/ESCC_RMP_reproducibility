"""Recreate Figures S1 to S13 using the shipped numerical records."""
from pathlib import Path
import sys,importlib,io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
DATA=BASE/'data'
FIG=BASE/'FIG_SUPPLEMENTARY_FIGURES'
INPUT=HERE/'figure_inputs'
sys.path.insert(0,str(HERE/'analysis/figure_code/04_Figure_Source_Code'))
from common import use_style
use_style()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none',
                     'svg.hashsalt':'escc-supplement-rebuild','axes.spines.right':False,'axes.spines.top':False})
BLUE,ORANGE,TEAL,PURPLE='#205C84','#A75430','#176C65','#655186'
def data(name):return pd.read_csv(DATA/name,sep='\t')
def save(fig,name):
    FIG.mkdir(exist_ok=True)
    fig.canvas.draw()
    if fig.get_layout_engine() is not None:fig.set_layout_engine(None)
    for ext in ('pdf','svg','png'):
        fig.savefig(FIG/f'{name}.{ext}',dpi=600,facecolor='white')
    with Image.open(FIG/f'{name}.png') as im:im.convert('RGB').save(FIG/f'{name}.tiff',dpi=(600,600),compression='tiff_lzw')
    plt.close(fig)
def title(ax,letter,text):
    ax.set_title(letter+'  '+text,loc='left',fontsize=9,fontweight='bold',pad=9)
def retained():
    src=INPUT/'05_Source_Data_And_Mapping/source_data'
    for i in range(1,6):
        module=importlib.import_module('discovery' if i==1 else 'evidence')
        save(getattr(module,'figure_s'+str(i))(src),'FigS'+str(i))
    sys.path.insert(0,str(HERE/'analysis/figure_code/Figures_V2'))
    import plot_taskabc
    plot_taskabc.TABLES=DATA
    plot_taskabc.DATA=INPUT/'TaskABC'
    plot_taskabc.export=lambda fig,path:save(fig,path.stem)
    plot_taskabc.protein()
    plot_taskabc.fixed_dose()
    sys.path.insert(0,str(HERE/'analysis/figure_code/FIG_ASTRA_FIGURES'))
    import draw_framework_figures as af
    af.data=lambda name:pd.read_csv(INPUT/'ASTRA'/name,sep='\t')
    af.save=lambda fig,name:save(fig,'FigS8')
    af.figs8()

def simulation():
    perf=data('S10_world_level_rates_recomputed.tsv')
    order=['GAMMA_EXOGENOUS','LOGNORMAL_ENDOGENOUS','LOGNORMAL_EXOGENOUS']
    fig,axes=plt.subplots(1,3,figsize=(6.85,3.25))
    fig.subplots_adjust(left=.08,right=.985,bottom=.31,top=.83,wspace=.47)
    for i,ax in enumerate(axes[:2]):
        title(ax,chr(97+i),['False majority calls','True majority detection'][i])
        sel=perf[(perf.program==('FOCAL' if i==0 else 'BROAD'))&(perf.majority_truth==bool(i))]
        for offset,rule,col in [(-.16,'Historical mean-and-sign',BLUE),(.16,'Direct PC8',ORANGE)]:
            g=sel[sel.rule==rule].set_index('mechanism').loc[order]
            ax.bar(np.arange(3)+offset,g.rate*100,width=.28,color=col,label=rule)
            ax.errorbar(np.arange(3)+offset,g.rate*100,
                yerr=[(g.rate-g.CI_low)*100,(g.CI_high-g.rate)*100],fmt='none',ecolor='#263C46',lw=.7,capsize=2)
        ax.set(xticks=range(3),xticklabels=['G','LN-E','LN-X'],ylim=(0,110),ylabel='Simulated worlds (%)')
        ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.17),fontsize=7)
    s=data('S10_controlled_sensitivity_depth_predictiveness.tsv').set_index('mechanism').loc[order]
    ax=axes[2];title(ax,'c','Depth-related switches')
    for off,col,field,label in [(-.16,BLUE,'raw_switch_given_sensitive','Sensitive at 1×'),(.16,ORANGE,'raw_switch_given_stable','Stable at 1×')]:
        ax.bar(np.arange(3)+off,s[field]*100,width=.28,color=col,label=label)
    ax.set(xticks=range(3),xticklabels=['G','LN-E','LN-X'],ylim=(0,110),ylabel='Program–world records (%)')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.17),fontsize=7)
    save(fig,'FigS9')

def framework():
    fig=plt.figure(figsize=(6.85,6.05))
    ax=fig.add_axes([0,0,1,1],xlim=(0,174),ylim=(154,0));ax.axis('off')
    items=[
    ('Structural recurrence','Independent fits → reciprocal best match','80 pairs · BH80 · alternative margins'),
    ('Source representation','Cell-weighted and equal-source contribution','Patient IDs or specimen aliases · concentration'),
    ('External RNA','Patient excess correlation → cohort mean','Eligibility · matched background · ≥8/14 test'),
    ('Tissue and clinical context','Tumor-only correlation or paired tissue shift','179 pairs · 34 histology observations · Cox'),
    ('Paired tissue proteins','Signed abundance change among measured genes','124 pairs · coverage · member directions'),
    ('Organoid association','RNA score versus author cisplatin AUC','10 PDOs · exact permutation · BH7'),
    ]
    ax.text(7,6,'a  Evidence targets and observation units',fontsize=10,fontweight='bold',va='center')
    for i,(h,t,foot) in enumerate(items):
        x=7 if i%2==0 else 91;y=13+(i//2)*23
        ax.add_patch(FancyBboxPatch((x,y),76,19,boxstyle='round,pad=0,rounding_size=1.5',fc='#F1F6F8',ec='#ACBFCA',lw=.7))
        ax.text(x+3,y+4.1,h,fontsize=9,color=BLUE,fontweight='bold')
        ax.text(x+3,y+9.8,t,fontsize=7.8)
        ax.text(x+3,y+15,foot,fontsize=7.5,color='#425A66')
    ax.text(7,88,'b  Decision for each claim',fontsize=10,fontweight='bold')
    for x,h,t,c in [(7,'Supported within scope','Eligible data and stated\ninferential conditions met',TEAL),
                     (63,'Not established','Eligible data, with the\nspecified criterion unmet',ORANGE),
                     (119,'Not evaluable','Required input, patient count\nor attainable precision absent',PURPLE)]:
        ax.add_patch(FancyBboxPatch((x,94),48,18,boxstyle='round,pad=0,rounding_size=1.5',fc='white',ec=c,lw=.9))
        ax.text(x+24,99,h,ha='center',fontsize=8.5,color=c,fontweight='bold')
        ax.text(x+24,106,t,ha='center',va='center',fontsize=7.5)
    ax.text(7,122,'c  Program profile and descriptive audit bridge',fontsize=10,fontweight='bold')
    ax.text(7,128,'Continuous effects retain units, comparators, uncertainty and measurement conditions.',fontsize=8.2)
    ax.text(7,135,'The historical D/R/Q/P map first checks missing inputs, then D, R and Q, then P.',fontsize=8.2)
    ax.text(7,142,'C01/C02/C05 · joint RNA/protein      C07 · RNA domain      C03/C04/C06 · cautioned',fontsize=8.2)
    ax.text(7,149,'The bridge is conditional on the frozen signatures, reference RNA setting and six source aliases.',fontsize=7.8,color='#425A66')
    save(fig,'FigS10')

def cnv():
    d=data('S1_CNV_configurations_by_patient.tsv')
    configs=['RAW_AUTO_C2000_W100','LOG_AUTO_FULL_W100','LOG_ALL_FULL_W100','LOG_ALL_FULL_W50','LOG_ALL_FULL_W150']
    configs=[c for c in configs if c in set(d.condition)]
    fig,axes=plt.subplots(1,2,figsize=(6.85,3.9))
    fig.subplots_adjust(left=.09,right=.97,bottom=.36,top=.84,wspace=.4)
    a=axes[0];title(a,'a','Candidate counts by configuration')
    for j,(pid,c) in enumerate(zip(['P1','P2','P4'],[BLUE,ORANGE,TEAL])):
        y=d[d.patient_id==pid].set_index('condition').loc[configs].selected_N
        a.plot(range(len(configs)),y,'o-',lw=1,ms=3,label=pid,color=c)
    a.set(xticks=range(len(configs)),xticklabels=['Raw\nchunked','Log\nautosomal','Log\nall genes','Window\n50','Window\n150'][:len(configs)],ylabel='Operational candidates')
    a.legend(frameon=False,fontsize=8)
    a=axes[1];title(a,'b','Patient concentration')
    counts=np.array([[44,30,415],[72,6,914],[20,2,603]])
    baseline=np.zeros(3)
    for i,(pid,c) in enumerate(zip(['P1','P2','P4'],[BLUE,ORANGE,TEAL])):
        a.bar(range(3),counts[:,i]/counts.sum(1)*100,bottom=baseline,color=c,label=pid)
        baseline+=counts[:,i]/counts.sum(1)*100
    a.set(xticks=range(3),xticklabels=['Historical\n489','Repaired\n992','Constrained\n625'],ylim=(0,105),ylabel='Candidate fraction (%)')
    fig.text(.5,.06,'Selections use different operational definitions. Malignant identity remains unresolved.',ha='center',fontsize=8)
    save(fig,'FigS11')

def contributions():
    d=data('S1_bounded_donor_sensitivity.tsv')
    fig,axes=plt.subplots(1,2,figsize=(6.85,3.8))
    fig.subplots_adjust(left=.09,right=.96,top=.83,bottom=.23,wspace=.4)
    y=np.arange(7)
    for ax,field,title_text in zip(axes,['RAW','EQUAL'],['Cell-weighted share','Equal-source share']):
        title(ax,'a' if field=='RAW' else 'b',title_text)
        ax.hlines(y,d[field+'_min']*100,d[field+'_max']*100,color=BLUE,lw=2)
        ax.scatter(d[field+'_min']*100,y,c=BLUE,s=10)
        ax.scatter(d[field+'_max']*100,y,c=BLUE,s=10)
        ax.axvline(80,ls='--',lw=.8,color=ORANGE)
        ax.set(yticks=y,yticklabels=d.RMP.str[-3:],xlim=(0,101),ylim=(6.7,-.7),xlabel='Maximum contribution across 16 groupings (%)')
        for yy,n in zip(y,d[field+'_caution_N16']):
            ax.text(101.5,yy,f'{n}/16',va='center',fontsize=7.5)
    fig.text(.5,.045,'Ranges cover the original grouping and 15 single-pair merges of six specimen aliases.',ha='center',fontsize=8)
    save(fig,'FigS12')

def pdo_robustness():
    loo=data('S8_PDO_robustness_LOO.tsv').query("program_or_control=='RMP_C07'")
    two=data('S8_PDO_robustness_L2O.tsv').query("program_or_control=='RMP_C07'")
    fig,axes=plt.subplots(1,2,figsize=(6.85,4.1))
    fig.subplots_adjust(left=.12,right=.97,bottom=.23,top=.82,wspace=.35)
    ax=axes[0];title(ax,'a','Single deletion')
    names=sorted(loo.excluded_PDO.unique(),key=lambda t:int(t.replace('ESCCO','')))
    for shift,size,col in [(-.1,'Top50',BLUE),(.1,'Top100',ORANGE)]:
        g=loo[loo.signature==size].set_index('excluded_PDO').loc[names]
        ax.scatter(g.rho,np.arange(10)+shift,c=col,s=16,label=size)
        sig=g.FDR_seven_exact<.05
        ax.scatter(g.rho[sig],np.arange(10)[sig]+shift,s=38,facecolor='none',edgecolor=col,lw=.8)
    ax.set(yticks=range(10),yticklabels=[x.replace('ESCCO','') for x in names],xlabel='Spearman ρ',ylabel='Omitted PDO identifier',xlim=(-1,-.4))
    ax.invert_yaxis();ax.legend(frameon=False,fontsize=8,loc='upper right')
    ax=axes[1];title(ax,'b','Double deletion')
    for shift,size,col in [(-.11,'Top50',BLUE),(.11,'Top100',ORANGE)]:
        g=two[two.signature==size].sort_values('excluded_pair')
        x=np.linspace(-.085,.085,len(g))+shift
        ax.scatter(x,g.rho,c=col,s=10,alpha=.7,label=size)
    ax.set(xticks=[-.11,.11],xticklabels=['Top50','Top100'],ylabel='Spearman ρ',ylim=(-1,-.4))
    fig.text(.5,.07,'All 10 single and 45 double deletions per size. Rings mark single-deletion BH7 q < 0.05.',ha='center',fontsize=8)
    save(fig,'FigS13')
if __name__=='__main__':
    retained();simulation();framework();cnv();contributions();pdo_robustness()

