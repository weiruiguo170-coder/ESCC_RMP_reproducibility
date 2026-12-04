"""Render the audited pathology and proteomics results without fitting models."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from patches import read, style, BLUE, ORANGE, TEAL

PROGRAMS = [f'C{i:02}' for i in range(1,8)]
INK, GRAY = '#172B36','#52636D'

def heading(ax, letter, title):
    ax.set_title(f'{letter}  {title}', loc='left', fontsize=9, fontweight='bold', pad=8)

def q_label(q, digits=3):
    if q < .001:
        return f'{q:.{digits}g}'.replace('e-0','e−').replace('e-','e−')
    return f'{q:.{digits}g}'

def figure_s14():
    style()
    retained = read('B/03_threshold_sample_retention.tsv')
    all_states = retained.query("state == 'ALL'").sort_values('minimum_cells')
    thresholds = all_states.threshold.tolist()
    states = ['NON_TUMOR','DYSPLASIA','TUMOR']
    labels = ['Original','≥5','≥10','≥20']
    fig = plt.figure(figsize=(174/25.4,143/25.4))
    gs = fig.add_gridspec(2, 2, height_ratios=(.80,1.0),
                         left=.105,right=.911,bottom=.095,top=.89,hspace=.81,wspace=.72)
    a = fig.add_subplot(gs[0,:])
    a.set_axis_off()
    heading(a,'a','Retained observations, patients and cells')
    rows = []
    for state in states:
        rows.append(retained.query("state == @state").set_index('threshold').loc[thresholds,'n_patient_states'])
    rows.extend([all_states[k] for k in ('n_patient_states','n_patients','n_cells')])
    row_labels=['Non-tumor','Dysplasia','ESCC','All patient–states','Distinct patients','Total cells']
    table=a.table(cellText=[[f'{v:,}' for v in row] for row in rows],colLabels=labels,rowLabels=row_labels,
                  colWidths=[.155]*4,cellLoc='center',bbox=(.26,-.045,.71,1.025))
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('#DCE4E8')
        cell.set_linewidth(.55)
        cell.set_facecolor('#EAF2F7' if i in (0,4) else '#FFFFFF')
        cell.set_text_props(color=INK,weight='bold' if i in (0,4) else 'normal')
    inputs=[(read(f'B/{filename}'),size,color,marker,shift) for filename,size,color,marker,shift in [
        ('05_pathology_sensitivity_Top50.tsv','Top50',BLUE,'o',-.15),
        ('06_pathology_sensitivity_Top100.tsv','Top100',ORANGE,'s',.15)]]
    for panel,pg in enumerate(['C04','C06']):
        ax = fig.add_subplot(gs[1,panel])
        heading(ax,'bc'[panel],f'{pg} ordered-state slope')
        ax.axvline(0, color='#A7B4BA', lw=.75, ls='--')
        for frame,size,color,marker,shift in inputs:
            data=frame.query("rmp_id == @program and analysis == 'ORIGINAL_PATIENT_AWARE'",
                             local_dict={'program':f'RMP_{pg}'}).set_index('threshold').loc[thresholds]
            for i,row in enumerate(data.itertuples()):
                if row.design_status != 'EVALUABLE':
                    assert np.isnan(row.slope) and np.isnan(row.BH_q_all7)
                    continue
                ax.errorbar(row.slope,i+shift,xerr=[[row.slope-row.CI_low],[row.CI_high-row.slope]],
                            fmt=marker,ms=4,lw=1.0,capsize=2,color=color)
                ax.text(1.025,i+shift,q_label(row.BH_q_all7, 4),transform=ax.get_yaxis_transform(),
                        color=color,ha='left',va='center',fontsize=7)
        ax.text(1.025,1.015,'BH q',transform=ax.transAxes,ha='left',fontsize=7,fontweight='bold')
        ax.text(.51,3,'Not evaluable',transform=ax.get_yaxis_transform(),color=GRAY,
                ha='center',va='center',fontsize=7.2)
        ax.set(xlim=(-.035,.075),ylim=(3.48,-.49),yticks=range(4),yticklabels=labels,
               xlabel='Score change per state step')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='y',color='#E4E9EB',linewidth=.55)
        ax.set_axisbelow(True)
    handles=[Line2D([],[],marker=m,color=c,lw=1,label=label,markersize=4)
             for _,label,c,m,_ in inputs]
    fig.legend(handles=handles,ncol=2,loc='upper right',bbox_to_anchor=(.976,.57),frameon=False)
    return fig

def figure_s15():
    style()
    all_results=read('C/08_sensitivity_analysis.tsv')
    sizes=[all_results.loc[all_results['size'].eq(size)] for size in (50,100)]
    contrast=read('C/09_contrast_vs_coherence.tsv')
    fig=plt.figure(figsize=(174/25.4,172/25.4))
    gs=fig.add_gridspec(2,2,height_ratios=(1,.93),left=.116,right=.901,top=.885,bottom=.09,hspace=.76,wspace=.56)
    fig.text(.116,.961,'a  Top50 within-tumor protein coherence',fontweight='bold',fontsize=9,color=INK)
    for i,(cohort,color,marker) in enumerate([('Liu',BLUE,'o'),('Zhao',ORANGE,'s')]):
        dat=[x.loc[x.cohort.eq(cohort) & x.setting.eq("standard")].set_index('program').loc[PROGRAMS] for x in sizes]
        d=dat[0]
        assert d.patients.nunique()==1 and d.status.eq('PASS').all()
        ax=fig.add_subplot(gs[0,i])
        ax.set_title(f'{cohort} · {d.patients.iloc[0]} tumors',loc='left',fontsize=8,pad=8)
        ax.axvline(0,color='#A7B4BA',ls='--',lw=.65)
        y=np.arange(7)
        ax.errorbar(d.Q_protein,y,xerr=[d.Q_protein-d.ci_low,d.ci_high-d.Q_protein],
                    fmt=marker,ms=4,lw=.95,capsize=2.1,color=color)
        ax.set(xlim=(-.035,.55),ylim=(6.55,-.55),yticks=y,yticklabels=PROGRAMS,
               xlabel=r'Excess protein coherence, $Q_{\mathrm{protein}}$')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='y',color='#E4E9EB',linewidth=.55)
        ax.set_axisbelow(True)
        for j,v in enumerate(d.q):
            ax.text(1.035,j,q_label(v),transform=ax.get_yaxis_transform(),va='center',ha='left',fontsize=6.6,color=GRAY)
        ax.text(1.035,1.02,'BH q',transform=ax.transAxes,va='bottom',ha='left',fontsize=7,color=GRAY)
        if i==0:
            b=fig.add_subplot(gs[1,0])
            heading(b,'b','Top50 and Top100')
            b.plot([0,.48],[0,.48],color='#A7B4BA',lw=.8,ls='--')
            b.set(xlim=(0,.48),ylim=(0,.48),xlabel=r'Top50 $Q_{\mathrm{protein}}$',ylabel=r'Top100 $Q_{\mathrm{protein}}$')
            b.xaxis.set_major_locator(MaxNLocator(4))
            b.yaxis.set_major_locator(MaxNLocator(4))
        b.plot(d.Q_protein,dat[1].Q_protein,marker=marker,linestyle='none',markersize=4,
               markerfacecolor='white',markeredgecolor=color,label=cohort)
    b.legend(loc='upper left',frameon=False,fontsize=7)
    c=fig.add_subplot(gs[1,1])
    heading(c,'c','Two protein measures in Liu')
    d=contrast.query("cohort == 'Liu' and setting == 'standard' and size == 50").set_index('program').loc[PROGRAMS]
    assert d.N_pairs.eq(d.patients).all()
    c.axvline(0,color='#A7B4BA',ls='--',lw=.7)
    c.axhline(0,color='#A7B4BA',ls='--',lw=.7)
    c.scatter(d.Cohens_dz,d.Q_protein,s=19,c=BLUE)
    for program,row in d.iterrows():
        c.annotate(program,(row.Cohens_dz,row.Q_protein),xytext={'C03':(-22,5),'C06':(4,-2)}.get(program,(4,4)),textcoords='offset points',
                   fontsize=7,color=INK)
    c.set(xlim=(-2.57,2.47),ylim=(-.025,.45),xlabel=r'Paired tumor–adjacent effect, $d_z$',
          ylabel=r'Within-tumor $Q_{\mathrm{protein}}$')
    c.yaxis.set_major_locator(MaxNLocator(4))
    return fig


