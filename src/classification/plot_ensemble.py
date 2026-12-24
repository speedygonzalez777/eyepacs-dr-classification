"""Figures for the patient-grouped EyePACS ensemble comparison."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from src.classification.ensemble_cv import COMBOS, METHODS

INK,TEAL,RUST,GRAY = '#172d47','#00786e','#b8431c','#516781'
plt.rcParams.update({'font.size':10,'text.color':INK,'axes.labelcolor':INK,'axes.titleweight':'bold',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd5da',
                     'xtick.color':INK,'ytick.color':INK,'figure.facecolor':'white'})
LABELS = {'lr_GFC':'Logistic · GFC','lr_FC':'Logistic · FC','lr_GDFC':'Logistic · GDFC',
          'lr_GDC':'Logistic · GDC','mlp_GDC':'MLP · GDC','mlp_GFC':'MLP · GFC',
          'prior_soft_FC':'Prior-adjusted mean · FC','nested':'Nested selection',
          'weighted_GDF':'Weighted · GDF','soft_GDF':'Equal · GDF','nested_lens':'Nested · Lens only'}
KEY = 'G   Global      D   Detail      F   V4 Frozen      C   ConvNeXt-Tiny'


def heading(fig,title,sub):
    fig.text(.04,.956,title,size=18,weight='bold',va='top')
    fig.text(.04,.89,sub,color=GRAY,size=10,va='top')


def save(fig,out,name):
    fig.text(.04,.028,KEY,color=GRAY,weight='bold')
    fig.savefig(out/name,dpi=145,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)


def grid(out,m):
    fig,ax = plt.subplots(figsize=(10.5,7.3))
    heading(fig,'Macro F1 across all 44 ensembles',
            'Primary out-of-fold predictions   /   4,626 eyes   /   Dark teal marks larger gains over Frozen (0.61528).')
    fig.subplots_adjust(left=.18,right=.97,top=.765,bottom=.095)
    z = np.array([[m.loc[h+'_'+c,'macro_f1'] for h in METHODS] for c in COMBOS])
    cm = LinearSegmentedColormap.from_list('delta',['#d7885a','#f7f6f1','#00635e'])
    v = m.loc['F','macro_f1']
    ax.imshow(z,cmap=cm,aspect='auto',vmin=v-.016,vmax=v+.016)
    ax.set_xticks(range(4),['Equal mean','Weighted mean','Logistic','MLP'],weight='bold')
    ax.xaxis.tick_top()
    ax.set_yticks(range(11),[' + '.join(c) for c in COMBOS],weight='bold')
    for i,j in np.ndindex(z.shape):
        ax.text(j,i,f'{z[i,j]:.5f}',ha='center',va='center',weight='bold' if z[i,j]==z[:,j].max() else 'normal',
                color='white' if z[i,j]>v+.009 else INK,fontsize=12)
    ax.set_xticks(np.arange(.5,4),minor=True)
    ax.set_yticks(np.arange(.5,11),minor=True)
    ax.grid(which='minor',color='white',linewidth=2)
    ax.tick_params(which='both',length=0,pad=9)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig,out,'combinations.png')


def stability(out,m,all_scores):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(13,7.4),sharey=True)
    heading(fig,'Split sensitivity and patient uncertainty',
            'Each dot uses the same patients in a different partition. Intervals use 2,000 paired patient draws on the primary partition.')
    fig.subplots_adjust(left=.21,right=.97,top=.74,bottom=.15,wspace=.16)
    d = pd.read_csv(out/'paired_deltas.csv').query("reference=='F' and metric=='macro_f1'").set_index('name')
    base = m.loc['F','macro_f1']
    ax.axvline(base,color=RUST,ls='--',lw=1.6)
    bx.axvline(0,color=RUST,ls='--',lw=1.6)
    for i,k in enumerate(LABELS):
        vals = all_scores.loc[all_scores.name==k,'macro_f1'].values
        ax.scatter(vals,i+np.linspace(-.15,.15,len(vals)),s=21,alpha=.65,c=TEAL)
        ax.scatter(vals.mean(),i,marker='D',s=47,c=INK,zorder=3)
        r = d.loc[k]
        bx.plot([r.low,r.high],[i,i],color=TEAL,lw=2.2)
        bx.scatter(r.delta,i,c=INK,zorder=3)
    ax.set_yticks(range(len(LABELS)),LABELS.values())
    ax.invert_yaxis()
    for a in [ax,bx]:
        a.grid(axis='y',color='#e5ebee')
        a.set_axisbelow(True)
        a.tick_params(axis='y',length=0,pad=8)
    ax.set_title('Macro F1 by partition and mean ◆',loc='left',pad=14)
    bx.set_title('Primary difference vs Frozen and 95% CI',loc='left',pad=14)
    ax.set_xlabel('Pooled OOF macro F1')
    bx.set_xlabel('Absolute change in macro F1')
    save(fig,out,'stability.png')


def tradeoff(out,m):
    fig,axes = plt.subplots(1,2,figsize=(11.5,6.1))
    heading(fig,'Higher recall comes with lower precision',
            'Primary five-grade decisions   /   DR1 has 320 validation eyes and DR3 has 118.')
    fig.subplots_adjust(left=.09,right=.96,top=.74,bottom=.24,wspace=.23)
    keys = ['F','soft_GDF','lr_FC','mlp_GDC','nested']
    for i,ax in zip([1,3],axes):
        x = np.arange(len(keys))
        for j,(metric,col,label) in enumerate([('precision',INK,'Precision'),('recall',TEAL,'Recall'),('f1_dr',RUST,'F1')]):
            ax.bar(x+.25*(j-1),m.loc[keys,metric+str(i)],width=.235,color=col,label=label)
        ax.set_xticks(x,['Frozen','Equal\nGDF','Logistic\nFC','MLP\nGDC','Nested'])
        ax.set_ylim(0,.65)
        ax.set_title('DR'+str(i),loc='left')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e4eaed')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,frameon=False)
    save(fig,out,'tradeoff.png')


if __name__=='__main__':
    root = Path(sys.argv[1])
    data = pd.read_csv(root/'metrics.csv',index_col=0)
    grid(root,data)
    stability(root,data,pd.read_csv(root/'metrics_by_seed.csv'))
    tradeoff(root,data)
