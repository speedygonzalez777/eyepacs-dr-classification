"""Render validation figures and complete metric tables from compare_lens_fusion outputs."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

INK, TEAL, ORANGE, VIOLET = '#183049', '#007d79', '#ba5017', '#65549d'
NAMES = {'global':'Global · epoch 72','detail':'Detail · epoch 40','frozen':'V4 Frozen · epoch 5',
         'full':'V4 Full · epoch 10','alpha_0.50':'Equal mix · 50/50','oof':'Patient OOF · 5 folds'}
plt.rcParams.update({'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor':'#c6d1db',
                     'xtick.color':INK, 'ytick.color':INK, 'axes.titleweight':'bold',
                     'font.size':10, 'axes.spines.right':False, 'axes.spines.top':False})


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches='tight', pad_inches=.22)
    plt.close(fig)


def curves(out, m):
    sweep = m.loc[m.index.str.startswith('alpha_')]
    x = np.array([float(i[6:]) for i in sweep.index])
    fig, axes = plt.subplots(2, 3, figsize=(13,7.3))
    fig.subplots_adjust(hspace=.45,wspace=.31,top=.81,bottom=.15)
    fig.suptitle('How much weight should Global receive?', x=.075, y=.98, ha='left',size=19,weight='bold')
    fig.text(.075,.915,'Full validation sweep  /  4,626 eyes  /  The peak is exploratory. OOF selects the weight separately for each held-out fold.')
    for ax, col, title in zip(axes.flat,
        ['5class_macro_f1','5class_accuracy','5class_qwk','pair_01_ap','pair_23_ap','binary_roc_auc'],
        ['Macro F1','Accuracy','Quadratic weighted kappa','AP01','AP23','Binary ROC-AUC']):
        key = 'val_'+col
        ax.set_title(title,loc='left',pad=8)
        ax.axvline(.5, color='#afbecb', lw=1, zorder=0)
        ax.plot(x,sweep[key],'-o',ms=3.5,lw=2,color=TEAL,label='Fixed weight')
        for k, c, ls, name in [('frozen',INK,'--','V4 Frozen'),('full',ORANGE,'-.','V4 Full'),('oof',VIOLET,':','Pooled OOF')]:
            ax.axhline(m.loc[k,key], color=c,ls=ls,lw=1.7,label=name)
        ax.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.grid(axis='y',color='#e5ebee')
        ax.set_axisbelow(True)
        ax.margins(y=.1)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='lower center',ncol=4,frameon=False)
    fig.text(.5,.071,'Global weight α     (0 = Detail only, 1 = Global only)',ha='center',weight='bold')
    save(fig,out/'alpha.png')


def matrices(out):
    data = json.loads((out/'confusion.json').read_text())
    fig, axes = plt.subplots(2,3,figsize=(11.5,8))
    fig.subplots_adjust(hspace=.4,wspace=.25,top=.84)
    fig.suptitle('Which grades are confused?',x=.09,y=.98,ha='left',size=19,weight='bold')
    fig.text(.09,.92,'Counts by true grade (rows) and predicted grade (columns). Darker cells indicate a larger fraction of the row.')
    for ax, (key, title) in zip(axes.flat,NAMES.items()):
        cm = np.array(data[key])
        rates = cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(rates,cmap='Blues',vmin=0,vmax=1)
        ax.set_title(title,loc='left',pad=8)
        for i,j in np.ndindex(cm.shape):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if rates[i,j]>.52 else INK,
                    weight='bold' if i==j else 'normal')
        for fn in (ax.set_xticks,ax.set_yticks):
            fn(range(5), [f'DR{k}' for k in range(5)])
        ax.tick_params(length=0,pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig,out/'matrices.png')


def agreement(out):
    t = pd.read_csv(out/'complementarity.csv',index_col=0)
    fig, ax = plt.subplots(figsize=(11,4.6))
    fig.subplots_adjust(left=.18,right=.86,top=.78,bottom=.19)
    fig.suptitle('Where does each model add correct predictions?',x=.045,y=.99,ha='left',size=18,weight='bold')
    fig.text(.045,.87,'Share of eyes within each true grade. The oracle can recover the first three segments by always selecting a correct model when available.')
    start = np.zeros(len(t))
    for k,color,title in zip(t.columns[:4],[INK,TEAL,'#e5a84c','#dce4ed'],
                             ['Both correct','Global only','Detail only','Both wrong']):
        vals = t[k].to_numpy()/t.n.to_numpy()
        ax.barh(range(len(t)), vals,left=start,color=color,label=title,height=.7)
        for j,v in enumerate(vals):
            if v>.064:
                ax.text(start[j]+v/2,j,f'{v:.1%}',ha='center',va='center',
                        color='white' if color in [INK,TEAL] else INK, weight='bold',size=9)
        start += vals
    for j,v in enumerate(t.oracle_accuracy):
        ax.text(1.025,j,f'{v:.1%}',va='center',weight='bold')
    ax.text(1.025,-.75,'Oracle',weight='bold')
    ax.set_yticks(range(len(t)),[f'{"DR"+i if i!="all" else "All"}   (n={n:,})' for i,n in zip(t.index,t.n)])
    ax.invert_yaxis()
    ax.set_xlim(0,1)
    ax.set_xticks([])
    ax.tick_params(length=0,pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.05),ncol=4,frameon=False)
    save(fig,out/'agreement.png')


def appendix(out, m):
    lines = ['# Validation tables', '', 'All results use the same 4,626 validation eyes. Each alpha row is a fixed Global weight. The sweep is descriptive. Only the OOF row selects the weight outside each evaluation fold. Operating thresholds remain retrospective.', '']
    def table(title, cols):
        lines.extend(['## '+title, '', '| Model | '+' | '.join(cols)+' |','|---|'+'---:|'*len(cols)])
        for k,row in m.iterrows():
            values = [f"{row['val_'+col]:.5f}" for col in cols.values()]
            lines.append('| '+NAMES.get(k,k)+' | '+' | '.join(values)+' |')
        lines.append('')
    table('Grading',{'Macro F1':'5class_macro_f1','Accuracy':'5class_accuracy','QWK':'5class_qwk',
                     **{f'F1 DR{i}':f'grade_{i}_f1' for i in range(5)}})
    table('Adjacent grades',{'AP01':'pair_01_ap','AUC01':'pair_01_auc','R1 at 90%':'dr1_recall_at_specificity_90',
                             'R1 at 95%':'dr1_recall_at_specificity_95','AP23':'pair_23_ap','AUC23':'pair_23_auc'})
    table('Any DR',{'ROC-AUC':'binary_roc_auc','PR-AUC':'binary_pr_auc','F1 at 0.5':'binary_f1',
                    'Tuned F2':'binary_tuned_f2','Threshold':'binary_tuned_threshold','Specificity':'binary_tuned_specificity'})
    for i in range(5):
        table(f'DR{i}',{k.capitalize():f'grade_{i}_{k}' for k in ['precision','recall','f1']})
    (out/'tables.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    metrics = pd.read_csv(folder/'metrics.csv',index_col=0)
    curves(folder, metrics)
    matrices(folder)
    agreement(folder)
    appendix(folder, metrics)
