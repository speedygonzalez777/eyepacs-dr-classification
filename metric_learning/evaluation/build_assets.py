"""Build public figures from verified aggregate tables and private saved scores."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from ..models.b0 import checked, sha256

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT/'presentation_assets/metric_learning'
RESULTS = ROOT/'metric_learning/results'
FOLDERS = ('01_architecture','02_training_pipeline','03_dataset','04_learning_curves','05_roc_curves',
           '06_precision_recall','07_confusion_matrices','08_embeddings','09_ablation_study','10_efficiency',
           '11_validation','12_experiment_history','13_final_results','14_conclusions')
INK, TEAL, ORANGE, GRAY = '#193b53','#087b6b','#ae542f','#647985'


def figure(key, **kwargs):
    plt.rcParams.update({'font.size':13,'axes.titlesize':16,'axes.labelsize':14,'legend.fontsize':11,
                         'font.family':'DejaVu Sans','svg.fonttype':'none','axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK})
    return plt.subplots(**kwargs, layout='constrained')


def save(fig,path):
    for suffix in ('png','svg'):
        dest=ASSETS/f'{path}.{suffix}'
        fig.savefig(dest,dpi=220,facecolor='white',bbox_inches='tight')
        if suffix=='svg':
            lines=dest.read_text(encoding='utf-8').splitlines()
            dest.write_text('\n'.join(line.rstrip() for line in lines)+'\n',encoding='utf-8')
    plt.close(fig)


def diagram(folder,name,title,rows):
    width=max(len(row) for row in rows)
    fig,ax=figure(name,figsize=(min(18,3.55*width),1.25*len(rows)+1.15))
    ax.set(xlim=(0,width),ylim=(-.02,len(rows)+.02))
    ax.axis('off')
    for r,labels in enumerate(rows):
        y=len(rows)-r-.55
        for i,label in enumerate(labels):
            box=FancyBboxPatch((i+.035,y-.28),.84,.56,boxstyle='round,pad=.02,rounding_size=.05',
                               facecolor=('#e5f1f8','#e3f2ec','#f5ede3')[r%3],edgecolor=INK,linewidth=1.)
            ax.add_patch(box)
            ax.text(i+.455,y,label,ha='center',va='center',fontsize=12)
            if i<len(labels)-1:
                ax.annotate('',(i+1.015,y),(i+.9,y),arrowprops={'arrowstyle':'->','color':INK,'lw':1.4})
    ax.set_title(title,loc='left',pad=8)
    save(fig,f'{folder}/{name}')


def architectures():
    diagram(FOLDERS[0],'efficientnet_b0','EfficientNet-B0 · pełna ścieżka cech (C × H × W)',[
        ['RGB\n3 × 512 × 512','Conv 3×3 · s2\n32 × 256 × 256','MBConv1 ×1 · k3\n16 × 256 × 256','MBConv6 ×2 · k3\n24 × 128 × 128','MBConv6 ×2 · k5\n40 × 64 × 64'],
        ['MBConv6 ×3 · k3\n80 × 32 × 32','MBConv6 ×3 · k5\n112 × 32 × 32','MBConv6 ×4 · k5\n192 × 16 × 16','MBConv6 ×1 · k3\n320 × 16 × 16','Conv 1×1\n1280 × 16 × 16'],
        ['Pooling w polu dna oka\n1280D','Projekcja · model A\n1280 → 512 → 256','L2 i klasyfikator\n256 → 5']])
    diagram(FOLDERS[0],'mbconv','Typowy blok MBConv6 w EfficientNet-B0',[
        ['Wejście C','Conv 1×1 · BN · SiLU\nRozszerzenie do 6C','Depthwise k×k · BN · SiLU\nStride 1 lub 2','Squeeze-and-excitation\nWagi kanałów','Conv 1×1 · BN\nProjekcja do C′'],
        ['Połączenie resztkowe\ns = 1 i C = C′','Stochastic depth\npodczas uczenia']])
    diagram(FOLDERS[0],'custom_encoder','Pierwotny własny enkoder · 5 bloków konwolucyjnych',[
        ['Blok 1\n32 × 512 × 512','Blok 2\n64 × 256 × 256','Blok 3\n128 × 128 × 128','Blok 4\n256 × 64 × 64','Blok 5\n256 × 32 × 32'],
        ['Dwie konwolucje\nGroupNorm i ReLU','Średnia i top 1%\nz bloków 3 i 5','768D · V4/V10\n896D z blokiem 2 w V11']])
    diagram(FOLDERS[0],'inference_neural','Model A · wnioskowanie przez projekcję',[
        ['Crop, maska FOV\ni normalizacja RGB','Wspólny B0\ndeskryptor 1280D','MLP i normalizacja L2\n256D','Klasyfikator 5 klas\ni kalibracja','p(DR0…DR4)\nprogi z kalibracji']])
    diagram(FOLDERS[0],'inference_descriptor','Model B · sonda nad deskryptorem',[
        ['Wspólny B0\ndeskryptor 1280D','Odejmij średnią fit\ni normalizuj L2','Sondy 1280 → 5\noraz 1280 → 1','Kalibratory\ni zamrożone progi','p(DR0…DR4)\ni odrębny wynik DR0/DR1']])
    diagram(FOLDERS[1],'training_losses','Uczenie · projekcja i dwie funkcje straty',[
        ['ImageNet → B0\nfine-tuning wszystkich bloków','1280D → 512D → 256D\nLayerNorm, GELU, L2','Logity pięciu klas\nCross-entropy','L = CE + 0,15 SupCon'],
        ['20 obrazów w aktualizacji\n20 pacjentów','Wektory 256D','Pary tej samej klasy\nSupCon · τ = 0,1']])
    diagram(FOLDERS[1],'deployment_pruning','Od uczenia do wdrożenia',[
        ['Archiwum treningowe\nB0, projekcja i klasyfikator','Model A zachowuje\nB0, projekcję i klasyfikator','Kalibratory i progi\nbez optymalizatora'],
        ['Ten sam wyuczony B0','Model B usuwa\nprojekcję i stary klasyfikator','Sondy, centrowanie\ni progi z fit/kalibracji']])
    diagram(FOLDERS[2],'patient_split','Rozdzielenie danych według pacjenta',[
        ['Uczenie\n4959 pacjentów · 9918 oczu','Selekcja\n1045 pacjentów · 2090 oczu','Kalibracja\n1045 pacjentów · 2090 oczu','Rezerwa V11\n2200 pacjentów · 4400 oczu'],
        ['Etykiety DR0–DR4\n346 oczu DR1 w rezerwie','Zamrożone progi\nprzed scoringiem','Zbiór testowy projektu\npozostał zamknięty']])
    diagram(FOLDERS[10],'legit_check','Legit check · niezależna weryfikacja V11.1',[
        ['Oryginalny JPEG\ni zamrożone wagi','3400 aktualizacji\nzgodny SHA-256','Niezależne metryki\nscikit-learn','0 rozbieżnych ID i etykiet\nmax Δp = 1,86 × 10⁻⁸'],
        ['4400 oczu · 2200 pacjentów\n346 DR1','1797 par do kontroli\n0 potwierdzonych duplikatów','500 permutacji etykiet\nśrednie AUC 0,4994']])
    diagram(FOLDERS[13],'conclusions','Wnioski · trzy poziomy pewności',[
        ['Zweryfikowane odtworzenie\n0,8590 i 0,8616 any-DR AUC','Eksploracyjna ablacja\nΔ any-DR AUC = +0,00766','Bez spójnej poprawy\nw rankingu DR0/DR1'],
        ['Dominujący wkład\nzaobserwowany dla ImageNet','Wyższy DR1 F1 zyskiem recall\nkosztem precyzji i swoistości','Agregaty zespołu\nodrębna kohorta']])


def learning(old, run):
    fig,grid=figure('learning',ncols=2,figsize=(11,4.7))
    points=[]
    for objective,color in [('ce',ORANGE),('supcon',TEAL)]:
        for seed in (11042,11099,11137):
            source=old/'arms/H_imagenet_b0/training.json' if (objective,seed)==('supcon',11042) else run/'arms'/f'{objective}_{seed}'/'training.json'
            history=json.loads(source.read_text(encoding='utf-8'))['history']
            for h in history:
                points.append({'objective':objective,'seed':seed,'update':h['update'],'selection_any_auc':h['any_auc'],
                               'selection_early_auc':h['dr01_auc'],'source_receipt_sha256':sha256(source)})
            for ax,key in zip(grid,('any_auc','dr01_auc'),strict=True):
                ax.plot([h['update'] for h in history],[h[key] for h in history],'o-',color=color,
                        alpha=.95 if seed==11042 else .45,label=('CE' if objective=='ce' else 'CE + SupCon') if seed==11042 else None)
    for ax,title in zip(grid,('Dowolna DR','DR0 kontra DR1'),strict=True):
        ax.set(title=title,xlabel='Aktualizacje optymalizatora',ylabel='ROC-AUC na selekcji')
        ax.grid(alpha=.2)
    grid[0].legend()
    save(fig,f'{FOLDERS[3]}/selection_curves')
    pd.DataFrame(points).to_csv(RESULTS/'selection_curves.csv',index=False)


def held_curves(old,run,final):
    frame=pd.read_csv(old/'rosters/evaluation.csv')
    y=frame.level.to_numpy()
    figures=[figure(mode,ncols=2,figsize=(11,4.8)) for mode in ('roc','pr')]
    for kind,color,label in [('neural',INK,'A · Klasyfikator'),('descriptor',TEAL,'B · Sonda')]:
        with np.load(run/'scores'/f'supcon_11042_{kind}.npz',allow_pickle=False) as archive:
            if not np.array_equal(archive['eyes'],frame.image.to_numpy(dtype=str)):
                raise ValueError('Saved predictions do not match the observed V11 reserve')
            signals=[(y>0,1-archive['p'][:,0]),(y[y<=1]==1,archive['q'][y<=1])]
        for i,(truth,score) in enumerate(signals):
            task='any' if i==0 else 'early'
            auc,ap=roc_auc_score(truth,score),average_precision_score(truth,score)
            assert abs(auc-final.loc[kind,f'{task}_auc']) < 1e-12 and abs(ap-final.loc[kind,f'{task}_ap']) < 1e-12
            fpr,tpr,_=roc_curve(truth,score)
            precision,recall,_=precision_recall_curve(truth,score)
            figures[0][1][i].plot(fpr,tpr,label=f'{label}  {auc:.4f}',color=color,lw=2.)
            figures[1][1][i].plot(recall,precision,label=f'{label}  {ap:.4f}',color=color,lw=2.)
    for j,(fig,axes) in enumerate(figures):
        for i,ax in enumerate(axes):
            title=('Dowolna DR','DR0 kontra DR1')[i]
            if j==0:
                ax.plot([0,1],[0,1],':',color=GRAY)
                ax.set(title=title,xlabel='Odsetek wyników fałszywie dodatnich',ylabel='Czułość')
            else:
                ax.axhline((y>0).mean() if i==0 else (y[y<=1]==1).mean(),ls=':',color=GRAY)
                ax.set(title=title,xlabel='Czułość',ylabel='Precyzja')
            ax.legend(loc='lower right' if j==0 else 'upper right')
            ax.grid(alpha=.2)
        save(fig,f'{FOLDERS[4+j]}/'+('roc_locked' if j==0 else 'pr_locked'))


def grades(repro):
    fig,axes=figure('confusion',ncols=2,figsize=(10,4.8))
    rows=[]
    for ax,kind,title in zip(axes,('neural','descriptor'),('A · Klasyfikator','B · Sonda'),strict=True):
        row=repro.loc[repro.readout.eq(kind)&repro.endpoint.eq('five_grade')&repro.path.eq('original JPEG regeneration')].iloc[0]
        cm=np.array([[row[f'actual{i}_pred{j}'] for j in range(5)] for i in range(5)],dtype=int)
        normalized=cm/cm.sum(1,keepdims=True)
        ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        for i,j in np.ndindex(5,5):
            ax.text(j,i,f'{cm[i,j]}',ha='center',va='center',color='white' if normalized[i,j]>.48 else INK)
        ax.set(title=title,xticks=range(5),yticks=range(5),xlabel='Przewidziana klasa',ylabel='Rzeczywista klasa')
        tp=cm.diagonal()
        for g in range(5):
            a,b=cm.sum(0)[g],cm.sum(1)[g]
            rows.append({'readout':kind,'grade':g,'precision':tp[g]/max(a,1),'recall':tp[g]/b,
                         'f1':2*tp[g]/(a+b),'support':b})
    save(fig,f'{FOLDERS[6]}/confusion_locked')
    table=pd.DataFrame(rows)
    table.to_csv(RESULTS/'per_grade.csv',index=False)
    fig,axes=figure('per-grade',ncols=3,figsize=(12,4),sharey=True)
    for ax,key,title in zip(axes,('precision','recall','f1'),('Precyzja','Czułość','F1'),strict=True):
        for i,(kind,label,color) in enumerate((('neural','A',INK),('descriptor','B',TEAL))):
            ax.bar(np.arange(5)+(i-.5)*.32,table.loc[table.readout.eq(kind),key],width=.32,label=label,color=color)
        ax.set(title=title,xticks=range(5),xticklabels=[f'DR{g}' for g in range(5)],ylim=(0,1))
    axes[0].legend()
    save(fig,f'{FOLDERS[6]}/per_grade_metrics')


def embeddings(run):
    fig,grid=figure('embeddings',nrows=2,ncols=2,figsize=(10,7.3))
    with np.load(run/'private_embedding_coordinates.npz',allow_pickle=False) as bank:
        for row,kind in enumerate(('descriptor','projection')):
            values=bank[f'supcon_11042_{kind}']
            for col,(mode,span) in enumerate((('PCA',slice(1,3)),('t-SNE',slice(3,5)))):
                ax=grid[row,col]
                coord=values[:,span]
                totals,xe,ye=np.histogram2d(*coord.T,bins=13)
                positive=np.histogram2d(*coord[values[:,0]>0].T,bins=(xe,ye))[0]
                fraction=positive/np.maximum(totals,1)
                retained=(positive>=5)&(totals-positive>=5)
                image=ax.imshow(np.ma.masked_where(~retained,fraction).T,origin='lower',cmap='viridis',vmin=0,vmax=1,aspect='auto')
                ax.set(title=f'{mode} · '+('deskryptor 1280D' if row==0 else 'projekcja 256D'),xticks=[],yticks=[])
    fig.colorbar(image,ax=grid.ravel().tolist(),label='Udział DR1–DR4 w opublikowanych komórkach')
    fig.suptitle('Agregaty reprezentacji · minimum 5 oczu z każdej grupy w komórce',fontsize=15)
    save(fig,f'{FOLDERS[7]}/pca_tsne_aggregate')


def tables_and_charts(original, paired, costs, summary):
    neural=summary.loc[summary.readout.eq('neural')].set_index(['mode','seed'])
    fig,grid=figure('seed',ncols=3,figsize=(13.5,4.7))
    for ax,key,title in zip(grid,('any_auc','early_auc','early_f1'),('Any-DR AUC','DR0/DR1 AUC','DR1 F1'),strict=True):
        for seed,c in zip((11042,11099,11137),(INK,TEAL,ORANGE),strict=True):
            ax.plot([0,1],[neural.loc[('ce',seed),key],neural.loc[('supcon',seed),key]],'o-',color=c,label=str(seed))
        ax.set(title=title,xticks=[0,1],xticklabels=['CE','CE + SupCon'])
        ax.grid(alpha=.2)
    grid[0].legend(title='Ziarno')
    save(fig,f'{FOLDERS[8]}/matched_seeds')
    selection=paired.loc[paired.metric.isin(['auc','f1','macro_f1'])].copy()
    names={('any_dr','auc'):'Dowolna DR · AUC',('any_dr','f1'):'Dowolna DR · F1',('dr01','auc'):'DR0/DR1 · AUC',
           ('dr01','f1'):'DR1 · F1',('five_grade','macro_f1'):'Pięć klas · macro F1'}
    fig,ax=figure('intervals',figsize=(9,4.5))
    for i,r in enumerate(selection.itertuples(index=False)):
        ax.errorbar(r.estimate,i,xerr=[[r.estimate-r.ci_low],[r.ci_high-r.estimate]],fmt='o',color=TEAL,capsize=4)
    ax.axvline(0,color=GRAY,lw=1,ls=':')
    ax.set(yticks=range(len(selection)),yticklabels=[names[(r.endpoint,r.metric)] for r in selection.itertuples(index=False)],
           xlabel='CE + SupCon minus CE · średnia z 3 par, 95% CI pacjentów')
    ax.invert_yaxis()
    save(fig,f'{FOLDERS[8]}/paired_intervals')
    labels={'C_raw':'V11 własny','H_imagenet_b0':'A · B0 neural','H_imagenet_b0_descriptor_probe':'B · B0 sonda',
            'H_imagenet_b0_projection_probe':'B0 sonda 256D','ce_11042':'B0 CE','direct_11042':'B0 bez projekcji'}
    fig,axes=figure('efficiency',ncols=3,figsize=(14,5))
    cols=(('deployed_parameters','Parametry (mln)',1e6),('macs','GMAC na oko',1e9),('gpu_median_ms','GPU (ms na oko)',1))
    for ax,(key,title,factor) in zip(axes,cols,strict=True):
        rows=costs.loc[costs.model.isin(labels)]
        ax.barh([labels[v] for v in rows.model],rows[key]/factor,color=[INK if i==0 else TEAL for i in range(len(rows))])
        ax.set(xlabel=title)
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.2)
    save(fig,f'{FOLDERS[9]}/deployment_cost')
    fig,ax=figure('latency',figsize=(11,5))
    x=np.arange(len(costs))
    for i,(key,label,color) in enumerate([('gpu_median_ms','GPU',INK),('cpu_median_ms','CPU · 4 wątki',TEAL),
                                          ('jpeg_warm_file_median_ms','JPEG → GPU',ORANGE)]):
        ax.bar(x+(i-1)*.25,costs[key],.25,label=label,color=color)
    ax.set(xticks=x,xticklabels=[labels[v] for v in costs.model],ylabel='Mediana czasu (ms na oko)')
    ax.legend()
    save(fig,f'{FOLDERS[9]}/latency')
    fields=['any_auc','any_ap','any_f1','early_auc','early_ap','early_f1','macro_f1','weighted_f1','qwk']
    fig,ax=figure('final',figsize=(11,5.5))
    ticks=['Any-DR AUC','Any-DR AP','Any-DR F1','DR0/DR1 AUC','DR0/DR1 AP','DR1 F1','Macro F1','Weighted F1','QWK']
    for i,(kind,c,name) in enumerate([('neural',INK,'A · Klasyfikator'),('descriptor',TEAL,'B · Sonda')]):
        ax.barh(np.arange(len(fields))+(i-.5)*.34,original.loc[kind,fields].astype(float),.34,label=name,color=c)
    ax.set(yticks=range(len(fields)),yticklabels=ticks,xlim=(0,1))
    ax.invert_yaxis()
    ax.legend()
    ax.grid(axis='x',alpha=.2)
    save(fig,f'{FOLDERS[12]}/final_readouts')


def history_and_team(prior, v11, final, team):
    history=[('V1','Rekonstrukcja','Any DR','Pierwotna walidacja',.4957),('V2','Inpainting','Any DR','Pierwotna walidacja',.4945),
             ('V3','Restauracja','Any DR','Pierwotna walidacja',.6614),('V4','Własny D6000','Any DR','Pierwotna walidacja',.7784378144),
             ('V5','Specjalista','DR0/DR1','Pierwotna walidacja',.6278),('V6','Fuzja global–local','DR0/DR1','Pierwotna walidacja',.6159),
             ('V7','Segmentacja zmian','DR0/DR1','Podzbiór wewnętrzny',.5375),('V8','ConvNeXt + MLP','DR0/DR1','Wewnętrzne 2974 oczu',.7668881398),
             ('V9','Student global–local','DR0/DR1','Wewnętrzne 2974 oczu',.5386560011550294),
             ('V10','Encoder globalny','DR0/DR1','Wewnętrzne 2974 oczu',.5943806155),
             ('V11','Własny 896D','Any DR','Rezerwa V11, 4400 oczu',float(v11.loc[('C_raw','any_dr'),'auc'])),
             ('V11.1','B0 neural','Any DR','Ta sama rezerwa, odtworzenie',final.loc['neural','any_auc']),
             ('V11.1','B0 sonda','Any DR','Ta sama rezerwa, odtworzenie',final.loc['descriptor','any_auc'])]
    hist=pd.DataFrame(history,columns=['version','method','endpoint','cohort','auc'])
    hist.to_csv(RESULTS/'historical_results.csv',index=False)
    fig,axes=figure('history',ncols=2,figsize=(15,5.5))
    for ax,endpoint in zip(axes,('Any DR','DR0/DR1'),strict=True):
        d=hist.loc[hist.endpoint.eq(endpoint)]
        for i,r in enumerate(d.itertuples(index=False)):
            ax.plot([.42,r.auc],[i,i],color=TEAL,lw=2.)
            ax.plot(r.auc,i,'o',color=INK)
            ax.text(r.auc+.012,i,f'{r.auc:.3f}',va='center',fontsize=10)
        ax.set(title=endpoint,xlim=(.42,.97),yticks=range(len(d)),
               yticklabels=[f'{r.version} {r.method}\n{r.cohort}' for r in d.itertuples(index=False)],xlabel='ROC-AUC')
        ax.tick_params(axis='y',labelsize=9)
        ax.invert_yaxis()
    fig.suptitle('Historia projektu · różne kohorty i punkty końcowe')
    save(fig,f'{FOLDERS[11]}/development_history')
    kd=pd.read_csv(prior/'principal_results.csv').set_index('method')
    rows=[]
    for r in team.itertuples(index=False):
        rows.append({'model':r.model,'clahe':r.clahe,'status':'UNVERIFIED','cohort':'Team cleaned holdout (4608 eyes)',
                     'parameters':r.parameters,'selection_any_auc':r.validation_auc,'evaluation_any_auc':r.reported_auc,
                     'team_reported_pr_auc':r.reported_pr_auc,'evaluation_macro_f1':r.reported_macro_f1})
    for k,i in [('neural','Metric Learning A'),('descriptor','Metric Learning B')]:
        r=final.loc[k]
        rows.append({'model':i,'status':'VERIFIED','cohort':'Observed V11 reserve (4400 eyes)',
                     'parameters':4797057 if k=='neural' else 4015234,'evaluation_any_auc':r.any_auc,
                     'evaluation_ap':r.any_ap,'evaluation_macro_f1':r.macro_f1,'dr01_auc':r.early_auc,'dr1_f1':r.early_f1})
    for k in ('logit_kd','global_local_mean'):
        r=kd.loc[k]
        rows.append({'model':f'V9 {r.description}','status':'HISTORICAL','cohort':'V9 eligible 3258 eyes; DR0/DR1 2974 eyes',
                     'parameters':int(r.network_parameters),'selection_any_auc':r.selection_any_auc,
                     'evaluation_any_auc':r.evaluation_any_auc,'evaluation_ap':r.evaluation_any_ap,
                     'evaluation_macro_f1':r.five_grade_macro_f1,'dr01_auc':r.dr01_auc,'dr1_f1':r.dr1_f1})
    pd.DataFrame(rows).to_csv(RESULTS/'team_comparison.csv',index=False)


def build(work):
    public=work/'presentation_assets/16_efficientnet_validation'
    old=work/'eyepacs-v11-local/run_20261206'
    run=work/'eyepacs-v11-1-local/run_20261206'
    delivery=json.loads((public/'delivery_receipt.json').read_text(encoding='utf-8'))['outputs']
    report=json.loads((public/'reporting_complete.json').read_text(encoding='utf-8'))['tables']
    for folder in FOLDERS:
        (ASSETS/folder).mkdir(parents=True,exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    allowlist=('locked_report_metrics.csv','locked_seed_summary.csv','locked_mean_paired_intervals.csv','reproduction_metrics.csv',
               'reproduction_parity.csv','team_benchmark.csv','efficiency.csv','metric_learning_ablation.csv','paired_intervals.csv',
               'cosine_distances.csv','neighbor_accuracy.csv','leakage_audit.csv','cohort_availability.json','team_source_receipt.json')
    for name in allowlist:
        file=checked(public/name,(delivery|report)[name])
        shutil.copyfile(file,RESULTS/name)
    cp=pd.read_csv(checked(public/'checkpoint_provenance.csv',delivery['checkpoint_provenance.csv'])).drop(columns='source')
    cp.to_csv(RESULTS/'checkpoint_provenance.csv',index=False)
    report=pd.read_csv(RESULTS/'locked_report_metrics.csv',float_precision='round_trip')
    final=report.loc[report.arm.eq('original_V11')].set_index('readout')
    assert round(final.loc['neural','any_auc'],4)==.8590 and round(final.loc['descriptor','any_auc'],4)==.8616
    previous=work/'presentation_assets/15_lesion_guided_multiscale'
    metrics=pd.read_csv(checked(previous/'metrics.csv',json.loads((previous/'result_receipt.json').read_text(encoding='utf-8'))['checked_output_hashes']['metrics.csv']))
    architectures()
    learning(old,run)
    held_curves(old,run,final)
    grades(pd.read_csv(RESULTS/'reproduction_metrics.csv'))
    embeddings(run)
    tables_and_charts(final,pd.read_csv(RESULTS/'locked_mean_paired_intervals.csv'),pd.read_csv(RESULTS/'efficiency.csv'),report)
    history_and_team(work/'presentation_assets/13_lightweight_distilled_encoder',metrics.loc[metrics.cohort.eq('evaluation')].set_index(['method','endpoint']),
                     final,pd.read_csv(RESULTS/'team_benchmark.csv'))
    print(f'Generated {len(list(ASSETS.rglob("*.png")))} PNG/SVG figure pairs from saved evidence')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-workspace',type=Path,required=True)
    build(parser.parse_args().archive_workspace)
