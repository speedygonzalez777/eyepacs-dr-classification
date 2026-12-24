"""Score exported fold predictions and bootstrap paired patient differences."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.classification.ensemble_cv import KEYS, SEEDS, COMBOS, METHODS, inputs, margin, macro, stack, thresholds


def divide(num,den):
    return np.divide(num,den,out=np.zeros_like(num,dtype=float),where=den!=0)


def confusion_metrics(cm):
    diag = cm.diagonal(axis1=-2,axis2=-1)
    true,pred = cm.sum(-1),cm.sum(-2)
    f = divide(2*diag,true+pred)
    n = true.sum(-1)
    cost = (np.arange(5)[:,None]-np.arange(5))**2
    expected = (true[..., :,None]*pred[..., None,:]*cost).sum((-2,-1))
    out = dict(macro_f1=f.mean(-1),accuracy=diag.sum(-1)/n,qwk=1-divide(n*(cm*cost).sum((-2,-1)),expected))
    for j in range(5):
        out[f'precision{j}'] = divide(diag[...,j],pred[...,j])
        out[f'recall{j}'] = divide(diag[...,j],true[...,j])
        out[f'f1_dr{j}'] = f[...,j]
    return out


def binary_metrics(tn,fp,fn,tp,prefix):
    recall,spec = divide(tp,tp+fn),divide(tn,tn+fp)
    metrics = dict(recall=recall,specificity=spec,balanced_accuracy=(recall+spec)/2,
                   precision=divide(tp,tp+fp),f1=divide(2*tp,2*tp+fp+fn),f2=divide(5*tp,5*tp+fp+4*fn))
    return {prefix+k:v for k,v in metrics.items()}


def decisions(y,p,z,records,fold):
    op = {k:np.array([r[k] for r in records])[fold-1] for k in ('t_f2','t90','t95')}
    score = p[:,1:].sum(1).clip(0,1)
    m01,m23 = [z[:,j+1]-z[:,j] if z is not None else margin(p,j) for j in (0,2)]
    pred = p.argmax(1)
    cells = np.eye(25,dtype=np.int8)[5*y+pred]
    cols = [cells]
    for b in (score>=.5,score>=op['t_f2']):
        cols.append(np.eye(4,dtype=np.int8)[2*(y>0)+b])
    for s in (90,95):
        positive = m01>op[f't{s}']
        cols.append(np.column_stack([(y==0)&~positive,y==0,(y==1)&positive,y==1]))
    return np.column_stack(cols),[(y>0,score),(y==1,m01),(y==3,m23)],op


def from_counts(cnt):
    result = confusion_metrics(cnt[...,:25].reshape(*cnt.shape[:-1],5,5))
    for i,prefix in [(25,'binary_'),(29,'tuned_')]:
        result.update(binary_metrics(*(cnt[...,i+k] for k in range(4)),prefix))
    for i,s in [(33,90),(37,95)]:
        result[f'dr0_spec{s}'] = divide(cnt[...,i],cnt[...,i+1])
        result[f'dr1_recall{s}'] = divide(cnt[...,i+2],cnt[...,i+3])
    return result


def rankings(y,curves):
    for (label,score),mask,ap,auc in zip(curves,[y>=0,y<=1,(y==2)|(y==3)],
                                         ['binary_pr_auc','ap01','ap23'],['binary_roc_auc','auc01','auc23']):
        yield label,score,mask,ap,auc


def score(y,cells,curves,idx):
    cnt = cells[idx].sum(0)
    metrics = from_counts(cnt)
    for label,values,mask,ap,auc in rankings(y,curves):
        use = idx & mask
        metrics[ap] = average_precision_score(label[use],values[use])
        metrics[auc] = roc_auc_score(label[use],values[use])
    for i,prefix in [(25,'binary_'),(29,'tuned_')]:
        metrics.update({prefix+k:cnt[i+j] for j,k in enumerate(['tn','fp','fn','tp'])})
    return {k:float(v) for k,v in metrics.items()}


def resampled(y,cells,curves,patients,*,loss=None):
    # Identical patient draws in every arm. Row zero is a check against the unweighted scorer.
    _,inv = np.unique(patients,return_inverse=True)
    n = inv.max()+1
    w = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000).astype(np.int16)
    w = np.vstack((np.ones(n,dtype=np.int16),w))
    clusters = np.zeros((n,cells.shape[1]))
    np.add.at(clusters,inv,cells)
    metrics = from_counts(w.astype(float) @ clusters)
    if loss is not None:
        metrics['val_ce'] = (w @ np.bincount(inv,weights=loss)) / (w @ np.bincount(inv).astype(float))
    for label,values,mask,ap,auc in rankings(y,curves):
        ids = np.where(mask)[0]
        order = ids[np.argsort(-values[ids],kind='stable')]
        start = np.r_[0,np.flatnonzero(np.diff(values[order]))+1]
        pos = label[order]
        aps,aucs = [],[]
        for lo in range(0,len(w),64):
            wt = w[lo:lo+64,inv[order]]
            p = np.add.reduceat(wt*pos,start,axis=1,dtype=np.int32)
            neg = np.add.reduceat(wt,start,axis=1,dtype=np.int32)-p
            tp,fp = p.cumsum(1,dtype=np.int32),neg.cumsum(1,dtype=np.int32)
            aps.append((p*tp/(tp+fp).clip(min=1)).sum(1)/tp[:,-1])
            aucs.append(((2*tp-p)*neg).sum(1)/(2*tp[:,-1]*fp[:,-1]))
        metrics[ap],metrics[auc] = np.concatenate(aps),np.concatenate(aucs)
    return pd.DataFrame(metrics)


def intervals(out,boots,metrics):
    pairs = [(k,'F') for k in boots if k!='F']
    pairs.extend((method+'_'+c,'soft_'+c) for c in COMBOS for method in ('lr','mlp','weighted'))
    for method in METHODS:
        for c in COMBOS:
            if 'C' in c:
                lens = c.replace('C','')
                pairs.append((method+'_'+c,lens if len(lens)==1 else method+'_'+lens))
    pairs.extend([('nested','nested_lens'),('lr_FC','prior_F'),('lr_FC','prior_soft_FC'),('lr_FC','mlp_FC'),
                  ('lr_FC','control_F'),('lr_FC','soft_GDF')])
    for k,b in boots.items():
        np.testing.assert_allclose(b.iloc[0],metrics.loc[k,b.columns],rtol=0,atol=1e-10)
    rows = []
    for a,b in dict.fromkeys(pairs):
        delta = boots[a]-boots[b]
        lo,hi = np.quantile(delta.iloc[1:],[.025,.975],axis=0)
        rows.extend(dict(name=a,reference=b,metric=k,delta=d,low=l,high=h)
                    for k,d,l,h in zip(delta.columns,delta.iloc[0],lo,hi))
    pd.DataFrame(rows).to_csv(out/'paired_deltas.csv',index=False)


def error_analysis(out,y,probs):
    pred = {k:v.argmax(1) for k,v in probs.items()}
    rows = []
    for a,b in combinations(KEYS,2):
        for label,mask in [('all',y>=0),('01',y<=1),('23',np.isin(y,[2,3]))]+[(f'DR{k}',y==k) for k in range(5)]:
            e,f = pred[a][mask]!=y[mask],pred[b][mask]!=y[mask]
            rows.append(dict(a=a,b=b,subset=label,n=len(e),phi=np.corrcoef(e,f)[0,1],
                             both_wrong=(e&f).sum(),both_correct=(~e&~f).sum(),
                             a_only=(~e&f).sum(),b_only=(e&~f).sum(),
                             disagreement=(pred[a][mask]!=pred[b][mask]).sum(),oracle_accuracy=1-(e&f).mean()))
    pd.DataFrame(rows).to_csv(out/'error_correlations.csv',index=False)
    lens = np.column_stack([pred[k]==y for k in 'GDF']).any(1)
    pd.DataFrame(dict(level=y,lens_missed=~lens,only_C=~lens&(pred['C']==y),
                      all_missed=~lens&(pred['C']!=y))).groupby('level').sum().to_csv(out/'unique_convnext.csv')


def frozen_control(out,seed,y,frozen):
    """Apply the same logistic stacker to Frozen alone to isolate ConvNeXt's contribution."""
    df = pd.read_csv(out/f'folds_{seed}.csv')
    p = np.empty_like(frozen)
    records = []
    for fold in range(1,6):
        fit = np.where(df.fold!=fold)[0]
        hold = np.where(df.fold==fold)[0]
        inner = df[f'inner_{fold}'].to_numpy()[fit]-1
        cal,p[hold],params = stack(np.log(frozen),y,fit,hold,inner,'lr')
        records.append(dict(name='control_F',combo='F',fold=fold,method='control',
                            inner_macro=macro(y[fit],cal.argmax(1)),params=params,
                            **thresholds(y[fit],cal,margin(cal))))
    np.save(out/'resolved'/f'control_F_{seed}.npy',p)
    (out/'resolved'/f'control_F_{seed}.json').write_text(json.dumps(records))
    return p,records


def seed_data(out,seed,df,z):
    fold = pd.read_csv(out/f'folds_{seed}.csv').fold.to_numpy()
    recs = json.loads((out/'resolved'/f'fits_{seed}.json').read_text())
    p = dict(np.load(out/'resolved'/f'oof_{seed}.npz'))
    y = df.level.to_numpy()
    p['control_F'],control = frozen_control(out,seed,y,p['F'])
    recs.extend(control)
    for k in p:
        records = sorted([r for r in recs if r['name']==k],key=lambda r:r['fold'])
        assert [r['fold'] for r in records]==list(range(1,6))
        cells,curves,op = decisions(y,p[k],z.get(k),records,fold)
        yield k,records,p[k],cells,curves,op,fold


def evaluate(out):
    df,probs,z = inputs(out)
    y,patients = df.level.to_numpy(),df.patient_id.to_numpy()
    error_analysis(out,y,probs)
    primary = list(seed_data(out,42,df,z))
    with parallel_config(backend='loky',inner_max_num_threads=1):
        boot = Parallel(n_jobs=3)(delayed(resampled)(y,cells,curves,patients)
                                  for _,_,_,cells,curves,_,_ in primary)
    boots = {r[0]:b for r,b in zip(primary,boot)}
    print('Patient bootstrap complete',flush=True)
    records,fold_metrics,parameters,matrices = [],[],[],{}
    quality = []
    exported = {}
    for seed in SEEDS:
        if not (out/'resolved'/f'fits_{seed}.json').exists():
            import time
            for _ in range(180):
                if (out/'resolved'/f'fits_{seed}.json').exists():
                    break
                time.sleep(2)
        matrices[seed] = {}
        for k,r,p,cells,curves,op,fold in (primary if seed==42 else seed_data(out,seed,df,z)):
            base = dict(seed=seed,name=k,method=r[0]['method'],combo=r[0]['combo'] if not k.startswith('nested') else 'adaptive')
            pooled = score(y,cells,curves,y>=0)
            quality.append(dict(name=k,seed=seed,log_loss=-np.log(p[np.arange(len(y)),y]).mean(),
                                brier=((p-np.eye(5)[y])**2).sum(1).mean()))
            records.append(dict(base,**pooled))
            matrices[seed][k] = cells[:,:25].sum(0).reshape(5,5).tolist()
            for item in r:
                pr = item['params']
                info = {key:value for key,value in item.items() if key!='params'}
                info.update({key:pr.get(key) for key in ['reg','power','iterations']})
                if 'weights' in pr:
                    info.update({'w_'+a:v for a,v in zip(item['combo'],pr['weights'])})
                parameters.append(dict(info,seed=seed))
                if seed==42:
                    fold_metrics.append(dict(base,fold=item['fold'],**score(y,cells,curves,fold==item['fold'])))
            if seed==42:
                if not exported:
                    exported['fold'] = fold
                for j in range(5):
                    exported[f'{k}_p{j}'] = p[:,j]
                exported[k+'_pred'] = p.argmax(1)
                exported[k+'_tuned_positive'] = (curves[0][1]>=op['t_f2']).astype(int)
                for s in (90,95):
                    exported[f'{k}_dr1_at{s}'] = (curves[1][1]>op[f't{s}']).astype(int)
        print('Scored',seed,flush=True)
        if seed==42:
            m = pd.DataFrame(records).set_index('name')
            intervals(out,boots,m.select_dtypes('number'))
            m.sort_values('macro_f1',ascending=False).to_csv(out/'metrics.csv')
            pd.DataFrame(fold_metrics).to_csv(out/'fold_metrics.csv',index=False)
            pd.concat([df.drop(columns='previous_fold'),pd.DataFrame(exported)],axis=1).to_csv(
                out/'predictions_oof.csv.gz',index=False)
    (out/'confusion.json').write_text(json.dumps(matrices,indent=2))
    pd.DataFrame(quality).to_csv(out/'probability_quality.csv',index=False)
    pd.DataFrame(parameters).to_csv(out/'weights_thresholds.csv',index=False)
    all_scores = pd.DataFrame(records)
    all_scores.to_csv(out/'metrics_by_seed.csv',index=False)
    stable = all_scores.groupby('name').macro_f1.agg(['mean','std','min','max'])
    delta = all_scores.pivot(index='seed',columns='name',values='macro_f1')
    stable['wins_vs_F'] = delta.gt(delta.F,axis=0).sum()
    for col in ('f1_dr1','f1_dr3','accuracy','qwk','ap01','ap23'):
        stable[col] = all_scores.groupby('name')[col].mean()
    stable.sort_values('mean',ascending=False).to_csv(out/'stability.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        evaluate(Path(sys.argv[1]))
