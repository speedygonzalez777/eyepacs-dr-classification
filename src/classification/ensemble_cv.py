"""Grouped, nested stacking and voting on fixed five-grade predictions only."""
import hashlib
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path
import sys
import warnings

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.classification.binary_operating_points import optimize_binary_threshold

KEYS = 'GDFC'
COMBOS = [''.join(t) for n in range(2, 5) for t in combinations(KEYS,n)]
SEEDS = list(range(42,52))
REG = {'lr':[.03,.3], 'mlp':[10.,2.]}
POWERS = [0.,.15,.30,.45,.60]
DEN = 20
METHODS = ['soft','weighted','lr','mlp']


def inputs(out):
    cfg = json.loads((out/'inputs.json').read_text())
    for name in ('roster','logits'):
        path = out/('roster.csv' if name=='roster' else 'logits.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg[name+'_sha256']
    df = pd.read_csv(out/'roster.csv',dtype={'patient_id':str, 'image':str})
    assert df.split.eq('val').all() and df.image.is_unique and len(df)==4626
    assert (df.image.str.split('_').str[0]==df.patient_id).all()
    z = np.load(out/'logits.npz')
    return df, {k:softmax(z[k].astype(float),axis=1) for k in KEYS}, dict(z)


def partition(y,patients,n,seed):
    folds = np.full(len(y),-1)
    for i,(fit,hold) in enumerate(StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(y,y,patients)):
        assert not set(patients[fit]) & set(patients[hold])
        assert (folds[hold]<0).all() and len(np.unique(y[hold]))==5
        folds[hold] = i
    assert (folds>=0).all()
    return folds


def plans(y, patients, seed):
    outer = partition(y,patients,5,seed)
    plan = []
    for fold in range(5):
        fit,hold = np.where(outer!=fold)[0],np.where(outer==fold)[0]
        inner = partition(y[fit],patients[fit],3,100*seed+fold)
        plan.append((fit,hold,inner))
    return outer,plan


def macro(y,pred):
    cm = np.bincount(y*5+pred,minlength=25).reshape(5,5)
    return (2*cm.diagonal()/(cm.sum(0)+cm.sum(1)).clip(min=1)).mean()


def weight_grid(n):
    w = np.array([np.bincount(t,minlength=n) for t in combinations_with_replacement(range(n),DEN)])/DEN
    if DEN % n:
        w = np.vstack([w,np.full(n,1/n)])
    return np.array(sorted(w,key=lambda v: (round(float(v@v),10),tuple(v))))


def vote(x,w):
    return np.einsum('ijk,j->ik',x,w)


def weighted_candidates(x):
    w = weight_grid(x.shape[1])
    # Predictions do not depend on labels. Only the fitting rows enter grid selection.
    return w, np.stack([vote(x,v).argmax(1).astype(np.int8) for v in w])


def choose(y,w,choices,ids):
    # All weights agree where the models return the same grade.
    predictions = choices[:,ids]
    truth = y[ids]
    scores = np.zeros(len(w))
    for j in range(5):
        positive = predictions==j
        scores += 2*positive[:,truth==j].sum(1)/((truth==j).sum()+positive.sum(1))
    i = scores.argmax()
    return w[i],float(scores[i]/5)


def stack_fit(x,y,a,b,method,reg,limit=500):
    scaler = StandardScaler().fit(x[a])
    if method=='lr':
        model = LogisticRegression(C=reg,solver='lbfgs',max_iter=500,tol=1e-6)
    else:
        model = MLPClassifier(hidden_layer_sizes=(8,),activation='tanh',solver='lbfgs',alpha=reg,
                              random_state=42,max_iter=limit,tol=1e-5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(scaler.transform(x[a]),y[a])
    assert np.array_equal(model.classes_,np.arange(5))
    p = model.predict_proba(scaler.transform(x[b]))
    prior = np.bincount(y[a],minlength=5)/len(a)
    params = dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),prior=prior.tolist(),
                  iterations=int(np.max(model.n_iter_)),warnings=[str(r.message) for r in caught])
    if method=='lr':
        params.update(coef=model.coef_.tolist(),bias=model.intercept_.tolist())
    else:
        params.update(coef=[m.tolist() for m in model.coefs_],bias=[m.tolist() for m in model.intercepts_])
    return np.log(p.clip(1e-300)), np.log(prior), params


def stack(x,y,fit,hold,inner,method,limit=500):
    best = -1
    trace = []
    for reg in REG[method]:
        lp,offset = np.empty((len(fit),5)),np.empty((len(fit),5))
        warnings_count = 0
        for i in range(3):
            loc = inner==i
            lp[loc],offset[loc],params = stack_fit(x,y,fit[~loc],fit[loc],method,reg,limit)
            warnings_count += len(params['warnings'])
        for power in POWERS:
            z = lp-power*offset
            score = macro(y[fit],z.argmax(1))
            trace.append(dict(reg=reg,power=power,macro=score,inner_warnings=warnings_count))
            if score>best:
                best,selected,correction,calibration = score,reg,power,softmax(z,axis=1)
    logp,prior,params = stack_fit(x,y,fit,hold,method,selected,limit)
    params.update(reg=selected,power=correction,search=trace)
    return calibration,softmax(logp-correction*prior,axis=1),params


def margin(p,j=0):
    return np.log(p[:,j+1])-np.log(p[:,j])


def thresholds(y,cal,early):
    # Strictly greater than the chosen negative score, including the repository tie rule.
    ordered = np.sort(early[y==0])[::-1]
    result = {f't{s}':float(ordered[len(ordered)*(100-s)//100]) for s in (90,95)}
    fitted = optimize_binary_threshold(y>0,cal[:,1:].sum(1).clip(0,1),min_specificity=.90)
    result.update(t_f2=fitted['threshold'],fit_specificity=fitted['specificity'])
    return result


def combo_fit(combo,probs,z,y,plan):
    x = np.stack([probs[k] for k in combo],axis=1)
    fixed = x.mean(axis=1)
    solo = len(combo)==1
    if not solo:
        w, choices = weighted_candidates(x)
        features = np.log(x).reshape(len(x),-1)
    outputs,records = {}, []
    for fold,(fit,hold,inner) in enumerate(plan,1):
        for method in (['single'] if solo else METHODS):
            name = combo if solo else method+'_'+combo
            if method in ('single','soft'):
                cal,p = fixed[fit],fixed[hold]
                info = dict(weights=[1/len(combo)]*len(combo))
            elif method=='weighted':
                cal = np.empty((len(fit),5))
                iw = []
                for i in range(3):
                    loc = inner==i
                    v,_ = choose(y,w,choices,fit[~loc])
                    cal[loc] = vote(x[fit[loc]],v)
                    iw.append(v.tolist())
                v,train = choose(y,w,choices,fit)
                p = vote(x[hold],v)
                info = dict(weights=v.tolist(),fit_macro=train,inner_weights=iw)
            else:
                cal,p,info = stack(features,y,fit,hold,inner,method)
            early = (z[combo][fit,1]-z[combo][fit,0]) if solo else margin(cal)
            op = thresholds(y[fit],cal,early)
            records.append(dict(name=name,combo=combo,method=method,fold=fold,
                                inner_macro=macro(y[fit],cal.argmax(1)),**op,params=info))
            if name not in outputs:
                outputs[name] = np.full((len(y),5),np.nan)
            outputs[name][hold] = p
    return outputs,records


def process_seed(out,seed,df,probs,z,pool):
    y = df.level.to_numpy()
    outer,plan = plans(y,df.patient_id.to_numpy(),seed)
    if seed==42:
        np.testing.assert_array_equal(outer+1,df.previous_fold)
    assignments = {'fold':outer+1}
    for fold,(fit,hold,inner) in enumerate(plan,1):
        ids = np.zeros(len(y),dtype=int)
        ids[fit] = inner+1
        assignments[f'inner_{fold}'] = ids
    results = pool(delayed(combo_fit)(k,probs,z,y,plan) for k in [*KEYS,*COMBOS])
    predictions,records = {},[]
    for probs_by_key,entries in results:
        predictions.update(probs_by_key)
        records.extend(entries)
    # Choose across methods and subsets using only inner predictions, a separate OOF procedure.
    selected = np.empty((len(y),5))
    for fold,(_,hold,_) in enumerate(plan,1):
        winner = max((r for r in records if r['fold']==fold and r['method'] in METHODS),
                     key=lambda r:r['inner_macro'])
        selected[hold] = predictions[winner['name']][hold]
        records.append(dict(winner,selected=winner['name'],name='nested',method='nested'))
    predictions['nested'] = selected
    for p in predictions.values():
        np.testing.assert_allclose(p.sum(1),1,atol=1e-12,rtol=0)
        assert np.isfinite(p).all() and p.min()>0
    pd.DataFrame(assignments).to_csv(out/f'folds_{seed}.csv',index=False)
    np.savez_compressed(out/f'oof_{seed}.npz',**predictions)
    (out/f'fits_{seed}.json').write_text(json.dumps(records))
    print('Completed seed',seed,'nested macro',macro(y,selected.argmax(1)),flush=True)


def run(out):
    df,probs,z = inputs(out)
    config = dict(seeds=SEEDS,primary=SEEDS[0],outer='StratifiedGroupKFold(5), shuffled by patient',
                  inner='StratifiedGroupKFold(3), random_state=100*outer_seed+zero_based_outer_fold',
                  codes=dict(G='Global 72',D='Detail 40',F='V4 Split Frozen 5',C='ConvNeXt-Tiny 4'),
                  methods=METHODS,subsets=COMBOS,grid='all simplex weights at 0.05 plus equal',
                  tie_break='lowest squared norm then lexicographic weights, first grid point for stack ties',
                  inputs='all five natural log probabilities per member, fit-only StandardScaler for stacking',
                  regularization=REG,lr='multinomial lbfgs C, tol 1e-6',mlp='8 tanh lbfgs L2 alpha, seed 42, tol 1e-5',
                  max_iter=500,powers=POWERS,adjustment='normalize posterior / fit_class_prevalence**power',
                  tuning='inner pooled macro F1 for regularization, prior power and nested variant choice',
                  thresholds='inner OOF on outer fit only, binary >=, F2 specificity floor .90, DR1 strict > for 90/95',
                  bootstrap='paired patient percentile, 2000 draws seed 42, fixed OOF predictions')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    with parallel_config(backend='loky',inner_max_num_threads=1), Parallel(n_jobs=6) as pool:
        for seed in SEEDS:
            if not (out/f'fits_{seed}.json').exists():
                process_seed(out,seed,df,probs,z,pool)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))
