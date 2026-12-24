"""Independent checks on exported scores, fit-only transformations and patient partitions."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score, cohen_kappa_score, confusion_matrix, fbeta_score
from threadpoolctl import threadpool_limits

from src.classification.ensemble_cv import inputs, SEEDS, METHODS, COMBOS


def check_stack(rec,probs,fit,hold,y):
    params = rec['params']
    x = np.log(np.column_stack([probs[k] for k in rec['combo']]))
    np.testing.assert_allclose(params['mean'],x[fit].mean(0),atol=1e-12)
    np.testing.assert_allclose(params['scale'],x[fit].std(0),atol=1e-12)
    np.testing.assert_allclose(params['prior'],np.bincount(y[fit])/len(fit))
    x = (x[hold]-params['mean'])/params['scale']
    if rec['method']=='mlp':
        a,b = map(np.array,params['coef'])
        u,v = params['bias']
        scores = np.tanh(x@a+u)@b+v
    else:
        scores = x@np.array(params['coef']).T+params['bias']
    assert not params['warnings'] and not any(s['inner_warnings'] for s in params['search'])
    return softmax(scores-params['power']*np.log(params['prior']),axis=1)


def verify(out):
    df,probs,z = inputs(out)
    y = df.level.to_numpy()
    ms = pd.read_csv(out/'metrics_by_seed.csv').set_index(['seed','name'])
    cm = json.loads((out/'confusion.json').read_text())
    csv = pd.read_csv(out/'predictions_oof.csv.gz',dtype={'patient_id':str},float_precision='round_trip')
    pd.testing.assert_frame_equal(df.iloc[:,:5],csv.iloc[:,:5])
    checked = 0
    for seed in SEEDS:
        target = out/'resolved'
        folds = pd.read_csv(out/f'folds_{seed}.csv')
        assert folds.groupby(df.patient_id).nunique().max().max()==1
        assert (folds.fold.to_numpy()==df.previous_fold).all() if seed==42 else True
        pred = dict(np.load(target/f'oof_{seed}.npz'))
        pred['control_F'] = np.load(target/f'control_F_{seed}.npy')
        records = json.loads((target/f'fits_{seed}.json').read_text())
        records += json.loads((target/f'control_F_{seed}.json').read_text())
        assert len(pred)==53 and len(records)==265
        assert all(m+'_'+k in pred for k in COMBOS for m in METHODS)
        for i in range(1,6):
            inner = folds[f'inner_{i}'].to_numpy()
            hold,fit = np.where(folds.fold==i)[0],np.where(folds.fold!=i)[0]
            assert (inner[hold]==0).all() and set(inner[fit])=={1,2,3}
            for r in [v for v in records if v['fold']==i]:
                params,name = r['params'],r['name']
                assert r['fit_specificity']>=.90
                if r['method']=='nested':
                    opts = [v for v in records if v['fold']==i and v['method'] in METHODS and
                            (name=='nested' or 'C' not in v['combo'])]
                    best = max(opts,key=lambda x:x['inner_macro'])
                    assert r['selected']==best['name']
                    expected = pred[r['selected']][hold]
                elif r['method']=='prior':
                    base = pred[name.removeprefix('prior_')]
                    freq = np.bincount(y[fit])/len(fit)
                    expected = softmax(np.log(base[hold])-params['power']*np.log(freq),axis=1)
                elif 'weights' in params:
                    w = np.array(params['weights'])
                    assert np.isclose(w.sum(),1) and w.min()>=0
                    expected = sum(a*probs[k][hold] for a,k in zip(w,r['combo'],strict=True))
                else:
                    expected = check_stack(r,probs,fit,hold,y)
                np.testing.assert_allclose(expected,pred[name][hold],atol=1e-11,rtol=0)
                checked += 1
        for name,p in pred.items():
            top = p.argmax(1)
            row = ms.loc[seed,name]
            np.testing.assert_array_equal(confusion_matrix(y,top),cm[str(seed)][name])
            np.testing.assert_allclose(f1_score(y,top,average='macro'),row.macro_f1,atol=1e-12)
            np.testing.assert_allclose(cohen_kappa_score(y,top,weights='quadratic'),row.qwk,atol=1e-12)
            if seed==42:
                np.testing.assert_array_equal(top,csv[name+'_pred'])
                np.testing.assert_allclose(csv[[name+f'_p{i}' for i in range(5)]],p,atol=1e-14)
                op = sorted([v for v in records if v['name']==name],key=lambda v:v['fold'])
                tuned = p[:,1:].sum(1)>=np.array([v['t_f2'] for v in op])[folds.fold-1]
                np.testing.assert_array_equal(tuned,csv[name+'_tuned_positive'])
                np.testing.assert_allclose(fbeta_score(y>0,tuned,beta=2),row.tuned_f2)
                for s in (90,95):
                    margin = z[name][:,1]-z[name][:,0] if name in z else np.log(p[:,1])-np.log(p[:,0])
                    above = margin>np.array([v[f't{s}'] for v in op])[folds.fold-1]
                    np.testing.assert_array_equal(above,csv[name+f'_dr1_at{s}'])
                    np.testing.assert_allclose(above[y==1].mean(),row[f'dr1_recall{s}'])
                    np.testing.assert_allclose(1-above[y==0].mean(),row[f'dr0_spec{s}'])
    audit = dict(eyes=len(y),patients=df.patient_id.nunique(),partitions=len(SEEDS),variants=len(pred),
                 fold_predictions_checked=checked,pooled_matrices_checked=len(ms),
                 scaler_and_parameter_replay=True,disjoint_patients=True,primary_operating_points=True)
    (out/'verification.json').write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        verify(Path(sys.argv[1]))
