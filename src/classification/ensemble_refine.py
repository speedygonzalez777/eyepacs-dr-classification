"""Extend the MLP iteration cap only where an inner or outer fit warned. Preserve the initial run."""
import json
from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from scipy.special import softmax

from src.classification.ensemble_cv import (SEEDS, METHODS, POWERS, inputs, plans, stack, thresholds,
                                               margin, macro)

LIMIT = 2000


def warned(params):
    return bool(params.get('warnings')) or any(s['inner_warnings'] for s in params.get('search',[]))


def retry(rec,probs,y,plan):
    fit,hold,inner = plan[rec['fold']-1]
    x = np.log(np.column_stack([probs[k] for k in rec['combo']]))
    cal,p,params = stack(x,y,fit,hold,inner,'mlp',LIMIT)
    op = thresholds(y[fit],cal,margin(cal))
    return dict(rec,params=params,inner_macro=macro(y[fit],cal.argmax(1)),**op),p


def prior_control(base,y,fit,hold,inner):
    # Diagnostic only. Apply prior adjustment without fitting a classifier.
    offset = np.empty((len(fit),5))
    for j in range(3):
        part = fit[inner!=j]
        offset[inner==j] = np.log(np.bincount(y[part],minlength=5)/len(part))
    logp = np.log(base[fit])
    power = max(POWERS,key=lambda b:macro(y[fit],(logp-b*offset).argmax(1)))
    prior = np.bincount(y[fit],minlength=5)/len(fit)
    return (softmax(logp-power*offset,axis=1),
            softmax(np.log(base[hold])-power*np.log(prior),axis=1),power)


def extend(out,seed,df,probs,pool):
    final = out/'resolved'
    y = df.level.to_numpy()
    outer,plan = plans(y,df.patient_id.to_numpy(),seed)
    np.testing.assert_array_equal(outer+1,pd.read_csv(out/f'folds_{seed}.csv').fold)
    raw = json.loads((out/f'fits_{seed}.json').read_text())
    records = {(r['name'],r['fold']):r for r in raw if r['method']!='nested'}
    pred = dict(np.load(out/f'oof_{seed}.npz'))
    bad = [r for r in records.values() if r['method']=='mlp' and warned(r['params'])]
    before = macro(y,pred['nested'].argmax(1))
    for rec,p in pool(delayed(retry)(r,probs,y,plan) for r in bad):
        key = rec['name'],rec['fold']
        records[key] = rec
        pred[key[0]][outer==key[1]-1] = p
    entries = list(records.values())
    for name in ['F','soft_FC']:
        ctrl = 'prior_'+name
        pred[ctrl] = np.empty((len(y),5))
        for fold,(fit,hold,inner) in enumerate(plan,1):
            cal,p,power = prior_control(pred[name],y,fit,hold,inner)
            pred[ctrl][hold] = p
            entries.append(dict(name=ctrl,combo=name.split('_')[-1],method='prior',fold=fold,
                                inner_macro=macro(y[fit],cal.argmax(1)),params=dict(power=power),
                                **thresholds(y[fit],cal,margin(cal))))
    for procedure in ['nested','nested_lens']:
        pred[procedure] = np.empty((len(y),5))
        for fold,(_,hold,_) in enumerate(plan,1):
            r = max((r for r in records.values() if r['fold']==fold and r['method'] in METHODS
                     and (procedure=='nested' or 'C' not in r['combo'])),key=lambda r:r['inner_macro'])
            pred[procedure][hold] = pred[r['name']][hold]
            entries.append(dict(r,selected=r['name'],name=procedure,method='nested'))
    for p in pred.values():
        np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-12)
        assert np.isfinite(p).all() and p.min()>0
    audit = dict(seed=seed,rerun=len(bad),remaining=sum(warned(r['params']) for r in records.values()),
                 nested_before=before,nested_after=macro(y,pred['nested'].argmax(1)))
    print(audit,flush=True)
    (final/f'audit_{seed}.json').write_text(json.dumps(audit))
    np.savez_compressed(final/f'oof_{seed}.npz',**pred)
    (final/f'fits_{seed}.json').write_text(json.dumps(entries))


def main(out):
    df,probs,_ = inputs(out)
    final = out/'resolved'
    final.mkdir(exist_ok=True)
    config = json.loads((out/'config.json').read_text())
    config.update(mlp_max_iter=LIMIT,retry='repeat all MLP searches with any convergence warnings at 500',
                  additional_controls=['prior_F','prior_soft_FC','nested_lens'],
                  nested='maximize inner OOF macro F1 across 44 ensembles, excluding prior controls')
    (final/'config.json').write_text(json.dumps(config,indent=2))
    with parallel_config(backend='loky',inner_max_num_threads=1), Parallel(n_jobs=7) as pool:
        for seed in SEEDS:
            if (final/f'fits_{seed}.json').exists():
                continue
            for _ in range(150):
                if (out/f'fits_{seed}.json').exists():
                    break
                time.sleep(2)
            extend(out,seed,df,probs,pool)


if __name__=='__main__':
    main(Path(sys.argv[1]))
