"""Paired validation analysis of committed predictions. No refitting of benchmark ensembles."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from src.classification.ensemble_cv import inputs, thresholds
from src.classification.ensemble_metrics import decisions, resampled, score
from src.classification.evaluation import sha256_file
from src.classification.grade_resume import LAST_CHECKPOINT, load_run, save_checkpoint, write_run_metadata
from src.classification.multi_teacher_cache import BENCH, roster, read_cache, tensor_sha

BASE = ('G','D','F','C','soft_GDFC','soft_GDF','lr_FC','lr_GDC','lr_GFC','mlp_GDC',
        'weighted_GDF','prior_soft_FC','nested')
FILES = {
    'resolved/oof_42.npz': '273a13bb64e7a1b2f8c1c6dd174701f3eced780c1363d9cb81ad40d65e35047d',
    'resolved/fits_42.json': '33898b13b2245a7dee67a1e44ef5fba7c1bf112d4d24d1c23c2363c755d9f78c',
    'folds_42.csv': '5412ba14d45ff034e16040b285d689e9ac302cabc6a7abcf537a38bff4177d51',
}


def references(frame):
    for path, digest in FILES.items():
        if sha256_file(BENCH/path) != digest:
            raise ValueError(f'Benchmark file changed: {path}')
    df, _, logits = inputs(BENCH)
    idx = pd.Index(df.image).get_indexer(frame.image)
    cols = ['image','patient_id','level','split']
    pd.testing.assert_frame_equal(df.iloc[idx][cols].reset_index(drop=True),
                                  frame[cols].reset_index(drop=True), check_dtype=False)
    fold = pd.read_csv(BENCH/'folds_42.csv').fold.to_numpy()[idx]
    if frame.assign(fold=fold).groupby('patient_id').fold.nunique().max() != 1:
        raise ValueError('Patient crosses folds')
    fits = json.loads((BENCH/'resolved/fits_42.json').read_text())
    with np.load(BENCH/'resolved/oof_42.npz') as data:
        p = {name:data[name][idx] for name in BASE}
    z = {name:logits[name][idx].astype(float) for name in 'GDFC'}
    np.testing.assert_allclose(p['soft_GDFC'],np.mean([p[k] for k in 'GDFC'],axis=0),atol=1e-10)
    records = {k:sorted([r for r in fits if r['name']==k],key=lambda r:r['fold']) for k in BASE}
    if any([r['fold'] for r in group] != list(range(1,6)) for group in records.values()):
        raise ValueError('Missing benchmark calibration')
    return p,z,records,fold


def student(root, arm, frame, digest, q_hash, out):
    directory = root / f'v2-{arm}-seed42'
    meta, state, _ = load_run(directory)
    protocol, config = meta['paired'], meta['training']
    history = pd.DataFrame(state['history'])
    if (protocol['arm'] != arm or meta['data']['split_sha256'] != digest
            or protocol['validation_images'] != frame.image.tolist()
            or protocol['validation_patients'] != frame.patient_id.tolist()
            or protocol['validation_labels'] != frame.level.tolist()
            or len(history) != len(state['validation']) or state['checkpoint']['epoch'] != len(history)
            or (len(history) != config['num_epochs'] and
                state['early_stopping']['stale_epochs'] < config['early_stopping_patience'])
            or (arm == 'kd' and meta['distillation_teacher']['q_sha256'] != q_hash)):
        raise ValueError(f'Incomplete or unaligned {arm}')
    best = torch.load(directory/'best_macro_f1_model.pt', weights_only=True,map_location='cpu',mmap=True)
    if (best['epoch'] != history.val_5class_macro_f1.idxmax()+1 or best['run_id'] != directory.name
            or best['metrics']['val_5class_macro_f1'] != history.val_5class_macro_f1.max()):
        raise ValueError('Selection mismatch')
    save_checkpoint(out/f'{arm}_student.pt', {k:v for k,v in best.items()
        if k not in ('optimizer_state_dict','scaler_state_dict','scheduler_state_dict','distillation_teacher')})
    return history, state['validation'], best['epoch']


def measure(y, patients, p, z, records, fold):
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Invalid validation probabilities')
    np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    cells, curves, _ = decisions(y,p,z,records,fold)
    metrics = score(y,cells,curves,y>=0)
    losses = -np.log(np.maximum(p[np.arange(len(y)),y],np.finfo(float).tiny))
    metrics['val_ce'] = losses.mean()
    # A small smoke draw can lose a grade. Exclude only its undefined endpoints.
    with np.errstate(invalid='ignore'):
        draws = resampled(y,cells,curves,patients,loss=losses)
    if len(y) == 4626 and not np.isfinite(draws.values).all():
        raise ValueError('Undefined bootstrap metric on the complete cohort')
    np.testing.assert_allclose(draws.iloc[0],[metrics[k] for k in draws.columns],atol=1e-10)
    return metrics, cells[:,:25].sum(0).reshape(5,5).tolist(), draws


def differences(draws):
    pairs = [('kd_best','ce_best'),('kd_matched','ce_matched')]
    pairs += [(a,b) for a in ('kd_best','ce_best','kd_matched','ce_matched') for b in BASE]
    rows = []
    for a,b in pairs:
        delta = draws[a]-draws[b]
        bounds = np.nanquantile(delta.iloc[1:],[.025,.975],axis=0)
        rows.extend(dict(model=a,reference=b,metric=k,delta=d,low=lo,high=hi,valid_draws=n)
                    for k,d,lo,hi,n in zip(delta.columns,delta.iloc[0],*bounds,delta.iloc[1:].count()))
    return pd.DataFrame(rows)


def markdown(frame, metrics, deltas, smoke):
    lines = ['# V2 continuation on clean_dataset validation','',
             '**Technical smoke sample only. No efficacy claims.**' if smoke else
             'Validation informed checkpoint and method selection. These are exploratory comparisons.',
             '',f'{len(frame)} eyes from {frame.patient_id.nunique()} patients. '
             'G, D, F and C denote V2 KD 72, Detail 40, Frozen 5 and ConvNeXt 4. '
             'Only their equal probability mean supplies training targets. '
             'The logistic, MLP, weighted and nested references reuse the benchmark predictions.',
             '', 'Best uses the first highest macro F1 in each run. Matched uses the last common epoch and update. '
             'The history files retain the trainer’s full-validation thresholds. '
             'The following comparisons use held-out patient folds from seed 42 for decision thresholds.',
             '', '## Five-grade performance','']
    for cols in [['epoch','updates','macro_f1','accuracy','qwk','val_ce'],
                 [c for i in range(5) for c in (f'f1_dr{i}',f'recall{i}')],
                 ['ap01','auc01','dr1_recall90','dr0_spec90','dr1_recall95','dr0_spec95','ap23','auc23'],
                 ['binary_roc_auc','binary_pr_auc','tuned_f2','tuned_recall','tuned_specificity']]:
        lines += ['|Model|'+'|'.join(cols)+'|','|---|'+'---:|'*len(cols)]
        for k,r in metrics.iterrows():
            vals = ['–' if pd.isna(r[c]) else str(int(r[c])) if c in ('epoch','updates') else f'{r[c]:.5f}' for c in cols]
            lines.append(f'|{k}|'+'|'.join(vals)+'|')
        lines.append('')
    lines += ['## KD minus CE','',
              'Paired 95% percentile intervals use 2,000 patient draws, keeping eyes together, with predictions, '
              'selections and operating points fixed. They exclude training-seed and selection uncertainty.','',
              '|Budget|Metric|Difference|95% interval|','|---|---|---:|---|']
    for row in deltas.itertuples():
        if row.reference.startswith('ce_') and row.metric in ('macro_f1','f1_dr1','f1_dr3','qwk','val_ce'):
            lines.append(f'|{row.model}|{row.metric}|{row.delta:+.5f}|[{row.low:+.5f}, {row.high:+.5f}]|')
    if not smoke:
        lines += ['', '## Interpretation', '']
        for budget in ('best','matched'):
            r = deltas[(deltas.model == 'kd_'+budget) & (deltas.reference == 'ce_'+budget)
                       & (deltas.metric == 'macro_f1')].iloc[0]
            conclusion = ('favours KD' if r.low > 0 else 'favours CE' if r.high < 0 else
                          'includes zero, so the direction of the difference remains uncertain')
            lines.append(f'At the {budget} comparison the macro F1 difference is {r.delta:+.5f}. '
                         f'The conditional 95% interval {conclusion}.')
    lines += ['', '[All differences](paired_deltas.csv) · [Metrics](metrics.csv) · '
              '[Every common epoch](matched.csv) · [Confusion matrices, true rows](confusion.json)', '']
    return '\n'.join(lines)


def compare(root, smoke):
    rows,digest = roster(smoke)
    frame = rows['val']
    q_hash = tensor_sha(read_cache(root/'cache',rows['train'],digest))
    out = root/'comparison'
    out.mkdir(exist_ok=True)
    signature = dict(benchmark=BENCH.name, split_sha256=digest, q_sha256=q_hash, smoke=smoke,
                     code=sha256_file(Path(__file__)), draws=2000, seed=42,
                     runs={k:sha256_file(root/f'v2-{k}-seed42'/LAST_CHECKPOINT) for k in ('kd','ce')})
    if (out/'config.json').exists():
        old = json.loads((out/'config.json').read_text())
        if old.get('signature') == signature and old.get('outputs') and all(
                (out/f).is_file() and sha256_file(out/f)==h for f,h in old['outputs'].items()):
            print('Skipping completed comparison')
            return
    p,z,records,fold = references(frame)
    y,patients = frame.level.to_numpy(), frame.patient_id.to_numpy()
    runs = {k:student(root,k,frame,digest,q_hash,out) for k in ('kd','ce')}
    common = min(len(h) for h,_,_ in runs.values())
    keys = ['epoch','optimizer_updates','learning_rate']
    matched = runs['kd'][0].merge(runs['ce'][0],on=keys,suffixes=('_kd','_ce'),validate='1:1')
    if len(matched)!=common:
        raise ValueError('Mismatched optimizer budgets')
    matched.to_csv(out/'matched.csv',index=False)
    selection = {}
    for arm,(hist,values,best) in runs.items():
        for label,index in [('best',best),('matched',common)]:
            k = f'{arm}_{label}'
            z[k] = values[index-1].numpy().astype(float)
            p[k] = softmax(z[k],axis=1)
            m = z[k][:,1]-z[k][:,0]
            records[k] = [thresholds(y[fit],p[k][fit],m[fit]) for fit in (fold!=j for j in range(1,6))]
            selection[k] = dict(epoch=index,updates=int(hist.optimizer_updates.iloc[index-1]))
    scores,matrices,draws = {},{},{}
    with threadpool_limits(limits=1):
        for k,v in p.items():
            scores[k], matrices[k], draws[k] = measure(y,patients,v,z.get(k),records[k],fold)
            if k in selection:
                row = runs[k.split('_')[0]][0].iloc[selection[k]['epoch']-1]
                np.testing.assert_allclose([scores[k]['macro_f1'],scores[k]['val_ce']],
                                           [row.val_5class_macro_f1,row.val_5class_ce],atol=2e-6)
                scores[k].update(selection[k])
    metrics = pd.DataFrame.from_dict(scores,orient='index')
    deltas = differences(draws)
    metrics.to_csv(out/'metrics.csv',index_label='model')
    deltas.to_csv(out/'paired_deltas.csv',index=False)
    frame.assign(fold=fold).to_csv(out/'validation.csv',index=False)
    np.savez_compressed(out/'predictions.npz',**p,**{'logits_'+k:v for k,v in z.items()})
    (out/'confusion.json').write_text(json.dumps(matrices,indent=2))
    (out/'thresholds.json').write_text(json.dumps({k:[{t:r[t] for t in ('t90','t95','t_f2')} for r in rs]
                                                     for k,rs in records.items()},indent=2))
    (out/'report.md').write_text(markdown(frame,metrics,deltas,smoke),encoding='utf-8')
    outputs = {f.name:sha256_file(f) for f in out.iterdir() if f.is_file() and f.name!='config.json'
               and not f.name.endswith('.tmp')}
    write_run_metadata(out,dict(signature=signature,outputs=outputs))
    print(out/'report.md')
