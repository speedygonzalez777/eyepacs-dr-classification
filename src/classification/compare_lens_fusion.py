"""Patient-grouped validation diagnostics from replay_lens_fusion outputs."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch

from src.classification.evaluation import sha256_file
from src.classification.eval_detail_spatial import resample
from src.classification.train_detail_repool import scores

GRID = np.arange(21) / 20
SEED = 42
DRAWS = 2000
MACRO = 'val_5class_macro_f1'
METRICS = ['val_pair_01_ap', 'val_pair_23_ap', 'val_dr1_recall_at_specificity_90',
           'val_dr1_recall_at_specificity_95', 'val_grade_1_f1', MACRO]


def grid(g, d):
    pg, pd = g.double().softmax(1), d.double().softmax(1)
    return [d if a == 0 else g if a == 1 else (a * pg + (1-a) * pd).log() for a in GRID]


def crossfit(y, patients, candidates, seed=SEED, *, detailed=True):
    """Select alpha on four folds only. Preserve row order in the pooled predictions."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = [z.argmax(1).numpy() for z in candidates]
    fold_id = np.zeros(len(y), dtype=int)
    pooled = torch.empty((len(y), 5), dtype=torch.float64)
    rows, sweep = [], []
    for fold, (fit, hold) in enumerate(folds.split(y, y, patients), 1):
        if set(patients[fit]) & set(patients[hold]) or fold_id[hold].any():
            raise ValueError('Patient or image overlap')
        matrices = np.stack([np.bincount(y[fit]*5 + p[fit], minlength=25).reshape(5,5) for p in preds])
        values = (2 * matrices.diagonal(axis1=1,axis2=2) /
                  (matrices.sum(1)+matrices.sum(2)).clip(min=1)).mean(1)
        k = max(range(len(values)), key=lambda j: (values[j], -abs(j-10), -j))
        sweep.extend(dict(fold=fold, alpha=a, fit_macro_f1=v) for a, v in zip(GRID, values))
        fold_id[hold] = fold
        pooled[hold] = candidates[k][hold].double()
        rows.append(dict(fold=fold, fit_eyes=len(fit), hold_eyes=len(hold),
                         fit_patients=len(set(patients[fit])), hold_patients=len(set(patients[hold])),
                         alpha=GRID[k], fit_macro_f1=values[k],
                         **(scores(pooled[hold], torch.tensor(y[hold])) if detailed else {})))
    if not fold_id.all():
        raise ValueError('Incomplete OOF coverage')
    return pooled, fold_id, rows, sweep


def replace_pair(base, donor, i):
    """Substitute only the conditional distribution, preserving the pair mass."""
    p = base.double().softmax(1)
    pair = slice(i, i+2)
    p[:, pair] = p[:, pair].sum(1, keepdim=True) * donor[:, pair].double().softmax(1)
    return p.log()


def agreement(out, df, g, d):
    y = df.level.to_numpy()
    a, b = g == y, d == y
    labels = ['both_correct','global_only','detail_only','both_wrong']
    df['outcome'] = np.select([a & b, a, b], labels[:3], default=labels[3])
    table = pd.crosstab(df.level, df.outcome).reindex(columns=labels, fill_value=0)
    table.loc['all'] = table.sum()
    table['n'] = table.sum(axis=1)
    table['oracle_accuracy'] = 1 - table.both_wrong / table.n
    table.to_csv(out/'complementarity.csv')
    pairs = pd.DataFrame(dict(level=y, global_pred=g, detail_pred=d))
    diff = pairs.loc[g != d]
    diff.value_counts().rename('eyes').to_csv(out/'disagreements_by_grade.csv')
    diff[['global_pred','detail_pred']].value_counts().rename('eyes').to_csv(out/'disagreements.csv')
    pd.crosstab(g,d,rownames=['global'],colnames=['detail']).to_csv(out/'prediction_pairs.csv')
    print(table.to_string())


def intervals(out, frame, variants, metrics, margins):
    contrasts = [(name, ref) for name in ['alpha_0.50','oof'] for ref in ['global','detail','frozen','full']]
    contrasts += [('detail','global'), ('alpha_0.50','only_01'), ('alpha_0.50','equal35'),
                  ('only_23','global'), ('outside_01','global'), ('oof','alpha_0.50')]
    for ref in ('frozen', 'full'):
        contrasts.extend([('global', ref), (ref+'_global23', ref), (ref+'_equal23', ref),
                          (ref+'_equal23', ref+'_global23')])
    y = frame.level.to_numpy()
    _, index = np.unique(frame.patient_id.to_numpy(), return_inverse=True)
    n = index.max()+1
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    w = np.vstack((np.ones(n, dtype=int), w)).astype(np.int32)
    boot = {}
    for key in sorted({k for pair in contrasts for k in pair}):
        z = variants[key]
        arm = z.argmax(1).numpy(), margins[key]
        boot[key] = resample(y, index, w, arm)
        np.testing.assert_allclose(boot[key][0], [metrics[key][k] for k in METRICS], atol=1e-10, rtol=0)
    rows = []
    for name, ref in contrasts:
        delta = boot[name]-boot[ref]
        for j, k in enumerate(METRICS):
            low, high = np.quantile(delta[1:, j], [.025, .975])
            rows.append(dict(model=name, reference=ref, metric=k, delta=delta[0,j], low=low, high=high))
    pd.DataFrame(rows).to_csv(out/'paired_deltas.csv', index=False)


def analyze(out):
    config = json.loads((out/'sources.json').read_text())
    frame = pd.read_csv(out/'roster.csv', dtype={'patient_id':str, 'image':str})
    if (config['roster_sha256'] != sha256_file(out/'roster.csv') or not frame.split.eq('val').all()
            or not frame.image.is_unique or config['dataset'] != 'clean_dataset'):
        raise ValueError('Wrong validation roster')
    y = frame.level.to_numpy()
    labels = torch.tensor(y)
    variants = {name: torch.from_numpy(np.load(out/f'{name}.npy')) for name in config['sources']}
    g, d = variants['global'], variants['detail']
    candidates = grid(g,d)
    variants.update({f'alpha_{a:.2f}': z for a,z in zip(GRID, candidates)})
    pooled, folds, cv, sweep = crossfit(y, frame.patient_id.to_numpy(), candidates)
    variants['oof'] = pooled
    frame['fold'] = folds
    frame['oof_alpha'] = np.array([row['alpha'] for row in cv])[folds-1]
    pd.DataFrame(cv).to_csv(out/'folds.csv', index=False)
    pd.DataFrame(sweep).to_csv(out/'fold_search.csv', index=False)
    repeat = []
    for seed in range(SEED, SEED+30):
        alt, _, selections, _ = crossfit(y, frame.patient_id.to_numpy(), candidates, seed, detailed=False)
        repeat.append(dict(seed=seed, macro_f1=f1_score(y,alt.argmax(1).numpy(),average='macro'),
                           **{f"alpha_fold_{r['fold']}":r['alpha'] for r in selections}))
    pd.DataFrame(repeat).to_csv(out/'split_sensitivity.csv', index=False)
    variants['equal35'] = grid(g,variants['detail35'])[10]
    # Preserve exact native margins (including BF16 ties) for conditional substitutions.
    swaps = {'only_01': ('global','alpha_0.50',0), 'only_23': ('global','alpha_0.50',2),
             'outside_01': ('alpha_0.50','global',0)}
    for ref in ('frozen', 'full'):
        swaps[ref+'_global23'] = (ref,'global',2)
        swaps[ref+'_equal23'] = (ref,'alpha_0.50',2)
    for name, (base, donor, i) in swaps.items():
        variants[name] = replace_pair(variants[base],variants[donor],i)
    agreement(out, frame, g.argmax(1).numpy(), d.argmax(1).numpy())
    metrics, cm, pred, audit, margins = {}, {}, {}, [], {}
    for name, z in variants.items():
        if not z.isfinite().all() or z.shape != (len(y), 5):
            raise ValueError(name)
        m = scores(z, labels)
        margins[name] = (z[:, [1,3]]-z[:, [0,2]]).T.double().numpy()
        if name in swaps:
            base, donor, i = swaps[name]
            for j in (0,2):
                source = donor if i == j else base
                margins[name][j//2] = margins[source][j//2]
                prefixes = ('val_pair_01_', 'val_dr01_', 'val_dr1_recall_', 'val_dr0_specificity_') if j == 0 else ('val_pair_23_',)
                m.update({k:v for k,v in metrics[source].items() if k.startswith(prefixes)})
        metrics[name] = m
        cm[name] = [[m[f'val_grade_{i}_pred_{j}'] for j in range(5)] for i in range(5)]
        if name in config['sources']:
            history = config['sources'][name]['history']
            for key in m.keys() & history.keys():
                audit.append(dict(model=name, metric=key, replay=m[key], history=history[key],
                                  abs_delta=abs(m[key]-history[key])))
            if abs(m[MACRO]-history[MACRO]) > 1e-10:
                raise ValueError(f'Checkpoint mismatch for {name}')
        pred[name+'_pred'] = z.argmax(1).numpy()
        for i, p in enumerate(z.double().softmax(1).T.numpy()):
            pred[f'{name}_p{i}'] = p
    pd.concat([frame,pd.DataFrame(pred)],axis=1).to_csv(out/'predictions.csv.gz',index=False)
    pd.DataFrame(audit).sort_values(['model','metric']).to_csv(out/'replay_checks.csv',index=False)
    results = pd.DataFrame.from_dict(metrics, orient='index').rename_axis('model')
    results.to_csv(out/'metrics.csv')
    (out/'confusion.json').write_text(json.dumps(cm, indent=2))
    print(results[[MACRO,'val_5class_accuracy','val_5class_qwk',*METRICS[:2],'val_grade_1_f1',
                   'val_grade_3_f1','val_binary_tuned_f2']].round(5).to_string(), flush=True)
    config.update(grid=GRID.tolist(), formula='alpha*global + (1-alpha)*detail in probability space',
                  cv='5-fold StratifiedGroupKFold shuffled by patient_id, pooled OOF',
                  seed=SEED, sensitivity_seeds=list(range(SEED,SEED+30)),
                  selection='max four-fold macro F1, nearest to 0.50 then smaller alpha',
                  binary_threshold=.5, tuning_min_specificity=.90, dr1_specificities=[.90,.95],
                  threshold_scope='retrospective on evaluated validation rows including pooled OOF',
                  bootstrap=dict(unit='patient', draws=DRAWS, seed=SEED, fixed_predictions=True),
                  logits_sha256={k:sha256_file(out/f'{k}.npy') for k in config['sources']})
    (out/'config.json').write_text(json.dumps(config, indent=2))
    intervals(out, frame, variants, metrics, margins)


if __name__ == '__main__':
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        analyze(Path(sys.argv[1]))
