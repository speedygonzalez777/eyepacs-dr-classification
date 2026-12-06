"""Locked scoring definitions and independent scikit-learn summaries."""

import numpy as np
from sklearn.metrics import (average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, log_loss, precision_recall_fscore_support, roc_auc_score)

from ..models.b0 import ENDPOINTS


def signal_table(p, q):
    common = 1 - p[:,0]
    conditional = [p[:,g]/np.maximum(p[:,0]+p[:,g],1e-38) for g in (2,3,4)]
    return np.column_stack((common,q,common,common,common,common,*conditional,p[:,2:].sum(1)))


def endpoint_labels(y, name):
    all_eyes = np.ones(len(y),dtype=bool)
    if name == 'any_dr':
        return all_eyes,y>0
    if name == 'referable':
        return all_eyes,y>=2
    g = 1 if name == 'dr01' else int(name[-1])
    use = (y == 0) | (y == g)
    return use, y[use] == g


def summarize(y, p, scores, cutoffs):
    result = {}
    for j,key in enumerate(ENDPOINTS):
        use,target = endpoint_labels(y,key)
        value = scores[use,j]
        pred = value >= cutoffs[j]
        tn, fp, fn, tp = confusion_matrix(target,pred,labels=(False,True)).ravel()
        result[key] = {'auc':float(roc_auc_score(target,value)) if np.unique(target).size == 2 else None,
                       'ap':float(average_precision_score(target,value)) if target.any() else None,
                       'f1':f1_score(target,pred,zero_division=0), 'precision':float(tp/max(1,tp+fp)),
                       'recall':float(tp/max(1,tp+fn)), 'specificity':float(tn/max(1,tn+fp)),
                       'brier':float(np.mean((target-value)**2)) if len(target) else None,
                       'support':int(target.sum()),'eyes':len(target)}
    grade = p.argmax(1)
    prec, recall, f1, n = precision_recall_fscore_support(y,grade,labels=range(5),zero_division=0)
    result['five_grade'] = {'macro_f1':float(np.mean(f1)),'weighted_f1':float(np.average(f1,weights=n)),
                            'qwk':cohen_kappa_score(y,grade,weights='quadratic',labels=range(5)),
                            'log_loss':log_loss(y,p.astype(float)/p.sum(1,keepdims=True),labels=range(5)),
                            'confusion':confusion_matrix(y,grade,labels=range(5)).tolist(),
                            'per_grade':[{'grade':i,'precision':prec[i],'recall':recall[i],'f1':f1[i],'support':int(n[i])}
                                         for i in range(5)]}
    if result['any_dr']['auc'] is not None:
        counts = np.bincount(y,minlength=5)[1:]
        parts = [result[f'any_0{g}']['auc'] or 0. for g in (1,2,3,4)]
        result['auc_decomposition'] = float(np.average(parts,weights=counts))
        if abs(result['any_dr']['auc']-result['auc_decomposition']) > 1e-12:
            raise ValueError('Common any-DR score decomposition mismatch')
    return result
