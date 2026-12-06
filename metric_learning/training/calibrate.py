"""Fit linear probes on fitting patients and thresholds on calibration patients."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from ..evaluation.metrics import endpoint_labels, signal_table
from ..models.b0 import Backbone, ENDPOINTS, assemble, checked
from .data import Pixels, disjoint, roster
from .train import collect


def normalized(values, center):
    z = values - center
    return z/np.linalg.norm(z,axis=1,keepdims=True).clip(min=1e-8)


def fit_probe(x, y):
    center = x.mean(axis=0,dtype=np.float64).astype(np.float32)
    z = normalized(x, center)
    use = y<=1
    with threadpool_limits(limits=3):
        grade = LogisticRegression(C=1.,class_weight='balanced',max_iter=500).fit(z,y)
        scale = StandardScaler().fit(z[use])
        early = LogisticRegression(C=.1,max_iter=500).fit(scale.transform(z[use]),y[use])
    coef = early.coef_[0]/scale.scale_
    return {'center':center, 'grade_coef':grade.coef_, 'grade_intercept':grade.intercept_,
            'binary_coef':coef,'binary_intercept':float(early.intercept_[0]-coef@scale.mean_)}


def grade_calibrator(logits, labels):
    target = np.eye(5)[labels]

    def objective(values):
        scaled = logits*np.exp(values[0])
        shifted = scaled+np.r_[0.,values[1:]]
        log_prob = shifted-logsumexp(shifted,axis=1,keepdims=True)
        diff = np.exp(log_prob)-target
        loss = -(log_prob*target).sum()/len(labels)+.002*np.dot(values,values)
        return loss,np.r_[np.mean((diff*scaled).sum(1)),diff.mean(0)[1:]]+.004*values

    result = minimize(objective,np.zeros(5),method='L-BFGS-B',jac=True,bounds=[(-2,2)]+[(-6,6)]*4)
    if not result.success:
        raise RuntimeError(result.message)
    return {'scale':float(np.exp(result.x[0])),'bias':result.x[1:].tolist()}


def early_calibrator(logits, labels):
    def objective(values):
        scaled=logits*np.exp(values[0])
        score=scaled+values[1]
        err=expit(score)-labels
        loss=np.mean(np.logaddexp(0.,score)-labels*score)+.002*np.dot(values,values)
        return loss,np.r_[np.mean(err*scaled),err.mean()]+.004*values

    result=minimize(objective,np.zeros(2),method='L-BFGS-B',jac=True,bounds=[(-3,3),(-10,10)])
    if not result.success:
        raise RuntimeError(result.message)
    return {'scale':float(np.exp(result.x[0])),'bias':float(result.x[1])}


def rule_for(y, logits, early):
    use=y<=1
    grade, binary=grade_calibrator(logits,y),early_calibrator(early[use],y[use])
    probs=softmax(logits*grade['scale']+np.r_[0,grade['bias']],axis=1)
    values=signal_table(probs,expit(early*binary['scale']+binary['bias']))
    cutoffs={}
    for j,name in enumerate(ENDPOINTS):
        mask, target=endpoint_labels(y,name)
        if not target.any() or target.all():
            raise ValueError(f'Calibration requires both labels for {name}')
        p,r,t=precision_recall_curve(target,values[mask,j])
        f1=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros_like(t),where=(p[:-1]+r[:-1])>0)
        cutoffs[name]=float(t[np.flatnonzero(np.isclose(f1,f1.max(),atol=1e-12,rtol=0.))[-1]])
    return {'grade':grade,'early':binary,'cutoffs':cutoffs}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','sha256','fit','calibration','images','output'):
        p.add_argument(f'--{name}',required=True)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    fit,cal=roster(args.fit),roster(args.calibration)
    disjoint(fit,cal)
    checkpoint=torch.load(checked(args.checkpoint,args.sha256),map_location='cpu',weights_only=True)
    if checkpoint.get('update') != 3400:
        p.error('Provide the 3,400-update checkpoint')
    model=Backbone().to(args.device,memory_format=torch.channels_last)
    model.load_state_dict(checkpoint['network'],strict=True)
    dest=Path(args.output)
    dest.mkdir(parents=True,exist_ok=True)
    x=collect(model,Pixels(args.fit,fit,args.images,dest/'cache'),args.device)[0]
    z,_,grade,early=collect(model,Pixels(args.calibration,cal,args.images,dest/'cache'),args.device)
    probe=fit_probe(x,fit.level.to_numpy())
    features=normalized(z,probe['center'])
    projected=features@probe['grade_coef'].T+probe['grade_intercept']
    conditional=features@probe['binary_coef']+probe['binary_intercept']
    y=cal.level.to_numpy()
    for mode,logits,binary in [('neural',grade,early),('descriptor',projected,conditional)]:
        rule=rule_for(y,logits.astype(float),binary.astype(float))
        net=assemble(mode,checkpoint['network'],rule,probe if mode=='descriptor' else None)
        torch.save({'kind':mode,'weights':net.state_dict(),'endpoint_order':list(ENDPOINTS),
                    'source_sha256':args.sha256},dest/f'{mode}.pt')


if __name__=='__main__':
    main()
