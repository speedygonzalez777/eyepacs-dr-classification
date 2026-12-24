"""CPU checks for the paired continuation. No project data or model weights needed."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.classification.checkpoint_selection import CheckpointSelection
from src.classification.distillation import CachedGradeDistillationLoss
from src.classification.multi_teacher import Continuation
from src.classification.multi_teacher_cache import identity, tensor_sha, validate
from src.classification.multi_teacher_report import measure
from src.classification.training import train_one_epoch


def test_temper_mean_then_kl_and_lookup():
    raw = torch.arange(40, dtype=torch.float32).reshape(2, 4, 5)
    raw[:, 2:, :] = -raw[:, 2:, :]
    raw[0, 0, 2] += 9
    q = raw.softmax(-1).mean(1).requires_grad_()
    criterion = CachedGradeDistillationLoss(['a','b'], [1,3], q, 2., .5)
    labels = torch.tensor([3,1])
    target = criterion.cached_logits(['b','a'], labels)
    student = torch.tensor([[2.,0,0,-1,3],[1.,1,-2,0,1]],requires_grad=True)
    total, ce, kd = criterion(student,labels,target)
    tempered = q.flip(0).sqrt()
    tempered = tempered / tempered.sum(1,keepdim=True)
    assert not torch.allclose(tempered,(raw.flip(0)/2).softmax(-1).mean(1))
    manual = (tempered * (tempered.log() - (student/2).log_softmax(1))).sum(1).mean()
    torch.testing.assert_close(kd,4*manual)
    torch.testing.assert_close(total,.5*F.cross_entropy(student,labels)+2*manual)
    total.backward()
    assert student.grad.isfinite().all() and student.grad.norm() > 0 and q.grad is None
    with pytest.raises(ValueError):
        criterion.cached_logits(['a','b'],labels)
    with pytest.raises(KeyError):
        criterion.cached_logits(['b','missing'],labels)


def test_controlled_budget_and_selection():
    kd,ce = Continuation('kd'),Continuation('ce')
    cfg = kd.config
    assert replace(cfg,kd_weight=0.) == ce.config
    assert (cfg.batch_size,cfg.effective_batch_size,cfg.random_seed,cfg.dataloader_seed) == (16,32,42,42)
    assert cfg.kd_teacher_run is None and cfg.kd_weight == .5 and cfg.kd_temperature == 2
    rates = np.array([cfg.learning_rate*kd.schedule(i) for i in range(cfg.num_epochs)])
    np.testing.assert_allclose(rates[[0,1,24]],[1e-5,2e-5,2e-6])
    assert np.all(np.diff(rates[1:]) < 0)
    sel = CheckpointSelection(cfg.checkpoint_monitor,cfg.min_delta_val_loss,
                              cfg.early_stopping_patience,kd.first_stale_epoch-1)
    results = [sel.update(.5+j*.00001,j) for j in range(1,14)]
    assert results == [(True,False)]*12+[(True,True)]
    with pytest.raises(ValueError):
        Continuation('kd',pause=True)


def test_integrity():
    frame = pd.DataFrame(dict(image=['1_left','2_right'],patient_id=['1','2'],level=[0,3],split='train'))
    key = identity(frame,'abc')
    p = torch.full((2,4,5),.2)
    item = dict(key=key,probabilities=p,sha256=tensor_sha(p))
    assert validate(item,key) is p
    with pytest.raises(ValueError):
        validate(item,identity(frame.iloc[::-1],'abc'))
    with pytest.raises(ValueError):
        identity(frame.assign(split='val'),'abc')
    with pytest.raises(ValueError):
        identity(frame.assign(patient_id='1'),'abc')
    p[0,1,:2] = torch.tensor([.1,.3])
    with pytest.raises(ValueError):
        validate(item,key)


def test_cached_accumulation_and_clip_partial_window():
    model = torch.nn.Linear(4,5)
    opt = torch.optim.AdamW(model.parameters(),lr=2e-5)
    labels = list(range(5))
    names = list('abcde')
    dataset = [(torch.full((4,),float(i+1)),i,names[i]) for i in labels]
    loss = CachedGradeDistillationLoss(names,labels,torch.eye(5),2.,.5)
    with patch('torch.nn.utils.clip_grad_norm_',wraps=torch.nn.utils.clip_grad_norm_) as clip:
        stats = train_one_epoch(model,DataLoader(dataset,batch_size=2),loss,opt,
                                torch.amp.GradScaler(enabled=False),torch.device('cpu'),
                                accumulation_steps=2,max_grad_norm=.01)
    assert clip.call_count == 2 and opt.state[model.weight]['step'] == 2
    assert 0 < model.weight.grad.norm() <= .01001
    assert stats['train_total_loss'] == pytest.approx((stats['train_ce_loss']+stats['train_kd_loss'])/2)


def test_paired_bootstrap_and_ce():
    y = np.tile(np.arange(5),20)
    patients = np.arange(len(y))//2
    folds = patients%5+1
    p = np.eye(5)[y]*.5+.1
    records = [dict(t90=0.,t95=0.,t_f2=.6)]*5
    metrics, cm, samples = measure(y,patients,p,None,records,folds)
    assert cm == (20*np.eye(5)).tolist()
    assert metrics['val_ce'] == pytest.approx(-np.log(.6))
    assert len(samples)==2001 and np.allclose(samples.val_ce,-np.log(.6))
    assert metrics['macro_f1']==1
