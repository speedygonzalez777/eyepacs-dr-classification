"""Reproduce the fixed V11.1 CE or CE + SupCon training protocol."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.nn import functional as F

from ..models.b0 import Backbone, CONFIGS, sha256
from .data import Pixels, disjoint, roster, sample_schedule


def setup_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('The archived matched training protocol requires CUDA with BF16')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    torch.set_num_threads(3)


def supervised_contrastive(z, grades, temperature=.1):
    self_mask = torch.eye(len(z), device=z.device, dtype=torch.bool)
    positives = grades[:,None].eq(grades[None,:]) & ~self_mask
    counts = positives.sum(1)
    valid = counts > 0
    if not valid.any():
        raise ValueError('SupCon needs at least one same-grade pair')
    logits = z.float() @ z.float().T / temperature
    probs = logits - logits.masked_fill(self_mask, -torch.inf).logsumexp(1,keepdim=True)
    return -(probs.masked_fill(~positives, 0).sum(1)[valid] / counts[valid]).mean()


def lr_factor(update, warmup, horizon):
    if update < warmup:
        return (update + 1) / warmup
    return .15 + .85 * (1 + math.cos(math.pi * (update - warmup) / (horizon - warmup))) / 2


@torch.inference_mode()
def collect(model, data, device):
    model.eval()
    values = []
    for start in range(0, len(data.frame), 15):
        rgb, field = data.at(slice(start, start+15), device)
        values.append([a.cpu().numpy() for a in model(rgb,field,5)])
    return [np.concatenate(v) for v in zip(*values,strict=True)]


def selection_metrics(grades, logits, early):
    logits = logits.astype(float)
    score = logsumexp(logits[:,1:], axis=1) - logits[:,0]
    use = grades <= 1
    return {'any_auc':roc_auc_score(grades>0,score),'any_ap':average_precision_score(grades>0,score),
            'dr01_auc':roc_auc_score(grades[use]==1,early[use]), 'dr01_ap':average_precision_score(grades[use]==1,early[use])}


def save(path, state):
    pending = path.with_suffix('.tmp')
    torch.save(state, pending)
    pending.replace(path)


def train(args):
    setup_cuda()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if cfg['stops'][-1] != cfg['selected_update'] or cfg['microbatch'] != 5 or cfg['side'] != 512:
        raise ValueError('The config conflicts with the archived 512-pixel, five-eye microbatch protocol')
    fit, sel = roster(args.fit), roster(args.selection)
    disjoint(fit, sel)
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=True)
    contract = {'config':sha256(args.config),'fit':sha256(args.fit),'selection':sha256(args.selection),
                'imagenet':sha256(args.imagenet),'seed':args.seed,'objective':args.objective}
    done = dest/'complete.json'
    if done.exists():
        note = json.loads(done.read_text(encoding='utf-8'))
        if note['contract'] != contract or sha256(dest/f"step_{cfg['selected_update']:05}.pt") != note['checkpoint_sha256']:
            raise ValueError('Completed run provenance changed')
        return
    schedule = sample_schedule(fit, cfg['batch_grades'], cfg['stops'][-1], args.seed+3)
    fitting = Pixels(args.fit, fit, args.images, dest/'cache')
    selection = Pixels(args.selection, sel, args.images, dest/'cache')
    torch.manual_seed(args.seed)
    model = Backbone(imagenet=args.imagenet).to('cuda', memory_format=torch.channels_last)
    parameters = [model.encoder.parameters(), model.projection.parameters(), model.classifier.parameters()]
    rates = [cfg['encoder_lr'],cfg['head_lr'],cfg['head_lr']]
    optimizer = torch.optim.AdamW([{'params':p,'lr':lr} for p,lr in zip(parameters,rates,strict=True)],
                                  weight_decay=cfg['weight_decay'], fused=True)
    checkpoint = dest/'resume.pt'
    update, history = 0, []
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['contract'] != contract:
            raise ValueError('Resume provenance changed')
        model.load_state_dict(state['network'])
        optimizer.load_state_dict(state['optimizer'])
        update, history = state['update'], state['history']
        torch.set_rng_state(state['rng_cpu'])
        torch.cuda.set_rng_state(state['rng_cuda'])
    for stop in cfg['stops']:
        if stop <= update:
            continue
        model.train()
        losses = torch.zeros((), device='cuda')
        for i in range(update, stop):
            factor = lr_factor(i, cfg['warmup'], cfg['horizon'])
            for group, lr in zip(optimizer.param_groups,rates,strict=True):
                group['lr'] = factor*lr
            indices = schedule[i]
            rgb, field = fitting.at(indices, 'cuda')
            labels = torch.as_tensor(fitting.labels[indices], device='cuda')
            rng = torch.Generator(device='cuda').manual_seed(args.seed+90_000+i)
            gain = .94 + .12*torch.rand((len(indices),1,1,1), generator=rng, device='cuda')
            rgb = (rgb * gain).clamp_(0,1).contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, projection, grade, _ = model(rgb,field,5)
            ce = F.cross_entropy(grade,labels)
            loss = ce if args.objective == 'ce' else ce + cfg['supcon_weight']*supervised_contrastive(projection,labels,cfg['temperature'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),8.)
            optimizer.step()
            losses += ce.detach()
        _, _, grade, early = collect(model, selection, 'cuda')
        hist = {'update':stop,'fitting_ce':float(losses/(stop-update)),**selection_metrics(selection.labels,grade,early)}
        history.append(hist)
        state = {'network':model.state_dict(),'update':stop,'contract':contract}
        save(dest/f'step_{stop:05}.pt',state)
        save(checkpoint,{**state,'optimizer':optimizer.state_dict(),'history':history,
                         'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state()})
        print(json.dumps(hist), flush=True)
        update = stop
    pending = done.with_suffix('.tmp')
    pending.write_text(json.dumps({'contract':contract,'checkpoint_sha256':sha256(dest/f"step_{cfg['selected_update']:05}.pt"),
                                   'history':history},indent=2)+'\n',encoding='utf-8')
    pending.replace(done)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','selection','images','imagenet','output'):
        p.add_argument(f'--{name}', required=True)
    p.add_argument('--objective',choices=['ce','supcon'],required=True)
    p.add_argument('--seed',type=int,default=11042)
    p.add_argument('--config',default=CONFIGS/'v11_1.json')
    train(p.parse_args())


if __name__ == '__main__':
    main()
