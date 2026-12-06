"""The two V11 deployment readouts share an EfficientNet-B0 feature extractor."""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0

ENDPOINTS = ('any_dr', 'dr01', 'any_01', 'any_02', 'any_03', 'any_04',
             'conditional_02', 'conditional_03', 'conditional_04', 'referable')
WEIGHT_SHA256 = '7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934'
CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'SHA-256 mismatch for {Path(path).name}')
    return Path(path)


class Backbone(nn.Module):
    def __init__(self, with_projection=True, imagenet=None):
        super().__init__()
        stock = efficientnet_b0(weights=None)
        if imagenet is not None:
            path = checked(imagenet, WEIGHT_SHA256)
            stock.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        self.encoder = stock.features
        self.register_buffer('mean', torch.tensor((.485, .456, .406))[None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor((.229, .224, .225))[None, :, None, None], persistent=False)
        self.projection = None
        self.classifier = None
        if with_projection:
            self.projection = nn.Sequential(nn.Linear(1280, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 256))
            self.classifier = nn.Linear(256, 5)

    def descriptor(self, rgb, field):
        maps = self.encoder((rgb - self.mean) / self.std)
        mask = F.adaptive_avg_pool2d(field[:, None].float(), maps.shape[-2:]).ge(.5)
        mask = mask | ~mask.any((-2, -1), keepdim=True)
        return (maps.float() * mask).sum((-2, -1)) / mask.sum((-2, -1))

    def forward(self, rgb, field, microbatch=5):
        descriptor = torch.cat([self.descriptor(x, m) for x, m in zip(rgb.split(microbatch), field.split(microbatch), strict=True)])
        if self.projection is None:
            raise ValueError('This readout has no projection head')
        projection = F.normalize(self.projection(descriptor).float(), dim=1, eps=1e-8)
        grade = 8 * self.classifier(projection).float()
        return descriptor, projection, grade, grade[:, 1] - grade[:, 0]


class Deployment(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ('neural', 'descriptor'):
            raise ValueError(f'Unsupported readout {kind!r}')
        self.kind = kind
        self.backbone = Backbone(with_projection=kind == 'neural')
        if kind == 'descriptor':
            self.read_grade = nn.Linear(1280, 5)
            self.read_early = nn.Linear(1280, 1)
        self.register_buffer('center', torch.zeros(1280 if kind == 'descriptor' else 0))
        self.register_buffer('grade_scale', torch.ones(()))
        self.register_buffer('grade_bias', torch.zeros(4))
        self.register_buffer('early_map', torch.tensor((1., 0.)))
        self.register_buffer('cutoffs', torch.full((len(ENDPOINTS),), .5))

    def embed(self, rgb, field, dimension):
        descriptor = self.backbone.descriptor(rgb, field)
        if dimension == 1280:
            return descriptor
        if dimension != 256 or self.backbone.projection is None:
            raise ValueError('256D embeddings require the neural deployment')
        return F.normalize(self.backbone.projection(descriptor).float(), dim=1, eps=1e-8)

    def forward(self, rgb, field):
        if self.kind == 'neural':
            _, _, grade, early = self.backbone(rgb, field, len(rgb))
        else:
            descriptor = F.normalize(self.backbone.descriptor(rgb, field) - self.center, dim=1)
            grade, early = self.read_grade(descriptor), self.read_early(descriptor)[:, 0]
        p = (grade * self.grade_scale + F.pad(self.grade_bias, (1, 0))).softmax(1)
        q = (early * self.early_map[0] + self.early_map[1]).sigmoid()
        common = 1 - p[:, 0]
        conditional = [p[:, g] / (p[:, 0] + p[:, g]).clamp_min(1e-38) for g in (2, 3, 4)]
        scores = torch.stack((common, q, common, common, common, common, *conditional, p[:, 2:].sum(1)), dim=1)
        return p, scores, p.argmax(1), scores >= self.cutoffs


@torch.no_grad()
def assemble(kind, network, rule, probe=None):
    model = Deployment(kind)
    state = model.backbone.state_dict()
    model.backbone.load_state_dict({key: network[key] for key in state}, strict=True)
    if kind == 'descriptor':
        if probe is None:
            raise ValueError('Descriptor deployment requires the fitting-only probe')
        model.center.copy_(torch.as_tensor(probe['center']))
        model.read_grade.weight.copy_(torch.as_tensor(probe['grade_coef']))
        model.read_grade.bias.copy_(torch.as_tensor(probe['grade_intercept']))
        model.read_early.weight.copy_(torch.as_tensor(probe['binary_coef']).reshape(1, -1))
        model.read_early.bias.fill_(probe['binary_intercept'])
    model.grade_scale.fill_(rule['grade']['scale'])
    model.grade_bias.copy_(torch.as_tensor(rule['grade']['bias']))
    model.early_map.copy_(torch.as_tensor((rule['early']['scale'], rule['early']['bias'])))
    model.cutoffs.copy_(torch.as_tensor([rule['cutoffs'][key] for key in ENDPOINTS]))
    return model.eval()


def load_deployment(path, device='cpu', expected_sha256=None):
    if expected_sha256 is None:
        registry = json.loads((CONFIGS/'artifacts.json').read_text(encoding='utf-8'))
        info = registry['deployments'].get(Path(path).name)
        if info is None:
            raise ValueError('Pass the expected SHA-256 for an unregistered filename')
        expected_sha256 = info['sha256']
    artifact = torch.load(checked(path, expected_sha256), weights_only=True, map_location='cpu')
    if tuple(artifact['endpoint_order']) != ENDPOINTS:
        raise ValueError('Unexpected endpoint ordering')
    model = Deployment(artifact['kind'])
    model.load_state_dict(artifact['weights'], strict=True)
    return model.eval().to(device, memory_format=torch.channels_last)
