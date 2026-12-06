"""Export the verified V11 weights from the private checkpoint and decision lock."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from ..models.b0 import ENDPOINTS, assemble, checked, sha256

RELEASE_LOCK = 'faaa34626caf0c1974ab14cd3f56d646488151da45ce86e20bd75969f1818fb2'
RELEASE_CHECKPOINT = 'e20906767187d405facb98aaeb65ca195ddcff41d072c1c4bfc2e2121f0e57c1'
MODELS = {'neural':('H_imagenet_b0',4_797_057), 'descriptor':('H_imagenet_b0_descriptor_probe',4_015_234)}


def export(checkpoint, lock, output):
    frozen = json.loads(checked(lock,RELEASE_LOCK).read_text(encoding='utf-8'))
    source = torch.load(checked(checkpoint,RELEASE_CHECKPOINT),map_location='cpu',weights_only=True)
    if source['update'] != 3400:
        raise ValueError('Expected the verified 3,400-update checkpoint')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    registry = {'original_checkpoint_sha256':RELEASE_CHECKPOINT,'original_decision_lock_sha256':RELEASE_LOCK,
                'checkpoint_updates':3400,'distribution':'Private local export','deployments':{}}
    for kind,(key,params) in MODELS.items():
        spec = frozen['methods'][key]
        if spec['sha256'] != RELEASE_CHECKPOINT or spec['update'] != 3400:
            raise ValueError('Decision lock points to another checkpoint')
        model = assemble(kind,source['network'],frozen['rules'][key],spec.get('readout_weights'))
        if sum(p.numel() for p in model.parameters()) != params:
            raise ValueError('Learned parameter count changed')
        name = f'v11_1_b0_{kind}.pt'
        path = output/name
        payload = {'kind':kind,'weights':model.state_dict(),'endpoint_order':list(ENDPOINTS),
                   'source_sha256':RELEASE_CHECKPOINT,'lock_sha256':RELEASE_LOCK}
        binary = BytesIO()
        torch.save(payload,binary)
        pending = path.with_suffix('.tmp')
        pending.write_bytes(binary.getbuffer())
        pending.replace(path)
        registry['deployments'][name] = {'sha256':sha256(path),'bytes':path.stat().st_size,'learned_parameters':params}
    (output/'artifacts.json').write_text(json.dumps(registry,indent=2)+'\n',encoding='utf-8')
    return registry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','lock','output'):
        p.add_argument(f'--{name}',required=True)
    args = p.parse_args()
    print(json.dumps(export(args.checkpoint,args.lock,args.output),indent=2))


if __name__ == '__main__':
    main()
