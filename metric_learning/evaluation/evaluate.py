"""Score an authorized local roster and write aggregate metrics only."""

import argparse
import json

import numpy as np
import torch

from ..models.b0 import load_deployment
from ..models.preprocess import batch_inputs
from ..training.data import image_path, roster
from .metrics import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('weights','manifest','images'):
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--sha256')
    parser.add_argument('--scope', choices=('observed-v11-reserve','authorized-external-validation'),required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    frame = roster(args.manifest)
    model = load_deployment(args.weights,args.device,args.sha256)
    p, score = [],[]
    with torch.inference_mode():
        for start in range(0,len(frame),5):
            files = [image_path(args.images,eye) for eye in frame.image.iloc[start:start+5]]
            probs, scores, _, _ = model(*batch_inputs(files,args.device))
            p.append(probs.cpu().numpy())
            score.append(scores.cpu().numpy())
    metrics = summarize(frame.level.to_numpy(),np.concatenate(p),np.concatenate(score),model.cutoffs.cpu().numpy())
    print(json.dumps({'scope':args.scope,'patients':frame.patient_id.nunique(),'metrics':metrics},indent=2))


if __name__ == '__main__':
    main()
