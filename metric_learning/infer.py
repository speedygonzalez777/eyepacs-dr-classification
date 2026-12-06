"""Run single- or multiple-image inference and embedding extraction locally."""

import argparse
import json

import torch

from .models.b0 import ENDPOINTS, load_deployment
from .models.preprocess import batch_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--sha256')
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', default=5, type=int)
    p.add_argument('--embeddings', type=int, choices=[1280, 256])
    p.add_argument('images', nargs='+')
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    model = load_deployment(args.weights, args.device, args.sha256)
    with torch.inference_mode():
        for start in range(0, len(args.images), args.batch_size):
            filenames = args.images[start:start+args.batch_size]
            inputs = batch_inputs(filenames, args.device)
            if args.embeddings:
                for path, embedding in zip(filenames, model.embed(*inputs, args.embeddings).cpu().tolist(), strict=True):
                    print(json.dumps({'image':path, 'embedding':embedding}))
            else:
                p5, scores, pred, flags = [x.cpu().tolist() for x in model(*inputs)]
                for path, probabilities, s, predicted, decisions in zip(filenames, p5, scores, pred, flags, strict=True):
                    print(json.dumps({'image':path, 'grade_probabilities':probabilities, 'grade':predicted,
                                      'scores':dict(zip(ENDPOINTS, s, strict=True)),
                                      'decisions':dict(zip(ENDPOINTS, decisions, strict=True))}))


if __name__ == '__main__':
    main()
