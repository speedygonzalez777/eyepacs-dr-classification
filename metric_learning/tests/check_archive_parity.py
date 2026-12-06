"""Replay release and archived serving code on a small fitting-only sample."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import src

from metric_learning.evaluation.export import MODELS, RELEASE_LOCK
from metric_learning.models.b0 import checked, load_deployment, sha256
from metric_learning.models.preprocess import batch_inputs, preprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive-code','archive-run','weights','images'):
        p.add_argument(f'--{name}',type=Path,required=True)
    args=p.parse_args()
    src.__path__.append(str(args.archive_code/'src'))
    from src.retinal_v11_data import global_eye
    from src.retinal_v11_deploy import serving_from

    torch.set_num_threads(3)
    protocol=json.loads((args.archive_run/'protocol.json').read_text(encoding='utf-8'))
    lock=json.loads(checked(args.archive_run/'decision_lock.json',RELEASE_LOCK).read_text(encoding='utf-8'))
    witness=json.loads((args.archive_run/'evaluation_complete.json').read_text(encoding='utf-8'))
    if protocol['config_sha256'] != sha256(args.archive_code/'configs/retinal_v11.json') or witness['lock_sha256'] != RELEASE_LOCK:
        raise ValueError('Archived configuration or lock changed')
    fit=pd.read_csv(checked(args.archive_run/'rosters/fit.csv',protocol['rosters']['fit']))
    eyes=fit.image.iloc[np.random.default_rng(11621).choice(len(fit),8,replace=False)].to_list()
    files=[args.images/f'{eye}.jpeg' for eye in eyes]
    for eye,path in zip(eyes,files,strict=True):
        for actual,known in zip(preprocess(path),global_eye(eye,512),strict=True):
            np.testing.assert_array_equal(actual,known)
    cfg=json.loads((args.archive_code/'configs/retinal_v11.json').read_text(encoding='utf-8'))
    receipt={}
    with torch.inference_mode():
        for variant,(name,count) in MODELS.items():
            model=load_deployment(args.weights/f'v11_1_b0_{variant}.pt')
            archive,_=serving_from(lock['methods'][name],lock['rules'][name],cfg)
            archive.to('cpu',memory_format=torch.channels_last)
            inputs=batch_inputs(files,'cpu')
            max_delta=0.
            for actual,original in zip(model(*inputs),archive(*inputs),strict=True):
                torch.testing.assert_close(actual,original,atol=0.,rtol=0.)
                max_delta=max(max_delta,float((actual.float()-original.float()).abs().max()))
            assert sum(p.numel() for p in model.parameters())==count
            receipt[variant]={'fitting_eyes':len(files),'max_score_delta':max_delta,
                              'preprocessing_pixel_and_mask_parity':True,'grade_and_threshold_decisions_identical':True,
                              'deployed_parameters':count}
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
