"""Validate the saved Lens predictions and replay only the selected ConvNeXt-Tiny."""
from pathlib import Path
import json
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.classification.dataset import EyePACSDataset
from src.classification.evaluation import sha256_file
from src.classification.lens_v4_data import check_patients
from src.classification.lesion_cache import cohorts
from src.classification.result_paths import new_run_id
from src.classification.train_convnext_tiny_5class import create_grade_model
from src.classification.train_detail_repool import scores
from src.eyepacs_paths import PREPROCESSED_ROOT

SOURCE = Path('runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9')
TINY = Path('results/classification/transfer_learning/convnext_tiny')
MACRO = 'val_5class_macro_f1'


def tiny_candidates(digest):
    audit = []
    for path in sorted(TINY.glob('*5class*/*/*.pt')):
        cfg = json.loads(path.with_name('config.json').read_text(encoding='utf-8'))
        state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        data = cfg.get('data', {})
        ok = (data.get('dataset') == 'clean_dataset' and state.get('split_sha256') == digest
              and data.get('split_sha256') == digest and state.get('model_name') == 'convnext_tiny'
              and cfg['classes'] == list(range(5)) and state.get('run_id') == path.parent.name)
        audit.append(dict(path=path.as_posix(), compatible=ok, epoch=state['epoch'],
                          macro_f1=state['metrics'][MACRO] if ok else None,
                          preprocessing=cfg['training']['preprocessing'],
                          split_sha256=state.get('split_sha256')))
    return audit, max((r for r in audit if r['compatible']), key=lambda r:r['macro_f1'])


@torch.inference_mode()
def replay(path, frame):
    ck = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    cfg = json.loads(path.with_name('config.json').read_text(encoding='utf-8'))
    history = pd.read_csv(path.with_name('history.csv'))
    row = history.loc[history.epoch == ck['epoch']].iloc[0]
    assert cfg['amp_dtype'] == 'bfloat16' and ck['image_size'] == 512
    assert ck['preprocessing'] == cfg['training']['preprocessing'] and cfg['training']['preprocessed']
    assert np.isclose(row[MACRO],ck['metrics'][MACRO]) and cfg['checkpoint_monitor']=='val_binary_bce'
    torch.backends.cudnn.benchmark = cfg['cudnn_benchmark']
    torch.manual_seed(cfg['training']['random_seed'])
    model = create_grade_model(False,cfg['training']['classifier_dropout'],ck['model_name'])
    model.load_state_dict(ck['model_state_dict'],strict=True)
    model.cuda().eval()
    root = PREPROCESSED_ROOT / (ck['preprocessing']+'_512')
    ds = EyePACSDataset(frame,root,preprocessing=ck['preprocessing'],preprocessed_dir=root,
                        include_names=True,use_grade_labels=True)
    loader = DataLoader(ds,batch_size=ck['batch_size'],num_workers=3,pin_memory=True,shuffle=False)
    names, labels, outputs = [], [], []
    for x,y,files in loader:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z = model(x.cuda(non_blocking=True))
        outputs.append(z.float().cpu())
        labels.extend(y.tolist())
        names.extend(Path(f).stem for f in files)
        if len(names)%900 == 0:
            print('ConvNeXt validation',len(names),flush=True)
    assert names == frame.image.tolist() and labels == frame.level.tolist()
    assert [s.split('_')[0] for s in names] == frame.patient_id.tolist()
    logits = torch.cat(outputs)
    metrics = scores(logits,torch.tensor(labels))
    delta = {k:float(metrics[k]-row[k]) for k in metrics.keys() & row.index}
    print('ConvNeXt replay minus history',delta,flush=True)
    # BF16 convolution selection can shift borderline predictions across devices/runs.
    if abs(delta[MACRO]) > .001 or abs(delta['val_5class_accuracy'])*len(frame) > 3.01:
        raise ValueError('Replay outside BF16 tolerance')
    return logits, dict(sha256=sha256_file(path), batch=ck['batch_size'],precision='CUDA BF16',
                        device=torch.cuda.get_device_name(), monitor=cfg['checkpoint_monitor'],
                        cudnn_benchmark=cfg['cudnn_benchmark'], replay_macro_f1=metrics[MACRO],
                        history_delta=delta, history_sha256=sha256_file(path.with_name('history.csv')),
                        config_sha256=sha256_file(path.with_name('config.json')))


def main():
    torch.set_num_threads(3)
    rows,digest = cohorts()
    check_patients(rows)
    frame = rows['val'].reset_index(drop=True)
    cfg = json.loads((SOURCE/'config.json').read_text())
    assert digest == cfg['split_sha256'] and sha256_file(SOURCE/'roster.csv') == cfg['roster_sha256']
    dtype = {'patient_id':str, 'image':str}
    old = pd.read_csv(SOURCE/'predictions.csv.gz',dtype=dtype,float_precision='round_trip')
    for data in (old,pd.read_csv(SOURCE/'roster.csv',dtype=dtype)):
        pd.testing.assert_frame_equal(data[frame.columns],frame,check_dtype=False)
    models, raw = {}, {}
    for key,name,epoch in [('G','global',72),('D','detail',40),('F','frozen',5)]:
        path = SOURCE/f'{name}.npy'
        assert cfg['logits_sha256'][name]==sha256_file(path) and cfg['sources'][name]['epoch']==epoch
        z = np.load(path)
        np.testing.assert_array_equal(z.argmax(1),old[name+'_pred'])
        np.testing.assert_allclose(torch.from_numpy(z).double().softmax(1),old[[f'{name}_p{i}' for i in range(5)]],
                                   rtol=0,atol=1e-14)
        raw[key] = z
        models[key] = dict(cfg['sources'][name],logits_sha256=sha256_file(path))
    candidates, chosen = tiny_candidates(digest)
    out = Path('runs/lens-ensemble')/new_run_id()
    out.mkdir(parents=True)
    print(out,chosen,flush=True)
    z,info = replay(Path(chosen['path']),frame)
    raw['C'] = z.numpy()
    models['C'] = dict(chosen,**info)
    frame['previous_fold'] = old['fold']
    frame.to_csv(out/'roster.csv',index=False)
    np.savez_compressed(out/'logits.npz',**raw)
    provenance = dict(run_id=out.name,dataset='clean_dataset',split='val',split_sha256=digest,models=models,
                      source=SOURCE.as_posix(),previous_sha256=sha256_file(SOURCE/'predictions.csv.gz'),
                      preprocessing=cfg['preprocessing'],tiny_candidates=candidates,
                      roster_sha256=sha256_file(out/'roster.csv'),logits_sha256=sha256_file(out/'logits.npz'),
                      versions={p:version(p) for p in ['torch','numpy','scipy','scikit-learn','pandas']})
    (out/'inputs.json').write_text(json.dumps(provenance,indent=2))


if __name__ == '__main__':
    main()
