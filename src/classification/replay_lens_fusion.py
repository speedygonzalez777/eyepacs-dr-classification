"""Replay selected classifiers on the clean validation roster. Run as a module from the project root."""
import json
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.classification.dataset import EyePACSDataset
from src.classification.detail_joint import DetailGrades
from src.classification.evaluation import sha256_file
from src.classification.lens_v4_data import (
    DETAIL_EXPORT, GLOBAL_CACHE, DETAIL_CACHE, ROOT, load_head, check_patients, cache_key, check_cache,
)
from src.classification.lens_v4_images import make_loader, normalization, transfer
from src.classification.lesion_cache import LENS_PATH, load_lens, cohorts
from src.classification.result_paths import new_run_id
from src.classification.train_lens_v4 import RESULTS, EXPERIMENTS
from src.classification.train_lens_v4_images import model_from_checkpoint, setup
from src.eyepacs_paths import PREPROCESSED_ROOT, PROJECT_ROOT


def frozen_vectors(frame, metadata, digest):
    parts = []
    for name, folder, size in [('global', GLOBAL_CACHE, 128), ('detail', DETAIL_CACHE, 2048)]:
        vectors = []
        for i in range(0, len(frame), size):
            rows = frame.iloc[i:i+size]
            path = folder / f'val-{i:05d}.pt'
            if sha256_file(path) != metadata['shards'][f'{name}/{path.name}']:
                raise ValueError(f'Changed validation embeddings in {path}')
            ck = torch.load(path, map_location='cpu', weights_only=True)
            key = ck['key']
            if name == 'detail':
                check_cache(ck, cache_key(rows, digest))
            elif (key['images'] != rows.image.tolist() or key['grades'] != rows.level.tolist()
                  or key['manifest_sha256'] != digest or key['lens_sha256'] != metadata['global_sha']):
                raise ValueError('Mismatched Global cache')
            vectors.append(ck['embedding'])
        parts.append(torch.cat(vectors))
    return torch.cat(parts, 1)


def sources():
    summary = pd.read_csv(ROOT / 'series/20261212T211556Z-82f89510/summary.csv')
    candidates = summary.query("variant == 'split' and selection == 'best'")
    best = candidates.loc[candidates.macro_f1.idxmax()]
    filename = 'best_macro_f1_model.pt'
    full = RESULTS / 'lens_v4_tiny_5class_image_split_full/20261214T231517Z-67c2ea69'
    return {
        'global': (PROJECT_ROOT / LENS_PATH, 72),
        'detail': (DETAIL_EXPORT.with_name(filename), 40),
        'frozen': (RESULTS / EXPERIMENTS['split'] / best.run_id / filename, int(best.epoch)),
        'full': (full / filename, 10),
        'detail35': (DETAIL_EXPORT.with_name('best_dr01_ap_model.pt'), 35),
    }


@torch.inference_mode()
def replay():
    device = setup(42)
    rows, digest = cohorts()
    check_patients(rows)
    frame = rows['val'].reset_index(drop=True)
    if len(frame) != 4626 or frame.patient_id.nunique() != 2489:
        raise ValueError('Unexpected validation roster')
    out = ROOT / 'prediction-fusion' / new_run_id()
    out.mkdir(parents=True)
    print(out, flush=True)
    frame.to_csv(out / 'roster.csv', index=False)
    config = dict(run_id=out.name, dataset='clean_dataset', split='val', split_sha256=digest,
                  roster_sha256=sha256_file(out/'roster.csv'), device=torch.cuda.get_device_name(),
                  versions={p: version(p) for p in ('torch','numpy','scikit-learn','pandas','opencv-python')},
                  preprocessing='RGB crop_clahe_resize 512 Global, 1024 Detail with FOV mask, ImageNet normalization',
                  precision='CUDA BF16 image models with native heads, FP32 frozen head on original cached embeddings',
                  batch_sizes=dict(global_model=16, detail=8, full=8, frozen=256), sources={})
    checkpoints = {}
    for name, (path, epoch) in sources().items():
        ck = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        history = pd.read_csv(path.with_name('history.csv'), float_precision='round_trip')
        monitor = 'val_pair_01_ap' if name == 'detail35' else 'val_5class_macro_f1'
        selected = history.loc[history[monitor].idxmax()]
        if (ck['epoch'] != epoch or ck['run_id'] != path.parent.name or ck['split_sha256'] != digest
                or selected.epoch != epoch or abs(selected[monitor]-ck['metrics'][monitor]) > 1e-10):
            raise ValueError(f'Selection mismatch for {name}')
        checkpoints[name] = ck
        config['sources'][name] = dict(path=path.relative_to(PROJECT_ROOT).as_posix(), epoch=epoch,
            run_id=ck['run_id'], sha256=sha256_file(path), selection=monitor,
            history_sha256=sha256_file(path.with_name('history.csv')),
            config_sha256=sha256_file(path.with_name('config.json')),
            history={k: float(v) for k,v in selected.items() if k.startswith('val_') and pd.notna(v)})
    (out/'sources.json').write_text(json.dumps(config, indent=2))

    def record(name, z):
        z = z.float().cpu()
        if z.shape != (len(frame), 5) or not z.isfinite().all():
            raise ValueError(f'Invalid outputs for {name}')
        hist = config['sources'][name]['history']
        expected = [[hist[f'val_grade_{i}_pred_{j}'] for j in range(5)] for i in range(5)]
        observed = np.bincount(frame.level.to_numpy()*5 + z.argmax(1).numpy(), minlength=25).reshape(5, 5)
        np.save(out / f'{name}.npy', z.numpy())
        print(name, 'confusion delta', (observed-expected).tolist(), flush=True)
        if 'validation_logits' in checkpoints[name]:
            torch.testing.assert_close(z, checkpoints[name]['validation_logits'], rtol=0, atol=0)

    head, meta, _ = load_head(sources()['frozen'][0].parent)
    vectors = frozen_vectors(frame, meta['data'], digest)
    head.to(device)
    record('frozen', torch.cat([head(x.to(device)).cpu() for x in vectors.split(256)]))

    global_model = load_lens(digest, device)
    root = PREPROCESSED_ROOT / 'crop_clahe_resize_512'
    dataset = EyePACSDataset(frame, root, preprocessing='crop_clahe_resize', preprocessed_dir=root,
                             include_names=True, use_grade_labels=True)
    outputs, names = [], []
    for images, labels, batch_names in DataLoader(dataset, batch_size=16, num_workers=2, pin_memory=True):
        names.extend(Path(s).stem for s in batch_names)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs.append(global_model(images.to(device)).float().cpu())
    if names != frame.image.tolist():
        raise ValueError('Global image order mismatch')
    record('global', torch.cat(outputs))

    full = model_from_checkpoint(checkpoints['full'], device)
    detail = {}
    for name in ('detail','detail35'):
        model = DetailGrades()
        model.load_state_dict(checkpoints[name]['model_state_dict'], strict=True)
        detail[name] = model.eval().to(device=device, memory_format=torch.channels_last)
    norm = normalization(device)
    outputs = {key: [] for key in ('full', *detail)}
    order = []
    for batch in make_loader(frame, 'val', 8, 2, 42, augment=False):
        images, labels, indices = transfer(batch, device, norm)
        order.extend(indices.tolist())
        if not np.array_equal(frame.level.to_numpy()[indices.numpy()], batch[3].numpy()):
            raise ValueError('Labels changed')
        outputs['full'].append(full(*images).cpu())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for name, model in detail.items():
                outputs[name].append(model(*images[1:]).float().cpu())
        if len(order) % 800 == 0:
            print(len(order), 'paired validation eyes', flush=True)
    if order != list(range(len(frame))):
        raise ValueError('Paired image order mismatch')
    for name, values in outputs.items():
        record(name, torch.cat(values))


if __name__ == '__main__':
    replay()
