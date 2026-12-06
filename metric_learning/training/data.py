"""Private rosters and V11's patient-aware grade-balanced sampler."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..models.b0 import sha256
from ..models.preprocess import preprocess, tensors


def roster(path):
    frame = pd.read_csv(path, dtype={'image':str,'patient_id':str})
    required = {'image','patient_id','level','split'}
    if not required.issubset(frame) or frame[list(required)].isna().any().any():
        raise ValueError(f'Private roster must contain {sorted(required)} without nulls')
    if frame.split.str.lower().str.contains('test').any():
        raise ValueError('The designated test is outside this research workflow')
    if frame.image.duplicated().any() or not frame.level.isin(range(5)).all():
        raise ValueError('Expected unique eye IDs and grades 0 through 4')
    if not frame.image.str.fullmatch(r'[A-Za-z0-9_-]+').all():
        raise ValueError('Image IDs must be simple basenames without extension')
    return frame


def disjoint(*frames):
    seen = set()
    for frame in frames:
        patients = set(frame.patient_id)
        if seen.intersection(patients):
            raise ValueError('The roles share a patient')
        seen.update(patients)


def image_path(root, eye):
    return Path(root) / f'{eye}.jpeg'


def sample_schedule(frame, grade_counts, updates, seed):
    rng = np.random.default_rng(seed)
    labels, patients = frame.level.to_numpy(), frame.patient_id.to_numpy()
    pools = [np.flatnonzero(labels == g) for g in range(5)]
    orders = [rng.permutation(pool) for pool in pools]
    offsets = [0] * 5
    batches = []
    for _ in range(updates):
        batch, seen = [], set()
        for g, count in enumerate(grade_counts):
            if count > 0 and not len(pools[g]):
                raise ValueError(f'No fitting eyes for grade {g}')
            accepted = attempts = 0
            while accepted < count:
                if attempts > 2 * len(pools[g]):
                    raise ValueError(f'Insufficient distinct patients in grade {g} for this batch')
                if offsets[g] == len(orders[g]):
                    orders[g], offsets[g] = rng.permutation(pools[g]), 0
                i = orders[g][offsets[g]]
                offsets[g] += 1
                attempts += 1
                if patients[i] not in seen:
                    batch.append(i)
                    seen.add(patients[i])
                    accepted += 1
        batches.append(rng.permutation(batch))
    return np.asarray(batches)


class Pixels:
    def __init__(self, path, frame, root, cache):
        self.frame = frame
        self.labels = frame.level.to_numpy(dtype=np.int64)
        source = {'sha256':sha256(path), 'images_root':str(Path(root).resolve()),
                  'preprocessing_sha256':sha256(Path(__file__).parents[1]/'models/preprocess.py')}
        folder = Path(cache) / source['sha256']
        folder.mkdir(parents=True, exist_ok=True)
        pixels, masks, record = (folder/name for name in ('rgb.npy', 'field.npy', 'receipt.json'))
        if not record.is_file():
            px = np.lib.format.open_memmap(pixels, mode='w+', dtype=np.uint8, shape=(len(frame), 512, 512, 3))
            fov = np.lib.format.open_memmap(masks, mode='w+', dtype=np.uint8, shape=(len(frame), 512*512//8))
            cv2.setNumThreads(1)
            with ThreadPoolExecutor(max_workers=8) as pool:
                for start in range(0, len(frame), 128):
                    batch = (image_path(root, name) for name in frame.image.iloc[start:start+128])
                    for i, (rgb, field) in enumerate(pool.map(preprocess, batch), start):
                        px[i], fov[i] = rgb, np.packbits(field)
            px.flush()
            fov.flush()
            pending = record.with_suffix('.tmp')
            pending.write_text(json.dumps(source), encoding='utf-8')
            pending.replace(record)
        if json.loads(record.read_text(encoding='utf-8')) != source:
            raise ValueError('Cache provenance differs. Use a new private cache directory')
        self.rgb = np.load(pixels, mmap_mode='r', allow_pickle=False)
        self.field = np.load(masks, mmap_mode='r', allow_pickle=False)

    def at(self, indices, device):
        packed = self.field[indices]
        field = np.unpackbits(packed, axis=1).reshape(-1,512,512).astype(bool)
        return tensors(self.rgb[indices], field, device)
