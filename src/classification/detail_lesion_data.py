"""External annotation harmonisation for LensNet Detail. Only EyePACS development IDs."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json

import cv2
import numpy as np

from src.data.preprocessing import clahe_correction, crop_black_border, resize_image
from src.eyepacs_paths import PREPROCESSED_ROOT, PROJECT_ROOT


ROOT = PROJECT_ROOT.parent / "dataset/lesions"
CACHE = PROJECT_ROOT / "runs/lens_detail_lesions"
LABELS = ("MA", "HE", "EX", "SE")
SIZE = 288
GRID = 4


def fingerprint(rgb):
    # Suppress the common FOV outline and illumination gradient before comparing retinas.
    small = cv2.resize(rgb[:, :, 1], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = (small - cv2.GaussianBlur(small, (0, 0), 3))[20:108, 20:108]
    result = []
    for view in (small, small[:, ::-1]):
        ac = cv2.dct(view)[:16, :16].flatten()
        result.append(np.packbits(ac > np.median(ac)).tolist())
    return result


def eye_hashes(rows, digest):
    ids = [name for part in ("train", "val") for name in rows[part].image]
    path = CACHE / f"eye-ac256-{digest}.npy"
    if not path.exists():
        def read(name):
            bgr = cv2.imread(str(PREPROCESSED_ROOT / f"crop_resize_512/{name}.png"))
            if bgr is None or bgr.shape != (512, 512, 3):
                raise ValueError(f"Missing EyePACS development cache: {name}")
            return fingerprint(bgr)[0]

        with ThreadPoolExecutor(8) as pool:
            result = np.asarray(list(pool.map(read, ids)), dtype=np.uint8)
        with path.with_suffix(".tmp").open("wb") as stream:
            np.save(stream, result)
        path.with_suffix(".tmp").replace(path)
    values = np.load(path)
    if values.shape != (len(ids), 32) or values.dtype != np.uint8:
        raise ValueError("Invalid development hash cache")
    return ids, values


def sources():
    ddr = ROOT / "DDR/lesion_segmentation"
    for split, expected in (("train", 383), ("val", 149)):
        images = sorted((ddr / "images" / split).glob("*.jpg"))
        if len(images) != expected:
            raise ValueError(f"Incomplete DDR {split}: {len(images)} images")
        for path in images:
            masks = [ddr / "annotations" / split / c / f"{path.stem}.tif" for c in LABELS]
            if not all(m.is_file() for m in masks):
                raise ValueError(f"Incomplete pinned DDR download for {path.name}")
            yield split, path, masks
    base = ROOT / "IDRiD/A. Segmentation"
    masks = {item.stem: item for item in (base / "2. All Segmentation Groundtruths/a. Training Set").glob("*/*.tif")}
    images = sorted((base / "1. Original Images/a. Training Set").glob("*.jpg"))
    counts = [sum(f"{p.stem}_{c}" in masks for p in images) for c in LABELS]
    if len(images) != 54 or counts != [54, 53, 54, 26]:
        raise ValueError(f"Incomplete IDRiD: {len(images)} images, masks {counts}")
    for path in images:
        yield "idrid", path, [masks.get(f"{path.stem}_{c}") for c in LABELS]


def annotation(path, shape):
    if path is None or not path.exists():
        return None, "missing"
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != shape or raw.dtype != np.uint8:
        raise ValueError(f"Invalid annotation geometry/type: {path}")
    if not cv2.countNonZero(raw):
        return None, "empty"
    bins = cv2.calcHist([raw], [0], None, [256], [0, 256]).ravel()
    if cv2.countNonZero(raw) > .25 * raw.size or set(np.flatnonzero(bins)) - {0, 76, 255}:
        raise ValueError(f"Check polarity of {path}")
    return raw > 0, "positive"


def shrink(mask, size=1024):
    # Scatter every annotated pixel to its destination. Resizing class IDs loses tiny MA.
    y, x = np.nonzero(mask)
    out = np.zeros((size, size), dtype=np.uint8)
    np.bitwise_or.at(out, (((y + .5) * size / mask.shape[0]).astype(int),
                           ((x + .5) * size / mask.shape[1]).astype(int)), mask[y, x])
    return out


def pack(item):
    split, path, masks = item
    key = f"{split}-{path.stem}"
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    crop = crop_black_border(rgb)
    y0, offset = divmod(crop.ctypes.data - rgb.ctypes.data, rgb.strides[0])
    x0 = offset // 3
    h, w = crop.shape[:2]
    packed = np.zeros((h, w), np.uint8)
    states, areas, points, levels = [], [], [], []
    for j, mask_path in enumerate(masks):
        binary, state = annotation(mask_path, rgb.shape[:2])
        states.append(state)
        centers = []
        if binary is not None:
            inside = binary[y0:y0+h, x0:x0+w]
            if inside.sum() != binary.sum():
                raise ValueError(f"Annotation outside crop: {mask_path}")
            levels.append(int(cv2.imread(str(mask_path), -1).max()))
            packed[inside] |= 1 << j
            n, _, stats, _ = cv2.connectedComponentsWithStats(inside.view(np.uint8))
            centers = [[int(y+height//2), int(x+width//2)] for x, y, width, height, _ in stats[1:]]
        points.append(centers)
        areas.append(0 if binary is None else int(binary.sum()))
    info = dict(key=key, split=split, shape=[h, w], states=states, areas=areas, centers=points, values=levels,
                phash=fingerprint(crop), sha256=sha256(rgb).hexdigest())
    enhanced = clahe_correction(crop)
    support = (cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) > 10).astype(np.uint8)
    for scale in (["native", "1024"] if split == "train" else ["1024"]):
        if scale == "native":
            image, labels, valid = enhanced, packed, support
        else:
            image, labels, valid = resize_image(enhanced, 1024), shrink(packed), resize_image(support, 1024)
        planes = np.dstack((image, labels | (valid << 4)))
        dest = CACHE / f"{key}-{scale}.npy"
        info[scale] = sha256(planes).hexdigest()
        with dest.with_suffix(".tmp").open("wb") as stream:
            np.save(stream, planes)
        dest.with_suffix(".tmp").replace(dest)
    return info


def screen(records, eyes, hashes):
    accepted, excluded = [], []
    for row in records:
        reason = None
        distance = np.minimum.reduce([np.bitwise_count(hashes ^ np.uint8(code)).sum(axis=1)
                                      for code in row["phash"]])
        row["nearest_eye"] = int(distance.min())
        if row["nearest_eye"] <= 40:
            reason = f"eye-dev: {eyes[distance.argmin()]}, distance {distance.min()}"
        for previous in accepted:
            if row["sha256"] == previous["sha256"] or min(
                np.bitwise_count(np.uint8(code) ^ np.uint8(previous["phash"][0])).sum() for code in row["phash"]
            ) <= 40:
                reason = f"external: {previous['key']}"
                break
        if not any(row["areas"]):
            reason = "no supervised channels"
        if reason:
            excluded.append([row["key"], reason])
        else:
            accepted.append(row)
    return accepted, excluded


def prepare():
    from src.classification.lesion_cache import cohorts

    CACHE.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rows, digest = cohorts()
    ids, hashes = eye_hashes(rows, digest)
    print(f"Screening against {len(ids)} EyePACS development images", flush=True)
    items = list(sources())
    with ThreadPoolExecutor(4) as pool:
        records = []
        for i, record in enumerate(pool.map(pack, items), 1):
            records.append(record)
            if i % 100 == 0:
                print(i, "external images processed", flush=True)
    accepted, excluded = screen(records, ids, hashes)
    for split in ("train", "val", "idrid"):
        subset = [r for r in accepted if r["split"] == split]
        counts = np.asarray([r["areas"] for r in subset], dtype=np.int64)
        print(split, len(subset), (counts > 0).sum(axis=0), sorted(set(x for r in subset for x in r["values"])))
        if not subset or not (counts > 0).any(axis=0).all():
            raise ValueError(f"Missing supervised class in {split}")
    print("Quarantined", excluded)
    manifest = dict(schema=2, split_sha256=digest, labels=LABELS, excluded=excluded, records=accepted)
    tmp = CACHE / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, separators=(",", ":")))
    tmp.replace(CACHE / "manifest.json")


def read_manifest(digest, *, verify=False, splits=("train", "val", "idrid")):
    raw = (CACHE / "manifest.json").read_bytes()
    data = json.loads(raw)
    if data["schema"] != 2 or data["split_sha256"] != digest or tuple(data["labels"]) != LABELS:
        raise ValueError("Incompatible external data manifest")
    rows = {name: [] for name in splits}
    for row in data["records"]:
        if row["split"] not in rows:
            continue
        for scale in (("native", "1024") if row["split"] == "train" else ("1024",)):
            path = CACHE / f"{row['key']}-{scale}.npy"
            if not path.is_file() or (verify and sha256(np.load(path, mmap_mode="r")).hexdigest() != row[scale]):
                raise ValueError(f"Missing or corrupted patch source {path}")
        rows[row["split"]].append(row)
    return rows, sha256(raw).hexdigest()


@lru_cache(maxsize=32)
def mapped(key, scale):
    return np.load(CACHE / f"{key}-{scale}.npy", mmap_mode="r")


def supervision(row):
    return np.array([s == "positive" for s in row["states"]], dtype=bool)


def tile(image, index):
    # 16-pixel halo, disjoint 256x256 scoring interiors on a 1024 canvas.
    y, x = (coord * 256 - 16 for coord in divmod(index, 4))
    patch = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    sy, sx = max(0, y), max(0, x)
    window = image[sy:y+SIZE, sx:x+SIZE]
    patch[sy-y:sy-y+len(window), sx-x:sx-x+window.shape[1]] = window
    return patch


class LesionTiles:
    def __init__(self, rows, seed, samples=None):
        self.rows, self.seed, self.samples = rows, seed, samples
        self.candidates = [[r for r in rows if r["areas"][i]] for i in range(4)]
        if samples and not all(self.candidates):
            raise ValueError("No training candidate for at least one lesion type")

    def __len__(self):
        return self.samples or 16 * len(self.rows)

    def __getitem__(self, index):
        if not self.samples:
            row = self.rows[index // 16]
            return tile(mapped(row["key"], "1024"), index % 16), supervision(row)
        # Index includes epoch so persistent workers and resume produce identical crops.
        rng = np.random.default_rng([self.seed, index])
        target = int(np.searchsorted([.30, .42, .54, .66], rng.random()))
        pool = self.candidates[target] if target < 4 else self.rows
        row = pool[rng.integers(len(pool))]
        scale = "native" if rng.random() < .5 else "1024"
        image = mapped(row["key"], scale)
        shape = np.array(image.shape[:2])
        if target < 4:
            points = row["centers"][target]
            point = points[rng.integers(len(points))]
            center = (np.array(point) + .5) * shape / row["shape"]
            top = np.clip(center - rng.integers(24, SIZE-24, size=2), 0, shape-SIZE).astype(int)
        else:
            for _ in range(12):
                top = rng.integers(shape-SIZE+1)
                if image[tuple(top+SIZE//2)][3] & 16:
                    break
        y, x = top
        patch = image[y:y+SIZE, x:x+SIZE]
        if rng.random() < .5:
            patch = patch[:, ::-1]
        patch = np.rot90(patch, rng.integers(4)).copy()
        if rng.random() < .8:
            lut = np.arange(256, dtype=np.float32) / 255.
            lut = (lut ** rng.uniform(.87, 1.15) - .4) * rng.uniform(.85, 1.15) + rng.uniform(.34, .46)
            table = np.clip(lut[:, None] * rng.uniform(245, 265, (1, 3)), 0, 255).astype(np.uint8)
            patch[:, :, :3] = cv2.LUT(patch[:, :, :3], table.reshape(256, 1, 3))
        return patch, supervision(row)


class EpochIndices:
    def __init__(self, length):
        self.length = length
        self.epoch = 0

    def __iter__(self):
        return iter(range(self.epoch * self.length, (self.epoch+1) * self.length))

    def __len__(self):
        return self.length


def loader(rows, batch, workers, seed, samples=None):
    import torch
    from torch.utils.data import DataLoader

    return DataLoader(LesionTiles(rows, seed, samples), batch_size=batch, num_workers=workers,
                      sampler=EpochIndices(samples) if samples else None,
                      generator=torch.Generator().manual_seed(seed), pin_memory=True,
                      prefetch_factor=2 if workers else None, persistent_workers=bool(workers),
                      worker_init_fn=worker_init)


def worker_init(_):
    cv2.setNumThreads(1)


def audit_ma(row):
    native = mapped(row["key"], "native")[:, :, 3] & 1
    small = mapped(row["key"], "1024")[:, :, 3] & 1
    n, component = cv2.connectedComponents(native)
    if n-1 != len(row["centers"][0]):
        raise ValueError(f"Incorrect MA component count for {row['key']}")
    nearest = cv2.resize(component, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    lost = n - np.unique(nearest).size  # background present at both resolutions
    if not np.array_equal(small, shrink(native)):
        raise ValueError(f"Missing MA labels after resizing {row['key']}")
    return n-1, lost


def audit():
    from src.classification.lesion_cache import cohorts

    cv2.setNumThreads(1)
    _, digest = cohorts()
    rows, key = read_manifest(digest, verify=True)
    summary = dict(manifest_sha256=key, source_images=len(list(sources())), labels=LABELS)
    for split, records in rows.items():
        states = np.array([r["states"] for r in records])
        summary[split] = {state: (states == state).sum(axis=0).tolist()
                          for state in ("positive", "missing", "empty")}
    with ThreadPoolExecutor(4) as pool:
        counts = list(pool.map(audit_ma, rows["train"]))
    total, lost = np.sum(counts, axis=0).tolist()
    summary["train_ma"] = dict(components=total, lost_nearest=lost, lost_or_projection=0)
    (CACHE / "audit.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    prepare()
