"""Download pinned public lesion archives. Never overwrite an unexpected file."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, sha1
import json
from pathlib import Path
import time
from zipfile import ZipFile

import httpx

ROOT = Path(__file__).resolve().parents[2] / "dataset" / "lesions"
DDR = "kasanii/DDR-dataset"
DDR_REF = "40a964254869c3aafe6567a7b9763c1e2d5d86d7"
IDRID = "MahsaTorki/IDRiD_Dataset"
IDRID_REF = "7c955d60f474265ecd3730df309826089c4444f2"
IDRID_SHA = "f9a7fc0f7d228e326ca8ba61cfc99d54de689c52e44f52bde9917c78b07a1eaf"


def download(client, url, dest, digest, git=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    def checksum(path):
        value = sha1(f"blob {path.stat().st_size}\0".encode()) if git else sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024*1024), b""):
                value.update(chunk)
        return value.hexdigest()

    if dest.exists():
        if checksum(dest) != digest:
            raise ValueError(f"Existing file checksum mismatch: {dest}")
        return
    tmp = dest.with_name(dest.name+".part")
    for attempt in range(6):
        try:
            with client.stream("GET", url) as r:
                r.raise_for_status()
                with tmp.open("wb") as stream:
                    for part in r.iter_bytes(256*1024):
                        stream.write(part)
            if checksum(tmp) != digest:
                raise ValueError(f"Download checksum failed: {dest}")
            tmp.replace(dest)
            return
        except (httpx.HTTPError, ValueError):
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def ddr(client):
    meta = client.get(f"https://huggingface.co/api/datasets/{DDR}/revision/{DDR_REF}?blobs=true")
    meta.raise_for_status()
    files = []
    for item in meta.json()["siblings"]:
        path = item["rfilename"]
        parts = path.split("/")
        if parts[0] != "lesion_segmentation" or len(parts) < 4 or parts[2] not in ("train", "valid", "val"):
            continue
        if parts[1] not in ("images","annotations") or ".." in parts or "\\" in path:
            continue
        files.append(item)
    if len(files) != 2660:
        raise ValueError(f"DDR expected 532 images and 2128 annotations, got {len(files)} files")
    def fetch(item):
        path = item["rfilename"]
        dest = ROOT / "DDR" / path
        download(client, f"https://huggingface.co/datasets/{DDR}/resolve/{DDR_REF}/{path}",
                 dest, item.get("lfs", {}).get("sha256", item["blobId"]), "lfs" not in item)
    files.sort(key=lambda i: (Path(i["rfilename"]).stem, i["rfilename"]))
    with ThreadPoolExecutor(10) as pool:
        for i, _ in enumerate(pool.map(fetch, files),1):
            if i%250 == 0:
                print(i, "DDR files verified", flush=True)
    (ROOT/"DDR"/"source.json").write_text(json.dumps(files))


def idrid(client):
    archive = ROOT / "IDRiD" / "A.Segmentation.zip"
    download(client, f"https://huggingface.co/datasets/{IDRID}/resolve/{IDRID_REF}/A.Segmentation.zip",
             archive, IDRID_SHA)
    with ZipFile(archive) as z:
        for item in z.infolist():
            parts = item.filename.replace("\\","/").split("/")
            if item.is_dir() or not any("training" in p.lower() for p in parts):
                continue
            if any(k in ("..", "") or ":" in k for k in parts):
                raise ValueError(item.filename)
            path = archive.parent.joinpath(*parts)
            if path.suffix.lower() not in (".tif",".jpg") or "optic" in item.filename.lower():
                continue
            path.parent.mkdir(parents=True,exist_ok=True)
            data = z.read(item)
            if path.exists() and path.read_bytes() != data:
                raise ValueError(path)
            if not path.exists():
                path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ddr","idrid"])
    name = parser.parse_args().dataset
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        {"ddr":ddr, "idrid":idrid}[name](client)
        print(name, "ready")
