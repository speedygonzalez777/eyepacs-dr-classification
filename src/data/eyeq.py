from hashlib import sha256

import pandas as pd


from src.eyepacs_paths import PROJECT_ROOT as ROOT


EYEQ_SHA256 = {
    "Label_EyeQ_train.csv": "34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480",
    "Label_EyeQ_test.csv": "209135bb0dff2d6203c445ee010cbdcb925edb5338a040dc6ae62c06649047b3",
}
QUALITY = {"0": "Good", "1": "Usable", "2": "Reject"}
GRADES = ("0", "1", "2", "3", "4")


def read_rows(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_annotations(directory=ROOT / "metadata" / "eyeq"):
    tables = []
    for filename, expected_hash in EYEQ_SHA256.items():
        path = directory / filename
        if digest(path) != expected_hash:
            raise ValueError(f"EyeQ checksum mismatch: {filename}")
        table = read_rows(path)[["image", "DR_grade", "quality"]].copy()
        if not table["image"].str.fullmatch(r"[0-9]+_(?:left|right)\.jpeg").all():
            raise ValueError(f"Unexpected EyeQ filename in {filename}")
        if not table["quality"].isin(QUALITY).all() or not table["DR_grade"].isin(GRADES).all():
            raise ValueError(f"Invalid EyeQ label in {filename}")
        table["image"] = table["image"].str.removesuffix(".jpeg")
        table["quality"] = table["quality"].map(QUALITY)
        table["source"] = filename
        tables.append(table)
    return pd.concat(tables).set_index("image")
