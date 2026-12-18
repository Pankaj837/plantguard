"""Tennessee Eastman data: download, check, convert to compact arrays, and split by simulation run.

Source: Rieth, Amsel, Tran and Cook (2017), "Additional Tennessee Eastman Process Simulation Data for Anomaly
Detection Evaluation", Harvard Dataverse, doi:10.7910/DVN/6C3JR1. Public domain. The authors do not endorse
this project.

Run:  python -m src.plantguard.data download     (1.4 GB, free, no account)
      python -m src.plantguard.data convert      (streams one column at a time: under 1 GB of RAM)
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
NPY = ROOT / "data" / "npy"

# Dataverse file id, file name, size in bytes, MD5 (from the Dataverse file listing)
FILES = [
    (3031241, "TEP_FaultFree_Training.RData", 24_678_017, "ec126484534331f85001d8c4ebce6d17"),
    (3031240, "TEP_FaultFree_Testing.RData", 47_327_663, "38ad9810fc871026157086ae2c2f0ee9"),
    (3031242, "TEP_Faulty_Training.RData", 494_063_194, "c5f594d54c47e620ff877feb58407fda"),
    (3031243, "TEP_Faulty_Testing.RData", 836_882_037, "556bdb64c83021bc0c5f92e427753565"),
]
URL = "https://dataverse.harvard.edu/api/access/datafile/{}"

# Split by simulation run (never by row), so no run is seen in two places.
TRAIN_RUNS = range(1, 401)
VAL_RUNS = range(401, 451)
TEST_RUNS = range(451, 501)

SAMPLE_MINUTES = 3
FAULT_START = {"training": 20, "testing": 160}   # first faulty sample (1-based): hour 1 and hour 8


def md5(path: Path) -> str:
    h = hashlib.md5()                    # integrity check against the published checksum, not security
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for file_id, name, size, digest in FILES:
        path = RAW / name
        if path.exists() and path.stat().st_size == size and md5(path) == digest:
            print("ok (already here)", name)
            continue
        print(f"downloading {name} ({size / 1e6:.0f} MB)")
        urllib.request.urlretrieve(URL.format(file_id), path)   # fixed https address on dataverse.harvard.edu
        if md5(path) != digest:
            raise ValueError(f"{name}: checksum does not match the published one")
        print("ok", name)


def convert():
    """Each source file becomes data/npy/<name>/X.npy: float32, one column after another (column-major),
    so one simulation run or one sensor can be read without loading the rest. Uses under 1 GB of memory."""
    import numpy as np

    from src.plantguard.rdata import read_frame_to_npy
    for _, name, _, _ in FILES:
        out = NPY / name.replace(".RData", "")
        if (out / "columns.txt").exists():
            print("ok (already converted)", out.name)
            continue
        obj, cols, rows = read_frame_to_npy(RAW / name, out, dtype=np.float32)
        print("ok", out.name, obj, rows, "rows", len(cols), "columns")


if __name__ == "__main__":
    {"download": download, "convert": convert}[sys.argv[1] if len(sys.argv) > 1 else "download"]()
