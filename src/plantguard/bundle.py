"""A small copy of everything the demo page needs (demo/bundle), so it runs without the 1.4 GB download.

It holds the trained models, the alarm limits already worked out from the normal validation runs, and the first two test
runs of every scenario (451 and 452: the first ones, not the best ones). The page runs the same models on them live;
no answer is stored.

Run:  python -m src.plantguard.bundle          (needs the data and the trained models)
"""
import shutil

import numpy as np

from src.plantguard import endtoend
from src.plantguard.baselines import PCADetector
from src.plantguard.compare import Smoothed
from src.plantguard.deep import DeepDetector
from src.plantguard.diagnose import Diagnoser, Familiarity
from src.plantguard.evaluate import F_TEST, FF_TEST, ROOT, TEST_RUNS, load
from src.plantguard.instrument import Instrument
from src.plantguard.rootcause import RootCause
from src.plantguard.tep import FAULTS, runs

FOLDER = ROOT / "demo" / "bundle"
RUNS = TEST_RUNS[:2]
LIMITS = ("threshold", "sensor_band", "still_limit")
COPIED = ("tcn_s0.pt", "dpca.npz", "diagnosis_tcn.pt", "instrument.npz")


def full_models():
    """(root cause with its detector, classifier, instrument check, familiarity, cut-offs) from models/ and the data."""
    from src.plantguard.run_rootcause import chosen
    return chosen(), Diagnoser(), Instrument.ready(), *endtoend.warning()


def models():
    """The same five, from the bundle alone."""
    c, r = load("compare"), load("rootcause")["chosen_on_validation"]
    name = c["best_on_validation"]
    if (name, r["ranker"]) != ("TCN", "dynamic PCA"):
        raise ValueError(f"the bundle holds the TCN and dynamic PCA, but the reports now choose {name} and {r['ranker']}")
    det = Smoothed(DeepDetector.load(FOLDER / "tcn_s0.pt"), c["detectors"][name]["smoothing_chosen_on_validation"])
    with np.load(FOLDER / "limits.npz") as z:
        limits = {n: z[n] for n in LIMITS}
    rc = RootCause(det, PCADetector.load(FOLDER / "dpca.npz"), r["method"], limits)
    return (rc, Diagnoser(FOLDER / "diagnosis_tcn.pt"), Instrument.ready(FOLDER / "instrument.npz"),
            Familiarity.load(FOLDER / "familiarity.npz"), load("endtoend")["warning"]["cutoffs_chosen_on_validation"])


def run(fault, run_id):
    with np.load(FOLDER / "runs.npz") as z:
        return z[f"f{fault}_r{run_id}"]


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    rc, _, _, fam, _ = full_models()
    np.savez_compressed(FOLDER / "limits.npz", **{n: getattr(rc, n) for n in LIMITS})
    np.savez_compressed(FOLDER / "familiarity.npz", bank=fam.bank_raw.astype(np.float32))
    np.savez_compressed(FOLDER / "runs.npz", **{f"f{f}_r{i}": r for f in (0, *FAULTS)
                                                for i, r in zip(RUNS, runs(F_TEST if f else FF_TEST, f, RUNS))})
    for name in COPIED:
        shutil.copyfile(ROOT / "models" / name, FOLDER / name)
    for p in sorted(FOLDER.iterdir()):
        print(f"{p.name:22s} {p.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
