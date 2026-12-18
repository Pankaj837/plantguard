"""Shared evaluation: the fixed run splits, threshold on normal validation runs, then the untouched test runs.

Splits (by whole simulation run, the same ids in every file):
  train       normal runs 1-400 of the fault-free training file (each 25 h)
  validation  normal runs 401-450 of the fault-free testing file (48 h) -> alarm threshold
              faulty runs 401-450 of the faulty testing file          -> choosing between settings
  test        normal runs 451-500 and faulty runs 451-500 of the testing files, used once at the end
"""
import json
import time
from pathlib import Path

import numpy as np

from src.plantguard import metrics
from src.plantguard.tep import FAULT_AFTER, FAULTS, HARD_FAULTS, runs

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
TRAIN_RUNS = list(range(1, 401))
VAL_RUNS = list(range(401, 451))
TEST_RUNS = list(range(451, 501))
FF_TRAIN, FF_TEST, F_TRAIN, F_TEST = ("TEP_FaultFree_Training", "TEP_FaultFree_Testing",
                                      "TEP_Faulty_Training", "TEP_Faulty_Testing")


def normal_train():
    return runs(FF_TRAIN, 0, TRAIN_RUNS)


def evaluate(detector, name: str, split: str = "test") -> dict:
    """Threshold from normal validation runs; then scores every fault on `split` runs ('validation' or 'test')."""
    t0 = time.time()
    thr = metrics.threshold(detector.score(runs(FF_TEST, 0, VAL_RUNS)))
    run_ids = TEST_RUNS if split == "test" else VAL_RUNS
    normal_scores = detector.score(runs(FF_TEST, 0, run_ids))
    out = {"detector": name, "split": split, "threshold": thr,
           "normal": metrics.false_alarms(normal_scores, thr), "faults": {}}
    # The same "3 alarms in a row after hour 8" rule on NORMAL runs: how often it fires with no fault at all.
    # A fault whose runs_detected is near this is not really detected.
    out["normal"]["runs_with_3_in_a_row_after_hour_8"] = metrics.detection(normal_scores, thr, FAULT_AFTER["testing"])["runs_detected"]
    for f in FAULTS:
        out["faults"][f] = metrics.detection(detector.score(runs(F_TEST, f, run_ids)), thr, FAULT_AFTER["testing"])
    out["summary"] = summarise(out)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def summarise(result: dict) -> dict:
    fr = result["faults"]
    easy = [f for f in fr if int(f) not in HARD_FAULTS]
    delays = [fr[f]["median_delay_min"] for f in easy if fr[f]["median_delay_min"] is not None]
    return {"mean_detection_rate_17_faults": float(np.mean([fr[f]["detection_rate"] for f in easy])),
            "mean_detection_rate_all_20": float(np.mean([fr[f]["detection_rate"] for f in fr])),
            "false_alarm_rate": result["normal"]["false_alarm_rate"],
            "median_of_median_delays_min": float(np.median(delays)) if delays else None}


def save(name: str, data) -> Path:
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, default=float) + "\n")
    return path


def load(name: str):
    return json.loads((REPORTS / f"{name}.json").read_text())
