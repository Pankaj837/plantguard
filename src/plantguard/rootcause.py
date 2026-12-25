"""Stage 4: which sensors point to the cause? Two ways of ranking, scored on the faults whose description names one
plant area (tep.FAULT_AREA), on the test runs:

- "largest":      sensors with the largest share of the detector's surprise in the first hour after the alarm.
- "first_moved":  sensors that left their own normal band first (3 samples in a row above the 99th percentile of
                  that sensor's surprise on normal validation runs), looking back at most 2 hours from the alarm
                  (a live system does not know the fault start); ties go to the larger surprise. Idea: the cause
                  usually moves before the effects it spreads to.

A run counts as a hit when one of the top 3 sensors belongs to the fault's area. Chance level (three random
sensors) is reported next to it. Runs where the detector never alarms are counted, not scored.
"""
from math import comb

import numpy as np

from src.plantguard import metrics
from src.plantguard.evaluate import F_TEST, FF_TEST, TEST_RUNS, VAL_RUNS
from src.plantguard.tep import CONTINUOUS, FAULT_AFTER, FAULT_AREA, FAULTS, MEASURED, SENSORS, fill_bad, runs, sensor_index, still

HOUR = 20                                         # samples in one hour (3 minutes each)
LOOK_BACK = 40                                    # samples before the alarm searched by "first_moved"
TOP = 3


def chance(area: str, top: int = TOP) -> float:
    k, n = len(sensor_index(area)), len(SENSORS)
    return 1 - comb(n - k, top) / comb(n, top)


class RootCause:
    """`detector` raises the alarm; `ranker` (default: the same detector) supplies per-sensor surprise;
    `method` is "largest" or "first_moved"; `limits`: saved threshold, sensor_band and still_limit (bundle.py), else they
    are worked out from the normal validation runs."""
    def __init__(self, detector, ranker=None, method="largest", limits=None):
        self.detector, self.ranker, self.method = detector, ranker or detector, method
        if limits is not None:
            self.threshold, self.sensor_band, self.still_limit = float(limits["threshold"]), limits["sensor_band"], limits["still_limit"]
            return
        normal = runs(FF_TEST, 0, VAL_RUNS)
        self.threshold = metrics.threshold(detector.score(normal))
        c = self.ranker.contributions(normal).reshape(-1, len(SENSORS))
        self.sensor_band = np.quantile(c, 0.99, axis=0)
        self.still_limit = 2 * np.max([still(r).max(0) for r in normal], axis=0)     # twice the longest pause in normal running

    def frozen(self, run):
        """(sensors that look frozen now, whether everything stopped at once). A measurement is frozen when it has shown
        exactly the same value for twice as long as it ever did in normal validation runs. When half of the continuous
        measurements or more stop together it is the plant or the data feed, not one instrument."""
        long = still(run)[-1] >= self.still_limit
        if long[:CONTINUOUS].sum() >= CONTINUOUS / 2:
            return [], True
        return [int(j) for j in np.flatnonzero(long[:MEASURED])], False

    def alarm(self, run, start=FAULT_AFTER["testing"]):
        """Index of the first confirmed alarm from `start` on, or None."""
        return metrics.confirmed_alarm(self.detector.score(run[None])[0] > self.threshold, start)

    def ranked(self, run, alarm):
        """Sensor indices, best first, using the chosen method."""
        return self.suspects(run, alarm)[0 if self.method == "largest" else 1]

    def suspects(self, run: np.ndarray, alarm: int):
        """run: (T, 52). Both rankings (lists of sensor indices, best first) for an alarm at that index."""
        run, _ = fill_bad(run, self.ranker.mean)
        contrib = self.ranker.contributions(run[None])[0]                    # (T, 52)
        start = max(0, alarm - LOOK_BACK)
        window = contrib[alarm:alarm + HOUR].mean(0)
        largest = list(np.argsort(-window))
        end = min(alarm + HOUR, len(run))
        firsts = []
        for j in range(len(SENSORS)):
            i = metrics.confirmed_alarm(contrib[:end, j] > self.sensor_band[j], start)
            firsts.append(np.inf if i is None else i)
        first_moved = sorted(range(len(SENSORS)), key=lambda j: (firsts[j], -window[j]))
        return largest, first_moved


def evaluate(detector, name: str, ranker=None, run_ids=TEST_RUNS) -> dict:
    rc = RootCause(detector, ranker)
    out = {"detector": name, "top": TOP, "run_ids": [run_ids[0], run_ids[-1]], "faults": {}}
    for f, area in FAULT_AREA.items():
        area_idx = set(sensor_index(area))
        hits = {"largest": [], "first_moved": []}
        examples, missed = [], 0
        for r_id, run in zip(run_ids, runs(F_TEST, f, run_ids)):
            alarm = rc.alarm(run)
            if alarm is None:
                missed += 1
                continue
            largest, first_moved = rc.suspects(run, alarm)
            hits["largest"].append(bool(area_idx & set(largest[:TOP])))
            hits["first_moved"].append(bool(area_idx & set(first_moved[:TOP])))
            if len(examples) < 2:
                examples.append({"run": r_id, "largest": [SENSORS[j][1] for j in largest[:TOP]],
                                 "first_moved": [SENSORS[j][1] for j in first_moved[:TOP]]})
        out["faults"][f] = {"fault": FAULTS[f][0], "area": area, "runs_scored": len(hits["largest"]),
                            "runs_without_alarm": missed, "chance_top3": chance(area),
                            **{f"hit_rate_{m}": (float(np.mean(h)) if h else None) for m, h in hits.items()},
                            "examples": examples}
    for m in ("largest", "first_moved"):
        vals = [v[f"hit_rate_{m}"] for v in out["faults"].values() if v[f"hit_rate_{m}"] is not None]
        out[f"mean_hit_rate_{m}"] = float(np.mean(vals))
    out["mean_chance_top3"] = float(np.mean([v["chance_top3"] for v in out["faults"].values()]))
    return out
