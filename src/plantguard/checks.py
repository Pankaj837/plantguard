"""Three checks that keep the headline numbers fair. Nothing is fitted or chosen here.

  1. What the operator sees one hour after an alarm: the right fault name, a wrong one, or no name (the "unfamiliar" or
     frozen-sensor message). The classifier can be right and still be hidden behind a warning, so its own score is higher.
  2. Faults 3, 9 and 15 against normal running, run by run. In this data set, run N of every fault repeats the random noise
     of normal run N (checked below), so the runs are pairs: count runs where only one of the two raised an alarm.
  3. Root cause against the obvious rule: the 3 sensors whose hourly mean is furthest from normal.

Run:  python -m src.plantguard.checks          (about 5 min)
"""
import numpy as np

from src.plantguard import diagnose, endtoend, metrics
from src.plantguard.compare import SEEDS, Smoothed, candidates
from src.plantguard.evaluate import F_TEST, FF_TEST, TEST_RUNS, VAL_RUNS, load, save
from src.plantguard.fresh import FRESH_RUNS, parts
from src.plantguard.rootcause import TOP
from src.plantguard.run_rootcause import chosen
from src.plantguard.tep import FAULT_AFTER, FAULT_AREA, HARD_FAULTS, runs, sensor_index

START = FAULT_AFTER["testing"]


def shown(rc, ids) -> dict:
    """Per visible fault: shares of alarms where the page shows the right name, a wrong name, or none."""
    dia, (fam, cut), out = diagnose.Diagnoser(), endtoend.warning(), {}
    for f in endtoend.VISIBLE:
        right = wrong = alarms = 0
        for p in parts(ids):
            for run, a in endtoend.alarms(rc.detector, rc.threshold, F_TEST, "testing", p, [f])[f]:
                name, _, prob = dia.assess(run, a)
                hidden = name is None or endtoend.unfamiliar(fam, cut, run, a, rc.detector, prob) or bool(rc.frozen(run[:a + endtoend.WAIT])[0])
                alarms, right, wrong = alarms + 1, right + (not hidden and name == f), wrong + (not hidden and name != f)
        out[f] = {"alarms": alarms, "right_name": right / alarms, "wrong_name": wrong / alarms, "no_name": 1 - (right + wrong) / alarms}
        print("shown", f, out[f], flush=True)
    return {"per_fault": out} | {k: float(np.mean([v[k] for v in out.values()])) for k in ("right_name", "wrong_name", "no_name")}


def flags(det, thr, arr):
    """For each run: was an alarm confirmed after hour 8?"""
    return np.array([metrics.confirmed_alarm(r > thr, START) is not None for r in det.score(arr)])


def paired() -> dict:
    """{detector: [per seed {fault: runs with an alarm only with / only without the fault}]} on test runs 451-500."""
    normal, faulty = runs(FF_TEST, 0, TEST_RUNS), {f: runs(F_TEST, f, TEST_RUNS) for f in sorted(HARD_FAULTS)}
    if not all(np.array_equal(x[:, :START], normal[:, :START]) for x in faulty.values()):
        raise ValueError("faulty and normal runs with the same number do not share their noise: they are not pairs")
    c, out = load("compare")["detectors"], {}
    for name, d in c.items():
        out[name] = []
        for s in SEEDS[:len(d["test_by_seed"])]:
            det = Smoothed(candidates(s)[name], d["smoothing_chosen_on_validation"])
            thr = metrics.threshold(det.score(runs(FF_TEST, 0, VAL_RUNS)))
            without, row = flags(det, thr, normal), {}
            for f, x in faulty.items():
                w = flags(det, thr, x)
                row[f] = {"with": int(w.sum()), "without": int(without.sum()),
                          "only_with": int((w & ~without).sum()), "only_without": int((without & ~w).sum())}
            out[name].append(row)
            print(name, s, row, flush=True)
    return out


def simple_rule(rc, ids) -> dict:
    """Share of alarms where one of the 3 sensors furthest from normal lies in the expected area."""
    det, per = rc.detector, {}
    for f, area in FAULT_AREA.items():
        want, hits = set(sensor_index(area)), []
        for p in parts(ids):
            for run, a in endtoend.alarms(det, rc.threshold, F_TEST, "testing", p, [f])[f]:
                z = np.abs((run[a:a + endtoend.WAIT].mean(0) - det.mean) / det.std)
                hits.append(bool(want & set(np.argsort(-z)[:TOP].tolist())))
        per[f] = float(np.mean(hits))
    return {"per_fault": per, "mean": float(np.mean(list(per.values())))}


def main():
    rc = chosen()
    save("checks", {"paired": paired(),
                    "simple_rule": {"first": simple_rule(rc, TEST_RUNS), "second": simple_rule(rc, FRESH_RUNS[:200])},
                    "shown": {"first": shown(rc, TEST_RUNS), "second": shown(rc, FRESH_RUNS)}})


if __name__ == "__main__":
    main()
