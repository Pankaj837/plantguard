"""A second exam on simulation runs nobody had looked at, with everything frozen.

Testing-file runs 1-400 (normal running and all 20 faults) were never used for training, choosing or scoring: that is
eight times as many runs as the first test. Nothing is fitted or chosen here; thresholds, smoothing, models and warning
cut-offs are the ones already saved.

  1. detection, false alarms and delay, for the headline detector (3 training seeds), dynamic PCA and plain PCA
  2. naming one hour after the alarm, the "unfamiliar" warning, and faults left out of training
  3. root-cause area
  4. broken sensors, which the project was never tested on: on NORMAL runs, one sensor freezes or slowly drifts away.
     How often does that raise an alarm, and does PlantGuard then blame a process fault?
  5. plant shutdowns: in some faulty runs the simulated plant trips and the file repeats its last values until the end.
     Those hours are easy to flag, so detection is also given without them

Parts 4 and 5 led to a new check for frozen sensors (rootcause.RootCause.frozen). Its limits come from normal validation
runs only; it is scored on normal runs 209-364, which part 4 had not used when the check was written (its false flags on
all 400 normal runs).
The check for a drifting instrument (instrument.py) came last: developed on validation runs 401-450, then scored here at
three drift speeds and on real faults.

Run:  python -m src.plantguard.fresh          (about 20 min on a laptop GPU; "fresh sensors" runs parts 4 and 5 only, "fresh drift" only the drift check,
"fresh classical" adds dynamic PCA)
"""
import sys

import numpy as np

from src.plantguard import diagnose, endtoend, metrics, rootcause
from src.plantguard.compare import SEEDS, Smoothed, candidates, headline
from src.plantguard.evaluate import F_TEST, FF_TEST, FF_TRAIN, ROOT, VAL_RUNS, load, save, summarise
from src.plantguard.instrument import Instrument
from src.plantguard.run_rootcause import chosen
from src.plantguard.tep import FAULT_AFTER, FAULTS, HARD_FAULTS, MEASURED, SENSORS, runs, stop_sample

FRESH_RUNS = list(range(1, 401))
PART = 50                                   # runs per pass, so the whole exam fits in 4 GB of memory
BREAK_AT = 160                              # sample at which a sensor breaks (hour 8, like the faults)
CLASSICAL = ("Dynamic PCA", "PCA")
DRIFT_STD_PER_HOUR = 0.5                    # a drifting sensor walks away by this many normal standard deviations an hour


def parts(ids):
    return [ids[i:i + PART] for i in range(0, len(ids), PART)]


def score(det, file, fault, ids=FRESH_RUNS):
    return np.concatenate([det.score(runs(file, fault, p)) for p in parts(ids)])


def exam(det) -> dict:
    thr = metrics.threshold(det.score(runs(FF_TEST, 0, VAL_RUNS)))
    normal = score(det, FF_TEST, 0)
    out = {"threshold": thr, "normal": metrics.false_alarms(normal, thr), "faults": {}}
    for f in FAULTS:
        out["faults"][f] = metrics.detection(score(det, F_TEST, f), thr, FAULT_AFTER["testing"])
    return out | {"summary": summarise(out)}


def naming(det, thr) -> dict:
    fam, cut = endtoend.warning()
    dia = diagnose.Diagnoser()
    known = endtoend.bank(det, thr)
    groups = [(g, diagnose.Diagnoser(ROOT / "models" / f"diagnosis_without_group{i}.pt"),
               diagnose.Familiarity(np.concatenate([known[f] for f in endtoend.VISIBLE if f not in g])))
              for i, g in enumerate(endtoend.GROUPS)]
    per, warned, per_unseen = {}, [], {}
    for f in endtoend.VISIBLE:
        right, unseen = [], []
        g, dia_g, fam_g = next(x for x in groups if f in x[0])
        for ids in parts(FRESH_RUNS):
            hits = endtoend.alarms(det, thr, F_TEST, "testing", ids, [f])
            for (name, p), s in zip(endtoend.votes(dia, hits, endtoend.WAIT)[f], endtoend.strangeness(fam, hits, det)[f]):
                right.append(name == f)
                warned.append(bool(endtoend.strange(cut, s, p)))
            for (_, p), s in zip(endtoend.votes(dia_g, hits, endtoend.WAIT)[f], endtoend.strangeness(fam_g, hits, det)[f]):
                unseen.append((s, p))
        per[f] = {"alarms": len(right), "named_correctly": float(np.mean(right))}
        per_unseen[f] = unseen
        print("fault", f, per[f], flush=True)
    # the cut-offs of the left-out-group models are not saved, so they are recomputed from the same validation runs
    val = endtoend.alarms(det, thr, F_TEST, "testing", VAL_RUNS)
    flagged = []
    for g, dia_g, fam_g in groups:
        rest = [f for f in endtoend.VISIBLE if f not in g]
        d, v = endtoend.strangeness(fam_g, {f: val[f] for f in rest}, det), endtoend.votes(dia_g, {f: val[f] for f in rest}, endtoend.WAIT)
        c = endtoend.cutoffs([s for f in rest for s in d[f]], [p for f in rest for _, p in v[f]])["both"]
        flagged += [bool(endtoend.strange(c, s, p)) for f in g for s, p in per_unseen[f]]
    return {"per_fault": per, "named_correctly_mean_17_faults": float(np.mean([p["named_correctly"] for p in per.values()])),
            "known_alarms_warned": float(np.mean(warned)), "left_out_alarms_warned": float(np.mean(flagged)),
            "alarms": len(warned)}


def broken(run, j, how, std, speed=DRIFT_STD_PER_HOUR):
    """A copy of a normal run in which sensor j freezes at its last value, or drifts away, from BREAK_AT on."""
    r = run.copy()
    if how == "frozen":
        r[BREAK_AT:, j] = r[BREAK_AT - 1, j]
    elif how == "drifting":
        r[BREAK_AT:, j] += speed * std[j] * np.arange(1, len(r) - BREAK_AT + 1) / 20
    return r


def broken_sensors(rc, first_run, per_sensor) -> dict:
    """Every sensor breaks in `per_sensor` normal runs; the same runs without a broken sensor are the comparison."""
    det, thr = rc.detector, rc.threshold
    fam, cut = endtoend.warning()
    ids = list(range(first_run, first_run + 52 * per_sensor))
    dia, normal = diagnose.Diagnoser(), runs(FF_TEST, 0, ids)
    out = {"normal_runs": [ids[0], ids[-1]], "runs_each": len(normal), "hours_watched": (normal.shape[1] - BREAK_AT) / 20, "drift_std_per_hour": DRIFT_STD_PER_HOUR}
    for how in ("nothing broken", "frozen", "drifting"):
        arr = np.stack([broken(r, k % 52, how, det.std) for k, r in enumerate(normal)])
        alarmed = blamed = blamed_now = pointed = 0
        by_sensor = {}
        for k, row in enumerate(np.concatenate([det.score(arr[i:i + PART]) for i in range(0, len(arr), PART)])):
            a = metrics.confirmed_alarm(row > thr, BREAK_AT)
            by_sensor.setdefault(SENSORS[k % 52][0], []).append(a is not None)
            if a is None:
                continue
            alarmed += 1
            _, _, p = dia.assess(arr[k], a, endtoend.WAIT)
            named = not endtoend.unfamiliar(fam, cut, arr[k], a, det, p)
            blamed += named
            blamed_now += named and not rc.frozen(arr[k][:a + endtoend.WAIT])[0]
            pointed += k % 52 in rc.ranked(arr[k], a)[:rootcause.TOP]
        out[how] = {"runs_with_alarm": alarmed, "alarms_blamed_on_a_process_fault_before_the_frozen_check": blamed,
                    "alarms_blamed_on_a_process_fault": blamed_now, "broken_sensor_among_top_3_suspects": pointed,
                    "alarms_per_sensor": {s: int(np.sum(v)) for s, v in by_sensor.items()}}
        if how == "frozen":
            out[how]["measurements_flagged_within_an_hour"] = float(np.mean(
                [k % 52 in rc.frozen(r[:BREAK_AT + 20])[0] for k, r in enumerate(arr) if k % 52 < MEASURED]))
        print(how, {k: v for k, v in out[how].items() if k != "alarms_per_sensor"}, flush=True)
    return out


def drifting(rc) -> dict:
    """The drifting-instrument check: every measurement drifts, up or down, at three speeds; then real faults and normal alarms."""
    det, thr, check = rc.detector, rc.threshold, Instrument.ready()
    out = {"speeds_std_per_hour": {}}
    for speed in (0.25, 0.5, 1.0):
        alarms = right = wrong = 0
        for k, r in enumerate(runs(FF_TEST, 0, list(range(209, 209 + 4 * MEASURED)))):
            j = k % MEASURED
            r = broken(r, j, "drifting", det.std, speed if k % 2 else -speed)
            a = metrics.confirmed_alarm(det.score(r[None])[0] > thr, BREAK_AT)
            if a is None or a + endtoend.WAIT > len(r):
                continue
            s = check.suspect(r, a)
            alarms, right, wrong = alarms + 1, right + (s == j), wrong + (s is not None and s != j)
        out["speeds_std_per_hour"][str(speed)] = {"runs": 4 * MEASURED, "alarms": alarms, "right_sensor": right, "wrong_sensor": wrong}
    out["real_fault_alarms_with_the_warning"] = {}
    for f in endtoend.VISIBLE:
        hit = [check.suspect(r, a) is not None for ids in parts(FRESH_RUNS[:200])
               for r, a in endtoend.alarms(det, thr, F_TEST, "testing", ids, [f])[f]]
        out["real_fault_alarms_with_the_warning"][f] = float(np.mean(hit))
    out["mean_17_faults"] = float(np.mean(list(out["real_fault_alarms_with_the_warning"].values())))
    print(out, flush=True)
    return out


def frozen_false_flags(rc) -> dict:
    """How often the frozen-sensor check speaks up when no sensor is broken: hourly on normal runs, and at naming time
    on faulty runs (where it would hide the fault's name)."""
    normal = [bool(rc.frozen(r[:t])[0]) for ids in parts(FRESH_RUNS) for r in runs(FF_TEST, 0, ids) for t in range(40, 961, 20)]
    faulty = {f: [bool(rc.frozen(r[:a + endtoend.WAIT])[0]) for ids in parts(FRESH_RUNS[:100])
                  for r, a in endtoend.alarms(rc.detector, rc.threshold, F_TEST, "testing", ids, [f])[f]] for f in endtoend.VISIBLE}
    return {"normal_hourly_checks": len(normal), "normal_flagged": float(np.mean(normal)),
            "fault_alarms_flagged": {f: float(np.mean(v)) for f, v in faulty.items()}}


def without_shutdowns(detectors) -> dict:
    """Detection rate over the faulty samples before the simulated plant stopped."""
    start, stops, out = FAULT_AFTER["testing"], {}, {}
    for f in FAULTS:
        stops[f] = [stop_sample(r) for ids in parts(FRESH_RUNS) for r in runs(F_TEST, f, ids)]
    out["runs_with_shutdown"] = {f: sum(s is not None for s in v) for f, v in stops.items()}
    out["share_of_faulty_samples_after_shutdown"] = {f: float(np.mean([0 if s is None else (960 - max(s, start)) / (960 - start) for s in v]))
                                                     for f, v in stops.items()}
    for name, det in detectors.items():
        thr = metrics.threshold(det.score(runs(FF_TEST, 0, VAL_RUNS)))
        per = {}
        for f in FAULTS:
            hit = score(det, F_TEST, f) > thr
            per[f] = float(np.mean([h[start:s].mean() for h, s in zip(hit, stops[f]) if s is None or s > start]))
        out[name] = {"per_fault": per, "mean_detection_rate_17_faults": float(np.mean([per[f] for f in FAULTS if f not in HARD_FAULTS]))}
        print("before shutdown", name, out[name]["mean_detection_rate_17_faults"], flush=True)
    return out


def classical(c, name):
    return Smoothed(candidates()[name], c["detectors"][name]["smoothing_chosen_on_validation"])


def second_half(rc, c, name, det, out):
    out["broken_sensors_first_look"] = broken_sensors(rc, 1, 4)
    out["broken_sensors"] = broken_sensors(rc, 209, 3)
    out["frozen_check"] = frozen_false_flags(rc)
    out["drift_check"] = drifting(rc)
    out["before_shutdown"] = without_shutdowns({name: det} | {n: classical(c, n) for n in CLASSICAL})
    save("fresh", out)


def main():
    if sys.argv[1:] == ["drift"]:
        out = load("fresh")
        out["drift_check"] = drifting(chosen())
        return save("fresh", out)
    if sys.argv[1:] == ["classical"]:                  # dynamic PCA joined later; its settings are the ones in compare.json
        out, det = load("fresh"), classical(load("compare"), "Dynamic PCA")
        out["detectors"]["Dynamic PCA"] = [exam(det)]
        out["before_shutdown"]["Dynamic PCA"] = without_shutdowns({"Dynamic PCA": det})["Dynamic PCA"]
        return save("fresh", out)
    if sys.argv[1:] == ["sensors"]:                    # parts 4 and 5 only
        rc, c = chosen(), load("compare")
        return second_half(rc, c, *headline(), load("fresh"))
    same = np.abs(runs(FF_TRAIN, 0, [1, 2, 3])[:, :160] - runs(FF_TEST, 0, [1, 2, 3])[:, :160]).max()
    if same == 0:
        raise ValueError("training and testing runs are identical: these runs would not be fresh")
    c = load("compare")
    name, det = headline()
    out = {"runs": [FRESH_RUNS[0], FRESH_RUNS[-1]], "detector": name, "detectors": {}}
    for label, seeds in ((name, SEEDS), *((n, (0,)) for n in CLASSICAL)):
        k = c["detectors"][label]["smoothing_chosen_on_validation"]
        out["detectors"][label] = [exam(Smoothed(candidates(s)[label], k)) for s in seeds]
        print(label, [e["summary"] | e["normal"] for e in out["detectors"][label]], flush=True)
        save("fresh", out)
    rc = chosen()
    out["naming"] = naming(det, rc.threshold)
    save("fresh", out)
    r = rootcause.evaluate(rc.detector, name, rc.ranker, FRESH_RUNS[:200])
    out["rootcause"] = {"runs_per_fault": 200, "hit_rate": r[f"mean_hit_rate_{rc.method}"], "chance": r["mean_chance_top3"],
                        "per_fault": {f: v[f"hit_rate_{rc.method}"] for f, v in r["faults"].items()}}
    second_half(rc, c, name, det, out)
    save("fresh", out)
    print({k: v for k, v in out["naming"].items() if k != "per_fault"}, out["rootcause"])


if __name__ == "__main__":
    main()
