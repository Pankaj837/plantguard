"""Stage 3b: naming the fault the way PlantGuard really uses it, and faults it was never trained on.

1. At the alarm. For every test run of every visible fault, the headline detector raises its alarm (first 3 alarms
   in a row after the fault starts). The classifier then names a fault from the windows seen after the alarm: at the
   alarm itself, after 15 minutes (5 samples) and after one hour (20 samples).
2. "Unfamiliar pattern" warning. If the classifier's average probability for the fault it names (over the hour after
   the alarm) is low, PlantGuard says so instead of naming one. The cut-off is chosen on VALIDATION runs (faulty
   testing runs 401-450, the same validation runs used for every other choice) so that 10% of alarms on known faults
   there get the warning.
3. Faults it has never seen. The 17 visible faults are split into 4 groups. For each group a classifier is trained
   without it; on the test runs we count how often an alarm on a left-out fault gets the warning (good) and how
   often it gets a confident wrong name (bad).

Run:  python -m src.plantguard.endtoend          (trains the 4 extra classifiers the first time, about 10 min on GPU)
"""
import numpy as np

from src.plantguard import diagnose, metrics
from src.plantguard.evaluate import F_TEST, ROOT, TEST_RUNS, VAL_RUNS, save
from src.plantguard.run_rootcause import chosen
from src.plantguard.tep import FAULT_AFTER, HARD_FAULTS, runs

VISIBLE = [f for f in range(1, 21) if f not in HARD_FAULTS]
GROUPS = [[1, 5, 10, 16, 20], [2, 6, 11, 17], [4, 7, 12, 18], [8, 13, 14, 19]]
HOURS = {"at_alarm": 1, "after_15_min": 5, "after_1_hour": 20}
WARN_SHARE = 0.10                     # share of known-fault validation alarms that get the warning


def alarms(det, thr, file, kind, run_ids):
    """{fault: [(run array, alarm index)]} for runs where the detector confirmed an alarm after the fault start."""
    out = {}
    for f in VISIBLE:
        arr = runs(file, f, run_ids)
        sc = det.score(arr)
        hits = []
        for run, row in zip(arr, sc):
            a = metrics.first_persistent_alarm(row > thr, FAULT_AFTER[kind])
            if a is not None:                                  # the alarm is confirmed on the 3rd sample in a row
                hits.append((run, int(a) + metrics.PERSIST - 1))
        out[f] = hits
    return out


def votes(dia, found, hour):
    """{fault: [(named fault or None, mean probability of the named fault)]}."""
    return {f: [dia.assess(run, a, hour)[::2] for run, a in hits] for f, hits in found.items()}


def cutoff(val_votes, known):
    probs = np.array([p for f in known for _, p in val_votes[f]])
    return float(np.quantile(probs, WARN_SHARE))


def train_groups():
    for i, g in enumerate(GROUPS):
        path = ROOT / "models" / f"diagnosis_without_group{i}.pt"
        if not path.exists():
            print("training without", g, flush=True)
            diagnose.main(seed=0, exclude=tuple(g), path=path)


def main():
    rc = chosen()
    det, thr = rc.detector, rc.threshold
    val_alarms = alarms(det, thr, F_TEST, "testing", VAL_RUNS)
    test_alarms = alarms(det, thr, F_TEST, "testing", TEST_RUNS)
    out = {"detector": "headline (see compare.json)", "visible_faults": VISIBLE,
           "test_runs_with_alarm": {f: len(v) for f, v in test_alarms.items()}}

    dia = diagnose.Diagnoser()
    at_alarm = {}
    for name, h in HOURS.items():
        v = votes(dia, test_alarms, h)
        per = {f: float(np.mean([n == f for n, _ in v[f]])) for f in VISIBLE if v[f]}
        at_alarm[name] = {"per_fault": per, "mean_17_faults": float(np.mean(list(per.values())))}
    out["named_correctly"] = at_alarm

    full_cut = cutoff(votes(dia, val_alarms, 20), VISIBLE)
    v = votes(dia, test_alarms, 20)
    flat = [(f, n, s) for f in VISIBLE for n, s in v[f]]
    out["warning"] = {"cutoff_probability_chosen_on_validation": full_cut,
                      "known_fault_alarms_warned": float(np.mean([s < full_cut for _, _, s in flat])),
                      "named_correctly_when_not_warned": float(np.mean([n == f for f, n, s in flat if s >= full_cut]))}

    train_groups()
    unseen, known_warned = [], []
    groups = []
    for i, g in enumerate(GROUPS):
        d = diagnose.Diagnoser(ROOT / "models" / f"diagnosis_without_group{i}.pt")
        known = [f for f in VISIBLE if f not in g]
        cut = cutoff(votes(d, val_alarms, 20), known)
        vt = votes(d, test_alarms, 20)
        u = [s < cut for f in g for _, s in vt[f]]
        k = [s < cut for f in known for _, s in vt[f]]
        unseen += u
        known_warned += k
        groups.append({"left_out": g, "cutoff": cut, "left_out_alarms_warned": float(np.mean(u)),
                       "known_alarms_warned": float(np.mean(k))})
        print(groups[-1], flush=True)
    out["unseen_faults"] = {"groups": groups, "left_out_alarms_warned": float(np.mean(unseen)),
                            "left_out_alarms_named_wrongly_without_warning": float(1 - np.mean(unseen)),
                            "known_alarms_warned": float(np.mean(known_warned))}
    print({k: round(v, 3) for k, v in out["unseen_faults"].items() if isinstance(v, float)})
    print({k: round(v["mean_17_faults"], 3) for k, v in at_alarm.items()}, out["warning"])
    save("endtoend", out)


def warning_cutoff():
    """The cut-off for the main classifier (reads reports/endtoend.json)."""
    from src.plantguard.evaluate import load
    return load("endtoend")["warning"]["cutoff_probability_chosen_on_validation"]


if __name__ == "__main__":
    main()
