"""Stage 3b: naming the fault the way PlantGuard really uses it, and faults it was never trained on.

1. After the alarm. For every run of every visible fault, the headline detector confirms its alarm (3rd sample in a
   row after the fault starts). The classifier then names a fault from the windows seen since: one window, 15 minutes
   (5 windows), 30 minutes (10) and one hour (20). Early names are often wrong, so the demo page and the notes wait
   the full hour (WAIT) before naming anything.
2. "Unfamiliar pattern" warning, given when either of two checks looks strange: the hour after the alarm is unlike the
   alarms of every known fault in the training runs (diagnose.Familiarity), or the classifier is unsure of its name.
   Both cut-offs are equally strict and chosen on VALIDATION runs (faulty testing runs 401-450, the same validation
   runs used for every other choice) so that together they warn on 10% of known-fault alarms there. The first version
   used the classifier alone. Each check alone is still reported; the three were compared on validation runs only.
3. Faults it has never seen. The 17 visible faults are split into 4 groups. For each group, a classifier and a set of
   known alarms are built without it; on the test runs we count how often an alarm on a left-out fault gets the
   warning (good) and how often it gets a wrong name without one (bad).

Run:  python -m src.plantguard.endtoend          (trains the 4 extra classifiers when needed, about 10 min on GPU)
"""
import numpy as np

from src.plantguard import diagnose, metrics
from src.plantguard.evaluate import F_TEST, F_TRAIN, ROOT, TEST_RUNS, TRAIN_RUNS, VAL_RUNS, save
from src.plantguard.run_rootcause import chosen
from src.plantguard.tep import FAULT_AFTER, HARD_FAULTS, runs

VISIBLE = [f for f in range(1, 21) if f not in HARD_FAULTS]
GROUPS = [[1, 5, 10, 16, 20], [2, 6, 11, 17], [4, 7, 12, 18], [8, 13, 14, 19]]
WAIT = 20                             # windows (one hour) collected before a fault is named
HOURS = {"at_alarm": 1, "after_15_min": 5, "after_30_min": 10, "after_1_hour": WAIT}
WARN_SHARE = 0.10                     # share of known-fault validation alarms that get the warning
BANK = ROOT / "models" / "familiar_alarms.npz"


def alarms(det, thr, file, kind, run_ids, faults=VISIBLE):
    """{fault: [(run array, alarm index)]} for runs where the detector confirmed an alarm after the fault start."""
    out = {}
    for f in faults:
        arr = runs(file, f, run_ids)
        sc = det.score(arr)
        hits = []
        for run, row in zip(arr, sc):
            a = metrics.confirmed_alarm(row > thr, FAULT_AFTER[kind])
            if a is not None:
                hits.append((run, a))
        out[f] = hits
    return out


def profiles(found, det):
    """{fault: array of profiles of the hour after each alarm} (only alarms with a full hour after them)."""
    return {f: np.array([diagnose.profile(run[a:a + WAIT], det.mean, det.std) for run, a in hits if a + WAIT <= len(run)])
            for f, hits in found.items()}


def bank(det, thr, refresh=False):
    """{fault: profiles} for the alarms in training runs 1-400 (where every classifier also learned)."""
    if BANK.exists() and not refresh:
        z = np.load(BANK)
        return {f: z[f"f{f}"] for f in VISIBLE}
    b = {}
    for f in VISIBLE:
        b |= profiles(alarms(det, thr, F_TRAIN, "training", TRAIN_RUNS, [f]), det)
    np.savez(BANK, **{f"f{f}": v for f, v in b.items()})
    return b


def strangeness(fam, found, det):
    """{fault: [distance of each alarm from the known alarms]}, alarms in the same order as votes()."""
    return {f: list(fam.distance([diagnose.profile(run[a:a + WAIT], det.mean, det.std) for run, a in hits]))
            if hits else [] for f, hits in found.items()}


def votes(dia, found, hour):
    """{fault: [(named fault or None, mean probability of the named fault)]}."""
    return {f: [dia.assess(run, a, hour)[::2] for run, a in hits] for f, hits in found.items()}


def strange(cut, distance, probability):
    """The warning rule: too far from every known alarm, or the classifier too unsure."""
    return distance > cut["distance"] or probability < cut["probability"]


def cutoffs(distances, probabilities):
    """{method: cut-offs}, each warning on at most WARN_SHARE of these (known-fault, validation) alarms. "both" uses the
    same strictness for its two checks: the largest one that keeps the alarms warned by either within WARN_SHARE."""
    d, p = np.asarray(distances), np.asarray(probabilities)

    def at(share):
        return {"distance": float(np.quantile(d, 1 - share)), "probability": float(np.quantile(p, share))}

    alone, both = at(WARN_SHARE), at(0.0)
    for share in np.linspace(0, WARN_SHARE, 201):
        c = at(share)
        if np.mean((d > c["distance"]) | (p < c["probability"])) <= WARN_SHARE:
            both = c
    return {"both": both, "familiarity": alone | {"probability": 0.0},
            "classifier confidence": alone | {"distance": float("inf")}}


def train_groups():
    for i, g in enumerate(GROUPS):
        path = ROOT / "models" / f"diagnosis_without_group{i}.pt"
        current = path.exists() and diagnose.load_blob(path).get("settings") == {"early": diagnose.EARLY, "real_history": True}
        if not current:                                        # missing, or trained with other settings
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
    known_alarms = bank(det, thr, refresh=True)
    fam = diagnose.Familiarity(np.concatenate([known_alarms[f] for f in VISIBLE]))
    fam.save(ROOT / "models" / "familiarity_all.npz")
    val_dist, test_dist = strangeness(fam, val_alarms, det), strangeness(fam, test_alarms, det)
    val_votes = votes(dia, val_alarms, WAIT)
    cut = cutoffs([s for f in VISIBLE for s in val_dist[f]], [p for f in VISIBLE for _, p in val_votes[f]])["both"]
    for split, found, dist in (("named_correctly_validation", val_alarms, val_dist), ("named_correctly", test_alarms, test_dist)):
        out[split] = {}
        # the warning always uses the full hour (WAIT), also for the earlier names below
        warned = {f: [strange(cut, s, p) for s, (_, p) in zip(dist[f], pairs)] for f, pairs in votes(dia, found, WAIT).items()}
        for name, h in HOURS.items():
            v = votes(dia, found, h)
            per = {f: float(np.mean([n == f for n, _ in v[f]])) for f in VISIBLE if v[f]}
            out[split][name] = {"per_fault": per, "mean_17_faults": float(np.mean(list(per.values()))),
                                "wrong_without_warning": float(np.mean([n != f and not w for f in VISIBLE
                                                                        for (n, _), w in zip(v[f], warned[f])]))}
    at_alarm = out["named_correctly"]

    v = votes(dia, test_alarms, WAIT)          # `warned` now holds the test runs, the last split of the loop above
    flat = [(f, n, w) for f in VISIBLE for (n, _), w in zip(v[f], warned[f])]
    out["warning"] = {"cutoffs_chosen_on_validation": cut,
                      "warned_per_fault": {f: float(np.mean(warned[f])) for f in VISIBLE if v[f]},
                      "known_fault_alarms_warned": float(np.mean([w for _, _, w in flat])),
                      "named_correctly_when_not_warned": float(np.mean([n == f for f, n, w in flat if not w]))}

    train_groups()
    methods = ("both", "familiarity", "classifier confidence")
    totals = {split: {m: ([], [], []) for m in methods} for split in ("validation", "test")}
    groups = []
    for i, g in enumerate(GROUPS):
        d = diagnose.Diagnoser(ROOT / "models" / f"diagnosis_without_group{i}.pt")
        known = [f for f in VISIBLE if f not in g]
        f_g = diagnose.Familiarity(np.concatenate([known_alarms[f] for f in known]))
        seen = {"validation": (strangeness(f_g, val_alarms, det), votes(d, val_alarms, WAIT)),
                "test": (strangeness(f_g, test_alarms, det), votes(d, test_alarms, WAIT))}
        dist, vt = seen["validation"]
        cuts = cutoffs([s for f in known for s in dist[f]], [p for f in known for _, p in vt[f]])
        row = {"left_out": g}
        for split, (dist, vt) in seen.items():
            for m in methods:
                w = {f: [strange(cuts[m], s, p) for s, (_, p) in zip(dist[f], vt[f])] for f in VISIBLE}
                u, k = [x for f in g for x in w[f]], [x for f in known for x in w[f]]
                wrong = [not x and n != f for f in known for x, (n, _) in zip(w[f], vt[f])]
                for total, new in zip(totals[split][m], (u, k, wrong)):
                    total.extend(new)
                if split == "test":
                    row[m] = {"left_out_alarms_warned": float(np.mean(u)), "known_alarms_warned": float(np.mean(k))}
        groups.append(row)
        print(row, flush=True)
    summary = {split: {m: {"left_out_alarms_warned": float(np.mean(u)),
                           "left_out_alarms_named_wrongly_without_warning": float(1 - np.mean(u)),
                           "known_alarms_warned": float(np.mean(k)),
                           "known_alarms_named_wrongly_without_warning": float(np.mean(w))}
                       for m, (u, k, w) in t.items()} for split, t in totals.items()}
    out["unseen_faults"] = {"groups": groups, "validation": summary["validation"]} | summary["test"]
    print(summary)
    print({k: round(v["mean_17_faults"], 3) for k, v in at_alarm.items()}, out["warning"])
    save("endtoend", out)


def warning():
    """(Familiarity built from all known faults, the two cut-offs) as chosen on validation (reads reports/endtoend.json)."""
    from src.plantguard.evaluate import load
    return (diagnose.Familiarity.load(ROOT / "models" / "familiarity_all.npz"),
            load("endtoend")["warning"]["cutoffs_chosen_on_validation"])


def unfamiliar(fam, cut, run, alarm, det, probability):
    """`probability` is the third value of Diagnoser.assess: how sure the classifier is of the name it gives."""
    distance = fam.distance(diagnose.profile(run[alarm:alarm + WAIT], det.mean, det.std))[0]
    return bool(strange(cut, distance, probability))


if __name__ == "__main__":
    main()
