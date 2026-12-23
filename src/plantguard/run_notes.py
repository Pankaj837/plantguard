"""Stage 5 runner: writes the operator note for 3 test runs of every fault, one hour after the alarm.

Run:  python -m src.plantguard.run_notes
"""
from collections import Counter

from src.plantguard import note
from src.plantguard.diagnose import Diagnoser
from src.plantguard.endtoend import WAIT, unfamiliar, warning
from src.plantguard.evaluate import F_TEST, TEST_RUNS, save
from src.plantguard.run_rootcause import chosen
from src.plantguard.tep import FAULTS, runs

PER_FAULT = 3


def main():
    run_ids = TEST_RUNS[:PER_FAULT]
    rc, dia = chosen(), Diagnoser()
    det, (fam, cut) = rc.detector, warning()
    notes, no_alarm = [], 0
    for f in FAULTS:
        for r_id, run in zip(run_ids, runs(F_TEST, f, run_ids)):
            alarm = rc.alarm(run)
            if alarm is None or alarm + WAIT > len(run):
                no_alarm += 1
                continue
            fault, conf, prob = dia.assess(run, alarm)
            fx = note.facts(run, alarm, rc.ranked(run, alarm), det.mean, det.std, fault, conf,
                            unfamiliar=unfamiliar(fam, cut, run, alarm, det, prob))
            notes.append({"fault": f, "run": int(r_id), "true_fault": FAULTS[f][0], "facts": fx, "note": note.write(fx)})
            print(f, r_id, notes[-1]["note"], flush=True)
    behaviour = Counter(r["behaviour"] for n in notes for r in n["facts"]["suspects"])
    save("notes", {"no_alarm": no_alarm, "suspects_by_behaviour": dict(behaviour), "notes": notes})
    print(len(notes), no_alarm, dict(behaviour))


if __name__ == "__main__":
    main()
