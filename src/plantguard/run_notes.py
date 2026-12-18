"""Stage 5 runner: operator notes for 3 test runs of every fault, each checked; counts how often the model's note
passed the check and confirms no final note holds a number that is not in its facts.

Run:  python -m src.plantguard.run_notes        (uses Ollama if it is running, otherwise the template)
"""
from src.plantguard import note
from src.plantguard.diagnose import Diagnoser
from src.plantguard.endtoend import warning_cutoff
from src.plantguard.evaluate import F_TEST, TEST_RUNS, save
from src.plantguard.run_rootcause import chosen
from src.plantguard.tep import FAULTS, runs

PER_FAULT = 3


def main():
    rc, dia = chosen(), Diagnoser()
    det, cut = rc.detector, warning_cutoff()
    notes, counts = [], {"model": 0, "template": 0, "no_alarm": 0, "final_note_problems": 0}
    for f in FAULTS:
        for r_id, run in zip(TEST_RUNS[:PER_FAULT], runs(F_TEST, f, TEST_RUNS[:PER_FAULT])):
            alarm, suspects = rc.ranked(run)
            if alarm is None:
                counts["no_alarm"] += 1
                continue
            fault, conf, prob = dia.assess(run, alarm)
            fx = note.facts(run, alarm, suspects, det.mean, det.std, fault, conf, unfamiliar=prob < cut)
            out = note.write(fx)
            counts[out["source"]] += 1
            counts["final_note_problems"] += len(note.check(out["note"], fx))
            notes.append({"fault": f, "run": r_id, "true_fault": FAULTS[f][0], "facts": fx} | out)
            print(f, r_id, out["source"], out["note"][:110].replace("\n", " "), flush=True)
    save("notes", {"counts": counts, "model": note.MODEL, "notes": notes})
    print(counts)


if __name__ == "__main__":
    main()
