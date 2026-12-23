"""Stage 2: deep detectors. Settings (model kind and window) are chosen on validation runs; each chosen setting is
then trained with 3 seeds and scored on the test runs, so the spread from training randomness is visible.

Run:  python -m src.plantguard.run_deep
"""
import numpy as np

from src.plantguard.deep import DeepDetector
from src.plantguard.evaluate import FF_TRAIN, ROOT, evaluate, normal_train, save
from src.plantguard.tep import runs

STEPS = 6000
SETTINGS = [("tcn", 10), ("tcn", 30), ("lstm_ae", 10), ("lstm_ae", 30)]
SEEDS = (0, 1, 2)


def main():
    (ROOT / "models").mkdir(exist_ok=True)
    X, S = normal_train(), runs(FF_TRAIN, 0, list(range(401, 451)))
    validation = {}
    for kind, window in SETTINGS:
        d = DeepDetector(kind, window, steps=STEPS).fit(X, S)
        validation[f"{kind}_w{window}"] = evaluate(d, f"{kind} window={window}", split="validation")["summary"]
        print("validation", kind, window, {k: round(v, 4) for k, v in validation[f"{kind}_w{window}"].items() if v is not None}, flush=True)
    out = {"validation": validation, "test": {}}
    for kind in ("tcn", "lstm_ae"):
        best_w = max((w for k, w in SETTINGS if k == kind),
                     key=lambda w: validation[f"{kind}_w{w}"]["mean_detection_rate_17_faults"])
        per_seed = []
        for seed in SEEDS:
            d = DeepDetector(kind, best_w, steps=STEPS, seed=seed).fit(X, S)
            r = evaluate(d, f"{kind} window={best_w} seed={seed}")
            r["train_seconds"] = d.train_seconds
            d.save(ROOT / "models" / f"{kind}_s{seed}.pt")
            per_seed.append(r)
            print("test", kind, best_w, seed, {k: round(v, 4) for k, v in r["summary"].items() if v is not None}, flush=True)
        m = [p["summary"]["mean_detection_rate_17_faults"] for p in per_seed]
        far = [p["summary"]["false_alarm_rate"] for p in per_seed]
        out["test"][kind] = {"window_chosen_on_validation": best_w, "per_seed": per_seed,
                             "mean_detection_rate_17_faults": {"mean": float(np.mean(m)), "min": float(np.min(m)), "max": float(np.max(m))},
                             "false_alarm_rate": {"mean": float(np.mean(far)), "min": float(np.min(far)), "max": float(np.max(far))}}
    best_kind = max(out["test"], key=lambda k: validation[f"{k}_w{out['test'][k]['window_chosen_on_validation']}"]["mean_detection_rate_17_faults"])
    out["headline_model_chosen_on_validation"] = best_kind
    save("deep", out)


if __name__ == "__main__":
    main()
