"""Stage 2b: a fair final comparison of all detectors.

Design rule fixed before any result: a decision may look back at most one hour (20 samples), so lags and smoothing
are capped at 20. Within that, two extras, each chosen on VALIDATION runs only and offered to every detector alike:
- smoothing: the score becomes the average of the last k samples (k = 1 means no smoothing). Small, slow faults
  add up over time, so they cross the alarm line more often; the price is a later alarm (delay is reported).
- combination: dynamic PCA and the TCN together (each score divided by its own normal 99th percentile, then
  averaged).
The alarm threshold is then re-set on normal validation runs for every setting, so every detector keeps about
1% false alarms. Deep detectors are scored with all 3 training seeds.

Run:  python -m src.plantguard.compare
"""
import numpy as np

from src.plantguard import metrics
from src.plantguard.baselines import PCADetector
from src.plantguard.deep import DeepDetector
from src.plantguard.evaluate import FF_TEST, ROOT, VAL_RUNS, evaluate, save
from src.plantguard.tep import runs

SMOOTHING = (1, 5, 10, 20)
SEEDS = (0, 1, 2)


class Smoothed:
    def __init__(self, detector, k):
        self.detector, self.k = detector, k

    def score(self, runs_):
        s = self.detector.score(runs_)
        if self.k == 1:
            return s
        c = np.cumsum(s, axis=1)
        out = c.copy()
        out[:, self.k:] = c[:, self.k:] - c[:, :-self.k]
        n = np.minimum(np.arange(1, s.shape[1] + 1), self.k)        # the first samples average what exists
        return out / n

    def contributions(self, runs_):
        return self.detector.contributions(runs_)

    def __getattr__(self, name):                                     # mean, std, ... of the wrapped detector
        return getattr(self.detector, name)


class Combined:
    def __init__(self, detectors):
        self.detectors = detectors
        normal = runs(FF_TEST, 0, VAL_RUNS)
        self.scales = [metrics.threshold(d.score(normal)) for d in detectors]

    def score(self, runs_):
        return np.mean([d.score(runs_) / s for d, s in zip(self.detectors, self.scales)], axis=0)


def candidates(seed=0):
    dpca = PCADetector.load(ROOT / "models" / "dpca.npz")
    tcn = DeepDetector.load(ROOT / "models" / f"tcn_s{seed}.pt")
    return {"PCA": PCADetector.load(ROOT / "models" / "pca.npz"),
            "Dynamic PCA": dpca,
            "TCN": tcn,
            "LSTM autoencoder": DeepDetector.load(ROOT / "models" / f"lstm_ae_s{seed}.pt"),
            "Dynamic PCA + TCN": Combined([dpca, tcn])}


def headline(seed=0):
    """The detector chosen on validation runs, with its chosen smoothing (reads reports/compare.json)."""
    from src.plantguard.evaluate import load
    c = load("compare")
    name = c["best_on_validation"]
    return name, Smoothed(candidates(seed)[name], c["detectors"][name]["smoothing_chosen_on_validation"])


def main():
    base = candidates(0)
    out = {"smoothing_options": SMOOTHING, "detectors": {}}
    for name, det in base.items():
        val = {k: evaluate(Smoothed(det, k), f"{name} k={k}", split="validation")["summary"]["mean_detection_rate_17_faults"]
               for k in SMOOTHING}
        k = max(val, key=val.get)
        print(name, "validation", {a: round(b, 4) for a, b in val.items()}, "-> k =", k, flush=True)
        seeds = SEEDS if name in ("TCN", "LSTM autoencoder", "Dynamic PCA + TCN") else (0,)
        tests = []
        for seed in seeds:
            d = det if seed == 0 else candidates(seed)[name]
            tests.append(evaluate(Smoothed(d, k), f"{name} k={k} seed={seed}"))
        m = [t["summary"]["mean_detection_rate_17_faults"] for t in tests]
        out["detectors"][name] = {"smoothing_chosen_on_validation": k, "validation_by_smoothing": val,
                                  "test_by_seed": tests,
                                  "mean_detection_rate_17_faults": {"mean": float(np.mean(m)), "min": float(np.min(m)), "max": float(np.max(m))}}
        print(name, "test", [round(x, 4) for x in m], flush=True)
    best = max(out["detectors"], key=lambda n: out["detectors"][n]["validation_by_smoothing"][out["detectors"][n]["smoothing_chosen_on_validation"]])
    out["best_on_validation"] = best
    save("compare", out)
    print("best on validation:", best)


if __name__ == "__main__":
    main()
