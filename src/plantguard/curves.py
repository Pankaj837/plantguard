"""Threshold-free comparison: detection rate (17 visible faults) against false-alarm rate, for every detector with
the smoothing chosen on validation (seed 0). The main results use ONE alarm level fixed on validation runs; this
curve instead moves the level over the test normal runs, so it describes the trade-off and is not used for any choice.

Run:  python -m src.plantguard.curves
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.plantguard.compare import Smoothed, candidates  # noqa: E402
from src.plantguard.evaluate import F_TEST, FF_TEST, REPORTS, TEST_RUNS, load, save  # noqa: E402
from src.plantguard.tep import FAULT_AFTER, HARD_FAULTS, runs  # noqa: E402

FARS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
VISIBLE = [f for f in range(1, 21) if f not in HARD_FAULTS]


def curve(det):
    normal = det.score(runs(FF_TEST, 0, TEST_RUNS)).ravel()
    start = FAULT_AFTER["testing"]
    faulty = [det.score(runs(F_TEST, f, TEST_RUNS))[:, start:].ravel() for f in VISIBLE]
    thr = np.quantile(normal, [1 - a for a in FARS])
    det_rate = [float(np.mean([(s > t).mean() for s in faulty])) for t in thr]
    # area under the curve up to 5% false alarms, divided by 5% (1.0 = perfect)
    grid = np.linspace(0.0005, 0.05, 100)
    g_thr = np.quantile(normal, 1 - grid)
    g_det = np.array([np.mean([(s > t).mean() for s in faulty]) for t in g_thr])
    return {"false_alarm_rate": FARS, "detection_rate_17_faults": det_rate,
            "area_up_to_5pct_false_alarms": float(np.trapezoid(g_det, grid) / (grid[-1] - grid[0]))}


def main():
    c = load("compare")
    out = {}
    for name, det in candidates(0).items():
        k = c["detectors"][name]["smoothing_chosen_on_validation"]
        out[name] = curve(Smoothed(det, k)) | {"smoothing": k}
        print(name, round(out[name]["area_up_to_5pct_false_alarms"], 4), flush=True)
    save("curves", out)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, d in out.items():
        ax.plot(np.array(d["false_alarm_rate"]) * 100, np.array(d["detection_rate_17_faults"]) * 100, "o-", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("false alarms (% of normal samples, log scale)")
    ax.set_ylabel("detection rate, 17 faults (%)")
    ax.set_title("Detection vs false alarms, test runs")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "detection_vs_false_alarms.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
