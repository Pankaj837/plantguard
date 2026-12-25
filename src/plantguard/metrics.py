"""How detectors are scored. Every detector gives one number per sample (higher = more unusual).

- Threshold: the 99th percentile of scores on NORMAL validation runs, frozen before any test run is looked at,
  so the false alarm rate should be near 1% by design (the test measures how near).
- Detection rate (FDR): share of samples after the fault starts that raise an alarm.
- False alarm rate (FAR): share of samples in normal test runs that raise an alarm.
- Confirmed alarm: the 3rd sample in a row above the threshold (a common way to ignore single blips). That is the
  first moment PlantGuard can know about it, so every stage counts time from there.
- Detection delay: minutes from the first faulty reading to the confirmed alarm. A run without one counts as missed.
  The fault starts just after a reading (hour 8 in the test runs) and the first faulty reading comes 3 minutes later,
  so the time since the fault started is 3 minutes more; that is what the demo page's clock shows.
- 95% ranges: bootstrap over whole test runs (runs are independent simulations; samples inside a run are not).
"""
import numpy as np

from src.plantguard.tep import SAMPLE_MINUTES

ALARM_QUANTILE = 0.99
PERSIST = 3
CLEAR_AFTER = 20                     # one hour of normal scores in a row ends an alarm


def threshold(normal_scores: np.ndarray) -> float:
    return float(np.quantile(np.asarray(normal_scores).ravel(), ALARM_QUANTILE))


def confirmed_alarm(alarm_row: np.ndarray, start: int, persist: int = PERSIST):
    """Index of the sample that completes the first `persist` alarms in a row counted from `start`, or None."""
    a = alarm_row[start:].astype(np.int32)
    if len(a) < persist:
        return None
    run = np.convolve(a, np.ones(persist, np.int32), "valid")
    hits = np.flatnonzero(run == persist)
    return None if len(hits) == 0 else start + int(hits[0]) + persist - 1


def live_alarms(alarm_row: np.ndarray, persist: int = PERSIST, clear: int = CLEAR_AFTER) -> list:
    """The alarms an operator would see, as [(confirmed at, cleared at or None)]. An alarm ends after `clear` samples in
    a row below the threshold, so an early false alarm does not hide a real one that comes later."""
    out, on, above, below = [], None, 0, 0
    for i, a in enumerate(alarm_row):
        above, below = (above + 1, 0) if a else (0, below + 1)
        if on is None and above == persist:
            on = i
        elif on is not None and below == clear:
            out.append((on, i))
            on = None
    return out + ([(on, None)] if on is not None else [])


def bootstrap_mean(per_run: np.ndarray, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    per_run = np.asarray(per_run, float)
    idx = rng.integers(0, len(per_run), (n, len(per_run)))
    means = per_run[idx].mean(1)
    return float(per_run.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def detection(scores: np.ndarray, thr: float, fault_after: int) -> dict:
    """scores: (runs, samples) for one fault. fault_after: last normal sample index (0-based exclusive end)."""
    alarms = scores > thr
    per_run_fdr = alarms[:, fault_after:].mean(1)
    delays = []
    for row in alarms:
        i = confirmed_alarm(row, fault_after)
        delays.append(np.nan if i is None else (i - fault_after) * SAMPLE_MINUTES)
    delays = np.array(delays)
    fdr, lo, hi = bootstrap_mean(per_run_fdr)
    detected = ~np.isnan(delays)
    return {"detection_rate": fdr, "detection_rate_95": [lo, hi],
            "runs_detected": int(detected.sum()), "runs": int(len(delays)),
            "median_delay_min": float(np.median(delays[detected])) if detected.any() else None,
            "pre_fault_alarm_rate": float(alarms[:, :fault_after].mean())}


def episodes(alarm_row: np.ndarray, persist: int = PERSIST) -> int:
    """Number of separate "confirmed" alarms: times a streak of `persist` alarms in a row begins."""
    a = alarm_row.astype(np.int32)
    if len(a) < persist:
        return 0
    full = np.convolve(a, np.ones(persist, np.int32), "valid") == persist
    return int(full[0]) + int(np.sum(full[1:] & ~full[:-1]))


def false_alarms(scores: np.ndarray, thr: float) -> dict:
    alarms = scores > thr
    per_run = alarms.mean(1)
    far, lo, hi = bootstrap_mean(per_run)
    hours = scores.shape[1] * SAMPLE_MINUTES / 60
    per_day = np.array([episodes(r) for r in alarms]) * 24 / hours
    epd, elo, ehi = bootstrap_mean(per_day)
    return {"false_alarm_rate": far, "false_alarm_rate_95": [lo, hi],
            "confirmed_false_alarms_per_day": epd, "confirmed_false_alarms_per_day_95": [elo, ehi]}
