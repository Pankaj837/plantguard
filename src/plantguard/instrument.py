"""Is it the plant, or just one instrument? A drifting sensor breaks its usual agreement with the others, while the
others still agree among themselves; a process fault normally moves several sensors together.

For the hour after an alarm the mean of every sensor is compared with normal hours (Mahalanobis distance, which uses how
the sensors normally move together). Then each measurement is left out in turn. If the hour is abnormal with all 52
signals but normal again without one measurement, that instrument is the suspect.

It only ever ADDS a warning and never hides the name of the fault: on validation runs it also spoke up for some real
faults that show in one sensor only (mostly faults 10, 14 and 19). The limits are the 99th percentile of normal
validation hours, the same level as the alarm itself.
"""
import numpy as np

from src.plantguard.evaluate import FF_TEST, ROOT, VAL_RUNS, normal_train
from src.plantguard.tep import MEASURED, N_SENSORS, fill_bad, runs

HOUR, QUANTILE, RIDGE = 20, 0.99, 1e-3
PATH = ROOT / "models" / "instrument.npz"


def hourly_means(z: np.ndarray) -> np.ndarray:
    """(R, T, 52) -> the mean of every full hour, without the first hour of each run."""
    return np.concatenate([z[:, s:s + HOUR].mean(1) for s in range(HOUR, z.shape[1] - HOUR + 1, HOUR)])


class Instrument:
    def __init__(self, mean, std, center, cov, limit_all=None, limits=None):
        self.mean, self.std, self.center, self.cov = mean, std, center, cov
        self.all = np.linalg.inv(cov)
        self.without = []
        for j in range(MEASURED):
            keep = np.delete(np.arange(N_SENSORS), j)
            self.without.append((keep, np.linalg.inv(cov[np.ix_(keep, keep)])))
        self.limit_all, self.limits = limit_all, limits

    @classmethod
    def fit(cls, train, validation):
        """Both are normal runs (R, T, 52)."""
        flat = train.reshape(-1, N_SENSORS)
        mean, std = flat.mean(0), flat.std(0) + 1e-6
        h = hourly_means((train - mean) / std)
        m = cls(mean, std, h.mean(0), np.cov(h.T) + RIDGE * np.eye(N_SENSORS))
        a, b = m.distances(hourly_means((validation - mean) / std))
        m.limit_all, m.limits = float(np.quantile(a, QUANTILE)), np.quantile(b, QUANTILE, axis=0)
        return m

    def distances(self, hours):
        """Squared distance from normal of each hour: with all signals (n,), and without each measurement (n, 41)."""
        x = np.atleast_2d(hours) - self.center
        return (((x @ self.all) * x).sum(1),
                np.stack([((x[:, k] @ p) * x[:, k]).sum(1) for k, p in self.without], axis=1))

    def suspect(self, run, alarm):
        """Index of the one measurement that explains the hour after `alarm`, or None (also None before that hour is over)."""
        if alarm + HOUR > len(run):
            return None
        hour = ((fill_bad(run, self.mean)[0][alarm:alarm + HOUR] - self.mean) / self.std).mean(0)
        a, b = self.distances(hour)
        share = b[0] / self.limits
        j = int(share.argmin())
        return j if a[0] > self.limit_all and share[j] <= 1 else None

    @classmethod
    def ready(cls, path=PATH):
        """The fitted check; fitted and saved on first use."""
        names = ("mean", "std", "center", "cov", "limit_all", "limits")
        if not path.exists():
            m = cls.fit(normal_train(), runs(FF_TEST, 0, VAL_RUNS))
            np.savez(path, **{n: getattr(m, n) for n in names})
        z = np.load(path)
        return cls(*(z[n] for n in names))
