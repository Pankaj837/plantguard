"""Classical detectors: PCA and dynamic PCA with the T-squared and SPE statistics.

Both learn only from normal operation. Each returns one score per sample:
max(T2 / its 99.5% level, SPE / its 99.5% level), both levels taken from the training runs, so the two
statistics count equally. The final alarm threshold is set later on separate normal validation runs.
"""
import numpy as np


def lagged(runs: np.ndarray, lags: int) -> np.ndarray:
    """(R, T, d) -> (R, T, d*(lags+1)): each sample with the `lags` samples before it (the first samples of a run
    repeat the first value, so every sample gets a score)."""
    if lags == 0:
        return runs
    R, T, d = runs.shape
    padded = np.concatenate([np.repeat(runs[:, :1], lags, axis=1), runs], axis=1)
    return np.concatenate([padded[:, lags - k:lags - k + T] for k in range(lags + 1)], axis=2)


class PCADetector:
    def __init__(self, lags: int = 0, variance: float = 0.90):
        self.lags, self.variance = lags, variance

    def _batches(self, normal_runs, size=40):
        """Lagged rows, a few runs at a time, so many lags still fit in a few GB of memory."""
        width = normal_runs.shape[2] * (self.lags + 1)
        for s in range(0, len(normal_runs), size):
            yield lagged(normal_runs[s:s + size], self.lags).reshape(-1, width).astype(np.float64)

    def fit(self, normal_runs: np.ndarray):
        n, total, sq = 0, 0.0, 0.0
        for Z in self._batches(normal_runs):                      # pass 1: mean and spread of every column
            n, total, sq = n + len(Z), total + Z.sum(0), sq + (Z ** 2).sum(0)
        self.mean = total / n
        self.std = np.sqrt(np.maximum(sq / n - self.mean ** 2, 0)) + 1e-9
        cov = 0.0
        for Z in self._batches(normal_runs):                      # pass 2: covariance of the standardised data
            Z = (Z - self.mean) / self.std
            cov = cov + Z.T @ Z
        var, vecs = np.linalg.eigh(cov / (n - 1))                  # same components as an SVD of the data
        order = np.argsort(var)[::-1]
        var, vecs = var[order], vecs[:, order]
        self.k = int(np.searchsorted(np.cumsum(var) / var.sum(), self.variance) + 1)
        self.P, self.lam = vecs[:, : self.k], var[: self.k]
        stats = [self._stats((Z - self.mean) / self.std) for Z in self._batches(normal_runs)]
        t2, spe = np.concatenate([s[0] for s in stats]), np.concatenate([s[1] for s in stats])
        self.t2_level, self.spe_level = np.quantile(t2, 0.995), np.quantile(spe, 0.995)
        return self

    def _stats(self, Z):
        T = Z @ self.P
        t2 = (T ** 2 / self.lam).sum(1)
        resid = Z - T @ self.P.T
        return t2, (resid ** 2).sum(1)

    def _z(self, runs):
        R, Tn, d = runs.shape
        Z = lagged(runs, self.lags).reshape(-1, d * (self.lags + 1)).astype(np.float64)
        return (Z - self.mean) / self.std

    def score(self, runs: np.ndarray) -> np.ndarray:
        R, Tn, _ = runs.shape
        t2, spe = self._stats(self._z(runs))
        return np.maximum(t2 / self.t2_level, spe / self.spe_level).reshape(R, Tn)

    def contributions(self, runs: np.ndarray) -> np.ndarray:
        """Per-sensor share of the SPE (squared residual), summed over the lags: (R, T, 52). Used for root cause."""
        R, Tn, d = runs.shape
        Z = self._z(runs)
        resid = Z - (Z @ self.P) @ self.P.T
        return (resid ** 2).reshape(R, Tn, self.lags + 1, d).sum(2)

    def save(self, path):
        np.savez(path, lags=self.lags, variance=self.variance, mean=self.mean, std=self.std, P=self.P, lam=self.lam,
                 k=self.k, t2_level=self.t2_level, spe_level=self.spe_level)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        d = cls(int(z["lags"]), float(z["variance"]))
        d.mean, d.std, d.P, d.lam = z["mean"], z["std"], z["P"], z["lam"]
        d.k, d.t2_level, d.spe_level = int(z["k"]), float(z["t2_level"]), float(z["spe_level"])
        return d
