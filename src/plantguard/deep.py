"""Deep detectors trained on normal operation only (GPU if available).

- "lstm_ae":  LSTM autoencoder. Reads the last `window` samples and rebuilds them; the error on the newest sample
              is the surprise.
- "tcn":      temporal convolution network. Reads the last `window` samples and predicts the next one; the
              prediction error is the surprise.

Errors are divided by each sensor's typical error on normal training data, so a noisy sensor does not drown out a
quiet one; the score is the mean of the squared, scaled errors. The per-sensor terms are kept for root cause.
Early stopping uses normal runs 401-450 of the fault-free TRAINING file (otherwise unused), never faulty data.
"""
import time

import numpy as np
import torch
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LSTMAE(nn.Module):
    def __init__(self, d, hidden=128, latent=32):
        super().__init__()
        self.enc = nn.LSTM(d, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.dec = nn.LSTM(latent, hidden, batch_first=True)
        self.out = nn.Linear(hidden, d)

    def forward(self, x):                                   # x: (B, W, d) -> rebuilt (B, W, d)
        _, (h, _) = self.enc(x)
        z = self.to_latent(h[-1]).unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(z)
        return self.out(y)


class TCN(nn.Module):
    def __init__(self, d, channels=128, levels=4):
        super().__init__()
        layers, c_in = [], d
        for i in range(levels):
            layers += [nn.Conv1d(c_in, channels, 3, padding=2 ** i, dilation=2 ** i), nn.GELU()]
            c_in = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(channels, d)

    def forward(self, x):                                   # x: (B, W, d) -> next sample (B, d)
        h = self.body(x.transpose(1, 2))
        return self.head(h[:, :, -1])


class DeepDetector:
    def __init__(self, kind="tcn", window=30, steps=4000, batch=512, lr=1e-3, seed=0):
        self.kind, self.window, self.steps, self.batch, self.lr, self.seed = kind, window, steps, batch, lr, seed

    # ---------------------------------------------------------------- data helpers
    def _norm(self, runs):
        return torch.as_tensor((runs - self.mean) / self.std, dtype=torch.float32, device=DEVICE)

    def _padded(self, x):
        """Repeat the first sample so every sample has a full window of history before it."""
        return torch.cat([x[:, :1].expand(-1, self.window, -1), x], 1)

    def _pairs(self, x, idx_run, idx_t):
        """Windows ending just before time t (inputs) and the target sample(s), from a padded (R, W+T, d) tensor."""
        W = self.window
        offs = torch.arange(W, device=x.device)
        if self.kind == "tcn":
            inp = x[idx_run[:, None], idx_t[:, None] + offs[None]]          # samples t-W .. t-1 (padded index)
            return inp, x[idx_run, idx_t + W]                               # target: sample t
        win = x[idx_run[:, None], idx_t[:, None] + 1 + offs[None]]          # samples t-W+1 .. t
        return win, win

    def _errors(self, model, x, idx_run, idx_t):
        inp, target = self._pairs(x, idx_run, idx_t)
        pred = model(inp)
        if self.kind == "lstm_ae":
            pred, target = pred[:, -1], target[:, -1]                       # surprise on the newest sample
        return pred - target

    # ---------------------------------------------------------------- training
    def fit(self, normal_runs, stop_runs):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        flat = normal_runs.reshape(-1, normal_runs.shape[2])
        self.mean, self.std = flat.mean(0), flat.std(0) + 1e-6
        d = normal_runs.shape[2]
        model = (TCN(d) if self.kind == "tcn" else LSTMAE(d)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.steps)
        x = self._padded(self._norm(normal_runs))
        xs = self._padded(self._norm(stop_runs))
        R, T = normal_runs.shape[:2]
        g = torch.Generator(device=DEVICE).manual_seed(self.seed)
        best, best_state, history, t0 = float("inf"), None, [], time.time()
        for step in range(1, self.steps + 1):
            model.train()
            ir = torch.randint(0, R, (self.batch,), device=DEVICE, generator=g)
            it = torch.randint(0, T, (self.batch,), device=DEVICE, generator=g)
            loss = (self._errors(model, x, ir, it) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 250 == 0 or step == self.steps:
                val = self._mean_sq(model, xs, stop_runs.shape[:2])
                history.append((step, loss.item(), val))
                if val < best:
                    best, best_state = val, {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        self.model, self.history, self.train_seconds = model, history, round(time.time() - t0, 1)
        e = self._all_errors(normal_runs)                                    # typical error per sensor (normal)
        self.err_scale = np.sqrt((e ** 2).reshape(-1, d).mean(0)) + 1e-6
        return self

    @torch.no_grad()
    def _mean_sq(self, model, xs, shape):
        model.eval()
        R, T = shape
        ir = torch.arange(R, device=DEVICE).repeat_interleave(T)
        it = torch.arange(T, device=DEVICE).repeat(R)
        total = 0.0
        for s in range(0, len(ir), 8192):
            total += float((self._errors(model, xs, ir[s:s + 8192], it[s:s + 8192]) ** 2).sum())
        return total / (len(ir) * xs.shape[2])

    # ---------------------------------------------------------------- scoring
    @torch.no_grad()
    def _all_errors(self, runs):
        R, T, d = runs.shape
        x = self._padded(self._norm(runs))
        ir = torch.arange(R, device=DEVICE).repeat_interleave(T)
        it = torch.arange(T, device=DEVICE).repeat(R)
        out = []
        for s in range(0, len(ir), 8192):
            out.append(self._errors(self.model, x, ir[s:s + 8192], it[s:s + 8192]).cpu().numpy())
        return np.concatenate(out).reshape(R, T, d)

    def contributions(self, runs):
        return (self._all_errors(runs) / self.err_scale) ** 2

    def score(self, runs):
        return self.contributions(runs).mean(2)

    # ---------------------------------------------------------------- saving (plain tensors and arrays, no pickled code)
    def save(self, path):
        torch.save({"kind": self.kind, "window": self.window, "steps": self.steps, "seed": self.seed,
                    "mean": torch.as_tensor(self.mean), "std": torch.as_tensor(self.std),
                    "err_scale": torch.as_tensor(self.err_scale), "state": self.model.state_dict(),
                    "history": torch.as_tensor(self.history)}, path)

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        d = cls(blob["kind"], blob["window"], blob["steps"], seed=blob["seed"])
        d.mean, d.std, d.err_scale = blob["mean"].numpy(), blob["std"].numpy(), blob["err_scale"].numpy()
        n = len(d.mean)
        d.model = (TCN(n) if d.kind == "tcn" else LSTMAE(n)).to(DEVICE)
        d.model.load_state_dict(blob["state"])
        d.model.eval()
        d.history = blob["history"].tolist()
        return d
