"""Stage 3: which fault is it? A temporal convolution classifier over the last `window` samples (21 classes:
normal + faults 1-20), trained on faulty TRAINING runs 1-400 and normal training runs 1-400.

Labels: every sample after the fault starts carries the fault's number, every sample before it is "normal".
(The first minutes after a fault starts often still look normal, so some early mistakes are expected; they are
counted, not removed.) Early stopping on faulty TRAINING runs 401-450 (unused otherwise); test on testing runs
451-500, used once.

Run:  python -m src.plantguard.diagnose train   then   python -m src.plantguard.diagnose test
"""
import time

import numpy as np
import torch
from torch import nn

from src.plantguard.deep import DEVICE
from src.plantguard.evaluate import F_TEST, F_TRAIN, FF_TEST, ROOT, TEST_RUNS, TRAIN_RUNS, VAL_RUNS, normal_train, save
from src.plantguard.tep import FAULT_AFTER, HARD_FAULTS, runs

WINDOW, STEPS, BATCH, LR = 30, 8000, 512, 2e-3
MODEL_PATH = ROOT / "models" / "diagnosis_tcn.pt"


class Classifier(nn.Module):
    def __init__(self, d, n_classes=21, channels=128, levels=5):
        super().__init__()
        layers, c_in = [], d
        for i in range(levels):
            layers += [nn.Conv1d(c_in, channels, 3, padding=2 ** i, dilation=2 ** i), nn.BatchNorm1d(channels), nn.GELU()]
            c_in = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x):                      # (B, W, d) -> class scores (B, 21)
        return self.head(self.body(x.transpose(1, 2))[:, :, -1])


class Data:
    """All runs of one split on the GPU: x (N, W + T, d) padded, y (N, T) labels."""
    def __init__(self, blocks, kind, mean, std):
        xs, ys = [], []
        T = blocks[0][1].shape[1]
        for label, arr in blocks:
            xs.append(torch.as_tensor((arr - mean) / std, dtype=torch.float32).to(DEVICE))   # straight to GPU: low RAM
            y = np.zeros((arr.shape[0], T), np.int64)
            if label:
                y[:, FAULT_AFTER[kind]:] = label
            ys.append(torch.as_tensor(y))
        x = torch.cat(xs)
        del xs
        self.x = torch.cat([x[:, :1].expand(-1, WINDOW - 1, -1), x], 1)      # repeat first sample as history
        self.y = torch.cat(ys).to(DEVICE)
        self.N, self.T = self.y.shape

    def windows(self, ir, it):
        offs = torch.arange(WINDOW, device=DEVICE)
        return self.x[ir[:, None], it[:, None] + offs[None]], self.y[ir, it]


def load(kind, run_ids, mean, std):
    fault_file, normal_file = (F_TRAIN, "TEP_FaultFree_Training") if kind == "training" else (F_TEST, FF_TEST)
    blocks = [(0, runs(normal_file, 0, run_ids))] + [(f, runs(fault_file, f, run_ids)) for f in range(1, 21)]
    return Data(blocks, kind, mean, std)


@torch.no_grad()
def predict(model, data):
    model.eval()
    ir = torch.arange(data.N, device=DEVICE).repeat_interleave(data.T)
    it = torch.arange(data.T, device=DEVICE).repeat(data.N)
    out = []
    for s in range(0, len(ir), 8192):
        x, _ = data.windows(ir[s:s + 8192], it[s:s + 8192])
        out.append(model(x).argmax(1))
    return torch.cat(out).view(data.N, data.T).cpu().numpy()


def report(pred, data, kind):
    y = data.y.cpu().numpy()
    start = FAULT_AFTER[kind]
    runs_per_class = data.N // 21
    conf = np.zeros((21, 21), np.int64)
    np.add.at(conf, (y.ravel(), pred.ravel()), 1)
    per_fault, run_level = {}, {}
    for c in range(21):
        rows = slice(c * runs_per_class, (c + 1) * runs_per_class)
        p = pred[rows, start:] if c else pred[rows]
        per_fault[c] = float((p == c).mean())
        votes = [np.bincount(r, minlength=21).argmax() for r in p]       # majority over the whole faulty period
        run_level[c] = float(np.mean(np.array(votes) == c))
    easy = [c for c in range(1, 21) if c not in HARD_FAULTS]
    return {"per_class_accuracy": per_fault, "run_level_majority_vote_accuracy": run_level,
            "mean_accuracy_17_faults": float(np.mean([per_fault[c] for c in easy])),
            "mean_accuracy_all_20_faults": float(np.mean([per_fault[c] for c in range(1, 21)])),
            "normal_samples_correct": per_fault[0],
            "run_level_accuracy_17_faults": float(np.mean([run_level[c] for c in easy])),
            "confusion_matrix_rows_true_cols_predicted": conf.tolist()}


def main(seed=0, exclude=(), path=MODEL_PATH):
    """Trains the classifier. `exclude`: fault numbers left out of training (for the unseen-fault test)."""
    torch.manual_seed(seed)
    X = normal_train().reshape(-1, 52)
    mean, std = X.mean(0), X.std(0) + 1e-6
    train = load("training", TRAIN_RUNS, mean, std)
    val = load("training", VAL_RUNS, mean, std)
    model = Classifier(52).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    per = train.N // 21
    allowed = torch.tensor([r for r in range(train.N) if r // per not in exclude], device=DEVICE)
    known = [c for c in range(1, 21) if c not in HARD_FAULTS and c not in exclude]
    best, best_state, history, t0 = -1.0, None, [], time.time()
    # Batches draw runs and times uniformly, so each fault gets about the same share of training windows.
    for step in range(1, STEPS + 1):
        model.train()
        ir = allowed[torch.randint(0, len(allowed), (BATCH,), device=DEVICE, generator=g)]
        it = torch.randint(0, train.T, (BATCH,), device=DEVICE, generator=g)
        x, y = train.windows(ir, it)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == STEPS:
            per_class = report(predict(model, val), val, "training")["per_class_accuracy"]
            acc = float(np.mean([per_class[c] for c in known]))
            history.append((step, loss.item(), acc))
            print("step", step, round(loss.item(), 4), "validation", round(acc, 4), flush=True)
            if acc > best:
                best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save({"state": model.state_dict(), "mean": torch.as_tensor(mean), "std": torch.as_tensor(std), "history": history,
                "train_seconds": round(time.time() - t0, 1), "excluded_faults": list(exclude)}, path)
    print("saved", path)


def load_blob(path=MODEL_PATH):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    blob["mean"], blob["std"] = blob["mean"].numpy(), blob["std"].numpy()
    return blob


def test():
    blob = load_blob()
    model = Classifier(52).to(DEVICE)
    model.load_state_dict(blob["state"])
    data = load("testing", TEST_RUNS, blob["mean"], blob["std"])
    result = report(predict(model, data), data, "testing")
    result |= {"history_step_loss_validation_acc": blob["history"], "train_seconds": blob["train_seconds"],
               "window_samples": WINDOW, "steps": STEPS}
    print({k: round(v, 4) for k, v in result.items() if isinstance(v, float)})
    save("diagnosis", result)


class Diagnoser:
    """Loads the trained classifier; names the most likely fault for a run from its first hour after the alarm."""
    def __init__(self, path=MODEL_PATH):
        blob = load_blob(path)
        self.mean, self.std = blob["mean"], blob["std"]
        self.model = Classifier(52).to(DEVICE)
        self.model.load_state_dict(blob["state"])
        self.model.eval()

    def likely_fault(self, run, alarm, hour=20):
        """(fault number or None, share of the windows from the alarm on that vote for it), over at most `hour`
        samples after the alarm; the normal class is ignored because an alarm has already been raised."""
        best, share, _ = self.assess(run, alarm, hour)
        return best, share

    @torch.no_grad()
    def assess(self, run, alarm, hour=20):
        """(fault or None, share of windows voting for it, mean probability the model gives it over those windows)."""
        x = torch.as_tensor((run - self.mean) / self.std, dtype=torch.float32, device=DEVICE)[None]
        x = torch.cat([x[:, :1].expand(-1, WINDOW - 1, -1), x], 1)
        ends = torch.arange(alarm, min(alarm + hour, run.shape[0]), device=DEVICE)
        offs = torch.arange(WINDOW, device=DEVICE)
        probs = torch.softmax(self.model(x[0][ends[:, None] + offs[None]]), 1)
        votes = probs.argmax(1).cpu().numpy()
        counts = np.bincount(votes, minlength=21)
        counts[0] = 0                                    # an alarm is already raised: name a fault, not "normal"
        best = int(counts.argmax())
        if not counts[best]:
            return None, 0.0, 0.0
        return best, counts[best] / max(len(votes), 1), float(probs[:, best].mean())


if __name__ == "__main__":
    import sys
    {"train": main, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "train"]()
