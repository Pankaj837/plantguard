"""Stage 4 runner. The alarm always comes from the headline detector (chosen in compare.py). The suspect ranking can
come from the TCN or from dynamic PCA, by "largest" or "first_moved": the pair is chosen on VALIDATION runs
(faulty testing runs 401-450), then every pair is reported on the test runs.

Run:  python -m src.plantguard.run_rootcause
"""
from src.plantguard import rootcause
from src.plantguard.baselines import PCADetector
from src.plantguard.compare import headline
from src.plantguard.deep import DeepDetector
from src.plantguard.evaluate import ROOT, TEST_RUNS, VAL_RUNS, save


def rankers():
    return {"TCN": DeepDetector.load(ROOT / "models" / "tcn_s0.pt"), "dynamic PCA": PCADetector.load(ROOT / "models" / "dpca.npz")}


def main():
    name, alarm_det = headline()
    out = {"alarm_detector": name, "validation": {}, "test": {}}
    for split, ids in (("validation", VAL_RUNS), ("test", TEST_RUNS)):
        for rname, ranker in rankers().items():
            out[split][rname] = rootcause.evaluate(alarm_det, f"alarm: {name}; ranking: {rname}", ranker, ids)
            print(split, rname, {k: round(v, 3) for k, v in out[split][rname].items() if k.startswith("mean")}, flush=True)
    best = max(((r, m) for r in out["validation"] for m in ("largest", "first_moved")),
               key=lambda rm: out["validation"][rm[0]][f"mean_hit_rate_{rm[1]}"])
    out["chosen_on_validation"] = {"ranker": best[0], "method": best[1]}
    print("chosen on validation:", best)
    save("rootcause", out)


def chosen():
    """RootCause set up as chosen on validation (reads reports/rootcause.json)."""
    from src.plantguard.evaluate import load
    c = load("rootcause")["chosen_on_validation"]
    return rootcause.RootCause(headline()[1], rankers()[c["ranker"]], c["method"])


if __name__ == "__main__":
    main()
