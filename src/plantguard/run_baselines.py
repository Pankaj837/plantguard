"""Stage 1: PCA and dynamic PCA. The number of lags is chosen on validation runs, then the test runs are scored once.

Run:  python -m src.plantguard.run_baselines
"""
from src.plantguard.baselines import PCADetector
from src.plantguard.evaluate import ROOT, evaluate, normal_train, save


def main():
    (ROOT / "models").mkdir(exist_ok=True)
    X = normal_train()
    results = {}
    pca = PCADetector(lags=0).fit(X)
    results["pca"] = evaluate(pca, "PCA (T2 + SPE)") | {"components": pca.k}
    choice = {}
    for lags in (1, 2, 3, 5, 8, 10, 15, 20):
        d = PCADetector(lags=lags).fit(X)
        choice[lags] = evaluate(d, f"DPCA lags={lags}", split="validation")["summary"]["mean_detection_rate_17_faults"]
        print("validation DPCA lags", lags, round(choice[lags], 4), flush=True)
    best = max(choice, key=choice.get)
    dpca = PCADetector(lags=best).fit(X)
    results["dpca"] = evaluate(dpca, f"Dynamic PCA (lags={best})") | {"components": dpca.k, "lags_chosen_on_validation": choice}
    for k, v in results.items():
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v["summary"].items()})
    save("baselines", results)
    pca.save(ROOT / "models" / "pca.npz")
    dpca.save(ROOT / "models" / "dpca.npz")


if __name__ == "__main__":
    main()
