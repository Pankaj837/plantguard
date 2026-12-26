"""Claims test: RESULTS.md and the README numbers must be exactly what the measured reports/*.json say."""
import pytest

from src.plantguard.evaluate import REPORTS, ROOT

NEEDED = ["baselines", "deep", "compare", "diagnosis", "rootcause", "notes", "endtoend", "curves", "fresh", "checks"]
pytestmark = pytest.mark.skipif(not all((REPORTS / f"{n}.json").exists() for n in NEEDED),
                                reason="reports not built yet (run setup/run_all.sh)")


def test_results_and_readme_match_reports():
    from src.plantguard import make_results
    results, block = make_results.build()
    assert (ROOT / "RESULTS.md").read_text(encoding="utf-8") == results, "run python -m src.plantguard.make_results"
    assert make_results.readme_block((ROOT / "README.md").read_text(encoding="utf-8")) == block


def test_choices_were_made_on_validation():
    from src.plantguard.evaluate import load
    c, rc = load("compare"), load("rootcause")
    best = c["best_on_validation"]
    val = {n: d["validation_by_smoothing"][str(d["smoothing_chosen_on_validation"])] for n, d in c["detectors"].items()}
    assert best == max(val, key=val.get)
    ch = rc["chosen_on_validation"]
    v = rc["validation"]
    assert v[ch["ranker"]][f"mean_hit_rate_{ch['method']}"] == max(
        v[r][f"mean_hit_rate_{m}"] for r in v for m in ("largest", "first_moved"))


def test_hard_fault_table_columns_match_their_headers():
    from src.plantguard.evaluate import load
    from src.plantguard.make_results import hard_faults_table
    pca = load("compare")["detectors"]["PCA"]["test_by_seed"][0]["faults"]
    lines = hard_faults_table(load("checks")["paired"]).splitlines()
    assert lines[0].endswith("| Fault 3 | Fault 9 | Fault 15 |")
    assert [int(x.split("(")[0]) for x in lines[2].split("|")[3:6]] == [pca[f]["runs_detected"] for f in ("3", "9", "15")]


def test_paired_counts_agree_with_the_comparison():
    """checks.json was scored separately: its alarm counts must equal those in compare.json for every detector and seed."""
    from src.plantguard.evaluate import load
    c, paired = load("compare")["detectors"], load("checks")["paired"]
    for name, seeds in paired.items():
        for row, t in zip(seeds, c[name]["test_by_seed"], strict=True):
            for f, r in row.items():
                assert r["with"] == t["faults"][f]["runs_detected"]
                assert r["without"] == t["normal"]["runs_with_3_in_a_row_after_hour_8"]
                assert r["with"] - r["without"] == r["only_with"] - r["only_without"]


def test_look_back_cap_exceptions_are_stated():
    """Every deep model whose chosen window is over one hour is named where the one-hour cap is stated."""
    from src.plantguard.evaluate import load
    from src.plantguard.make_results import build
    names = {"tcn": "TCN", "lstm_ae": "LSTM autoencoder"}
    over = [names[k] for k, v in load("deep")["test"].items() if v["window_chosen_on_validation"] > 20]
    cap = next(p for p in build()[0].split("\n- ") if p.startswith("Lags (or window)"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for n in over:
        assert f"except the {n}'s window" in cap
        assert f"every model but the {n}" in readme


def test_waiting_table_says_the_warning_is_the_one_hour_one():
    from src.plantguard import endtoend
    from src.plantguard.make_results import build
    assert endtoend.WAIT == 20 and "| Wrong, no warning after 1 hour (test) |" in build()[0]


def test_never_seen_row_compares_the_same_measure():
    """Known-fault alarms warned: both columns from the model trained on all faults (fresh.naming uses it, not the group models)."""
    from src.plantguard.evaluate import load
    from src.plantguard.make_results import build, pct
    row = next(r for r in build()[1].splitlines() if r.startswith("| Fault type never seen"))
    first, second = row.split("|")[2:4]
    assert f"({pct(load('endtoend')['warning']['known_fault_alarms_warned'], 0)} of known-fault" in first
    assert f"({pct(load('fresh')['naming']['known_alarms_warned'], 0)})" in second
