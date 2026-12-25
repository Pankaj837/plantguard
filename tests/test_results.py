"""Claims test: RESULTS.md and the README numbers must be exactly what the measured reports/*.json say."""
import pytest

from src.plantguard.evaluate import REPORTS, ROOT

NEEDED = ["baselines", "deep", "compare", "diagnosis", "rootcause", "notes", "endtoend", "curves", "fresh"]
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
    c = load("compare")
    pca = c["detectors"]["PCA"]["test_by_seed"][0]["faults"]
    lines = hard_faults_table(c).splitlines()
    assert lines[0].endswith("| Fault 3 | Fault 9 | Fault 15 |")
    assert [int(x.split("(")[0]) for x in lines[2].split("|")[3:6]] == [pca[f]["runs_detected"] for f in ("3", "9", "15")]
