"""Tests on the real data. Skipped when the data has not been downloaded (for example in CI)."""
import numpy as np
import pytest

from src.plantguard import evaluate as ev
from src.plantguard.data import NPY, RAW
from src.plantguard.tep import FAULT_AFTER, labels, run_starts, runs

HAVE_DATA = all((NPY / n / "columns.txt").exists() for n in (ev.FF_TRAIN, ev.FF_TEST, ev.F_TRAIN, ev.F_TEST))
pytestmark = pytest.mark.skipif(not HAVE_DATA, reason="data not downloaded")


def test_splits_do_not_overlap():
    assert not set(ev.TRAIN_RUNS) & set(ev.VAL_RUNS)
    assert not set(ev.TRAIN_RUNS) & set(ev.TEST_RUNS)
    assert not set(ev.VAL_RUNS) & set(ev.TEST_RUNS)
    assert sorted(ev.TRAIN_RUNS + ev.VAL_RUNS + ev.TEST_RUNS) == list(range(1, 501))


def test_every_file_has_every_run():
    assert len(run_starts(ev.FF_TRAIN)) == 500 and len(run_starts(ev.FF_TEST)) == 500
    assert len(run_starts(ev.F_TRAIN)) == 20 * 500 and len(run_starts(ev.F_TEST)) == 20 * 500


def test_converted_values_match_pyreadr():
    pyreadr = pytest.importorskip("pyreadr")
    ref = next(iter(pyreadr.read_r(RAW / "TEP_FaultFree_Training.RData").values()))
    mine = runs(ev.FF_TRAIN, 0, [1, 500])
    for k, r in enumerate([1, 500]):
        block = ref[ref.simulationRun == r].iloc[:, 3:].to_numpy(np.float32)
        assert np.array_equal(block, mine[k])


def test_fault_is_visible_after_start_for_an_easy_fault():
    # fault 6 (A feed loss) moves the A feed sensor strongly; it must look normal before the start and not after
    x = runs(ev.F_TEST, 6, [451])[0, :, 0]
    before, after = x[:FAULT_AFTER["testing"]], x[FAULT_AFTER["testing"] + 20:]
    assert abs(after.mean() - before.mean()) > 5 * before.std()


def test_labels():
    lab = labels("testing")
    assert lab.sum() == 960 - 160 and not lab[:160].any() and lab[160:].all()


def test_reported_threshold_gives_about_one_percent_false_alarms():
    for name in ("pca", "dpca"):
        r = ev.load("baselines")[name]
        assert 0.003 < r["normal"]["false_alarm_rate"] < 0.02
