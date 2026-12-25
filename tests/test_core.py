"""Tests that need no data files (they run anywhere, including CI)."""
import gzip
import struct

import numpy as np
import pytest

from src.plantguard import metrics, note
from src.plantguard.baselines import PCADetector, lagged
from src.plantguard.rdata import read_frame_to_npy
from src.plantguard.tep import FAULT_AREA, SENSORS, fill_bad, sensor_index


# ------------------------------------------------------------------ metrics
def test_confirmed_alarm_is_the_third_sample_in_a_row():
    a = np.array([0, 1, 0, 1, 1, 1, 0, 1, 1, 1], bool)
    assert metrics.confirmed_alarm(a, 0) == 5
    assert metrics.confirmed_alarm(a, 4) == 9
    assert metrics.confirmed_alarm(a, 8) is None
    assert metrics.confirmed_alarm(np.zeros(5, bool), 0) is None


def test_a_cleared_false_alarm_does_not_hide_the_real_one():
    a = np.zeros(100, bool)
    a[10:14] = a[60:] = True                                      # a blip of 4 samples, then a lasting fault
    assert metrics.live_alarms(a) == [(12, 33), (62, None)]       # cleared after 20 quiet samples (14..33)
    assert metrics.live_alarms(a[:30]) == [(12, None)]            # not cleared yet
    assert metrics.live_alarms(np.zeros(50, bool)) == []


def test_episodes_count_separate_confirmed_alarms():
    a = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1], bool)
    assert metrics.episodes(a) == 2 and metrics.episodes(np.zeros(9, bool)) == 0


def test_threshold_gives_one_percent_on_the_same_data():
    x = np.random.default_rng(0).normal(size=100_000)
    assert abs((x > metrics.threshold(x)).mean() - 0.01) < 1e-3


def test_detection_numbers_by_hand():
    scores = np.zeros((2, 10))
    scores[0, 5:] = 5            # run 0: alarms at 5, 6, 7 (fault starts at 4): confirmed at 7 -> 3 samples = 9 min
    scores[1, 4] = 5             # run 1: one blip only -> never 3 in a row -> missed
    r = metrics.detection(scores, thr=1.0, fault_after=4)
    assert r["runs_detected"] == 1 and r["median_delay_min"] == 9
    assert r["detection_rate"] == pytest.approx((5 / 6 + 1 / 6) / 2)


def test_bootstrap_range_contains_mean():
    m, lo, hi = metrics.bootstrap_mean(np.linspace(0, 1, 50))
    assert lo <= m <= hi and hi - lo < 0.3


# ------------------------------------------------------------------ PCA
def test_lagged_shapes_and_order():
    x = np.arange(2 * 4 * 1, dtype=float).reshape(2, 4, 1)
    y = lagged(x, 2)
    assert y.shape == (2, 4, 3)
    assert list(y[0, 3]) == [3, 2, 1]            # now, one sample ago, two samples ago
    assert list(y[0, 0]) == [0, 0, 0]            # start of run repeats the first sample


def test_pca_matches_sklearn_components():
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(1)
    data = rng.normal(size=(20, 50, 6)) @ rng.normal(size=(6, 6))
    d = PCADetector(variance=0.999).fit(data)
    Z = (data.reshape(-1, 6) - d.mean) / d.std
    ref = PCA(n_components=d.k).fit(Z)
    assert np.allclose(np.abs(ref.components_), np.abs(d.P.T), atol=1e-6)


def test_pca_scores_a_shifted_sensor_higher():
    rng = np.random.default_rng(2)
    # sensors that move together, so the PCA leaves a residual for the contributions to work on
    normal = rng.normal(size=(30, 100, 1)) + 0.3 * rng.normal(size=(30, 100, 5))
    d = PCADetector().fit(normal)
    assert d.k < 5
    bad = normal[:2].copy()
    bad[:, 50:, 3] += 8
    s = d.score(bad)
    assert s[:, 50:].mean() > 5 * s[:, :50].mean()
    c = d.contributions(bad)[:, 50:].mean((0, 1))
    assert int(np.argmax(c)) == 3


# ------------------------------------------------------------------ R file reader
def _xdr_frame(path, cols):
    """Writes a tiny R data frame in the save() format (gzip + XDR), the way R does."""
    def i(v):
        return struct.pack(">i", v)

    def chars(s):
        return i(0x00040009) + i(len(s)) + s.encode()

    def sym(s):
        return i(1) + chars(s)
    names = list(cols)
    n = len(cols[names[0]])
    body = b"RDX3\nX\n" + i(3) + i(0x040400) + i(0x030500) + i(5) + b"UTF-8"
    body += i(0x402) + sym("df") + i(0x313) + i(len(names))
    for c in names:
        v = np.asarray(cols[c])
        body += (i(14) + i(n) + v.astype(">f8").tobytes()) if v.dtype.kind == "f" else (i(13) + i(n) + v.astype(">i4").tobytes())
    body += i(0x402) + sym("names") + i(16) + i(len(names)) + b"".join(chars(c) for c in names)
    body += i(0x402) + sym("class") + i(16) + i(1) + chars("data.frame") + i(254)
    with gzip.open(path, "wb") as f:
        f.write(body)


def test_rdata_reader_round_trip(tmp_path):
    cols = {"faultNumber": np.array([1, 1, 2], np.int32), "xmeas_1": np.array([0.5, -1.25, 3.0])}
    _xdr_frame(tmp_path / "t.RData", cols)
    name, names, rows = read_frame_to_npy(tmp_path / "t.RData", tmp_path / "out", dtype=np.float64)
    X = np.load(tmp_path / "out" / "X.npy")
    assert (name, names, rows) == ("df", ["faultNumber", "xmeas_1"], 3)
    assert X.tolist() == [[1, 0.5], [1, -1.25], [2, 3.0]]


def test_rdata_reader_rejects_other_files(tmp_path):
    with gzip.open(tmp_path / "bad.RData", "wb") as f:
        f.write(b"hello world")
    with pytest.raises(ValueError):
        read_frame_to_npy(tmp_path / "bad.RData", tmp_path / "o")


# ------------------------------------------------------------------ plant description and notes
def test_every_scored_fault_area_has_sensors():
    assert len(SENSORS) == 52
    for area in FAULT_AREA.values():
        assert len(sensor_index(area)) >= 2


FACTS = {"alarm_time": "08:12", "likely_fault": "Reactor cooling water inlet temperature", "share_of_windows_agreeing_percent": 94,
         "suspects": [{"sensor": "Reactor temperature", "area": "reactor", "unit": "deg C", "now": 122.9,
                       "normal": 120.4, "behaviour": "higher", "spread_from_normal": 6.1}]}


def test_template_note_only_uses_fact_numbers():
    assert note.write(FACTS) == (
        "Alarm at 08:12. Best match, not a certainty: reactor cooling water inlet temperature (94% of the windows in that hour agree). "
        "Check first, from the first hour after the alarm: Reactor temperature was higher than normal (122.9 vs 120.4 deg C). Start with the reactor area.")


def test_note_never_says_higher_or_lower_for_a_sensor_at_its_normal_level():
    mean, std = np.full(52, 50.0), np.ones(52)
    run = np.full((60, 52), 50.2, np.float32)
    run[:, 0] = 53
    run[:, 1] += 4 * np.sin(np.arange(60))
    f = note.facts(run, 10, [0, 1, 2], mean, std)
    assert [r["behaviour"] for r in f["suspects"]] == ["higher", "swinging", "out of step"]
    text = note.write(f)
    assert text.count("than normal (") == 1 and "swung more than normal around" in text and "did not move with" in text


def test_fault_names_keep_their_capital_letter():
    assert "certainty: D feed temperature (94%" in note.write(FACTS | {"likely_fault": "D feed temperature"})


def test_smoothing_is_a_causal_moving_average():
    from src.plantguard.compare import Smoothed

    class FirstSensor:
        mean = np.zeros(52)

        def score(self, r):
            return r[:, :, 0]
    x = np.zeros((1, 5, 52), np.float32)
    x[0, :, 0] = [0, 3, 6, 9, 12]
    assert Smoothed(FirstSensor(), 3).score(x).tolist() == [[0.0, 1.5, 3.0, 6.0, 9.0]]          # never looks at future samples
    assert Smoothed(FirstSensor(), 1).score(x).tolist() == [[0.0, 3, 6, 9, 12]]


def test_one_bad_reading_does_not_blind_the_detector():
    from src.plantguard.compare import Smoothed
    rng = np.random.default_rng(0)
    normal = rng.normal(size=(20, 300, 1)) + 0.5 * rng.normal(size=(20, 300, 52))
    s = Smoothed(PCADetector().fit(normal), 20)
    thr = metrics.threshold(s.score(normal))
    run = normal[0].astype(np.float32)
    run[200:, 7] += 6                                                                # the real fault
    clean = metrics.confirmed_alarm(s.score(run[None])[0] > thr, 200)
    for glitch in (np.nan, np.inf, -np.inf, 3e38, 65535.0):
        broken = run.copy()
        broken[50, 3] = glitch
        score = s.score(broken[None])[0]
        assert np.isfinite(score).all() and (score[220:] > thr).all()
        assert abs(metrics.confirmed_alarm(score > thr, 200) - clean) <= 1


def test_bad_readings_are_replaced_by_the_last_good_value():
    x = np.zeros((6, 52), np.float32) + np.arange(6)[:, None]
    x[[0, 1], 0], x[[3, 4], 1] = np.nan, np.inf
    filled, bad = fill_bad(x, np.full(52, 9.0))
    assert filled[:, 0].tolist() == [9, 9, 2, 3, 4, 5]                               # nothing good yet: the normal value
    assert filled[:, 1].tolist() == [0, 1, 2, 2, 2, 5] and bad.sum() == 4
    assert np.array_equal(fill_bad(x[None], np.full(52, 9.0))[0][0], filled)         # several runs at once


def test_memory_of_a_score_is_measured_not_claimed():
    from src.plantguard.compare import Smoothed, memory
    normal = np.random.default_rng(0).normal(size=(20, 100, 4))
    s = Smoothed(PCADetector(lags=5).fit(normal), 10)
    x = normal[:1].copy()
    before = s.score(x)
    x[0, 40] += 5
    moved = np.flatnonzero(s.score(x)[0] != before[0])
    assert moved[0] == 40 and moved[-1] - moved[0] + 1 == memory(s.detector, 10) == 15


def test_low_agreement_names_no_fault():
    run = np.random.default_rng(0).normal(size=(60, 52)).astype(np.float32)
    mean, std = np.zeros(52), np.ones(52)
    sure = note.facts(run, 10, [0, 1, 2], mean, std, likely_fault=4, confidence=0.9)
    unsure = note.facts(run, 10, [0, 1, 2], mean, std, likely_fault=4, confidence=0.3, unfamiliar=True)
    assert "likely_fault" in sure and not sure.get("unfamiliar_pattern")
    assert unsure["unfamiliar_pattern"] and "likely_fault" not in unsure
    assert "No known fault matches well" in note.write(unsure)
    nothing = note.facts(run, 10, [0, 1, 2], mean, std, likely_fault=None, unfamiliar=True)       # the classifier says "normal"
    assert "No known fault matches well" in note.write(nothing)


def test_facts_survive_a_missing_reading_and_refuse_a_bad_index():
    run, mean, std = np.ones((60, 52), np.float32), np.zeros(52), np.ones(52)
    run[12, 0] = np.nan
    assert note.facts(run, 10, [0, 1, 2], mean, std)["suspects"][0]["now"] == 1.0
    with pytest.raises(ValueError, match="outside the run"):
        note.facts(run, 60, [0, 1, 2], mean, std)


def test_warning_cutoffs_keep_known_alarms_within_the_limit():
    from src.plantguard.endtoend import WARN_SHARE, cutoffs, strange
    rng = np.random.default_rng(0)
    d, p = rng.random(850) * 10, rng.random(850)
    for cut in cutoffs(d, p).values():
        assert 0.08 < np.mean([strange(cut, a, b) for a, b in zip(d, p)]) <= WARN_SHARE + 1 / 850
    both = cutoffs(d, p)["both"]
    assert strange(both, 11, 1.0) and strange(both, 0, -0.1) and not strange(both, 0, 1.0)


def test_still_counts_repeats_and_finds_a_shutdown():
    from src.plantguard.tep import still, stop_sample
    run = np.random.default_rng(0).normal(size=(100, 52))
    assert still(run).max() == 1 and stop_sample(run) is None
    run[60:, 3] = run[59, 3]
    assert still(run)[59, 3] == 1 and still(run)[-1, 3] == 41 and stop_sample(run) is None
    run[50:] = run[49]
    assert stop_sample(run) == 50 and (run[50:] == run[49]).all()


def test_frozen_measurement_is_reported_but_not_a_resting_valve_or_a_stopped_plant():
    from src.plantguard.rootcause import RootCause
    rc = RootCause.__new__(RootCause)
    rc.still_limit = np.full(52, 10)
    run = np.random.default_rng(0).normal(size=(100, 52))
    assert rc.frozen(run) == ([], False)
    run[80:, [6, 45]] = run[79, [6, 45]]                    # a measurement and a valve signal
    assert rc.frozen(run) == ([6], False)
    assert rc.frozen(run[:85]) == ([], False)               # not yet long enough
    run[80:] = run[79]
    assert rc.frozen(run) == ([], True)


def test_note_sends_the_operator_to_a_frozen_instrument_and_names_no_fault():
    mean, std = np.zeros(52), np.ones(52)
    f = note.facts(np.zeros((60, 52)), 10, [0, 1, 2], mean, std, likely_fault=4, confidence=0.9, frozen=[6])
    text = note.write(f)
    assert "likely_fault" not in f and "Reactor pressure stopped changing" in text and "cooling" not in text


def test_broken_changes_one_sensor_only_after_it_breaks():
    from src.plantguard.fresh import BREAK_AT, broken
    run = np.random.default_rng(0).normal(size=(300, 52))
    for how in ("frozen", "drifting"):
        r = broken(run, 7, how, np.ones(52))
        assert (r[:BREAK_AT] == run[:BREAK_AT]).all() and (np.delete(r, 7, 1) == np.delete(run, 7, 1)).all()
    assert (broken(run, 7, "frozen", np.ones(52))[BREAK_AT:, 7] == run[BREAK_AT - 1, 7]).all()
    assert np.isclose((broken(run, 7, "drifting", np.ones(52)) - run)[BREAK_AT + 19, 7], 0.5)      # after one hour


def test_instrument_check_tells_one_drifting_sensor_from_a_plant_that_moves():
    from src.plantguard.instrument import Instrument
    rng = np.random.default_rng(0)

    def normal(n):                                                # sensors driven by 5 shared causes, plus a little noise
        return (rng.normal(size=(n, 200, 5)).cumsum(1) * 0.05 @ mix + 0.1 * rng.normal(size=(n, 200, 52))).astype(np.float32)

    mix = np.random.default_rng(1).normal(size=(5, 52))
    m = Instrument.fit(normal(60), normal(30))
    run = normal(1)[0]
    one, plant = run.copy(), run.copy()
    one[100:, 7] += 3 * m.std[7]
    plant[100:, :20] += 3 * m.std[:20] * np.where(np.arange(20) % 2, 1, -1)
    assert m.suspect(one, 100) == 7
    assert m.suspect(plant, 100) is None and m.suspect(run, 100) is None
    assert m.suspect(one, 190) is None                            # the hour after the alarm is not over yet


def test_note_adds_the_drift_warning_and_keeps_the_fault_name():
    f = note.facts(np.zeros((60, 52)), 10, [0, 1, 2], np.zeros(52), np.ones(52), likely_fault=4, confidence=0.9, lone=6)
    text = note.write(f)
    assert "Only Reactor pressure disagrees" in text and "reactor cooling water inlet temperature" in text
