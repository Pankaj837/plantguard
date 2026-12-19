"""Tests that need no data files (they run anywhere, including CI)."""
import gzip
import struct

import numpy as np
import pytest

from src.plantguard import metrics, note
from src.plantguard.baselines import PCADetector, lagged
from src.plantguard.rdata import read_frame_to_npy
from src.plantguard.tep import FAULT_AREA, SENSORS, sensor_index


# ------------------------------------------------------------------ metrics
def test_first_persistent_alarm():
    a = np.array([0, 1, 0, 1, 1, 1, 0, 1, 1, 1], bool)
    assert metrics.first_persistent_alarm(a, 0) == 3
    assert metrics.first_persistent_alarm(a, 4) == 7
    assert metrics.first_persistent_alarm(a, 8) is None
    assert metrics.first_persistent_alarm(np.zeros(5, bool), 0) is None


def test_episodes_count_separate_confirmed_alarms():
    a = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1], bool)
    assert metrics.episodes(a) == 2 and metrics.episodes(np.zeros(9, bool)) == 0


def test_threshold_gives_one_percent_on_the_same_data():
    x = np.random.default_rng(0).normal(size=100_000)
    assert abs((x > metrics.threshold(x)).mean() - 0.01) < 1e-3


def test_detection_numbers_by_hand():
    scores = np.zeros((2, 10))
    scores[0, 5:] = 5            # run 0: alarms from sample 5 (fault starts at 4) -> delay 1 sample = 3 min
    scores[1, 4] = 5             # run 1: one blip only -> never 3 in a row -> missed
    r = metrics.detection(scores, thr=1.0, fault_after=4)
    assert r["runs_detected"] == 1 and r["median_delay_min"] == 3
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


FACTS = {"alarm_time": "08:12", "likely_fault": "Reactor cooling water inlet temperature", "share_of_recent_windows_agreeing_percent": 94,
         "suspects": [{"sensor": "Reactor temperature", "area": "reactor", "unit": "deg C", "now": 122.9,
                       "normal": 120.4, "direction": "higher", "spread_from_normal": 6.1}]}


def test_template_note_only_uses_fact_numbers():
    text = note.template(FACTS)
    assert note.check(text, FACTS) == []
    assert "08:12" in text and "Reactor temperature" in text


def test_check_catches_made_up_number_and_sensor():
    bad = "Alarm at 08:12. Reactor temperature is 130.0 deg C. Also check Stripper pressure."
    problems = note.check(bad, FACTS)
    assert any("130.0" in p for p in problems)
    assert any("Stripper pressure" in p for p in problems)


def test_note_falls_back_when_model_missing(monkeypatch):
    monkeypatch.setattr(note, "OLLAMA", "http://127.0.0.1:9")      # nothing listens there
    out = note.write(FACTS)
    assert out["source"] == "template" and note.check(out["note"], FACTS) == []


def test_smoothing_is_a_causal_moving_average():
    from src.plantguard.compare import Smoothed

    class Fixed:
        def score(self, r):
            return np.array([[0.0, 3, 6, 9, 12]])
    s = Smoothed(Fixed(), 3).score(None)
    assert s.tolist() == [[0.0, 1.5, 3.0, 6.0, 9.0]]          # never looks at future samples
    assert Smoothed(Fixed(), 1).score(None).tolist() == [[0.0, 3, 6, 9, 12]]


def test_low_agreement_names_no_fault():
    run = np.random.default_rng(0).normal(size=(60, 52)).astype(np.float32)
    mean, std = np.zeros(52), np.ones(52)
    sure = note.facts(run, 10, [0, 1, 2], mean, std, likely_fault=4, confidence=0.9)
    unsure = note.facts(run, 10, [0, 1, 2], mean, std, likely_fault=4, confidence=0.3, unfamiliar=True)
    assert "likely_fault" in sure and not sure.get("unfamiliar_pattern")
    assert unsure["unfamiliar_pattern"] and unsure["likely_fault"].startswith("no known fault")
    text = note.template(unsure)
    assert "No known fault matches well" in text and not note.check(text, unsure)


def test_note_that_copies_field_names_is_rejected():
    f = {"alarm_time": "08:06", "unfamiliar_pattern": True, "suspects": []}
    assert note.check("No known fault matches because unfamiliar_pattern is true.", f)
