"""The small demo bundle works on its own, on a machine without the data (as on GitHub and on a hosting site)."""
import numpy as np
import pytest

from src.plantguard import bundle, metrics, note
from src.plantguard.endtoend import WAIT, unfamiliar
from src.plantguard.fresh import broken
from src.plantguard.tep import FAULTS


def answer(models, run, hour=16):
    """What the page would say at that hour: (alarm sample, facts)."""
    rc, dia, instrument, fam, cut = models
    det, seen = rc.detector, run[:hour * 20]
    history = metrics.live_alarms(det.score(seen[None])[0] > rc.threshold)
    alarm = history[-1][0] if history and history[-1][1] is None else None
    if alarm is None or alarm + WAIT > len(seen):
        return alarm, None
    likely, share, prob = dia.assess(seen, alarm)
    return alarm, note.facts(seen, alarm, rc.ranked(seen, alarm), det.mean, det.std, likely, share,
                             unfamiliar=unfamiliar(fam, cut, seen, alarm, det, prob), frozen=rc.frozen(seen)[0],
                             lone=instrument.suspect(seen, alarm))


@pytest.fixture(scope="module")
def small():
    return bundle.models()


def test_bundle_names_a_fault_and_stays_quiet_on_normal_running(small):
    alarm, facts = answer(small, bundle.run(4, 451))
    assert 160 <= alarm < 170 and "eactor cooling water inlet temperature" in facts["likely_fault"]
    assert answer(small, bundle.run(0, 451))[0] is None


def test_bundle_points_at_the_broken_sensor(small):
    normal, std = bundle.run(0, 451), small[0].detector.std
    assert answer(small, broken(normal, 6, "frozen", std), 24)[1]["frozen_sensors"] == ["Reactor pressure"]
    assert answer(small, broken(normal, 6, "drifting", std), 30)[1]["lone_sensor"] == "Reactor pressure"


def test_bundle_gives_the_same_answers_as_the_full_models(small):
    if not ((bundle.ROOT / "models" / "tcn_s0.pt").exists() and (bundle.ROOT / "data" / "npy").exists()):
        pytest.skip("data or models not built")
    full = bundle.full_models()
    assert full[0].threshold == small[0].threshold
    named = 0
    for f in (0, *FAULTS):
        for r in bundle.RUNS:
            run = bundle.run(f, r)
            assert np.isfinite(run).all() and run.shape == (960, 52)
            a, b = answer(full, run), answer(small, run)
            assert a == b, (f, r)
            named += b[1] is not None
    assert named > 30


def test_hosted_demo_accepts_visitors():
    """The full app listens on this computer only; the demo's own config must open it up, or a hosting site shows nothing."""
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    address = [tomllib.loads((root / p / ".streamlit/config.toml").read_text())["server"]["address"] for p in ("", "demo")]
    assert address == ["127.0.0.1", "0.0.0.0"]


@pytest.mark.parametrize("scenario", [0, "frozen", "drifting", 3, 4, 12, 18])
def test_page_says_something_consistent(scenario):
    """Draws the real page. Normal: nothing to check. An hour after an alarm: always a "Likely fault" part."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "demo/streamlit_app.py"), default_timeout=120).run()
    page.selectbox(key="scenario").set_value(scenario)
    for run_id in bundle.RUNS:
        page.selectbox[1].set_value(run_id)
        page.slider(key="hours").set_value(16.0).run()
        assert not page.exception
        heads, alarmed = [h.value for h in page.subheader], bool(page.error)
        assert ("Likely fault" in heads) == ("Top suspect sensors" in heads) == alarmed
        assert any("Nothing to check" in i.value for i in page.info) != alarmed
