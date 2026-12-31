"""PlantGuard demo: replays a held-out simulation run as if it were live.

Run:  PYTHONPATH=. streamlit run src/plantguard/app.py          (all test runs; needs the data)
      streamlit run demo/streamlit_app.py                       (small version, needs only this repository)
"""
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.plantguard import bundle, metrics, note
from src.plantguard.endtoend import WAIT, unfamiliar
from src.plantguard.evaluate import F_TEST, FF_TEST, TEST_RUNS
from src.plantguard.fresh import BREAK_AT, broken
from src.plantguard.tep import FAULT_AFTER, FAULTS, SAMPLE_MINUTES, SENSORS, fill_bad, runs, still

PRESSURE = 6                                    # the sensor broken in the two broken-sensor scenarios
BROKEN = {"frozen": "Broken sensor: reactor pressure freezes", "drifting": "Broken sensor: reactor pressure slowly drifts"}
STEP, LAST = 0.5, 16.0                          # the replay button: hours per step, and where it stops at the latest


@st.cache_resource(show_spinner="Loading the models...")
def models(small):
    return bundle.models() if small else bundle.full_models()


@st.cache_data
def run_data(scenario, run_id, small):
    fault = 0 if scenario in BROKEN else scenario
    run = bundle.run(fault, run_id) if small else runs(F_TEST if fault else FF_TEST, fault, [run_id])[0]
    return broken(run, PRESSURE, scenario, models(small)[0].detector.std) if scenario in BROKEN else run


def label(scenario):
    if scenario in BROKEN:
        return BROKEN[scenario]
    return "Normal running" if scenario == 0 else f"Fault {scenario}: {FAULTS[scenario][0]} ({FAULTS[scenario][1]})"


def page(small=False):
    st.set_page_config(page_title="PlantGuard", layout="wide")
    rc, dia, instrument, fam, cut = models(small)
    det, state = rc.detector, st.session_state
    st.title("PlantGuard")
    st.caption("Watches 52 sensors of a chemical plant, raises an alarm when something is wrong, and says what to check first. "
               "Tennessee Eastman simulation (public benchmark data); test runs the models never saw, replayed as if live. "
               "Not connected to a real plant. [Code and all results](https://github.com/Pankaj837/plantguard)")
    state.setdefault("scenario", 4 if small else 0)
    state.setdefault("hours", 12.0)
    if "next_hour" in state:                    # a slider can only be moved before it is drawn
        state.hours = state.pop("next_hour")

    def stop():
        state.playing = False

    pick, which, until = st.columns([3, 1, 2])   # on the page, not in a sidebar: phones hide those
    scenario = pick.selectbox("What goes wrong", [0, *BROKEN, *FAULTS], format_func=label, key="scenario", on_change=stop)
    run_id = which.selectbox("Test run", bundle.RUNS if small else TEST_RUNS, on_change=stop)
    hours = until.slider("Replay up to hour", 0.5, 48.0, step=0.5, key="hours", on_change=stop)
    if st.button("Replay from hour 7", type="primary"):
        state.playing, state.next_hour = True, 7.0
        st.rerun()
    st.caption("Everything goes wrong at hour 8. The detector is not told that. Faults 3, 9 and 15 look almost like "
               "normal running: the alarm usually misses them.")
    broken_at = BREAK_AT if scenario in BROKEN else FAULT_AFTER["testing"] if scenario else 0
    run = run_data(scenario, run_id, small)
    now = int(hours * 60 / SAMPLE_MINUTES)
    seen, bad = fill_bad(run[:now], det.mean)
    score = det.score(seen[None])[0]
    history = metrics.live_alarms(score > rc.threshold)
    alarm = history[-1][0] if history and history[-1][1] is None else None
    largest = rc.ranked(seen, alarm) if alarm is not None else []
    t_hours = np.arange(1, now + 1) * SAMPLE_MINUTES / 60

    # A replay restarts the page before Streamlit clears old text, so each part that can vanish has a place that is emptied first.
    warnings, spot = [], st.empty()
    for j in np.flatnonzero(bad.any(0)):
        warnings.append(f"Sensor fault: {SENSORS[j][1]} had {int(bad[:, j].sum())} unusable readings; its last good value is used instead.")
    frozen, stopped = rc.frozen(seen)
    frozen = [j for j in frozen if not bad[-1, j]]                  # missing readings are already reported above
    for j in frozen:
        warnings.append(f"Sensor fault: {SENSORS[j][1]} has shown exactly the same value for {still(seen)[-1, j] * SAMPLE_MINUTES} minutes.")
    if stopped:
        warnings.append("All main measurements have stopped changing: the plant has shut down or the data feed has stopped.")
    if warnings:
        with spot.container():
            for w in warnings:
                st.warning(w)
    left, right = st.columns([3, 2])
    with left:
        if alarm is None:
            st.success(f"Normal - no alarm at hour {hours:g}")
        else:
            st.error(f"ALARM since {note.clock(alarm + 1)} (hours:minutes from start)")
        cleared = [f"Earlier alarm at {note.clock(on + 1)} cleared at {note.clock(off + 1)}." for on, off in history if off is not None]
        spot = st.empty()
        if cleared:
            spot.caption("  \n".join(cleared))
        df = pd.DataFrame({"hour": t_hours, "surprise": np.maximum(score, 1e-3)})
        chart = alt.Chart(df).mark_line().encode(x=alt.X("hour", title="hour"), y=alt.Y("surprise", scale=alt.Scale(type="log"), title="surprise (log)"))
        thr = alt.Chart(pd.DataFrame({"y": [rc.threshold]})).mark_rule(color="red", strokeDash=[4, 4]).encode(y="y")
        layers = [chart, thr]
        if broken_at and hours * 60 / SAMPLE_MINUTES > broken_at:
            start = alt.Chart(pd.DataFrame({"x": [broken_at * SAMPLE_MINUTES / 60]})).mark_rule(color="gray").encode(x=alt.X("x", title="hour"))
            layers.append(start)
        st.altair_chart(alt.layer(*layers).properties(height=280), width="stretch")
        st.caption("Red dashed line: alarm level (1% of normal samples go above it). Grey line: when it really went wrong "
                   "(known only because this is a simulation).")

    advice = right.empty()
    if alarm is None:
        advice.info("Nothing to check: no alarm.")
    else:
        with advice.container():
            if now - alarm >= 5:
                ready = now - alarm >= WAIT                             # naming a fault sooner is often wrong (RESULTS.md)
                likely, conf, prob = dia.assess(seen, alarm) if ready else (None, None, None)
                facts = note.facts(seen, alarm, largest, det.mean, det.std, likely, conf,
                                   unfamiliar=ready and unfamiliar(fam, cut, seen, alarm, det, prob), frozen=frozen,
                                   lone=instrument.suspect(seen, alarm))
                st.subheader("Check first" if ready else "Check first (early look)")
                st.caption("From the first hour after the alarm. The charts show how it went on.")
                for r in facts["suspects"]:
                    st.write(f"**{r['area']}**: {note.reading(r)}")
                if not ready:
                    st.subheader("Likely fault")
                    st.write(f"Named one hour after the alarm, at {note.clock(alarm + WAIT)}. Earlier guesses are often wrong.")
                elif frozen:
                    st.subheader("Likely fault")
                    st.write("Not named: a sensor looks frozen, so check that instrument first.")
                elif facts.get("unfamiliar_pattern"):
                    st.subheader("Likely fault")
                    st.write("Unfamiliar pattern: no known fault matches well. Treat it as a new kind of problem.")
                elif likely:
                    st.subheader("Likely fault")
                    st.write(f"{facts['likely_fault']} - {facts['share_of_windows_agreeing_percent']}% of the windows in that hour agree")
                if "lone_sensor" in facts:
                    st.warning(f"Only {facts['lone_sensor']} disagrees with the other sensors: it may be drifting. Check that instrument too.")
                st.subheader("Operator note")
                st.write(note.write(facts))
            else:
                st.info("Alarm just raised - collecting a few more minutes of data.")

    below = st.empty()
    if alarm is not None:
        below = below.container()
        below.subheader("Top suspect sensors")
        t = pd.DataFrame({SENSORS[j][1]: seen[:, j] for j in largest[:3]})
        t["hour"] = t_hours
        long = t.melt("hour", var_name="sensor", value_name="value")
        below.altair_chart(alt.Chart(long).mark_line().encode(x="hour", y=alt.Y("value", scale=alt.Scale(zero=False)), color="sensor")
                           .properties(height=220).facet(row="sensor").resolve_scale(y="independent"), width="stretch")

    if state.get("playing"):
        if hours >= LAST or (alarm is not None and now - alarm >= WAIT):
            state.playing = False
        else:
            time.sleep(0.3)
            state.next_hour = hours + STEP
            st.rerun()


if __name__ == "__main__":
    page()
