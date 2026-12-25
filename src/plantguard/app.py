"""PlantGuard demo: replays a held-out simulation run as if it were live.

Run:  PYTHONPATH=. streamlit run src/plantguard/app.py
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.plantguard import metrics, note
from src.plantguard.diagnose import Diagnoser
from src.plantguard.endtoend import WAIT, unfamiliar, warning
from src.plantguard.evaluate import F_TEST, FF_TEST, TEST_RUNS
from src.plantguard.instrument import Instrument
from src.plantguard.run_rootcause import chosen
from src.plantguard.tep import FAULT_AFTER, FAULTS, SAMPLE_MINUTES, SENSORS, fill_bad, runs, still

st.set_page_config(page_title="PlantGuard", layout="wide")


@st.cache_resource
def models():
    rc = chosen()
    return rc.detector, rc, Diagnoser(), Instrument.ready(), *warning()


@st.cache_data
def run_data(fault, run_id):
    return runs(F_TEST, fault, [run_id])[0] if fault else runs(FF_TEST, 0, [run_id])[0]


det, rc, dia, instrument, fam, cut = models()
st.title("PlantGuard")
st.caption("Tennessee Eastman plant simulation (public benchmark data). Held-out test runs, replayed as if live. "
           "Not connected to a real plant.")

with st.sidebar:
    fault = st.selectbox("Scenario", [0] + list(FAULTS),
                         format_func=lambda f: "Normal running" if f == 0 else f"Fault {f}: {FAULTS[f][0]} ({FAULTS[f][1]})")
    run_id = st.selectbox("Simulation run (test set)", TEST_RUNS)
    hours = st.slider("Replay up to hour", 0.5, 48.0, 12.0, 0.5)
    st.caption("In this data every fault starts at hour 8. The detector is not told that.")

run = run_data(fault, run_id)
now = int(hours * 60 / SAMPLE_MINUTES)
seen, bad = fill_bad(run[:now], det.mean)
score = det.score(seen[None])[0]
history = metrics.live_alarms(score > rc.threshold)
alarm = history[-1][0] if history and history[-1][1] is None else None
largest = rc.ranked(seen, alarm) if alarm is not None else []
t_hours = np.arange(1, now + 1) * SAMPLE_MINUTES / 60

for j in np.flatnonzero(bad.any(0)):
    st.warning(f"Sensor fault: {SENSORS[j][1]} had {int(bad[:, j].sum())} unusable readings; its last good value is used instead.")
frozen, stopped = rc.frozen(seen)
frozen = [j for j in frozen if not bad[-1, j]]                  # missing readings are already reported above
for j in frozen:
    st.warning(f"Sensor fault: {SENSORS[j][1]} has shown exactly the same value for {still(seen)[-1, j] * SAMPLE_MINUTES} minutes.")
if stopped:
    st.warning("All main measurements have stopped changing: the plant has shut down or the data feed has stopped.")
left, right = st.columns([3, 2])
with left:
    if alarm is None:
        st.success(f"Normal - no alarm at hour {hours:g}")
    else:
        st.error(f"ALARM since {note.clock(alarm + 1)} (hours:minutes from start)")
    for on, off in history:
        if off is not None:
            st.caption(f"Earlier alarm at {note.clock(on + 1)} cleared at {note.clock(off + 1)}.")
    df = pd.DataFrame({"hour": t_hours, "surprise": np.maximum(score, 1e-3)})
    chart = alt.Chart(df).mark_line().encode(x=alt.X("hour", title="hour"), y=alt.Y("surprise", scale=alt.Scale(type="log"), title="surprise (log)"))
    thr = alt.Chart(pd.DataFrame({"y": [rc.threshold]})).mark_rule(color="red", strokeDash=[4, 4]).encode(y="y")
    layers = [chart, thr]
    if fault and hours * 60 / SAMPLE_MINUTES > FAULT_AFTER["testing"]:
        start = alt.Chart(pd.DataFrame({"x": [FAULT_AFTER["testing"] * SAMPLE_MINUTES / 60]})).mark_rule(color="gray").encode(x=alt.X("x", title="hour"))
        layers.append(start)
    st.altair_chart(alt.layer(*layers).properties(height=280), width="stretch")
    st.caption("Red dashed line: alarm level (1% of normal samples go above it). Grey line: true fault start "
               "(known only because this is a simulation).")

with right:
    if alarm is not None and now - alarm >= 5:
        ready = now - alarm >= WAIT                             # naming a fault sooner is often wrong (RESULTS.md)
        likely, conf, prob = dia.assess(seen, alarm) if ready else (None, None, None)
        facts = note.facts(seen, alarm, largest, det.mean, det.std, likely, conf,
                           unfamiliar=ready and unfamiliar(fam, cut, seen, alarm, det, prob), frozen=frozen,
                           lone=instrument.suspect(seen, alarm))
        st.subheader("Check first" if ready else "Check first (early look)")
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
            st.write(f"{facts['likely_fault']} - {facts['share_of_recent_windows_agreeing_percent']}% of recent windows agree")
        if "lone_sensor" in facts:
            st.warning(f"Only {facts['lone_sensor']} disagrees with the other sensors: it may be drifting. Check that instrument too.")
        st.subheader("Operator note")
        st.write(note.write(facts))
    elif alarm is not None:
        st.info("Alarm just raised - collecting a few more minutes of data.")

if alarm is not None:
    st.subheader("Top suspect sensors")
    pick = largest[:3]
    t = pd.DataFrame({SENSORS[j][1]: seen[:, j] for j in pick})
    t["hour"] = t_hours
    long = t.melt("hour", var_name="sensor", value_name="value")
    st.altair_chart(alt.Chart(long).mark_line().encode(x="hour", y=alt.Y("value", scale=alt.Scale(zero=False)), color="sensor")
                    .properties(height=220).facet(row="sensor").resolve_scale(y="independent"), width="stretch")
