# PlantGuard

**Early fault detection, diagnosis and root-cause hints for a chemical plant, with a plain-language note for the
operator.** A plant has dozens of sensors, and one fault can disturb many of them at once. PlantGuard says that something is
wrong, what it probably is, and where to look first.

### [Try the live demo](https://plantguard-demo.streamlit.app/) (nothing to install; it may need a minute to wake up)

Built and measured on the Tennessee Eastman process, the standard public benchmark for plant monitoring.

> This is a **simulation** benchmark, not a real plant. Every number below was measured on held-out simulation runs
> that were not used to train or tune anything. Models, alarm level and cut-offs were final before the second test; it led to
> two extra checks for broken sensors (RESULTS.md, section 5).

## Results

<!-- numbers:start -->
| | First test (50 runs per fault) | Second test (400 other unused runs per fault) |
|---|---|---|
| Fault detection (17 visible faults, about 1% false alarms) | **98.1%** of faulty samples flagged (TCN) | **98.1%** |
| Plain PCA, same rules | 85.8% | 85.9% |
| Dynamic PCA, the strongest classical method | 95.6%; alarm after 52 min | 95.7%; 54 min |
| Typical time to a confirmed alarm, from the first faulty reading | 27 min | 27 min |
| Confirmed false alarms on normal running | 0.4 per day | 0.4 per day |
| Fault name shown one hour after the alarm (17 faults) | right 92.7%, wrong 0.8%, otherwise none | right 89.1%, wrong 1.2% |
| Fault type never seen in training | flagged "unfamiliar" in 76% of alarms (6% of known-fault alarms flagged by the model trained on all faults) | 76% (10%) |
| Right plant area in the top 3 suspects | 86% (the 3 sensors furthest from normal: 41%; chance 11%) | 86% (41%), 200 runs per fault |
<!-- numbers:end -->

Full tables, per-fault numbers, seed ranges and charts: [RESULTS.md](RESULTS.md). Times to an alarm are counted from the
first faulty reading, which comes 3 minutes after the fault starts. In the demo below the fault starts at 08:00, the first
faulty reading is at 08:03 and the alarm is confirmed at 08:09: 6 minutes by that count, 9 minutes after the fault starts.

![Demo: fault 4 replayed, alarm confirmed at 08:09 (fault start 08:00), reactor cooling suggested first](assets/demo.jpg)

## What it does

```
sensors (52, every 3 min)
   │
   ├─► detector ── learns normal running only ──► surprise score ──► alarm (3 in a row above the 1% level)
   │                                                                   │
   ├─► diagnosis ── which of 20 faults? (asked only after an alarm) ◄──┤
   │                                                                   │
   ├─► root cause ── which sensors moved most / first? ◄───────────────┤
   │                                                                   ▼
   └─► operator note ── written by code from the measured facts ──► demo page
```

1. **Detect.** Classical PCA and dynamic PCA (T² and SPE), a temporal convolution network that predicts the next
   reading, and an LSTM autoencoder. All learn from normal operation only; all get the same alarm rule.
2. **Diagnose.** A temporal convolution classifier names the most likely of the 20 faults from the last 90 minutes,
   or says "unfamiliar pattern" when the hour after the alarm looks unlike every known fault or the classifier is
   unsure; tested on faults left out of its training. It waits one hour after the alarm, because earlier names are
   often wrong (measured in RESULTS.md).
3. **Root cause.** Ranks sensors by their share of the surprise, or by which one left its normal band first, and
   reports the plant area to check. Which model supplies the surprise, and which ranking, is chosen on validation runs.
4. **Explain.** Code writes a short note from the measured facts: when, best matching fault or "no known fault", what
   the top three sensors do, and where to start. A language model was tried for the wording and removed: free to word the
   facts it could get them wrong, and with the facts locked it added nothing.
5. **Demo.** A Streamlit page replays a test run as if it were live. A missing or impossible reading is replaced by the
   sensor's last good value and shown as a sensor fault; a frozen measurement is reported as a possible instrument
   fault instead of being given a process-fault name; when one instrument alone disagrees with all the others, the note says it may
   be drifting; an alarm that goes quiet for an hour is cleared.

## Test setup

- **Split by simulation run**, never by row: runs 1-400 train, 401-450 validation, 451-500 test.
- **Alarm level set on normal validation runs** (1% false alarms), frozen before any test run is scored.
- **Every choice** (lags, window, smoothing, which model, which root-cause ranking) made on validation runs only.
- **Look-back capped** at one hour (20 samples) each for lags (or window) and smoothing, fixed before any result, so a better score
  cannot come from simply waiting longer. The cap held for every model but the LSTM autoencoder, which used a 30-sample
  window; the headline TCN uses 10, so its result is unaffected. The two together are stated in RESULTS.md. Delay and false alarms per day are reported next to every detection rate.
- **Three training seeds** for every deep model; the range is reported, not just the best.
- Faults 3, 9 and 15 are reported but kept out of the main average (detectors that only know normal running barely see them), and the
  false-alarm check for the "3 in a row" rule is reported next to them.
- Results documents are generated from the JSON reports (`src/plantguard/make_results.py`); a test checks them.

## Limits

- **Simulation only.** One simulated plant with 20 known fault types; real plants have sensor drift, long sensor outages,
  maintenance and faults nobody has labelled. Nothing here has been tried on a real plant.
- **Diagnosis needs labelled faults.** The classifier only knows the faults it was trained on, and on its own it
  calls many normal samples a fault, so it is used only after an alarm. For a fault type it never saw, the "unfamiliar
  pattern" warning does not always fire (RESULTS.md); those alarms get a wrong name.
- **A right name is sometimes held back.** When the pattern looks unfamiliar, no fault is named. Fault 4, the one the demo opens
  with, is the weakest: its right name is shown in fewer than half of the runs (RESULTS.md, section 2).
- **Root cause is a sanity score.** It is scored on 7 faults against the area named in the fault description, and
  fault 1 is missed. An outside check on faults 16-18, whose causes a later paper names, went well (RESULTS.md, section 3).
- **A drifting sensor can still get a process-fault name** (about 1 in 4 of its alarms). The note then usually also says which
  instrument to check, but it does not decide between the two (RESULTS.md, section 5).
- **Smoothing trades speed for fewer misses.** Averaging the last hour makes the alarm later for PCA and dynamic PCA, though not
  for the TCN. The TCN's lead also depends on it: without smoothing, dynamic PCA flags more (93.8% against 86.8%, RESULTS.md).
- **Operator notes carry facts, not judgement.** The facts match the sensors; nothing checks
  whether the first place to look is the wise one.

## Run the demo on your own computer

No data download and no GPU: `demo/bundle` (14 MB) holds the trained models and two test runs of every scenario, the first two and
not the best two. The models run on them live, and a test checks that the answers equal those of the full version.

```bash
pip install -r demo/requirements.txt          # Python 3.12
streamlit run demo/streamlit_app.py --server.address 127.0.0.1
```

Press "Replay from hour 7" and watch the alarm come up, or break a sensor and see what the note says.

## Run it

Needs Linux or WSL with Python 3.12; a GPU helps for the deep models but is not required.

```bash
pip install -r requirements.txt
PY=python bash setup/run_all.sh          # downloads 1.4 GB of public data, runs every stage and test
PYTHONPATH=. streamlit run src/plantguard/app.py
```

The download is checked against the published MD5 sums. The data files are read by a small streaming reader
(`src/plantguard/rdata.py`) that holds one column at a time, so the whole pipeline runs in 4 GB of RAM.

## Layout

| Path | What |
|---|---|
| `src/plantguard/data.py`, `rdata.py`, `tep.py` | download, low-memory reader, sensor and fault descriptions |
| `src/plantguard/baselines.py`, `deep.py`, `compare.py` | detectors and the fair comparison |
| `src/plantguard/diagnose.py`, `endtoend.py` | which fault, named at alarm time, and the never-seen-fault test |
| `src/plantguard/rootcause.py`, `note.py` | where to look, operator note |
| `src/plantguard/curves.py`, `make_results.py` | threshold-free comparison; results documents from the reports |
| `src/plantguard/instrument.py` | is it the plant, or one drifting instrument? |
| `src/plantguard/checks.py` | what the operator really sees, paired test on the weak faults, simple rule for the root cause |
| `src/plantguard/fresh.py` | second exam: unused runs, plant shutdowns, broken sensors |
| `src/plantguard/app.py`, `bundle.py`, `demo/` | live replay demo, and the small copy of the models and runs it can work from |
| `reports/` | every measured result (JSON) and charts |
| `tests/` | unit tests (no data needed) and data tests (skipped without the data) |

## Data and credits

Rieth, C. A., Amsel, B. D., Tran, R., Cook, M. B. (2017). *Additional Tennessee Eastman Process Simulation Data for
Anomaly Detection Evaluation.* Harvard Dataverse, doi:10.7910/DVN/6C3JR1. Public domain. The authors do not endorse
this project.

Plant, sensor and fault descriptions: Downs, J. J., Vogel, E. F. (1993). *A plant-wide industrial process control
problem.* Computers & Chemical Engineering 17(3), 245-255.

## License

MIT, see [LICENSE](LICENSE).
