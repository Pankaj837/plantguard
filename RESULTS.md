# PlantGuard - results

All numbers come from `reports/*.json` and were produced by the code in this repository on the held-out test runs
(simulation runs 451-500), which were not used for any choice. Data: Tennessee Eastman simulation (Rieth et al. 2017).

## 1. Detecting a fault

Every detector learns from normal running only. Its alarm level is set on separate normal validation runs so that
about 1% of normal samples raise an alarm; the false-alarm column checks that on the test runs.

| Detector | Smoothing (samples, chosen on validation) | Detection rate, 17 visible faults | Seed range | All 20 faults | False alarms (samples) | Confirmed false alarms per day | Typical delay |
|---|---|---|---|---|---|---|---|
| PCA | 20 | **85.8%** | one fit (no randomness) | 73.1% | 0.47% | 0.2 | 42 min |
| Dynamic PCA | 20 | **95.6%** | one fit (no randomness) | 81.5% | 0.93% | 0.4 | 46 min |
| TCN | 20 | **98.1%** | 97.9% - 98.2% | 83.6% | 0.73% | 0.4 | 21 min |
| LSTM autoencoder | 20 | **95.8%** | 95.6% - 96.1% | 81.5% | 0.36% | 0.2 | 39 min |
| Dynamic PCA + TCN | 10 | **97.9%** | 97.7% - 98.0% | 83.4% | 0.82% | 0.5 | 21 min |

- Chosen on validation runs: **TCN**.
- "Typical delay" = median over faults of the median time from fault start to the first 3 alarms in a row.
- Faults 3, 9 and 15 are reported but left out of the main average, as is common for this benchmark: they change the
  sensors so little that no method here separates them from normal noise (about 1% of their samples are flagged,
  the same as normal running). As a check, the "3 alarms in a row after hour 8" rule also fires in
  18 of 50 runs with no fault at all.
- Dynamic PCA uses 393 components over 20 lagged samples (chosen on validation); plain PCA keeps
  31 of 52 directions (90% of the variance).

### Detection against false alarms (threshold-free)

The table above uses one alarm level, fixed on validation runs. Here the level is moved over the test normal runs to
show the whole trade-off (a description only; nothing is chosen from it). The last column is the area under the curve
up to 5% false alarms, scaled so that 1.0 is perfect.

| Detector | 0.1% | 0.5% | 1% | 2% | 5% | Area up to 5% |
|---|---|---|---|---|---|---|
| PCA | 83.3% | 86.0% | 87.7% | 89.2% | 91.6% | 0.892 |
| Dynamic PCA | 94.4% | 95.2% | 95.7% | 96.2% | 96.8% | 0.961 |
| TCN | 98.1% | 98.2% | 98.2% | 98.3% | 98.4% | 0.983 |
| LSTM autoencoder | 94.1% | 96.1% | 96.7% | 97.2% | 97.6% | 0.971 |
| Dynamic PCA + TCN | 97.8% | 98.0% | 98.0% | 98.1% | 98.3% | 0.981 |

![Detection vs false alarms](reports/detection_vs_false_alarms.png)

### Per fault (test runs, share of faulty samples flagged)

| Fault | What changes | PCA | Dynamic PCA | TCN | LSTM autoencoder | Dynamic PCA + TCN |
|---|---|---|---|---|---|---|
| 1 | A/C feed ratio in stream 4 (B composition constant), step | 99% | 99% | 100% | 99% | 100% |
| 2 | B composition in stream 4 (A/C ratio constant), step | 98% | 98% | 99% | 98% | 99% |
| 3 | D feed temperature (stream 2), step (almost invisible) | 1% | 1% | 1% | 0% | 1% |
| 4 | Reactor cooling water inlet temperature, step | 100% | 100% | 100% | 100% | 100% |
| 5 | Condenser cooling water inlet temperature, step | 30% | 92% | 98% | 100% | 97% |
| 6 | A feed loss (stream 1), step | 100% | 100% | 100% | 100% | 100% |
| 7 | C header pressure loss, less A+C feed available (stream 4), step | 100% | 100% | 100% | 100% | 100% |
| 8 | A, B, C feed composition (stream 4), random variation | 97% | 97% | 98% | 97% | 98% |
| 9 | D feed temperature (stream 2), random variation (almost invisible) | 1% | 1% | 2% | 1% | 1% |
| 10 | C feed temperature (stream 4), random variation | 71% | 79% | 97% | 91% | 94% |
| 11 | Reactor cooling water inlet temperature, random variation | 97% | 99% | 99% | 96% | 99% |
| 12 | Condenser cooling water inlet temperature, random variation | 99% | 99% | 99% | 99% | 99% |
| 13 | Reaction kinetics, slow drift | 94% | 94% | 95% | 94% | 95% |
| 14 | Reactor cooling water valve, sticking | 100% | 100% | 100% | 100% | 100% |
| 15 | Condenser cooling water valve, sticking (almost invisible) | 1% | 1% | 2% | 1% | 2% |
| 16 | cause not published | 56% | 90% | 99% | 94% | 98% |
| 17 | cause not published | 96% | 96% | 96% | 96% | 96% |
| 18 | cause not published | 93% | 93% | 94% | 93% | 94% |
| 19 | cause not published | 46% | 98% | 99% | 83% | 99% |
| 20 | cause not published | 83% | 94% | 95% | 88% | 95% |

![Detection per fault](reports/detection_per_fault.png)

### Deep models alone (before smoothing)

| Model | Window chosen on validation | Detection rate, 17 faults (3 seeds) | False alarms |
|---|---|---|---|
| TCN (predicts the next sample) | 10 samples | 86.8% (85.9% - 88.6%) | 1.00% |
| LSTM autoencoder | 30 samples | 84.3% (84.2% - 84.5%) | 0.83% |

## 2. Which fault is it?

A temporal convolution classifier reads the last 30 samples (90 minutes) and names one of 21 classes
(normal or fault 1-20). Trained on faulty training runs 1-400, early stopping on runs 401-450, tested on 451-500.

| Measure (test runs) | Value |
|---|---|
| Faulty samples named correctly, 17 visible faults | **97.9%** |
| Faulty samples named correctly, all 20 faults | 95.4% |
| Whole runs named correctly by majority vote, 17 faults | 99.9% |
| Normal samples called normal | 76.9% |

The last line is the weak spot: on its own the classifier calls about 23% of normal samples a fault. That is why
PlantGuard only asks it "which fault?" after the detector has raised an alarm.

![Confusion matrix](reports/diagnosis_confusion.png)

### At the moment of the alarm

The numbers above score every faulty sample. What the operator actually sees is the name given after the detector's
alarm is confirmed. Test runs with an alarm, 17 visible faults:

| Name given | Correct |
|---|---|
| At the alarm (one window) | 78.8% |
| 15 minutes after the alarm (5 windows, majority) | 81.4% |
| 1 hour after the alarm (20 windows, majority) | **98.1%** |

### Faults it was never trained on

A real plant will meet faults nobody labelled. If the classifier's average probability for the fault it names, over
the hour after the alarm, is below 0.65, PlantGuard says "unfamiliar pattern" instead of naming one
(cut-off chosen on validation runs 401-450 so that 10% of known-fault alarms there get the warning). With the main classifier, 9.9%
of known-fault test alarms got the warning, and the rest were named correctly 99.6% of the time.

To test it, the 17 visible faults were split into 4 groups and a classifier was trained without each group (same
settings, cut-off chosen again on validation runs). On the test runs:

| Left out | Alarms on left-out faults that got the warning | Known-fault alarms that got the warning |
|---|---|---|
| faults 1, 5, 10, 16, 20 | 28.8% | 9.8% |
| faults 2, 6, 11, 17 | 30.5% | 9.4% |
| faults 4, 7, 12, 18 | 63.0% | 8.9% |
| faults 8, 13, 14, 19 | 62.0% | 8.9% |
| **All groups** | **45.1%** | 9.3% |

So in 54.9% of alarms on a never-seen fault, PlantGuard still names a known fault without warning.
The detector itself does not need labels, so it still raises the alarm for these faults.

## 3. Where to look first (root cause)

The alarm comes from the detector above. To rank suspect sensors, PlantGuard can use the per-sensor surprise of the
TCN or of dynamic PCA, and either take the sensors that deviate most ("largest") or the ones that left their normal
band first ("first to move"). The pair was chosen on validation runs: **dynamic PCA, largest deviation**.

For the 7 faults whose description names one plant area, a run counts as a hit when one of the top 3 suspect
sensors is in that area. Chance (3 random sensors) is shown for comparison. Test runs:

| Fault | Area | Chance | TCN, largest | TCN, first to move | Dynamic PCA, largest | Dynamic PCA, first to move |
|---|---|---|---|---|---|---|
| 1 A/C feed ratio in stream 4 (B composition constant) | feed A+C | 11% | 0% | 0% | 0% | 0% |
| 4 Reactor cooling water inlet temperature | reactor cooling | 11% | 100% | 100% | 100% | 100% |
| 5 Condenser cooling water inlet temperature | condenser cooling | 11% | 100% | 100% | 100% | 80% |
| 6 A feed loss (stream 1) | feed A | 11% | 100% | 100% | 100% | 100% |
| 7 C header pressure loss, less A+C feed available (stream 4) | feed A+C | 11% | 0% | 0% | 100% | 100% |
| 11 Reactor cooling water inlet temperature | reactor cooling | 11% | 100% | 100% | 100% | 98% |
| 14 Reactor cooling water valve | reactor cooling | 11% | 100% | 100% | 100% | 100% |
| **Mean (test)** | | 11% | 71% | 71% | 86% | 83% |
| Mean (validation, used for the choice) | | | 71% | 71% | 86% | 81% |

The "expected area" comes from the fault's own description (Downs and Vogel 1993), not from labelled data, so this is a
sanity score, not a full root-cause benchmark. The remaining 13 faults have no single expected area and are not scored.
With only 7 faults and 50 runs each, differences of a few points between the columns are not meaningful.
Fault 1 is a miss for every method: none puts a feed A+C sensor in its top 3, so for this fault the note points the
operator to the wrong area.

## 4. Operator note

For 60 alarms (3 test runs of each fault), the code collected the facts from the hour after the alarm and the local model
`qwen3:4b-instruct-2507-q4_K_M` (Ollama, free) wrote the note. Each note was checked: every number must be in the facts and
no other sensor may be named.

| Outcome | Notes |
|---|---|
| Model note passed the check and was used | 55 |
| Model note failed the check, template used instead | 5 |
| Runs without an alarm (no note) | 0 |
| Problems in the notes finally shown | **0** |

## 5. Published results, for context only

These numbers are copied from the papers (open arXiv or open-access versions), not reproduced here. The setups differ,
so they are **not** a fair league table: most use the older single-run TEP set (one test run per fault, which includes
fault 21), and their false-alarm levels differ from the 1% used above.

| Paper | Data | Method | Reported | Setup |
|---|---|---|---|---|
| Ren et al., J. Industrial Information Integration 40:100622 (2024), arXiv 2112.04193 | single-run TEP set | kernel PCA / deep autoencoder / their DAE-PCA | average detection 92.63% / 93.23% / 93.83% | 18 faults (1-21 without 3, 9, 15); measured false alarms about 1.4-4% |
| Hartung et al., Chemie Ingenieur Technik 95(7):1077 (2023), doi:10.1002/cite.202200238 | same data as here (Rieth et al.) | TCN autoencoder / LSTM autoencoder | F1 0.963 / 0.951 | F1 score with a threshold tuned for best F1, a different metric from detection rate |

For a closer comparison with the first row, our detectors at 2% and 5% false alarms (from the curve in section 1):
- PCA: 89.2% at 2%, 91.6% at 5% (17 faults)
- Dynamic PCA: 96.2% at 2%, 96.8% at 5% (17 faults)
- TCN: 98.3% at 2%, 98.4% at 5% (17 faults)
- LSTM autoencoder: 97.2% at 2%, 97.6% at 5% (17 faults)
- Dynamic PCA + TCN: 98.1% at 2%, 98.3% at 5% (17 faults)
