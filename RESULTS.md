# PlantGuard - results

All numbers come from `reports/*.json` and were produced by the code in this repository on the held-out test runs
(simulation runs 451-500), which were not used for any choice. Data: Tennessee Eastman simulation (Rieth et al. 2017).

**Correction (20 December 2026).** A review of the first version found mistakes that are fixed here. Delays were counted
to the first of the 3 alarms in a row instead of the third, so they read 6 minutes too short. The demo page named a
fault from a different starting point than the one measured, and much too early. One missing reading could silence the
detector for the rest of a run. The operator note could call a sensor "higher" or "lower" when it was at its normal level.
Detection rates did not change.

## 1. Detecting a fault

Every detector learns from normal running only. Its alarm level is set on separate normal validation runs so that
about 1% of normal samples raise an alarm; the false-alarm column checks that on the test runs.

| Detector | Smoothing (samples, chosen on validation) | Detection rate, 17 visible faults | Seed range | All 20 faults | False alarms (samples) | Confirmed false alarms per day | Typical delay |
|---|---|---|---|---|---|---|---|
| PCA | 20 | **85.8%** | one fit (no randomness) | 73.1% | 0.47% | 0.2 | 48 min |
| Dynamic PCA | 20 | **95.6%** | one fit (no randomness) | 81.5% | 0.93% | 0.4 | 52 min |
| TCN | 20 | **98.1%** | 97.9% - 98.2% | 83.6% | 0.73% | 0.4 | 27 min |
| LSTM autoencoder | 20 | **95.8%** | 95.6% - 96.1% | 81.5% | 0.36% | 0.2 | 45 min |
| Dynamic PCA + TCN | 10 | **97.9%** | 97.7% - 98.0% | 83.4% | 0.82% | 0.5 | 27 min |

- Chosen on validation runs: **TCN**.
- "Typical delay" = median over faults of the median time from the first faulty reading to the confirmed alarm (3rd in a row).
  The first faulty reading comes 3 minutes after the fault starts, so the time since the fault started is 3 minutes more.
- Lags (or window) and smoothing were each capped at one hour (20 samples), except the LSTM autoencoder's window: it was offered
  10 or 30 samples and chose 30 on validation. The TCN chose 10, within the cap, so the chosen
  TCN is unaffected. Together, a score depends on the last
  30 samples (1.5 hours) for the chosen detector, and at most 49 (2.5 hours) for any of them.
- Faults 3, 9 and 15 are reported but left out of the main average, as is common for this benchmark: they change the
  sensors so little that only 0.3% to 2.5% of their samples are flagged (see below).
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
| 16 | Steam supply of the stripper heat exchanger, random variation | 56% | 90% | 99% | 94% | 98% |
| 17 | Heat transfer in the reactor, random variation | 96% | 96% | 96% | 96% | 96% |
| 18 | Heat transfer in the condenser, random variation | 93% | 93% | 94% | 93% | 94% |
| 19 | cause not given | 46% | 98% | 99% | 83% | 99% |
| 20 | cause not given | 83% | 94% | 95% | 88% | 95% |

![Detection per fault](reports/detection_per_fault.png)

### The three almost invisible faults

Runs (of 50) with a confirmed alarm after hour 8, next to the same rule on runs with no fault at all. In this data set run N of
every fault repeats the random noise of normal run N, so the runs are compared in pairs: "+" counts runs that alarm only
with the fault, "-" runs that alarm only without it. p is the chance of a difference this large if the fault changed nothing
(exact one-sided sign test on those pairs; an earlier version wrongly treated the two groups as independent).

| Detector, seed | No fault | Fault 3 | Fault 9 | Fault 15 |
|---|---|---|---|---|
| PCA | 16 | 16 (+0 -0, p = 1.000) | 17 (+1 -0, p = 0.500) | 26 (+10 -0, p < 0.001) |
| Dynamic PCA | 24 | 26 (+2 -0, p = 0.250) | 26 (+2 -0, p = 0.250) | 33 (+10 -1, p = 0.006) |
| TCN, seed 0 | 18 | 24 (+6 -0, p = 0.016) | 33 (+15 -0, p < 0.001) | 32 (+14 -0, p < 0.001) |
| TCN, seed 1 | 21 | 27 (+6 -0, p = 0.016) | 37 (+16 -0, p < 0.001) | 39 (+18 -0, p < 0.001) |
| TCN, seed 2 | 23 | 28 (+6 -1, p = 0.062) | 41 (+18 -0, p < 0.001) | 38 (+15 -0, p < 0.001) |
| LSTM autoencoder, seed 0 | 10 | 14 (+4 -0, p = 0.062) | 12 (+2 -0, p = 0.250) | 20 (+10 -0, p < 0.001) |
| LSTM autoencoder, seed 1 | 7 | 8 (+1 -0, p = 0.500) | 10 (+3 -0, p = 0.125) | 16 (+10 -1, p = 0.006) |
| LSTM autoencoder, seed 2 | 13 | 14 (+2 -1, p = 0.500) | 18 (+5 -0, p = 0.031) | 20 (+9 -2, p = 0.033) |
| Dynamic PCA + TCN, seed 0 | 22 | 24 (+3 -1, p = 0.312) | 28 (+6 -0, p = 0.016) | 33 (+11 -0, p < 0.001) |
| Dynamic PCA + TCN, seed 1 | 24 | 28 (+4 -0, p = 0.062) | 32 (+9 -1, p = 0.011) | 35 (+11 -0, p < 0.001) |
| Dynamic PCA + TCN, seed 2 | 27 | 28 (+2 -1, p = 0.500) | 33 (+6 -0, p = 0.016) | 35 (+8 -0, p = 0.004) |

"Almost invisible" is true for detectors that only know normal running. The fault classifier of section 2, which has seen labelled
examples, names 96%, 85% and 59% of the samples of faults 3, 9 and 15 correctly. The price: these three make up
82% of the normal samples it wrongly calls a fault.

So the TCN does react to all three: clearly to faults 9 and 15, only slightly to fault 3. But the same rule also raises an alarm in
18 to 23 of 50 runs with no fault at all, so for an operator this is not useful detection.

### Without smoothing

| Model | Window or lags chosen on validation | Detection rate, 17 faults (seed range) | False alarms | Typical delay |
|---|---|---|---|---|
| PCA | none | 76.2% | 0.87% | 36 min |
| Dynamic PCA | 20 lags | 93.8% | 0.93% | 33 min |
| TCN (predicts the next sample) | 10 samples | 86.8% (85.9% - 88.6%) | 1.00% | 32 min |
| LSTM autoencoder | 30 samples | 84.3% (84.2% - 84.5%) | 0.83% | 40 min |

Smoothing makes the difference between the two best detectors. Without it dynamic PCA flags more faulty samples than the TCN
(93.8% against 86.8%) and the delays are close (33 min against 32 min).
With it the TCN gains far more and does not get slower, while dynamic PCA does. Smoothing was chosen on validation runs by
detection rate alone, not by delay.

## 2. Which fault is it?

A temporal convolution classifier reads the last 30 samples (90 minutes) and names one of 21 classes
(normal or fault 1-20). Trained on faulty training runs 1-400, early stopping on runs 401-450, tested on 451-500.
Faults in the training file start after only one hour, so each run is given real normal readings as history instead of
a flat padding, and a quarter of the training windows come from the first 2 hours of a fault (both chosen on
validation runs; that comparison was not saved, so it is not shown here).

| Measure (test runs) | Value |
|---|---|
| Faulty samples named correctly, 17 visible faults | **98.0%** |
| Faulty samples named correctly, all 20 faults | 95.3% |
| Whole runs named correctly by majority vote, 17 faults | 100.0% |
| Normal samples called normal | 76.3% |

The last line is the weak spot: on its own the classifier calls about 24% of normal samples a fault. That is why
PlantGuard only asks it "which fault?" after the detector has raised an alarm.

![Confusion matrix](reports/diagnosis_confusion.png)

### After the alarm: how long to wait before naming the fault

The numbers above score every faulty sample. What the operator sees is the name given after the detector's alarm is
confirmed (majority of the windows so far). "Wrong, no warning" uses the warning described in the next part, and in every
row it is the warning from the full hour after the alarm, also for the names given earlier. So the first three rows of that column
count on a warning that does not exist yet at that time; a warning from fewer windows was not measured.

| Time since the alarm | Correct, validation | Correct, test | Wrong, no warning after 1 hour (test) |
|---|---|---|---|
| At the alarm (1 window) | 82.4% | 82.2% | 13.5% |
| 15 minutes (5 windows) | 86.9% | 86.6% | 9.5% |
| 30 minutes (10 windows) | 91.4% | 92.9% | 3.4% |
| **1 hour (20 windows), used** | 97.6% | 98.4% | 0.8% |

A correct name is not always shown: it is held back when the pattern looks unfamiliar or a sensor looks frozen. What the operator
really reads one hour after the alarm (mean of the 17 faults):

| | Right name | Wrong name | No name, with the reason |
|---|---|---|---|
| First test (50 runs per fault) | **92.7%** | 0.8% | 6.5% |
| Second test (400 runs per fault) | **89.1%** | 1.2% | 9.7% |

Right name shown least often in the second test: fault 4 38% (wrong name 15%), fault 1 74% (wrong name 4%), fault 12 85% (wrong name 0%).

Early names are often wrong, so the demo page and the operator note wait one hour before they name a fault; until then
they only show the suspect sensors. After one hour the weakest fault is fault 4 (82% correct).

### Faults it was never trained on

A real plant will meet faults nobody labelled. PlantGuard says "unfamiliar pattern" instead of naming a fault when
either of two checks looks strange: the hour after the alarm is far from the alarms of known faults in the training runs
(sensor means and spreads, whitened, mean distance to the 5 nearest), or the classifier is unsure of its name. Both
cut-offs are equally strict, chosen on validation runs 401-450 so that together they warn on 10% of known-fault alarms
there. On the test runs, 6.5% of known-fault alarms got the
warning, and the rest were named correctly 99.1% of the time.

That average hides a concentration. Share of alarms with the warning: fault 4 40%, fault 1 22%, fault 12 8%, fault 8 8%, fault 19 6%, fault 16 6%;
at most 5% for every other fault.

To test it, the 17 visible faults were split into 4 groups and a classifier was trained without each group (same
settings, known alarms and cut-offs chosen again without that group). Each check alone is shown for comparison; the
first version used only the classifier's confidence. On the test runs:

| Left out | Never-seen alarms warned (both checks) | Distance alone | Classifier alone (first version) | Known alarms warned (both checks) |
|---|---|---|---|---|
| faults 1, 5, 10, 16, 20 | 49.6% | 52.8% | 35.2% | 8.0% |
| faults 2, 6, 11, 17 | 92.5% | 86.5% | 64.5% | 7.7% |
| faults 4, 7, 12, 18 | 80.5% | 83.5% | 71.0% | 7.7% |
| faults 8, 13, 14, 19 | 87.5% | 75.0% | 72.5% | 6.5% |
| **All groups** | **75.9%** | 73.2% | 59.3% | 7.5% |
| All groups, validation (used for the choice) | 76.8% | 73.9% | 61.8% | 9.9% |

So in 24.1% of alarms on a never-seen fault, PlantGuard still names a known fault without warning
(classifier alone: 40.7%). Using both was chosen on validation runs only, but after the distance check alone had
been scored once on the test runs.
The detector itself does not need labels, so it still raises the alarm for these faults.

## 3. Where to look first (root cause)

The alarm comes from the detector above. To rank suspect sensors, PlantGuard can use the per-sensor surprise of the
TCN or of dynamic PCA, and either take the sensors that deviate most ("largest") or the ones that left their normal
band first ("first to move", looking back at most 2 hours from the alarm). The pair was chosen on validation runs: **dynamic PCA, largest deviation**.

For the 7 faults whose description names one plant area, a run counts as a hit when one of the top 3 suspect
sensors is in that area. Chance (3 random sensors) is shown for comparison. Test runs:

| Fault | Area | Chance | TCN, largest | TCN, first to move | Dynamic PCA, largest | Dynamic PCA, first to move |
|---|---|---|---|---|---|---|
| 1 A/C feed ratio in stream 4 (B composition constant) | feed A+C | 11% | 0% | 0% | 0% | 6% |
| 4 Reactor cooling water inlet temperature | reactor cooling | 11% | 100% | 100% | 100% | 92% |
| 5 Condenser cooling water inlet temperature | condenser cooling | 11% | 100% | 100% | 100% | 64% |
| 6 A feed loss (stream 1) | feed A | 11% | 100% | 100% | 100% | 88% |
| 7 C header pressure loss, less A+C feed available (stream 4) | feed A+C | 11% | 0% | 0% | 100% | 92% |
| 11 Reactor cooling water inlet temperature | reactor cooling | 11% | 100% | 100% | 100% | 86% |
| 14 Reactor cooling water valve | reactor cooling | 11% | 100% | 100% | 100% | 90% |
| **Mean (test)** | | 11% | 71% | 71% | 86% | 74% |
| Mean (validation, used for the choice) | | | 71% | 71% | 86% | 68% |

The "expected area" comes from the fault's own description (Downs and Vogel 1993), not from labelled data, so this is a
sanity score, not a full root-cause benchmark. The remaining 13 faults have no single expected area and are not scored.
With only 7 faults and 50 runs each, differences of a few points between the columns are not meaningful.
A much simpler rule, the 3 sensors whose hourly mean is furthest from normal, scores 41% on the same runs.
Fault 1 is a miss for the chosen method, and no method puts a feed A+C sensor in its top 3 in more than 6% of the runs, so for
this fault the note points the operator to the wrong area.

**An outside check.** The original paper calls faults 16-18 unknown, so they were not scored above. A later paper names them
([Bathelt, Ricker and Jelali 2015](https://skoge.folk.ntnu.no/prost/proceedings/adchem2015/media/papers/0010.pdf), Table 2): the stripper's steam supply, and heat transfer in the reactor and in the condenser. It
was read only after all the results were made. In 9 of the 9 operator notes for these faults (3 test runs each), the first
suspect was already in that area: the stripper, the reactor cooling and the condenser cooling.

## 4. Operator note

Code writes the note from the hour after the alarm; nothing in it is generated freely. For 60 alarms (3 test runs of
each fault; 0 runs had no alarm) the notes name 180 suspect sensors: 90 were clearly higher or lower than normal, 15 swung
more than normal, and 75 sat near their usual level but stopped moving with the other sensors as usual. The first version
called every one of them higher or lower. Three of the notes:

- True fault 4, run 451: *Alarm at 08:09. Best match, not a certainty: reactor cooling water inlet temperature (85% of the windows in that hour agree). Check first, from the first hour after the alarm: Reactor cooling water flow valve was higher than normal (45.02 vs 41.1 %); Reactor temperature was near its usual level (120.16 deg C) but did not move with the other sensors as usual; Reactor cooling water outlet temperature was near its usual level (94.6 deg C) but did not move with the other sensors as usual. Start with the reactor cooling area.*
- True fault 14, run 451: *Alarm at 08:12. Best match, not a certainty: reactor cooling water valve (100% of the windows in that hour agree). Check first, from the first hour after the alarm: Reactor cooling water outlet temperature swung more than normal around its usual level (94.6 deg C); Reactor cooling water flow valve swung more than normal around its usual level (41.1 %); Condenser cooling water outlet temperature was near its usual level (77.26 deg C) but did not move with the other sensors as usual. Start with the reactor cooling area.*
- True fault 17, run 451: *Alarm at 10:54. Best match, not a certainty: heat transfer in the reactor (100% of the windows in that hour agree). Check first, from the first hour after the alarm: Reactor cooling water outlet temperature was lower than normal (93.2 vs 94.6 deg C); D feed flow valve (stream 2) was near its usual level (63.05 %) but did not move with the other sensors as usual; D feed (stream 2) was near its usual level (3663.76 kg/h) but did not move with the other sensors as usual. Start with the reactor cooling area.*

The first version let a small local language model word the note. The review found that its check let wrong statements
through. With the facts locked in code the model could only repeat one fixed sentence, so it was removed.

## 5. Second exam: runs nobody had looked at, and broken sensors

Testing-file runs 1-400 had never been used for anything: eight times as many runs as the first test. Models, alarm level,
smoothing and cut-offs stayed exactly as they were. All faults share the same 400 noise patterns (see section 1), so this is
400 independent runs seen under each fault, not thousands of unrelated ones.

| Detector | Detection rate, 17 visible faults | The same, without shutdown hours | False alarms (samples) | Confirmed false alarms per day |
|---|---|---|---|---|
| TCN | 98.1% | 97.6% | 0.92% | 0.4 |
| PCA | 85.9% | 85.3% | 0.82% | 0.3 |
| Dynamic PCA | 95.7% | 94.9% | 1.09% | 0.4 |

- **Naming one hour after the alarm:** 96.9% of 6,800 alarms. Weakest: fault 1 87%, fault 4 76%.
- **"Unfamiliar" warning:** given on 76% of alarms from faults left out of training and 10% of known-fault alarms.
- **Right plant area in the top 3 suspects:** 86% (chance 11%; 200 runs per fault).

**Shutdown hours.** In some faulty runs the simulated plant trips, and the file repeats its last values until the end
(runs out of 400: fault 6 400, fault 12 84, fault 13 32, fault 18 390). Those hours are easy to flag, so the third column leaves them out. The
single-seed TCN drops from 98.2% to 97.6%, mostly because of fault 18 (85% without them).

**Broken sensors.** Normal runs in which one sensor (each of the 52 in turn) freezes, or drifts by 0.5 normal standard deviations per
hour, watched for 40 hours:

| One sensor is | Runs with an alarm | Alarms given a process-fault name, first version | Now | Broken sensor among the top 3 suspects |
|---|---|---|---|---|
| nothing broken | 69 of 156 | 6 | 6 | 0 |
| frozen | 119 of 156 | 22 | 8 | 61 |
| drifting | 156 of 156 | 36 | 36 | 84 |

The first version sometimes gave a dead instrument the name of a process fault. Now a measurement that shows exactly the same
value for twice as long as it ever did in normal validation runs is reported as a possible instrument fault, and no process fault is
named. It caught 100% of frozen measurements within an hour, spoke up in 1 of 18,800 hourly checks of normal runs, and hid the
name of 0% of real fault alarms. Frozen valve signals are not checked, because a valve can rest at its limit.

A slowly **drifting** sensor always raises an alarm in the end, and 23% of those alarms still get the name of a process fault.
So a second check was added (`instrument.py`): if the hour after the alarm is abnormal, but looks normal again once one measurement
is left out, the note says that this instrument may be drifting. It was developed on validation runs and then scored on normal runs 209-372,
every measurement drifting up or down:

| Drift, normal standard deviations per hour | Runs with an alarm | Right instrument named | Wrong instrument named |
|---|---|---|---|
| 0.25 | 164 of 164 | 145 (88%) | 1 |
| 0.5 | 164 of 164 | 150 (91%) | 0 |
| 1.0 | 164 of 164 | 158 (96%) | 0 |

The warning is added to the note and never hides the fault's name, because a real fault can also show in one sensor only: it
appears on 3% of real fault alarms (fault 10 18%, fault 11 6%, fault 14 5%, fault 16 8%, fault 19 10%; under 5% for the others). Drifting valve signals are not covered.

## 6. Published results, for context only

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
