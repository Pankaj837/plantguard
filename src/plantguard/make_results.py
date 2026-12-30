"""Builds RESULTS.md, the numbers block in README.md and the charts, only from the JSON files in reports/.
Nothing here is typed by hand, so the documents cannot drift from the measured results.

Run:  python -m src.plantguard.make_results
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from src.plantguard.evaluate import REPORTS, ROOT, load  # noqa: E402
from src.plantguard.tep import FAULTS, HARD_FAULTS, LATER_AREA  # noqa: E402


def pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def mins(x):
    return "-" if x is None else f"{x:.0f} min"


def headline():
    c = load("compare")
    rows = []
    for name, d in c["detectors"].items():
        t0 = d["test_by_seed"][0]
        m = d["mean_detection_rate_17_faults"]
        seeds = len(d["test_by_seed"])
        rng = f"{pct(m['min'])} - {pct(m['max'])}" if seeds > 1 else "one fit (no randomness)"
        fars = [t["summary"]["false_alarm_rate"] for t in d["test_by_seed"]]
        delays = [t["summary"]["median_of_median_delays_min"] for t in d["test_by_seed"]]
        per_day = [t["normal"]["confirmed_false_alarms_per_day"] for t in d["test_by_seed"]]
        rows.append({"name": name, "k": d["smoothing_chosen_on_validation"], "mean": m["mean"], "range": rng,
                     "far": float(np.mean(fars)), "per_day": float(np.mean(per_day)), "delay": float(np.median(delays)), "all20": float(np.mean(
                         [t["summary"]["mean_detection_rate_all_20"] for t in d["test_by_seed"]])),
                     "per_fault": {f: float(np.mean([t["faults"][f]["detection_rate"] for t in d["test_by_seed"]]))
                                   for f in t0["faults"]}})
    return c, rows


def detection_table(rows):
    lines = ["| Detector | Smoothing (samples, chosen on validation) | Detection rate, 17 visible faults | Seed range | "
             "All 20 faults | False alarms (samples) | Confirmed false alarms per day | Typical delay |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['k']} | **{pct(r['mean'])}** | {r['range']} | {pct(r['all20'])} | "
                     f"{pct(r['far'], 2)} | {r['per_day']:.1f} | {mins(r['delay'])} |")
    return "\n".join(lines)


def per_fault_table(rows):
    head = "| Fault | What changes | " + " | ".join(r["name"] for r in rows) + " |"
    lines = [head, "|---|---|" + "---|" * len(rows)]
    for f in FAULTS:
        mark = " (almost invisible)" if f in HARD_FAULTS else ""
        what = "cause not given" if FAULTS[f][0] == "Unknown" else f"{FAULTS[f][0]}, {FAULTS[f][1]}"
        lines.append(f"| {f} | {what}{mark} | " +
                     " | ".join(pct(r["per_fault"][str(f)], 0) for r in rows) + " |")
    return "\n".join(lines)


def chart(rows):
    fig, ax = plt.subplots(figsize=(12, 4.2))
    width = 0.8 / len(rows)
    x = np.arange(1, 21)
    for i, r in enumerate(rows):
        ax.bar(x + (i - (len(rows) - 1) / 2) * width, [r["per_fault"][str(f)] for f in x], width, label=r["name"])
    ax.set_xticks(x)
    ax.set_xlabel("fault number (3, 9 and 15 are almost invisible in this data)")
    ax.set_ylabel("share of faulty samples flagged")
    ax.set_ylim(0, 1.02)
    ax.legend(ncol=len(rows), fontsize=8, loc="lower left")
    ax.set_title("Detection rate per fault on held-out test runs (about 1% false alarms for every detector)")
    fig.tight_layout()
    fig.savefig(REPORTS / "detection_per_fault.png", dpi=130)
    plt.close(fig)


def diagnosis_chart(d):
    conf = np.array(d["confusion_matrix_rows_true_cols_predicted"], float)
    conf = conf / conf.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(conf, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(21))
    ax.set_yticks(range(21))
    ax.set_xlabel("predicted (0 = normal)")
    ax.set_ylabel("true (0 = normal)")
    ax.set_title("Which fault? Share of samples, test runs")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(REPORTS / "diagnosis_confusion.png", dpi=130)
    plt.close(fig)


def hard_faults_table(paired):
    """Faults 3, 9, 15: runs with a confirmed alarm next to the normal run with the same number (all seeds)."""
    lines = ["| Detector, seed | No fault | Fault 3 | Fault 9 | Fault 15 |", "|---|---|---|---|---|"]
    for name, seeds in paired.items():
        for seed, row in enumerate(seeds):
            cells = []
            for f in sorted(HARD_FAULTS):              # a set: its own order is 9, 3, 15
                r = row[str(f)]
                p = pair_test(r)
                cells.append(f"{r['with']} (+{r['only_with']} -{r['only_without']}, p {'< 0.001' if p < 0.001 else f'= {p:.3f}'})")
            lines.append(f"| {name}{f', seed {seed}' if len(seeds) > 1 else ''} | {row['3']['without']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def raw_delay(model):
    """Typical delay of a deep model without smoothing: median over its seeds."""
    return float(np.median([s["summary"]["median_of_median_delays_min"] for s in model["per_seed"]]))


def raw_classical(b):
    lines = []
    for key, name, setting in (("pca", "PCA", "none"), ("dpca", "Dynamic PCA", None)):
        s, lags = b[key]["summary"], b[key].get("lags_chosen_on_validation")
        lines.append(f"| {name} | {setting or max(lags, key=lags.get) + ' lags'} | {pct(s['mean_detection_rate_17_faults'])} | "
                     f"{pct(s['false_alarm_rate'], 2)} | {mins(s['median_of_median_delays_min'])} |")
    return "\n".join(lines)


def pair_test(r):
    """Exact one-sided sign test (McNemar) on the pairs where only one of the two runs raised an alarm."""
    n = r["only_with"] + r["only_without"]
    return float(binomtest(r["only_with"], n, alternative="greater").pvalue) if n else 1.0


def waiting_table(e2e):
    words = {"at_alarm": "At the alarm (1 window)", "after_15_min": "15 minutes (5 windows)",
             "after_30_min": "30 minutes (10 windows)", "after_1_hour": "**1 hour (20 windows), used**"}
    return "\n".join(f"| {words[k]} | {pct(e2e['named_correctly_validation'][k]['mean_17_faults'])} | {pct(v['mean_17_faults'])} | "
                     f"{pct(v['wrong_without_warning'])} |" for k, v in e2e["named_correctly"].items())


def build():
    """(RESULTS.md text, README numbers block), from reports/*.json only."""
    c, rows = headline()
    b, deep, dia, rc, notes = load("baselines"), load("deep"), load("diagnosis"), load("rootcause"), load("notes")
    e2e, cur, chk = load("endtoend"), load("curves"), load("checks")
    seen, simple = chk["shown"], chk["simple_rule"]
    nc, warn, uns_all = e2e["named_correctly"], e2e["warning"], e2e["unseen_faults"]
    uns, old, uns_v = uns_all["both"], uns_all["classifier confidence"], uns_all["validation"]
    best = next(r for r in rows if r["name"] == c["best_on_validation"])
    none = [r["3"]["without"] for r in chk["paired"]["TCN"]]
    tcn_none = f"{min(none)} to {max(none)}"
    dpca = next(r for r in rows if r["name"] == "Dynamic PCA")
    hidden = sorted(seen["second"]["per_fault"].items(), key=lambda kv: kv[1]["right_name"])[:3]
    longest = max(d["memory_samples"] for d in c["detectors"].values())
    hard = [t["faults"][str(f)]["detection_rate"] for d in c["detectors"].values() for t in d["test_by_seed"] for f in HARD_FAULTS]
    warned = sorted(((v, int(f)) for f, v in warn["warned_per_fault"].items()), reverse=True)
    often = [(f, v) for v, f in warned if v > 0.05]
    worst_name = min(nc["after_1_hour"]["per_fault"].items(), key=lambda fv: fv[1])
    ch = rc["chosen_on_validation"]
    rc_t, rc_v = rc["test"], rc["validation"]
    rc_best = rc_t[ch["ranker"]]
    rc_headline = rc_best[f"mean_hit_rate_{ch['method']}"]
    method_words = {"largest": "largest deviation", "first_moved": "first to move"}
    moves = {k: notes["suspects_by_behaviour"].get(k, 0) for k in ("higher", "lower", "swinging", "out of step")}
    samples = [next(n for n in notes["notes"] if n["fault"] == f) for f in (4, 14, 17)]

    normal_row = dia["confusion_matrix_rows_true_cols_predicted"][0]
    hard_share = sum(normal_row[f] for f in HARD_FAULTS) / sum(normal_row[1:])
    fault1_best = max(t["faults"]["1"][f"hit_rate_{m}"] for t in rc_t.values() for m in ("largest", "first_moved"))
    later = [n for n in notes["notes"] if n["fault"] in LATER_AREA]
    later_hits = sum(n["facts"]["suspects"][0]["area"] == LATER_AREA[n["fault"]] for n in later)

    results = f"""# PlantGuard - results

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

{detection_table(rows)}

- Chosen on validation runs: **{c['best_on_validation']}**.
- "Typical delay" = median over faults of the median time from the first faulty reading to the confirmed alarm (3rd in a row).
  The first faulty reading comes 3 minutes after the fault starts, so the time since the fault started is 3 minutes more.
- Lags (or window) and smoothing were each capped at one hour (20 samples), except the LSTM autoencoder's window: it was offered
  {' or '.join(sorted({k.rsplit('_w', 1)[1] for k in deep['validation'] if k.startswith('lstm_ae_w')}, key=int))} samples and chose {deep['test']['lstm_ae']['window_chosen_on_validation']} on validation. The TCN chose {deep['test']['tcn']['window_chosen_on_validation']}, within the cap, so the chosen
  {best['name']} is unaffected. Together, a score depends on the last
  {c['detectors'][best['name']]['memory_samples']} samples ({3 * c['detectors'][best['name']]['memory_samples'] / 60:.1f} hours) for the chosen detector, and at most {longest} ({3 * longest / 60:.1f} hours) for any of them.
- Faults 3, 9 and 15 are reported but left out of the main average, as is common for this benchmark: they change the
  sensors so little that only {pct(min(hard))} to {pct(max(hard))} of their samples are flagged (see below).
- Dynamic PCA uses {b['dpca']['components']} components over {[int(k) for k, v in b['dpca']['lags_chosen_on_validation'].items() if v == max(b['dpca']['lags_chosen_on_validation'].values())][0]} lagged samples (chosen on validation); plain PCA keeps
  {b['pca']['components']} of 52 directions (90% of the variance).

### Detection against false alarms (threshold-free)

The table above uses one alarm level, fixed on validation runs. Here the level is moved over the test normal runs to
show the whole trade-off (a description only; nothing is chosen from it). The last column is the area under the curve
up to 5% false alarms, scaled so that 1.0 is perfect.

| Detector | 0.1% | 0.5% | 1% | 2% | 5% | Area up to 5% |
|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| {n} | " + " | ".join(pct(d["detection_rate_17_faults"][d["false_alarm_rate"].index(a)])
                                 for a in (0.001, 0.005, 0.01, 0.02, 0.05)) +
        f" | {d['area_up_to_5pct_false_alarms']:.3f} |" for n, d in cur.items()) + f"""

![Detection vs false alarms](reports/detection_vs_false_alarms.png)

### Per fault (test runs, share of faulty samples flagged)

{per_fault_table(rows)}

![Detection per fault](reports/detection_per_fault.png)

### The three almost invisible faults

Runs (of 50) with a confirmed alarm after hour 8, next to the same rule on runs with no fault at all. In this data set run N of
every fault repeats the random noise of normal run N, so the runs are compared in pairs: "+" counts runs that alarm only
with the fault, "-" runs that alarm only without it. p is the chance of a difference this large if the fault changed nothing
(exact one-sided sign test on those pairs; an earlier version wrongly treated the two groups as independent).

{hard_faults_table(chk["paired"])}

"Almost invisible" is true for detectors that only know normal running. The fault classifier of section 2, which has seen labelled
examples, names {pct(dia['per_class_accuracy']['3'], 0)}, {pct(dia['per_class_accuracy']['9'], 0)} and {pct(dia['per_class_accuracy']['15'], 0)} of the samples of faults 3, 9 and 15 correctly. The price: these three make up
{pct(hard_share, 0)} of the normal samples it wrongly calls a fault.

So the TCN does react to all three: clearly to faults 9 and 15, only slightly to fault 3. But the same rule also raises an alarm in
{tcn_none} of 50 runs with no fault at all, so for an operator this is not useful detection.

### Without smoothing

| Model | Window or lags chosen on validation | Detection rate, 17 faults (seed range) | False alarms | Typical delay |
|---|---|---|---|---|
{raw_classical(b)}
""" + "\n".join(
        f"| {'TCN (predicts the next sample)' if k == 'tcn' else 'LSTM autoencoder'} | {v['window_chosen_on_validation']} samples | "
        f"{pct(v['mean_detection_rate_17_faults']['mean'])} ({pct(v['mean_detection_rate_17_faults']['min'])} - "
        f"{pct(v['mean_detection_rate_17_faults']['max'])}) | {pct(v['false_alarm_rate']['mean'], 2)} | {mins(raw_delay(v))} |"
        for k, v in deep["test"].items()) + f"""

Smoothing makes the difference between the two best detectors. Without it dynamic PCA flags more faulty samples than the TCN
({pct(b['dpca']['summary']['mean_detection_rate_17_faults'])} against {pct(deep['test']['tcn']['mean_detection_rate_17_faults']['mean'])}) and the delays are close ({mins(b['dpca']['summary']['median_of_median_delays_min'])} against {mins(raw_delay(deep['test']['tcn']))}).
With it the TCN gains far more and does not get slower, while dynamic PCA does. Smoothing was chosen on validation runs by
detection rate alone, not by delay.

## 2. Which fault is it?

A temporal convolution classifier reads the last {dia['window_samples']} samples (90 minutes) and names one of 21 classes
(normal or fault 1-20). Trained on faulty training runs 1-400, early stopping on runs 401-450, tested on 451-500.
Faults in the training file start after only one hour, so each run is given real normal readings as history instead of
a flat padding, and a quarter of the training windows come from the first 2 hours of a fault (both chosen on
validation runs; that comparison was not saved, so it is not shown here).

| Measure (test runs) | Value |
|---|---|
| Faulty samples named correctly, 17 visible faults | **{pct(dia['mean_accuracy_17_faults'])}** |
| Faulty samples named correctly, all 20 faults | {pct(dia['mean_accuracy_all_20_faults'])} |
| Whole runs named correctly by majority vote, 17 faults | {pct(dia['run_level_accuracy_17_faults'])} |
| Normal samples called normal | {pct(dia['normal_samples_correct'])} |

The last line is the weak spot: on its own the classifier calls about {pct(1 - dia['normal_samples_correct'], 0)} of normal samples a fault. That is why
PlantGuard only asks it "which fault?" after the detector has raised an alarm.

![Confusion matrix](reports/diagnosis_confusion.png)

### After the alarm: how long to wait before naming the fault

The numbers above score every faulty sample. What the operator sees is the name given after the detector's alarm is
confirmed (majority of the windows so far). "Wrong, no warning" uses the warning described in the next part, and in every
row it is the warning from the full hour after the alarm, also for the names given earlier. So the first three rows of that column
count on a warning that does not exist yet at that time; a warning from fewer windows was not measured.

| Time since the alarm | Correct, validation | Correct, test | Wrong, no warning after 1 hour (test) |
|---|---|---|---|
{waiting_table(e2e)}

A correct name is not always shown: it is held back when the pattern looks unfamiliar or a sensor looks frozen. What the operator
really reads one hour after the alarm (mean of the 17 faults):

| | Right name | Wrong name | No name, with the reason |
|---|---|---|---|
| First test (50 runs per fault) | **{pct(seen['first']['right_name'])}** | {pct(seen['first']['wrong_name'])} | {pct(seen['first']['no_name'])} |
| Second test (400 runs per fault) | **{pct(seen['second']['right_name'])}** | {pct(seen['second']['wrong_name'])} | {pct(seen['second']['no_name'])} |

Right name shown least often in the second test: {', '.join(f"fault {f} {pct(v['right_name'], 0)} (wrong name {pct(v['wrong_name'], 0)})" for f, v in hidden)}.

Early names are often wrong, so the demo page and the operator note wait one hour before they name a fault; until then
they only show the suspect sensors. After one hour the weakest fault is fault {worst_name[0]} ({pct(worst_name[1], 0)} correct).

### Faults it was never trained on

A real plant will meet faults nobody labelled. PlantGuard says "unfamiliar pattern" instead of naming a fault when
either of two checks looks strange: the hour after the alarm is far from the alarms of known faults in the training runs
(sensor means and spreads, whitened, mean distance to the 5 nearest), or the classifier is unsure of its name. Both
cut-offs are equally strict, chosen on validation runs 401-450 so that together they warn on 10% of known-fault alarms
there. On the test runs, {pct(warn['known_fault_alarms_warned'])} of known-fault alarms got the
warning, and the rest were named correctly {pct(warn['named_correctly_when_not_warned'])} of the time.

That average hides a concentration. Share of alarms with the warning: {', '.join(f"fault {f} {pct(v, 0)}" for f, v in often)};
at most 5% for every other fault.

To test it, the 17 visible faults were split into 4 groups and a classifier was trained without each group (same
settings, known alarms and cut-offs chosen again without that group). Each check alone is shown for comparison; the
first version used only the classifier's confidence. On the test runs:

| Left out | Never-seen alarms warned (both checks) | Distance alone | Classifier alone (first version) | Known alarms warned (both checks) |
|---|---|---|---|---|
""" + "\n".join(f"| faults {', '.join(map(str, g['left_out']))} | {pct(g['both']['left_out_alarms_warned'])} | "
                 f"{pct(g['familiarity']['left_out_alarms_warned'])} | {pct(g['classifier confidence']['left_out_alarms_warned'])} | "
                 f"{pct(g['both']['known_alarms_warned'])} |"
                 for g in uns_all["groups"]) + f"""
| **All groups** | **{pct(uns['left_out_alarms_warned'])}** | {pct(uns_all['familiarity']['left_out_alarms_warned'])} | {pct(old['left_out_alarms_warned'])} | {pct(uns['known_alarms_warned'])} |
| All groups, validation (used for the choice) | {pct(uns_v['both']['left_out_alarms_warned'])} | {pct(uns_v['familiarity']['left_out_alarms_warned'])} | {pct(uns_v['classifier confidence']['left_out_alarms_warned'])} | {pct(uns_v['both']['known_alarms_warned'])} |

So in {pct(uns['left_out_alarms_named_wrongly_without_warning'])} of alarms on a never-seen fault, PlantGuard still names a known fault without warning
(classifier alone: {pct(old['left_out_alarms_named_wrongly_without_warning'])}). Using both was chosen on validation runs only, but after the distance check alone had
been scored once on the test runs.
The detector itself does not need labels, so it still raises the alarm for these faults.

## 3. Where to look first (root cause)

The alarm comes from the detector above. To rank suspect sensors, PlantGuard can use the per-sensor surprise of the
TCN or of dynamic PCA, and either take the sensors that deviate most ("largest") or the ones that left their normal
band first ("first to move", looking back at most 2 hours from the alarm). The pair was chosen on validation runs: **{ch['ranker']}, {method_words[ch['method']]}**.

For the {len(rc_best['faults'])} faults whose description names one plant area, a run counts as a hit when one of the top 3 suspect
sensors is in that area. Chance (3 random sensors) is shown for comparison. Test runs:

| Fault | Area | Chance | TCN, largest | TCN, first to move | Dynamic PCA, largest | Dynamic PCA, first to move |
|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| {f} {v['fault']} | {v['area']} | {pct(v['chance_top3'], 0)} | {pct(v['hit_rate_largest'], 0)} | "
        f"{pct(v['hit_rate_first_moved'], 0)} | {pct(rc_t['dynamic PCA']['faults'][f]['hit_rate_largest'], 0)} | "
        f"{pct(rc_t['dynamic PCA']['faults'][f]['hit_rate_first_moved'], 0)} |" for f, v in rc_t['TCN']["faults"].items()) + f"""
| **Mean (test)** | | {pct(rc_best['mean_chance_top3'], 0)} | {pct(rc_t['TCN']['mean_hit_rate_largest'], 0)} | {pct(rc_t['TCN']['mean_hit_rate_first_moved'], 0)} | {pct(rc_t['dynamic PCA']['mean_hit_rate_largest'], 0)} | {pct(rc_t['dynamic PCA']['mean_hit_rate_first_moved'], 0)} |
| Mean (validation, used for the choice) | | | {pct(rc_v['TCN']['mean_hit_rate_largest'], 0)} | {pct(rc_v['TCN']['mean_hit_rate_first_moved'], 0)} | {pct(rc_v['dynamic PCA']['mean_hit_rate_largest'], 0)} | {pct(rc_v['dynamic PCA']['mean_hit_rate_first_moved'], 0)} |

The "expected area" comes from the fault's own description (Downs and Vogel 1993), not from labelled data, so this is a
sanity score, not a full root-cause benchmark. The remaining {20 - len(rc_best['faults'])} faults have no single expected area and are not scored.
With only {len(rc_best['faults'])} faults and 50 runs each, differences of a few points between the columns are not meaningful.
A much simpler rule, the 3 sensors whose hourly mean is furthest from normal, scores {pct(simple['first']['mean'], 0)} on the same runs.
Fault 1 is a miss for the chosen method, and no method puts a feed A+C sensor in its top 3 in more than {pct(fault1_best, 0)} of the runs, so for
this fault the note points the operator to the wrong area.

**An outside check.** The original paper calls faults 16-18 unknown, so they were not scored above. A later paper names them
([Bathelt, Ricker and Jelali 2015](https://skoge.folk.ntnu.no/prost/proceedings/adchem2015/media/papers/0010.pdf), Table 2): the stripper's steam supply, and heat transfer in the reactor and in the condenser. It
was read only after all the results were made. In {later_hits} of the {len(later)} operator notes for these faults (3 test runs each), the first
suspect was already in that area: the stripper, the reactor cooling and the condenser cooling.

## 4. Operator note

Code writes the note from the hour after the alarm; nothing in it is generated freely. For {len(notes['notes'])} alarms (3 test runs of
each fault; {notes['no_alarm']} runs had no alarm) the notes name {sum(moves.values())} suspect sensors: {moves['higher'] + moves['lower']} were clearly higher or lower than normal, {moves['swinging']} swung
more than normal, and {moves['out of step']} sat near their usual level but stopped moving with the other sensors as usual. The first version
called every one of them higher or lower. Three of the notes:

{chr(10).join(f"- True fault {n['fault']}, run {n['run']}: *{n['note']}*" for n in samples)}

The first version let a small local language model word the note. The review found that its check let wrong statements
through. With the facts locked in code the model could only repeat one fixed sentence, so it was removed.

{fresh_section(load("fresh"), best["name"])}## 6. Published results, for context only

These numbers are copied from the papers (open arXiv or open-access versions), not reproduced here. The setups differ,
so they are **not** a fair league table: most use the older single-run TEP set (one test run per fault, which includes
fault 21), and their false-alarm levels differ from the 1% used above.

| Paper | Data | Method | Reported | Setup |
|---|---|---|---|---|
| Ren et al., J. Industrial Information Integration 40:100622 (2024), arXiv 2112.04193 | single-run TEP set | kernel PCA / deep autoencoder / their DAE-PCA | average detection 92.63% / 93.23% / 93.83% | 18 faults (1-21 without 3, 9, 15); measured false alarms about 1.4-4% |
| Hartung et al., Chemie Ingenieur Technik 95(7):1077 (2023), doi:10.1002/cite.202200238 | same data as here (Rieth et al.) | TCN autoencoder / LSTM autoencoder | F1 0.963 / 0.951 | F1 score with a threshold tuned for best F1, a different metric from detection rate |

For a closer comparison with the first row, our detectors at 2% and 5% false alarms (from the curve in section 1):
""" + "\n".join(f"- {n}: {pct(d['detection_rate_17_faults'][d['false_alarm_rate'].index(0.02)])} at 2%, "
                 f"{pct(d['detection_rate_17_faults'][d['false_alarm_rate'].index(0.05)])} at 5% (17 faults)"
                 for n, d in cur.items()) + """
"""
    fr = load("fresh")

    def fm(name, what):                                  # mean over seeds on the second test (median for the delay)
        get = {"d": lambda r: r["summary"]["mean_detection_rate_17_faults"], "t": lambda r: r["summary"]["median_of_median_delays_min"],
               "a": lambda r: r["normal"]["confirmed_false_alarms_per_day"]}[what]
        return float((np.median if what == "t" else np.mean)([get(r) for r in fr["detectors"][name]]))

    block = (f"<!-- numbers:start -->\n"
             f"| | First test (50 runs per fault) | Second test (400 other unused runs per fault) |\n|---|---|---|\n"
             f"| Fault detection (17 visible faults, about 1% false alarms) | **{pct(best['mean'])}** of faulty samples flagged ({best['name']}) | **{pct(fm(best["name"], "d"))}** |\n"
             f"| Plain PCA, same rules | {pct(next(r['mean'] for r in rows if r['name'] == 'PCA'))} | {pct(fm("PCA", "d"))} |\n"
             f"| Dynamic PCA, the strongest classical method | {pct(dpca['mean'])}; alarm after {mins(dpca['delay'])} | {pct(fm("Dynamic PCA", "d"))}; {mins(fm("Dynamic PCA", "t"))} |\n"
             f"| Typical time to a confirmed alarm, from the first faulty reading | {mins(best['delay'])} | {mins(fm(best["name"], "t"))} |\n"
             f"| Confirmed false alarms on normal running | {best['per_day']:.1f} per day | {fm(best["name"], "a"):.1f} per day |\n"
             f"| Fault name shown one hour after the alarm (17 faults) | right {pct(seen['first']['right_name'])}, wrong {pct(seen['first']['wrong_name'])}, otherwise none | right {pct(seen['second']['right_name'])}, wrong {pct(seen['second']['wrong_name'])} |\n"
             f"| Fault type never seen in training | flagged \"unfamiliar\" in {pct(uns['left_out_alarms_warned'], 0)} of alarms ({pct(warn['known_fault_alarms_warned'], 0)} of known-fault alarms flagged by the model trained on all faults) | {pct(fr['naming']['left_out_alarms_warned'], 0)} ({pct(fr['naming']['known_alarms_warned'], 0)}) |\n"
             f"| Right plant area in the top 3 suspects | {pct(rc_headline, 0)} (the 3 sensors furthest from normal: {pct(simple['first']['mean'], 0)}; chance {pct(rc_best['mean_chance_top3'], 0)}) | {pct(fr['rootcause']['hit_rate'], 0)} ({pct(simple['second']['mean'], 0)}), {fr['rootcause']['runs_per_fault']} runs per fault |\n"
             f"<!-- numbers:end -->")
    return results, block


def fresh_section(fr: dict, name: str) -> str:
    d, nm, b, bs, fc = fr["detectors"], fr["naming"], fr["broken_sensors"], fr["before_shutdown"], fr["frozen_check"]
    dc = fr["drift_check"]

    def mean(rows, get):
        return float(np.mean([get(r) for r in rows]))

    rows = "\n".join(f"| {n} | {pct(mean(v, lambda r: r['summary']['mean_detection_rate_17_faults']))} | {pct(bs[n]['mean_detection_rate_17_faults'])} | "
                     f"{pct(mean(v, lambda r: r['normal']['false_alarm_rate']), 2)} | {mean(v, lambda r: r['normal']['confirmed_false_alarms_per_day']):.1f} |"
                     for n, v in d.items())
    stops = {f: n for f, n in bs["runs_with_shutdown"].items() if n}
    low = [f"fault {f} {pct(v['named_correctly'], 0)}" for f, v in nm["per_fault"].items() if v["named_correctly"] < 0.95]
    cases = "\n".join(f"| {how} | {b[how]['runs_with_alarm']} of {b['runs_each']} | {b[how]['alarms_blamed_on_a_process_fault_before_the_frozen_check']} | "
                      f"{b[how]['alarms_blamed_on_a_process_fault']} | {b[how]['broken_sensor_among_top_3_suspects']} |"
                      for how in ("nothing broken", "frozen", "drifting"))
    speeds = "\n".join(f"| {s} | {v['alarms']} of {v['runs']} | {v['right_sensor']} ({pct(v['right_sensor'] / v['alarms'], 0)}) | {v['wrong_sensor']} |"
                       for s, v in dc["speeds_std_per_hour"].items())
    hinted = [f"fault {f} {pct(v, 0)}" for f, v in dc["real_fault_alarms_with_the_warning"].items() if v >= 0.05]
    return f"""## 5. Second exam: runs nobody had looked at, and broken sensors

Testing-file runs 1-400 had never been used for anything: eight times as many runs as the first test. Models, alarm level,
smoothing and cut-offs stayed exactly as they were. All faults share the same 400 noise patterns (see section 1), so this is
400 independent runs seen under each fault, not thousands of unrelated ones.

| Detector | Detection rate, 17 visible faults | The same, without shutdown hours | False alarms (samples) | Confirmed false alarms per day |
|---|---|---|---|---|
{rows}

- **Naming one hour after the alarm:** {pct(nm['named_correctly_mean_17_faults'])} of {nm['alarms']:,} alarms. Weakest: {', '.join(low)}.
- **"Unfamiliar" warning:** given on {pct(nm['left_out_alarms_warned'], 0)} of alarms from faults left out of training and {pct(nm['known_alarms_warned'], 0)} of known-fault alarms.
- **Right plant area in the top 3 suspects:** {pct(fr['rootcause']['hit_rate'], 0)} (chance {pct(fr['rootcause']['chance'], 0)}; {fr['rootcause']['runs_per_fault']} runs per fault).

**Shutdown hours.** In some faulty runs the simulated plant trips, and the file repeats its last values until the end
(runs out of 400: {', '.join(f'fault {f} {n}' for f, n in stops.items())}). Those hours are easy to flag, so the third column leaves them out. The
single-seed {name} drops from {pct(d[name][0]['summary']['mean_detection_rate_17_faults'])} to {pct(bs[name]['mean_detection_rate_17_faults'])}, mostly because of fault 18 ({pct(bs[name]['per_fault']['18'], 0)} without them).

**Broken sensors.** Normal runs in which one sensor (each of the 52 in turn) freezes, or drifts by {b['drift_std_per_hour']} normal standard deviations per
hour, watched for {b['hours_watched']:.0f} hours:

| One sensor is | Runs with an alarm | Alarms given a process-fault name, first version | Now | Broken sensor among the top 3 suspects |
|---|---|---|---|---|
{cases}

The first version sometimes gave a dead instrument the name of a process fault. Now a measurement that shows exactly the same
value for twice as long as it ever did in normal validation runs is reported as a possible instrument fault, and no process fault is
named. It caught {pct(b['frozen']['measurements_flagged_within_an_hour'], 0)} of frozen measurements within an hour, spoke up in {round(fc['normal_flagged'] * fc['normal_hourly_checks'])} of {fc['normal_hourly_checks']:,} hourly checks of normal runs, and hid the
name of {pct(max(fc['fault_alarms_flagged'].values()), 0)} of real fault alarms. Frozen valve signals are not checked, because a valve can rest at its limit.

A slowly **drifting** sensor always raises an alarm in the end, and {pct(b['drifting']['alarms_blamed_on_a_process_fault'] / b['drifting']['runs_with_alarm'], 0)} of those alarms still get the name of a process fault.
So a second check was added (`instrument.py`): if the hour after the alarm is abnormal, but looks normal again once one measurement
is left out, the note says that this instrument may be drifting. It was developed on validation runs and then scored on normal runs 209-372,
every measurement drifting up or down:

| Drift, normal standard deviations per hour | Runs with an alarm | Right instrument named | Wrong instrument named |
|---|---|---|---|
{speeds}

The warning is added to the note and never hides the fault's name, because a real fault can also show in one sensor only: it
appears on {pct(dc['mean_17_faults'], 0)} of real fault alarms ({', '.join(hinted)}; under 5% for the others). Drifting valve signals are not covered.

"""


def readme_block(text: str) -> str:
    return re.search(r"<!-- numbers:start -->.*?<!-- numbers:end -->", text, flags=re.S).group(0)


def main():
    results, block = build()
    _, rows = headline()
    chart(rows)
    diagnosis_chart(load("diagnosis"))
    (ROOT / "RESULTS.md").write_text(results, encoding="utf-8", newline="\n")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = re.sub(r"<!-- numbers:start -->.*?<!-- numbers:end -->", lambda _: block, text, flags=re.S)
    readme.write_text(text, encoding="utf-8", newline="\n")
    print("RESULTS.md, README numbers and charts written")


if __name__ == "__main__":
    main()
