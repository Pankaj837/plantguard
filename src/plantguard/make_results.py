"""Builds RESULTS.md, the numbers block in README.md and the charts, only from the JSON files in reports/.
Nothing here is typed by hand, so the documents cannot drift from the measured results.

Run:  python -m src.plantguard.make_results
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.plantguard.evaluate import REPORTS, ROOT, load  # noqa: E402
from src.plantguard.tep import FAULTS, HARD_FAULTS  # noqa: E402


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
        what = "cause not published" if FAULTS[f][0] == "Unknown" else f"{FAULTS[f][0]}, {FAULTS[f][1]}"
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


def build():
    """(RESULTS.md text, README numbers block), from reports/*.json only."""
    c, rows = headline()
    b, deep, dia, rc, notes = load("baselines"), load("deep"), load("diagnosis"), load("rootcause"), load("notes")
    e2e, cur = load("endtoend"), load("curves")
    nc, warn, uns = e2e["named_correctly"], e2e["warning"], e2e["unseen_faults"]
    best = next(r for r in rows if r["name"] == c["best_on_validation"])
    normal_runs_alarm = c["detectors"][best["name"]]["test_by_seed"][0]["normal"]["runs_with_3_in_a_row_after_hour_8"]
    ch = rc["chosen_on_validation"]
    rc_t, rc_v = rc["test"], rc["validation"]
    rc_best = rc_t[ch["ranker"]]
    rc_headline = rc_best[f"mean_hit_rate_{ch['method']}"]
    method_words = {"largest": "largest deviation", "first_moved": "first to move"}
    counts = notes["counts"]

    results = f"""# PlantGuard - results

All numbers come from `reports/*.json` and were produced by the code in this repository on the held-out test runs
(simulation runs 451-500), which were not used for any choice. Data: Tennessee Eastman simulation (Rieth et al. 2017).

## 1. Detecting a fault

Every detector learns from normal running only. Its alarm level is set on separate normal validation runs so that
about 1% of normal samples raise an alarm; the false-alarm column checks that on the test runs.

{detection_table(rows)}

- Chosen on validation runs: **{c['best_on_validation']}**.
- "Typical delay" = median over faults of the median time from fault start to the first 3 alarms in a row.
- Faults 3, 9 and 15 are reported but left out of the main average, as is common for this benchmark: they change the
  sensors so little that no method here separates them from normal noise (about 1% of their samples are flagged,
  the same as normal running). As a check, the "3 alarms in a row after hour 8" rule also fires in
  {normal_runs_alarm} of 50 runs with no fault at all.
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

### Deep models alone (before smoothing)

| Model | Window chosen on validation | Detection rate, 17 faults (3 seeds) | False alarms |
|---|---|---|---|
""" + "\n".join(
        f"| {'TCN (predicts the next sample)' if k == 'tcn' else 'LSTM autoencoder'} | {v['window_chosen_on_validation']} samples | "
        f"{pct(v['mean_detection_rate_17_faults']['mean'])} ({pct(v['mean_detection_rate_17_faults']['min'])} - "
        f"{pct(v['mean_detection_rate_17_faults']['max'])}) | {pct(v['false_alarm_rate']['mean'], 2)} |"
        for k, v in deep["test"].items()) + f"""

## 2. Which fault is it?

A temporal convolution classifier reads the last {dia['window_samples']} samples (90 minutes) and names one of 21 classes
(normal or fault 1-20). Trained on faulty training runs 1-400, early stopping on runs 401-450, tested on 451-500.

| Measure (test runs) | Value |
|---|---|
| Faulty samples named correctly, 17 visible faults | **{pct(dia['mean_accuracy_17_faults'])}** |
| Faulty samples named correctly, all 20 faults | {pct(dia['mean_accuracy_all_20_faults'])} |
| Whole runs named correctly by majority vote, 17 faults | {pct(dia['run_level_accuracy_17_faults'])} |
| Normal samples called normal | {pct(dia['normal_samples_correct'])} |

The last line is the weak spot: on its own the classifier calls about {pct(1 - dia['normal_samples_correct'], 0)} of normal samples a fault. That is why
PlantGuard only asks it "which fault?" after the detector has raised an alarm.

![Confusion matrix](reports/diagnosis_confusion.png)

### At the moment of the alarm

The numbers above score every faulty sample. What the operator actually sees is the name given after the detector's
alarm is confirmed. Test runs with an alarm, 17 visible faults:

| Name given | Correct |
|---|---|
| At the alarm (one window) | {pct(nc['at_alarm']['mean_17_faults'])} |
| 15 minutes after the alarm (5 windows, majority) | {pct(nc['after_15_min']['mean_17_faults'])} |
| 1 hour after the alarm (20 windows, majority) | **{pct(nc['after_1_hour']['mean_17_faults'])}** |

### Faults it was never trained on

A real plant will meet faults nobody labelled. If the classifier's average probability for the fault it names, over
the hour after the alarm, is below {warn['cutoff_probability_chosen_on_validation']:.2f}, PlantGuard says "unfamiliar pattern" instead of naming one
(cut-off chosen on validation runs 401-450 so that 10% of known-fault alarms there get the warning). With the main classifier, {pct(warn['known_fault_alarms_warned'])}
of known-fault test alarms got the warning, and the rest were named correctly {pct(warn['named_correctly_when_not_warned'])} of the time.

To test it, the 17 visible faults were split into 4 groups and a classifier was trained without each group (same
settings, cut-off chosen again on validation runs). On the test runs:

| Left out | Alarms on left-out faults that got the warning | Known-fault alarms that got the warning |
|---|---|---|
""" + "\n".join(f"| faults {', '.join(map(str, g['left_out']))} | {pct(g['left_out_alarms_warned'])} | {pct(g['known_alarms_warned'])} |"
                 for g in uns["groups"]) + f"""
| **All groups** | **{pct(uns['left_out_alarms_warned'])}** | {pct(uns['known_alarms_warned'])} |

So in {pct(uns['left_out_alarms_named_wrongly_without_warning'])} of alarms on a never-seen fault, PlantGuard still names a known fault without warning.
The detector itself does not need labels, so it still raises the alarm for these faults.

## 3. Where to look first (root cause)

The alarm comes from the detector above. To rank suspect sensors, PlantGuard can use the per-sensor surprise of the
TCN or of dynamic PCA, and either take the sensors that deviate most ("largest") or the ones that left their normal
band first ("first to move"). The pair was chosen on validation runs: **{ch['ranker']}, {method_words[ch['method']]}**.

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
Fault 1 is a miss for every method: none puts a feed A+C sensor in its top 3, so for this fault the note points the
operator to the wrong area.

## 4. Operator note

For {sum(counts[k] for k in ('model', 'template'))} alarms (3 test runs of each fault), the code collected the facts from the hour after the alarm and the local model
`{notes['model']}` (Ollama, free) wrote the note. Each note was checked: every number must be in the facts and
no other sensor may be named.

| Outcome | Notes |
|---|---|
| Model note passed the check and was used | {counts['model']} |
| Model note failed the check, template used instead | {counts['template']} |
| Runs without an alarm (no note) | {counts['no_alarm']} |
| Problems in the notes finally shown | **{counts['final_note_problems']}** |

## 5. Published results, for context only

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
    block = (f"<!-- numbers:start -->\n"
             f"| | Result on held-out test runs |\n|---|---|\n"
             f"| Fault detection (17 visible faults, about 1% false alarms) | **{pct(best['mean'])}** of faulty samples flagged ({best['name']}) |\n"
             f"| Plain PCA, same rules | {pct(next(r['mean'] for r in rows if r['name'] == 'PCA'))} |\n"
             f"| Typical time to a confirmed alarm | {mins(best['delay'])} |\n"
             f"| Confirmed false alarms on normal running | {best['per_day']:.1f} per day |\n"
             f"| Naming the fault (17 faults), one hour after the alarm | {pct(nc['after_1_hour']['mean_17_faults'])} of alarms |\n"
             f"| Fault type never seen in training | flagged \"unfamiliar\" in {pct(uns['left_out_alarms_warned'], 0)} of alarms ({pct(uns['known_alarms_warned'], 0)} of known-fault alarms flagged) |\n"
             f"| Right plant area in the top 3 suspects | {pct(rc_headline, 0)} (chance {pct(rc_best['mean_chance_top3'], 0)}) |\n"
             f"| Operator notes with a wrong number or sensor | {counts['final_note_problems']} of {counts['model'] + counts['template']} |\n"
             f"<!-- numbers:end -->")
    return results, block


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
