"""Stage 5: a short note for the operator.

Code computes every fact (alarm time, likely fault, top suspect sensors, how far each is from normal and in which
direction). A local model (Ollama, free, runs on this laptop) only turns the facts into 3-4 plain sentences. The
note is then checked: every number in it must be one of the numbers in the facts, and it must not name a sensor
that is not in the facts. If the check fails, or no model is running, a fixed template note is used instead.
"""
import json
import os
import re
import urllib.request

from src.plantguard.tep import FAULTS, SAMPLE_MINUTES, SENSORS

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.environ.get("PLANTGUARD_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def clock(sample_index: int) -> str:
    minutes = sample_index * SAMPLE_MINUTES
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def facts(run, alarm, suspects, mean, std, likely_fault=None, confidence=None, hour=20, unfamiliar=False) -> dict:
    """run: (T, 52) raw sensor values; suspects: sensor indices, best first; mean/std: normal operation.
    `unfamiliar`: the classifier is unsure (see endtoend.py), so no fault is named."""
    seg = run[alarm:alarm + hour].mean(0)
    rows = []
    for j in suspects[:3]:
        z = (seg[j] - mean[j]) / std[j]
        rows.append({"sensor": SENSORS[j][1], "area": SENSORS[j][3], "unit": SENSORS[j][2],
                     "now": round(float(seg[j]), 2), "normal": round(float(mean[j]), 2),
                     "direction": "higher" if z > 0 else "lower", "spread_from_normal": round(abs(float(z)), 1)})
    out = {"alarm_time": clock(alarm + 1), "suspects": rows}
    if likely_fault and unfamiliar:
        out["unfamiliar_pattern"] = True                  # for the page; the model sees only the plain words below
        out["likely_fault"] = "no known fault matches well; treat it as a new kind of problem"
    elif likely_fault:
        name = FAULTS[likely_fault][0]
        out["likely_fault"] = (name if name != "Unknown"
                               else f"the pattern of simulated fault {likely_fault}, whose cause was never published")
        out["share_of_recent_windows_agreeing_percent"] = round(100 * float(confidence))
    return out


def template(f: dict) -> str:
    s = f["suspects"]
    lines = [f"Alarm at {f['alarm_time']}."]
    if f.get("unfamiliar_pattern"):
        lines.append("No known fault matches well: treat it as a new kind of problem.")
    elif "likely_fault" in f:
        lines.append(f"Best match: {f['likely_fault'][0].lower() + f['likely_fault'][1:]} "
                     f"({f['share_of_recent_windows_agreeing_percent']}% of recent windows agree).")
    lines.append("Check first: " + "; ".join(
        f"{r['sensor']} is {r['direction']} than normal ({r['now']} vs {r['normal']} {r['unit']})" for r in s) + ".")
    lines.append(f"Start with the {s[0]['area']} area.")
    return " ".join(lines)


def allowed_numbers(f: dict) -> set[str]:
    text = json.dumps(f)
    nums = set(NUMBER.findall(text))
    nums |= {n.rstrip("0").rstrip(".") for n in nums if "." in n}          # 12.50 may be written 12.5
    nums |= {str(i) for i in range(1, 6)}                                   # "3 sensors", "check 1 first"
    return nums


def check(note: str, f: dict) -> list[str]:
    """Problems found in a model-written note (empty list = passed)."""
    problems = [f"number not in facts: {n}" for n in NUMBER.findall(note) if n not in allowed_numbers(f)]
    named = {r["sensor"].lower() for r in f["suspects"]}
    for _, desc, *_ in SENSORS:
        if desc.lower() in note.lower() and desc.lower() not in named and not any(desc.lower() in n for n in named):
            problems.append(f"sensor not in facts: {desc}")
    if len(note) > 700:
        problems.append("too long")
    for key in ("unfamiliar_pattern", "likely_fault", "_percent", "spread_from_normal", "alarm_time"):
        if key in note:
            problems.append(f"copies a field name: {key}")
    return problems


def model_note(f: dict, timeout=60):
    prompt = ("You write alarm notes for a chemical plant operator. Use ONLY the facts below. Write 3 or 4 short, "
              "plain sentences: when the alarm came, the best-matching fault if given (call it a match, not a "
              "certainty), which sensors to check first and "
              "whether each is higher or lower than normal. Copy numbers exactly; do not add any other number, "
              "advice about safety systems, or sensor names, and do not write the field names.\n\nFacts:\n"
              + json.dumps({k: v for k, v in f.items() if k != "unfamiliar_pattern"}, indent=1))
    body = json.dumps({"model": MODEL, "stream": False, "options": {"temperature": 0},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    if not OLLAMA.startswith(("http://", "https://")):
        raise ValueError("OLLAMA_HOST must be an http(s) address")
    req = urllib.request.Request(OLLAMA + "/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310
        return json.loads(r.read())["message"]["content"].strip()


def write(f: dict) -> dict:
    """Returns {"note", "source": "model" | "template", "problems"}."""
    try:
        text = model_note(f)
    except Exception as e:
        return {"note": template(f), "source": "template", "problems": [f"model not available: {type(e).__name__}"]}
    problems = check(text, f)
    if problems:
        return {"note": template(f), "source": "template", "problems": problems, "rejected_model_note": text}
    return {"note": text, "source": "model", "problems": []}
