"""Stage 5: a short note for the operator, written by code from measured facts only (alarm time, best matching fault or
"no known fault", top suspect sensors, how each one behaves). The first version let a small local language model word
it; that was removed: with facts to word it could get them wrong, and with the facts locked it added nothing.
"""
from src.plantguard.tep import FAULTS, SAMPLE_MINUTES, SENSORS, fill_bad

SHIFTED = 1.0      # hourly mean at least this many normal standard deviations away: "higher" or "lower"
SWINGING = 1.5     # spread within the hour at least this many times the normal one: "swings more than normal"


def clock(sample_index: int) -> str:
    minutes = sample_index * SAMPLE_MINUTES
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def facts(run, alarm, suspects, mean, std, likely_fault=None, confidence=None, hour=20, unfamiliar=False,
          frozen=(), lone=None) -> dict:
    """run: (T, 52) raw sensor values; suspects: sensor indices, best first; mean/std: normal operation.
    `unfamiliar`: the classifier is unsure (see endtoend.py), so no fault is named.
    `frozen`: measurements that have stopped changing (RootCause.frozen); then the instrument comes first and no fault is named.
    `lone`: the one measurement that explains the alarm by itself (instrument.Instrument.suspect); the fault is still named."""
    if not 0 <= alarm < len(run):
        raise ValueError(f"alarm index {alarm} is outside the run ({len(run)} samples)")
    hour_after = fill_bad(run, mean)[0][alarm:alarm + hour]
    seg, spread = hour_after.mean(0), hour_after.std(0)
    rows = []
    for j in suspects[:3]:
        z = (seg[j] - mean[j]) / std[j]
        if abs(z) >= SHIFTED:
            behaviour = "higher" if z > 0 else "lower"
        else:
            behaviour = "swinging" if spread[j] >= SWINGING * std[j] else "out of step"
        rows.append({"sensor": SENSORS[j][1], "area": SENSORS[j][3], "unit": SENSORS[j][2],
                     "now": round(float(seg[j]), 2) + 0.0, "normal": round(float(mean[j]), 2),
                     "behaviour": behaviour, "spread_from_normal": round(abs(float(z)), 1)})
    out = {"alarm_time": clock(alarm + 1), "suspects": rows}
    if lone is not None and not frozen:
        out["lone_sensor"] = SENSORS[lone][1]
    if frozen:
        out["frozen_sensors"] = [SENSORS[j][1] for j in frozen]
    elif unfamiliar:                                   # also when the classifier names nothing at all
        out["unfamiliar_pattern"] = True
    elif likely_fault:
        name = FAULTS[likely_fault][0]
        out["likely_fault"] = (name if name != "Unknown"
                               else f"the pattern of simulated fault {likely_fault}, whose cause the benchmark does not give")
        out["share_of_windows_agreeing_percent"] = round(100 * float(confidence))
    return out


def reading(r: dict) -> str:
    """What one suspect sensor did in the first hour after the alarm (it may have changed since), in words true for its numbers."""
    if r["behaviour"] in ("higher", "lower"):
        return f"{r['sensor']} was {r['behaviour']} than normal ({r['now']} vs {r['normal']} {r['unit']})"
    if r["behaviour"] == "swinging":
        return f"{r['sensor']} swung more than normal around its usual level ({r['normal']} {r['unit']})"
    return f"{r['sensor']} was near its usual level ({r['normal']} {r['unit']}) but did not move with the other sensors as usual"


def write(f: dict) -> str:
    out = [f"Alarm at {f['alarm_time']}."]
    if f.get("frozen_sensors"):
        out.append(f"Possible instrument fault: {', '.join(f['frozen_sensors'])} stopped changing. Check the instrument before the process.")
    elif f.get("unfamiliar_pattern"):
        out.append("No known fault matches well: treat it as a new kind of problem.")
    elif "likely_fault" in f:
        name = f["likely_fault"]
        name = name[0].lower() + name[1:] if name[1].islower() else name            # but keep "D feed", "A/C feed"
        out.append(f"Best match, not a certainty: {name} ({f['share_of_windows_agreeing_percent']}% of the windows in that hour agree).")
    if "lone_sensor" in f:
        out.append(f"Only {f['lone_sensor']} disagrees with the other sensors: check that instrument too, it may be drifting.")
    if f["suspects"]:
        out.append(f"Check first, from the first hour after the alarm: {'; '.join(reading(r) for r in f['suspects'])}. Start with the {f['suspects'][0]['area']} area.")
    return " ".join(out)
