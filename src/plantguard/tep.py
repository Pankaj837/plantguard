"""Tennessee Eastman plant: what each sensor and fault is, and fast access to whole simulation runs.

Sensor and fault descriptions follow Downs and Vogel (1993), "A plant-wide industrial process control problem",
Computers & Chemical Engineering 17(3), the paper that defined this benchmark.
"""
from functools import lru_cache

import numpy as np

from src.plantguard.data import NPY

ID_COLS = ["faultNumber", "simulationRun", "sample"]
SAMPLE_MINUTES = 3
RUN_LENGTH = {"training": 500, "testing": 960}        # samples per simulation run
FAULT_AFTER = {"training": 20, "testing": 160}        # the fault is active from the sample after this one

# (name, description, unit, plant area)
SENSORS = [
    ("xmeas_1", "A feed (stream 1)", "kscmh", "feed A"),
    ("xmeas_2", "D feed (stream 2)", "kg/h", "feed D"),
    ("xmeas_3", "E feed (stream 3)", "kg/h", "feed E"),
    ("xmeas_4", "A and C feed (stream 4)", "kscmh", "feed A+C"),
    ("xmeas_5", "Recycle flow (stream 8)", "kscmh", "compressor"),
    ("xmeas_6", "Reactor feed rate (stream 6)", "kscmh", "reactor"),
    ("xmeas_7", "Reactor pressure", "kPa", "reactor"),
    ("xmeas_8", "Reactor level", "%", "reactor"),
    ("xmeas_9", "Reactor temperature", "deg C", "reactor"),
    ("xmeas_10", "Purge rate (stream 9)", "kscmh", "separator"),
    ("xmeas_11", "Separator temperature", "deg C", "separator"),
    ("xmeas_12", "Separator level", "%", "separator"),
    ("xmeas_13", "Separator pressure", "kPa", "separator"),
    ("xmeas_14", "Separator underflow (stream 10)", "m3/h", "separator"),
    ("xmeas_15", "Stripper level", "%", "stripper"),
    ("xmeas_16", "Stripper pressure", "kPa", "stripper"),
    ("xmeas_17", "Stripper underflow (stream 11)", "m3/h", "stripper"),
    ("xmeas_18", "Stripper temperature", "deg C", "stripper"),
    ("xmeas_19", "Stripper steam flow", "kg/h", "stripper"),
    ("xmeas_20", "Compressor work", "kW", "compressor"),
    ("xmeas_21", "Reactor cooling water outlet temperature", "deg C", "reactor cooling"),
    ("xmeas_22", "Condenser cooling water outlet temperature", "deg C", "condenser cooling"),
    *[(f"xmeas_{23 + i}", f"Reactor feed analysis: {c}", "mol %", "reactor feed analysis") for i, c in enumerate("ABCDEF")],
    *[(f"xmeas_{29 + i}", f"Purge gas analysis: {c}", "mol %", "purge analysis") for i, c in enumerate("ABCDEFGH")],
    *[(f"xmeas_{37 + i}", f"Product analysis: {c}", "mol %", "product analysis") for i, c in enumerate("DEFGH")],
    ("xmv_1", "D feed flow valve (stream 2)", "%", "feed D"),
    ("xmv_2", "E feed flow valve (stream 3)", "%", "feed E"),
    ("xmv_3", "A feed flow valve (stream 1)", "%", "feed A"),
    ("xmv_4", "A and C feed flow valve (stream 4)", "%", "feed A+C"),
    ("xmv_5", "Compressor recycle valve", "%", "compressor"),
    ("xmv_6", "Purge valve (stream 9)", "%", "separator"),
    ("xmv_7", "Separator liquid flow valve (stream 10)", "%", "separator"),
    ("xmv_8", "Stripper liquid product flow valve (stream 11)", "%", "stripper"),
    ("xmv_9", "Stripper steam valve", "%", "stripper"),
    ("xmv_10", "Reactor cooling water flow valve", "%", "reactor cooling"),
    ("xmv_11", "Condenser cooling water flow valve", "%", "condenser cooling"),
]
SENSOR_NAMES = [s[0] for s in SENSORS]
N_SENSORS = len(SENSORS)                                # 52

# fault number: (what changes, type)
FAULTS = {
    1: ("A/C feed ratio in stream 4 (B composition constant)", "step"),
    2: ("B composition in stream 4 (A/C ratio constant)", "step"),
    3: ("D feed temperature (stream 2)", "step"),
    4: ("Reactor cooling water inlet temperature", "step"),
    5: ("Condenser cooling water inlet temperature", "step"),
    6: ("A feed loss (stream 1)", "step"),
    7: ("C header pressure loss, less A+C feed available (stream 4)", "step"),
    8: ("A, B, C feed composition (stream 4)", "random variation"),
    9: ("D feed temperature (stream 2)", "random variation"),
    10: ("C feed temperature (stream 4)", "random variation"),
    11: ("Reactor cooling water inlet temperature", "random variation"),
    12: ("Condenser cooling water inlet temperature", "random variation"),
    13: ("Reaction kinetics", "slow drift"),
    14: ("Reactor cooling water valve", "sticking"),
    15: ("Condenser cooling water valve", "sticking"),
    # Downs and Vogel (1993) call 16-20 unknown; 16-18 are named in Bathelt, Ricker and Jelali (2015), Table 2.
    16: ("Steam supply of the stripper heat exchanger", "random variation"),
    17: ("Heat transfer in the reactor", "random variation"),
    18: ("Heat transfer in the condenser", "random variation"),
    19: ("Unknown", "unknown"), 20: ("Unknown", "unknown"),
}
# Faults that the literature reports as almost invisible to detectors trained on normal running only; reported separately, never hidden.
HARD_FAULTS = {3, 9, 15}

# For root-cause scoring: the plant area each fault acts on directly (from the fault's own description above).
# Only faults located by the original paper are scored (16-18 were named later, see LATER_AREA); the rest are reported as "no single expected area".
FAULT_AREA = {1: "feed A+C", 4: "reactor cooling", 5: "condenser cooling", 6: "feed A", 7: "feed A+C",
              11: "reactor cooling", 14: "reactor cooling"}
# Areas of the faults named only in 2015; looked up after all the results, so an outside check of the notes.
LATER_AREA = {16: "stripper", 17: "reactor cooling", 18: "condenser cooling"}


def sensor_index(area: str) -> list[int]:
    return [i for i, s in enumerate(SENSORS) if s[3] == area]


@lru_cache(maxsize=8)
def table(name: str):
    """Memory-mapped (rows, 55) float32 array of one converted file, plus its column names."""
    path = NPY / name
    cols = (path / "columns.txt").read_text().split()
    if cols[:3] != ID_COLS or cols[3:] != SENSOR_NAMES:
        raise ValueError(f"{name}: unexpected columns")
    return np.load(path / "X.npy", mmap_mode="r"), cols


@lru_cache(maxsize=8)
def run_starts(name: str) -> dict:
    """(fault, run) -> first row of that simulation run, read from the file's own id columns (no assumed order)."""
    X, _ = table(name)
    sample = np.asarray(X[:, 2])
    first = np.flatnonzero(sample == 1)
    keys = zip(np.asarray(X[first, 0]).astype(int), np.asarray(X[first, 1]).astype(int))
    return {k: int(i) for k, i in zip(keys, first)}


def runs(name: str, fault: int, run_ids) -> np.ndarray:
    """Sensors for whole simulation runs: array (len(run_ids), samples per run, 52), float32.
    Each run is checked to be complete and to belong to the requested fault and run."""
    X, _ = table(name)
    T = RUN_LENGTH["testing" if "Testing" in name else "training"]
    starts = run_starts(name)
    out = np.empty((len(run_ids), T, N_SENSORS), np.float32)
    for k, r in enumerate(run_ids):
        if (fault, r) not in starts:
            raise ValueError(f"{name}: no run {r} for fault {fault}")
        start = starts[(fault, r)]
        block = np.asarray(X[start:start + T])
        if (block.shape[0] != T or not (block[:, 0] == fault).all() or not (block[:, 1] == r).all()
                or not (block[:, 2] == np.arange(1, T + 1)).all()):
            raise ValueError(f"{name}: run {r} of fault {fault} is incomplete or out of order")
        out[k] = block[:, 3:]
    return out


def fill_bad(runs_: np.ndarray, normal: np.ndarray):
    """(readings with every bad one replaced, mask of the bad ones). A reading is bad when it is missing, infinite or
    larger than a million (every sensor here stays far below that). It is replaced by the sensor's last good value, or
    by its `normal` value when there is none yet. Works on (T, 52) and (R, T, 52)."""
    x = np.asarray(runs_)
    with np.errstate(invalid="ignore"):
        bad = ~(np.abs(x) < 1e6)
    if not bad.any():
        return x, bad
    t = np.arange(x.shape[-2])[:, None]
    last = np.maximum.accumulate(np.where(bad, -1, t), axis=-2)                    # -1: no good value so far
    filled = np.take_along_axis(x, np.maximum(last, 0), axis=-2)
    return np.where(last < 0, np.asarray(normal)[:N_SENSORS], filled).astype(x.dtype), bad


MEASURED = 41                       # the first 41 columns are measurements, the other 11 are valve positions
CONTINUOUS = 22                     # of these, the first 22 are read at every sample; the analysers update more slowly


def still(run: np.ndarray) -> np.ndarray:
    """(T, 52) -> for every sample and sensor, for how many samples in a row it has shown exactly this value."""
    same = np.zeros(run.shape, bool)
    same[1:] = run[1:] == run[:-1]
    t = np.arange(len(run))[:, None]
    return t - np.maximum.accumulate(np.where(same, 0, t), axis=0) + 1


def stop_sample(run: np.ndarray, at_least: int = 20):
    """First sample from which all continuous measurements stay exactly the same until the end of the run (the simulated
    plant has shut down and its last values are repeated), or None."""
    n = int(still(run)[-1, :CONTINUOUS].min())
    return len(run) - n + 1 if n > at_least else None


def labels(kind: str) -> np.ndarray:
    """True where the fault is active, for one run of the given kind."""
    t = np.arange(1, RUN_LENGTH[kind] + 1)
    return t > FAULT_AFTER[kind]
