"""Shared fixtures and helpers for the clinical_cif test-suite.

Kept deliberately dependency-free: the tests use only unittest and the
standard library, exactly like the package they exercise.
"""

from __future__ import annotations

import csv
import functools
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data" / "demo_competing_risks.csv"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RSCRIPT = shutil.which("Rscript")
R_VERIFY = ROOT / "tests" / "r_verify.R"


def load_demo():
    """Return (rows, time, status, group) for the synthetic demo cohort."""
    with open(DATA, newline="") as fh:
        rows = list(csv.DictReader(fh))
    time = [float(r["time"]) for r in rows]
    status = [int(r["status"]) for r in rows]
    group = [r["group"] for r in rows]
    return rows, time, status, group


def subset(time, status, keep):
    idx = [i for i, flag in enumerate(keep) if flag]
    return [time[i] for i in idx], [status[i] for i in idx]


def write_csv(path: Path, header, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def run_cli(args, timeout=180):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "clinical_cif.cli", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


@functools.lru_cache(maxsize=1)
def r_values():
    """Run tests/r_verify.R once and parse its KEY = value output."""
    if not RSCRIPT:
        return None
    proc = subprocess.run(
        [RSCRIPT, str(R_VERIFY), str(DATA)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"r_verify.R failed:\n{proc.stdout}\n{proc.stderr}")
    values = {}
    for line in proc.stdout.splitlines():
        if " = " not in line:
            continue
        key, val = line.split(" = ", 1)
        key, val = key.strip(), val.strip()
        try:
            values[key] = float(val)
        except ValueError:
            values[key] = val
    return values


def simulated_cohort(n=800, seed=7, beta=0.7, competing_scale=0.6):
    """Deterministic two-cause exponential cohort with one binary covariate."""
    rng = random.Random(seed)
    time, status, rows = [], [], []
    for i in range(n):
        x = 0.0 if i % 2 == 0 else 1.0
        rate1 = 0.05 * (2.718281828459045 ** (beta * x))
        rate2 = 0.05 * competing_scale
        t1 = rng.expovariate(rate1)
        t2 = rng.expovariate(rate2)
        c = rng.expovariate(0.02)
        if t1 <= t2 and t1 <= c:
            t, s = t1, 1
        elif t2 < t1 and t2 <= c:
            t, s = t2, 2
        else:
            t, s = c, 0
        time.append(t)
        status.append(s)
        rows.append({"time": t, "status": s, "x": x})
    return rows, time, status


def add_cases(cls, cases):
    """Attach (name, function) pairs as individual unittest methods."""
    for name, func in cases:
        func.__name__ = f"test_{name}"
        setattr(cls, func.__name__, func)
    return cls


def make_case(name, assertion):
    """Wrap a zero-argument assertion as a unittest method."""
    def method(self):
        assertion()
    method.__name__ = f"test_{name}"
    return method
