#!/usr/bin/env python3
"""Generate the 100% synthetic teaching cohort in ``data/demo_competing_risks.csv``.

The cohort is produced deterministically (fixed seed) from a latent competing-
risks model, so the committed CSV and every gallery artifact are reproducible
byte-for-byte.  No real patient data is involved; every row is stamped
``synthetic_demo_only``.

Model (per subject, independent exponential latents):

    cause 1 (target, e.g. cancer death)  rate = 0.018 * exp(0.75 * [group B] + 0.012 * (age - 60) + 0.25 * biomarker)
    cause 2 (competing, e.g. cardiac)    rate = 0.010 * exp(0.010 * (age - 60))
    censoring (administrative)           rate = 0.012

Group B has the higher target-event hazard, and a substantial competing hazard
keeps the 1 - KM over-estimate visibly above the Aalen-Johansen CIF.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

SEED = 20261212
N = 240
OUT = Path(__file__).resolve().parent.parent / "data" / "demo_competing_risks.csv"


def main() -> None:
    rng = random.Random(SEED)
    rows = []
    for i in range(1, N + 1):
        group = "A" if i <= N // 2 else "B"
        age = round(rng.uniform(42.0, 78.0), 1)
        biomarker = round(rng.gauss(0.0, 1.0), 2)

        rate1 = 0.018 * math.exp(
            0.75 * (1.0 if group == "B" else 0.0)
            + 0.012 * (age - 60.0)
            + 0.25 * biomarker
        )
        rate2 = 0.010 * math.exp(0.010 * (age - 60.0))
        rate_c = 0.012

        t1 = rng.expovariate(rate1)
        t2 = rng.expovariate(rate2)
        tc = rng.expovariate(rate_c)

        time = min(t1, t2, tc)
        if time == t1:
            status = 1
        elif time == t2:
            status = 2
        else:
            status = 0

        time = round(min(max(time, 0.1), 60.0), 1)
        rows.append(
            {
                "id": i,
                "time": f"{time:.1f}",
                "status": status,
                "group": group,
                "age": f"{age:.1f}",
                "biomarker": f"{biomarker:.2f}",
                "synthetic_demo_only": "yes",
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["id", "time", "status", "group", "age", "biomarker", "synthetic_demo_only"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} synthetic rows to {OUT}")


if __name__ == "__main__":
    main()
