#!/usr/bin/env python3
"""Render the committed gallery artifacts from the synthetic demo cohort.

Produces, deterministically:

    gallery/cif_curve_demo.svg    two-panel Aalen-Johansen / stacked figure
    gallery/cif_summary_demo.md   the headline tables in Markdown

Run from anywhere with the package importable (``PYTHONPATH=src`` or an
installed wheel).  Byte-for-byte stability is asserted in CI.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from clinical_cif.cli import _build_svg, _cif_payload, _load  # noqa: E402
from clinical_cif.formatters import (  # noqa: E402
    format_cif_markdown,
    format_gray_markdown,
    format_methods_paragraph,
    format_model_markdown,
)
from clinical_cif.gray_test import gray_test  # noqa: E402
from clinical_cif.models import fit_cause_specific_cox, fit_fine_gray  # noqa: E402

DATA = ROOT / "data" / "demo_competing_risks.csv"
GALLERY = ROOT / "gallery"
LANDMARKS = [12.0, 24.0, 36.0]


def main() -> None:
    rows = _load(str(DATA), "time", "status")
    times = [r["_time"] for r in rows]
    status = [r["_status"] for r in rows]
    groups = [str(r["group"]) for r in rows]

    cif_payload = _cif_payload(rows, 1, LANDMARKS, 0.95, "group")
    svg = _build_svg(rows, 1, LANDMARKS, 0.95, "group")

    GALLERY.mkdir(parents=True, exist_ok=True)
    (GALLERY / "cif_curve_demo.svg").write_text(svg, encoding="utf-8")

    gy = gray_test(times, status, groups, cause=1)
    gray_payload = {
        "cause": 1,
        "groups": list(gy.groups),
        "statistic": gy.statistic,
        "df": gy.df,
        "pvalue": gy.pvalue,
        "rho": 0.0,
    }

    cs = fit_cause_specific_cox(times, status, rows, ["age", "biomarker"], cause=1)
    fg = fit_fine_gray(times, status, rows, ["age", "biomarker"], cause=1)

    def model_payload(res):
        return {
            "model": res.model,
            "cause": res.cause,
            "n": res.n,
            "events": res.events,
            "loglik": res.loglik,
            "loglik_null": res.loglik_null,
            "iterations": res.iterations,
            "converged": res.converged,
            "coefficients": [
                {
                    "name": c.name, "beta": c.beta, "se": c.se, "z": c.z,
                    "p": c.p, "hr": c.hr, "lower": c.lower, "upper": c.upper,
                }
                for c in res.coefficients
            ],
        }

    parts = [
        "# Competing-risks demo summary",
        "",
        "*Generated from `data/demo_competing_risks.csv` (100% synthetic, "
        "`synthetic_demo_only`).  Methods illustration only; not clinical advice.*",
        "",
        "![Aalen-Johansen CIF and stacked incidence](cif_curve_demo.svg)",
        "",
        "## Methods paragraph (copyable)",
        "",
        format_methods_paragraph(
            {
                "cause": 1,
                "conf_level": 0.95,
                "landmarks": LANDMARKS,
                "groups": [
                    {
                        "name": name,
                        "n": sum(1 for r in rows if str(r["group"]) == name),
                    }
                    for name in sorted({str(r["group"]) for r in rows})
                ],
                "covariates": ["age", "biomarker"],
                "gray": {
                    "statistic": gy.statistic,
                    "df": gy.df,
                    "pvalue": gy.pvalue,
                },
            }
        ).strip(),
        "",
        "## Cumulative incidence (Aalen-Johansen)",
        "",
        format_cif_markdown(cif_payload).strip(),
        "",
        "## Gray (1988) test",
        "",
        format_gray_markdown(gray_payload).strip(),
        "",
        "## Cause-specific Cox",
        "",
        format_model_markdown(model_payload(cs)).strip(),
        "",
        "## Fine-Gray subdistribution hazard",
        "",
        format_model_markdown(model_payload(fg)).strip(),
        "",
    ]
    (GALLERY / "cif_summary_demo.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("wrote gallery/cif_curve_demo.svg and gallery/cif_summary_demo.md")


if __name__ == "__main__":
    main()
