"""Render statistical results as Markdown, LaTeX, Word-friendly HTML, CSV or JSON.

The functions take plain dictionaries assembled by the CLI so that the same
tables can be emitted in every format without a template engine.  All floats
that reach JSON pass through :func:`clinical_cif.stats_math.quantize` so exported
artifacts stay byte-identical across platforms.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Optional

from .stats_math import quantize

__all__ = [
    "format_cif_markdown",
    "format_cif_latex",
    "format_cif_html",
    "format_cif_csv",
    "cif_to_json",
    "format_gray_markdown",
    "gray_to_json",
    "format_model_markdown",
    "format_model_latex",
    "model_to_json",
    "format_methods_paragraph",
]


def _num(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def _pval(p: Optional[float]) -> str:
    if p is None or p != p:
        return "NA"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def _ci(lower: Optional[float], upper: Optional[float], digits: int = 3) -> str:
    return f"{_num(lower, digits)}–{_num(upper, digits)}"


# --------------------------------------------------------------------------
# JSON (deterministic).
# --------------------------------------------------------------------------

def _json_ready(obj: Any, sig: int = 12) -> Any:
    if isinstance(obj, dict):
        return {k: _json_ready(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v, sig) for v in obj]
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return quantize(obj, sig)
    return obj


def _dump_json(payload: dict) -> str:
    return json.dumps(_json_ready(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------
# CIF landmark tables.
# --------------------------------------------------------------------------

def _cif_rows(payload: dict) -> list[list[str]]:
    rows = []
    for group in payload["groups"]:
        for i, lm in enumerate(payload["landmarks"]):
            rows.append(
                [
                    group["name"],
                    _num(lm, 0),
                    str(group["n_at_risk"][i]),
                    _num(group["cif"][i], 4),
                    _ci(group["lower"][i], group["upper"][i], 4),
                    _num(group["se"][i], 4),
                    _num(group["one_minus_km"][i], 4),
                    _num(group["bias"][i], 4),
                ]
            )
    return rows


def format_cif_markdown(payload: dict) -> str:
    cause = payload["cause"]
    lines = [f"### Cumulative incidence of cause {cause} (Aalen-Johansen)", ""]
    lines.append(
        "| Group | Time | N at risk | CIF | "
        f"{int(payload['conf_level'] * 100)}% CI (log-log) | SE | 1 − KM | Bias (1 − KM − CIF) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in _cif_rows(payload):
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append(
        "*CIF from the Aalen-Johansen estimator; SE from the Aalen (1978) "
        "influence-function variance; intervals by the complementary log-log "
        "transform.  Bias columns show the over-estimate from treating "
        "competing events as censoring.*"
    )
    return "\n".join(lines) + "\n"


def format_cif_latex(payload: dict) -> str:
    cause = payload["cause"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Aalen-Johansen cumulative incidence of cause %d.}" % cause,
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Group & Time & $n$ at risk & CIF & CI & SE & $1-\hat S_{KM}$ & Bias \\",
        r"\midrule",
    ]
    for row in _cif_rows(payload):
        safe = [r.replace("–", "--").replace("%", r"\%") for r in row]
        lines.append(" & ".join(safe) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def format_cif_html(payload: dict) -> str:
    cause = payload["cause"]
    head = [
        "Group", "Time", "N at risk", "CIF", "95% CI", "SE", "1 − KM", "Bias",
    ]
    out = [
        f"<h3>Cumulative incidence of cause {cause} (Aalen-Johansen)</h3>",
        '<table border="1" cellspacing="0" cellpadding="4" '
        'style="border-collapse:collapse;font-family:Calibri,Arial,sans-serif;font-size:11pt">',
        "<thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead>",
        "<tbody>",
    ]
    for row in _cif_rows(payload):
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out += ["</tbody></table>"]
    return "\n".join(out) + "\n"


def format_cif_csv(payload: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["group", "time", "n_at_risk", "cif", "ci_lower", "ci_upper", "se", "one_minus_km", "bias"]
    )
    for group in payload["groups"]:
        for i, lm in enumerate(payload["landmarks"]):
            writer.writerow(
                [
                    group["name"],
                    lm,
                    group["n_at_risk"][i],
                    f"{group['cif'][i]:.6f}",
                    "" if group["lower"][i] is None else f"{group['lower'][i]:.6f}",
                    "" if group["upper"][i] is None else f"{group['upper'][i]:.6f}",
                    f"{group['se'][i]:.6f}",
                    f"{group['one_minus_km'][i]:.6f}",
                    f"{group['bias'][i]:.6f}",
                ]
            )
    return buf.getvalue()


def cif_to_json(payload: dict) -> str:
    return _dump_json(payload)


# --------------------------------------------------------------------------
# Gray test.
# --------------------------------------------------------------------------

def format_gray_markdown(payload: dict) -> str:
    lines = [
        f"### Gray (1988) test for cause {payload['cause']}",
        "",
        "| Test | Groups | χ² | df | p |",
        "|---|---|---:|---:|---:|",
        f"| Gray's K-sample | {', '.join(payload['groups'])} | "
        f"{payload['statistic']:.4f} | {payload['df']} | {_pval(payload['pvalue'])} |",
        "",
        "*Subdistribution-hazard score test (ρ = "
        f"{payload['rho']}).  With no competing events this reduces exactly to the "
        "Mantel-Haenszel log-rank test.*",
    ]
    return "\n".join(lines) + "\n"


def gray_to_json(payload: dict) -> str:
    return _dump_json(payload)


# --------------------------------------------------------------------------
# Regression models (cause-specific Cox and Fine-Gray).
# --------------------------------------------------------------------------

def format_model_markdown(payload: dict) -> str:
    label = "Cause-specific Cox (csHR)" if payload["model"] == "cause-specific-cox" else "Fine-Gray (sHR)"
    lines = [
        f"### {label}, cause {payload['cause']}",
        "",
        f"n = {payload['n']}, events = {payload['events']}, "
        f"log-likelihood = {payload['loglik']:.4f}, "
        f"{'converged' if payload['converged'] else 'not converged'} "
        f"({payload['iterations']} iterations)",
        "",
        "| Term | β | SE | HR (95% CI) | z | p |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for c in payload["coefficients"]:
        lines.append(
            f"| {c['name']} | {_num(c['beta'], 4)} | {_num(c['se'], 4)} | "
            f"{_num(c['hr'], 3)} ({_ci(c['lower'], c['upper'])}) | "
            f"{_num(c['z'], 3)} | {_pval(c['p'])} |"
        )
    return "\n".join(lines) + "\n"


def format_model_latex(payload: dict) -> str:
    label = "Cause-specific Cox" if payload["model"] == "cause-specific-cox" else "Fine-Gray"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{%s regression, cause %d.}" % (label, payload["cause"]),
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Term & $\beta$ & SE & HR (95\% CI) & $z$ & $p$ \\",
        r"\midrule",
    ]
    for c in payload["coefficients"]:
        ci = _ci(c["lower"], c["upper"]).replace("–", "--")
        lines.append(
            f"{c['name']} & {_num(c['beta'], 4)} & {_num(c['se'], 4)} & "
            f"{_num(c['hr'], 3)} ({ci}) & {_num(c['z'], 3)} & {_pval(c['p'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def model_to_json(payload: dict) -> str:
    return _dump_json(payload)


# --------------------------------------------------------------------------
# Copyable Methods paragraph.
# --------------------------------------------------------------------------

def format_methods_paragraph(payload: dict) -> str:
    """Plain-text Methods paragraph that can be pasted into a manuscript.

    The paragraph states the estimator, the variance/interval convention, the
    group comparison, the regression model and the software version.  Optional
    Gray and Fine-Gray results are inserted only when they were computed, so
    the same function serves a single-cohort and a two-group analysis.
    """
    cause = payload["cause"]
    landmarks = payload.get("landmarks", [])
    conf = int(round(payload.get("conf_level", 0.95) * 100))
    groups = payload.get("groups", [])
    total = sum(g["n"] for g in groups)

    parts = [
        f"Competing-risks analysis included {total} subjects"
        + (
            " (" + ", ".join(f"{g['name']}: n = {g['n']}" for g in groups) + ")"
            if groups
            else ""
        )
        + f". The cumulative incidence of cause {cause} was estimated with the "
        "Aalen-Johansen estimator; standard errors used the Aalen (1978) "
        "influence-function variance and "
        f"{conf}% confidence intervals used the complementary log-log "
        "transformation."
    ]

    if len(groups) >= 2:
        parts.append(
            "Cumulative incidence functions were compared across groups with "
            "Gray's (1988) K-sample test on the subdistribution hazard."
        )
        gray = payload.get("gray")
        if gray:
            parts.append(
                f"Gray's test gave chi-square = {gray['statistic']:.4f} "
                f"on {gray['df']} degree{'s' if gray['df'] != 1 else ''} of "
                f"freedom (p = {_pval(gray['pvalue'])})."
            )

    if payload.get("covariates"):
        cov = ", ".join(payload["covariates"])
        parts.append(
            "The subdistribution hazard was modelled with Fine-Gray (1999) "
            "proportional subdistribution hazards regression using "
            "inverse-probability-of-censoring weights and Breslow ties, with "
            f"covariates {cov}; associations are reported as subdistribution "
            "hazard ratios (sHR) with 95% Wald confidence intervals, and "
            "cause-specific Cox models treat competing events as censoring."
        )

    if landmarks:
        formatted = ", ".join(f"{lm:g}" for lm in landmarks)
        parts.append(
            f"Numbers at risk are reported at {formatted} "
            f"time unit{'s' if len(landmarks) != 1 else ''}."
        )

    parts.append(
        f"Analyses were performed with clinical-cif "
        f"{payload.get('version', '1.0.0')} in Python 3.10+ with no "
        "third-party runtime dependencies."
    )
    return " ".join(parts) + "\n"
