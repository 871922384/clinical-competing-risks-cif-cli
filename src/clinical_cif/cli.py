"""``clinical-cif`` command line interface.

Five subcommands mirror the method blocks:

    cif        Aalen-Johansen cumulative incidence, landmarks, risk table, SVG
    gray       Gray (1988) K-sample test
    cause-cox  Cause-specific Cox proportional hazards
    fine-gray  Fine-Gray subdistribution hazard model
    methods    copyable Methods paragraph for a manuscript
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .aalen_johansen import aalen_johansen, step_value
from .formatters import (
    cif_to_json,
    format_cif_csv,
    format_cif_html,
    format_cif_latex,
    format_cif_markdown,
    format_gray_markdown,
    format_methods_paragraph,
    format_model_latex,
    format_model_markdown,
    gray_to_json,
    model_to_json,
)
from .gray_test import gray_test
from .models import fit_cause_specific_cox, fit_fine_gray
from .svg_plots import render_cif_svg


# --------------------------------------------------------------------------
# Data loading.
# --------------------------------------------------------------------------

def _load(path: str, time_col: str, status_col: str) -> list[dict]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [r for r in reader]
    if not rows:
        raise SystemExit(f"error: {path} has no data rows")
    for r in rows:
        r["_time"] = float(r[time_col])
        r["_status"] = int(float(r[status_col]))
    return rows


def _parse_list(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _group_of(row: dict, group_col: Optional[str]) -> str:
    if group_col and group_col in row and row[group_col] != "":
        return str(row[group_col])
    return "All"


# --------------------------------------------------------------------------
# CIF payload.
# --------------------------------------------------------------------------

def _cif_payload(rows, cause, landmarks, conf_level, group_col) -> dict:
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(_group_of(r, group_col), []).append(i)

    payload_groups = []
    for name in sorted(groups):
        idx = groups[name]
        times = [rows[i]["_time"] for i in idx]
        status = [rows[i]["_status"] for i in idx]
        res = aalen_johansen(times, status, conf_level=conf_level)
        curve = res.curve(cause)
        cif_vals = [step_value(curve.times, curve.values, lm) for lm in landmarks]
        lo_vals = [step_value(curve.times, curve.lower, lm) for lm in landmarks]
        hi_vals = [step_value(curve.times, curve.upper, lm) for lm in landmarks]
        se_vals = [step_value(curve.times, curve.se, lm) for lm in landmarks]
        km_vals = [step_value(res.event_times, res.km_complement[cause], lm) for lm in landmarks]
        payload_groups.append(
            {
                "name": name,
                "n": len(idx),
                "n_at_risk": [sum(1 for t in times if t >= lm) for lm in landmarks],
                "cif": cif_vals,
                "lower": lo_vals,
                "upper": hi_vals,
                "se": se_vals,
                "one_minus_km": km_vals,
                "bias": [k - c for k, c in zip(km_vals, cif_vals)],
                "_curve": curve,
                "_times": times,
                "_status": status,
                "_res": res,
            }
        )

    return {
        "cause": cause,
        "conf_level": conf_level,
        "landmarks": landmarks,
        "groups": payload_groups,
    }


def _public(payload: dict) -> dict:
    return {
        "cause": payload["cause"],
        "conf_level": payload["conf_level"],
        "landmarks": payload["landmarks"],
        "groups": [
            {k: v for k, v in g.items() if not k.startswith("_")}
            for g in payload["groups"]
        ],
    }


# --------------------------------------------------------------------------
# SVG assembly.
# --------------------------------------------------------------------------

def _nice_ticks(x_max: float) -> list[int]:
    step = 12 if x_max > 36 else (6 if x_max > 18 else 3)
    ticks = list(range(0, int(math.ceil(x_max)) + 1, step))
    if ticks[-1] < x_max:
        ticks.append(int(math.ceil(x_max)))
    return ticks


def _build_svg(rows, cause, landmarks, conf_level, group_col) -> str:
    payload = _cif_payload(rows, cause, landmarks, conf_level, group_col)
    all_times = [r["_time"] for r in rows]
    x_max = max(6.0, math.ceil(max(all_times)))

    left_groups = []
    y_max = 0.2
    for g in payload["groups"]:
        curve = g["_curve"]
        left_groups.append(
            {
                "name": g["name"] if g["name"] != "All" else "All",
                "times": [round(t, 6) for t in curve.times],
                "cif": [round(v, 6) for v in curve.values],
                "lower": [None if v is None else round(v, 6) for v in curve.lower],
                "upper": [None if v is None else round(v, 6) for v in curve.upper],
                "n_at_risk": g["n_at_risk"],
            }
        )
        for v in curve.upper:
            if v is not None:
                y_max = max(y_max, v)
    y_max = min(1.0, math.ceil((y_max + 0.05) / 0.1) * 0.1)

    annotation: dict = {}
    labels = sorted({g["name"] for g in payload["groups"]})
    if len(labels) >= 2:
        gy = gray_test(all_times, [r["_status"] for r in rows],
                       [_group_of(r, group_col) for r in rows], cause=cause)
        annotation["gray_p"] = gy.pvalue
        try:
            fg = fit_fine_gray(
                all_times, [r["_status"] for r in rows], rows,
                covariates=[group_col or "group"], cause=cause,
            )
            if fg.coefficients:
                coef = fg.coefficients[0]
                annotation["shr"] = coef.hr
                annotation["shr_lower"] = coef.lower
                annotation["shr_upper"] = coef.upper
                annotation["shr_contrast"] = f"{coef.name} (Fine-Gray)"
        except (ValueError, KeyError):
            pass

    # Right panel: pooled stacked incidence.
    overall = aalen_johansen(all_times, [r["_status"] for r in rows], conf_level=conf_level)
    causes = overall.causes
    c1 = overall.curve(cause)
    times = list(c1.times)
    cause1 = list(c1.values)
    if len(causes) >= 2:
        other = [c for c in causes if c != cause][0]
        c2 = overall.curve(other)
        cause2 = [step_value(c2.times, c2.values, t) for t in times]
    else:
        cause2 = [0.0] * len(times)
    km = [step_value(overall.event_times, overall.km_complement[cause], t) for t in times]
    gap_time = min(x_max, 36.0 if x_max >= 36 else round(x_max * 0.75, 1))
    gap = step_value(times, km, gap_time) - step_value(times, cause1, gap_time)

    return render_cif_svg(
        {
            "left": {
                "x_max": x_max,
                "y_max": y_max,
                "x_ticks": _nice_ticks(x_max),
                "landmarks": landmarks,
                "groups": left_groups,
                "annotation": annotation,
            },
            "right": {
                "times": [round(t, 6) for t in times],
                "cause1": [round(v, 6) for v in cause1],
                "cause2": [round(v, 6) for v in cause2],
                "one_minus_km": [round(v, 6) for v in km],
                "gap_time": gap_time,
                "gap": round(gap, 6),
            },
        }
    )


# --------------------------------------------------------------------------
# Subcommand handlers.
# --------------------------------------------------------------------------

def _emit(text: str, out: Optional[str]) -> None:
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def cmd_cif(args) -> int:
    rows = _load(args.csv, args.time_col, args.status_col)
    landmarks = _parse_list(args.landmarks) if args.landmarks else [12.0, 24.0, 36.0]
    payload = _cif_payload(rows, args.cause, landmarks, args.conf, args.group)
    fmt = args.format
    if fmt == "md":
        text = format_cif_markdown(payload)
    elif fmt == "latex":
        text = format_cif_latex(payload)
    elif fmt == "html":
        text = format_cif_html(payload)
    elif fmt == "csv":
        text = format_cif_csv(payload)
    elif fmt == "json":
        text = cif_to_json(_public(payload))
    else:
        raise SystemExit(f"unknown format {fmt!r}")
    _emit(text, args.out)
    if args.svg:
        svg = _build_svg(rows, args.cause, landmarks, args.conf, args.group)
        Path(args.svg).write_text(svg, encoding="utf-8")
        if not args.out:
            sys.stderr.write(f"wrote SVG to {args.svg}\n")
    return 0


def cmd_gray(args) -> int:
    rows = _load(args.csv, args.time_col, args.status_col)
    times = [r["_time"] for r in rows]
    status = [r["_status"] for r in rows]
    labels = [_group_of(r, args.group) for r in rows]
    res = gray_test(times, status, labels, cause=args.cause, rho=args.rho)
    payload = {
        "cause": args.cause,
        "groups": list(res.groups),
        "statistic": res.statistic,
        "df": res.df,
        "pvalue": res.pvalue,
        "rho": args.rho,
    }
    text = gray_to_json(payload) if args.format == "json" else format_gray_markdown(payload)
    _emit(text, args.out)
    return 0


def cmd_methods(args) -> int:
    rows = _load(args.csv, args.time_col, args.status_col)
    landmarks = _parse_list(args.landmarks) if args.landmarks else [12.0, 24.0, 36.0]
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(_group_of(r, args.group), []).append(i)
    group_rows = []
    for name in sorted(groups):
        idx = groups[name]
        statuses = [rows[i]["_status"] for i in idx]
        group_rows.append(
            {
                "name": name,
                "n": len(idx),
                "events": sum(1 for s in statuses if s == args.cause),
                "competing": sum(1 for s in statuses if s != 0 and s != args.cause),
            }
        )
    payload = {
        "cause": args.cause,
        "conf_level": args.conf,
        "landmarks": landmarks,
        "groups": group_rows,
        "covariates": [c.strip() for c in args.covariates.split(",") if c.strip()]
        if args.covariates
        else [],
        "version": __version__,
    }
    if len(group_rows) >= 2:
        gy = gray_test(
            [r["_time"] for r in rows],
            [r["_status"] for r in rows],
            [_group_of(r, args.group) for r in rows],
            cause=args.cause,
        )
        payload["gray"] = {
            "statistic": gy.statistic,
            "df": gy.df,
            "pvalue": gy.pvalue,
        }
    _emit(format_methods_paragraph(payload), args.out)
    return 0


def cmd_model(args, fine_gray: bool) -> int:
    rows = _load(args.csv, args.time_col, args.status_col)
    times = [r["_time"] for r in rows]
    status = [r["_status"] for r in rows]
    covariates = [c.strip() for c in args.covariates.split(",") if c.strip()]
    if fine_gray:
        res = fit_fine_gray(times, status, rows, covariates, cause=args.cause)
    else:
        res = fit_cause_specific_cox(times, status, rows, covariates, cause=args.cause)
    payload = {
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
                "name": c.name,
                "beta": c.beta,
                "se": c.se,
                "z": c.z,
                "p": c.p,
                "hr": c.hr,
                "lower": c.lower,
                "upper": c.upper,
            }
            for c in res.coefficients
        ],
    }
    if args.format == "json":
        text = model_to_json(payload)
    elif args.format == "latex":
        text = format_model_latex(payload)
    else:
        text = format_model_markdown(payload)
    _emit(text, args.out)
    return 0


# --------------------------------------------------------------------------
# Parser.
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-cif",
        description="Clinical competing-risks survival analysis (Aalen-Johansen CIF, "
                    "Gray test, cause-specific Cox, Fine-Gray sHR).",
    )
    parser.add_argument("--version", action="version", version=f"clinical-cif {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("csv", help="input CSV path")
        p.add_argument("--time-col", default="time", help="time column (default: time)")
        p.add_argument("--status-col", default="status", help="status column (default: status)")
        p.add_argument("--cause", type=int, default=1, help="target cause code (default: 1)")
        p.add_argument("--group", default="group", help="group column (default: group)")
        p.add_argument("--out", default=None, help="write output to a file")

    p_cif = sub.add_parser("cif", help="Aalen-Johansen cumulative incidence")
    common(p_cif)
    p_cif.add_argument("--landmarks", default="12,24,36", help="comma-separated landmark times")
    p_cif.add_argument("--conf", type=float, default=0.95, help="confidence level (default: 0.95)")
    p_cif.add_argument("--format", default="md", choices=["md", "latex", "html", "csv", "json"])
    p_cif.add_argument("--svg", default=None, help="write a two-panel SVG figure to this path")
    p_cif.set_defaults(func=cmd_cif)

    p_gray = sub.add_parser("gray", help="Gray (1988) K-sample test")
    common(p_gray)
    p_gray.add_argument("--format", default="md", choices=["md", "json"])
    p_gray.add_argument("--rho", type=float, default=0.0, help="Gray weight power (default: 0)")
    p_gray.set_defaults(func=cmd_gray)

    p_cs = sub.add_parser("cause-cox", help="cause-specific Cox proportional hazards")
    common(p_cs)
    p_cs.add_argument("--covariates", required=True, help="comma-separated covariates")
    p_cs.add_argument("--format", default="md", choices=["md", "latex", "json"])
    p_cs.set_defaults(func=lambda a: cmd_model(a, fine_gray=False))

    p_fg = sub.add_parser("fine-gray", help="Fine-Gray subdistribution hazard model")
    common(p_fg)
    p_fg.add_argument("--covariates", required=True, help="comma-separated covariates")
    p_fg.add_argument("--format", default="md", choices=["md", "latex", "json"])
    p_fg.set_defaults(func=lambda a: cmd_model(a, fine_gray=True))

    p_methods = sub.add_parser("methods", help="copyable Methods paragraph")
    common(p_methods)
    p_methods.add_argument("--landmarks", default="12,24,36", help="comma-separated landmark times")
    p_methods.add_argument("--conf", type=float, default=0.95, help="confidence level (default: 0.95)")
    p_methods.add_argument("--covariates", default=None, help="optional comma-separated covariates")
    p_methods.set_defaults(func=cmd_methods)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
