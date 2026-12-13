"""Zero-dependency, byte-deterministic publication SVG for competing risks.

Two panels:

* **Left** -- Aalen-Johansen CIF step curves for two groups with 95% log-log
  confidence bands, the Gray (1988) p-value and Fine-Gray subdistribution
  hazard ratio, and an aligned *number at risk* table.
* **Right** -- a single-cohort stacked cumulative-incidence plot where target
  events, competing events and event-free survival partition 100%, with the
  naive ``1 - KM`` curve drawn dashed to expose its over-estimate.

Every coordinate and displayed statistic is rounded before it is written, and
no timestamps or hash-ordered values enter the file, so re-rendering the same
input reproduces the same bytes on any platform.
"""

from __future__ import annotations

from html import escape
from typing import Optional, Sequence

__all__ = ["render_cif_svg"]

_W = 1240
_H = 660

_LEFT = dict(x0=92.0, y0=126.0, w=636.0, h=356.0)
_RIGHT = dict(x0=812.0, y0=126.0, w=372.0, h=356.0)

_GROUP_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
_CAUSE1_FILL = "#2a6fbf"
_CAUSE2_FILL = "#e6911e"
_SURV_FILL = "#d7e0ea"
_KM_DASH = "#b22222"


def _f(x: float) -> str:
    return f"{x:.2f}"


def _q(x: Optional[float], default: float = 0.0) -> float:
    if x is None:
        return default
    return round(float(x), 6)


def _step_points(
    times: Sequence[float],
    values: Sequence[float],
    xmap,
    ymap,
    x_max: float,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    prev_t = 0.0
    prev_v = 0.0
    pts.append((xmap(prev_t), ymap(prev_v)))
    for t, v in zip(times, values):
        t = min(_q(t), x_max)
        v = _q(v)
        if t > prev_t:
            pts.append((xmap(t), ymap(prev_v)))
        pts.append((xmap(t), ymap(v)))
        prev_t = t
        prev_v = v
    pts.append((xmap(x_max), ymap(prev_v)))
    return pts


def _path(pts: Sequence[tuple[float, float]]) -> str:
    if not pts:
        return ""
    chunks = [f"M {_f(pts[0][0])} {_f(pts[0][1])}"]
    for x, y in pts[1:]:
        chunks.append(f"L {_f(x)} {_f(y)}")
    return " ".join(chunks)


def _band_path(
    times: Sequence[float],
    lower: Sequence[Optional[float]],
    upper: Sequence[Optional[float]],
    xmap,
    ymap,
    x_max: float,
) -> str:
    up = _step_points(times, [1.0 if u is None else u for u in upper], xmap, ymap, x_max)
    lo = _step_points(times, [0.0 if l is None else l for l in lower], xmap, ymap, x_max)
    if not up:
        return ""
    parts = [f"M {_f(up[0][0])} {_f(up[0][1])}"]
    for x, y in up[1:]:
        parts.append(f"L {_f(x)} {_f(y)}")
    for x, y in reversed(lo):
        parts.append(f"L {_f(x)} {_f(y)}")
    parts.append("Z")
    return " ".join(parts)


def _axes(panel, x_max, y_max, y_ticks, x_ticks, x_label, y_label, title):
    x0, y0, w, h = panel["x0"], panel["y0"], panel["w"], panel["h"]
    out = []

    def xmap(t):
        return x0 + (t / x_max) * w if x_max > 0 else x0

    def ymap(v):
        return y0 + h - (v / y_max) * h if y_max > 0 else y0 + h

    out.append(
        f'<rect x="{_f(x0)}" y="{_f(y0)}" width="{_f(w)}" height="{_f(h)}" '
        f'fill="#ffffff" stroke="#c9d2dc" stroke-width="1"/>'
    )
    for v in y_ticks:
        y = ymap(v)
        out.append(
            f'<line x1="{_f(x0)}" y1="{_f(y)}" x2="{_f(x0 + w)}" y2="{_f(y)}" '
            f'stroke="#eef1f4" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{_f(x0 - 10)}" y="{_f(y + 3.5)}" text-anchor="end" '
            f'font-size="10.5" fill="#5b6673">{escape(_fmt_tick(v))}</text>'
        )
    for t in x_ticks:
        x = xmap(t)
        out.append(
            f'<line x1="{_f(x)}" y1="{_f(y0 + h)}" x2="{_f(x)}" y2="{_f(y0 + h + 5)}" '
            f'stroke="#8a94a0" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{_f(x)}" y="{_f(y0 + h + 18)}" text-anchor="middle" '
            f'font-size="10.5" fill="#5b6673">{escape(_fmt_tick(t))}</text>'
        )
    out.append(
        f'<text x="{_f(x0 + w / 2)}" y="{_f(y0 + h + 40)}" text-anchor="middle" '
        f'font-size="11.5" fill="#3a4450">{escape(x_label)}</text>'
    )
    out.append(
        f'<text x="{_f(x0 - 52)}" y="{_f(y0 + h / 2)}" text-anchor="middle" '
        f'font-size="11.5" fill="#3a4450" transform="rotate(-90 {_f(x0 - 52)} {_f(y0 + h / 2)})">'
        f"{escape(y_label)}</text>"
    )
    out.append(
        f'<text x="{_f(x0 + w / 2)}" y="{_f(y0 - 14)}" text-anchor="middle" '
        f'font-size="12.5" font-weight="600" fill="#243040">{escape(title)}</text>'
    )
    return out, xmap, ymap


def _fmt_tick(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.2f}"


def render_cif_svg(payload: dict) -> str:
    """Render the complete two-panel SVG from a prepared payload.

    ``payload`` holds a ``left`` panel (group CIF curves, log-log bands, the
    number-at-risk table and an optional Gray/sHR annotation) and a ``right``
    panel (stacked cause-1, competing and event-free shares with the naive
    ``1 - KM`` overlay).  All coordinates are snapped to six decimals and then
    formatted to two, so the returned string is byte-stable.
    """
    left = payload["left"]
    right = payload["right"]

    x_max = float(left["x_max"])
    y_max = float(left["y_max"])
    y_ticks = [round(0.2 * i, 10) for i in range(int(round(y_max / 0.2)) + 1)]
    if y_ticks[-1] < y_max - 1e-9:
        y_ticks.append(round(y_max, 10))
    x_ticks = list(left["x_ticks"])

    elem = []
    elem.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_W}" height="{_H}" '
        f'viewBox="0 0 {_W} {_H}" font-family="Helvetica, Arial, sans-serif">'
    )
    elem.append(f'<rect x="0" y="0" width="{_W}" height="{_H}" fill="#ffffff"/>')
    elem.append(
        f'<text x="92" y="44" font-size="21" font-weight="700" fill="#1c2530">'
        "Competing risks: Aalen–Johansen CIF versus the naive 1 − KM</text>"
    )
    elem.append(
        f'<text x="92" y="70" font-size="12" fill="#66707c">'
        "Synthetic teaching cohort · zero-dependency renderer · 95% log-log bands</text>"
    )

    # ---- Left panel: group CIF curves -------------------------------------
    axes, xmap, ymap = _axes(
        _LEFT, x_max, y_max, y_ticks, x_ticks,
        "Time since diagnosis (months)", "Cumulative incidence",
        "Cause-1 CIF by group",
    )
    elem.extend(axes)

    for idx, g in enumerate(left["groups"]):
        color = _GROUP_COLORS[idx % len(_GROUP_COLORS)]
        band = _band_path(g["times"], g["lower"], g["upper"], xmap, ymap, x_max)
        if band:
            elem.append(f'<path d="{band}" fill="{color}" fill-opacity="0.12" stroke="none"/>')
        pts = _step_points(g["times"], g["cif"], xmap, ymap, x_max)
        elem.append(
            f'<path d="{_path(pts)}" fill="none" stroke="{color}" stroke-width="2.4"/>'
        )

    # Legend.
    lx, ly = _LEFT["x0"] + 14, _LEFT["y0"] + 16
    for idx, g in enumerate(left["groups"]):
        color = _GROUP_COLORS[idx % len(_GROUP_COLORS)]
        elem.append(
            f'<line x1="{_f(lx)}" y1="{_f(ly)}" x2="{_f(lx + 22)}" y2="{_f(ly)}" '
            f'stroke="{color}" stroke-width="2.6"/>'
        )
        elem.append(
            f'<text x="{_f(lx + 28)}" y="{_f(ly + 4)}" font-size="11" fill="#3a4450">'
            f'{escape(g["name"])}</text>'
        )
        ly += 18

    # Annotation box (Gray p / sHR).
    ann = left.get("annotation", {})
    box_lines = []
    if ann.get("gray_p") is not None:
        box_lines.append(f"Gray test p = {_fmt_p(ann['gray_p'])}")
    if ann.get("shr") is not None:
        box_lines.append(
            f"sHR = {ann['shr']:.2f} ({ann.get('shr_lower', float('nan')):.2f}–"
            f"{ann.get('shr_upper', float('nan')):.2f})"
        )
    if ann.get("shr_contrast"):
        box_lines.append(ann["shr_contrast"])
    if box_lines:
        bw = 214.0
        bx = _LEFT["x0"] + _LEFT["w"] - bw - 12
        by = _LEFT["y0"] + 12
        bh = 18.0 * len(box_lines) + 14
        elem.append(
            f'<rect x="{_f(bx)}" y="{_f(by)}" width="{_f(bw)}" height="{_f(bh)}" rx="6" '
            f'fill="#f7f9fb" stroke="#d5dee7"/>'
        )
        for i, line in enumerate(box_lines):
            weight = "600" if i == 0 else "400"
            elem.append(
                f'<text x="{_f(bx + 10)}" y="{_f(by + 20 + i * 18)}" font-size="11" '
                f'font-weight="{weight}" fill="#243040">{escape(line)}</text>'
            )

    # Risk table.
    landmarks = list(left["landmarks"])
    ty = _LEFT["y0"] + _LEFT["h"] + 64
    elem.append(
        f'<text x="{_f(_LEFT["x0"])}" y="{_f(ty - 10)}" font-size="11" font-weight="600" '
        'fill="#243040">Number at risk</text>'
    )
    for t in landmarks:
        x = xmap(t)
        elem.append(
            f'<text x="{_f(x)}" y="{_f(ty + 10)}" text-anchor="middle" font-size="10" '
            f'fill="#5b6673">{escape(_fmt_tick(t))}</text>'
        )
    for idx, g in enumerate(left["groups"]):
        row_y = ty + 30 + idx * 18
        color = _GROUP_COLORS[idx % len(_GROUP_COLORS)]
        elem.append(
            f'<text x="{_f(_LEFT["x0"] - 18)}" y="{_f(row_y)}" text-anchor="end" '
            f'font-size="10.5" font-weight="600" fill="{color}">{escape(g["name"])}</text>'
        )
        for t, n in zip(landmarks, g["n_at_risk"]):
            elem.append(
                f'<text x="{_f(xmap(t))}" y="{_f(row_y)}" text-anchor="middle" '
                f'font-size="10.5" fill="#3a4450">{int(n)}</text>'
            )

    # ---- Right panel: stacked cumulative incidence ------------------------
    r_y_max = 1.0
    r_axes, rxmap, rymap = _axes(
        _RIGHT, x_max, r_y_max, [0.0, 0.25, 0.5, 0.75, 1.0], x_ticks,
        "Time since diagnosis (months)", "Probability",
        "Stacked outcomes (single cohort)",
    )
    elem.extend(r_axes)

    times = right["times"]
    cause1 = right["cause1"]
    cause2 = right["cause2"]
    km = right["one_minus_km"]

    def area(top_values, bottom_values, fill):
        top = _step_points(times, top_values, rxmap, rymap, x_max)
        bottom = _step_points(times, bottom_values, rxmap, rymap, x_max)
        parts = [f"M {_f(top[0][0])} {_f(top[0][1])}"]
        for x, y in top[1:]:
            parts.append(f"L {_f(x)} {_f(y)}")
        for x, y in reversed(bottom):
            parts.append(f"L {_f(x)} {_f(y)}")
        parts.append("Z")
        return f'<path d="{" ".join(parts)}" fill="{fill}" stroke="none"/>'

    zeros = [0.0] * len(times)
    # Event-free region: from CIF1+CIF2 (=1-S) up to 1.
    combined = [min(1.0, _q(a) + _q(b)) for a, b in zip(cause1, cause2)]
    ones = [1.0] * len(times)
    elem.append(area(ones, combined, _SURV_FILL))
    # Cause 2 region: from CIF1 up to CIF1+CIF2.
    elem.append(area(combined, cause1, _CAUSE2_FILL))
    # Cause 1 region: from 0 up to CIF1.
    elem.append(area(cause1, zeros, _CAUSE1_FILL))

    # Boundaries and the 1 - KM over-estimate.
    c1_pts = _step_points(times, cause1, rxmap, rymap, x_max)
    elem.append(
        f'<path d="{_path(c1_pts)}" fill="none" stroke="#123b6b" stroke-width="2"/>'
    )
    km_pts = _step_points(times, km, rxmap, rymap, x_max)
    elem.append(
        f'<path d="{_path(km_pts)}" fill="none" stroke="{_KM_DASH}" stroke-width="2" '
        f'stroke-dasharray="6 4"/>'
    )

    gap_t = right.get("gap_time", x_max * 0.7)
    gap_val = right.get("gap")
    if gap_val is not None:
        # vertical bracket at gap_time from CIF1 to 1-KM
        def at(seq):
            val = 0.0
            for t, v in zip(times, seq):
                if t <= gap_t:
                    val = _q(v)
                else:
                    break
            return val

        y_low = rymap(at(cause1))
        y_high = rymap(at(km))
        gx = rxmap(gap_t)
        elem.append(
            f'<line x1="{_f(gx)}" y1="{_f(y_low)}" x2="{_f(gx)}" y2="{_f(y_high)}" '
            f'stroke="{_KM_DASH}" stroke-width="2"/>'
        )
        # Label sits left of the bracket on a translucent white plate so it is
        # legible over any stacked fill.
        label = f"1−KM − CIF = +{gap_val:.3f}"
        mid_y = (y_low + y_high) / 2.0
        plate_w = 152.0
        elem.append(
            f'<rect x="{_f(gx - plate_w - 6)}" y="{_f(mid_y - 9)}" width="{_f(plate_w)}" '
            f'height="16" rx="3" fill="#ffffff" fill-opacity="0.86"/>'
        )
        elem.append(
            f'<text x="{_f(gx - 12)}" y="{_f(mid_y + 3.5)}" text-anchor="end" '
            f'font-size="10.5" fill="{_KM_DASH}">{escape(label)}</text>'
        )

    # Right legend.
    rx, ry = _RIGHT["x0"] + 14, _RIGHT["y0"] + 16
    legend = [
        (_CAUSE1_FILL, "Cause-1 events"),
        (_CAUSE2_FILL, "Competing events"),
        (_SURV_FILL, "Event-free"),
        (_KM_DASH, "Naive 1 − KM"),
    ]
    for color, label in legend:
        elem.append(
            f'<rect x="{_f(rx)}" y="{_f(ry - 8)}" width="14" height="10" fill="{color}" '
            f'stroke="#b9c2cc" stroke-width="0.5"/>'
        )
        elem.append(
            f'<text x="{_f(rx + 20)}" y="{_f(ry + 1)}" font-size="10.5" fill="#3a4450">'
            f"{escape(label)}</text>"
        )
        ry += 17

    # ---- Footnote ---------------------------------------------------------
    elem.append(
        f'<line x1="92" y1="626" x2="{_W - 50}" y2="626" stroke="#d5dee7" stroke-width="1"/>'
    )
    elem.append(
        f'<text x="92" y="644" font-size="10.5" fill="#77828e">'
        "Synthetic data (synthetic_demo_only) for clinical-research methodology; "
        "not diagnostic or prognostic guidance.</text>"
    )
    elem.append(
        f'<text x="{_W - 50}" y="644" text-anchor="end" font-size="10.5" fill="#77828e">'
        "clinical-competing-risks-cif-cli</text>"
    )

    elem.append("</svg>")
    return "\n".join(elem) + "\n"


def _fmt_p(p: float) -> str:
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"
