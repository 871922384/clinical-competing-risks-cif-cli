"""Deterministic SVG renderer: structure, snapping, escaping, stability."""

from __future__ import annotations

import re
import unittest
import xml.dom.minidom
from pathlib import Path

from _support import DATA, ROOT, load_demo, run_cli

from clinical_cif.cli import _build_svg, _load, _nice_ticks
from clinical_cif.svg_plots import _f, _fmt_p, _fmt_tick, _path, _q, _step_points, render_cif_svg

GALLERY_SVG = ROOT / "gallery" / "cif_curve_demo.svg"


def minimal_payload(value=0.123456789, gap=0.076543211):
    return {
        "left": {
            "x_max": 40.0,
            "y_max": 0.5,
            "x_ticks": [0, 20, 40],
            "landmarks": [12.0, 24.0],
            "groups": [
                {
                    "name": "A",
                    "times": [5.0, 10.0],
                    "cif": [value, value + 0.1],
                    "lower": [0.05, 0.1],
                    "upper": [0.2, 0.3],
                    "n_at_risk": [10, 5],
                }
            ],
            "annotation": {},
        },
        "right": {
            "times": [5.0, 10.0],
            "cause1": [value, value + 0.1],
            "cause2": [0.0, 0.05],
            "one_minus_km": [0.2, 0.3],
            "gap_time": 10.0,
            "gap": gap,
        },
    }


class TestCommittedSvg(unittest.TestCase):
    def test_well_formed(self):
        doc = xml.dom.minidom.parseString(GALLERY_SVG.read_text(encoding="utf-8"))
        self.assertEqual(doc.documentElement.tagName, "svg")

    def test_dimensions(self):
        doc = xml.dom.minidom.parseString(GALLERY_SVG.read_text(encoding="utf-8"))
        self.assertEqual(doc.documentElement.getAttribute("width"), "1240")
        self.assertEqual(doc.documentElement.getAttribute("height"), "660")

    def test_viewbox(self):
        text = GALLERY_SVG.read_text(encoding="utf-8")
        self.assertIn('viewBox="0 0 1240 660"', text)

    def test_risk_table_label(self):
        self.assertIn("Number at risk", GALLERY_SVG.read_text(encoding="utf-8"))

    def test_gray_annotation(self):
        self.assertIn("Gray test p", GALLERY_SVG.read_text(encoding="utf-8"))

    def test_shr_annotation(self):
        self.assertIn("sHR =", GALLERY_SVG.read_text(encoding="utf-8"))

    def test_naive_km_legend(self):
        self.assertIn("Naive 1 − KM", GALLERY_SVG.read_text(encoding="utf-8"))

    def test_event_legend(self):
        text = GALLERY_SVG.read_text(encoding="utf-8")
        self.assertIn("Cause-1 events", text)
        self.assertIn("Competing events", text)
        self.assertIn("Event-free", text)

    def test_disclaimer(self):
        self.assertIn("not diagnostic or prognostic guidance", GALLERY_SVG.read_text(encoding="utf-8"))

    def test_no_timestamp(self):
        text = GALLERY_SVG.read_text(encoding="utf-8")
        self.assertNotRegex(text, r"\b20\d\d-\d\d-\d\d\b")

    def test_trailing_newline(self):
        self.assertTrue(GALLERY_SVG.read_bytes().endswith(b"</svg>\n"))

    def test_coordinate_precision(self):
        text = GALLERY_SVG.read_text(encoding="utf-8")
        for attr in ("x", "y", "x1", "y1", "x2", "y2", "width", "height"):
            for value in re.findall(rf'\b{attr}="(-?\d+\.\d+)"', text):
                self.assertLessEqual(len(value.split(".")[1]), 2, (attr, value))

    def test_path_precision(self):
        text = GALLERY_SVG.read_text(encoding="utf-8")
        for d in re.findall(r'\bd="([^"]+)"', text):
            for value in re.findall(r"-?\d+\.\d+", d):
                self.assertLessEqual(len(value.split(".")[1]), 2)

    def test_contains_n_at_risk_numbers(self):
        text = GALLERY_SVG.read_text(encoding="utf-8")
        self.assertIn(">78<", text)
        self.assertIn(">59<", text)


class TestDeterminism(unittest.TestCase):
    def test_render_twice_identical(self):
        rows = _load(str(DATA), "time", "status")
        a = _build_svg(rows, 1, [12.0, 24.0, 36.0], 0.95, "group")
        b = _build_svg(rows, 1, [12.0, 24.0, 36.0], 0.95, "group")
        self.assertEqual(a, b)

    def test_matches_committed_gallery(self):
        rows = _load(str(DATA), "time", "status")
        svg = _build_svg(rows, 1, [12.0, 24.0, 36.0], 0.95, "group")
        self.assertEqual(svg, GALLERY_SVG.read_text(encoding="utf-8"))

    def test_six_decimal_snapping(self):
        # Differences below the 6th decimal must not change a single byte.
        a = render_cif_svg(minimal_payload(value=0.123456789))
        b = render_cif_svg(minimal_payload(value=0.123456734))
        self.assertEqual(a, b)

    def test_large_change_changes_output(self):
        a = render_cif_svg(minimal_payload(value=0.1))
        b = render_cif_svg(minimal_payload(value=0.4))
        self.assertNotEqual(a, b)

    def test_no_nondeterministic_attributes(self):
        text = render_cif_svg(minimal_payload())
        self.assertNotIn("timestamp", text.lower())
        self.assertNotIn("generated", text.lower())


class TestHelpers(unittest.TestCase):
    def test_q_rounds_to_six(self):
        self.assertEqual(_q(0.123456789), 0.123457)

    def test_q_none_is_zero(self):
        self.assertEqual(_q(None), 0.0)

    def test_f_two_decimals(self):
        self.assertEqual(_f(1.0 / 3.0), "0.33")

    def test_f_integer(self):
        self.assertEqual(_f(2.0), "2.00")

    def test_fmt_tick_integer(self):
        self.assertEqual(_fmt_tick(12.0), "12")

    def test_fmt_tick_fraction(self):
        self.assertEqual(_fmt_tick(0.25), "0.25")

    def test_fmt_p_small(self):
        self.assertEqual(_fmt_p(0.0001), "< 0.001")

    def test_fmt_p_normal(self):
        self.assertEqual(_fmt_p(0.042), "0.042")

    def test_path_empty(self):
        self.assertEqual(_path([]), "")

    def test_path_single_point(self):
        self.assertEqual(_path([(1.0, 2.0)]), "M 1.00 2.00")

    def test_step_points_start_at_origin(self):
        pts = _step_points([5.0], [0.5], lambda t: t, lambda v: v, 10.0)
        self.assertEqual(pts[0], (0.0, 0.0))

    def test_step_points_hold_value(self):
        pts = _step_points([5.0], [0.5], lambda t: t, lambda v: v, 10.0)
        self.assertIn((5.0, 0.0), pts)
        self.assertIn((5.0, 0.5), pts)


class TestRenderingVariants(unittest.TestCase):
    def test_escapes_group_name(self):
        rows = _load(str(DATA), "time", "status")
        for row in rows:
            row["group"] = "<A&B>"
        svg = _build_svg(rows, 1, [12.0], 0.95, "group")
        self.assertIn("&lt;A&amp;B&gt;", svg)
        self.assertNotIn("<A&B>", svg)

    def test_three_groups(self):
        rows = _load(str(DATA), "time", "status")
        for i, row in enumerate(rows):
            row["group"] = "ABC"[i % 3]
        svg = _build_svg(rows, 1, [12.0, 24.0], 0.95, "group")
        doc = xml.dom.minidom.parseString(svg)
        self.assertEqual(doc.documentElement.tagName, "svg")
        self.assertIn("Gray test p", svg)

    def test_single_group_no_gray(self):
        rows = _load(str(DATA), "time", "status")
        for row in rows:
            row["group"] = "only"
        svg = _build_svg(rows, 1, [12.0], 0.95, "group")
        self.assertNotIn("Gray test p", svg)

    def test_cause_two(self):
        rows = _load(str(DATA), "time", "status")
        svg = _build_svg(rows, 2, [12.0, 24.0], 0.95, "group")
        self.assertIn("Number at risk", svg)

    def test_narrow_confidence(self):
        rows = _load(str(DATA), "time", "status")
        svg = _build_svg(rows, 1, [12.0], 0.80, "group")
        self.assertIn("95% log-log bands", svg)  # subtitle is fixed text

    def test_gap_label_present(self):
        svg = render_cif_svg(minimal_payload())
        self.assertIn("1−KM − CIF", svg)

    def test_custom_ticks(self):
        self.assertEqual(_nice_ticks(10), [0, 3, 6, 9, 10])

    def test_ticks_36(self):
        self.assertEqual(_nice_ticks(36), [0, 6, 12, 18, 24, 30, 36])

    def test_ticks_48(self):
        self.assertEqual(_nice_ticks(48), [0, 12, 24, 36, 48])


class TestCliSvg(unittest.TestCase):
    def test_cli_writes_valid_svg(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cif.svg"
            proc = run_cli(["cif", str(DATA), "--svg", str(out)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            doc = xml.dom.minidom.parseString(out.read_text(encoding="utf-8"))
            self.assertEqual(doc.documentElement.tagName, "svg")

    def test_cli_svg_is_deterministic(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.svg"
            b = Path(tmp) / "b.svg"
            run_cli(["cif", str(DATA), "--svg", str(a)])
            run_cli(["cif", str(DATA), "--svg", str(b)])
            self.assertEqual(a.read_bytes(), b.read_bytes())
