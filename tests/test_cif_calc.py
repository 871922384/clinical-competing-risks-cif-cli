"""End-to-end tests for cif_calc.

Run:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.dom.minidom
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cif_calc.aalen_johansen import aalen_johansen, cif_at, km_bias_at, step_value  # noqa: E402
from cif_calc.gray_test import gray_test  # noqa: E402
from cif_calc.models import (  # noqa: E402
    fit_cause_specific_cox,
    fit_fine_gray,
    censoring_km,
)
from cif_calc.stats_math import chi2_sf, qnorm, quantize  # noqa: E402

DATA = ROOT / "data" / "demo_competing_risks.csv"


def load_demo():
    with open(DATA, newline="") as fh:
        rows = list(csv.DictReader(fh))
    time = [float(r["time"]) for r in rows]
    status = [int(r["status"]) for r in rows]
    group = [r["group"] for r in rows]
    return rows, time, status, group


def subset(time, status, keep):
    return [time[i] for i in ixs(keep)], [status[i] for i in ixs(keep)]


def ixs(keep):
    return [i for i, k in enumerate(keep) if k]


RScript = shutil.which("Rscript")


def run_r_cross_check():
    if not RScript:
        raise unittest.SkipTest("Rscript not available")
    proc = subprocess.run(
        [RScript, "examples/r_competing_risks_cross_check.R", str(DATA)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise AssertionError(f"R cross-check failed:\n{proc.stdout}\n{proc.stderr}")
    values = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            try:
                values[key] = float(val)
            except ValueError:
                values[key] = val
    return values


class TestStatsMath(unittest.TestCase):
    def test_qnorm(self):
        self.assertAlmostEqual(qnorm(0.975), 1.959963984540054, places=13)
        self.assertAlmostEqual(qnorm(0.5), 0.0, places=15)
        self.assertAlmostEqual(qnorm(0.025), -1.959963984540054, places=13)
        self.assertAlmostEqual(qnorm(0.99), 2.3263478740408408, places=12)

    def test_chi2_sf(self):
        # chi-square 3.8414588 on 1 df has upper tail 0.05
        self.assertAlmostEqual(chi2_sf(3.841458820694124, 1), 0.05, places=12)
        self.assertAlmostEqual(chi2_sf(5.991464547107979, 2), 0.05, places=12)
        self.assertAlmostEqual(chi2_sf(0.0, 3), 1.0, places=15)

    def test_quantize(self):
        self.assertEqual(quantize(0.123456789012345, 12), 0.123456789012)
        self.assertEqual(quantize(0.0), 0.0)
        self.assertIsNone(quantize(float("inf")))
        self.assertIsNone(quantize(float("nan")))


class TestAalenJohansen(unittest.TestCase):
    def test_sum_cif_and_survival_is_one(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        for idx in range(len(res.event_times)):
            total = res.survival[idx] + sum(
                res.curves[c].values[idx] for c in res.causes
            )
            self.assertAlmostEqual(total, 1.0, places=12)

    def test_sum_per_group(self):
        _, time, status, group = load_demo()
        for tag in ("A", "B"):
            keep = [g == tag for g in group]
            t, s = subset(time, status, keep)
            res = aalen_johansen(t, s)
            for idx in range(len(res.event_times)):
                total = res.survival[idx] + sum(res.curves[c].values[idx] for c in res.causes)
                self.assertAlmostEqual(total, 1.0, places=12)

    def test_one_minus_km_overestimates_and_is_monotone(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        for c in res.causes:
            prev_gap = -1.0
            for km, v in zip(res.km_complement[c], res.curves[c].values):
                self.assertGreaterEqual(km, v - 1e-12)  # 1 - KM >= CIF
                gap = km - v
                self.assertGreaterEqual(gap, prev_gap - 1e-12)  # bias grows
                prev_gap = gap

    def test_landmarks_match_r_reference(self):
        # Values printed by R 4.6.1 survival::survfit on the demo cohort.
        _, time, status, group = load_demo()
        keep = [g == "A" for g in group]
        t, s = subset(time, status, keep)
        res = aalen_johansen(t, s)
        self.assertAlmostEqual(cif_at(res, 1, 12), 0.158415586355671, places=12)
        self.assertAlmostEqual(step_value(res.curve(1).times, res.curve(1).se, 12),
                               0.034321012257228, places=12)
        self.assertAlmostEqual(step_value(res.curve(1).times, res.curve(1).lower, 12),
                               0.0982658474521994, places=12)
        self.assertAlmostEqual(step_value(res.curve(1).times, res.curve(1).upper, 12),
                               0.231475335998252, places=12)

    def test_risk_table(self):
        _, time, status, group = load_demo()
        keep = [g == "B" for g in group]
        t, s = subset(time, status, keep)
        self.assertEqual(sum(1 for x in t if x >= 12), 59)
        self.assertEqual(sum(1 for x in t if x >= 36), 12)

    def test_three_causes_partition(self):
        # A deterministic three-cause sample.
        time = [1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10]
        status = [1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3]
        res = aalen_johansen(time, status)
        self.assertEqual(res.causes, (1, 2, 3))
        for idx in range(len(res.event_times)):
            total = res.survival[idx] + sum(res.curves[c].values[idx] for c in res.causes)
            self.assertAlmostEqual(total, 1.0, places=12)


class TestGray(unittest.TestCase):
    def test_no_competing_reduces_to_logrank_identity(self):
        # Recode competing events to censored: Gray's test must then equal the
        # exact log-rank statistic.  Compare its score vector to the manual
        # observed-minus-expected vector and its chi-square to R's survdiff
        # (checked in the R cross-check test too).
        _, time, status, group = load_demo()
        status_nc = [1 if s == 1 else 0 for s in status]
        res = gray_test(time, status_nc, group, cause=1)
        self.assertEqual(res.df, 1)
        # O - E for group A (first level alphabetically).
        labels = sorted(set(group))
        oe_a = 0.0
        event_times = sorted({t for t, s in zip(time, status_nc) if s == 1})
        for t in event_times:
            n = sum(1 for tt in time if tt >= t)
            d = sum(1 for tt, s in zip(time, status_nc) if tt == t and s == 1)
            n_a = sum(1 for tt, g in zip(time, group) if tt >= t and g == labels[0])
            d_a = sum(1 for tt, s, g in zip(time, status_nc, group)
                      if tt == t and s == 1 and g == labels[0])
            oe_a += d_a - d * n_a / n
        self.assertAlmostEqual(res.scores[0], oe_a, places=10)

    def test_gray_k3_groups(self):
        _, time, status, _ = load_demo()
        groups = ["A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C") for i in range(len(time))]
        res = gray_test(time, status, groups, cause=1)
        self.assertEqual(res.df, 2)
        self.assertGreaterEqual(res.statistic, 0.0)
        self.assertTrue(0.0 <= res.pvalue <= 1.0)

    def test_gray_matches_cmprsk_when_available(self):
        if not RScript:
            raise unittest.SkipTest("Rscript not available")
        probe = (
            'suppressPackageStartupMessages(library(cmprsk));\n'
            f'd <- read.csv("{DATA}");\n'
            'ci <- cuminc(d$time, d$status, d$group);\n'
            'cat(sprintf("%.15g %.15g\\n", ci$Tests[1,"stat"], ci$Tests[1,"pv"]));\n'
        )
        with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as fh:
            fh.write(probe)
            path = fh.name
        try:
            proc = subprocess.run([RScript, path], capture_output=True, text=True, timeout=120)
        finally:
            Path(path).unlink(missing_ok=True)
        if proc.returncode != 0:
            raise unittest.SkipTest("cmprsk not installed")
        parts = proc.stdout.split()
        if len(parts) < 2:
            raise unittest.SkipTest("cmprsk did not run")
        cm_stat, cm_p = float(parts[0]), float(parts[1])
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertAlmostEqual(res.statistic, cm_stat, places=6)
        self.assertAlmostEqual(res.pvalue, cm_p, places=8)


class TestModels(unittest.TestCase):
    def test_cox_and_fine_gray_sanity(self):
        rows, time, status, _ = load_demo()
        cs = fit_cause_specific_cox(time, status, rows, ["age", "biomarker"], cause=1)
        fg = fit_fine_gray(time, status, rows, ["age", "biomarker"], cause=1)
        self.assertTrue(cs.converged)
        self.assertTrue(fg.converged)
        for res in (cs, fg):
            for c in res.coefficients:
                self.assertAlmostEqual(c.hr, math.exp(c.beta), places=12)
                self.assertLessEqual(c.lower, c.hr + 1e-12)
                self.assertGreaterEqual(c.upper, c.hr - 1e-12)
                self.assertTrue(0.0 <= c.p <= 1.0)

    def test_against_r(self):
        values = run_r_cross_check()
        rows, time, status, _ = load_demo()
        cs = fit_cause_specific_cox(time, status, rows, ["age", "biomarker"], cause=1)
        fg = fit_fine_gray(time, status, rows, ["age", "biomarker"], cause=1)
        self.assertAlmostEqual(cs.coefficients[0].beta, values["COX_AGE_BETA"], places=10)
        self.assertAlmostEqual(cs.coefficients[0].se, values["COX_AGE_SE"], places=10)
        self.assertAlmostEqual(cs.coefficients[1].beta, values["COX_BIOMARKER_BETA"], places=10)
        self.assertAlmostEqual(cs.coefficients[1].se, values["COX_BIOMARKER_SE"], places=10)
        self.assertAlmostEqual(fg.coefficients[0].beta, values["FG_AGE_BETA"], places=9)
        self.assertAlmostEqual(fg.coefficients[0].se, values["FG_AGE_SE"], places=9)
        self.assertAlmostEqual(fg.coefficients[1].beta, values["FG_BIOMARKER_BETA"], places=9)
        self.assertAlmostEqual(fg.coefficients[1].se, values["FG_BIOMARKER_SE"], places=9)


class TestRCrossCheck(unittest.TestCase):
    def test_aj_and_logrank_parity(self):
        values = run_r_cross_check()
        _, time, status, group = load_demo()
        for tag in ("A", "B"):
            keep = [g == tag for g in group]
            t, s = subset(time, status, keep)
            res = aalen_johansen(t, s)
            for lm in (12, 24, 36):
                self.assertAlmostEqual(cif_at(res, 1, lm), values[f"AJ_{tag}_T{lm}_CIF"], places=11)
                self.assertAlmostEqual(
                    step_value(res.curve(1).times, res.curve(1).se, lm),
                    values[f"AJ_{tag}_T{lm}_SE"], places=11,
                )
                self.assertAlmostEqual(
                    step_value(res.curve(1).times, res.curve(1).lower, lm),
                    values[f"AJ_{tag}_T{lm}_LCL"], places=11,
                )
                self.assertAlmostEqual(
                    step_value(res.curve(1).times, res.curve(1).upper, lm),
                    values[f"AJ_{tag}_T{lm}_UCL"], places=11,
                )
        # Gray on the no-competing recode equals survdiff's chi-square.
        status_nc = [1 if s == 1 else 0 for s in status]
        res = gray_test(time, status_nc, group, cause=1)
        self.assertAlmostEqual(res.statistic, values["LOGRANK_NC_CHISQ"], places=9)


class TestSvg(unittest.TestCase):
    def test_committed_svg_is_well_formed(self):
        svg = (ROOT / "gallery" / "cif_curve_demo.svg").read_text(encoding="utf-8")
        doc = xml.dom.minidom.parseString(svg)
        self.assertEqual(doc.documentElement.tagName, "svg")

    def test_svg_regeneration_is_byte_identical(self):
        before = (ROOT / "gallery" / "cif_curve_demo.svg").read_bytes()
        before_md = (ROOT / "gallery" / "cif_summary_demo.md").read_bytes()
        proc = subprocess.run(
            [sys.executable, "scripts/make_gallery.py"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        after = (ROOT / "gallery" / "cif_curve_demo.svg").read_bytes()
        after_md = (ROOT / "gallery" / "cif_summary_demo.md").read_bytes()
        self.assertEqual(before, after, "SVG rendering is not byte-deterministic")
        self.assertEqual(before_md, after_md, "Markdown summary is not byte-deterministic")


class TestCli(unittest.TestCase):
    def _run(self, args):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        return subprocess.run(
            [sys.executable, "-m", "cif_calc.cli", *args],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120, env=env,
        )

    def test_cif_json(self):
        proc = self._run(["cif", str(DATA), "--landmarks", "12,24,36", "--format", "json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["cause"], 1)
        self.assertEqual(len(payload["groups"]), 2)

    def test_gray_json(self):
        proc = self._run(["gray", str(DATA), "--format", "json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIn("pvalue", payload)
        self.assertEqual(payload["df"], 1)

    def test_cox_json(self):
        proc = self._run(["cause-cox", str(DATA), "--cause", "1",
                          "--covariates", "age,biomarker", "--format", "json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["model"], "cause-specific-cox")
        self.assertEqual(len(payload["coefficients"]), 2)

    def test_fine_gray_json(self):
        proc = self._run(["fine-gray", str(DATA), "--cause", "1",
                          "--covariates", "age,biomarker", "--format", "json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["model"], "fine-gray")

    def test_cif_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cif.svg"
            proc = self._run(["cif", str(DATA), "--svg", str(out)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            xml.dom.minidom.parseString(out.read_text(encoding="utf-8"))


class TestUrlsAndCompliance(unittest.TestCase):
    SITEMAP_DIR = Path("/Users/rex/code/astro_junshian/site-icon18/dist/jikeyan")

    def test_all_jikeyan_urls_hit_sitemap(self):
        if not self.SITEMAP_DIR.exists():
            raise unittest.SkipTest("local jikeyan sitemap not available")
        known = set()
        for path in self.SITEMAP_DIR.glob("sitemap-*.xml"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            known.update(re.findall(r"<loc>([^<]+)</loc>", text))
        texts = [ROOT / "README.md"]
        texts += list((ROOT / "docs").glob("*.md")) if (ROOT / "docs").exists() else []
        urls = set()
        for path in texts:
            body = path.read_text(encoding="utf-8")
            urls.update(re.findall(r"https://jikeyan\.cn/[^\s)\]\"'<>]+", body))
        self.assertTrue(urls, "no jikeyan URLs found to check")
        missing = [u for u in urls if u not in known]
        self.assertEqual(missing, [], f"URLs not present in sitemap: {missing}")

    def test_data_is_synthetic(self):
        rows, _, _, _ = load_demo()
        self.assertEqual(len(rows), 240)
        for r in rows:
            self.assertEqual(r["synthetic_demo_only"], "yes")
        self.assertEqual(
            set(rows[0].keys()),
            {"id", "time", "status", "group", "age", "biomarker", "synthetic_demo_only"},
        )

    def test_repo_has_zero_compliance_hits(self):
        banned = [
            "影响因子", "impact factor", "jcr", "中科院", "期刊分区", "分区",
            "zotero", "付费墙", "paywall", "薪资", "工资", "salary",
            "医院背书", "医院官方", "sci收录",
        ]
        offenders = []
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            if any(part in {".git", "tests", "dist", "build", "__pycache__", ".venv"} for part in path.parts):
                continue
            if path.suffix.lower() not in {".md", ".py", ".r", ".toml", ".yml", ".yaml",
                                           ".cff", ".txt", ".csv", ".html"}:
                continue
            body = path.read_text(encoding="utf-8", errors="ignore").lower()
            for term in banned:
                if term in body:
                    offenders.append((str(path.relative_to(ROOT)), term))
        self.assertEqual(offenders, [], f"compliance hits: {offenders}")


if __name__ == "__main__":
    unittest.main()
