"""R 4.6.1 cross-verification to <= 1e-8 (tests/r_verify.R)."""

from __future__ import annotations

import unittest
from functools import lru_cache

from _support import add_cases, load_demo, r_values, subset

from clinical_cif.aalen_johansen import aalen_johansen, cif_at, step_value
from clinical_cif.gray_test import gray_test
from clinical_cif.models import fit_cause_specific_cox, fit_fine_gray

TOL = 1e-8


@lru_cache(maxsize=None)
def group_fit(tag):
    _, time, status, group = load_demo()
    t, s = subset(time, status, [g == tag for g in group])
    return aalen_johansen(t, s)


@lru_cache(maxsize=1)
def pooled_fit():
    _, time, status, _ = load_demo()
    return aalen_johansen(time, status)


@lru_cache(maxsize=1)
def cox_fit():
    rows, time, status, _ = load_demo()
    return fit_cause_specific_cox(time, status, rows, ["age", "biomarker"], cause=1)


@lru_cache(maxsize=1)
def fg_fit():
    rows, time, status, _ = load_demo()
    return fit_fine_gray(time, status, rows, ["age", "biomarker"], cause=1)


@lru_cache(maxsize=1)
def logrank_value():
    _, time, status, group = load_demo()
    status_nc = [1 if s == 1 else 0 for s in status]
    return gray_test(time, status_nc, group, cause=1).statistic


def rval(key):
    values = r_values()
    if values is None:
        raise unittest.SkipTest("Rscript not available")
    if key not in values:
        raise AssertionError(f"{key} missing from tests/r_verify.R output")
    return values[key]


class TestRVerifyPy(unittest.TestCase):
    """Per-quantity parity checks, generated one method per R value."""

    def test_r_script_ran(self):
        if r_values() is None:
            self.skipTest("Rscript not available")
        self.assertIsNotNone(r_values())


def _aj_check(key):
    def check(self):
        parts = key.split("_")  # AJ, tag, T12, CIF
        tag, landmark, quantity = parts[1], int(parts[2][1:]), parts[3]
        curve = group_fit(tag).curve(1)
        if quantity == "CIF":
            value = cif_at(group_fit(tag), 1, landmark)
        elif quantity == "SE":
            value = step_value(curve.times, curve.se, landmark)
        elif quantity == "LCL":
            value = step_value(curve.times, curve.lower, landmark)
        elif quantity == "UCL":
            value = step_value(curve.times, curve.upper, landmark)
        elif quantity == "NRISK":
            _, time, status, group = load_demo()
            t, _ = subset(time, status, [g == tag for g in group])
            value = sum(1 for x in t if x >= landmark)
        else:
            raise AssertionError(quantity)
        self.assertLessEqual(abs(value - rval(key)), TOL, (key, value, rval(key)))
    return check


def _pooled_check(key):
    def check(self):
        parts = key.split("_")  # AJ, ALL, T12, C1
        landmark, quantity = int(parts[2][1:]), parts[3]
        res = pooled_fit()
        if quantity == "C1":
            value = cif_at(res, 1, landmark)
        elif quantity == "C2":
            value = cif_at(res, 2, landmark)
        elif quantity == "S":
            value = step_value(res.event_times, res.survival, landmark)
        elif quantity == "SE1":
            curve = res.curve(1)
            value = step_value(curve.times, curve.se, landmark)
        else:
            raise AssertionError(quantity)
        self.assertLessEqual(abs(value - rval(key)), TOL, (key, value, rval(key)))
    return check


def _cox_check(key):
    def check(self):
        term = key.split("_")[1].lower()
        field = key.split("_")[2]
        res = cox_fit()
        coef = next(c for c in res.coefficients if c.name == term)
        value = coef.beta if field == "BETA" else coef.se
        self.assertLessEqual(abs(value - rval(key)), TOL, (key, value, rval(key)))
    return check


def _fg_check(key):
    def check(self):
        term = key.split("_")[1].lower()
        field = key.split("_")[2]
        res = fg_fit()
        coef = next(c for c in res.coefficients if c.name == term)
        value = {"BETA": coef.beta, "SE": coef.se, "HR": coef.hr}[field]
        self.assertLessEqual(abs(value - rval(key)), TOL, (key, value, rval(key)))
    return check


def _register():
    values = r_values()
    if values is None:
        return
    cases = []
    for key in values:
        if key.startswith("AJ_ALL_") and key.split("_")[-1] in {"C1", "C2", "S", "SE1"}:
            cases.append((key.lower(), _pooled_check(key)))
        elif key.startswith("AJ_") and any(
            key.endswith(f"_{q}") for q in ("CIF", "SE", "LCL", "UCL", "NRISK")
        ):
            cases.append((key.lower(), _aj_check(key)))
        elif key.startswith("COX_") and key.endswith(("_BETA", "_SE")):
            cases.append((key.lower(), _cox_check(key)))
        elif key.startswith("FG_") and key.endswith(("_BETA", "_SE", "_HR")):
            cases.append((key.lower(), _fg_check(key)))
    add_cases(TestRVerifyPy, cases)


_register()


class TestRVerifySpecific(unittest.TestCase):
    def test_gray_statistic(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertLessEqual(abs(res.statistic - rval("GRAY_STAT")), TOL)

    def test_gray_pvalue(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertLessEqual(abs(res.pvalue - rval("GRAY_P")), TOL)

    def test_gray_df(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertEqual(res.df, int(rval("GRAY_DF")))

    def test_gray_reference_source_is_declared(self):
        self.assertIn(rval("GRAY_SOURCE"), {"cmprsk", "base"})

    def test_logrank_chisq(self):
        self.assertLessEqual(abs(logrank_value() - rval("LOGRANK_NC_CHISQ")), TOL)

    def test_r_version_is_4_6(self):
        self.assertTrue(str(rval("R_VERSION")).startswith("4.6"))

    def test_survival_loaded(self):
        major_minor = str(rval("SURVIVAL_VERSION")).split(".")[:2]
        self.assertGreaterEqual(float(".".join(major_minor)), 3.0)

    def test_fine_gray_source(self):
        self.assertIn(rval("FG_SOURCE"), {"finegray", "manual-ipcw"})

    def test_all_aj_groups_present(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        for tag in ("A", "B"):
            for lm in (12, 24, 36):
                for q in ("CIF", "SE", "LCL", "UCL", "NRISK"):
                    self.assertIn(f"AJ_{tag}_T{lm}_{q}", values)

    def test_pooled_causes_present(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        for lm in (12, 24, 36):
            for q in ("C1", "C2", "S"):
                self.assertIn(f"AJ_ALL_T{lm}_{q}", values)
