"""Cause-specific Cox and Fine-Gray regression: design, IPCW, recovery, R parity."""

from __future__ import annotations

import math
import unittest

from _support import load_demo, r_values, simulated_cohort

from clinical_cif.models import (
    Coefficient,
    ModelResult,
    _inverse,
    _solve,
    build_design,
    censoring_km,
    fit_cause_specific_cox,
    fit_fine_gray,
)


class TestBuildDesign(unittest.TestCase):
    def test_numeric_column(self):
        x, names = build_design([{"a": "1.5"}, {"a": "2"}], ["a"])
        self.assertEqual(x, [[1.5], [2.0]])
        self.assertEqual(names, ["a"])

    def test_two_numeric_columns(self):
        rows = [{"a": "1", "b": "3"}, {"a": "2", "b": "4"}]
        x, names = build_design(rows, ["a", "b"])
        self.assertEqual(x, [[1.0, 3.0], [2.0, 4.0]])
        self.assertEqual(names, ["a", "b"])

    def test_factor_two_levels(self):
        rows = [{"g": "b"}, {"g": "a"}, {"g": "b"}]
        x, names = build_design(rows, ["g"])
        self.assertEqual(names, ["g=b"])
        self.assertEqual(x, [[1.0], [0.0], [1.0]])

    def test_factor_three_levels(self):
        rows = [{"g": "b"}, {"g": "a"}, {"g": "c"}]
        x, names = build_design(rows, ["g"])
        self.assertEqual(names, ["g=b", "g=c"])
        self.assertEqual(x, [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])

    def test_factor_reference_is_alphabetical(self):
        rows = [{"g": "z"}, {"g": "m"}]
        _, names = build_design(rows, ["g"])
        self.assertEqual(names, ["g=z"])

    def test_constant_factor_raises(self):
        with self.assertRaises(ValueError):
            build_design([{"g": "a"}, {"g": "a"}], ["g"])

    def test_mixed_columns(self):
        rows = [{"a": "1", "g": "x"}, {"a": "2", "g": "y"}]
        x, names = build_design(rows, ["a", "g"])
        self.assertEqual(names, ["a", "g=y"])
        self.assertEqual(x, [[1.0, 0.0], [2.0, 1.0]])

    def test_numeric_strings_pass_through(self):
        x, _ = build_design([{"a": "0.5"}], ["a"])
        self.assertEqual(x, [[0.5]])

    def test_column_order_follows_covariates(self):
        rows = [{"a": "1", "b": "2"}]
        _, names = build_design(rows, ["b", "a"])
        self.assertEqual(names, ["b", "a"])

    def test_empty_rows(self):
        x, names = build_design([], ["a"])
        self.assertEqual(x, [])
        self.assertEqual(names, ["a"])


class TestCensoringKm(unittest.TestCase):
    def test_known_small_example(self):
        g = censoring_km([1, 2, 3], [0, 1, 0])
        self.assertEqual(g(0.5), 1.0)
        self.assertEqual(g(1.0), 1.0)
        self.assertAlmostEqual(g(1.5), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(g(2.5), 2.0 / 3.0, places=12)

    def test_left_continuous(self):
        g = censoring_km([1, 2], [0, 1])
        self.assertEqual(g(1.0), 1.0)
        self.assertAlmostEqual(g(1.0001), 0.5, places=12)

    def test_no_censoring_is_one(self):
        g = censoring_km([1, 2, 3], [1, 2, 1])
        for t in (0.0, 1.0, 5.0):
            self.assertEqual(g(t), 1.0)

    def test_floor(self):
        g = censoring_km([1, 2], [0, 0])
        self.assertGreaterEqual(g(99.0), 1e-12)

    def test_tie_excludes_events(self):
        # At t=1 one censoring and one death: risk set is 3 (n > 1 plus the
        # censored case at 1), not 4.
        g = censoring_km([1, 1, 2, 3], [0, 1, 1, 0])
        self.assertAlmostEqual(g(1.5), 2.0 / 3.0, places=12)

    def test_monotone(self):
        g = censoring_km([1, 2, 3, 4], [0, 0, 1, 0])
        values = [g(t) for t in (0.1, 0.5, 1.5, 2.5, 3.5)]
        self.assertTrue(all(b <= a + 1e-15 for a, b in zip(values, values[1:])))


class TestLinearAlgebra(unittest.TestCase):
    def test_solve_two_by_two(self):
        x = _solve([[2.0, 0.0], [0.0, 4.0]], [2.0, 8.0])
        self.assertAlmostEqual(x[0], 1.0, places=15)
        self.assertAlmostEqual(x[1], 2.0, places=15)

    def test_solve_singular_raises(self):
        with self.assertRaises(ValueError):
            _solve([[1.0, 1.0], [1.0, 1.0]], [1.0, 1.0])

    def test_inverse_identity(self):
        self.assertEqual(_inverse([[1.0, 0.0], [0.0, 1.0]]), [[1.0, 0.0], [0.0, 1.0]])

    def test_inverse_diagonal(self):
        inv = _inverse([[4.0, 0.0], [0.0, 2.0]])
        self.assertAlmostEqual(inv[0][0], 0.25, places=15)
        self.assertAlmostEqual(inv[1][1], 0.5, places=15)

    def test_inverse_singular_raises(self):
        with self.assertRaises(ValueError):
            _inverse([[1.0, 2.0], [2.0, 4.0]])


class TestCauseSpecificCox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.time, cls.status, _ = load_demo()
        cls.res = fit_cause_specific_cox(
            cls.time, cls.status, cls.rows, ["age", "biomarker"], cause=1
        )

    def test_converged(self):
        self.assertTrue(self.res.converged)

    def test_model_label(self):
        self.assertEqual(self.res.model, "cause-specific-cox")

    def test_n(self):
        self.assertEqual(self.res.n, 240)

    def test_events(self):
        self.assertEqual(self.res.events, sum(1 for s in self.status if s == 1))

    def test_coefficient_names(self):
        self.assertEqual(self.res.covariates, ("age", "biomarker"))

    def test_hr_is_exp_beta(self):
        for c in self.res.coefficients:
            self.assertAlmostEqual(c.hr, math.exp(c.beta), places=13)

    def test_z_is_beta_over_se(self):
        for c in self.res.coefficients:
            self.assertAlmostEqual(c.z, c.beta / c.se, places=10)

    def test_p_value(self):
        for c in self.res.coefficients:
            self.assertTrue(0.0 <= c.p <= 1.0)

    def test_ci_contains_hr(self):
        for c in self.res.coefficients:
            self.assertLessEqual(c.lower, c.hr + 1e-12)
            self.assertGreaterEqual(c.upper, c.hr - 1e-12)

    def test_ci_is_wald(self):
        for c in self.res.coefficients:
            self.assertAlmostEqual(c.lower, math.exp(c.beta - 1.959963984540054 * c.se), places=9)
            self.assertAlmostEqual(c.upper, math.exp(c.beta + 1.959963984540054 * c.se), places=9)

    def test_loglik_exceeds_null(self):
        self.assertGreaterEqual(self.res.loglik, self.res.loglik_null - 1e-9)

    def test_iterations_positive(self):
        self.assertGreaterEqual(self.res.iterations, 1)

    def test_coefficient_dataclass(self):
        self.assertIsInstance(self.res.coefficients[0], Coefficient)

    def test_result_dataclass(self):
        self.assertIsInstance(self.res, ModelResult)

    def test_matches_r_beta(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        self.assertAlmostEqual(self.res.coefficients[0].beta, values["COX_AGE_BETA"], places=9)
        self.assertAlmostEqual(self.res.coefficients[1].beta, values["COX_BIOMARKER_BETA"], places=9)

    def test_matches_r_se(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        self.assertAlmostEqual(self.res.coefficients[0].se, values["COX_AGE_SE"], places=9)
        self.assertAlmostEqual(self.res.coefficients[1].se, values["COX_BIOMARKER_SE"], places=9)

    def test_single_covariate(self):
        res = fit_cause_specific_cox(self.time, self.status, self.rows, ["age"])
        self.assertEqual(len(res.coefficients), 1)
        self.assertTrue(res.converged)

    def test_factor_covariate(self):
        res = fit_cause_specific_cox(self.time, self.status, self.rows, ["group"])
        self.assertEqual(res.covariates, ("group=B",))
        self.assertTrue(res.converged)

    def test_cause_two(self):
        res = fit_cause_specific_cox(self.time, self.status, self.rows, ["age"], cause=2)
        self.assertEqual(res.cause, 2)
        self.assertTrue(res.converged)

    def test_missing_cause_raises(self):
        with self.assertRaises(ValueError):
            fit_cause_specific_cox(self.time, self.status, self.rows, ["age"], cause=9)


class TestFineGray(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.time, cls.status, _ = load_demo()
        cls.res = fit_fine_gray(cls.time, cls.status, cls.rows, ["age", "biomarker"], cause=1)

    def test_converged(self):
        self.assertTrue(self.res.converged)

    def test_model_label(self):
        self.assertEqual(self.res.model, "fine-gray")

    def test_n(self):
        self.assertEqual(self.res.n, 240)

    def test_hr_is_exp_beta(self):
        for c in self.res.coefficients:
            self.assertAlmostEqual(c.hr, math.exp(c.beta), places=13)

    def test_ci_contains_hr(self):
        for c in self.res.coefficients:
            self.assertLessEqual(c.lower, c.hr + 1e-12)
            self.assertGreaterEqual(c.upper, c.hr - 1e-12)

    def test_matches_r_beta(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        self.assertAlmostEqual(self.res.coefficients[0].beta, values["FG_AGE_BETA"], places=9)
        self.assertAlmostEqual(self.res.coefficients[1].beta, values["FG_BIOMARKER_BETA"], places=9)

    def test_matches_r_se(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        self.assertAlmostEqual(self.res.coefficients[0].se, values["FG_AGE_SE"], places=9)
        self.assertAlmostEqual(self.res.coefficients[1].se, values["FG_BIOMARKER_SE"], places=9)

    def test_hr_matches_r(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        self.assertAlmostEqual(self.res.coefficients[0].hr, values["FG_AGE_HR"], places=9)
        self.assertAlmostEqual(self.res.coefficients[1].hr, values["FG_BIOMARKER_HR"], places=9)

    def test_single_covariate(self):
        res = fit_fine_gray(self.time, self.status, self.rows, ["biomarker"])
        self.assertEqual(len(res.coefficients), 1)
        self.assertTrue(res.converged)

    def test_factor_covariate(self):
        res = fit_fine_gray(self.time, self.status, self.rows, ["group"])
        self.assertEqual(res.covariates, ("group=B",))

    def test_missing_cause_raises(self):
        with self.assertRaises(ValueError):
            fit_fine_gray(self.time, self.status, self.rows, ["age"], cause=9)

    def test_p_value_range(self):
        for c in self.res.coefficients:
            self.assertTrue(0.0 <= c.p <= 1.0)


class TestNoCompetingEquivalence(unittest.TestCase):
    def test_cox_equals_fine_gray_without_competing(self):
        rows, time, status, _ = load_demo()
        status_nc = [1 if s == 1 else 0 for s in status]
        cs = fit_cause_specific_cox(time, status_nc, rows, ["age", "biomarker"])
        fg = fit_fine_gray(time, status_nc, rows, ["age", "biomarker"])
        for a, b in zip(cs.coefficients, fg.coefficients):
            self.assertAlmostEqual(a.beta, b.beta, places=10)
            self.assertAlmostEqual(a.se, b.se, places=10)

    def test_cause_specific_treats_competing_as_censoring(self):
        rows, time, status, _ = load_demo()
        status_c = [1 if s == 1 else 0 for s in status]
        cs = fit_cause_specific_cox(time, status, rows, ["age"])
        # Same fit as if competing events had been censored at their event time.
        res = fit_cause_specific_cox(time, status_c, rows, ["age"])
        self.assertAlmostEqual(cs.coefficients[0].beta, res.coefficients[0].beta, places=12)


class TestRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.time, cls.status = simulated_cohort(n=800, seed=7, beta=0.7)

    def test_cause_specific_recovers_beta(self):
        res = fit_cause_specific_cox(self.time, self.status, self.rows, ["x"])
        self.assertAlmostEqual(res.coefficients[0].beta, 0.7, delta=0.25)

    def test_cause_specific_positive(self):
        res = fit_cause_specific_cox(self.time, self.status, self.rows, ["x"])
        self.assertGreater(res.coefficients[0].beta, 0.0)

    def test_fine_gray_positive(self):
        res = fit_fine_gray(self.time, self.status, self.rows, ["x"])
        self.assertGreater(res.coefficients[0].beta, 0.0)

    def test_fine_gray_attenuated(self):
        cs = fit_cause_specific_cox(self.time, self.status, self.rows, ["x"])
        fg = fit_fine_gray(self.time, self.status, self.rows, ["x"])
        self.assertLess(fg.coefficients[0].beta, cs.coefficients[0].beta)

    def test_both_converge(self):
        cs = fit_cause_specific_cox(self.time, self.status, self.rows, ["x"])
        fg = fit_fine_gray(self.time, self.status, self.rows, ["x"])
        self.assertTrue(cs.converged)
        self.assertTrue(fg.converged)
