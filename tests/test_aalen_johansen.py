"""Aalen-Johansen cumulative incidence: exact values, invariants, errors."""

from __future__ import annotations

import math
import random
import unittest

from _support import add_cases, load_demo, subset

from clinical_cif.aalen_johansen import (
    AJResult,
    Curve,
    aalen_johansen,
    cif_at,
    km_bias_at,
    loglog_ci,
    risk_table,
    step_value,
)


class TestHandComputed(unittest.TestCase):
    def test_two_cause_exact(self):
        res = aalen_johansen([1, 2, 3, 4], [1, 2, 0, 1])
        self.assertEqual(res.event_times, (1.0, 2.0, 4.0))
        self.assertEqual(res.causes, (1, 2))
        self.assertEqual(res.survival, (0.75, 0.5, 0.0))
        self.assertEqual(res.curve(1).values, (0.25, 0.25, 0.75))
        self.assertEqual(res.curve(2).values, (0.0, 0.25, 0.25))

    def test_two_cause_at_risk(self):
        res = aalen_johansen([1, 2, 3, 4], [1, 2, 0, 1])
        self.assertEqual(res.n_at_risk, (4, 3, 1))

    def test_two_cause_event_counts(self):
        res = aalen_johansen([1, 2, 3, 4], [1, 2, 0, 1])
        self.assertEqual(res.events_by_cause[1], (1, 0, 1))
        self.assertEqual(res.events_by_cause[2], (0, 1, 0))

    def test_tied_events_exact(self):
        res = aalen_johansen([1, 1, 2], [1, 1, 0])
        self.assertEqual(res.event_times, (1.0,))
        self.assertAlmostEqual(res.survival[0], 1.0 / 3.0, places=15)
        self.assertAlmostEqual(res.curve(1).values[0], 2.0 / 3.0, places=15)

    def test_all_events_single_time(self):
        res = aalen_johansen([5, 5], [1, 1])
        self.assertEqual(res.survival, (0.0,))
        self.assertEqual(res.curve(1).values, (1.0,))

    def test_single_subject_event(self):
        res = aalen_johansen([5], [1])
        self.assertEqual(res.curve(1).values, (1.0,))
        self.assertEqual(res.curve(1).se, (0.0,))
        self.assertEqual(res.curve(1).lower, (1.0,))
        self.assertEqual(res.curve(1).upper, (1.0,))

    def test_censoring_only_raises(self):
        with self.assertRaises(ValueError):
            aalen_johansen([1, 2], [0, 0])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            aalen_johansen([], [])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            aalen_johansen([1, 2], [1])

    def test_negative_time_raises(self):
        with self.assertRaises(ValueError):
            aalen_johansen([-1, 2], [1, 0])

    def test_three_causes_exact(self):
        res = aalen_johansen([1, 2, 2, 3], [1, 2, 3, 0])
        self.assertEqual(res.causes, (1, 2, 3))
        self.assertAlmostEqual(res.curve(1).values[0], 0.25, places=15)
        self.assertAlmostEqual(res.curve(2).values[1], 0.25, places=15)
        self.assertAlmostEqual(res.curve(3).values[1], 0.25, places=15)

    def test_curve_lookup_missing_cause(self):
        res = aalen_johansen([1, 2], [1, 2])
        with self.assertRaises(KeyError):
            res.curve(7)

    def test_curve_is_curve_dataclass(self):
        res = aalen_johansen([1], [1])
        self.assertIsInstance(res, AJResult)
        self.assertIsInstance(res.curve(1), Curve)

    def test_curve_fields_same_length(self):
        res = aalen_johansen([1, 2, 3, 4], [1, 2, 1, 0])
        for cause in res.causes:
            curve = res.curve(cause)
            n = len(curve.times)
            self.assertEqual(len(curve.values), n)
            self.assertEqual(len(curve.se), n)
            self.assertEqual(len(curve.lower), n)
            self.assertEqual(len(curve.upper), n)

    def test_conf_level_recorded(self):
        res = aalen_johansen([1, 2, 3], [1, 2, 0], conf_level=0.9)
        self.assertEqual(res.conf_level, 0.9)


class TestStepFunction(unittest.TestCase):
    def test_before_first(self):
        self.assertEqual(step_value([1, 2], [0.3, 0.6], 0.0), 0.0)

    def test_between_events(self):
        self.assertEqual(step_value([1, 2], [0.3, 0.6], 1.5), 0.3)

    def test_at_event(self):
        self.assertEqual(step_value([1, 2], [0.3, 0.6], 2), 0.6)

    def test_after_last(self):
        self.assertEqual(step_value([1, 2], [0.3, 0.6], 99), 0.6)

    def test_empty_curve(self):
        self.assertEqual(step_value([], [], 5), 0.0)

    def test_third_event(self):
        self.assertEqual(step_value([1, 2, 3], [0.1, 0.2, 0.4], 2.5), 0.2)

    def test_none_values_are_returned(self):
        self.assertIsNone(step_value([1], [None], 1))


class TestDemoInvariants(unittest.TestCase):
    def test_partition_pooled(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        for idx in range(len(res.event_times)):
            total = res.survival[idx] + sum(res.curves[c].values[idx] for c in res.causes)
            self.assertAlmostEqual(total, 1.0, places=12)

    def test_partition_group_a(self):
        _, time, status, group = load_demo()
        t, s = subset(time, status, [g == "A" for g in group])
        res = aalen_johansen(t, s)
        for idx in range(len(res.event_times)):
            total = res.survival[idx] + sum(res.curves[c].values[idx] for c in res.causes)
            self.assertAlmostEqual(total, 1.0, places=12)

    def test_partition_group_b(self):
        _, time, status, group = load_demo()
        t, s = subset(time, status, [g == "B" for g in group])
        res = aalen_johansen(t, s)
        for idx in range(len(res.event_times)):
            total = res.survival[idx] + sum(res.curves[c].values[idx] for c in res.causes)
            self.assertAlmostEqual(total, 1.0, places=12)

    def test_cif_monotone_cause_one(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        values = res.curve(1).values
        self.assertTrue(all(b >= a - 1e-15 for a, b in zip(values, values[1:])))

    def test_cif_monotone_cause_two(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        values = res.curve(2).values
        self.assertTrue(all(b >= a - 1e-15 for a, b in zip(values, values[1:])))

    def test_survival_monotone(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        self.assertTrue(all(b <= a + 1e-15 for a, b in zip(res.survival, res.survival[1:])))

    def test_km_complement_above_cif(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        for cause in res.causes:
            for km, cif in zip(res.km_complement[cause], res.curve(cause).values):
                self.assertGreaterEqual(km, cif - 1e-12)

    def test_bias_non_decreasing(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        for cause in res.causes:
            gaps = [k - c for k, c in zip(res.km_complement[cause], res.curve(cause).values)]
            self.assertTrue(all(b >= a - 1e-12 for a, b in zip(gaps, gaps[1:])))

    def test_se_non_negative(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        for cause in res.causes:
            self.assertTrue(all(v >= 0 for v in res.curve(cause).se))

    def test_ci_contains_estimate(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        for cause in res.causes:
            curve = res.curve(cause)
            for value, lower, upper in zip(curve.values, curve.lower, curve.upper):
                if lower is not None:
                    self.assertLessEqual(lower, value + 1e-12)
                if upper is not None:
                    self.assertGreaterEqual(upper, value - 1e-12)

    def test_ci_within_unit_interval(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        for cause in res.causes:
            curve = res.curve(cause)
            for lower, upper in zip(curve.lower, curve.upper):
                if lower is not None:
                    self.assertGreaterEqual(lower, 0.0)
                if upper is not None:
                    self.assertLessEqual(upper, 1.0)

    def test_landmark_reference_group_a(self):
        _, time, status, group = load_demo()
        t, s = subset(time, status, [g == "A" for g in group])
        res = aalen_johansen(t, s)
        self.assertAlmostEqual(cif_at(res, 1, 12), 0.158415586355671, places=12)
        self.assertAlmostEqual(cif_at(res, 1, 24), 0.281058903010220, places=12)
        self.assertAlmostEqual(cif_at(res, 1, 36), 0.363657550597929, places=12)

    def test_landmark_reference_group_b(self):
        _, time, status, group = load_demo()
        t, s = subset(time, status, [g == "B" for g in group])
        res = aalen_johansen(t, s)
        self.assertAlmostEqual(cif_at(res, 1, 12), 0.282031443734121, places=12)
        self.assertAlmostEqual(cif_at(res, 1, 24), 0.471958557220020, places=12)
        self.assertAlmostEqual(cif_at(res, 1, 36), 0.621168752833790, places=12)

    def test_se_reference_group_a_12(self):
        _, time, status, group = load_demo()
        t, s = subset(time, status, [g == "A" for g in group])
        res = aalen_johansen(t, s)
        self.assertAlmostEqual(
            step_value(res.curve(1).times, res.curve(1).se, 12),
            0.034321012257228,
            places=12,
        )

    def test_ci_reference_group_a_12(self):
        _, time, status, group = load_demo()
        t, s = subset(time, status, [g == "A" for g in group])
        res = aalen_johansen(t, s)
        self.assertAlmostEqual(
            step_value(res.curve(1).times, res.curve(1).lower, 12),
            0.0982658474521994,
            places=12,
        )
        self.assertAlmostEqual(
            step_value(res.curve(1).times, res.curve(1).upper, 12),
            0.231475335998252,
            places=12,
        )

    def test_risk_table_counts(self):
        _, time, status, group = load_demo()
        t, s = subset(time, status, [g == "B" for g in group])
        self.assertEqual(risk_table(t, s, [12.0, 24.0, 36.0]), [59, 26, 12])

    def test_km_bias_at_landmark(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        bias = km_bias_at(res, 1, 36)
        self.assertGreater(bias, 0.0)
        self.assertAlmostEqual(
            bias,
            step_value(res.event_times, res.km_complement[1], 36) - cif_at(res, 1, 36),
            places=14,
        )

    def test_n_matches_input(self):
        _, time, status, _ = load_demo()
        res = aalen_johansen(time, status)
        self.assertEqual(res.n, len(time))


class TestConfidenceLevels(unittest.TestCase):
    def test_narrower_at_90(self):
        _, time, status, group = load_demo()
        t, s = subset(time, status, [g == "A" for g in group])
        wide = aalen_johansen(t, s, conf_level=0.99)
        narrow = aalen_johansen(t, s, conf_level=0.90)
        idx = 5
        self.assertGreaterEqual(
            wide.curve(1).upper[idx] - wide.curve(1).lower[idx],
            narrow.curve(1).upper[idx] - narrow.curve(1).lower[idx],
        )

    def test_wider_at_99(self):
        _, time, status, _ = load_demo()
        res95 = aalen_johansen(time, status, conf_level=0.95)
        res99 = aalen_johansen(time, status, conf_level=0.99)
        idx = 10
        self.assertGreaterEqual(res99.curve(1).upper[idx], res95.curve(1).upper[idx])
        self.assertLessEqual(res99.curve(1).lower[idx], res95.curve(1).lower[idx])

    def test_loglog_degenerate_se(self):
        self.assertEqual(loglog_ci(0.4, 0.0, 1.96), (0.4, 0.4))

    def test_loglog_zero_probability(self):
        lower, upper = loglog_ci(0.0, 0.1, 1.96)
        self.assertEqual(lower, 0.0)
        self.assertIsNone(upper)

    def test_loglog_unit_probability(self):
        lower, upper = loglog_ci(1.0, 0.1, 1.96)
        self.assertIsNone(lower)
        self.assertEqual(upper, 1.0)

    def test_loglog_ordered(self):
        lower, upper = loglog_ci(0.3, 0.05, 1.96)
        self.assertLess(lower, 0.3)
        self.assertGreater(upper, 0.3)


def _partition_case(seed):
    def check(self):
        rng = random.Random(seed)
        n = 60
        time = [round(rng.uniform(0.1, 40.0), 2) for _ in range(n)]
        status = [rng.choice([0, 0, 1, 2, 3]) for _ in range(n)]
        if not any(status):
            status[0] = 1
        res = aalen_johansen(time, status)
        for idx in range(len(res.event_times)):
            total = res.survival[idx] + sum(res.curves[c].values[idx] for c in res.causes)
            self.assertAlmostEqual(total, 1.0, places=12)
    return check


add_cases(
    TestDemoInvariants,
    [(f"random_partition_seed_{seed}", _partition_case(seed)) for seed in range(1, 11)],
)
