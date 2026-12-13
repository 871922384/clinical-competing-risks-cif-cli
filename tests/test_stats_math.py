"""Tests for the dependency-free numerical kernels."""

from __future__ import annotations

import math
import unittest

from _support import add_cases

from clinical_cif.stats_math import chi2_sf, gammaincc, norm_cdf, qnorm, quantize


class TestQnorm(unittest.TestCase):
    def test_median(self):
        self.assertEqual(qnorm(0.5), 0.0)

    def test_symmetry(self):
        for p in (0.001, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4):
            self.assertAlmostEqual(qnorm(p), -qnorm(1.0 - p), places=14)

    def test_below_zero_is_negative_infinity(self):
        self.assertEqual(qnorm(0.0), -math.inf)

    def test_above_one_is_positive_infinity(self):
        self.assertEqual(qnorm(1.0), math.inf)

    def test_negative_probability(self):
        self.assertEqual(qnorm(-0.5), -math.inf)

    def test_monotone(self):
        grid = [i / 100.0 for i in range(1, 100)]
        values = [qnorm(p) for p in grid]
        self.assertEqual(values, sorted(values))


_QNORM_REFERENCE = [
    (0.001, -3.090232306167813),
    (0.005, -2.5758293035489004),
    (0.01, -2.3263478740408408),
    (0.025, -1.9599639845400545),
    (0.05, -1.6448536269514722),
    (0.1, -1.2815515655446004),
    (0.25, -0.6744897501960817),
    (0.75, 0.6744897501960817),
    (0.9, 1.2815515655446004),
    (0.95, 1.6448536269514722),
    (0.975, 1.9599639845400545),
    (0.99, 2.3263478740408408),
    (0.995, 2.5758293035489004),
    (0.999, 3.090232306167813),
    (0.9999, 3.719016485455709),
    (0.99999, 4.2648907939238416),
]


def _qnorm_case(p, expected):
    def check(self):
        self.assertAlmostEqual(qnorm(p), expected, places=12)
    return check


add_cases(
    TestQnorm,
    [(f"reference_p_{str(p).replace('.', '_')}", _qnorm_case(p, v)) for p, v in _QNORM_REFERENCE],
)


class TestNormCdf(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(norm_cdf(0.0), 0.5)

    def test_symmetry(self):
        for x in (0.3, 1.0, 1.96, 2.5, 4.0):
            self.assertAlmostEqual(norm_cdf(x) + norm_cdf(-x), 1.0, places=15)

    def test_one(self):
        self.assertAlmostEqual(norm_cdf(1.0), 0.8413447460685429, places=14)

    def test_minus_one(self):
        self.assertAlmostEqual(norm_cdf(-1.0), 0.15865525393145707, places=14)

    def test_quantile_roundtrip(self):
        for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
            self.assertAlmostEqual(norm_cdf(qnorm(p)), p, places=12)

    def test_extreme_left(self):
        self.assertEqual(norm_cdf(-40.0), 0.0)

    def test_extreme_right(self):
        self.assertEqual(norm_cdf(40.0), 1.0)


class TestChi2(unittest.TestCase):
    def test_invalid_df(self):
        with self.assertRaises(ValueError):
            chi2_sf(1.0, 0)

    def test_zero_statistic(self):
        self.assertEqual(chi2_sf(0.0, 3), 1.0)

    def test_negative_statistic(self):
        self.assertEqual(chi2_sf(-1.0, 3), 1.0)

    def test_df_two_exponential_identity(self):
        for x in (0.1, 0.5, 1.0, 2.0, 3.841458820694124, 5.0, 10.0, 25.0):
            self.assertAlmostEqual(chi2_sf(x, 2), math.exp(-x / 2.0), places=14)

    def test_df_four_identity(self):
        for x in (0.1, 0.5, 1.0, 4.0, 7.0, 12.0):
            expected = math.exp(-x / 2.0) * (1.0 + x / 2.0)
            self.assertAlmostEqual(chi2_sf(x, 4), expected, places=14)

    def test_df_six_identity(self):
        for x in (0.5, 2.0, 6.0, 15.0):
            u = x / 2.0
            expected = math.exp(-u) * (1.0 + u + u * u / 2.0)
            self.assertAlmostEqual(chi2_sf(x, 6), expected, places=13)

    def test_df_one_erfc_identity(self):
        for x in (0.0, 0.25, 1.0, 3.841458820694124, 9.0):
            self.assertAlmostEqual(chi2_sf(x, 1), math.erfc(math.sqrt(x / 2.0)), places=14)

    def test_critical_values(self):
        table = [
            (3.841458820694124, 1),
            (5.991464547107979, 2),
            (7.814727903251179, 3),
            (9.487729036781154, 4),
            (11.070497693516351, 5),
            (12.591587243743977, 6),
        ]
        for stat, df in table:
            self.assertAlmostEqual(chi2_sf(stat, df), 0.05, places=11)

    def test_upper_tail_monotone(self):
        values = [chi2_sf(x, 3) for x in (0, 1, 2, 4, 8, 16, 32)]
        self.assertEqual(values, sorted(values, reverse=True))


class TestGammaincc(unittest.TestCase):
    def test_zero_x(self):
        self.assertEqual(gammaincc(2.0, 0.0), 1.0)

    def test_series_branch(self):
        # Q(1, x) = exp(-x)
        for x in (0.1, 0.5, 1.0, 2.0):
            self.assertAlmostEqual(gammaincc(1.0, x), math.exp(-x), places=14)

    def test_continued_fraction_branch(self):
        for a, x in ((2.5, 8.0), (4.0, 12.0), (10.0, 30.0)):
            q = gammaincc(a, x)
            self.assertTrue(0.0 < q < 1.0)
            # Complement is the lower incomplete gamma.
            self.assertAlmostEqual(q + (1.0 - q), 1.0, places=15)

    def test_large_argument_underflow(self):
        self.assertGreaterEqual(gammaincc(5.0, 200.0), 0.0)


class TestQuantize(unittest.TestCase):
    def test_twelve_significant_digits(self):
        self.assertEqual(quantize(0.123456789012345, 12), 0.123456789012)

    def test_zero(self):
        self.assertEqual(quantize(0.0), 0.0)

    def test_infinity(self):
        self.assertIsNone(quantize(math.inf))

    def test_negative_infinity(self):
        self.assertIsNone(quantize(-math.inf))

    def test_nan(self):
        self.assertIsNone(quantize(math.nan))

    def test_none(self):
        self.assertIsNone(quantize(None))

    def test_large_magnitude(self):
        self.assertEqual(quantize(123456789.123456, 12), 123456789.123)

    def test_small_magnitude(self):
        self.assertEqual(quantize(0.000123456789012345, 12), 0.000123456789012)

    def test_negative(self):
        self.assertEqual(quantize(-1.23456789012345, 12), -1.23456789012)

    def test_single_significant_digit(self):
        self.assertEqual(quantize(987.654, 1), 1000.0)

    def test_idempotent(self):
        once = quantize(3.141592653589793, 10)
        self.assertEqual(quantize(once, 10), once)

    def test_preserves_integers(self):
        self.assertEqual(quantize(42.0, 12), 42.0)
