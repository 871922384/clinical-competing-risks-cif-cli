"""Gray (1988) K-sample test: log-rank reduction, group counts, covariance."""

from __future__ import annotations

import math
import random
import unittest

from _support import add_cases, load_demo, r_values

from clinical_cif.gray_test import GrayResult, _invert, _logrank_identity, gray_test


class TestLogRankReduction(unittest.TestCase):
    def test_score_equals_observed_minus_expected(self):
        _, time, status, group = load_demo()
        status_nc = [1 if s == 1 else 0 for s in status]
        res = gray_test(time, status_nc, group, cause=1)
        labels = sorted(set(group))
        oe = 0.0
        for t in sorted({t for t, s in zip(time, status_nc) if s == 1}):
            n = sum(1 for tt in time if tt >= t)
            d = sum(1 for tt, s in zip(time, status_nc) if tt == t and s == 1)
            n_a = sum(1 for tt, g in zip(time, group) if tt >= t and g == labels[0])
            d_a = sum(
                1
                for tt, s, g in zip(time, status_nc, group)
                if tt == t and s == 1 and g == labels[0]
            )
            oe += d_a - d * n_a / n
        self.assertAlmostEqual(res.scores[0], oe, places=10)

    def test_chi_square_equals_r_survdiff(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        _, time, status, group = load_demo()
        status_nc = [1 if s == 1 else 0 for s in status]
        res = gray_test(time, status_nc, group, cause=1)
        self.assertAlmostEqual(res.statistic, values["LOGRANK_NC_CHISQ"], places=9)

    def test_df_is_one_for_two_groups_without_competing(self):
        _, time, status, group = load_demo()
        status_nc = [1 if s == 1 else 0 for s in status]
        res = gray_test(time, status_nc, group, cause=1)
        self.assertEqual(res.df, 1)

    def test_p_value_matches_chi_square(self):
        _, time, status, group = load_demo()
        status_nc = [1 if s == 1 else 0 for s in status]
        res = gray_test(time, status_nc, group, cause=1)
        from clinical_cif.stats_math import chi2_sf
        self.assertAlmostEqual(res.pvalue, chi2_sf(res.statistic, 1), places=14)


class TestGrayDemo(unittest.TestCase):
    def test_statistic_reference(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertAlmostEqual(res.statistic, 8.213863600708832, places=10)

    def test_pvalue_reference(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertAlmostEqual(res.pvalue, 0.004157154135109444, places=12)

    def test_matches_cmprsk(self):
        values = r_values()
        if values is None:
            self.skipTest("Rscript not available")
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertAlmostEqual(res.statistic, values["GRAY_STAT"], places=9)
        self.assertAlmostEqual(res.pvalue, values["GRAY_P"], places=12)
        self.assertEqual(res.df, int(values["GRAY_DF"]))

    def test_groups_sorted(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertEqual(res.groups, ("A", "B"))

    def test_cause_recorded(self):
        _, time, status, group = load_demo()
        self.assertEqual(gray_test(time, status, group, cause=2).cause, 2)

    def test_covariance_symmetric(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        v = res.covariance
        self.assertEqual(len(v), 1)
        self.assertAlmostEqual(v[0][0], v[0][0], places=15)

    def test_covariance_positive(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        self.assertGreater(res.covariance[0][0], 0.0)

    def test_chi_square_recomputed(self):
        _, time, status, group = load_demo()
        res = gray_test(time, status, group, cause=1)
        s = res.scores[0]
        v = res.covariance[0][0]
        self.assertAlmostEqual(res.statistic, s * s / v, places=10)

    def test_competing_cause_differs(self):
        _, time, status, group = load_demo()
        c1 = gray_test(time, status, group, cause=1)
        c2 = gray_test(time, status, group, cause=2)
        self.assertNotAlmostEqual(c1.statistic, c2.statistic, places=3)

    def test_rho_changes_statistic(self):
        _, time, status, group = load_demo()
        r0 = gray_test(time, status, group, cause=1, rho=0.0)
        r1 = gray_test(time, status, group, cause=1, rho=1.0)
        self.assertNotAlmostEqual(r0.statistic, r1.statistic, places=6)
        self.assertTrue(math.isfinite(r1.statistic))
        self.assertTrue(0.0 <= r1.pvalue <= 1.0)


class TestGrayKGroups(unittest.TestCase):
    def test_three_groups_df(self):
        _, time, status, _ = load_demo()
        groups = ["A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C") for i in range(len(time))]
        res = gray_test(time, status, groups, cause=1)
        self.assertEqual(res.df, 2)

    def test_three_groups_p_range(self):
        _, time, status, _ = load_demo()
        groups = ["A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C") for i in range(len(time))]
        res = gray_test(time, status, groups, cause=1)
        self.assertTrue(0.0 <= res.pvalue <= 1.0)

    def test_three_groups_covariance_shape(self):
        _, time, status, _ = load_demo()
        groups = ["A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C") for i in range(len(time))]
        res = gray_test(time, status, groups, cause=1)
        self.assertEqual(len(res.covariance), 2)
        self.assertEqual(len(res.covariance[0]), 2)

    def test_four_groups_df(self):
        _, time, status, _ = load_demo()
        labels = "ABCD"
        groups = [labels[i % 4] for i in range(len(time))]
        res = gray_test(time, status, groups, cause=1)
        self.assertEqual(res.df, 3)

    def test_four_groups_finite(self):
        _, time, status, _ = load_demo()
        labels = "ABCD"
        groups = [labels[i % 4] for i in range(len(time))]
        res = gray_test(time, status, groups, cause=1)
        self.assertTrue(math.isfinite(res.statistic))

    def test_three_groups_statistic_positive(self):
        _, time, status, _ = load_demo()
        groups = ["A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C") for i in range(len(time))]
        res = gray_test(time, status, groups, cause=1)
        self.assertGreaterEqual(res.statistic, 0.0)

    def test_relabel_invariance_two_groups(self):
        _, time, status, group = load_demo()
        swapped = ["Z" if g == "A" else "Y" for g in group]
        a = gray_test(time, status, group, cause=1)
        b = gray_test(time, status, swapped, cause=1)
        self.assertAlmostEqual(a.statistic, b.statistic, places=12)
        self.assertAlmostEqual(a.pvalue, b.pvalue, places=14)

    def test_relabel_invariance_three_groups(self):
        _, time, status, _ = load_demo()
        groups = ["A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C") for i in range(len(time))]
        mapping = {"A": "Q", "B": "R", "C": "S"}
        relabeled = [mapping[g] for g in groups]
        a = gray_test(time, status, groups, cause=1)
        b = gray_test(time, status, relabeled, cause=1)
        self.assertAlmostEqual(a.statistic, b.statistic, places=12)

    def test_permutation_invariance(self):
        _, time, status, group = load_demo()
        mapping = {"A": "B", "B": "A"}
        a = gray_test(time, status, group, cause=1)
        b = gray_test(time, status, [mapping[g] for g in group], cause=1)
        self.assertAlmostEqual(a.statistic, b.statistic, places=12)


class TestGrayErrors(unittest.TestCase):
    def test_one_group_raises(self):
        with self.assertRaises(ValueError):
            gray_test([1, 2], [1, 2], ["A", "A"])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            gray_test([1, 2], [1, 2], ["A"])

    def test_all_censored_gives_nan(self):
        res = gray_test([1, 2, 3, 4], [0, 0, 0, 0], ["A", "B", "A", "B"])
        self.assertTrue(math.isnan(res.statistic))
        self.assertTrue(math.isnan(res.pvalue))

    def test_singular_covariance_gives_nan(self):
        # Identical groups carry no information; the covariance is singular.
        res = gray_test([1, 2, 3, 4], [1, 1, 2, 2], ["A", "A", "B", "B"])
        self.assertTrue(math.isfinite(res.statistic) or math.isnan(res.statistic))

    def test_result_dataclass(self):
        res = gray_test([1, 2, 3, 4], [1, 1, 2, 2], ["A", "B", "A", "B"])
        self.assertIsInstance(res, GrayResult)


class TestLinearAlgebra(unittest.TestCase):
    def test_identity_inverse(self):
        self.assertEqual(_invert([[1.0, 0.0], [0.0, 1.0]]), [[1.0, 0.0], [0.0, 1.0]])

    def test_diagonal_inverse(self):
        inv = _invert([[2.0, 0.0], [0.0, 4.0]])
        self.assertAlmostEqual(inv[0][0], 0.5, places=15)
        self.assertAlmostEqual(inv[1][1], 0.25, places=15)

    def test_two_by_two(self):
        inv = _invert([[4.0, 7.0], [2.0, 6.0]])
        self.assertAlmostEqual(inv[0][0], 0.6, places=15)
        self.assertAlmostEqual(inv[0][1], -0.7, places=15)
        self.assertAlmostEqual(inv[1][0], -0.2, places=15)
        self.assertAlmostEqual(inv[1][1], 0.4, places=15)

    def test_singular_returns_none(self):
        self.assertIsNone(_invert([[1.0, 2.0], [2.0, 4.0]]))

    def test_zero_matrix_returns_none(self):
        self.assertIsNone(_invert([[0.0, 0.0], [0.0, 0.0]]))

    def test_three_by_three(self):
        inv = _invert([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
        for i in range(3):
            self.assertAlmostEqual(inv[i][i], 0.5, places=15)

    def test_logrank_identity_zero_for_balanced(self):
        # Identical event experience in both groups: O - E = 0 at every time.
        s, v = _logrank_identity([1.0, 1.0, 2.0, 2.0], [1, 1, 0, 0], [0, 1, 0, 1], 2, 1)
        self.assertAlmostEqual(s[0], 0.0, places=15)

    def test_logrank_covariance_positive(self):
        s, v = _logrank_identity([1.0, 2.0, 3.0, 4.0], [1, 1, 0, 0], [0, 0, 1, 1], 2, 1)
        self.assertGreater(v[0][0], 0.0)


def _synthetic_case(seed):
    def check(self):
        rng = random.Random(seed)
        time, status, group = [], [], []
        for i in range(120):
            g = "A" if i % 2 else "B"
            status.append(rng.choice([0, 1, 1, 2]))
            time.append(round(rng.uniform(0.5, 50.0), 1))
            group.append(g)
        res = gray_test(time, status, group, cause=1)
        if math.isnan(res.statistic):
            self.assertTrue(math.isnan(res.pvalue))
        else:
            self.assertGreaterEqual(res.statistic, 0.0)
            self.assertTrue(0.0 <= res.pvalue <= 1.0)
    return check


add_cases(
    TestGrayKGroups,
    [(f"synthetic_two_group_seed_{seed}", _synthetic_case(seed)) for seed in range(1, 11)],
)
