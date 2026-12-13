"""Markdown / LaTeX / HTML / CSV / JSON formatters and the Methods paragraph."""

from __future__ import annotations

import csv
import io
import json
import math
import unittest

from clinical_cif.formatters import (
    _ci,
    _num,
    _pval,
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


def cif_payload(groups=("A",)):
    return {
        "cause": 1,
        "conf_level": 0.95,
        "landmarks": [12.0, 24.0],
        "groups": [
            {
                "name": name,
                "n": 10,
                "n_at_risk": [10, 5],
                "cif": [0.1, 0.2],
                "lower": [0.05, 0.1],
                "upper": [0.2, 0.3],
                "se": [0.02, 0.03],
                "one_minus_km": [0.11, 0.23],
                "bias": [0.01, 0.03],
            }
            for name in groups
        ],
    }


GRAY = {
    "cause": 1,
    "groups": ["A", "B"],
    "statistic": 8.2138636,
    "df": 1,
    "pvalue": 0.00415715,
    "rho": 0.0,
}

MODEL = {
    "model": "fine-gray",
    "cause": 1,
    "n": 240,
    "events": 95,
    "loglik": -500.1234,
    "loglik_null": -520.0,
    "iterations": 6,
    "converged": True,
    "coefficients": [
        {
            "name": "age",
            "beta": 0.0231,
            "se": 0.0086,
            "z": 2.675,
            "p": 0.0075,
            "hr": 1.0233,
            "lower": 1.0062,
            "upper": 1.0408,
        }
    ],
}


class TestScalarHelpers(unittest.TestCase):
    def test_num_rounds(self):
        self.assertEqual(_num(0.123456, 3), "0.123")

    def test_num_none(self):
        self.assertEqual(_num(None), "NA")

    def test_pval_small(self):
        self.assertEqual(_pval(0.0001), "< 0.001")

    def test_pval_normal(self):
        self.assertEqual(_pval(0.042), "0.042")

    def test_pval_nan(self):
        self.assertEqual(_pval(float("nan")), "NA")

    def test_pval_none(self):
        self.assertEqual(_pval(None), "NA")

    def test_ci_format(self):
        self.assertEqual(_ci(0.1, 0.2), "0.100–0.200")

    def test_ci_na(self):
        self.assertEqual(_ci(None, 0.2), "NA–0.200")


class TestCifMarkdown(unittest.TestCase):
    def test_title(self):
        self.assertIn("Cumulative incidence of cause 1", format_cif_markdown(cif_payload()))

    def test_header(self):
        text = format_cif_markdown(cif_payload())
        self.assertIn("N at risk", text)
        self.assertIn("95% CI (log-log)", text)

    def test_row_per_landmark(self):
        text = format_cif_markdown(cif_payload())
        rows = [line for line in text.splitlines() if line.startswith("| A |")]
        self.assertEqual(len(rows), 2)

    def test_two_groups(self):
        text = format_cif_markdown(cif_payload(("A", "B")))
        self.assertEqual(text.count("| 12 |"), 2)

    def test_footnote(self):
        text = format_cif_markdown(cif_payload())
        self.assertIn("Aalen (1978)", text)

    def test_trailing_newline(self):
        self.assertTrue(format_cif_markdown(cif_payload()).endswith("\n"))


class TestCifLatex(unittest.TestCase):
    def test_table_environment(self):
        text = format_cif_latex(cif_payload())
        self.assertIn(r"\begin{table}[htbp]", text)
        self.assertIn(r"\end{table}", text)

    def test_booktabs(self):
        text = format_cif_latex(cif_payload())
        self.assertIn(r"\toprule", text)
        self.assertIn(r"\bottomrule", text)

    def test_percent_escaped_in_model_table(self):
        self.assertIn(r"95\%", format_model_latex(MODEL))

    def test_dash_widened(self):
        self.assertIn("--", format_cif_latex(cif_payload()))

    def test_row_count(self):
        text = format_cif_latex(cif_payload(("A", "B")))
        self.assertEqual(text.count(r" \\"), 5)  # header + 4 data rows


class TestCifHtml(unittest.TestCase):
    def test_table_tag(self):
        self.assertIn("<table", format_cif_html(cif_payload()))

    def test_thead(self):
        self.assertIn("<thead>", format_cif_html(cif_payload()))

    def test_row_count(self):
        text = format_cif_html(cif_payload(("A", "B")))
        self.assertEqual(text.count("<tr>"), 5)

    def test_cell_count(self):
        text = format_cif_html(cif_payload())
        self.assertEqual(text.count("<td>"), 16)

    def test_title(self):
        self.assertIn("<h3>", format_cif_html(cif_payload()))


class TestCifCsv(unittest.TestCase):
    def test_parses(self):
        rows = list(csv.reader(io.StringIO(format_cif_csv(cif_payload()))))
        self.assertEqual(len(rows), 3)

    def test_header(self):
        rows = list(csv.reader(io.StringIO(format_cif_csv(cif_payload()))))
        self.assertEqual(rows[0][0], "group")
        self.assertEqual(len(rows[0]), 9)

    def test_six_decimals(self):
        rows = list(csv.reader(io.StringIO(format_cif_csv(cif_payload()))))
        self.assertEqual(rows[1][3], "0.100000")

    def test_two_groups_rows(self):
        rows = list(csv.reader(io.StringIO(format_cif_csv(cif_payload(("A", "B"))))))
        self.assertEqual(len(rows), 5)

    def test_trailing_newline(self):
        self.assertTrue(format_cif_csv(cif_payload()).endswith("\n"))


class TestCifJson(unittest.TestCase):
    def test_roundtrip(self):
        payload = json.loads(cif_to_json(cif_payload()))
        self.assertEqual(payload["cause"], 1)

    def test_deterministic(self):
        self.assertEqual(cif_to_json(cif_payload()), cif_to_json(cif_payload()))

    def test_sorted_keys(self):
        text = cif_to_json(cif_payload())
        self.assertLess(text.index('"cause"'), text.index('"groups"'))

    def test_quantized(self):
        payload = cif_payload()
        payload["groups"][0]["cif"][0] = 0.123456789012345
        text = cif_to_json(payload)
        self.assertIn("0.123456789012", text)

    def test_non_finite_becomes_null(self):
        payload = cif_payload()
        payload["groups"][0]["cif"][0] = math.nan
        self.assertIsNone(json.loads(cif_to_json(payload))["groups"][0]["cif"][0])

    def test_trailing_newline(self):
        self.assertTrue(cif_to_json(cif_payload()).endswith("\n"))


class TestGrayFormats(unittest.TestCase):
    def test_markdown_title(self):
        self.assertIn("Gray (1988) test", format_gray_markdown(GRAY))

    def test_markdown_statistic(self):
        self.assertIn("8.2139", format_gray_markdown(GRAY))

    def test_markdown_pvalue(self):
        self.assertIn("0.004", format_gray_markdown(GRAY))

    def test_markdown_groups(self):
        self.assertIn("A, B", format_gray_markdown(GRAY))

    def test_markdown_rho(self):
        self.assertIn("ρ = 0.0", format_gray_markdown(GRAY))

    def test_json(self):
        payload = json.loads(gray_to_json(GRAY))
        self.assertEqual(payload["df"], 1)
        self.assertAlmostEqual(payload["statistic"], 8.2138636, places=6)


class TestModelFormats(unittest.TestCase):
    def test_fine_gray_label(self):
        self.assertIn("Fine-Gray (sHR)", format_model_markdown(MODEL))

    def test_cox_label(self):
        model = dict(MODEL, model="cause-specific-cox")
        self.assertIn("Cause-specific Cox (csHR)", format_model_markdown(model))

    def test_counts_line(self):
        text = format_model_markdown(MODEL)
        self.assertIn("n = 240", text)
        self.assertIn("events = 95", text)

    def test_converged_text(self):
        self.assertIn("converged", format_model_markdown(MODEL))

    def test_coefficient_row(self):
        self.assertIn("| age |", format_model_markdown(MODEL))

    def test_latex(self):
        text = format_model_latex(MODEL)
        self.assertIn(r"\begin{table}", text)
        self.assertIn("age &", text)

    def test_latex_label(self):
        self.assertIn("Fine-Gray", format_model_latex(MODEL))

    def test_json(self):
        payload = json.loads(model_to_json(MODEL))
        self.assertEqual(payload["model"], "fine-gray")
        self.assertEqual(len(payload["coefficients"]), 1)


class TestMethodsParagraph(unittest.TestCase):
    def payload(self, **kwargs):
        base = {
            "cause": 1,
            "conf_level": 0.95,
            "landmarks": [12.0, 24.0, 36.0],
            "groups": [
                {"name": "A", "n": 120, "events": 50, "competing": 30},
                {"name": "B", "n": 120, "events": 70, "competing": 20},
            ],
            "covariates": ["age", "biomarker"],
            "version": "1.0.0",
        }
        base.update(kwargs)
        return base

    def test_total_n(self):
        self.assertIn("240 subjects", format_methods_paragraph(self.payload()))

    def test_group_counts(self):
        text = format_methods_paragraph(self.payload())
        self.assertIn("A: n = 120", text)
        self.assertIn("B: n = 120", text)

    def test_estimator(self):
        self.assertIn("Aalen-Johansen", format_methods_paragraph(self.payload()))

    def test_variance(self):
        self.assertIn("Aalen (1978)", format_methods_paragraph(self.payload()))

    def test_confidence_level(self):
        self.assertIn("95% confidence intervals", format_methods_paragraph(self.payload()))

    def test_gray_sentence(self):
        text = format_methods_paragraph(
            self.payload(gray={"statistic": 8.2138, "df": 1, "pvalue": 0.004})
        )
        self.assertIn("Gray's (1988)", text)
        self.assertIn("8.2138", text)
        self.assertIn("p = 0.004", text)

    def test_single_group_omits_gray(self):
        text = format_methods_paragraph(
            {"cause": 1, "groups": [{"name": "All", "n": 40}], "landmarks": []}
        )
        self.assertNotIn("K-sample test", text)

    def test_covariates(self):
        self.assertIn("age, biomarker", format_methods_paragraph(self.payload()))

    def test_fine_gray(self):
        self.assertIn("Fine-Gray (1999)", format_methods_paragraph(self.payload()))

    def test_landmarks(self):
        self.assertIn("12, 24, 36", format_methods_paragraph(self.payload()))

    def test_version(self):
        self.assertIn("clinical-cif 1.0.0", format_methods_paragraph(self.payload()))

    def test_trailing_newline(self):
        self.assertTrue(format_methods_paragraph(self.payload()).endswith("\n"))

    def test_no_covariates(self):
        text = format_methods_paragraph(self.payload(covariates=[]))
        self.assertNotIn("covariates", text)
