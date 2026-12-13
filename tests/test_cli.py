"""Command-line interface: every subcommand, format, and error path."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from _support import DATA, run_cli, write_csv

from clinical_cif.cli import _group_of, _nice_ticks, _parse_list, build_parser


class TestTopLevel(unittest.TestCase):
    def test_version(self):
        proc = run_cli(["--version"])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("clinical-cif 1.0.0", proc.stdout)

    def test_help_lists_subcommands(self):
        proc = run_cli(["--help"])
        self.assertEqual(proc.returncode, 0)
        for word in ("cif", "gray", "cause-cox", "fine-gray", "methods"):
            self.assertIn(word, proc.stdout)

    def test_no_subcommand_errors(self):
        proc = run_cli([])
        self.assertNotEqual(proc.returncode, 0)

    def test_parser_prog(self):
        self.assertEqual(build_parser().prog, "clinical-cif")


class TestCifCommand(unittest.TestCase):
    def test_markdown_default(self):
        proc = run_cli(["cif", str(DATA)])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Cumulative incidence of cause 1", proc.stdout)

    def test_json(self):
        proc = run_cli(["cif", str(DATA), "--landmarks", "12,24,36", "--format", "json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["cause"], 1)
        self.assertEqual(payload["landmarks"], [12.0, 24.0, 36.0])
        self.assertEqual(len(payload["groups"]), 2)

    def test_json_group_keys(self):
        payload = json.loads(run_cli(["cif", str(DATA), "--format", "json"]).stdout)
        keys = set(payload["groups"][0])
        self.assertEqual(
            keys,
            {"name", "n", "n_at_risk", "cif", "lower", "upper", "se", "one_minus_km", "bias"},
        )

    def test_csv(self):
        proc = run_cli(["cif", str(DATA), "--format", "csv"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(proc.stdout.startswith("group,time,n_at_risk"))

    def test_latex(self):
        proc = run_cli(["cif", str(DATA), "--format", "latex"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(r"\begin{table}", proc.stdout)

    def test_html(self):
        proc = run_cli(["cif", str(DATA), "--format", "html"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("<table", proc.stdout)

    def test_custom_landmarks(self):
        payload = json.loads(
            run_cli(["cif", str(DATA), "--landmarks", "6,18", "--format", "json"]).stdout
        )
        self.assertEqual(payload["landmarks"], [6.0, 18.0])
        self.assertEqual(len(payload["groups"][0]["cif"]), 2)

    def test_cause_two(self):
        payload = json.loads(
            run_cli(["cif", str(DATA), "--cause", "2", "--format", "json"]).stdout
        )
        self.assertEqual(payload["cause"], 2)

    def test_out_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cif.md"
            proc = run_cli(["cif", str(DATA), "--out", str(out)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            self.assertIn("Cumulative incidence", out.read_text(encoding="utf-8"))
            self.assertEqual(proc.stdout, "")

    def test_svg_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cif.svg"
            proc = run_cli(["cif", str(DATA), "--svg", str(out), "--out", str(Path(tmp) / "x.md")])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.exists())
            self.assertEqual(proc.stderr, "")

    def test_svg_message_when_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cif.svg"
            proc = run_cli(["cif", str(DATA), "--svg", str(out)])
            self.assertIn("wrote SVG", proc.stderr)

    def test_invalid_format(self):
        proc = run_cli(["cif", str(DATA), "--format", "nope"])
        self.assertEqual(proc.returncode, 2)

    def test_missing_file(self):
        proc = run_cli(["cif", "/no/such/file.csv"])
        self.assertNotEqual(proc.returncode, 0)


class TestGrayCommand(unittest.TestCase):
    def test_markdown(self):
        proc = run_cli(["gray", str(DATA)])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Gray (1988) test", proc.stdout)

    def test_json(self):
        payload = json.loads(run_cli(["gray", str(DATA), "--format", "json"]).stdout)
        self.assertEqual(payload["df"], 1)
        self.assertIn("pvalue", payload)
        self.assertEqual(payload["groups"], ["A", "B"])

    def test_rho(self):
        payload = json.loads(
            run_cli(["gray", str(DATA), "--rho", "1.0", "--format", "json"]).stdout
        )
        self.assertEqual(payload["rho"], 1.0)

    def test_cause_two(self):
        payload = json.loads(
            run_cli(["gray", str(DATA), "--cause", "2", "--format", "json"]).stdout
        )
        self.assertEqual(payload["cause"], 2)

    def test_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "gray.json"
            proc = run_cli(["gray", str(DATA), "--format", "json", "--out", str(out)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("pvalue", json.loads(out.read_text(encoding="utf-8")))


class TestModelCommands(unittest.TestCase):
    def test_cause_cox_json(self):
        payload = json.loads(
            run_cli([
                "cause-cox", str(DATA), "--cause", "1",
                "--covariates", "age,biomarker", "--format", "json",
            ]).stdout
        )
        self.assertEqual(payload["model"], "cause-specific-cox")
        self.assertEqual(len(payload["coefficients"]), 2)
        self.assertTrue(payload["converged"])

    def test_cause_cox_markdown(self):
        proc = run_cli([
            "cause-cox", str(DATA), "--covariates", "age",
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Cause-specific Cox", proc.stdout)

    def test_cause_cox_latex(self):
        proc = run_cli([
            "cause-cox", str(DATA), "--covariates", "age", "--format", "latex",
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(r"\begin{table}", proc.stdout)

    def test_fine_gray_json(self):
        payload = json.loads(
            run_cli([
                "fine-gray", str(DATA), "--cause", "1",
                "--covariates", "age,biomarker", "--format", "json",
            ]).stdout
        )
        self.assertEqual(payload["model"], "fine-gray")

    def test_fine_gray_markdown(self):
        proc = run_cli(["fine-gray", str(DATA), "--covariates", "group"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Fine-Gray", proc.stdout)

    def test_covariates_required(self):
        proc = run_cli(["fine-gray", str(DATA)])
        self.assertEqual(proc.returncode, 2)

    def test_unknown_covariate(self):
        proc = run_cli(["fine-gray", str(DATA), "--covariates", "nope"])
        self.assertNotEqual(proc.returncode, 0)


class TestMethodsCommand(unittest.TestCase):
    def test_paragraph(self):
        proc = run_cli(["methods", str(DATA)])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Aalen-Johansen", proc.stdout)
        self.assertIn("240 subjects", proc.stdout)

    def test_with_covariates(self):
        proc = run_cli(["methods", str(DATA), "--covariates", "age,biomarker"])
        self.assertIn("age, biomarker", proc.stdout)

    def test_gray_included(self):
        proc = run_cli(["methods", str(DATA)])
        self.assertIn("Gray's (1988)", proc.stdout)

    def test_out_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "methods.txt"
            run_cli(["methods", str(DATA), "--out", str(out)])
            self.assertIn("clinical-cif", out.read_text(encoding="utf-8"))


class TestCustomColumns(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "alt.csv"
        write_csv(
            self.path,
            ["t", "s", "arm", "z"],
            [
                [1, 1, "A", 0.1],
                [2, 2, "A", 0.2],
                [3, 0, "B", 0.3],
                [4, 1, "B", 0.4],
                [5, 2, "B", 0.5],
                [6, 1, "A", 0.6],
            ],
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_custom_time_status(self):
        payload = json.loads(
            run_cli([
                "cif", str(self.path), "--time-col", "t", "--status-col", "s",
                "--group", "arm", "--format", "json",
            ]).stdout
        )
        self.assertEqual(len(payload["groups"]), 2)

    def test_missing_group_column_is_single_group(self):
        payload = json.loads(
            run_cli([
                "cif", str(self.path), "--time-col", "t", "--status-col", "s",
                "--group", "absent", "--format", "json",
            ]).stdout
        )
        self.assertEqual(len(payload["groups"]), 1)
        self.assertEqual(payload["groups"][0]["name"], "All")

    def test_gray_needs_two_groups(self):
        proc = run_cli([
            "gray", str(self.path), "--time-col", "t", "--status-col", "s",
            "--group", "absent",
        ])
        self.assertNotEqual(proc.returncode, 0)


class TestCliHelpers(unittest.TestCase):
    def test_parse_list(self):
        self.assertEqual(_parse_list("12,24,36"), [12.0, 24.0, 36.0])

    def test_parse_list_spaces(self):
        self.assertEqual(_parse_list("12, 24"), [12.0, 24.0])

    def test_parse_list_empty_items(self):
        self.assertEqual(_parse_list("12,,24"), [12.0, 24.0])

    def test_group_of_present(self):
        self.assertEqual(_group_of({"group": "A"}, "group"), "A")

    def test_group_of_missing(self):
        self.assertEqual(_group_of({}, "group"), "All")

    def test_group_of_empty_value(self):
        self.assertEqual(_group_of({"group": ""}, "group"), "All")

    def test_nice_ticks_small(self):
        self.assertEqual(_nice_ticks(5), [0, 3, 5])
