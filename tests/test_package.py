"""Packaging, metadata, documentation and compliance guardrails."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None

import clinical_cif
from clinical_cif import __all__, __version__

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "clinical_cif"


def repo_text_files():
    skip_parts = {".git", "tests", "dist", "build", "__pycache__", ".pytest_cache", ".venv"}
    suffixes = {".md", ".py", ".r", ".toml", ".yml", ".yaml", ".cff", ".txt", ".csv", ".html"}
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_parts for part in path.parts):
            continue
        if path.suffix.lower() in suffixes:
            yield path


class TestVersion(unittest.TestCase):
    def test_version_string(self):
        self.assertEqual(__version__, "1.0.0")

    def test_all_exports_resolve(self):
        for name in __all__:
            self.assertTrue(hasattr(clinical_cif, name), name)

    def test_core_api_exported(self):
        for name in (
            "aalen_johansen",
            "gray_test",
            "fit_cause_specific_cox",
            "fit_fine_gray",
            "render_cif_svg",
        ):
            self.assertIn(name, __all__)


class TestPyproject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if tomllib is None:
            raise unittest.SkipTest("tomllib requires Python 3.11+")
        with open(ROOT / "pyproject.toml", "rb") as fh:
            cls.data = tomllib.load(fh)

    def test_name(self):
        self.assertEqual(self.data["project"]["name"], "clinical-competing-risks-cif-cli")

    def test_version(self):
        self.assertEqual(self.data["project"]["version"], "1.0.0")

    def test_requires_python(self):
        self.assertEqual(self.data["project"]["requires-python"], ">=3.10")

    def test_no_runtime_dependencies(self):
        self.assertEqual(self.data["project"]["dependencies"], [])

    def test_license(self):
        self.assertEqual(self.data["project"]["license"], "MIT")

    def test_entry_point(self):
        self.assertEqual(
            self.data["project"]["scripts"]["clinical-cif"], "clinical_cif.cli:main"
        )

    def test_classifiers_cover_310_311_312(self):
        classifiers = self.data["project"]["classifiers"]
        for version in ("3.10", "3.11", "3.12"):
            self.assertIn(f"Programming Language :: Python :: {version}", classifiers)

    def test_readme_declared(self):
        self.assertEqual(self.data["project"]["readme"], "README.md")

    def test_py_typed_package_data(self):
        self.assertEqual(
            self.data["tool"]["setuptools"]["package-data"]["clinical_cif"], ["py.typed"]
        )


class TestLicenseAndCitation(unittest.TestCase):
    def test_license_is_mit(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("MIT License"))

    def test_license_year(self):
        self.assertIn("2026", (ROOT / "LICENSE").read_text(encoding="utf-8"))

    def test_citation_version(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn('version: "1.0.0"', text)

    def test_citation_license(self):
        self.assertIn("license: MIT", (ROOT / "CITATION.cff").read_text(encoding="utf-8"))

    def test_citation_repository(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("871922384/clinical-competing-risks-cif-cli", text)

    def test_citation_cff_version(self):
        self.assertIn("cff-version: 1.2.0", (ROOT / "CITATION.cff").read_text(encoding="utf-8"))

    def test_citation_keywords(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("Fine-Gray", text)
        self.assertIn("Aalen-Johansen", text)


class TestReadme(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "README.md").read_text(encoding="utf-8")
        cls.lower = cls.text.lower()

    def test_english_first(self):
        self.assertLess(self.text.index("Zero-dependency"), self.text.index("纯 Python"))

    def test_bilingual(self):
        self.assertIn("Why this exists", self.text)
        self.assertIn("为什么需要它", self.text)

    def test_cli_name(self):
        self.assertIn("clinical-cif cif", self.text)

    def test_mentions_aalen_johansen(self):
        self.assertIn("Aalen-Johansen", self.text)

    def test_mentions_gray(self):
        self.assertIn("Gray", self.text)

    def test_mentions_fine_gray(self):
        self.assertIn("Fine-Gray", self.text)

    def test_mentions_r_parity(self):
        self.assertIn("R 4.6.1", self.text)

    def test_install_section(self):
        self.assertIn("pip install", self.text)

    def test_python_api_section(self):
        self.assertIn("from clinical_cif import", self.text)

    def test_quickstart_commands(self):
        self.assertIn("clinical-cif gray", self.text)
        self.assertIn("clinical-cif fine-gray", self.text)

    def test_ci_badge(self):
        self.assertIn("badge.svg", self.text)

    def test_synthetic_data_notice(self):
        self.assertIn("synthetic", self.lower)
        self.assertIn("PHI", self.text)

    def test_no_intrusive_marketing_claims(self):
        for phrase in ("best-in-class", "guaranteed", "state-of-the-art"):
            self.assertNotIn(phrase, self.lower)


class TestCompliance(unittest.TestCase):
    BANNED = [
        "影响因子",
        "impact factor",
        "jcr",
        "期刊分区",
        "中科院分区",
        "quartile",
        "付费墙",
        "paywall",
        "npm install",
        "npm package",
        "医务人员工资",
        "salary",
        "医院背书",
        "医院官方",
        "sci收录",
    ]

    def test_no_banned_terms(self):
        offenders = []
        for path in repo_text_files():
            body = path.read_text(encoding="utf-8", errors="ignore").lower()
            for term in self.BANNED:
                if term in body:
                    offenders.append((str(path.relative_to(ROOT)), term))
        self.assertEqual(offenders, [])

    def test_no_medical_advice_claim(self):
        for path in repo_text_files():
            if path.suffix.lower() not in {".md", ".html"}:
                continue
            body = path.read_text(encoding="utf-8", errors="ignore").lower()
            self.assertNotIn("recommended treatment", body, path)
            self.assertNotIn("diagnose patients", body, path)

    def test_no_todos_in_source(self):
        for path in SRC.glob("*.py"):
            body = path.read_text(encoding="utf-8")
            self.assertNotIn("TODO", body, path)
            self.assertNotIn("FIXME", body, path)

    def test_no_phi_fields_in_demo(self):
        header = (ROOT / "data" / "demo_competing_risks.csv").read_text(
            encoding="utf-8"
        ).splitlines()[0]
        for forbidden in ("name", "mrn", "ssn", "dob", "address", "phone", "email"):
            self.assertNotIn(forbidden, header.lower())


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lines = (ROOT / "data" / "demo_competing_risks.csv").read_text(
            encoding="utf-8"
        ).splitlines()
        cls.header = lines[0]
        cls.rows = lines[1:]

    def test_row_count(self):
        self.assertEqual(len(self.rows), 240)

    def test_header(self):
        self.assertEqual(
            self.header,
            "id,time,status,group,age,biomarker,synthetic_demo_only",
        )

    def test_all_rows_synthetic(self):
        self.assertTrue(all(row.endswith(",yes") for row in self.rows))

    def test_no_missing_values(self):
        self.assertTrue(all(",, " not in row and ",," not in row for row in self.rows))

    def test_status_codes(self):
        codes = {int(row.split(",")[2]) for row in self.rows}
        self.assertTrue(codes <= {0, 1, 2})

    def test_groups(self):
        groups = {row.split(",")[3] for row in self.rows}
        self.assertEqual(groups, {"A", "B"})

    def test_positive_times(self):
        self.assertTrue(all(float(row.split(",")[1]) >= 0 for row in self.rows))


class TestCiWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    def test_python_matrix(self):
        for version in ('"3.10"', '"3.11"', '"3.12"'):
            self.assertIn(version, self.text)

    def test_r_version(self):
        self.assertIn('r-version: "4.6.1"', self.text)

    def test_r_verifier_referenced(self):
        self.assertIn("tests/r_verify.R", self.text)

    def test_unit_test_step(self):
        self.assertIn("unittest discover", self.text)

    def test_determinism_job(self):
        self.assertIn("determinism", self.text)
        self.assertIn("git diff --exit-code", self.text)

    def test_package_job(self):
        self.assertIn("python -m build", self.text)

    def test_release_artifact_upload(self):
        self.assertIn("upload-artifact", self.text)


class TestSourceHygiene(unittest.TestCase):
    STDLIB = set(sys.stdlib_module_names) | {"__future__"}

    def test_py_typed_exists(self):
        self.assertTrue((SRC / "py.typed").exists())

    def test_only_stdlib_third_party_free(self):
        external = set()
        for path in SRC.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        external.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        external.add(node.module.split(".")[0])
        self.assertEqual(external - self.STDLIB - {"clinical_cif"}, set())

    def test_no_pandas_numpy(self):
        for path in SRC.glob("*.py"):
            body = path.read_text(encoding="utf-8")
            self.assertNotIn("import numpy", body)
            self.assertNotIn("import pandas", body)
            self.assertNotIn("import scipy", body)

    def test_modules_have_docstrings(self):
        for path in SRC.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            self.assertIsNotNone(ast.get_docstring(tree), path.name)

    def test_public_callables_have_docstrings(self):
        for name in __all__:
            obj = getattr(clinical_cif, name)
            if callable(obj):
                self.assertTrue(obj.__doc__, name)


class TestGallery(unittest.TestCase):
    def test_svg_exists(self):
        self.assertTrue((ROOT / "gallery" / "cif_curve_demo.svg").exists())

    def test_summary_exists(self):
        self.assertTrue((ROOT / "gallery" / "cif_summary_demo.md").exists())

    def test_summary_has_tables(self):
        text = (ROOT / "gallery" / "cif_summary_demo.md").read_text(encoding="utf-8")
        for heading in ("Cumulative incidence", "Gray", "Cause-specific Cox", "Fine-Gray"):
            self.assertIn(heading, text)

    def test_summary_has_methods(self):
        text = (ROOT / "gallery" / "cif_summary_demo.md").read_text(encoding="utf-8").lower()
        self.assertIn("aalen-johansen", text)

    def test_make_gallery_script(self):
        self.assertTrue((ROOT / "scripts" / "make_gallery.py").exists())

    def test_make_demo_script(self):
        self.assertTrue((ROOT / "scripts" / "make_demo_data.py").exists())

    def test_r_verify_script_exists(self):
        self.assertTrue((ROOT / "tests" / "r_verify.R").exists())
