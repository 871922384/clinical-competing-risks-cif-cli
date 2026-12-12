# clinical-competing-risks-cif-cli

**Zero-dependency Python library and `cif-calc` CLI for clinical competing-risks survival analysis** — Aalen-Johansen cumulative incidence functions with the Aalen (1978) influence-function standard error and log-log intervals, Gray's (1988) K-sample test, cause-specific Cox models, Fine-Gray (1999) subdistribution hazard regression with inverse-probability-of-censoring weights, and a built-in publication SVG with a number-at-risk table. Every estimator is cross-checked number-by-number against R 4.6.1's recommended `survival` package.

**纯 Python 标准库、零第三方运行依赖的临床竞争风险生存分析库与 `cif-calc` 命令行工具**，逐项与 R 4.6.1 `survival` 实跑对齐，并内置出版级矢量 SVG（Aalen-Johansen CIF + 风险人数表 + 堆叠累积发生率）。

[![CI](https://github.com/871922384/clinical-competing-risks-cif-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-competing-risks-cif-cli/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/871922384/clinical-competing-risks-cif-cli)
[![Dependencies](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen)](https://github.com/871922384/clinical-competing-risks-cif-cli)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Competing-risks example figure produced by this library](gallery/cif_curve_demo.svg)

*Above: `gallery/cif_curve_demo.svg`, rendered by this library from the 100% synthetic `data/demo_competing_risks.csv` — one self-contained file, no plotting stack. Left: two-group Aalen-Johansen CIF step curves with shaded 95% log-log bands, the Gray test p-value, the Fine-Gray sHR, and an aligned number-at-risk table. Right: a single-cohort stacked cumulative-incidence plot where target events, competing events and event-free survival partition 100%, with the naive `1 − KM` curve dashed to expose its over-estimate.*

---

## 为什么需要它 / Why this exists

In oncology, cardiology, ICU, nephrology and transplant research, a patient can die of the disease under study or of something else first. Treating that "something else" as ordinary censoring and reporting `1 − Kaplan-Meier` over-states the event rate of interest, sometimes by several percentage points at the landmarks reviewers ask about. The correct summaries are the Aalen-Johansen cumulative incidence, Gray's test, cause-specific hazards and the Fine-Gray subdistribution hazard.

R's `survival` is the reference implementation but needs a full R stack; Python's alternatives pull in NumPy, pandas, lifelines or matplotlib. This package is the narrow, careful middle: the estimators that account for almost all published competing-risks analyses, implemented directly from the primary methodological literature in pure Python, validated to machine precision against `survival`, with a figure renderer that writes a self-contained SVG instead of depending on a plotting stack.

当同一批患者可能先死于其他原因时，把竞争事件当作普通删失再报告 `1 − KM` 会系统性高估目标事件发生率。正确的汇总指标是 Aalen-Johansen 累积发生率、Gray 检验、病因特异性风险和 Fine-Gray 子分布风险。本项目把这几件事用纯 Python 实现，并逐项与 R `survival` 对账到机器精度。

---

## 安装 / Install

```bash
pip install .                 # from a clone
# or, for development
pip install -e ".[dev]"
```

Python ≥ 3.10. No runtime dependencies: `pyproject.toml` declares `dependencies = []`.

---

## 60 秒上手 / Quickstart

State coding: **`0 = censored`, `1 = target event`, `2, 3, … = competing events`**.

```bash
# 1. Aalen-Johansen CIF, 95% log-log CI, number at risk, and the SVG figure
cif-calc cif data/demo_competing_risks.csv --cause 1 --landmarks 12,24,36 --svg cif.svg

# 2. Gray (1988) K-sample test
cif-calc gray data/demo_competing_risks.csv --cause 1

# 3. Cause-specific Cox (competing events censored)
cif-calc cause-cox data/demo_competing_risks.csv --cause 1 --covariates age,biomarker

# 4. Fine-Gray subdistribution hazard (IPCW)
cif-calc fine-gray data/demo_competing_risks.csv --cause 1 --covariates age,biomarker
```

Formats: `--format md|latex|html|csv|json` (LaTeX is `booktabs`, HTML is Word-friendly). Write to a file with `--out`.

The CIF block reads (group column auto-detected):

| Group | Time | N at risk | CIF | 95% CI (log-log) | SE | 1 − KM | Bias (1 − KM − CIF) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 12 | 78 | 0.1584 | 0.0983–0.2315 | 0.0343 | 0.1682 | 0.0098 |
| A | 24 | 48 | 0.2811 | 0.1987–0.3691 | 0.0440 | 0.3177 | 0.0366 |
| A | 36 | 31 | 0.3637 | 0.2696–0.4582 | 0.0487 | 0.4317 | 0.0680 |
| B | 12 | 59 | 0.2820 | 0.2010–0.3684 | 0.0432 | 0.3047 | 0.0227 |
| B | 24 | 26 | 0.4720 | 0.3721–0.5653 | 0.0497 | 0.5469 | 0.0750 |
| B | 36 | 12 | 0.6212 | 0.5148–0.7107 | 0.0502 | 0.7700 | 0.1488 |

---

## 方法 / Methods

### Aalen-Johansen cumulative incidence

For event times `t_j`, at-risk count `n_j`, all-cause events `d_j` and cause-`k` events `d_kj`:

```
S(t)    = Π_{t_j ≤ t} (1 − d_j / n_j)
CIF_k(t)= Σ_{t_j ≤ t} S(t_j−) · d_kj / n_j
```

All causes plus event-free survival sum to exactly 1 at every time point (asserted in the tests).

### Variance and 95% interval

The point estimate, standard error and interval are reproduced exactly as `survival::survfit` computes them for a multi-state `Surv` object:

* **SE** — the Aalen (1978) influence-function (infinitesimal-jackknife) variance, accumulated subject by subject. It is asymptotically the Aalen/Choudhury (2002) variance and identical to what R reports.
* **CI** — the complementary log-log transform on the state probability, with `se2 = z · se / (p · log p)` (R's `survfit` passes `logse = FALSE`, dividing the SE by `p` first). This reproduces R's `conf.type = "log-log"` limits to the last bit.

### The `1 − KM` bias

The naive complement treats competing events as censoring and is returned alongside the CIF:

```
(1 − KM)(t) = 1 − Π_{t_j ≤ t} (1 − d_kj / n_j)   ≥   CIF_k(t)
Bias(t)     = (1 − KM)(t) − CIF_k(t)
```

The gap is monotone non-decreasing in the theory and shown explicitly in the figure and tables (`0.1488` at 36 months for group B in the demo).

### Gray (1988) test

A faithful port of the score statistic and covariance recursion in Robert Gray's `crstm.f` (the engine of `cmprsk::cuminc`): subdistribution-hazard weighted scores `s` and covariance `V`, with `χ² = s′ V⁻¹ s ~ χ²(G − 1)`. Supports two or more groups and a weight power `rho` (default 0). When the data contain **no competing events**, the subdistribution hazard equals the cause-specific hazard and the test is *exactly* the Mantel-Haenszel log-rank test; in that case the exact hypergeometric covariance is used so the statistic reproduces `survival::survdiff` to machine precision.

### Cause-specific Cox and Fine-Gray sHR

* **Cause-specific Cox** — competing events are censored; Breslow ties; Newton-Raphson with step-halving. Coefficients exponentiate to cause-specific hazard ratios (`csHR`).
* **Fine-Gray (1999)** — subdistribution hazard with inverse-probability-of-censoring weights. With `Ĝ(t−)` the left-continuous Kaplan-Meier estimate of the censoring distribution (event = censoring, and at a censoring time the risk set excludes subjects with a target/competing event at the same instant, matching `finegray`'s tie convention), a subject with a competing event at `t_j` stays at risk for a later target time `t_i` with weight

```
w_j(t_i) = Ĝ(t_i−) / Ĝ(t_j−)
```

The weighted Breslow partial likelihood is maximised by Newton-Raphson to give subdistribution hazard ratios (`sHR`), with model-based standard errors from the weighted information matrix.

---

## 与 R 4.6.1 实跑对账 / R parity

`examples/r_competing_risks_cross_check.R` uses only base R and the recommended `survival` package (`survfit`, `coxph`, `finegray`, `survdiff`) and prints 15 significant digits. On `data/demo_competing_risks.csv` the maximum absolute differences are:

| Quantity | R call | Max abs diff |
|---|---|---:|
| CIF point estimate | `survfit(Surv(time, factor(status)) ~ group)` | ≤ 4e-16 |
| CIF standard error | `survfit(...)$std.err` | ≤ 4e-16 |
| 95% log-log limits | `summary(..., conf.type="log-log")` | ≤ 4e-16 |
| Cause-specific Cox β, SE | `coxph(..., ties="breslow")` | ≤ 2e-14 |
| Fine-Gray sHR β, model SE | `finegray` + `coxph(weight=fgwt)` | ≤ 3e-16 |
| Gray → log-rank χ² | `survdiff(Surv(time, status==1) ~ group)` | ≤ 4e-14 |

Reproduce it locally:

```bash
Rscript examples/r_competing_risks_cross_check.R data/demo_competing_risks.csv
python3 -m unittest discover -s tests -v          # the suite parses those lines
```

The test suite runs the R script when `Rscript` is on `PATH` and falls back to a documented tolerance check otherwise; CI runs a dedicated R 4.6.1 job.

---

## Python API

```python
import csv
from cif_calc import (
    aalen_johansen, cif_at, km_bias_at, gray_test,
    fit_cause_specific_cox, fit_fine_gray, render_cif_svg,
)

rows = list(csv.DictReader(open("data/demo_competing_risks.csv")))
time = [float(r["time"]) for r in rows]
status = [int(r["status"]) for r in rows]

# Aalen-Johansen CIF, SE and log-log interval for cause 1
res = aalen_johansen(time, status, conf_level=0.95)
curve = res.curve(1)
print(cif_at(res, 1, 36), km_bias_at(res, 1, 36))

# Gray (1988) test across groups
g = gray_test(time, status, [r["group"] for r in rows], cause=1)
print(g.statistic, g.df, g.pvalue)

# Cause-specific Cox and Fine-Gray
cs = fit_cause_specific_cox(time, status, rows, ["age", "biomarker"], cause=1)
fg = fit_fine_gray(time, status, rows, ["age", "biomarker"], cause=1)
for coef in fg.coefficients:
    print(coef.name, coef.hr, coef.lower, coef.upper, coef.p)
```

---

## 出版级 SVG / Gallery

`scripts/make_gallery.py` renders two committed artifacts deterministically:

* `gallery/cif_curve_demo.svg` — the two-panel figure at the top of this page.
* `gallery/cif_summary_demo.md` — CIF, Gray test, cause-specific Cox and Fine-Gray tables.

All floats written to JSON/SVG are rounded before serialization and there is no timestamp, so re-rendering the same input gives the same bytes on macOS, glibc and different Python builds. CI re-renders and requires `git diff --exit-code`.

---

## 检索导览（8 语种）/ Reading guide

Background reading on the methods, in eight languages. Every link below exists in the site's published sitemap; the deep method pages are available in English and Chinese, and the Fine-Gray glossary entry is translated into all eight languages.

| Language | Fine-Gray / competing-risks glossary |
|---|---|
| English | https://jikeyan.cn/en/glossary/fine-gray-competing-risks/ |
| 简体中文 | https://jikeyan.cn/glossary/fine-gray-competing-risks/ |
| 日本語 | https://jikeyan.cn/ja/glossary/fine-gray-competing-risks/ |
| Español | https://jikeyan.cn/es/glossary/fine-gray-competing-risks/ |
| Deutsch | https://jikeyan.cn/de/glossary/fine-gray-competing-risks/ |
| 한국어 | https://jikeyan.cn/ko/glossary/fine-gray-competing-risks/ |
| Français | https://jikeyan.cn/fr/glossary/fine-gray-competing-risks/ |
| Português | https://jikeyan.cn/pt/glossary/fine-gray-competing-risks/ |

Method and reference pages:

* Competing-risks analysis — https://jikeyan.cn/en/stats/competing-risks-analysis/ · https://jikeyan.cn/stats/competing-risks-analysis/
* Cox regression — https://jikeyan.cn/en/stats/cox-regression/ · https://jikeyan.cn/stats/cox-regression/
* Kaplan-Meier and log-rank — https://jikeyan.cn/en/stats/kaplan-meier-logrank/ · https://jikeyan.cn/stats/kaplan-meier-logrank/
* Kaplan-Meier glossary — https://jikeyan.cn/en/glossary/kaplan-meier/ · https://jikeyan.cn/glossary/kaplan-meier/
* Proportional hazards glossary — https://jikeyan.cn/en/glossary/cox-proportional-hazards/ · https://jikeyan.cn/glossary/cox-proportional-hazards/
* Log-rank test glossary — https://jikeyan.cn/en/glossary/log-rank-test/ · https://jikeyan.cn/glossary/log-rank-test/
* Hazard ratio glossary — https://jikeyan.cn/en/glossary/hazard-ratio/ · https://jikeyan.cn/glossary/hazard-ratio/
* Survival-analysis phrasing — https://jikeyan.cn/en/phrases/survival-kaplan-meier-cox/ · https://jikeyan.cn/phrases/survival-kaplan-meier-cox/
* Log-rank calculator — https://jikeyan.cn/en/calculators/survival-logrank/ · https://jikeyan.cn/calculators/survival-logrank/

---

## 生态 / Ecosystem

Part of a 24-repository, zero-dependency clinical-research tool family (all public):

| Repository | Focus |
|---|---|
| [survival-analysis-km-logrank-cli](https://github.com/871922384/survival-analysis-km-logrank-cli) | Kaplan-Meier, log-rank, Cox, RMST, C-index |
| [clinical-regression-models-cli](https://github.com/871922384/clinical-regression-models-cli) | linear / logistic / Poisson regression |
| [clinical-table1-baseline-cli](https://github.com/871922384/clinical-table1-baseline-cli) | baseline Table 1 |
| [propensity-score-matching-cli](https://github.com/871922384/propensity-score-matching-cli) | propensity scores and matching |
| [clinical-multiple-testing-fdr-cli](https://github.com/871922384/clinical-multiple-testing-fdr-cli) | multiplicity and FDR |
| [missing-data-rubins-rules-cli](https://github.com/871922384/missing-data-rubins-rules-cli) | multiple imputation, Rubin's rules |
| [clinical-agreement-reliability-cli](https://github.com/871922384/clinical-agreement-reliability-cli) | kappa, ICC, Bland-Altman |
| [clinical-evidence-grading-grade-cli](https://github.com/871922384/clinical-evidence-grading-grade-cli) | GRADE evidence certainty |
| [diagnostic-test-accuracy-cli](https://github.com/871922384/diagnostic-test-accuracy-cli) | sensitivity, specificity, ROC-AUC |
| [meta-analysis-calculator-cli](https://github.com/871922384/meta-analysis-calculator-cli) | pooled effects, heterogeneity |
| [medical-sample-size-calculator](https://github.com/871922384/medical-sample-size-calculator) | sample-size and power |
| [clinical-trial-randomization-cli](https://github.com/871922384/clinical-trial-randomization-cli) | randomisation schemes |
| [clinical-research-figure-templates](https://github.com/871922384/clinical-research-figure-templates) | publication figure templates |
| [clinical-biostatistics-and-reporting-checklists](https://github.com/871922384/clinical-biostatistics-and-reporting-checklists) | reporting checklists |
| [clinical-research-and-shift-templates](https://github.com/871922384/clinical-research-and-shift-templates) | research and roster templates |
| [pubmed-doi-open-access-cli](https://github.com/871922384/pubmed-doi-open-access-cli) | literature lookup, open-access resolution |
| [open-biomedical-oa-journals](https://github.com/871922384/open-biomedical-oa-journals) | open-access journal index |
| [awesome-free-clinical-research-tools](https://github.com/871922384/awesome-free-clinical-research-tools) | tool catalogue |
| [awesome-shift-work-schedules-and-ics-templates](https://github.com/871922384/awesome-shift-work-schedules-and-ics-templates) | schedule helpers |
| [jikeyan-research-mcp](https://github.com/871922384/jikeyan-research-mcp) | research MCP server |
| [jikeyan-agent-skills](https://github.com/871922384/jikeyan-agent-skills) | agent skills |
| [external-validity-audit-prototype](https://github.com/871922384/external-validity-audit-prototype) | external-validity audit |
| [transportability-reproducibility-landscape](https://github.com/871922384/transportability-reproducibility-landscape) | transportability review |
| [reliability-aware-temporal-causal-discovery](https://github.com/871922384/reliability-aware-temporal-causal-discovery) | temporal causal discovery |

---

## 方法学边界 / Scope

This is a **methods library**, deliberately narrow:

* **Right-censored, single-event-time data only.** Interval censoring, left truncation, recurrent events and general multi-state models are out of scope.
* **Point estimates match R to machine precision; the estimators are the published ones** (Aalen-Johansen, Gray 1988, Breslow cause-specific Cox, Fine-Gray 1999). No penalisation, stratification, time-varying coefficients or competing-risks-adjusted C-index is included.
* **Fine-Gray standard errors are model-based** (weighted information). A cluster-robust sandwich is not exposed; for that use `coxph(..., cluster=id)` on a `finegray` data set.
* **The SVG renderer is fixed-layout** for the two-panel competing-risks figure; it is not a general plotting system.
* **Gray's test uses the exact log-rank branch when no competing events are present** and the faithful Gray covariance otherwise, which is why it matches both `survdiff` (degenerate case) and `cmprsk::cuminc` (competing case).

### 数据与用途声明 / Data and intended use

All bundled data are **100% synthetic teaching examples**, marked `synthetic_demo_only = yes` on every row. They contain no real patient information and no protected health information. The figures and tables are for **clinical-research methodology** (statistics and reporting) only: they are not a diagnosis, not individualised treatment advice, and not a substitute for a qualified statistician or clinician.

本项目内置数据全部为 100% 合成教学示例（每行标注 `synthetic_demo_only`），不含任何真实患者信息或受保护健康信息。图形与表格仅用于临床科研方法学演示，不构成医疗诊断或个体化治疗建议。

---

## Citation / License

If this library contributes to a paper, cite it via `CITATION.cff` and the method papers it implements:

* Aalen, O. O. (1978). Nonparametric inference for a family of counting processes. *Annals of Statistics* 6(4), 701–726.
* Gray, R. J. (1988). A class of K-sample tests for comparing the cumulative incidence of a competing risk. *Annals of Statistics* 16(3), 1141–1154.
* Fine, J. P., & Gray, R. J. (1999). A proportional hazards model for the subdistribution of a competing risk. *JASA* 94(446), 496–509.
* Choudhury, J. B. (2002). Non-parametric confidence interval estimation for competing risks analysis. *Statistics in Medicine* 21(12), 1739–1754.

MIT licensed — see [LICENSE](LICENSE).
