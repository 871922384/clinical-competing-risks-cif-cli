# Competing-risks demo summary

*Generated from `data/demo_competing_risks.csv` (100% synthetic, `synthetic_demo_only`).  Methods illustration only; not clinical advice.*

![Aalen-Johansen CIF and stacked incidence](cif_curve_demo.svg)

## Methods paragraph (copyable)

Competing-risks analysis included 240 subjects (A: n = 120, B: n = 120). The cumulative incidence of cause 1 was estimated with the Aalen-Johansen estimator; standard errors used the Aalen (1978) influence-function variance and 95% confidence intervals used the complementary log-log transformation. Cumulative incidence functions were compared across groups with Gray's (1988) K-sample test on the subdistribution hazard. Gray's test gave chi-square = 8.2139 on 1 degree of freedom (p = 0.004). The subdistribution hazard was modelled with Fine-Gray (1999) proportional subdistribution hazards regression using inverse-probability-of-censoring weights and Breslow ties, with covariates age, biomarker; associations are reported as subdistribution hazard ratios (sHR) with 95% Wald confidence intervals, and cause-specific Cox models treat competing events as censoring. Numbers at risk are reported at 12, 24, 36 time units. Analyses were performed with clinical-cif 1.0.0 in Python 3.10+ with no third-party runtime dependencies.

## Cumulative incidence (Aalen-Johansen)

### Cumulative incidence of cause 1 (Aalen-Johansen)

| Group | Time | N at risk | CIF | 95% CI (log-log) | SE | 1 − KM | Bias (1 − KM − CIF) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 12 | 78 | 0.1584 | 0.0983–0.2315 | 0.0343 | 0.1682 | 0.0098 |
| A | 24 | 48 | 0.2811 | 0.1987–0.3691 | 0.0440 | 0.3177 | 0.0366 |
| A | 36 | 31 | 0.3637 | 0.2696–0.4582 | 0.0487 | 0.4317 | 0.0680 |
| B | 12 | 59 | 0.2820 | 0.2010–0.3684 | 0.0432 | 0.3047 | 0.0227 |
| B | 24 | 26 | 0.4720 | 0.3721–0.5653 | 0.0497 | 0.5469 | 0.0750 |
| B | 36 | 12 | 0.6212 | 0.5148–0.7107 | 0.0502 | 0.7700 | 0.1488 |

*CIF from the Aalen-Johansen estimator; SE from the Aalen (1978) influence-function variance; intervals by the complementary log-log transform.  Bias columns show the over-estimate from treating competing events as censoring.*

## Gray (1988) test

### Gray (1988) test for cause 1

| Test | Groups | χ² | df | p |
|---|---|---:|---:|---:|
| Gray's K-sample | A, B | 8.2139 | 1 | 0.004 |

*Subdistribution-hazard score test (ρ = 0.0).  With no competing events this reduces exactly to the Mantel-Haenszel log-rank test.*

## Cause-specific Cox

### Cause-specific Cox (csHR), cause 1

n = 240, events = 122, log-likelihood = -538.1536, converged (4 iterations)

| Term | β | SE | HR (95% CI) | z | p |
|---|---:|---:|---|---:|---:|
| age | 0.0262 | 0.0084 | 1.027 (1.010–1.044) | 3.108 | 0.002 |
| biomarker | 0.2022 | 0.0918 | 1.224 (1.022–1.465) | 2.202 | 0.028 |

## Fine-Gray subdistribution hazard

### Fine-Gray (sHR), cause 1

n = 240, events = 122, log-likelihood = -583.5274, converged (4 iterations)

| Term | β | SE | HR (95% CI) | z | p |
|---|---:|---:|---|---:|---:|
| age | 0.0231 | 0.0086 | 1.023 (1.006–1.041) | 2.672 | 0.008 |
| biomarker | 0.2262 | 0.0920 | 1.254 (1.047–1.502) | 2.458 | 0.014 |

