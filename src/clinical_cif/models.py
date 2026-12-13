"""Cause-specific Cox and Fine-Gray subdistribution hazard regression.

Both models share a single Breslow-ties Newton-Raphson partial-likelihood
solver; they differ only in the risk-set weights.

Cause-specific Cox
    Competing events are treated as censoring.  With ``d_t`` events at time
    ``t`` the Breslow partial likelihood is

    .. math:: \\ell(\\beta) = \\sum_{t_i \\text{ event}} \\beta'z_i
              - \\sum_t d_t \\log \\sum_{j \\in R(t)} e^{\\beta'z_j},

    whose exponentiated coefficients are the cause-specific hazard ratios
    (``csHR``), cross-checked against ``coxph(ties = "breslow")``.

Fine-Gray (1999)
    The subdistribution hazard uses inverse-probability-of-censoring weights
    (IPCW).  Let ``\\hat G(t-)`` be the left-continuous Kaplan-Meier estimate of
    the censoring distribution (event = censoring).  A subject with a competing
    event at ``t_j`` stays in the risk set for a later target-event time ``t_i``
    with weight ``\\hat G(t_i-) / \\hat G(t_j-)``; event-free and target-event
    subjects carry weight 1.  The weighted partial likelihood is maximised by
    Newton-Raphson to give subdistribution hazard ratios (``sHR``),
    cross-checked against ``coxph`` on a ``finegray()`` data set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

from .stats_math import norm_cdf, qnorm

__all__ = [
    "Coefficient",
    "ModelResult",
    "build_design",
    "censoring_km",
    "fit_cause_specific_cox",
    "fit_fine_gray",
]


@dataclass(frozen=True)
class Coefficient:
    """One regression term: coefficient, SE, z, p, hazard ratio and 95% CI."""

    name: str
    beta: float
    se: float
    z: float
    p: float
    hr: float
    lower: float
    upper: float


@dataclass
class ModelResult:
    """Full fit for a cause-specific Cox or Fine-Gray model."""

    model: str
    cause: int
    n: int
    events: int
    covariates: tuple[str, ...]
    coefficients: tuple[Coefficient, ...]
    loglik: float
    loglik_null: float
    iterations: int
    converged: bool


# --------------------------------------------------------------------------
# Small dense linear algebra (p is tiny in clinical models).
# --------------------------------------------------------------------------

def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(a)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-14:
            raise ValueError("singular information matrix")
        m[col], m[pivot] = m[pivot], m[col]
        inv = 1.0 / m[col][col]
        m[col] = [v * inv for v in m[col]]
        for row in range(n):
            if row != col and m[row][col] != 0.0:
                f = m[row][col]
                m[row] = [x - f * y for x, y in zip(m[row], m[col])]
    return [m[i][n] for i in range(n)]


def _inverse(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    m = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-14:
            raise ValueError("singular information matrix")
        m[col], m[pivot] = m[pivot], m[col]
        inv = 1.0 / m[col][col]
        m[col] = [v * inv for v in m[col]]
        for row in range(n):
            if row != col and m[row][col] != 0.0:
                f = m[row][col]
                m[row] = [x - f * y for x, y in zip(m[row], m[col])]
    return [row[n:] for row in m]


# --------------------------------------------------------------------------
# Design matrix.
# --------------------------------------------------------------------------

def build_design(
    rows: Sequence[dict],
    covariates: Sequence[str],
) -> tuple[list[list[float]], list[str]]:
    """Numeric design matrix from named columns.

    Numeric columns pass through unchanged.  A non-numeric column with ``k``
    levels becomes ``k - 1`` 0/1 indicators (alphabetically first level is the
    reference), matching R's default ``factor`` contrast coding.
    """
    columns: list[list[float]] = []
    names: list[str] = []
    n = len(rows)
    for cov in covariates:
        raw = [r[cov] for r in rows]
        numeric = True
        values: list[float] = []
        for v in raw:
            try:
                values.append(float(v))
            except (TypeError, ValueError):
                numeric = False
                break
        if numeric:
            columns.append(values)
            names.append(cov)
        else:
            levels = sorted({str(v) for v in raw})
            if len(levels) < 2:
                raise ValueError(f"covariate {cov!r} is constant")
            for level in levels[1:]:
                columns.append([1.0 if str(v) == level else 0.0 for v in raw])
                names.append(f"{cov}={level}")
    x = [[columns[c][i] for c in range(len(columns))] for i in range(n)]
    return x, names


# --------------------------------------------------------------------------
# Censoring distribution for the Fine-Gray IPCW weights.
# --------------------------------------------------------------------------

def censoring_km(times: Sequence[float], status: Sequence[int]) -> Callable[[float], float]:
    """Left-continuous Kaplan-Meier estimate of ``G(t-) = P(C >= t)``.

    At a censoring time ``t`` the risk set excludes subjects who have a
    *competing or target event at the same t* (they are treated as leaving an
    instant earlier), which is exactly the tie convention used by
    ``survival::finegray``.  Reproducing it makes the IPCW weights agree with
    ``finegray`` to machine precision.
    """
    times = [float(t) for t in times]
    status = [int(s) for s in status]
    censor_times = sorted({t for t, s in zip(times, status) if s == 0})
    grid = [0.0]
    values = [1.0]
    g = 1.0
    for t in censor_times:
        dc = sum(1 for tt, s in zip(times, status) if tt == t and s == 0)
        n = sum(1 for tt in times if tt > t) + dc
        if n > 0 and dc > 0:
            g *= 1.0 - dc / n
            grid.append(t)
            values.append(g)

    def G_at(t: float) -> float:
        # Left-continuous: keep drops that occur strictly before t.
        value = 1.0
        for ti, gi in zip(grid, values):
            if ti < t:
                value = gi
            else:
                break
        return value if value > 1e-12 else 1e-12

    return G_at


# --------------------------------------------------------------------------
# Generic Breslow solver.
# --------------------------------------------------------------------------

def _evaluate(
    x: list[list[float]],
    event: list[int],
    times: list[float],
    event_times: list[float],
    weight_at: Callable[[float, int], float],
    beta: list[float],
) -> tuple[float, list[float], list[list[float]]]:
    n = len(x)
    p = len(beta)
    ll = 0.0
    grad = [0.0] * p
    hess = [[0.0] * p for _ in range(p)]

    event_by_time = {t: [] for t in event_times}
    for j in range(n):
        if event[j] and times[j] in event_by_time:
            event_by_time[times[j]].append(j)

    for t in event_times:
        d = len(event_by_time[t])
        weights = [weight_at(t, j) for j in range(n)]
        entries = [(w, x[j]) for j, w in enumerate(weights) if w > 0.0]
        if not entries or d == 0:
            continue
        max_eta = max(_dot(beta, xj) for _, xj in entries)
        s0 = 0.0
        s1 = [0.0] * p
        s2 = [[0.0] * p for _ in range(p)]
        for w, xj in entries:
            e = w * math.exp(_dot(beta, xj) - max_eta)
            s0 += e
            for a in range(p):
                s1[a] += e * xj[a]
                for b in range(p):
                    s2[a][b] += e * xj[a] * xj[b]
        ll -= d * (math.log(s0) + max_eta)
        mean = [s1[a] / s0 for a in range(p)]
        for a in range(p):
            grad[a] -= d * mean[a]
            for b in range(p):
                hess[a][b] -= d * (s2[a][b] / s0 - mean[a] * mean[b])
        for j in event_by_time[t]:
            ll += _dot(beta, x[j])
            for a in range(p):
                grad[a] += x[j][a]
    return ll, grad, hess


def _fit(
    x: list[list[float]],
    event: list[int],
    times: list[float],
    event_times: list[float],
    weight_at: Callable[[float, int], float],
    names: list[str],
    model: str,
    cause: int,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> ModelResult:
    p = len(names)
    beta = [0.0] * p

    ll, grad, hess = _evaluate(x, event, times, event_times, weight_at, beta)
    ll_null = ll

    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        info = [[-hess[a][b] for b in range(p)] for a in range(p)]
        try:
            delta = _solve(info, grad)
        except ValueError:
            break
        step = 1.0
        improved = False
        while step > 1e-8:
            candidate = [beta[a] + step * delta[a] for a in range(p)]
            ll_new, grad_new, hess_new = _evaluate(
                x, event, times, event_times, weight_at, candidate
            )
            if ll_new >= ll:
                beta, ll, grad, hess = candidate, ll_new, grad_new, hess_new
                improved = True
                break
            step *= 0.5
        if not improved:
            break
        if max(abs(step * d) for d in delta) < tol:
            converged = True
            break

    info = [[-hess[a][b] for b in range(p)] for a in range(p)]
    try:
        cov = _inverse(info)
        se = [math.sqrt(max(cov[a][a], 0.0)) for a in range(p)]
    except ValueError:
        se = [float("nan")] * p

    zval = qnorm(0.975)
    coefficients = []
    for name, b, s in zip(names, beta, se):
        if s > 0 and math.isfinite(s):
            z = b / s
            pval = 2.0 * norm_cdf(-abs(z))
            lower = math.exp(b - zval * s)
            upper = math.exp(b + zval * s)
        else:
            z = pval = lower = upper = float("nan")
        coefficients.append(
            Coefficient(
                name=name,
                beta=b,
                se=s,
                z=z,
                p=pval,
                hr=math.exp(b),
                lower=lower,
                upper=upper,
            )
        )

    events = sum(event)
    return ModelResult(
        model=model,
        cause=cause,
        n=len(x),
        events=events,
        covariates=tuple(names),
        coefficients=tuple(coefficients),
        loglik=ll,
        loglik_null=ll_null,
        iterations=iterations,
        converged=converged,
    )


def fit_cause_specific_cox(
    times: Sequence[float],
    status: Sequence[int],
    rows: Sequence[dict],
    covariates: Sequence[str],
    cause: int = 1,
) -> ModelResult:
    """Cause-specific Cox model: competing events are censored."""
    times = [float(t) for t in times]
    status = [int(s) for s in status]
    x, names = build_design(rows, covariates)
    event = [1 if s == cause else 0 for s in status]
    if sum(event) == 0:
        raise ValueError("no events of the requested cause")
    event_times = sorted({t for t, e in zip(times, event) if e})

    def weight_at(t: float, j: int) -> float:
        return 1.0 if times[j] >= t else 0.0

    return _fit(x, event, times, event_times, weight_at, names,
                model="cause-specific-cox", cause=cause)


def fit_fine_gray(
    times: Sequence[float],
    status: Sequence[int],
    rows: Sequence[dict],
    covariates: Sequence[str],
    cause: int = 1,
) -> ModelResult:
    """Fine-Gray subdistribution hazard model with censoring IPCW."""
    times = [float(t) for t in times]
    status = [int(s) for s in status]
    x, names = build_design(rows, covariates)
    event = [1 if s == cause else 0 for s in status]
    if sum(event) == 0:
        raise ValueError("no events of the requested cause")
    event_times = sorted({t for t, e in zip(times, event) if e})
    G_at = censoring_km(times, status)

    def weight_at(t: float, j: int) -> float:
        tj = times[j]
        if tj >= t:
            return 1.0
        sj = status[j]
        if sj != 0 and sj != cause:  # competing event, earlier than t
            return G_at(t) / G_at(tj)
        return 0.0

    return _fit(x, event, times, event_times, weight_at, names,
                model="fine-gray", cause=cause)
