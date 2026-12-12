"""Aalen-Johansen estimation of cumulative incidence functions (CIF).

For competing risks with states ``0 = censored/event-free`` and
``1..K = causes`` the Aalen-Johansen (1978) estimator of the cause-``k``
cumulative incidence is

.. math::

    \\hat F_k(t) = \\sum_{t_j \\le t} \\hat S(t_j^-)\\,\\frac{d_{kj}}{n_j},

where ``n_j`` is the number at risk at event time ``t_j``, ``d_{kj}`` the
number of cause-``k`` events and ``\\hat S`` the all-cause event-free
survival ``\\prod (1 - d_j / n_j)``.

Variance
--------
The standard error reported here is the infinitesimal-jackknife (Aalen 1978
influence-function) variance, accumulated subject by subject exactly as R's
``survival::survfit`` does for a multi-state ``Surv`` object.  It is
asymptotically identical to the plug-in Aalen / Choudhury (2002) variance but
finite-sample exact, so the numbers agree with R to ~1e-12 rather than to a
few digits.

Confidence intervals use the complementary log-log transformation that
``survfit(conf.type = "log-log")`` applies to state probabilities:

.. math::

    \\left[\\exp(-e^{\\,\\log(-\\log p) - z\\,se/\\log p}),\\;
          \\exp(-e^{\\,\\log(-\\log p) + z\\,se/\\log p})\\right].

The ``1 - KM`` curve, which naively treats competing events as censored, is
also returned; it always over-estimates the CIF, and the gap
``(1 - KM) - CIF`` is the classic bias that motivates competing-risks methods.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .stats_math import qnorm

__all__ = [
    "Curve",
    "AJResult",
    "aalen_johansen",
    "step_value",
    "loglog_ci",
]


@dataclass(frozen=True)
class Curve:
    """A step-function curve sampled at event times."""

    times: tuple[float, ...]
    values: tuple[float, ...]
    se: tuple[float, ...]
    lower: tuple[Optional[float], ...]
    upper: tuple[Optional[float], ...]


@dataclass
class AJResult:
    """Container for a full competing-risks Aalen-Johansen fit."""

    n: int
    event_times: tuple[float, ...]
    survival: tuple[float, ...]
    n_at_risk: tuple[int, ...]
    n_events: tuple[int, ...]
    events_by_cause: dict[int, tuple[int, ...]]
    curves: dict[int, Curve] = field(default_factory=dict)
    km_complement: dict[int, tuple[float, ...]] = field(default_factory=dict)
    conf_level: float = 0.95

    @property
    def causes(self) -> tuple[int, ...]:
        return tuple(sorted(self.curves))

    def curve(self, cause: int) -> Curve:
        if cause not in self.curves:
            raise KeyError(f"cause {cause} not present; causes are {self.causes}")
        return self.curves[cause]


def loglog_ci(p: float, se: float, z: float) -> tuple[Optional[float], Optional[float]]:
    """Complementary log-log interval, mirroring ``survfit``'s convention.

    ``None`` marks an undefined limit (R reports ``NA`` when ``p`` is 0 or 1
    with a non-zero standard error); a degenerate ``se == 0`` returns ``(p, p)``.
    """
    if se <= 0.0:
        return (p, p)
    if p <= 0.0:
        return (0.0, None)
    if p >= 1.0:
        return (None, 1.0)
    logp = math.log(p)
    # survfit calls its helper with logse = FALSE, i.e. it first turns the SE
    # of p into the SE of log(p) by dividing by p, then divides by log(p):
    #   se2 = z * (se / p) / log(p) = z * se / (p * log p).
    se2 = z * se / (p * logp)
    base = math.log(-math.log(p))
    lower = math.exp(-math.exp(base - se2))
    upper = math.exp(-math.exp(base + se2))
    return (lower, upper)


def step_value(times: Sequence[float], values: Sequence[float], t: float) -> float:
    """Right-continuous value of a step function at ``t`` (0 before first time)."""
    value = 0.0
    for ti, vi in zip(times, values):
        if ti <= t:
            value = vi
        else:
            break
    return value


def aalen_johansen(
    times: Sequence[float],
    status: Sequence[int],
    conf_level: float = 0.95,
) -> AJResult:
    """Fit the Aalen-Johansen CIF for every cause in ``status``.

    Parameters
    ----------
    times : sequence of float
        Follow-up times (right-censored).
    status : sequence of int
        ``0`` censored, ``1`` target cause, ``2, 3, ...`` competing causes.
    conf_level : float
        Confidence level for the log-log interval.
    """
    times = [float(t) for t in times]
    status = [int(s) for s in status]
    if len(times) != len(status):
        raise ValueError("times and status must have the same length")
    if not times:
        raise ValueError("empty input")
    if any(t < 0 for t in times):
        raise ValueError("times must be non-negative")

    n = len(times)
    causes = sorted({s for s in status if s != 0})
    if not causes:
        raise ValueError("no events found (all status are 0)")
    states = [0] + causes
    state_index = {s: i for i, s in enumerate(states)}
    nstate = len(states)

    event_times = sorted({t for t, s in zip(times, status) if s != 0})
    z = qnorm(1.0 - (1.0 - conf_level) / 2.0)

    # Influence vectors U_i(t), one per subject; p is the state distribution.
    U = [[0.0] * nstate for _ in range(n)]
    p = [1.0] + [0.0] * (nstate - 1)

    surv_rows: list[float] = []
    nrisk_rows: list[int] = []
    nevent_rows: list[int] = []
    events_by_cause: dict[int, list[int]] = {c: [] for c in causes}
    cif_rows: dict[int, list[float]] = {c: [] for c in causes}
    se_rows: dict[int, list[float]] = {c: [] for c in causes}
    lo_rows: dict[int, list[Optional[float]]] = {c: [] for c in causes}
    hi_rows: dict[int, list[Optional[float]]] = {c: [] for c in causes}

    # Precompute the at-risk sets incrementally (sorted by time).
    order = sorted(range(n), key=lambda i: times[i])

    for t in event_times:
        at_risk = [i for i in range(n) if times[i] >= t]
        events = [(i, status[i]) for i in range(n) if times[i] == t and status[i] != 0]
        Y = len(at_risk)
        d = len(events)
        dk = {c: 0 for c in causes}
        for _, c in events:
            dk[c] += 1
        p0 = p[0]

        # (1) Propagate the influence through the transition matrix (I + H).
        for i in range(n):
            u0 = U[i][0]
            U[i][0] = u0 * (1.0 - d / Y)
            for c in causes:
                U[i][state_index[c]] += u0 * dk[c] / Y

        # (2) Direct influence of the realised transitions.
        for i, c in events:
            U[i][0] -= p0 / Y
            U[i][state_index[c]] += p0 / Y

        # (3) Influence from estimating the at-risk denominator.
        for c in causes:
            if dk[c] > 0:
                htemp = dk[c] / (Y * Y)
                for i in at_risk:
                    U[i][0] += p0 * htemp
                    U[i][state_index[c]] -= p0 * htemp

        # (4) Update the state distribution in the same order as survfit.
        p[0] = p0 * (1.0 - d / Y)
        for c in causes:
            p[state_index[c]] += p0 * dk[c] / Y

        surv_rows.append(p[0])
        nrisk_rows.append(Y)
        nevent_rows.append(d)
        for c in causes:
            j = state_index[c]
            value = p[j]
            var = 0.0
            for i in range(n):
                var += U[i][j] * U[i][j]
            se = math.sqrt(var) if var > 0.0 else 0.0
            lower, upper = loglog_ci(value, se, z)
            cif_rows[c].append(value)
            se_rows[c].append(se)
            lo_rows[c].append(lower)
            hi_rows[c].append(upper)
            events_by_cause[c].append(dk[c])

    # Naive 1 - KM per cause (competing events treated as censoring).
    km_complement: dict[int, list[float]] = {}
    for c in causes:
        surv = 1.0
        out: list[float] = []
        for t, Y, dk in zip(event_times, nrisk_rows, events_by_cause[c]):
            if dk > 0 and Y > 0:
                surv *= 1.0 - dk / Y
            out.append(1.0 - surv)
        km_complement[c] = out

    curves = {
        c: Curve(
            times=tuple(event_times),
            values=tuple(cif_rows[c]),
            se=tuple(se_rows[c]),
            lower=tuple(lo_rows[c]),
            upper=tuple(hi_rows[c]),
        )
        for c in causes
    }

    return AJResult(
        n=n,
        event_times=tuple(event_times),
        survival=tuple(surv_rows),
        n_at_risk=tuple(nrisk_rows),
        n_events=tuple(nevent_rows),
        events_by_cause={c: tuple(v) for c, v in events_by_cause.items()},
        curves=curves,
        km_complement={c: tuple(v) for c, v in km_complement.items()},
        conf_level=conf_level,
    )


def risk_table(
    times: Sequence[float],
    status: Sequence[int],
    landmarks: Sequence[float],
) -> list[int]:
    """Number still at risk (no event, not censored) at each landmark."""
    return [sum(1 for t in times if t >= lm) for lm in landmarks]


def cif_at(result: AJResult, cause: int, t: float) -> float:
    """CIF of ``cause`` at time ``t`` (right-continuous step evaluation)."""
    return step_value(result.curve(cause).times, result.curve(cause).values, t)


def km_bias_at(result: AJResult, cause: int, t: float) -> float:
    """Bias ``(1 - KM)(t) - CIF(t)`` of the naive complement at ``t``."""
    km = step_value(result.event_times, result.km_complement[cause], t)
    return km - cif_at(result, cause, t)
