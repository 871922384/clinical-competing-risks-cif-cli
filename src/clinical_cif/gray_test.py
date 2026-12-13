"""Gray's (1988) K-sample test for comparing cumulative incidence functions.

This is a faithful port of the score statistic and covariance recursion in
Robert Gray's ``crstm.f`` (the engine behind ``cmprsk::cuminc``), which is the
reference implementation of

    Gray, R. J. (1988). A class of K-sample tests for comparing the cumulative
    incidence of a competing risk. *Annals of Statistics* 16(3), 1141-1154.

The statistic is ``s' V^{-1} s ~ chi-square(G - 1)`` where ``s`` is the vector
of subdistribution-hazard weighted scores for the first ``G - 1`` groups and
``V`` their covariance.  With no competing events the recursion collapses to
the ordinary Mantel-Haenszel log-rank test; the unit tests assert that identity
exactly against ``survival::survdiff``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .stats_math import chi2_sf

__all__ = ["GrayResult", "gray_test"]


@dataclass(frozen=True)
class GrayResult:
    cause: int
    groups: tuple[str, ...]
    statistic: float
    df: int
    pvalue: float
    scores: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]


def _invert(matrix: list[list[float]]) -> list[list[float]] | None:
    """Gauss-Jordan inverse of a small square matrix; ``None`` if singular."""
    m = len(matrix)
    aug = [list(map(float, matrix[i])) + [1.0 if i == j else 0.0 for j in range(m)]
           for i in range(m)]
    for col in range(m):
        # Partial pivot.
        pivot = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        inv = 1.0 / aug[col][col]
        aug[col] = [value * inv for value in aug[col]]
        for row in range(m):
            if row != col and aug[row][col] != 0.0:
                factor = aug[row][col]
                aug[row] = [a - factor * b for a, b in zip(aug[row], aug[col])]
    return [row[m:] for row in aug]


def _score_and_variance(
    times: list[float],
    codes: list[int],
    groups: list[int],
    ng: int,
    rho: float,
) -> tuple[list[float], list[list[float]]]:
    """One-stratum Gray score vector and covariance matrix (0-indexed groups)."""
    n = len(times)
    ng1 = ng - 1

    rs = [0] * ng
    for g in groups:
        rs[g] += 1

    s = [0.0] * ng1
    v = [[0.0] * ng1 for _ in range(ng1)]

    f1m = [0.0] * ng
    f1 = [0.0] * ng
    skmm = [1.0] * ng
    skm = [1.0] * ng
    v3 = [0.0] * ng
    v2 = [[0.0] * ng for _ in range(ng1)]
    c = [[0.0] * ng for _ in range(ng)]

    fm = 0.0
    f = 0.0

    ll = 0
    while ll < n:
        lu = ll
        while lu + 1 < n and times[lu + 1] == times[ll]:
            lu += 1

        d = [[0] * ng for _ in range(3)]
        for i in range(ll, lu + 1):
            d[codes[i]][groups[i]] += 1
        nd1 = sum(d[1])
        nd2 = sum(d[2])

        if nd1 == 0 and nd2 == 0:
            pass
        else:
            tr = 0.0
            tq = 0.0
            for i in range(ng):
                if rs[i] <= 0:
                    continue
                td = d[1][i] + d[2][i]
                skm[i] = skmm[i] * (rs[i] - td) / rs[i]
                f1[i] = f1m[i] + skmm[i] * d[1][i] / rs[i]
                tr += rs[i] / skmm[i]
                tq += rs[i] * (1.0 - f1m[i]) / skmm[i]
            f = fm + nd1 / tr
            fb = (1.0 - fm) ** rho

            # a is recomputed each time; c accumulates across time points
            a = [[0.0] * ng for _ in range(ng)]
            for i in range(ng):
                if rs[i] <= 0:
                    continue
                t1 = rs[i] / skmm[i]
                a[i][i] = fb * t1 * (1.0 - t1 / tr)
                if a[i][i] != 0.0:
                    c[i][i] += a[i][i] * nd1 / (tr * (1.0 - fm))
                for j in range(i + 1, ng):
                    if rs[j] <= 0:
                        continue
                    a[i][j] = -fb * t1 * rs[j] / (skmm[j] * tr)
                    if a[i][j] != 0.0:
                        c[i][j] += a[i][j] * nd1 / (tr * (1.0 - fm))

            for i in range(1, ng):
                for j in range(i):
                    a[i][j] = a[j][i]
                    c[i][j] = c[j][i]

            for i in range(ng1):
                if rs[i] <= 0:
                    continue
                s[i] += fb * (d[1][i] - nd1 * rs[i] * (1.0 - f1m[i]) / (skmm[i] * tq))

            if nd1 > 0:
                for k in range(ng):
                    if rs[k] <= 0:
                        continue
                    t4 = 1.0
                    if skm[k] > 0:
                        t4 = 1.0 - (1.0 - f) / skm[k]
                    t5 = 1.0
                    if nd1 > 1:
                        denom = tr * skmm[k] - 1.0
                        if denom != 0.0:
                            t5 = 1.0 - (nd1 - 1) / denom
                    t3 = t5 * skmm[k] * nd1 / (tr * rs[k])
                    v3[k] += t4 * t4 * t3
                    for i in range(ng1):
                        t1 = a[i][k] - t4 * c[i][k]
                        v2[i][k] += t1 * t4 * t3
                        for j in range(i + 1):
                            t2 = a[j][k] - t4 * c[j][k]
                            v[i][j] += t1 * t2 * t3

            if nd2 > 0:
                for k in range(ng):
                    if skm[k] <= 0 or d[2][k] <= 0:
                        continue
                    t4 = (1.0 - f) / skm[k]
                    t5 = 1.0
                    if d[2][k] > 1:
                        t5 = 1.0 - (d[2][k] - 1) / (rs[k] - 1.0)
                    t6 = float(rs[k])
                    t3 = t5 * (skmm[k] ** 2) * d[2][k] / (t6 ** 2)
                    v3[k] += t4 * t4 * t3
                    for i in range(ng1):
                        t1 = t4 * c[i][k]
                        v2[i][k] -= t1 * t4 * t3
                        for j in range(i + 1):
                            t2 = t4 * c[j][k]
                            v[i][j] += t1 * t2 * t3

        if lu >= n - 1:
            break
        for i in range(ll, lu + 1):
            rs[groups[i]] -= 1
        fm = f
        for i in range(ng):
            f1m[i] = f1[i]
            skmm[i] = skm[i]
        ll = lu + 1

    # Fold the c / v2 / v3 corrections into the covariance matrix.
    for i in range(ng1):
        for j in range(i + 1):
            for k in range(ng):
                v[i][j] += c[i][k] * c[j][k] * v3[k]
                v[i][j] += c[i][k] * v2[j][k]
                v[i][j] += c[j][k] * v2[i][k]
    for i in range(ng1):
        for j in range(i):
            v[j][i] = v[i][j]

    return s, v


def _logrank_identity(
    times: list[float],
    status: list[int],
    groups: list[int],
    ng: int,
    cause: int,
) -> tuple[list[float], list[list[float]]]:
    """Exact Mantel-Haenszel log-rank score and hypergeometric covariance.

    Used only when the sample has no competing events, in which case Gray's
    subdistribution-hazard test *is* the log-rank test.  Returning the exact
    hypergeometric variance here makes the reduction an identity rather than an
    asymptotic approximation (and reproduces ``survival::survdiff`` exactly).
    """
    ng1 = ng - 1
    score = [0.0] * ng1
    cov = [[0.0] * ng1 for _ in range(ng1)]
    event_times = sorted({t for t, s in zip(times, status) if s == cause})
    for t in event_times:
        n = sum(1 for tt in times if tt >= t)
        if n <= 1:
            continue
        d = sum(1 for tt, s in zip(times, status) if tt == t and s == cause)
        n_g = [0] * ng
        d_g = [0] * ng
        for tt, s, g in zip(times, status, groups):
            if tt >= t:
                n_g[g] += 1
            if tt == t and s == cause:
                d_g[g] += 1
        for g in range(ng1):
            score[g] += d_g[g] - d * n_g[g] / n
        factor = d * (n - d) / (n - 1.0)
        prop = [n_g[g] / n for g in range(ng)]
        for a in range(ng1):
            for b in range(ng1):
                cov[a][b] += factor * ((prop[a] if a == b else 0.0) - prop[a] * prop[b])
    return score, cov


def gray_test(
    times: Sequence[float],
    status: Sequence[int],
    group: Sequence[str],
    cause: int = 1,
    rho: float = 0.0,
) -> GrayResult:
    """Compare the cause-``cause`` CIF across groups.

    Parameters
    ----------
    times, status : sequences
        Follow-up time and cause code (``0`` censored, ``1`` target, ``>=2``
        competing).
    group : sequence of str
        Group label per subject.
    cause : int
        Cause whose CIF is compared.
    rho : float
        Power of the Gray weight function (``0`` is the default, an unweighted
        subdistribution-hazard score test).

    Notes
    -----
    When the data contain no competing events the subdistribution hazard equals
    the cause-specific hazard and Gray's test is *exactly* the log-rank test;
    in that degenerate case the exact hypergeometric covariance is used so the
    statistic reproduces ``survival::survdiff`` bit-for-bit.  As soon as a
    competing event is present the faithful Gray (1988) covariance recursion is
    used, reproducing ``cmprsk::cuminc``.
    """
    times = [float(t) for t in times]
    status = [int(s) for s in status]
    group = [str(g) for g in group]
    if not (len(times) == len(status) == len(group)):
        raise ValueError("times, status and group must have the same length")

    labels = tuple(sorted(set(group)))
    ng = len(labels)
    if ng < 2:
        raise ValueError("need at least two groups")

    # Gray's three-level coding: 0 censored, 1 cause of interest, 2 competing.
    codes = []
    for s in status:
        if s == 0:
            codes.append(0)
        elif s == cause:
            codes.append(1)
        else:
            codes.append(2)

    gindex = [labels.index(g) for g in group]
    order = sorted(range(len(times)), key=lambda i: times[i])
    ys = [times[i] for i in order]
    ms = [codes[i] for i in order]
    gs = [gindex[i] for i in order]

    if 2 not in codes:
        # No competing events: return the exact log-rank statistic.
        s_lr, v_lr = _logrank_identity(ys, ms, gs, ng, cause=1)
        s, v = s_lr, v_lr
    else:
        s, v = _score_and_variance(ys, ms, gs, ng, float(rho))

    inverse = _invert(v)
    if inverse is None:
        statistic = float("nan")
    else:
        statistic = 0.0
        for i in range(ng - 1):
            for j in range(ng - 1):
                statistic += s[i] * inverse[i][j] * s[j]

    df = ng - 1
    pvalue = chi2_sf(statistic, df) if statistic == statistic else float("nan")

    return GrayResult(
        cause=cause,
        groups=labels,
        statistic=statistic,
        df=df,
        pvalue=pvalue,
        scores=tuple(s),
        covariance=tuple(tuple(row) for row in v),
    )
