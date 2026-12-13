"""Small, dependency-free numerical kernels used across the library.

Everything here is implemented from the primary references so that the
package never needs SciPy:

* ``qnorm``   -- Wichura's AS241 (PPND16) rational approximation, accurate to
                roughly 1e-16 in the central region and to full double
                precision in the tails (the same routine R's ``qnorm`` family
                descends from).
* ``norm_cdf`` -- ``0.5 * erfc(-x / sqrt 2)``.
* ``chi2_sf``  -- regularized upper incomplete gamma ``Q(df/2, x/2)`` with the
                classic series / continued-fraction split (Numerical Recipes),
                matching ``R``'s ``pchisq(..., lower.tail = FALSE)``.
* ``quantize`` -- round a float to a fixed number of significant digits before
                it is written to a deterministic artifact (JSON / SVG).  This
                keeps gallery files byte-identical across macOS libm, glibc and
                different Python builds, where the last one or two bits of the
                incomplete-gamma tail can otherwise differ.
"""

from __future__ import annotations

import math

__all__ = ["qnorm", "norm_cdf", "chi2_sf", "quantize"]


def qnorm(p: float) -> float:
    """Inverse standard normal CDF, Wichura (1988) AS241 PPND16.

    Returns ``-inf`` / ``+inf`` at ``p <= 0`` / ``p >= 1``.
    """
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf

    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        num = (
            ((((((r * 2509.0809287301226727 + 33430.575583588128105) * r
                 + 67265.770927008700853) * r + 45921.953931549871457) * r
               + 13731.693765509461125) * r + 1971.5909503065514427) * r
             + 133.14166789178437745) * r + 3.387132872796377
        )
        den = (
            ((((((r * 5226.495278852545925 + 28729.085735721942674) * r
                 + 39307.89580009271061) * r + 21213.794301586595867) * r
               + 5394.1960214247511077) * r + 687.1870074920579083) * r
             + 42.313330701600911252) * r + 1.0
        )
        return q * num / den

    # Tail: work on the smaller tail probability.
    r = p if q < 0.0 else 1.0 - p
    r = math.sqrt(-math.log(r))
    if r <= 5.0:
        r -= 1.6
        num = (
            ((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r
                 + 0.24178072517745061177) * r + 1.27045825245236838258) * r
               + 3.64784832476320460504) * r + 5.7694972214606914055) * r
             + 4.6303378461565452959) * r + 1.42343711074968357734
        )
        den = (
            ((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r
                 + 0.0151986665636164571966) * r + 0.14810397642748007459) * r
               + 0.68976733498510000455) * r + 1.6763848301838038494) * r
             + 2.05319162663775882187) * r + 1.0
        )
        val = num / den
    else:
        r -= 5.0
        num = (
            ((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r
                 + 0.0012426609473880784386) * r + 0.026532189526576123093) * r
               + 0.29656057182850489123) * r + 1.7848265399172913358) * r
             + 5.4637849111641143699) * r + 6.6579046435011037772
        )
        den = (
            ((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r
                 + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r
               + 0.0148753612908506148525) * r + 0.13692988092273580531) * r
             + 0.59983220655588793769) * r + 1.0
        )
        val = num / den

    return val if q > 0.0 else -val


def norm_cdf(x: float) -> float:
    """Standard normal CDF, computed through ``erfc`` for stability."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _gammainc_series(a: float, x: float) -> float:
    """Regularized lower incomplete gamma ``P(a, x)`` by power series."""
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(1, 10000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-16:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gammainc_cf(a: float, x: float) -> float:
    """Regularized upper incomplete gamma ``Q(a, x)`` by continued fraction."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function ``Q(a, x)``."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gammainc_series(a, x)
    return _gammainc_cf(a, x)


def chi2_sf(x: float, df: float) -> float:
    """Upper-tail chi-square survival function ``P(X > x)``."""
    if df <= 0.0:
        raise ValueError("degrees of freedom must be positive")
    if x <= 0.0:
        return 1.0
    return gammaincc(df / 2.0, x / 2.0)


def quantize(x: float, sig: int = 12) -> float | None:
    """Round ``x`` to ``sig`` significant digits for deterministic output.

    Non-finite values map to ``None`` (serialized as JSON ``null``) so that a
    gallery file never contains platform-dependent ``inf`` / ``nan`` spellings.
    """
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    if x == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(x)))
    digits = sig - 1 - exponent
    if digits > 320:
        return x
    if digits < -320:
        return 0.0
    return round(x, digits)
