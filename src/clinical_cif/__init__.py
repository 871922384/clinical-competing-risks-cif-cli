"""Clinical competing-risks survival analysis in pure Python.

Public API
----------
``aalen_johansen``        Aalen-Johansen CIF with Aalen influence-function SE.
``gray_test``             Gray (1988) K-sample subdistribution-hazard test.
``fit_cause_specific_cox`` Cause-specific Cox model (Breslow ties).
``fit_fine_gray``         Fine-Gray (1999) subdistribution hazard model (IPCW).
``render_cif_svg``        Deterministic two-panel publication SVG.

No third-party runtime dependencies; Python 3.10+.
"""

from .aalen_johansen import AJResult, Curve, aalen_johansen, cif_at, km_bias_at, step_value
from .gray_test import GrayResult, gray_test
from .models import Coefficient, ModelResult, fit_cause_specific_cox, fit_fine_gray
from .svg_plots import render_cif_svg

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AJResult",
    "Curve",
    "aalen_johansen",
    "cif_at",
    "km_bias_at",
    "step_value",
    "GrayResult",
    "gray_test",
    "Coefficient",
    "ModelResult",
    "fit_cause_specific_cox",
    "fit_fine_gray",
    "render_cif_svg",
]
