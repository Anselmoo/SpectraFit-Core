"""Which shapes count as a signal peak when the number of peaks in a case is varied."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from oracles._engine_nested import _is_peak_component
from oracles.models import MODEL_REGISTRY

_PEAKS = {
    "asym_ir",
    "breit_wigner",
    "doniach_sunjic",
    "exp_conv_exp",
    "exp_gaussian",
    "exp_gaussian_left",
    "fano",
    "gaussian",
    "harmonic_ir",
    "log_normal",
    "lorentzian",
    "moffat",
    "pci_approx",
    "pearson7",
    "pseudo_voigt",
    "skewed_gaussian",
    "split_gaussian",
    "split_pearson7",
    "students_t",
    "true_voigt",
    "voigt",
}
_OTHERS = {
    "arctan_step",
    "cauchy_dispersion",
    "constant",
    "double_exponential",
    "erfc_step",
    "exp_conv_exp_step",
    "exp_gaussian_step",
    "exp_over_linear",
    "generalised_logistic",
    "hill",
    "irf_exp",
    "kww",
    "linear",
    "logarithmic",
    "mgh09_rational",
    "polynomial2",
    "power_law_offset",
    "power_saturation",
    "quadratic",
    "rational_cubic",
    "saturating_exponential",
    "sinusoid",
    "tanh_step",
    "tauc",
}


def test_every_shape_is_a_peak_or_not() -> None:
    """A new shape has to be put into one of the two lists."""
    assert not _PEAKS & _OTHERS
    assert set(MODEL_REGISTRY) == _PEAKS | _OTHERS


def test_the_engine_counts_the_peaks_and_only_them() -> None:
    counted = {
        key for key in MODEL_REGISTRY if _is_peak_component(cast("Any", SimpleNamespace(model=key)))
    }
    assert counted == _PEAKS
