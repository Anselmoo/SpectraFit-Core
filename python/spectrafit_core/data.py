"""Measurement-data contracts and JSON helpers for the fitting boundary."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_serializer,
    field_validator,
    model_validator,
)

from .wire import EXTENDED_INPUT_SCHEMA_VERSION, INPUT_SCHEMA_VERSION, check_schema_version


def _as_float_vector(value: object) -> list[float]:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        msg = "expected a 1-D array"
        raise ValueError(msg)
    # Input-boundary guard: NaN/inf must fail fast here, never reach the Rust
    # solver (where they silently produce NaN fits/covariance). Output finiteness
    # is already guarded in result.py; this is the symmetric input guard.
    if not np.isfinite(array).all():
        index = int(np.flatnonzero(~np.isfinite(array))[0])
        msg = f"values must be finite (no NaN/inf), but the one at index {index} is {array[index]}"
        raise ValueError(msg)
    return array.astype(float).tolist()


def _as_coordinate_matrix(value: object) -> list[list[float]]:
    array = np.asarray(value, dtype=float)
    if array.ndim not in (1, 2):
        msg = "x must have shape (N,) or (N, D)"
        raise ValueError(msg)
    # Input-boundary guard (see _as_float_vector): reject NaN/inf coordinates.
    if not np.isfinite(array).all():
        index = int(np.argwhere(~np.isfinite(array))[0][0])
        msg = f"x values must be finite (no NaN/inf), but the point at index {index} is {array[index]}"
        raise ValueError(msg)
    if array.ndim == 1:
        return [[float(item)] for item in array.tolist()]
    return [[float(item) for item in row] for row in array.tolist()]


class BandedNoise(BaseModel):
    r"""The covariance matrix $\Sigma$ of noise that is correlated between neighbouring points.

    Interpolation onto another grid, smoothing and detectors that spread a count over neighbouring channels
    leave such noise. A fit that takes the points as independent then reports standard errors that are too small. With
    this in place of ``sigma`` it minimises $r^T \Sigma^{-1} r$ of the residuals $r$ instead.

    Attributes:
        kind (Literal["banded"]): Always ``"banded"``: entries further from the diagonal than
            ``bandwidth`` are zero.
        bandwidth (int): The largest distance, in points, of two points whose noise is correlated. With 0 the
            fit is that with ``sigma`` as the root of the variances.
        diagonals (list[list[float]]): ``bandwidth + 1`` diagonals of $\Sigma$. ``diagonals[d][i]`` is
            $\Sigma_{i+d,i}$, so the first has the ``N`` variances, the next the ``N - 1`` covariances of points
            one apart, and so on.

    Examples:
        >>> import numpy as np
        >>> # Every value is the mean of two neighbours of the measured data, whose error is 0.1.
        >>> weights = 0.5 * (np.eye(4, 5) + np.eye(4, 5, 1))
        >>> covariance = 0.1**2 * weights @ weights.T
        >>> noise = BandedNoise(bandwidth=1, diagonals=[np.diag(covariance, -d) for d in range(2)])
        >>> [len(diagonal) for diagonal in noise.diagonals]
        [4, 3]
    """

    kind: Literal["banded"] = "banded"
    bandwidth: int = Field(ge=0)
    diagonals: list[list[float]]

    model_config = ConfigDict(extra="forbid")

    @field_validator("diagonals", mode="before")
    @classmethod
    def _validate_diagonals(cls, value: Sequence[object]) -> list[list[float]]:
        return [_as_float_vector(diagonal) for diagonal in value]

    @model_validator(mode="after")
    def _validate_count(self) -> BandedNoise:
        if len(self.diagonals) != self.bandwidth + 1:
            msg = (
                f"noise.diagonals has {len(self.diagonals)} entries, "
                f"expected bandwidth + 1 = {self.bandwidth + 1}"
            )
            raise ValueError(msg)
        return self


class MeasurementData(BaseModel):
    """One dataset to fit: coordinates ``x``, observations ``y``, and weights.

    Attributes:
        schema_version (str): IR schema version (do not change). Data with ``noise`` are
            written as ``"0.2"``.
        x (list[list[float]] | list[float]): Independent coordinates on the
            wire as an ``(N, D)`` array: one row per data point, ``D``
            columns for a ``D``-dimensional fit (a plain length-``N`` list
            for 1-D). The ``_validate_x`` before-validator promotes flat 1-D
            input to ``(N, 1)``. The union keeps the constructor's declared
            type matching what callers actually pass.
        y (list[float]): Observed values, length ``N``.
        sigma (list[float] | None): Optional per-point uncertainties, length
            ``N``; ``None`` weights every point equally. Beside other
            datasets with ``sigma`` the fit then estimates one noise level for
            this dataset from its residuals (``DatasetSlice.noise_scale``);
            without ``sigma`` anywhere ``FitOptions.noise_scale`` decides.
        label (str | None): Optional human-readable dataset label.
        mask (list[bool] | None): Optional per-point mask, length ``N``;
            ``True`` leaves the point out of the fit. The fit then equals the
            fit of the data with those points deleted (every scalar,
            parameter, standard error and the covariance, bit for bit); the
            per-point arrays of the result keep all ``N`` points, with model
            values at the masked ones (NaN where the model is not defined at
            that ``x``, e.g. ``power_law_offset`` at ``x + offset <= 0``), and
            the result echoes the mask itself (``FitResult.mask``) and
            counts the points the fit used in ``n_points_used`` (reported on
            every result, masked or not). Masked points must still hold finite
            values.
        nonfinite (Literal["error", "mask"]): Policy for non-finite values.
            Only ``"error"`` (default) is supported: a NaN or infinity in
            ``x``, ``y`` or ``sigma`` is an error, masked or not. ``"mask"``
            is reserved and refused.
        noise (BandedNoise | None): The covariance of noise that is correlated between neighbouring points, in
            place of ``sigma``; a dataset has one or the other. Left out of the JSON when ``None``.

    """

    schema_version: str = INPUT_SCHEMA_VERSION
    x: list[list[float]] | list[float]
    y: list[float]
    sigma: list[float] | None = None
    label: str | None = None
    mask: list[bool] | None = None
    nonfinite: Literal["error", "mask"] = "error"
    noise: BandedNoise | None = Field(default=None, exclude_if=lambda noise: noise is None)

    model_config = ConfigDict(extra="forbid")

    @field_validator("schema_version")
    @classmethod
    def _schema_version_supported(cls, value: str) -> str:
        return check_schema_version(value, "measurement")

    @field_serializer("schema_version")
    def _written_schema_version(self, value: str) -> str:
        """The version for what the data use also when it was set after construction."""
        extended = self.noise is not None and value == INPUT_SCHEMA_VERSION
        return EXTENDED_INPUT_SCHEMA_VERSION if extended else value

    @field_validator("x", mode="before")
    @classmethod
    def _validate_x(cls, value: object) -> list[list[float]]:
        return _as_coordinate_matrix(value)

    @field_validator("y", "sigma", mode="before")
    @classmethod
    def _validate_vector(cls, value: object) -> list[float] | None:
        if value is None:
            return None
        return _as_float_vector(value)

    @model_validator(mode="after")
    def _validate_lengths(self) -> MeasurementData:
        n_points = len(self.x)
        if len(self.y) != n_points:
            msg = "x and y must have matching lengths"
            raise ValueError(msg)
        if self.sigma is not None and len(self.sigma) != n_points:
            msg = "sigma must match x and y length"
            raise ValueError(msg)
        if self.noise is not None:
            self._check_noise(self.noise)
            if self.schema_version == INPUT_SCHEMA_VERSION:
                self.schema_version = EXTENDED_INPUT_SCHEMA_VERSION
        if self.mask is not None and len(self.mask) != n_points:
            msg = "mask must match x and y length"
            raise ValueError(msg)
        if self.nonfinite == "mask":
            msg = 'nonfinite="mask" is not supported; non-finite values are an error, masked or not'
            raise ValueError(msg)
        if self.sigma is not None:
            used = [not m for m in self.mask] if self.mask is not None else [True] * n_points
            bad = next(
                (
                    i
                    for i, (s, u) in enumerate(zip(self.sigma, used, strict=True))
                    if u and s <= 0.0
                ),
                None,
            )
            if bad is not None:
                msg = f"sigma[{bad}] must be positive at every unmasked point"
                raise ValueError(msg)
        if self.mask is not None and n_points > 0 and all(self.mask):
            msg = "every point is masked"
            raise ValueError(msg)
        return self

    def _check_noise(self, noise: BandedNoise) -> None:
        """Refuse a ``noise`` beside ``sigma``, and a diagonal of another length than that of the matrix."""
        if self.sigma is not None:
            msg = "sigma and noise exclude each other; the variances of the points are noise.diagonals[0]"
            raise ValueError(msg)
        for d, diagonal in enumerate(noise.diagonals):
            expected = max(len(self.x) - d, 0)
            if len(diagonal) != expected:
                msg = f"noise.diagonals[{d}] has {len(diagonal)} entries, expected {expected}"
                raise ValueError(msg)

    @property
    def n_points(self) -> int:
        """Return the number of data points in this dataset."""
        return len(self.y)


MeasurementInput = MeasurementData | Sequence[MeasurementData]
_MEASUREMENT_LIST_ADAPTER = TypeAdapter(list[MeasurementData])
_MEASUREMENT_SINGLE_ADAPTER = TypeAdapter(MeasurementData)


def dump_measurement_json(data: MeasurementInput) -> str:
    """Serialise one dataset or a sequence of datasets to a JSON string.

    Args:
        data (MeasurementInput): A single [`MeasurementData`][spectrafit_core.MeasurementData]
            or a sequence of them; raw mapping-like items are validated into
            ``MeasurementData`` before serialisation.

    Returns:
        A JSON string: a single object for one dataset, or a JSON array of
        objects for a sequence.

    """
    if isinstance(data, MeasurementData):
        return data.model_dump_json()
    datasets = [
        item if isinstance(item, MeasurementData) else MeasurementData.model_validate(item)
        for item in data
    ]
    return _MEASUREMENT_LIST_ADAPTER.dump_json(datasets).decode()


def normalize_measurement_input(
    data: MeasurementInput,
) -> MeasurementData | list[MeasurementData]:
    """Validate and coerce raw input into ``MeasurementData`` instance(s).

    Args:
        data (MeasurementInput): A single [`MeasurementData`][spectrafit_core.MeasurementData]
            (or anything ``MeasurementData.model_validate`` accepts), or a
            sequence of such items.

    Returns:
        A single validated ``MeasurementData`` when ``data`` was a single
        dataset, otherwise a list of validated ``MeasurementData`` in the
        same order as ``data``.

    """
    if isinstance(data, MeasurementData):
        return _MEASUREMENT_SINGLE_ADAPTER.validate_python(data)
    return [
        item if isinstance(item, MeasurementData) else MeasurementData.model_validate(item)
        for item in data
    ]
