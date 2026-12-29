"""The envelope that names the schema a stored payload was written by.

A graph, data, options or a result can be stored bare, as the JSON of the model, or in an
envelope that adds the hash of its schema. The engine reads both forms of a graph, data and options.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .data import MeasurementData
from .graph import FitGraph
from .options import FitOptions
from .result import FitResult

WIRE_MAGIC: Final = "sfwire"
"""The ``magic`` of every envelope."""

WIRE_MAJOR: Final = 1
"""The ``wire_major`` of the envelopes this version writes and reads."""

Payload = FitGraph | MeasurementData | list[MeasurementData] | FitOptions | FitResult
"""What an envelope can hold."""


@cache
def _schema_hashes() -> dict[str, str]:
    # Not at the top: the package can be imported without the compiled engine.
    from . import _core

    return json.loads(_core.capabilities())["schema_hashes"]


def schema_hash(payload: Payload) -> str:
    """The hash of the wire schema that ``payload`` is written by.

    Args:
        payload (Payload): A graph, data, options or a result.

    Returns:
        str: The SHA-256 in hexadecimal digits, from ``_core.capabilities()``.

    Examples:
        >>> len(schema_hash(FitOptions()))
        64
    """
    match payload:
        case FitGraph():
            name = "FitGraphSpec"
        case FitOptions():
            name = "FitOptionsSpec"
        case FitResult():
            name = "FitResultSpec"
        case _:
            name = "MeasurementInput"
    return _schema_hashes()[name]


class WireEnvelope[PayloadT: Payload](BaseModel):
    """A payload together with the hash of the schema it was written by.

    ``seal`` makes one. Its JSON can be given to the functions of ``_core`` in place of the JSON of a
    graph, data or options. To read one back in Python, name the payload:
    ``WireEnvelope[FitGraph].model_validate_json(text)``. That accepts the present schema only; the
    engine also reads older ones it knows a way from.

    Attributes:
        magic (str): Always ``"sfwire"``.
        wire_major (int): Major version of the envelope itself, always ``1``.
        schema_hash (str): Hash of the schema of the payload.
        payload (Payload): The graph, data, options or result.

    Examples:
        >>> text = WireEnvelope.seal(FitOptions(solver="trf")).model_dump_json()
        >>> WireEnvelope[FitOptions].model_validate_json(text).payload.solver
        'trf'
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    magic: Literal["sfwire"]
    wire_major: Literal[1]
    schema_hash: str
    payload: PayloadT

    @field_validator("wire_major", mode="before")
    @classmethod
    def _wire_major_is_an_integer(cls, value: object) -> object:
        # 1.0 and true compare equal to 1; the engine refuses both.
        if type(value) is not int:
            msg = f"wire_major must be an integer, got {value!r}"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _hash_is_the_present_one(self) -> Self:
        want = schema_hash(self.payload)
        if self.schema_hash != want:
            msg = f"schema_hash '{self.schema_hash}' is not that of this version, '{want}'"
            raise ValueError(msg)
        return self

    @classmethod
    def seal(cls, payload: PayloadT) -> WireEnvelope[PayloadT]:
        """Put ``payload`` in an envelope with the hash of its present schema.

        Only the four payloads can be sealed. A ``GlobalFitGraph`` is none of them; seal the graph that
        its ``to_fit_graph()`` returns.

        Args:
            payload (Payload): A graph, data, options or a result.

        Returns:
            WireEnvelope: The envelope.
        """
        return cls(
            magic=WIRE_MAGIC,
            wire_major=WIRE_MAJOR,
            schema_hash=schema_hash(payload),
            payload=payload,
        )
