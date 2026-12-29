"""Wire-contract checks shared by the input models.

The Rust engine refuses the same inputs (``invalid_identifier`` and
``unsupported_schema_version``); these checks make the Pydantic models refuse
them at construction, with a message naming the value.
"""

from __future__ import annotations

import re
from typing import Final

IDENTIFIER_PATTERN: Final = r"^[A-Za-z_][A-Za-z0-9_]*$"
"""The identifier grammar of node ids, parameter names and tie targets."""

MAX_IDENTIFIER: Final = 1000
"""Most characters an identifier may have, as in the engine."""

_IDENTIFIER: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

INPUT_SCHEMA_VERSION: Final = "0.1"
"""The ``schema_version`` a graph, a measurement and options are written with by default."""

EXTENDED_INPUT_SCHEMA_VERSION: Final = "0.2"
"""The ``schema_version`` of an input that uses a field ``INPUT_SCHEMA_VERSION`` does not have."""

RESULT_SCHEMA_VERSION: Final = "0.2"
"""The ``schema_version`` of the results the engine returns."""

SUPPORTED_SCHEMA_VERSIONS: Final = ("0.1", "0.2")
"""The ``schema_version`` values this version reads."""


def check_identifier(value: str, what: str) -> str:
    """Return ``value`` if it matches ``IDENTIFIER_PATTERN`` and is not too long.

    Args:
        value (str): The identifier.
        what (str): What it names, for the message (``node id``, ...).

    Returns:
        str: ``value`` unchanged.

    Raises:
        ValueError: The identifier does not match the pattern or has more than
            ``MAX_IDENTIFIER`` characters.

    Examples:
        >>> check_identifier("peak_1", "node id")
        'peak_1'
        >>> check_identifier("a.b", "node id")
        Traceback (most recent call last):
        ...
        ValueError: invalid identifier 'a.b' (node id): identifiers must match ^[A-Za-z_][A-Za-z0-9_]*$
    """
    if _IDENTIFIER.fullmatch(value) is None:
        msg = f"invalid identifier '{value}' ({what}): identifiers must match {IDENTIFIER_PATTERN}"
        raise ValueError(msg)
    if len(value) > MAX_IDENTIFIER:
        msg = (
            f"invalid identifier ({what}): "
            f"it has {len(value)} characters, more than {MAX_IDENTIFIER}"
        )
        raise ValueError(msg)
    return value


def check_schema_version(value: str, what: str) -> str:
    """Return ``value`` if it is in ``SUPPORTED_SCHEMA_VERSIONS``.

    Args:
        value (str): The ``schema_version``.
        what (str): The payload it belongs to, for the message.

    Returns:
        str: ``value`` unchanged.

    Raises:
        ValueError: The version is not supported.

    Examples:
        >>> check_schema_version("0.1", "graph")
        '0.1'
        >>> check_schema_version("0.3", "graph")
        Traceback (most recent call last):
        ...
        ValueError: unsupported schema_version '0.3' of the graph: supported are 0.1, 0.2
    """
    if value not in SUPPORTED_SCHEMA_VERSIONS:
        supported = ", ".join(SUPPORTED_SCHEMA_VERSIONS)
        msg = f"unsupported schema_version '{value}' of the {what}: supported are {supported}"
        raise ValueError(msg)
    return value
