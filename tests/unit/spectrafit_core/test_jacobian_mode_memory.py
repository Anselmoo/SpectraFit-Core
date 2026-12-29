"""The examples of the page on choosing a solver save the memory that their section is about.

Each example runs as it is printed, in a process of its own, and once more with the whole Jacobian.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

_PAGE = Path(__file__).resolve().parents[3] / "docs/how-to/choosing-a-solver.md"

# The problem of the table on the page: 20 parameters in seven nodes.
_ONE_SPECTRUM = """
import numpy as np
from spectrafit_core import *
from spectrafit_core.compose import gaussian, linear
x = np.linspace(0.0, 10.0, 1_000_000)
y = 0.3 + 0.1 * x + 0.05 * np.random.default_rng(5).standard_normal(x.size)
nodes = [linear("line", slope=0.0, intercept=0.0)]
for k in range(6):
    a, c, s = 2.0 + 0.5 * k, 1.0 + 1.5 * k, 0.2 + 0.02 * k
    y += a * np.exp(-0.5 * ((x - c) / s) ** 2)
    nodes.append(gaussian(f"g{k}", amplitude=1.05 * a, center=c + 0.02, sigma=1.05 * s))
graph, data = FitGraph(nodes=nodes), MeasurementData(x=x, y=y)
"""

_MANY_DATASETS = """
import numpy as np
from spectrafit_core import *
from spectrafit_core.compose import gaussian, linear
x = np.linspace(-5.0, 5.0, 300)
rng = np.random.default_rng(5)
nodes, datasets = [gaussian("all", amplitude=2.1, center=1.52, sigma=0.52)], []
for d in range(80):
    a, c = 1.5 + 0.5 * np.sin(d), -2.0 + 0.4 * np.cos(d)
    y = 2.0 * np.exp(-0.5 * ((x - 1.5) / 0.5) ** 2) + a * np.exp(-0.5 * ((x - c) / 0.7) ** 2)
    datasets.append(MeasurementData(x=x, y=y + 0.02 * x + 1.0 + rng.normal(0.0, 0.02, x.size)))
    nodes.append(gaussian(f"p{d}", amplitude=1.05 * a, center=c + 0.03, sigma=0.73, dataset_index=d))
    nodes.append(linear(f"l{d}", slope=0.015, intercept=0.9, dataset_index=d))
graph = FitGraph(nodes=nodes)
"""

_MEASURED = """
def held(name):
    lines = open("/proc/self/status").read().splitlines()
    return 1024 * int(next(line for line in lines if line.startswith(name)).split()[1])
before = held("VmRSS")
{example}
over = held("VmHWM") - before
result = result[0] if isinstance(result, tuple) else result
assert result.success, result.message
print(over)
"""


def _example(mode: str) -> str:
    blocks = re.findall(r"```python\n(.*?)```", _PAGE.read_text(encoding="utf-8"), re.DOTALL)
    (example,) = (block for block in blocks if f'jacobian_mode="{mode}"' in block)
    return example


def _peak(setup: str, example: str) -> int:
    """Return the most bytes that ``example`` held over what the process held before it."""
    code = setup + _MEASURED.replace("{example}", example)
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    return int(done.stdout)


@pytest.mark.skipif(sys.platform != "linux", reason="reads the peak memory from /proc")
@pytest.mark.parametrize(
    ("mode", "setup"),
    [("chunked", _ONE_SPECTRUM), ("block_arrow", _MANY_DATASETS)],
    ids=["chunked", "block_arrow"],
)
def test_the_printed_example_needs_less_than_half_the_memory(mode: str, setup: str) -> None:
    example = _example(mode)
    dense = example.replace(f'jacobian_mode="{mode}"', 'jacobian_mode="dense"')
    assert _peak(setup, example) < 0.5 * _peak(setup, dense)
