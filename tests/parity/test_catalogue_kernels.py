"""The function catalogue of the documentation shows what the software computes.

``docs/javascripts/catalogue.js`` holds a JavaScript copy of every kernel that is drawn as a curve
for its sliders. Here each copy is compared with ``spectrafit_core.evaluate`` at the values of every
example and at both ends of every slider, and every printed code example is run as a fit.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
SCRIPT = DOCS / "javascripts" / "catalogue.js"
ENTRIES: list[dict[str, Any]] = tomllib.loads((DOCS / "_catalogue.toml").read_text("utf-8"))[
    "function"
]
CASES = [
    pytest.param(entry, example, id=f"{entry['model']}-{i}")
    for entry in ENTRIES
    for i, example in enumerate(entry["example"])
]
NODE = """
const fs = require("fs");
const kernels = new Function(fs.readFileSync(process.argv[1], "utf8") + "return SfKernels;")();
const cases = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map(({ model, p, x, cut }) => x.map((v) => kernels[model](v, p, cut)))));
"""


@pytest.fixture(scope="module")
def render() -> ModuleType:
    """The generator, imported from its file because ``docs`` is not a package."""
    spec = importlib.util.spec_from_file_location("render_catalogue", DOCS / "_render_catalogue.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_function_has_an_entry_with_two_examples(render: ModuleType) -> None:
    models = [entry["model"] for entry in ENTRIES]
    assert sorted(models) == sorted(model.value for model in render.sc.ModelType)
    assert all(len(entry["example"]) >= 2 for entry in ENTRIES)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run catalogue.js")
def test_the_sliders_use_the_same_kernels(render: ModuleType) -> None:
    cases, expected = [], []
    for entry in ENTRIES:
        for example in entry["example"]:
            if entry["model"] not in render.SURFACES and "y" in example:
                continue
            given = render.constants(example)
            moved = [example["p"]]
            for name, ends in render.sliders(entry, example).items():
                moved += [example["p"] | {name: end} for end in ends]
            for p, cut in itertools.product(moved, render.cuts(entry["model"], example)):
                x, y = render.curve(entry["model"], {**example, "p": p}, 101, cut)
                cases.append({"model": entry["model"], "p": given | p, "x": x.tolist(), "cut": cut})
                expected.append(y)
    done = subprocess.run(
        [shutil.which("node") or "node", "-e", NODE, str(SCRIPT)],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        check=True,
    )
    for case, want, got in zip(cases, expected, json.loads(done.stdout), strict=True):
        scale = float(np.max(np.abs(want))) or 1.0
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9 * scale, err_msg=str(case["p"]))


@pytest.mark.parametrize(("entry", "example"), CASES)
def test_the_printed_code_finds_its_own_values(
    render: ModuleType,
    entry: dict[str, Any],
    example: dict[str, Any],
) -> None:
    p = example["p"]
    names: dict[str, Any] = {}
    if "y" in example:
        axes = [np.linspace(*example[k], 14) for k in "xyz" if k in example]
        points = np.column_stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")])
        clean = render.values([render.build(entry["model"], example)], points)
        names["points"], target = points, "z" if len(axes) == 2 else "y"
    else:
        names["x"], clean = render.curve(entry["model"], example, 300)
        target = "y"
    if "table" in (given := render.constants(example)):
        names["x_ref"], names["y_ref"] = given["table"]["x"], given["table"]["y"]
    noise = 0.005 * (np.ptp(clean) or np.abs(clean).max())
    names[target] = clean + np.random.default_rng(3).normal(0, noise, clean.size)
    try:
        exec(render.code(entry, example), names)  # noqa: S102 - the printed example itself
    except render.sc.SpecError as error:
        if error.kind != "feature_not_built":
            raise
        pytest.skip(f"this build has no {entry['model']}")
    result = names["result"]
    assert result.success
    for name, fitted in result.parameters.items():
        if fitted.stderr is not None:
            assert abs(fitted.value - p[name.split(".")[-1]]) < 4 * fitted.stderr, name
