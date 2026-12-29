r"""Render the function catalogue from the code and ``docs/_catalogue.toml``.

Run before ``zensical build`` (``poe docs_build`` does):

    uv run --group docs python docs/_render_catalogue.py

The TOML file holds what only a person can write: what a function looks like, when to use it,
what to watch for, and two examples. Everything else comes from the code: formulas from
``oracles.models.MODEL_REGISTRY``, curves from ``spectrafit_core.evaluate``. An example that names
a parameter the function does not have stops the build. One curve is drawn from its closed form:
``kinetic_ode`` needs a cargo feature that no wheel has.

Three files are written, all ignored by git:

* ``docs/includes/catalogue.generated.txt``: the section that ``docs/reference/models/index.md``
  includes. It is complete without JavaScript, both examples with plot and code.
  ``docs/javascripts/catalogue.js`` adds the sliders. The extension is ``.txt`` because Zensical
  publishes every ``.md`` file under ``docs/`` as a page of its own.
* ``docs/includes/model-families.generated.txt``: the picture above the tables of the same page, one
  curve for each family. ``docs/javascripts/catalogue.js`` lets one line change between them.
* ``docs/catalogue.json``: the same content as data, for programs that read the documentation.
"""

from __future__ import annotations

import html
import json
import math
import re
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import spectrafit_core as sc
from oracles.models import MODEL_REGISTRY

DOCS_DIR = Path(__file__).parent
SOURCE = DOCS_DIR / "_catalogue.toml"
PAGE_PATH = DOCS_DIR / "includes" / "catalogue.generated.txt"
FAMILIES_PATH = DOCS_DIR / "includes" / "model-families.generated.txt"
JSON_PATH = DOCS_DIR / "catalogue.json"

MORPH = (
    ("Gaussian", "gaussian", {"sigma": 1.0}, "symmetric-peak-lineshapes"),
    ("Pseudo-Voigt", "pseudo_voigt", {"sigma": 1.0, "fraction": 0.5}, "symmetric-peak-lineshapes"),
    ("Lorentzian", "lorentzian", {"sigma": 1.0}, "symmetric-peak-lineshapes"),
    (
        "Skewed Gaussian",
        "skewed_gaussian",
        {"sigma": 2.0, "gamma": 4.0},
        "asymmetric-resonance-lineshapes",
    ),
    ("Fano", "fano", {"gamma": 1.5, "q": 2.0}, "asymmetric-resonance-lineshapes"),
    ("Step", "erfc_step", {"sigma": 1.0}, "step-edge-models"),
    ("Decay", "irf_exp", {"sigma": 0.4, "tau": 2.0}, "decay-kinetics-models"),
)
"""Curves of the picture above the tables: label, function, shape parameters, section."""

LEFT, RIGHT, TOP, BOTTOM = 52.0, 630.0, 14.0, 258.0
"""Plot frame inside the 640 x 306 viewBox; ``catalogue.js`` reads it from the SVG."""
RINGS = (0.2, 0.4, 0.6, 0.8)
"""Heights of the rings of a map, as fractions of ``amplitude``."""
CUTS = (0.0, 0.25, 0.5, 0.75, 1.0)
"""Where a surface is cut, as fractions of its second axis."""
FAINT = 'stroke="#8f8f8f44"'
RING = 'fill="#007aff24" stroke="#007aff" stroke-width="1.5"'
CURVE = 'fill="none" stroke="#007aff" stroke-width="2.5"'
"""Colours in the drawing itself, so that a plot stays readable when the style sheet is missing or
older than the page. ``stylesheets/pages/catalogue.css`` overrides them."""
SECOND_LINE = 324
"""Baseline of the second line of a long axis label."""
SURFACES = ("poly2d",)
"""Functions of two coordinates without a peak: drawn as cuts, not as rings."""

Example = dict[str, Any]


def number(value: float) -> str:
    """Write a parameter value the way a person would type it."""
    if value and not 1e-4 <= abs(value) < 1e6:
        mantissa, exponent = f"{value:e}".split("e")
        return f"{float(mantissa):g}e{int(exponent)}"
    return f"{value:g}" if isinstance(value, int) else repr(value)


def values(nodes: list[sc.ModelNodeSpec], x: np.ndarray) -> np.ndarray:
    """Evaluate the sum of the nodes with the real kernels."""
    graph = sc.compose(nodes).build()
    if x.ndim > 1:  # evaluate() takes one axis only; a fit with nothing free returns the same curve
        for node in graph.nodes:
            for parameter in node.parameters.values():
                parameter.vary = False
        data = sc.MeasurementData(x=x.tolist(), y=[0.0] * len(x))
        return np.asarray(sc.fit(graph, data).best_fit)
    params = {f"{n.id}.{name}": p.value for n in graph.nodes for name, p in n.parameters.items()}
    return sc.evaluate(graph, params, sc.MeasurementData(x=x.tolist(), y=[0.0] * len(x)))


def constants(example: Example) -> dict[str, Any]:
    """Return what a function needs besides its parameters: a domain, knots or a table."""
    out = dict(example.get("args", {}))
    if "table" in example:
        table = example["table"]
        x = np.linspace(*table["x"], table["points"])
        nodes = [getattr(sc, n["model"])(f"n{i}", **n["p"]) for i, n in enumerate(table["nodes"])]
        out["table"] = {"x": x.tolist(), "y": values(nodes, x).tolist()}
    return out


def build(model: str, example: Example) -> sc.ModelNodeSpec:
    """Build the node of an example."""
    if not hasattr(sc, model):
        parameters = {name: sc.Parameter(value=value) for name, value in example["p"].items()}
        return sc.ModelNodeSpec(id="line", model_type=sc.ModelType(model), parameters=parameters)
    given = constants(example)
    if "table" in given:
        given["table"] = sc.ReferenceTable(**given["table"])
    return getattr(sc, model)("line", **given, **example["p"])


def annihilation(x: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """Solve ``dn/dt = -k_0 n - 2 k_0_0_to n^2`` from ``n = 1`` at ``center``."""
    t, pair = x - p["center"], 2 * p["k_0_0_to"]
    n = p["k_0"] / ((p["k_0"] + pair) * np.exp(p["k_0"] * t) - pair)
    return np.where(t >= 0, p["amplitude_0"] * n, 0.0)


def curve(
    model: str,
    example: Example,
    points: int,
    cut: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate an example along x, for a surface at the height ``cut`` of its second axis."""
    x = np.linspace(*example["x"], points)
    node = build(model, example)
    if model == "kinetic_ode":
        return x, annihilation(x, example["p"])
    at = x if cut is None else np.column_stack([x, np.full(points, cut)])
    return x, values([node], at)


def cuts(model: str, example: Example) -> list[float | None]:
    """Return the cuts through a surface, or a single ``None`` for a curve."""
    if model not in SURFACES:
        return [None]
    low, high = example["y"]
    return [low + (high - low) * part for part in CUTS]


def ticks(low: float, high: float, count: int) -> list[tuple[float, str]]:
    """Round tick positions with their labels."""
    raw = (high - low) / count
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(k * power for k in (1, 2, 5, 10) if k * power >= raw * 0.999)
    digits = max(0, -math.floor(math.log10(step) + 1e-9))
    first = math.ceil(low / step - 1e-9)
    values = [k * step for k in range(first, math.floor(high / step + 1e-9) + 1)]
    return [(v, f"{v:.{digits}f}".replace("-", "−")) for v in values]


def limits(y: np.ndarray) -> tuple[float, float]:
    """Axis limits with room above the curve, from zero unless that would flatten it."""
    low, high = float(y.min()), float(y.max())
    if low == high:
        low, high = min(0.0, low), max(0.0, high)
    elif 0 < low < 0.5 * high:
        low = 0.0
    room = high - low
    return low - (0.08 * room if low < 0 else 0.0), high + 0.3 * room


def axis_label(text: str) -> str:
    """Write the label below the plot, a long one in two lines so that it fits a phone."""
    lines = re.split(r"(?<=[;,]) ", text, maxsplit=1) if len(text) > 46 else [text]
    return "".join(
        f'<text class="sf-cat__axis" x="{(LEFT + RIGHT) / 2:g}" y="{y}" text-anchor="middle">'
        f"{html.escape(line)}</text>"
        for line, y in zip(lines, (300, SECOND_LINE), strict=False)
    )


def frame(example: Example, y0: float, y1: float) -> tuple[str, str]:
    """Return the axes as SVG and the scale as data attributes."""
    x0, x1 = example["x"]
    out = []
    for value, label in ticks(x0, x1, 5):
        at = LEFT + (value - x0) / (x1 - x0) * (RIGHT - LEFT)
        out.append(
            f'<line x1="{at:.1f}" x2="{at:.1f}" y1="{TOP:g}" y2="{BOTTOM:g}" {FAINT}/>'
            f'<text x="{at:.1f}" y="{BOTTOM + 18:g}" text-anchor="middle">{label}</text>',
        )
    for value, label in ticks(y0, y1, 4):
        at = BOTTOM - (value - y0) / (y1 - y0) * (BOTTOM - TOP)
        out.append(
            f'<line x1="{LEFT:g}" x2="{RIGHT:g}" y1="{at:.1f}" y2="{at:.1f}" {FAINT}/>'
            f'<text x="{LEFT - 7:g}" y="{at + 4:.1f}" text-anchor="end">{label}</text>',
        )
    out.append(axis_label(example["axis"]))
    scale = f'data-x="{x0} {x1}" data-y="{y0!r} {y1!r}"'
    return "".join(out), scale


def rings(p: dict[str, float], example: Example, box: tuple[float, float]) -> str:
    """Rings of equal height of a two-dimensional cut, drawn between two x positions."""
    names = [n for n in p if n.startswith("center")]
    widths = [n for n in p if n.startswith("sigma")]
    height = 1.0
    if "at" in example:
        height = math.exp(-0.5 * ((example["at"] - p[names[2]]) / p[widths[2]]) ** 2)
    (x0, x1), (y0, y1) = example["x"], example["y"]
    fx, fy = (box[1] - box[0]) / (x1 - x0), (BOTTOM - TOP) / (y1 - y0)
    cx, cy = box[0] + (p[names[0]] - x0) * fx, BOTTOM - (p[names[1]] - y0) * fy
    rho = p.get("rho", 0.0)
    turn = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    out = []
    for ring in RINGS:
        radius = math.sqrt(2 * math.log(height / ring)) if height > ring else 0.0
        rx, ry = radius * p[widths[0]] * fx, radius * p[widths[1]] * fy
        px = cx + rx * np.cos(turn)
        py = cy - ry * (rho * np.cos(turn) + math.sqrt(1 - rho**2) * np.sin(turn))
        path = "L".join(f"{a:.1f} {b:.1f}" for a, b in zip(px, py, strict=True))
        out.append(f'<path d="M{path}Z"/>')
    return "".join(out)


def draw_map(key: str, example: Example) -> str:
    """Draw a map as rings: one panel in two dimensions, three cuts in three."""
    if "z" not in example:
        axes, scale = frame(example, *example["y"])
        clip = (
            f'<clipPath id="{key}"><rect x="{LEFT:g}" y="{TOP:g}" '
            f'width="{RIGHT - LEFT:g}" height="{BOTTOM - TOP:g}"/></clipPath>'
        )
        drawn = rings(example["p"], example, (LEFT, RIGHT))
        turned = (
            f'<text class="sf-cat__axis" transform="translate(9 {(TOP + BOTTOM) / 2:g}) '
            f'rotate(-90)" text-anchor="middle">{html.escape(example["axis_y"])}</text>'
        )
        body = f'{clip}{axes}{turned}<g class="sf-cat__rings" {RING} clip-path="url(#{key})">{drawn}</g>'
        return f'{scale} data-cuts="">{body}'
    low, high = example["z"]
    cuts = [low + (high - low) * part for part in (0.25, 0.5, 0.75)]
    width = (RIGHT - LEFT - 2 * 14) / 3
    body = []
    for i, cut in enumerate(cuts):
        left = LEFT + i * (width + 14)
        drawn = rings(example["p"], {**example, "at": cut}, (left, left + width))
        label = f"{example['axis_z'].split(' (')[0]} = {cut:g}".replace("-", "−")
        size = f'x="{left:.1f}" y="{TOP:g}" width="{width:.1f}" height="{BOTTOM - TOP:g}"'
        body.append(
            f'<clipPath id="{key}-{i}"><rect {size}/></clipPath><rect class="sf-cat__box" fill="none" {FAINT} {size}/>'
            f'<g class="sf-cat__rings" {RING} clip-path="url(#{key}-{i})">{drawn}</g>'
            f'<text x="{left + width / 2:.1f}" y="{BOTTOM + 18:g}" text-anchor="middle">'
            f"{html.escape(label)}</text>",
        )
    axes = f"{example['axis']} to the right, {example['axis_y']} upwards"
    body.append(axis_label(axes))
    scale = (
        f'data-x="{example["x"][0]} {example["x"][1]}" data-y="{example["y"][0]} {example["y"][1]}"'
    )
    return f'{scale} data-cuts="{" ".join(map(str, cuts))}">{"".join(body)}'


def draw_curve(key: str, model: str, example: Example) -> str:
    """Draw a curve, or a surface as a set of cuts."""
    levels = cuts(model, example)
    drawn = [curve(model, example, 241 if cut is None else 61, cut) for cut in levels]
    y0, y1 = limits(np.concatenate([y for _, y in drawn]))
    if levels != [None]:
        note = f"light to dark: {example['axis_y'].split(' (')[0].lower()} {levels[0]:g} to {levels[-1]:g}"
        example = {**example, "axis": f"{example['axis']}; {note}"}
    axes, scale = frame(example, y0, y1)
    paths = []
    for i, (cut, (x, y)) in enumerate(zip(levels, drawn, strict=True)):
        px = LEFT + (x - x[0]) / (x[-1] - x[0]) * (RIGHT - LEFT)
        py = np.clip(BOTTOM - (y - y0) / (y1 - y0) * (BOTTOM - TOP), TOP - 300, BOTTOM + 300)
        path = "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in zip(px, py, strict=True))
        at = "" if cut is None else f' data-cut="{cut!r}" opacity="{0.35 + 0.65 * i / 4:.2f}"'
        paths.append(f'<path class="sf-cat__curve" {CURVE} pathLength="1"{at} d="{path}"/>')
    clip = (
        f'<clipPath id="{key}"><rect x="{LEFT:g}" y="{TOP:g}" '
        f'width="{RIGHT - LEFT:g}" height="{BOTTOM - TOP:g}"/></clipPath>'
    )
    return f'{scale}>{clip}{axes}<g clip-path="url(#{key})">{"".join(paths)}</g>'


def sliders(entry: dict[str, Any], example: Example) -> dict[str, list[float]]:
    """Choose a slider range for each parameter that is worth moving."""
    out: dict[str, list[float]] = {}
    x0, x1 = example["x"]
    windows = {"center": (x0, x1), "center_x": (x0, x1), "center_0": (x0, x1)}
    if "center_y" in example["p"] or "center_1" in example["p"]:
        windows |= {"center_y": example["y"], "center_1": example["y"]}
    if "z" in example:
        windows["center_2"] = example["z"]
    for name, value in example["p"].items():
        if name in (own := entry.get("range", {}) | example.get("range", {})):
            low, high = own[name]
        elif name in windows:
            a, b = windows[name]
            low, high = a + 0.1 * (b - a), b - 0.1 * (b - a)
        elif value == 0 or name == "x0":
            continue
        elif name in ("amplitude", "A1", "A2"):
            low, high = 0.2 * value, 1.25 * value
        elif name.startswith(("sigma", "gamma")):
            low, high = 0.3 * value, 2.5 * value
        else:
            low, high = 0.5 * value, 1.5 * value
        out[name] = [float(min(low, high, value)), float(max(low, high, value))]
    return out


def code(entry: dict[str, Any], example: Example) -> str:
    """Write the example as Python code; the values are the start of the fit."""
    model, p = entry["model"], example["p"]
    if model == "gaussian_nd":
        rows = "\n".join(f'        "{k}": Parameter(value={number(v)}),' for k, v in p.items())
        return (
            "from spectrafit_core import FitGraph, MeasurementData, ModelNodeSpec, Parameter, fit\n"
            "\n# points: one row per measured point, one column per axis; y: the measured values\n"
            "peak = ModelNodeSpec(\n"
            f'    id="peak",\n    model_type="gaussian_nd",\n    parameters={{\n{rows}\n    }},\n)\n'
            "result = fit(FitGraph(nodes=[peak]), MeasurementData(x=points, y=y))\n"
            "print(result.parameters)"
        )
    fixed = [n for n in example.get("fixed", entry.get("fixed", [])) if n != "x0"]
    given_args = {k: number(v) for k, v in example.get("args", {}).items() if k != "knots"}
    if "knots" in example.get("args", {}):
        given_args["knots"] = str(example["args"]["knots"])
    if "table" in example:
        given_args["table"] = "table"
    args = [f"{k}={v}" for k, v in given_args.items()] + [f"{k}={number(v)}" for k, v in p.items()]
    args += [f"{n}_vary=False" for n in fixed if n not in given_args]
    name = "background" if entry["family"] == "background" else "signal"
    line = f'    {model}("{name}", {", ".join(args)}),'
    if len(line) > 88:
        line = (
            f'    {model}(\n        "{name}",\n'
            + "".join(f"        {a},\n" for a in args)
            + "    ),"
        )
    given = (
        "points: one row (x, y) per measured point; z: the measured values"
        if "y" in example
        else "x, y: your measured data"
    )
    data = "x=points, y=z" if "y" in example else "x=x, y=y"
    names = f"MeasurementData, compose, fit, {model}"
    if "table" in example:
        names = f"MeasurementData, ReferenceTable, compose, fit, {model}"
        given += "; x_ref, y_ref: the reference\ntable = ReferenceTable(x=x_ref, y=y_ref)"
    return (
        f"from spectrafit_core import {names}\n"
        f"\n# {given}\n"
        f"graph = compose([\n{line}\n]).build()\n"
        f"result = fit(graph, MeasurementData({data}))\n"
        "print(result.parameters)"
    )


def render_entry(entry: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return one catalogue entry as Markdown and as data."""
    model = entry["model"]
    formula = entry.get("formula") or MODEL_REGISTRY[model].formula_latex
    figures, blocks, data = [], [], []
    for i, example in enumerate(entry["example"]):
        key = f"cat-{model}-{i}"
        rounds = "y" in example and cuts(model, example) == [None]
        drawn = draw_map(key, example) if rounds else draw_curve(key, model, example)
        height = 330 if f'y="{SECOND_LINE}"' in drawn else 306
        settings = {"p": example["p"], "range": sliders(entry, example)}
        if given := constants(example):
            settings["constants"] = given
        attribute = html.escape(json.dumps(settings), quote=True)
        label = html.escape(f"{entry['title']}: {example['name']}")
        figures.append(
            f'<figure data-example="{html.escape(example["name"])}" data-settings="{attribute}">'
            f'<svg viewBox="0 0 640 {height}" fill="currentColor" font-size="14" role="img" '
            f'aria-label="{label}" '
            f'data-frame="{LEFT:g} {RIGHT:g} {TOP:g} {BOTTOM:g}" {drawn}</svg>'
            f"<figcaption>{html.escape(example['name'])}</figcaption></figure>",
        )
        snippet = code(entry, example)
        blocks.append(f'```python title="{example["name"]}"\n{snippet}\n```')
        data.append(
            {
                "name": example["name"],
                "axis": example["axis"],
                "window": example["x"],
                "parameters": example["p"] | example.get("args", {}),
                "code": snippet,
            },
        )
    width = ' data-width=""' if entry.get("width") else ""
    text = "\n\n".join(
        [
            f"#### {entry['title']} {{ #{model} }}",
            '<div class="sf-cat__grid" markdown>',
            '<div class="sf-cat__text" markdown>',
            f"`{model}`{{ .sf-cat__name }}",
            entry["what"],
            f"**Use it when:** {entry['use']}",
            f"$$\n{formula}\n$$",
            f"**Watch for:** {entry['note']}",
            "</div>",
            f'<div class="sf-cat__figures">{"".join(figures)}</div>',
            '<div class="sf-cat__code" markdown>',
            *blocks,
            "</div>",
            "</div>",
        ],
    )
    first = entry["example"][0]
    if model in SURFACES:
        plot: dict[str, Any] = {
            "cuts": [
                {"at": cut, "x": x.tolist(), "y": y.tolist()}
                for cut in cuts(model, first)
                for x, y in [curve(model, first, 31, cut)]
            ],
        }
    elif "y" in first:
        plot = {"rings_at_fractions_of_amplitude": RINGS}
    else:
        x, y = curve(model, first, 61)
        plot = {"x": x.tolist(), "y": y.tolist()}
    record = {
        "model": model,
        "title": entry["title"],
        "family": entry["family"],
        "url": f"reference/models/#{model}",
        "formula": formula,
        "what": entry["what"],
        "use": entry["use"],
        "note": entry["note"],
        "plot": plot,
        "examples": data,
    }
    return f'<div class="sf-cat" data-model="{model}"{width} markdown>\n\n{text}\n\n</div>', record


def draw_families() -> str:
    """Draw one curve of each family, scaled to the same height, with links to the tables."""
    x = np.linspace(-6, 6, 121)
    curves = []
    for _, model, shape, _ in MORPH:
        y = values([getattr(sc, model)("line", amplitude=1.0, center=0.0, **shape)], x)
        curves.append([round(190 - 170 * v, 1) for v in (y / y.max()).tolist()])
    lines = [" ".join(f"{20 + 5 * i},{v}" for i, v in enumerate(y)) for y in curves]
    faint = "".join(f'<polyline points="{line}"/>' for line in lines)
    names = "".join(f'<li><a href="#{anchor}">{label}</a></li>' for label, *_, anchor in MORPH)
    listed = ", ".join(label for label, *_ in MORPH)
    return (
        f'<figure class="sf-morph" data-curves="{json.dumps(curves, separators=(",", ":"))}">\n'
        f'<svg viewBox="0 0 640 210" role="img" aria-label="One curve of each family: {listed}.">'
        f'<g class="sf-morph__all">{faint}</g><polyline class="sf-morph__line" points="{lines[0]}"/>'
        f'</svg>\n<ul class="sf-morph__names">{names}</ul>\n'
        "<figcaption>One curve of each family, computed with the library and scaled to the same height. A name "
        "leads to its table. Between two curves the picture only blends.</figcaption>\n</figure>\n"
    )


def main() -> int:
    """Write the page section and the data file."""
    source = tomllib.loads(SOURCE.read_text(encoding="utf-8"))
    known = {model.value for model in sc.ModelType}
    written = {entry["model"] for entry in source["function"]}
    if known != written:
        msg = f"docs/_catalogue.toml: missing {known - written}, unknown {written - known}"
        raise SystemExit(msg)
    page, records = [], []
    for family in source["family"]:
        page.append(
            f'<div class="sf-family" markdown>\n\n### {family["title"]}\n\n{family["lead"]}',
        )
        for entry in source["function"]:
            if entry["family"] == family["id"]:
                text, record = render_entry(entry)
                page.append(text)
                records.append(record)
        page.append("</div>")
    PAGE_PATH.write_text("\n\n".join(page) + "\n", encoding="utf-8")
    FAMILIES_PATH.write_text(draw_families(), encoding="utf-8")
    JSON_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[catalogue] {len(records)} functions -> {PAGE_PATH.name}, {JSON_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
