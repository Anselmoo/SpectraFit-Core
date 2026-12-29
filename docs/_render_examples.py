r"""Draw the figures of the worked examples under ``docs/examples``.

Run before ``zensical build`` (``poe docs_build`` does):

    uv run --group docs python docs/_render_examples.py

Every ``example.py`` is run as it is printed on its page, and the figures are drawn from its own
variables, so a figure cannot show something the code does not give. The figures of one example
are the steps of the analysis: ``docs/javascripts/steps.js`` shows one at a time, and without
JavaScript they stand below each other. The figures of the pages on solvers and statistics
(``STACKED``) do without that script.

The output, ``docs/includes/example-<name>.generated.txt``, is ignored by git.
"""

from __future__ import annotations

import html
import runpy
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from spectrafit_core import FitGraph, MeasurementData, evaluate

DOCS_DIR = Path(__file__).parent
sys.path.insert(0, str(DOCS_DIR))

from _render_catalogue import BOTTOM, CURVE, FAINT, LEFT, RIGHT, TOP, frame, ticks

RESIDUAL_TOP, RESIDUAL_BOTTOM = 322.0, 382.0
"""The strip below the plot that shows data minus fit."""

STROKES = {
    "points": 'fill="none" stroke="#8f8f8f88" stroke-width="5" stroke-linecap="round"',
    "fit": CURVE,
    "start": 'fill="none" stroke="#c60" stroke-width="2.5"',
    "part-1": 'fill="none" stroke="#00875f" stroke-width="2"',
    "part-2": 'fill="none" stroke="#b03a8f" stroke-width="2"',
    "part-3": 'fill="none" stroke="#9c5f00" stroke-width="2"',
}
"""Colours for a missing style sheet; ``stylesheets/components/steps.css`` overrides them."""

Trace = tuple[str, Any, Any]
"""CSS class (``points``, ``fit``, ``part-1`` to ``part-3``, ``start``), x, y."""


def path(x: np.ndarray, y: np.ndarray, *, dots: bool = False) -> str:
    """SVG path through the points, or one dot at each."""
    pairs = [f"{a:.1f} {b:.1f}" for a, b in zip(x, y, strict=True)]
    return "".join(f"M{p}h0" for p in pairs) if dots else "M" + "L".join(pairs)


def share(
    caption: str,
    rows: list[tuple[str, float, tuple[float, float] | None, bool]],
    *,
    axis: str,
    span: tuple[float, float],
    truth: float,
) -> str:
    """One dot for each way to fit, in per cent, against a line at the right value.

    A row is its name, the value, the range around it and whether the value is about right.
    """
    low, high = span

    def px(value: float) -> float:
        return 20 + (value - low) / (high - low) * 600

    end = 24 + 56 * len(rows)
    body = [
        f'<line x1="{px(v):.1f}" x2="{px(v):.1f}" y1="10" y2="{end}" {FAINT}/>'
        f'<text x="{px(v):.1f}" y="{end + 22}" text-anchor="middle">{label} %</text>'
        for v, label in ticks(low, high, 5)
    ]
    body.append(
        f'<line class="sf-steps__truth" x1="{px(truth):.1f}" x2="{px(truth):.1f}" y1="10" '
        f'y2="{end}" stroke="#8f8f8f"/>',
    )
    for i, (name, value, spread, good) in enumerate(rows):
        y, kind = 58 + 56 * i, "fit" if good else "start"
        # The number stands right of the dot, and right of the line if it would cross it.
        at = px(value) + 14
        at = px(truth) + 8 if at - 8 < px(truth) < at + 40 else at
        if spread:
            body.append(
                f'<path class="sf-steps__range sf-steps__range--{kind}" {STROKES[kind]} '
                f'd="M{px(spread[0]):.1f} {y}L{px(spread[1]):.1f} {y}"/>',
            )
        body.append(
            f'<text x="20" y="{y - 16}">{html.escape(name)}</text>'
            f'<circle class="sf-steps__dot sf-steps__dot--{kind}" cx="{px(value):.1f}" cy="{y}" r="7"/>'
            f'<text x="{at:.1f}" y="{y - 14 if spread else y + 5}">{value:.0f} %</text>',
        )
    body.append(
        f'<text x="320" y="{end + 46}" text-anchor="middle">{html.escape(axis)}</text>',
    )
    title, text = caption.split(": ", 1)
    return (
        f'<figure data-step="{html.escape(title)}"><svg viewBox="0 0 640 {end + 54}" '
        f'fill="currentColor" font-size="13" role="img" aria-label="{html.escape(caption)}">'
        f"{''.join(body)}</svg><figcaption><b>{html.escape(title)}.</b> {html.escape(text)}"
        "</figcaption></figure>"
    )


def figure(
    axis: str,
    caption: str,
    traces: list[Trace],
    *,
    limits: tuple[float, float],
    residual: tuple[Any, Any] | None = None,
) -> str:
    """One step: the plot, an optional residual strip in units of the noise, and a caption."""
    x0 = float(min(np.min(x) for _, x, _ in traces))
    x1 = float(max(np.max(x) for _, x, _ in traces))
    y0, y1 = limits
    axes, _ = frame({"x": (x0, x1), "axis": axis}, y0, y1)

    def px(x: Any) -> np.ndarray:
        return LEFT + (np.asarray(x) - x0) / (x1 - x0) * (RIGHT - LEFT)

    body = [axes]
    for name, x, y in traces:
        d = path(
            px(x),
            BOTTOM - (np.asarray(y) - y0) / (y1 - y0) * (BOTTOM - TOP),
            dots=name == "points",
        )
        body.append(f'<path class="sf-steps__{name}" {STROKES[name]} pathLength="1" d="{d}"/>')
    height = 306
    if residual is not None:
        x, r = residual
        top = max(4.0, float(np.ceil(np.max(np.abs(r)))))
        middle, half = (RESIDUAL_TOP + RESIDUAL_BOTTOM) / 2, (RESIDUAL_BOTTOM - RESIDUAL_TOP) / 2
        for value, label in ticks(-top, top, 2):
            at = middle - value / top * half
            body.append(
                f'<line x1="{LEFT:g}" x2="{RIGHT:g}" y1="{at:.1f}" y2="{at:.1f}" {FAINT}/>'
                f'<text x="{LEFT - 7:g}" y="{at + 4:.1f}" text-anchor="end">{label}</text>',
            )
        d = path(px(x), middle - np.asarray(r) / top * half, dots=True)
        body.append(
            f'<path class="sf-steps__points" {STROKES["points"]} d="{d}"/><text class="sf-cat__axis" '
            f'x="{(LEFT + RIGHT) / 2:g}" y="{RESIDUAL_BOTTOM + 22:g}" text-anchor="middle">'
            "data minus fit, in units of the noise</text>",
        )
        height = 410
    title, text = caption.split(": ", 1)
    return (
        f'<figure data-step="{html.escape(title)}">'
        f'<svg viewBox="0 0 640 {height}" fill="currentColor" '
        f'font-size="13" role="img" '
        f'aria-label="{html.escape(caption)}">{"".join(body)}</svg>'
        f"<figcaption><b>{html.escape(title)}.</b> {html.escape(text)}</figcaption></figure>"
    )


def two_lines(v: dict[str, Any]) -> list[str]:
    """Data, the fit with one line, the fit with two."""
    x, y, one, two = v["x"], v["y"], v["one"], v["two"]
    data: Trace = ("points", x, y)
    axis, limits = "Raman shift (cm⁻¹)", (0.0, 1200.0)
    parts: list[Trace] = [
        (f"part-{i}", x, two.components[name])
        for i, name in enumerate(("left", "right", "background"), 1)
    ]
    return [
        figure(
            axis,
            "Data: a maximum with a shoulder on its right side.",
            [data],
            limits=limits,
        ),
        figure(
            axis,
            f"One line: r² is {one.r_squared:.2f}, yet the residuals swing up and down far beyond "
            "the noise. The model misses something.",
            [data, ("fit", x, one.best_fit)],
            limits=limits,
            residual=(x, (y - np.array(one.best_fit)) / v["noise"]),
        ),
        figure(
            axis,
            "Two lines: the residuals are now an even band of noise.",
            [data, *parts, ("fit", x, two.best_fit)],
            limits=limits,
            residual=(x, (y - np.array(two.best_fit)) / v["noise"]),
        ),
    ]


def iron_k_edge(v: dict[str, Any]) -> list[str]:
    """Data, the start of the fit, the result with its parts."""
    x, y, result = v["x"], v["y"], v["result"]
    data: Trace = ("points", x, y)
    axis, limits = "Energy (eV)", (0.0, 1.6)
    parts: list[Trace] = [
        (f"part-{i}", x, result.components[name])
        for i, name in enumerate(("edge", "white_line", "pre_edge"), 1)
    ]
    return [
        figure(
            axis,
            "Data: an edge, a strong line on top of it and a weak peak before it.",
            [data],
            limits=limits,
        ),
        figure(
            axis,
            "Start: the start values only need to be roughly right. Each part must lie near its "
            "feature.",
            [data, ("start", x, result.init_fit)],
            limits=limits,
        ),
        figure(
            axis,
            "Fit: the three parts add up to the spectrum, and the residuals show no structure.",
            [data, *parts, ("fit", x, result.best_fit)],
            limits=limits,
            residual=(x, (y - np.array(result.best_fit)) / v["noise"]),
        ),
    ]


def band_series(v: dict[str, Any]) -> list[str]:
    """The spectra, the joint fit, the decay of the heights."""
    x, spectra, series = v["wavelength"], v["spectra"], v["series"]
    axis, limits = "Wavelength (nm)", (-0.05, 1.2)
    data: list[Trace] = [("points", x, s.y) for s in spectra]
    fits: list[Trace] = [("fit", x, s.best_fit) for s in series.dataset_slices]
    heights, decay = v["heights"], v["decay"]
    t = np.linspace(0, 80, 161)
    amplitude, tau = (decay.parameters[f"A.{n}"].value for n in ("amplitude", "tau"))
    return [
        figure(
            axis,
            "Spectra: six spectra within 80 minutes. The band at 430 nm fades while one at 500 nm "
            "grows.",
            data,
            limits=limits,
        ),
        figure(
            axis,
            "Joint fit: one position and one width per band for all six spectra, and a height for "
            "each spectrum.",
            [*data, *fits],
            limits=limits,
        ),
        figure(
            "Time (min)",
            f"Decay: the heights of band A fall with a lifetime of {tau:.1f} minutes.",
            [
                ("fit", t, amplitude * np.exp(-t / tau)),
                ("points", v["minutes"], [p.value for p in heights]),
            ],
            limits=limits,
        ),
    ]


def at_start(model: FitGraph, x: np.ndarray) -> np.ndarray:
    """The curve of the start values."""
    start = {f"{n.id}.{name}": p.value for n in model.nodes for name, p in n.parameters.items()}
    return evaluate(model, start, MeasurementData(x=x, y=x))


@dataclass(frozen=True)
class View:
    """One line in the plot of a situation, chosen by a button, and what it shows."""

    button: str
    verdict: str
    traces: list[Trace]
    marks: list[tuple[float, float, str]] = field(default_factory=list)
    """Words in the plot: x, y and text."""


def thumbnail(x: np.ndarray, y: np.ndarray) -> str:
    """The data as a small picture for the button of a situation."""
    low, high = float(y.min()), float(y.max())
    dots = path(
        4 + (x - x[0]) / (x[-1] - x[0]) * 112,
        44 - (y - low) / (high - low) * 38,
        dots=True,
    )
    return (
        f'<svg viewBox="0 0 120 50" aria-hidden="true"><path class="sf-steps__points" '
        f'{STROKES["points"]} d="{dots}"/></svg>'
    )


def situation(
    name: str,
    data: tuple[np.ndarray, np.ndarray],
    views: list[View],
    *,
    title: str,
    answer: str,
    code: str,
    top: float,
) -> tuple[str, str]:
    """The button of a situation, and its panel: the answer, one plot and the code.

    Radio buttons and ``components/pick.css`` do the switching, so it works with the keyboard and
    without JavaScript. A browser that lacks ``:has()`` shows every panel and every line. The last
    view is the recommended one and is shown first.
    """
    x, y = data
    x0, x1 = float(x[0]), float(x[-1])
    low = -0.04 * top
    grid, _ = frame({"x": (x0, x1), "axis": "Position"}, low, top)

    def px(at: Any) -> Any:
        return LEFT + (np.asarray(at) - x0) / (x1 - x0) * (RIGHT - LEFT)

    def py(at: Any) -> Any:
        return BOTTOM - (np.asarray(at) - low) / (top - low) * (BOTTOM - TOP)

    def line(kind: str, xs: Any, ys: Any) -> str:
        dots = kind == "points"
        scale = "" if dots or kind == "ring" else ' pathLength="1"'
        if kind == "ring":
            return "".join(
                f'<circle class="sf-pick__ring" cx="{a:.1f}" cy="{b:.1f}" r="8" {STROKES["fit"]}/>'
                for a, b in zip(px(xs), py(ys), strict=True)
            )
        return (
            f'<path class="sf-steps__{kind}" {STROKES[kind]}{scale} '
            f'd="{path(px(xs), py(ys), dots=dots)}"/>'
        )

    buttons, lines, verdicts = [], [], []
    for number, view in enumerate(views, 1):
        checked = " checked" if number == len(views) else ""
        kind = view.traces[-1][0] if view.traces[-1][0] != "ring" else "fit"
        buttons.append(
            f'<label><input type="radio" name="sf-view-{name}" class="sf-pick__v{number}"{checked}>'
            f'<span><svg viewBox="0 0 34 12" aria-hidden="true"><path class="sf-steps__{kind}" '
            f'{STROKES[kind]} pathLength="1" d="M0 6L34 6"/></svg>{html.escape(view.button)}</span>'
            "</label>",
        )
        words = "".join(
            f'<text class="sf-pick__mark" x="{px(a):.1f}" y="{py(b):.1f}" text-anchor="middle">'
            f"{html.escape(text)}</text>"
            for a, b, text in view.marks
        )
        lines.append(
            f'<g class="sf-pick__view sf-pick__view-{number}">'
            f"{''.join(line(*trace) for trace in view.traces)}{words}</g>",
        )
        head, text = view.verdict.split(": ", 1)
        verdicts.append(
            f'<p class="sf-pick__view sf-pick__view-{number}"><b>{html.escape(view.button)}: '
            f"{html.escape(head)}.</b> {html.escape(text)}</p>",
        )
    chosen = " checked" if name == "seen" else ""
    card = (
        f'<label class="sf-pick__card"><input type="radio" name="sf-situation" '
        f'class="sf-pick__{name}"{chosen}>{thumbnail(x, y)}<b>{html.escape(title)}</b></label>'
    )
    panel = (
        f'<div class="sf-pick__panel sf-pick__panel-{name}" role="group" '
        f'aria-label="{html.escape(title)}"><p class="sf-pick__title">{html.escape(title)}</p>'
        f'<p class="sf-pick__answer">{answer}</p>'
        f'<fieldset class="sf-pick__views"><legend>Show in the plot</legend>{"".join(buttons)}'
        f'</fieldset><svg viewBox="0 0 640 306" fill="currentColor" font-size="13" role="img" '
        f'aria-label="{html.escape(title)}: the data and the line chosen above">{grid}'
        f"{line('points', x, y)}{''.join(lines)}</svg>"
        f'<div class="sf-pick__verdicts" aria-live="polite">{"".join(verdicts)}</div>'
        f"<pre><code>{html.escape(code, quote=False)}</code></pre></div>"
    )
    return card, panel


def solver_choice(v: dict[str, Any]) -> list[str]:
    """The four situations of ``Choosing a solver``, each with one plot to switch."""
    outliers, place, heights = v["outliers"], v["place"], v["heights"]
    level = {name: r.parameters["background.c"].value for name, r in outliers.items()}
    weight = {name: heights.parameters[f"{name}.amplitude"].value for name in "abc"}
    lost = place["auto"]
    if not (
        v["seen"].r_squared > 0.99
        and lost.success
        and lost.r_squared < 0.1
        and place["global"].r_squared > 0.99
        and level["auto"] > 270
        and 185 < level["irls:bisquare"] < 210
        and weight["b"] < 10
    ):
        msg = "[examples] solver-choice: the captions no longer fit the results"
        raise SystemExit(msg)

    x1, x2, x3, x4 = (v[f"x{i}"] for i in range(1, 5))
    y1, y2, y3, y4 = (v[f"y{i}"] for i in range(1, 5))
    known = [(c, s, v["peak"](x4, 1.0, c, s)) for c, s in v["bands"].values()]
    found = [weight[name] * shape for name, (_, _, shape) in zip("abc", known, strict=True)]
    parts = ("part-1", "part-2", "part-3")
    pairs = [
        situation(
            "seen",
            (x1, y1),
            [
                View(
                    "Your start",
                    "a rough guess: Each peak starts near its top. Height and width may be off.",
                    [("start", x1, at_start(v["seen_model"], x1))],
                ),
                View(
                    "After the fit",
                    "all three peaks are found: This is the normal case. You need no other solver.",
                    [("fit", x1, v["seen"].best_fit)],
                ),
            ],
            title="I can see the peaks",
            answer='<b>Take <code>"auto"</code>.</b> It picks the method that suits your model.',
            code='result = fit(model, data, FitOptions(solver="auto"))',
            top=1100.0,
        ),
        situation(
            "outliers",
            (x2, y2),
            [
                View(
                    '"auto"',
                    f"pulled up by the bad points: The background comes out as {level['auto']:.0f}. "
                    "The data were made with 200.",
                    [("start", x2, outliers["auto"].best_fit)],
                    [(12, 400, "too high")],
                ),
                View(
                    '"irls:bisquare"',
                    "the bad points hardly count: The background comes out as "
                    f"{level['irls:bisquare']:.0f}. The data were made with 200. The circles mark the "
                    "ten bad points.",
                    [
                        ("fit", x2, outliers["irls:bisquare"].best_fit),
                        ("ring", x2[v["spikes"]], y2[v["spikes"]]),
                    ],
                ),
            ],
            title="Some points are far off",
            answer='<b>Take <code>"irls:bisquare"</code>.</b> Points far from the curve get almost no '
            "weight, so you need not remove them by hand.",
            code='result = fit(model, data, FitOptions(solver="irls:bisquare"))',
            top=2500.0,
        ),
        situation(
            "place",
            (x3, y3),
            [
                View(
                    "Your start",
                    "both peaks start near 30: The large peak at 70 has no start near it.",
                    [("start", x3, at_start(v["place_model"], x3))],
                ),
                View(
                    '"auto"',
                    "misses the large peak: It improves the start step by step and never gets to 70. "
                    "It still reports success=True, so always look at the curve.",
                    [("start", x3, lost.best_fit)],
                    [(70, 1115, "missed")],
                ),
                View(
                    '"global"',
                    "finds both peaks: It tries many places within the limits you give, and then "
                    "refines the best ones.",
                    [("fit", x3, place["global"].best_fit)],
                ),
            ],
            title="I do not know where the peaks are",
            answer='<b>Take <code>"global"</code>.</b> It searches the whole range between '
            "<code>min</code> and <code>max</code>. One run can still miss a peak: try several seeds and keep the best fit.",
            code='result = fit(model, data, FitOptions(solver="global", seed=1))',
            top=1220.0,
        ),
        situation(
            "heights",
            (x4, y4),
            [
                View(
                    "What you know",
                    "place and width of three bands: Only their heights are unknown.",
                    [
                        (part, x4, 450 * shape)
                        for part, (_, _, shape) in zip(parts, known, strict=True)
                    ],
                ),
                View(
                    '"nnls"',
                    f"the middle band is not there: The heights come out as {weight['a']:.0f}, "
                    f"{weight['b']:.0f} and {weight['c']:.0f}. The data were made with 800, 0 and 450.",
                    [
                        *((part, x4, y) for part, y in zip(parts, found, strict=True)),
                        ("fit", x4, heights.best_fit),
                    ],
                ),
            ],
            title="Only the heights are unknown",
            answer='<b>Take <code>"nnls"</code>.</b> It computes the best heights directly, so it needs '
            "no start values. With <code>min=0</code> no height is negative.",
            code='result = fit(model, data, FitOptions(solver="nnls"))',
            top=1000.0,
        ),
    ]
    cards, panels = ["".join(part) for part in zip(*pairs, strict=True)]
    return [
        f'<fieldset class="sf-pick__cards"><legend>What is your case?</legend>{cards}</fieldset>',
        panels,
    ]


def count_noise(v: dict[str, Any]) -> list[str]:
    """What three ways to state the noise of few counts do to the area of a peak."""
    low, middle, high = np.percentile(v["areas"], [16, 50, 84], axis=0)
    names = ("sigma = √counts", "no sigma", 'objective="poisson"')
    return [
        share(
            "Few counts: The area of a peak with 4 counts at its maximum, in 2000 simulated "
            f"spectra. With sigma = √counts half of the areas are below {middle[0]:.0f} % of the "
            "true one. The other two have no such shift. Dot: median. Line: the middle 68 % of "
            "the fits.",
            [(name, middle[i], (low[i], high[i]), i > 0) for i, name in enumerate(names)],
            axis="fitted area, true area = 100 %",
            span=(50.0, 130.0),
            truth=100.0,
        ),
    ]


def noise_choice(v: dict[str, Any]) -> list[str]:
    """How often the standard error of a width covers the true width."""
    known, none, half, single, matrix = v["coverage"]
    return [
        share(
            "How often the standard error holds: The share of 2000 simulated fits whose width lies "
            "within one standard error of the true one. It should be 68 %, the vertical line. It "
            "is close to that with the right noise, and also without sigma, when all points are "
            "equally noisy. A sigma that is too small, or noise shared by neighbours that is not "
            "stated, gives errors that are too small.",
            [
                ("right sigma", known, None, True),
                ("no sigma", none, None, True),
                ("sigma half as large as the noise", half, None, False),
                ("interpolated data, only sigma", single, None, False),
                ("interpolated data, covariance matrix", matrix, None, True),
            ],
            axis="fits within one standard error",
            span=(20.0, 100.0),
            truth=68.3,
        ),
    ]


EXAMPLES: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "two-lines": two_lines,
    "iron-k-edge": iron_k_edge,
    "band-series": band_series,
    "solver-choice": solver_choice,
    "count-noise": count_noise,
    "noise-choice": noise_choice,
}

SCRIPTS = {"count-noise": "solver-choice"}
"""The folder of the script where it has another name than the figures."""

STACKED = {"solver-choice", "count-noise", "noise-choice"}
"""Figures that stand below each other: they are cases to compare and not steps."""


def main() -> int:
    """Run every example and write its figures."""
    for name, draw in EXAMPLES.items():
        variables = runpy.run_path(
            str(DOCS_DIR / "examples" / SCRIPTS.get(name, name) / "example.py"),
        )
        target = DOCS_DIR / "includes" / f"example-{name}.generated.txt"
        target.write_text(
            f'<div class="sf-steps{" sf-steps--all" if name in STACKED else ""}">'
            f"{''.join(draw(variables))}</div>\n",
            encoding="utf-8",
        )
        print(f"[examples] wrote {target.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
