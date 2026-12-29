// Makes the function catalogue (docs/reference/models/index.md) interactive.
//
// The page is complete without this script: docs/_render_catalogue.py prints both examples of
// every function with plot and code. The script adds the example buttons, the sliders, the search
// field and the choice between text beside and text above the plot.
//
// The kernels below are a second implementation, so they are checked twice. When a plot is set
// up, its kernel must reproduce the curve that the build drew with spectrafit_core; if it does not,
// that function keeps its fixed plot and gets no sliders. tests/parity/test_catalogue_kernels.py
// compares the values themselves.
const SfKernels = (() => {
  const { exp, log, PI, SQRT2, sqrt, atan, tanh, cos } = Math;
  // Weideman (1994): rational approximation of the Faddeeva function w(z), Im z >= 0, real part.
  const N = 40, L = sqrt(N / SQRT2);
  const c = Array.from({ length: N }, (_, i) => {
    let s = 0;
    for (let k = 1 - 2 * N; k < 2 * N; k++) {
      const t = L * Math.tan((k * PI) / N / 4);
      s += exp(-t * t) * (L * L + t * t) * cos(((i + 1) * k * PI) / N / 2);
    }
    return s / (4 * N);
  });
  function faddeeva(x, y) {
    const dr = L + y, di = -x, d = dr * dr + di * di;
    const nr = L - y, ni = x;
    const zr = (nr * dr + ni * di) / d, zi = (ni * dr - nr * di) / d;
    let pr = 0, pi = 0;
    for (let k = N - 1; k >= 0; k--) [pr, pi] = [pr * zr - pi * zi + c[k], pr * zi + pi * zr];
    const ir = dr / d, ii = -di / d;
    return 2 * (pr * (ir * ir - ii * ii) - pi * 2 * ir * ii) + ir / sqrt(PI);
  }
  const erfcx = (x) => faddeeva(0, x); // for x >= 0
  const erfc = (x) => (x >= 0 ? exp(-x * x) * erfcx(x) : 2 - exp(-x * x) * erfcx(-x));
  const bell = (u) => exp(-0.5 * u * u);
  const u = (x, p) => (x - p.center) / p.sigma;
  const mix = (x, p) => p.amplitude * (p.fraction / (1 + u(x, p) ** 2) + (1 - p.fraction) * bell(u(x, p)));
  // Exponentially modified Gaussian; the other blurred decays are built from it.
  const emg = (x, p) => {
    const z = (p.center + p.gamma * p.sigma ** 2 - x) / (SQRT2 * p.sigma), a = (p.amplitude * p.gamma) / 2;
    return z >= 0 ? a * bell(u(x, p)) * erfcx(z) : a * exp(p.gamma * (p.center - x) + (p.gamma * p.sigma) ** 2 / 2) * erfc(z);
  };
  const decay = (x, amplitude, rate, center, sigma) => emg(x, { amplitude: amplitude / rate, gamma: rate, center, sigma });
  const chebyshev = (t, n) => {
    let [a, b] = [1, t];
    for (let k = 0; k < n; k++) [a, b] = [b, 2 * t * b - a];
    return a;
  };
  const unit = (x, low, high) => (2 * x - low - high) / (high - low);
  // de Boor's algorithm for a cubic spline whose end knots count four times.
  function spline(x, p) {
    const t = [...Array(3).fill(p.knots[0]), ...p.knots, ...Array(3).fill(p.knots.at(-1))];
    let k = 3;
    while (k < t.length - 5 && x >= t[k + 1]) k++;
    const d = [0, 1, 2, 3].map((j) => p[`c${j + k - 3}`]);
    for (let r = 1; r <= 3; r++)
      for (let j = 3; j >= r; j--) {
        const w = (x - t[j + k - 3]) / (t[j + 1 + k - r] - t[j + k - 3]);
        d[j] = (1 - w) * d[j - 1] + w * d[j];
      }
    return d[3];
  }
  // Monotone cubic through the points of a table, as scipy.interpolate.PchipInterpolator.
  function slopes({ x, y }) {
    const h = x.slice(1).map((v, i) => v - x[i]), s = h.map((v, i) => (y[i + 1] - y[i]) / v);
    const end = (h0, h1, s0, s1) => {
      const d = ((2 * h0 + h1) * s0 - h0 * s1) / (h0 + h1);
      if (Math.sign(d) !== Math.sign(s0)) return 0;
      return Math.sign(s0) !== Math.sign(s1) && Math.abs(d) > 3 * Math.abs(s0) ? 3 * s0 : d;
    };
    const n = h.length;
    return x.map((_, i) => {
      if (i === 0) return end(h[0], h[1], s[0], s[1]);
      if (i === n) return end(h[n - 1], h[n - 2], s[n - 1], s[n - 2]);
      if (s[i - 1] * s[i] <= 0) return 0;
      const a = 2 * h[i] + h[i - 1], b = h[i] + 2 * h[i - 1];
      return (a + b) / (a / s[i - 1] + b / s[i]);
    });
  }
  function measured(at, table) {
    const { x, y } = table;
    table.d ??= slopes(table);
    let i = 0;
    while (i < x.length - 2 && at >= x[i + 1]) i++;
    const h = x[i + 1] - x[i], t = (at - x[i]) / h;
    return (
      y[i] * (1 + 2 * t) * (1 - t) ** 2 + h * table.d[i] * t * (1 - t) ** 2 +
      y[i + 1] * t * t * (3 - 2 * t) + h * table.d[i + 1] * t * t * (t - 1)
    );
  }
  const pearson = (v, m) => (1 + v * v * (2 ** (1 / m) - 1)) ** -m;
  return {
    gaussian: (x, p) => p.amplitude * bell(u(x, p)),
    lorentzian: (x, p) => p.amplitude / (1 + u(x, p) ** 2),
    pseudo_voigt: mix,
    voigt: mix,
    true_voigt: (x, p) => {
      const s = p.sigma * SQRT2;
      return (p.amplitude * faddeeva((x - p.center) / s, p.gamma / s)) / faddeeva(0, p.gamma / s);
    },
    pearson7: (x, p) => p.amplitude * pearson(u(x, p), p.m),
    moffat: (x, p) => p.amplitude * (1 + u(x, p) ** 2) ** -p.beta,
    students_t: (x, p) => p.amplitude * (1 + u(x, p) ** 2 / p.nu) ** (-(p.nu + 1) / 2),
    log_normal: (x, p) => (x > 0 ? p.amplitude * bell(log(x / p.center) / p.sigma) : 0),
    fano: (x, p) => {
      const e = (x - p.center) / p.gamma;
      return (p.amplitude * (p.q + e) ** 2) / (1 + e * e);
    },
    breit_wigner: (x, p) => {
      const d = x - p.center, h = p.sigma / 2;
      return (p.amplitude * (p.q * h + d) ** 2) / (d * d + h * h);
    },
    skewed_gaussian: (x, p) => p.amplitude * bell(u(x, p)) * erfc((-p.gamma * u(x, p)) / SQRT2),
    exp_gaussian: emg,
    exp_gaussian_left: (x, p) => emg(2 * p.center - x, p),
    exp_conv_exp: (x, p) => {
      const t = x - p.center, d = p.lam2 - p.lam1;
      return t < 0 ? 0 : p.amplitude * p.lam1 * p.lam2 * exp(-p.lam1 * t) * (d ? -Math.expm1(-d * t) / d : t);
    },
    pci_approx: (x, p) => {
      const s = p.asymmetry, v = u(x, p);
      return ((p.amplitude / p.sigma) * (s ? s / Math.sinh(PI * s) : 1 / PI) * exp(2 * s * atan(v))) / (1 + v * v);
    },
    doniach_sunjic: (x, p) =>
      (p.amplitude * cos((PI * p.gamma) / 2 + (1 - p.gamma) * atan(u(x, p)))) / (1 + u(x, p) ** 2) ** ((1 - p.gamma) / 2),
    split_gaussian: (x, p) => p.amplitude * bell((x - p.center) / (x < p.center ? p.sigma_l : p.sigma_r)),
    split_pearson7: (x, p) =>
      p.amplitude * (x < p.center ? pearson((x - p.center) / p.sigma_l, p.m_l) : pearson((x - p.center) / p.sigma_r, p.m_r)),
    asym_ir: (x, p) => (p.amplitude * bell(u(x, p))) / (1 + exp(Math.min(50, -p.k * (x - p.center)))),
    harmonic_ir: (x, p) => p.amplitude / ((p.center ** 2 - x * x) ** 2 + (p.sigma * x) ** 2),
    constant: (x, p) => p.c,
    linear: (x, p) => p.slope * x + p.intercept,
    quadratic: (x, p) => p.amplitude * (x - p.center) ** 2 + p.offset,
    polynomial2: (x, p) => p.c0 + p.c1 * (x - p.x0) + p.c2 * (x - p.x0) ** 2,
    chebyshev: (x, p) => {
      let sum = 0;
      for (let k = 0; `c${k}` in p; k++) sum += p[`c${k}`] * chebyshev(unit(x, p.x_min, p.x_max), k);
      return sum;
    },
    bspline: spline,
    poly2d: (x, p, y) => {
      let sum = 0;
      for (let i = 0; i <= 3; i++)
        for (let j = 0; i + j <= 3; j++)
          sum += p[`c_${i}_${j}`] * chebyshev(unit(x, p.x_min, p.x_max), i) * chebyshev(unit(y, p.y_min, p.y_max), j);
      return sum;
    },
    arctan_step: (x, p) => p.amplitude * (0.5 + atan(u(x, p)) / PI),
    tanh_step: (x, p) => p.amplitude * (0.5 + 0.5 * tanh(u(x, p))),
    erfc_step: (x, p) => p.amplitude * 0.5 * erfc(u(x, p) / SQRT2),
    exp_gaussian_step: (x, p) => (p.amplitude * erfc(-u(x, p) / SQRT2)) / 2 - emg(x, p) / p.gamma,
    exp_conv_exp_step: (x, p) => {
      const t = x - p.center, { lam1: a, lam2: b } = p;
      if (t < 0) return 0;
      return p.amplitude * (1 - (a === b ? exp(-a * t) * (1 + a * t) : (b * exp(-a * t) - a * exp(-b * t)) / (b - a)));
    },
    double_exponential: (x, p) => p.A1 * exp(-p.lam1 * x) + p.A2 * exp(-p.lam2 * x),
    kww: (x, p) => (x >= 0 ? p.amplitude * exp(-((x / p.tau) ** p.beta)) : 0),
    irf_exp: (x, p) => decay(x, p.amplitude, 1 / p.tau, p.center, p.sigma),
    // Species 0 to species 1 and out of the scheme, the one scheme that the examples show.
    kinetic_species: (x, p) => {
      const n = (rate) => decay(x, 1, rate, p.center, p.sigma), share = p.k_0_1 / (p.k_1 - p.k_0_1);
      return p.amplitude_0 * n(p.k_0_1) + p.amplitude_1 * share * (n(p.k_0_1) - n(p.k_1));
    },
    // Closed form for two of species 0 that vanish together beside a simple decay.
    kinetic_ode: (x, p) => {
      const t = x - p.center, pair = 2 * p.k_0_0_to;
      return t < 0 ? 0 : (p.amplitude_0 * p.k_0) / ((p.k_0 + pair) * exp(p.k_0 * t) - pair);
    },
    saturating_exponential: (x, p) => p.amplitude * (1 - exp(-p.rate * x)),
    power_saturation: (x, p) => p.amplitude * (1 - (1 + (p.rate * x) / 2) ** -2),
    power_law_offset: (x, p) => p.amplitude * (p.offset + x) ** (-1 / p.shape),
    mgh09_rational: (x, p) => (p.amplitude * (x * x + p.num_lin * x)) / (x * x + p.den_lin * x + p.den_const),
    rational_cubic: (x, p) =>
      (p.a0 + x * (p.a1 + x * (p.a2 + x * p.a3))) / (1 + x * (p.b1 + x * (p.b2 + x * p.b3))),
    generalised_logistic: (x, p) => p.amplitude / (1 + exp(p.shift - p.rate * x)) ** (1 / p.shape),
    exp_over_linear: (x, p) => exp(-p.rate * x) / (p.lin_const + p.lin_slope * x),
    hill: (x, p) => (x > 0 ? p.amplitude / (1 + (p.x_half / x) ** p.n) : 0),
    logarithmic: (x, p) => p.amplitude * log(x + p.x_off),
    sinusoid: (x, p) => p.amplitude * Math.sin(p.omega * x + p.phase),
    reference: (x, p) => p.amplitude * measured(x - p.shift, p.table),
    tauc: (x, p) => (x > p.e_gap ? p.amplitude * (x - p.e_gap) ** p.exponent : 0),
    cauchy_dispersion: (x, p) => (x > 0 ? p.a + p.b / x ** 2 + p.c / x ** 4 : 0),
  };
})();

(() => {
  if (typeof document === "undefined") return;
  const SVG = "http://www.w3.org/2000/svg";
  const RINGS = [0.2, 0.4, 0.6, 0.8]; // as in docs/_render_catalogue.py
  const make = (tag, props = {}, ...children) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
  };
  const pair = (text) => text.split(" ").map(Number);
  // As many digits as the slider can resolve, never "1e-17" for a zero.
  function show(value, [low, high]) {
    const digits = Math.max(0, 2 - Math.floor(Math.log10(high - low)));
    if (Math.abs(value) >= 1e6) return value.toExponential(2).replace("e+", "e");
    return digits > 6 ? value.toExponential(2) : (Math.abs(value) < 10 ** -digits / 2 ? 0 : value).toFixed(digits);
  }

  function plot(figure, model, constants) {
    const svg = figure.querySelector("svg");
    const [left, right, top, bottom] = pair(svg.dataset.frame);
    const [x0, x1] = pair(svg.dataset.x), [y0, y1] = pair(svg.dataset.y);
    const lines = [...svg.querySelectorAll(".sf-cat__curve")]; // several for the cuts through a surface
    const sy = (y) => bottom - ((y - y0) / (y1 - y0)) * (bottom - top);
    if (!lines.length) {
      const cuts = svg.dataset.cuts ? pair(svg.dataset.cuts) : [null];
      const groups = [...svg.querySelectorAll(".sf-cat__rings")];
      const wide = (right - left - 14 * (cuts.length - 1)) / cuts.length;
      return { check: () => groups.length === cuts.length, draw(p, start) {
        const c = Object.keys(p).filter((k) => k.startsWith("center")), s = Object.keys(p).filter((k) => k.startsWith("sigma"));
        groups.forEach((g, i) => {
          // Rings sit at fixed heights of the example, so a lower amplitude loses its inner rings.
          const height = (p.amplitude / start.amplitude) * (cuts[i] === null ? 1 : Math.exp(-0.5 * ((cuts[i] - p[c[2]]) / p[s[2]]) ** 2));
          const fx = wide / (x1 - x0), fy = (bottom - top) / (y1 - y0);
          [...g.children].forEach((ring, k) => {
            const r = height > RINGS[k] ? Math.sqrt(2 * Math.log(height / RINGS[k])) : 0;
            const cx = left + i * (wide + 14) + (p[c[0]] - x0) * fx, cy = bottom - (p[c[1]] - y0) * fy, rho = p.rho ?? 0;
            const points = Array.from({ length: 72 }, (_, n) => {
              const a = Math.cos((n * Math.PI) / 36), b = Math.sin((n * Math.PI) / 36);
              const px = cx + r * p[s[0]] * fx * a, py = cy - r * p[s[1]] * fy * (rho * a + Math.sqrt(1 - rho * rho) * b);
              return `${px.toFixed(1)} ${py.toFixed(1)}`;
            });
            ring.setAttribute("d", `M${points.join("L")}Z`);
          });
        });
      } };
    }
    const kernel = (x, p, i) => SfKernels[model](x, { ...constants, ...p }, Number(lines[i].dataset.cut));
    const at = (px) => x0 + ((px - left) / (right - left)) * (x1 - x0);
    const printed = lines.map((line) => line.getAttribute("d").slice(1).split("L").map(pair));
    const group = lines[0].parentNode;
    const ghosts = lines.map((line) => line.cloneNode());
    ghosts.forEach((ghost) => {
      ghost.setAttribute("class", "sf-cat__ghost");
      ghost.setAttribute("stroke", "#8f8f8f88");
    });
    const width = document.createElementNS(SVG, "g");
    width.setAttribute("class", "sf-cat__width");
    const wantsWidth = figure.closest(".sf-cat").hasAttribute("data-width");
    const unit = (svg.querySelector(".sf-cat__axis").textContent.match(/\(([^()]+)\)$/) || ["", ""])[1];
    return {
      check: (p) => printed.every((points, k) => points.every(([, py], i) => {
        const y = sy(kernel(x0 + ((x1 - x0) * i) / (points.length - 1), p, k));
        return Math.abs(Math.min(Math.max(y, top - 300), bottom + 300) - py) < 0.11;
      })),
      draw(p, start, moved) {
        let values;
        lines.forEach((line, k) => {
          values = [];
          for (let i = 0; i <= 480; i++) {
            const px = left + ((right - left) * i) / 480, y = sy(kernel(at(px), p, k));
            if (Number.isFinite(y)) values.push([px, Math.min(Math.max(y, top - 300), bottom + 300)]);
          }
          line.setAttribute("d", "M" + values.map(([a, b]) => `${a.toFixed(1)} ${b.toFixed(1)}`).join("L"));
        });
        if (moved && !ghosts[0].parentNode) group.prepend(...ghosts);
        if (!moved) ghosts.forEach((ghost) => ghost.remove());
        width.remove();
        if (!wantsWidth) return;
        // Width at half height, read off the drawn curve; left out when a side is outside the plot.
        const best = values.reduce((a, b, i) => (b[1] < values[a][1] ? i : a), 0), half = (values[best][1] + sy(0)) / 2;
        const side = (step) => {
          for (let i = best; values[i + step]; i += step) {
            const [a, b] = [values[i], values[i + step]];
            if (b[1] >= half) return a[0] + ((half - a[1]) / (b[1] - a[1])) * (b[0] - a[0]);
          }
          return null;
        };
        const l = side(-1), r = side(1);
        if (l === null || r === null) return;
        const near = r + 200 > right, size = ((r - l) / (right - left)) * (x1 - x0);
        width.innerHTML = `<line x1="${l}" x2="${r}" y1="${half}" y2="${half}" stroke="currentColor"/><text x="${near ? l - 8 : r + 8}" y="${half + 4}" text-anchor="${near ? "end" : "start"}">width ${show(size, [0, (x1 - x0) / 4])} ${unit}</text>`;
        svg.append(width);
      },
    };
  }

  // Finds `name=value` in the highlighted code and returns a function that rewrites the value.
  function codeWriter(block, names) {
    const slots = {};
    for (const token of block.querySelectorAll("code span")) {
      const name = token.textContent;
      if (!names.includes(name) || slots[name] || !token.nextSibling?.textContent.startsWith("=")) continue;
      const slot = make("span", { className: "mf" });
      while (token.nextSibling && !/^[,)]/.test(token.nextSibling.textContent)) token.nextSibling.remove();
      token.after(make("span", { className: "o", textContent: "=" }), slot);
      slots[name] = slot;
    }
    return (name, text) => slots[name] && (slots[name].textContent = text);
  }

  function setUp(entry) {
    const model = entry.dataset.model;
    const grid = entry.querySelector(".sf-cat__grid");
    const figures = [...entry.querySelectorAll("figure[data-settings]")];
    const blocks = [...entry.querySelectorAll(".sf-cat__code > *")];
    const buttons = make("div", { className: "sf-cat__examples" });
    buttons.setAttribute("role", "group");
    buttons.setAttribute("aria-label", "Example");
    const choose = (chosen) => {
      // The theme gives figures a display of their own, which beats the attribute.
      figures.forEach((figure, i) => {
        figure.hidden = i !== chosen;
        figure.style.display = i === chosen ? "" : "none";
      });
      blocks.forEach((block, i) => (block.hidden = i !== chosen));
      [...buttons.children].forEach((b, i) => b.setAttribute("aria-pressed", i === chosen));
      figures[chosen].classList.remove("sf-cat--drawing");
      void figures[chosen].getBoundingClientRect();
      figures[chosen].classList.add("sf-cat--drawing");
    };
    figures.forEach((figure, i) => {
      buttons.append(make("button", { type: "button", textContent: figure.dataset.example, onclick: () => choose(i) }));
      const { p: start, range, constants = {} } = JSON.parse(figure.dataset.settings);
      const view = plot(figure, model, constants);
      if (!view.check(start)) {
        console.warn(`catalogue: the script does not reproduce the curve of ${model}, so it stays fixed`);
        return;
      }
      const p = { ...start };
      // Written into the code only once a slider has moved, so the printed start values stay as they are.
      let write = null;
      const reset = make("button", { type: "button", className: "sf-cat__reset", textContent: "Reset", hidden: true });
      const controls = make("div", { className: "sf-cat__sliders" });
      const inputs = Object.entries(range).map(([name, limits]) => {
        const output = make("output", { textContent: show(start[name], limits) });
        const input = make("input", { type: "range", min: limits[0], max: limits[1], step: "any", value: start[name] });
        input.addEventListener("input", () => {
          p[name] = Number(input.value);
          const text = show(p[name], limits);
          output.textContent = text;
          write ??= codeWriter(blocks[i], Object.keys(range));
          Object.entries(range).forEach(([n, l]) => write(n, n === name ? text : p[n] === start[n] ? String(start[n]) : show(p[n], l)));
          reset.hidden = false;
          view.draw(p, start, true);
        });
        controls.append(make("label", {}, make("span", { textContent: name }), input, output));
        return { name, limits, input, output };
      });
      reset.addEventListener("click", () => {
        Object.assign(p, start);
        inputs.forEach(({ name, limits, input, output }) => {
          input.value = start[name];
          output.textContent = show(start[name], limits);
          write?.(name, String(start[name]));
        });
        reset.hidden = true;
        view.draw(p, start, false);
        inputs[0]?.input.focus();
      });
      controls.append(reset);
      figure.append(controls);
      view.draw(p, start, false);
    });
    grid.querySelector(".sf-cat__figures").prepend(buttons);
    choose(0);
  }

  function tools(host, entries) {
    const empty = document.querySelector(".sf-cat-empty");
    const families = [...document.querySelectorAll(".sf-family")];
    const status = make("span", { className: "sf-cat-tools__count" });
    status.setAttribute("role", "status");
    const find = make("input", { type: "search", placeholder: "Find a function or a use, for example XPS" });
    find.setAttribute("aria-label", "Find a function");
    const words = new Map(entries.map((e) => [e, `${e.querySelector(".sf-cat__text").textContent} ${e.querySelector("h4").textContent} ${[...e.querySelectorAll("figcaption")].map((f) => f.textContent).join(" ")}`.toLowerCase()]));
    find.addEventListener("input", () => {
      const q = find.value.trim().toLowerCase();
      entries.forEach((e) => (e.hidden = !words.get(e).includes(q)));
      families.forEach((f) => (f.hidden = !f.querySelector(".sf-cat:not([hidden])")));
      const n = entries.filter((e) => !e.hidden).length;
      status.textContent = q ? `${n} of ${entries.length} functions` : "";
      if (empty) empty.hidden = n > 0;
    });
    const layout = make("div", { className: "sf-cat__examples" });
    layout.setAttribute("role", "group");
    layout.setAttribute("aria-label", "Layout");
    const page = document.querySelector(".sf-catalogue");
    const stored = () => { try { return localStorage.getItem("sf-catalogue-layout"); } catch { return null; } };
    const set = (value) => {
      page.dataset.layout = value;
      [...layout.children].forEach((b) => b.setAttribute("aria-pressed", b.value === value));
      try { localStorage.setItem("sf-catalogue-layout", value); } catch { /* private window: the choice lasts for this page */ }
    };
    layout.append(...[["beside", "Text beside plot"], ["above", "Text above plot"]].map(([value, textContent]) =>
      make("button", { type: "button", value, textContent, onclick: () => set(value) })));
    set(stored() === "above" ? "above" : "beside");
    host.replaceChildren(find, status, layout);
  }

  // The picture above the tables: one line rests on a curve of the library, then blends into the
  // next. It moves only while it is visible, can be stopped, and stands still for readers who ask
  // their system for less motion. A name under the pointer or in focus shows its curve.
  function families(figure) {
    const HOLD = 2600, BLEND = 1100;
    const curves = JSON.parse(figure.dataset.curves);
    const line = figure.querySelector(".sf-morph__line");
    const links = [...figure.querySelectorAll(".sf-morph__names a")];
    const button = make("button", { type: "button", className: "sf-morph__button" });
    let index = 0, since = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, seen = false, frame = 0;
    const draw = (from, to, part) => {
      line.setAttribute("points", from.map((v, i) => `${20 + 5 * i},${(v + (to[i] - v) * part).toFixed(1)}`).join(" "));
    };
    const mark = (active) => links.forEach((a, i) => a.classList.toggle("sf-morph__name--active", i === active));
    const rest = (i) => { index = i; since = 0; draw(curves[i], curves[i], 0); mark(i); };
    const step = (now) => {
      if (!figure.isConnected) return;
      since ||= now;
      const part = Math.min(Math.max((now - since - HOLD) / BLEND, 0), 1);
      if (part === 1) rest((index + 1) % curves.length);
      else if (part > 0) {
        draw(curves[index], curves[(index + 1) % curves.length], part * part * (3 - 2 * part));
        mark(-1);
      }
      frame = requestAnimationFrame(step);
    };
    const update = () => {
      cancelAnimationFrame(frame);
      button.textContent = playing ? "Pause" : "Play";
      since = 0;
      if (playing && seen) frame = requestAnimationFrame(step);
    };
    links.forEach((a, i) => ["pointerenter", "focus"].forEach((type) => a.addEventListener(type, () => rest(i))));
    button.addEventListener("click", () => { playing = !playing; if (!playing) rest(index); update(); });
    new IntersectionObserver(([entry]) => { seen = entry.isIntersecting; update(); }).observe(figure);
    figure.querySelector("svg").after(button);
    figure.dataset.ready = "";
    rest(0);
    update();
  }

  // `document$` fires on every instant navigation, see katex-init.js.
  document$.subscribe(() => {
    const morph = document.querySelector(".sf-morph:not([data-ready])");
    if (morph) families(morph);
    const host = document.querySelector(".sf-cat-tools");
    if (!host || host.childElementCount) return;
    const entries = [...document.querySelectorAll(".sf-cat")];
    entries.forEach(setUp);
    tools(host, entries);
  });
})();
