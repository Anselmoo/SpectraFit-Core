---
icon: lucide/sigma
description: Every function with formula, plot, two examples and code, and the canonical wire strings for all 54 models in spectrafit-core, mirroring the model_manifest! macro.
tags:
  - Models
  - Rust
---

# Function catalogue

Every function you can fit, with its formula, two examples and the code to start from. Move the
sliders to see what a parameter does; the code below the plot follows. All examples are invented.

The values in the code are the start of the fit. Put them near your own peak, and give every width a lower
bound, for example `sigma_min=0`. Without one a fit can end at a negative width. For `gaussian` and some others that is the same
curve; for `fano`, `true_voigt`, `doniach_sunjic` and others it is a different one. Whole analyses are in the
[worked examples](../../examples/index.md).

<div class="sf-cat-tools"></div>

<div class="sf-cat-empty" hidden markdown>

![](../../images/empty-no-result-light.webp#only-light){ width=1200 height=800 loading=lazy }
![](../../images/empty-no-result-dark.webp#only-dark){ width=1200 height=800 loading=lazy }

**No function matches.** Try a shorter word or a technique such as XPS, or clear the search field.

</div>

<div class="sf-catalogue" markdown>

## Functions

--8<-- "docs/includes/catalogue.generated.txt"

</div>

## Model Reference

The same functions as tables, with the exact names, conventions and exceptions.

--8<-- "docs/includes/model-families.generated.txt"

!!! note "All 54 functions"
    The tables name every function of this version. A test compares the names with the code. 45 of them are also
    checked against a second implementation in NumPy; see [Benchmark engine](../../contributor-guide/benchmark-engine.md#parity-and-derivatives-of-the-kernels).

**Conventions:** amplitude = peak value at center (not area); $\sigma$ = standard
deviation (not FWHM; $\mathrm{FWHM} = 2\sqrt{2\ln 2}\,\sigma \approx 2.355\,\sigma$);
the pseudo-Voigt mixing weight is always named **`fraction`** — never `eta`, never
`frac`. Exceptions where a parameter deliberately means something else (HWHM
widths, asymptotic amplitudes) are called out per section.

Every free parameter of these models gets a standard error, except one held on a bound, one the data do
not determine, every parameter of an exact `irls` fit without measurement errors (`sigma`), for example of data
without noise, and every parameter of a fit that did not end at a minimum: see
[No standard errors away from a minimum](../../explanation/parameter-model.md#no-standard-errors-away-from-a-minimum).

### Symmetric peak lineshapes

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `gaussian` | <!-- formula:gaussian -->$A \cdot \exp\!\left(-\dfrac{(x-c)^2}{2\sigma^2}\right)$<!-- /formula --> | amplitude, center, sigma | `GAUSSIAN` |
| `lorentzian` | <!-- formula:lorentzian -->$\dfrac{A}{1 + \left(\dfrac{x-c}{\sigma}\right)^{\!2}}$<!-- /formula --> — $\sigma$ is the **HWHM** | amplitude, center, sigma | `LORENTZIAN` |
| `pseudo_voigt`[^wertheim-1974][^ida-2000] | <!-- formula:pseudo_voigt -->$A\!\left[\mathrm{fraction}\cdot\frac{1}{1+\!\left(\frac{x-c}{\sigma}\right)^{\!2}}+(1-\mathrm{fraction})\cdot e^{-\frac{(x-c)^2}{2\sigma^2}}\right]$<!-- /formula --> — the curve takes a `fraction` below 0 as 0 and one above 1 as 1, see [below](#pseudo-voigt-fraction) | amplitude, center, sigma, **fraction** | `PSEUDO_VOIGT` |
| `voigt`[^wertheim-1974][^ida-2000] | <!-- formula:voigt -->$A\!\left[\mathrm{fraction}\cdot\frac{1}{1+\!\left(\frac{x-c}{\sigma}\right)^{\!2}}+(1-\mathrm{fraction})\cdot e^{-\frac{(x-c)^2}{2\sigma^2}}\right]$<!-- /formula --> — the formula of Pseudo-Voigt, but `fraction` is not cut to $[0, 1]$ (frozen copy on the Python side; dedicated Rust kernel cross-checked in the parity test). **Not the literature's Voigt profile** (the true Gaussian⊗Lorentzian convolution, below as `true_voigt`) — this kernel exists for a fixed, pinned wire string and does not switch meaning if `true_voigt`'s formula ever changes | amplitude, center, sigma, **fraction** | `VOIGT` |
| `true_voigt` | <!-- formula:true_voigt -->$A \cdot \mathrm{Re}\!\left[W\!\left(\dfrac{x-c+i\gamma}{\sigma\sqrt{2}}\right)\right]\,/\,\mathrm{Re}\!\left[W\!\left(\dfrac{i\gamma}{\sigma\sqrt{2}}\right)\right]$<!-- /formula -->, $z=((x-c)+i\gamma)/(\sigma\sqrt{2})$, $z_0=i\gamma/(\sigma\sqrt{2})$, with the absolute value of $\gamma$: give it `gamma_min=0`, see [below](#true-voigt-gamma) — true Gaussian $\otimes$ Lorentzian via the Faddeeva function (Rust: a port of S. G. Johnson's Faddeeva Package[^johnson-faddeeva], the algorithm behind `scipy.special.wofz`, at full double precision; numpy: `scipy.special.wofz` $\to$ wheel-vs-numpy parity at machine precision) | amplitude, center, sigma, gamma | `TRUE_VOIGT` |
| `pearson7`[^pearson-1916][^hall-1977] | <!-- formula:pearson7 -->$A \cdot \left(1 + \left(\dfrac{x-c}{\sigma}\right)^{\!2}\left(2^{1/m}-1\right)\right)^{\!-m}$<!-- /formula --> — $\sigma$ is the **HWHM**; $m\to 1$ Lorentzian, $m\to\infty$ Gaussian | amplitude, center, sigma, m | `PEARSON7` |
| `moffat` | <!-- formula:moffat -->$A \cdot \left(1 + \left(\dfrac{x-c}{\sigma}\right)^{\!2}\right)^{\!-\beta}$<!-- /formula --> — $\sigma$ is a Lorentzian-family scale (the HWHM at $\beta=1$), not a standard deviation | amplitude, center, sigma, beta | `MOFFAT` |
| `students_t`[^student-1908] | <!-- formula:students_t -->$A \cdot \left(1 + \dfrac{(x-c)^2}{\nu\,\sigma^2}\right)^{\!-(\nu+1)/2}$<!-- /formula --> — $\sigma$ is a Lorentzian-family scale (the HWHM at $\nu=1$), not a standard deviation | amplitude, center, sigma, nu | `STUDENTS_T` |
| `log_normal` | <!-- formula:log_normal -->$A \cdot \exp\!\left(-\dfrac{\left(\ln(x/c)\right)^2}{2\sigma^2}\right),\quad x>0$<!-- /formula -->, else 0 — $\sigma$ is the log-space width. A peak of height $A$ at $x = c$, not the normalised log-normal distribution | amplitude, center, sigma | `LOG_NORMAL` |

**Why a Voigt shape at all.** A measured line is broadened by more than one
mechanism at once — Gaussian instrumental resolution or Doppler broadening,
convolved with a Lorentzian natural-lifetime or collisional/pressure
broadening — and the two do not simply add. `true_voigt` computes that
convolution directly; `pseudo_voigt`/`voigt` approximate it with a linear
mix, which is cheaper and usually adequate away from the line's far wings,
where the true convolution's Lorentzian tails and the mix's weighted-sum
tails diverge most.

**The width $\gamma$ of `true_voigt`.**{ #true-voigt-gamma } The curve depends on the absolute value of $\gamma$, so it has a kink at 0. On a line
that is nearly Gaussian a fit without a bound can stop at that kink with `success=False`, no standard errors
and no warning, although the curve is right. Give `gamma_min=0`: the fit then succeeds, with
`parameter_at_bound` where the line has no Lorentzian part.

**The `fraction` of `pseudo_voigt`.**{ #pseudo-voigt-fraction } Outside $[0, 1]$ the curve no longer changes with `fraction`. A fit to a line with a flatter top than a
Gaussian can therefore report a value such as −0.95, with the warning `parameter_unidentified`; the curve is that of 0. Give
`fraction_min=0, fraction_max=1` to get the bound reported instead. `voigt` has no such cut: there a `fraction` outside
$[0, 1]$ changes the curve, so bound it too.

**`pearson7`, `moffat` and `students_t` are one shape with an adjustable wing
weight.** Each reduces to a Lorentzian exactly at one value of its shape
parameter — `pearson7` at $m=1$, `moffat` at $\beta=1$, `students_t` at
$\nu=1$ — and pulls its tails in as that parameter grows, `pearson7` and
`students_t` both approaching a Gaussian in the limit. Pick between them by
which one your community already names, not by capability. They are in the
catalogue because it mirrors lmfit's, so a wire string a reader already knows
resolves to the same curve here. The
benchmark gives lmfit the function of spectrafit-core and uses
lmfit only as the optimiser, so no
number published here compares these shapes against lmfit's independent
implementations of them.

### Asymmetric / resonance lineshapes

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `fano`[^fano-1961] | <!-- formula:fano -->$A \cdot \dfrac{(q + \varepsilon)^2}{1 + \varepsilon^2},\quad \varepsilon=\dfrac{x-c}{\gamma}$<!-- /formula --> | amplitude, center, gamma, q | `FANO` |
| `breit_wigner`[^breit-wigner-1936] | Breit–Wigner–Fano <!-- formula:breit_wigner -->$A \cdot \dfrac{(q\sigma/2 + x - c)^2}{(x-c)^2 + (\sigma/2)^2}$<!-- /formula --> | amplitude, center, sigma, q | `BREIT_WIGNER` |
| `skewed_gaussian`[^azzalini-1985] | <!-- formula:skewed_gaussian -->$A \cdot \exp\!\left(-\dfrac{(x-c)^2}{2\sigma^2}\right)\cdot \left(1 + \mathrm{erf}\!\left(\dfrac{\gamma(x-c)}{\sigma\sqrt{2}}\right)\right)$<!-- /formula --> — $\gamma$ is the skew | amplitude, center, sigma, gamma | `SKEWED_GAUSSIAN` |
| `exp_gaussian`[^grushka-1972] | Exponentially-modified Gaussian (EMG) <!-- formula:exp_gaussian -->$A \cdot \dfrac{\gamma}{2}\exp\!\left(\dfrac{\gamma}{2}(2c-2x+\gamma\sigma^2)\right)\cdot\mathrm{erfc}\!\left(\dfrac{c-x+\gamma\sigma^2}{\sigma\sqrt{2}}\right)$<!-- /formula --> — evaluated via an overflow-free `erfcx`[^johnson-faddeeva] split; non-finite $\to$ 0 (Rust parity ~$10^{-9}$). **`A` is the total integrated area under the curve, not a peak height** — the standard EMG normalisation identity makes $\int f\,dx = A$ exactly for $\gamma>0$ | amplitude, center, sigma, gamma | `EXP_GAUSSIAN` |
| `exp_gaussian_left` | <!-- formula:exp_gaussian_left -->$A\,\dfrac{\gamma}{2}\,e^{\gamma(x-c)+\frac{(\gamma\sigma)^2}{2}}\,\mathrm{erfc}\!\left(\dfrac{x-c+\gamma\sigma^2}{\sigma\sqrt{2}}\right)$<!-- /formula --> — `exp_gaussian` mirrored at $c$, with its tail to low $x$; `A` is the area | amplitude, center, sigma, gamma | `EXP_GAUSSIAN_LEFT` |
| `doniach_sunjic`[^doniach-sunjic-1970] | <!-- formula:doniach_sunjic -->$A \cdot \dfrac{\cos\!\left(\tfrac{\pi\gamma}{2}+(1-\gamma)\arctan\!\left(\tfrac{x-c}{\sigma}\right)\right)}{\left(1+\left(\tfrac{x-c}{\sigma}\right)^{\!2}\right)^{(1-\gamma)/2}}$<!-- /formula -->, $u=(x-c)/\sigma$ — XPS core-level asymmetry $\gamma$ | amplitude, center, sigma, gamma | `DONIACH` |
| `split_gaussian` | <!-- formula:split_gaussian -->$A \cdot \exp\!\left(-\dfrac{(x-c)^2}{2\sigma_{\mathrm{L/R}}^2}\right),\quad \sigma_\mathrm{L}\text{ for }x<c,\;\sigma_\mathrm{R}\text{ for }x\ge c$<!-- /formula --> — bi-Gaussian: width `sigma_l` for $x < c$, `sigma_r` for $x \geq c$ | amplitude, center, sigma_l, sigma_r | `SPLIT_GAUSSIAN` |
| `split_pearson7`[^pearson-1916][^hall-1977] | <!-- formula:split_pearson7 -->$A \cdot \left(1+\left(\dfrac{x-c}{\sigma_{\mathrm{L/R}}}\right)^{\!2}\left(2^{1/m_{\mathrm{L/R}}}-1\right)\right)^{\!-m_{\mathrm{L/R}}},\quad \text{L/R by side}$<!-- /formula --> — Pearson VII with per-side width **and** exponent (`sigma_l`/`m_l` left, `sigma_r`/`m_r` right) | amplitude, center, sigma_l, sigma_r, m_l, m_r | `SPLIT_PEARSON7` |
| `asym_ir` | <!-- formula:asym_ir -->$\dfrac{A \cdot \exp\!\left(-\dfrac{(x-c)^2}{2\sigma^2}\right)}{1+\exp\!\left(-k(x-c)\right)}$<!-- /formula --> — Gaussian × logistic sigmoid; sigmoid exponent clamped at 50 (Rust parity) | amplitude, center, sigma, k | `ASYM_IR` |
| `harmonic_ir` | <!-- formula:harmonic_ir -->$\dfrac{A}{(c^2-x^2)^2+(\sigma x)^2}$<!-- /formula --> — driven damped harmonic-oscillator IR absorption; $\sigma$ is a damping coefficient with frequency units, not a standard deviation; not symmetric about $c$ ($f(c+d) \neq f(c-d)$) | amplitude, center, sigma | `HARMONIC_IR` |
| `pci_approx`[^kuchiev-sheinerman-1989][^armen-1987] | Line after post-collision interaction <!-- formula:pci_approx -->$\dfrac{A}{\sigma}\,\dfrac{S}{\sinh \pi S}\,\dfrac{e^{2S\arctan u}}{1+u^2},\quad u=\dfrac{x-c}{\sigma}$<!-- /formula --> — `asymmetry` is $S$: above 0 the line moves to high $x$, at 0 it is a Lorentzian. **`A` is the area** for every $S$; $\sigma$ is the half width at $S=0$; the maximum is at $c+S\sigma$ | amplitude, center, sigma, asymmetry | `PCI_APPROX` |
| `exp_conv_exp` | Two convolved exponential decays <!-- formula:exp_conv_exp -->$A\,\dfrac{\lambda_1\lambda_2}{\lambda_2-\lambda_1}\left(e^{-\lambda_1 (x-c)}-e^{-\lambda_2 (x-c)}\right),\quad x \ge c$<!-- /formula -->, else 0 — $c$ is the onset, **`A` is the area**, and the rates can be exchanged. Equal rates are allowed and lose no digits. With a negative rate, which no bound rules out, the curve grows without limit | amplitude, center, lam1, lam2 | `EXP_CONV_EXP` |

**Amplitude exceptions in this section, not covered by the blanket
"amplitude = peak value at center" convention above:** `fano` and
`breit_wigner` both evaluate to $A q^2$ at $x=c$ (not $A$), and the true
maximum of `fano` sits off-center at $x-c=\gamma/q$, not at $c$ itself;
`doniach_sunjic` evaluates to $A\cos(\pi\gamma/2)$ at $x=c$ (not $A$, for any
nonzero asymmetry $\gamma$); `asym_ir` evaluates to $A/2$ at $x=c$ (the
logistic factor is exactly $\tfrac12$ there, independent of $k$); `harmonic_ir`
evaluates to $A/(\sigma c)^2$ at $x=c$ (not $A$). In all five,
`amplitude` is a scale prefactor rather than the literal value the curve takes
at its center — seed an initial guess from an observed peak height with that
in mind.

`pci_approx` is the closed form for a line well above its threshold. Close to it the exact amplitude is
needed, which is not in the catalogue.

### Multi-dimensional peaks

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `gaussian2d` | $A \cdot e^{-(x-c_x)^2/(2\sigma_x^2) - (y-c_y)^2/(2\sigma_y^2)}$ — axis-aligned, `n_dims = 2` | amplitude, center_x, center_y, sigma_x, sigma_y | `GAUSSIAN2D` |
| `gaussian2d_corr` | $A \cdot \exp\!\left(-\dfrac{a^2 - 2\rho ab + b^2}{2(1-\rho^2)}\right)$ with $a=(x-c_x)/\sigma_x$, $b=(y-c_y)/\sigma_y$ — tilted ellipse, `n_dims = 2`; volume $2\pi A\sigma_x\sigma_y\sqrt{1-\rho^2}$ | amplitude, center_x, center_y, sigma_x, sigma_y, rho | `GAUSSIAN2D_CORR` |
| `gaussian_nd` | $A \cdot e^{-\sum_i (x_i-c_i)^2/(2\sigma_i^2)}$ — axis-aligned, parametric dimensionality: D is **inferred** from the node's indexed `center_0, center_1, …, center_{D-1}` parameters (via `infer_parametric_n_dims`), not from an explicit field — there is no `n_dims` field on `ModelNodeSpec`;[^n-dims-field] params are indexed | amplitude, center_0…center_{D−1}, sigma_0…sigma_{D−1} | `GAUSSIAN_ND` |

**Peaks whose axes are not those of the data.** `gaussian2d` and `gaussian_nd` have no cross
term. For a tilted detector or for broadening that is correlated between the two axes, use
`gaussian2d_corr` in two dimensions. Fitted with `gaussian2d`, such a peak gives a biased
`sigma_x` and `sigma_y`. In three and more dimensions there is no kernel with a cross term.

`rho` lies between −1 and 1, and the value is NaN outside. The Python factory bounds it to
$\pm(1-10^{-6})$ on each side without a bound of your own, unless you give an expression.

[^n-dims-field]: The number of `center_<i>` parameters of the node is the number of dimensions. A node
    without any raises an error that names the missing `center_0`.

### Polynomial / background models

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `constant` | <!-- formula:constant -->$c$<!-- /formula --> | c | `CONSTANT` |
| `linear` | <!-- formula:linear -->$\mathrm{slope} \cdot x + \mathrm{intercept}$<!-- /formula --> | slope, intercept | `LINEAR` |
| `quadratic` | <!-- formula:quadratic -->$A \cdot (x - c)^2 + \mathrm{offset}$<!-- /formula --> | amplitude, center, offset | `QUADRATIC` |
| `polynomial2` | <!-- formula:polynomial2 -->$c_0 + c_1 (x - x_0) + c_2 (x - x_0)^2$<!-- /formula --> | c0, c1, c2, x0 | `POLYNOMIAL2` |
| `chebyshev` | $\sum_{k=0}^{n} c_k T_k(u)$ with $u = \dfrac{2x - x_{\min} - x_{\max}}{x_{\max} - x_{\min}}$ and the Chebyshev polynomials $T_k$ | c0, c1, …, x_min, x_max | `CHEBYSHEV` |
| `bspline` | $\sum_i c_i B_i(x)$ with the cubic B-splines $B_i$ on the knots $t_0 < t_1 < \dots$ | c0, c1, …, t0, t1, … | `BSPLINE` |
| `poly2d` | $\sum_{i+j \le 3} c_{ij}\, T_i(u)\, T_j(v)$ — cubic surface, `n_dims = 2`; $u$ and $v$ run from −1 to 1 on the rectangle | c_0_0, c_1_0, c_0_1, c_2_0, c_1_1, c_0_2, c_3_0, c_2_1, c_1_2, c_0_3, x_min, x_max, y_min, y_max | `POLY2D` |

A quadratic node forms a convex bowl ideal for clean convex optimization objectives. Summing
several Quadratic nodes together builds a sum-of-squares landscape; pairing a quadratic with
a Linear node tilts the bowl.

For a curved background, use `polynomial2`. It is linear in $c_0$, $c_1$ and $c_2$, so all three
keep a finite standard error when the curvature is 0, where the vertex `center` of `quadratic` has no
effect on the curve. $x_0$ is a constant you give, best the middle of the axis. The Python factory
fixes it, and a fit refuses a free or tied $x_0$ (`SpecError`, kind `invalid_option`), because a
shift of $x_0$ is the same as a change of $c_0$ and $c_1$.

For more structure than that, use `chebyshev` or `bspline`. Both have as many coefficients as you ask
for (`chebyshev(id, order=10, x_min=..., x_max=...)`, `bspline(id, knots=[...])`), and both are linear in all of
them, so that `solver="varpro"` solves for the coefficients directly and `auto` takes that path when the
other nodes allow it. The ends of the domain and the knots are constants, as $x_0$ above.

- `chebyshev`: one smooth curve over the whole axis. Take the ends of the axis as the domain: the
  terms are then almost independent of each other at any order, which powers of $x$ are not. The first
  coefficient is a constant offset.
- `bspline`: a curve that can bend in one place without moving in another. `m` knots make `m + 2`
  coefficients; the first and the last knot count four times, and the $B_i$ add up to 1. Every interval needs data,
  and an interval should be wider than the peaks, or the spline takes them over.

Under a two-dimensional map, `poly2d` is the general polynomial surface of total order 3, in Chebyshev
polynomials of $u = \dfrac{2x - x_{\min} - x_{\max}}{x_{\max} - x_{\min}}$ and, in the same way, $v$. For a surface of
lower order fix the coefficients above it at 0. It is the surface

$$
z = K_0 + K_1 u + K_2 v + K_3 u^2 + K_4 uv + K_5 v^2 + K_6 u^3 + K_7 u^2 v + K_8 u v^2 + K_9 v^3
$$

of total order 3 in powers, in another basis. With $u^2 = \frac{1}{2}(1 + T_2)$ and
$u^3 = \frac{1}{4}(3T_1 + T_3)$ the coefficients are

$$
\begin{aligned}
c_{00} &= K_0 + \tfrac{1}{2}(K_3 + K_5), & c_{10} &= K_1 + \tfrac{3}{4}K_6 + \tfrac{1}{2}K_8, & c_{01} &= K_2 + \tfrac{3}{4}K_9 + \tfrac{1}{2}K_7, \\
c_{20} &= \tfrac{1}{2}K_3, & c_{11} &= K_4, & c_{02} &= \tfrac{1}{2}K_5, \\
c_{30} &= \tfrac{1}{4}K_6, & c_{21} &= \tfrac{1}{2}K_7, & c_{12} &= \tfrac{1}{2}K_8, & c_{03} &= \tfrac{1}{4}K_9 .
\end{aligned}
$$

Here the $K$ are those of the coordinates $u$ and $v$. With $x_{\min} = y_{\min} = -1$ and $x_{\max} = y_{\max} = 1$ these are $x$
and $y$ themselves, so the coefficients of a fit made elsewhere can be taken over as they are. For a new fit
take the ends of the axes: on a square of 100 × 100 points the condition number of
the normal matrix is then 12, against 75 for the powers there and far more for powers of a photon energy.

Beside one of them a `constant` node has nothing left to describe, and the fit reports both as not determined.

### Step / edge models

`Arctan step` is $A\left(\dfrac{1}{2} + \dfrac{1}{\pi}\arctan\left(\dfrac{x-c}{\sigma}\right)\right)$ — used as the absorption-edge background for
X-ray Absorption Spectroscopy (XAS) at a K edge.

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `arctan_step` | <!-- formula:arctan_step -->$A \cdot \left(\tfrac{1}{2} + \dfrac{1}{\pi}\arctan\!\left(\dfrac{x-c}{\sigma}\right)\right)$<!-- /formula --> (rising) | amplitude, center, sigma | `ARCTAN_STEP` |
| `tanh_step` | <!-- formula:tanh_step -->$A \cdot \left(\tfrac{1}{2} + \dfrac{1}{2}\tanh\!\left(\dfrac{x-c}{\sigma}\right)\right)$<!-- /formula --> (rising) | amplitude, center, sigma | `TANH_STEP` |
| `erfc_step` | <!-- formula:erfc_step -->$A \cdot \dfrac{1}{2}\,\mathrm{erfc}\!\left(\dfrac{x-c}{\sigma\sqrt{2}}\right)$<!-- /formula --> (**falling**) | amplitude, center, sigma | `ERFC_STEP` |
| `exp_gaussian_step` | <!-- formula:exp_gaussian_step -->$A\left[\Phi(v)-e^{\frac{a^2}{2}-a v}\,\Phi(v-a)\right],\quad v=\dfrac{x-c}{\sigma},\ a=\gamma\sigma$<!-- /formula --> (rising) — the integral of `exp_gaussian`, with the normal distribution function $\Phi$ | amplitude, center, sigma, gamma | `EXP_GAUSSIAN_STEP` |
| `exp_conv_exp_step` | <!-- formula:exp_conv_exp_step -->$A\left[1-\dfrac{\lambda_2 e^{-\lambda_1 (x-c)}-\lambda_1 e^{-\lambda_2 (x-c)}}{\lambda_2-\lambda_1}\right],\quad x \ge c$<!-- /formula -->, else 0 (rising) — the integral of `exp_conv_exp`, onset at $c$, with the same remark on negative rates | amplitude, center, lam1, lam2 | `EXP_CONV_EXP_STEP` |

### Decay / kinetics models

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `double_exponential` | <!-- formula:double_exponential -->$A_1\,e^{-\lambda_1 x} + A_2\,e^{-\lambda_2 x}$<!-- /formula --> — $\lambda_*$ are **rate constants** (1/$\tau$), not times | A1, lam1, A2, lam2 | `DOUBLE_EXPONENTIAL` |
| `irf_exp` | <!-- formula:irf_exp -->$\dfrac{A}{2}\,e^{\frac{\sigma^2}{2\tau^2}-\frac{x-c}{\tau}}\,\mathrm{erfc}\!\left(\dfrac{\sigma/\tau-(x-c)/\sigma}{\sqrt{2}}\right)$<!-- /formula --> — a decay that starts at $c$ with the height $A$, behind a Gaussian instrument response of width $\sigma$; with $\sigma = 0$ the bare decay, $A$ at $x = c$ and 0 before it. $\tau$ is a lifetime, not a rate | amplitude, center, sigma, tau | `IRF_EXP` |
| `kinetic_species` | $\sum_i A_i\,(n_i \otimes N_\sigma)(x - c)$ with $\dfrac{\mathrm{d}n}{\mathrm{d}t} = K n$ — species that turn into each other by first-order steps, behind a Gaussian instrument response | amplitude_\<i\>, k_\<i\>_\<j\>, k_\<i\>, population_\<i\>, center, sigma | `KINETIC_SPECIES` |
| `kinetic_ode` | $\sum_i A_i\,n_i(x - c)$ with $\dfrac{\mathrm{d}n}{\mathrm{d}t} = \sum_r (\nu^\mathrm{out}_r - \nu^\mathrm{in}_r)\,k_r \prod_{i \in r} n_i$ — species that react with each other in any order, solved numerically; needs a build with the cargo feature `ode` | amplitude_\<i\>, k_…, population_\<i\>, center, rtol, atol | `KINETIC_ODE` |
| `kww`[^kohlrausch-1854][^williams-watts-1970] | Kohlrausch–Williams–Watts stretched exponential <!-- formula:kww -->$A \cdot \exp\!\left(-\left(\dfrac{x}{\tau}\right)^{\!\beta}\right),\quad x\ge 0$<!-- /formula -->, else 0 | amplitude, tau, beta | `KWW` |

`kinetic_species` is a whole scheme in one node. The names of its rates state the scheme: `k_0_1` is the
step from species 0 to species 1 and `k_1` one out of the scheme, for example to a ground state that
does not absorb. `kinetic_species("s", amplitude_0=1.0, amplitude_1=0.4, k_0_1=2.0, k_1=0.1, center=0.0, sigma=0.05)`
is $A \to B \to$. The `population_<i>` are those at time zero, 1 for species 0 and 0 for the others unless you give
them, and fixed: together with free amplitudes they cannot be determined. The signal
is linear in every amplitude, so `solver="varpro"` solves for them. In $A \to B \to$ the two rates can be exchanged
without a change of the curve when the amplitudes follow, so the start decides which of them comes first.

A scheme gives a number only where its populations are a sum of real decays. Otherwise the evaluation and the start of a
fit raise a `SpecError` of the kind `kinetic_not_diagonalisable`, and a fit that comes there on
its way rejects the step and tries a shorter one. Where the best fit itself lies at such rates, it ends beside them,
usually with `success=False`:

- two species in a row with the same rate, or rates so close that fewer than about nine digits would be left. There
  the population goes as $t\,e^{-kt}$; `exp_conv_exp` covers this case for two steps. Species side by side may have equal rates.
- a loop, such as three species in a circle, whose populations oscillate. Two species that exchange are
  no problem.

**Time zero.** Without an instrument response the curves of `irf_exp`, `kinetic_species` and `kinetic_ode` are 0 before
`center` and have their full height, $\sum_i A_i\,n_i(0)$ for species, at it, so data may start at time zero. The
comparison is exact: a point that lies below `center` by rounding alone counts as before it. The jump has three
consequences:

- **Hold `center` where there is a jump.** A free one moves the jump over the data points. $\chi^2$ has a step at each of
  them, and most fits end on one with `success=False`, far from the best values. A `sigma` above 0 in
  `irf_exp` or `kinetic_species` removes the jump, and `center` can be free.
- **Start a free `sigma` above 0 and give it a minimum above 0, or hold it at 0.** On a data point at `center` the curve jumps
  from half to its full height when `sigma` reaches 0. A `sigma` that starts at exactly 0 stays there, and the fit can
  report success with a wrong lifetime. Where the true width is far below the step of the data, a fit can end with
  `success=False`.
- **A `broaden` operator does not remove it**, because it is a sum over the points. Hold `center` there too, on a point of the
  data; here a difference by rounding does not matter. The operator counts that point by half, the mean of both sides, and its error is of second order in
  the step where the points are equally spaced. With time zero between two points, or with steps that differ slightly, the
  error is of first order, up to half a step of the time axis.

`kinetic_ode` solves the rate equations numerically, for reactions of second and third order and for steps
that `kinetic_species` refuses. The names of the rate constants state the reactions, by what they take
and what they give:

| Reaction | Rate constant | Effect |
|---|---|---|
| $0 \to 1$, $1 \to$ | `k_0_1`, `k_1` | as in `kinetic_species` |
| $0 + 0 \to 1$ | `k_0_0_to_1` | $\dot n_0 = -2 k n_0^2$, $\dot n_1 = k n_0^2$ |
| $0 + 1 \to$ | `k_0_1_to` | $\dot n_0 = \dot n_1 = -k n_0 n_1$ |
| $1 + 1 \to 1 + 2$ | `k_1_1_to_1_2` | $\dot n_1 = -k n_1^2$, $\dot n_2 = k n_1^2$ |

Each side is in ascending order and holds at most three species. A name in another order is an unknown parameter.

- **It needs a build from source.** No wheel has the solver, which brings twelve further crates. Without it `describe`
  lists the problem and a fit raises a `SpecError` of the kind `feature_not_built`. The build is
  `maturin develop --release --features pyo3/extension-module,ode`.
- **One solve gives the whole curve, and one the whole Jacobian.** The derivatives over rates and populations come from the
  variational equations, not from differences. `jacobian="finite_difference"` is refused, because a difference
  of two solutions is their tolerance divided by the step. So is `varpro`, and `auto` takes `trf`.
- **`rtol` and `atol` are constants of the node.** The defaults are $10^{-10}$ and $10^{-13}$ of the largest starting
  population. Where the noise of the data is not much larger than the error of the curve, a fit stops with
  `no_improvement_possible` after many short steps; a smaller `rtol` avoids that. `result.ode_solves` states the
  solver and the tolerances of every such node, and a repeated fit gives the same result bit by bit.
- **An instrument response** is a `broaden` operator on the node, with `center` held on a point of the data (see *Time zero*
  above).
- **Equations without a solution** up to the last point, such as a population that grows to infinity, raise a
  `SpecError` of the kind `ode_not_solved` at the start of a fit. `describe` solves nothing and does not list
  them. A fit that comes there on its way rejects the step and tries a shorter one. The solver `global` looks for starts
  of its own, so it does not refuse such a start and can succeed far from it.

### Saturation / rational models (NIST StRD kernels)

Real native kernels with exact Jacobians. For the saturating exponential and power-law
saturation kernels, `amplitude` is the **asymptotic saturation level** (the plateau approached
as $x \to \infty$), not a peak-at-center value.

| Wire string | Formula | Parameters | Python `ModelType` | NIST |
|---|---|---|---|---|
| `saturating_exponential` | <!-- formula:saturating_exponential -->$A \cdot \left(1 - e^{-k\,x}\right)$<!-- /formula --> | amplitude, rate | `SATURATING_EXPONENTIAL` | BoxBOD[^box-hunter-1978] |
| `power_saturation` | <!-- formula:power_saturation -->$A \cdot \left(1 - \left(1 + \dfrac{k\,x}{2}\right)^{\!-2}\right)$<!-- /formula --> | amplitude, rate | `POWER_SATURATION` | Misra1b[^misra-1978] |
| `power_law_offset` | <!-- formula:power_law_offset -->$A \cdot (b + x)^{-1/s}$<!-- /formula --> — caller must keep `offset + x > 0` | amplitude, offset, shape | `POWER_LAW_OFFSET` | Bennett5[^bennett-1994] |
| `mgh09_rational` | Kowalik–Osborne <!-- formula:mgh09_rational -->$A \cdot \dfrac{x^2 + b_2\,x}{x^2 + b_3\,x + b_4}$<!-- /formula --> with $b_2=\text{num\_lin}$, $b_3=\text{den\_lin}$, $b_4=\text{den\_const}$ ($A=b_1$) | amplitude, num_lin, den_lin, den_const | `MGH09_RATIONAL` | MGH09[^kowalik-osborne-1978] |
| `rational_cubic` | <!-- formula:rational_cubic -->$\dfrac{a_0 + a_1 x + a_2 x^2 + a_3 x^3}{1 + b_1 x + b_2 x^2 + b_3 x^3}$<!-- /formula --> — cubic/cubic rational; subsumes `mgh09_rational`, and holding the cubic coefficients at zero gives the quadratic/quadratic form | a0, a1, a2, a3, b1, b2, b3 | `RATIONAL_CUBIC` | Kirby2, Hahn1, Thurber |
| `generalised_logistic`[^richards-1959] | <!-- formula:generalised_logistic -->$\dfrac{A}{\left(1 + e^{\,b - k x}\right)^{1/s}}$<!-- /formula --> with $b=\text{shift}$, $k=\text{rate}$, $s=\text{shape}$ (Richards curve; $s$ fixed at 1 gives the plain logistic) | amplitude, shift, rate, shape | `GENERALISED_LOGISTIC` | Rat43, Rat42[^ratkowsky-1983] |
| `exp_over_linear` | <!-- formula:exp_over_linear -->$\dfrac{e^{-k x}}{c + m\,x}$<!-- /formula --> with $k=\text{rate}$, $c=\text{lin\_const}$, $m=\text{lin\_slope}$ | rate, lin_const, lin_slope | `EXP_OVER_LINEAR` | Chwirut1, Chwirut2[^chwirut-1979] |

### Growth, logarithm and oscillation

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `hill` | <!-- formula:hill -->$\dfrac{A}{1+(x_{1/2}/x)^n}$<!-- /formula --> for $x>0$; for $x\le 0$ its limit at 0 | amplitude, x_half, n | `HILL` |
| `logarithmic` | <!-- formula:logarithmic -->$A \ln(x + x_{\mathrm{off}})$<!-- /formula --> — NaN for $x + x_{\mathrm{off}} \le 0$ | amplitude, x_off | `LOGARITHMIC` |
| `sinusoid` | <!-- formula:sinusoid -->$A \sin(\omega x + \varphi)$<!-- /formula --> | amplitude, omega, phase | `SINUSOID` |

For a base other than 0 add a `constant` to `hill`. The curve $a + b\log_{10} x$ is a `constant` plus a `logarithmic`
with amplitude $b / \ln 10$ and `x_off` 0.

`sinusoid` has several sets of parameters for one curve: $(A, \omega, \varphi)$,
$(-A, \omega, \varphi+\pi)$ and $(-A, -\omega, -\varphi)$. Bound amplitude and $\omega$ by 0 to compare
results. Amplitude and phase cannot be told apart for $\omega \to 0$. Subtract the mean of $x$ first,
and start $\omega$ closer to its value than $2\pi$ over the length of the data: there is a minimum
about every such step.

### Measured reference curve

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `reference` | $A \, R(x - \delta)$ with $\delta=\text{shift}$ and the curve $R$ of the node's `table` | amplitude, shift | `REFERENCE` |

$R$ is given by points and is the monotone cubic interpolant of Fritsch and Butland[^fritsch-butland-1984]
between them, the same one as `scipy.interpolate.PchipInterpolator`. It goes through every point and does not
overshoot between two of them. Its slope is continuous, so the shift can be fitted. A positive shift moves the curve
to high $x$.

A point whose position $x - \delta$ lies outside the table is an error, `OutOfTableError`, with the index of the first
such point; masked points count too. With `extrapolate=True` in the table the cubic of the first or last interval goes
on instead, which far outside means nothing. For a measured table it follows the noise of the last points: a fit of the shift can
then end far from the right one with `success=True`, so leave it off and limit the shift. During a fit a step that takes a point outside is rejected. A
shift can therefore only move as far as the table reaches beyond the data, and a fit that is stopped there reports
`success=False` with a message that starts with `out_of_table`. The table counts as exact: its own noise does not
enter the standard errors.

A graph with a `reference` is written with `schema_version` `"0.2"`.

### Optical / dispersion models

| Wire string | Formula | Parameters | Python `ModelType` |
|---|---|---|---|
| `tauc`[^tauc-1966] | Tauc band-gap edge <!-- formula:tauc -->$A \cdot (x - E_\mathrm{gap})^{\mathrm{exponent}},\quad x>E_\mathrm{gap}$<!-- /formula -->, else 0 (Heaviside cut keeps the fractional power real) | amplitude, e_gap, exponent | `TAUC` |
| `cauchy_dispersion` | Cauchy refractive-index dispersion $n(x) =$ <!-- formula:cauchy_dispersion -->$a + \dfrac{b}{x^2} + \dfrac{c}{x^4}$<!-- /formula --> for $x > 0$, else 0 | a, b, c | `CAUCHY_DISPERSION` |

### Shared parameters

A parameter that several nodes use is declared once, in `FitGraph.parameters`, and each node refers to it by name:

```python
from spectrafit_core import FitGraph, ModelNodeSpec, Parameter

graph = FitGraph(
    nodes=[
        ModelNodeSpec(
            id=node,
            model_type="gaussian",
            parameters={"amplitude": Parameter(value=1.0), "center": Parameter(value=center)},
            shared={"sigma": "width"},
        )
        for node, center in (("a", -1.0), ("b", 1.0))
    ],
    parameters={"width": Parameter(value=0.5, min=0.01)},
)
```

The fit has one value, one column of the Jacobian and one standard error for it, and the result holds it once:
`result.parameters["width"]`. `result.shared_parameters` lists its places, here `{"width": ["a.sigma", "b.sigma"]}`.
Every other parameter keeps its key `node_id.param`. The numbers are those of the same model with ties to the first node.

- The name is an identifier without a dot. A parameter is either shared or has a value in the node, not both, and a shared
  parameter that no node uses is refused.
- An expression (a tie or a quantity in `FitGraph.derived`) reaches a shared parameter through a node: `"a.sigma"`. To
  tie the shared parameter itself, set its `expr`; an `ExprEdge` to one of its places is refused.
- `solver="varpro"` takes a shared parameter that it does not solve for linearly, such as a centre, a width or a rate, and
  refuses a shared height; `auto` takes another solver for either.
- An error raised while a fit runs names a place (`a.sigma`), not the shared name. `eval` and `eval_components` name the
  shared parameter when its value is missing.

`graph.to_canonical_json()` writes a graph in one fixed form, whatever the order it was put together in, for comparing or
hashing. A fit keeps the order you gave, because the last digits of a sum depend on it.

### Operators: convolution and active backgrounds

An operator makes a curve from the curves of nodes. `FitGraph.operators` lists them, and their parameters are fitted
with all others.

```python
import numpy as np
from spectrafit_core import FitGraph, MeasurementData, ModelNodeSpec, Operator, Parameter, fit

line = ModelNodeSpec(
    id="line",
    model_type="lorentzian",
    parameters={
        "amplitude": Parameter(value=1.0),
        "center": Parameter(value=0.0),
        "sigma": Parameter(value=0.5, min=0.01),
    },
)
resolution = Operator(
    id="resolution",
    kind="broaden",
    inputs=["line"],
    kernel="gaussian",
    parameters={"sigma": Parameter(value=0.3, vary=False)},
)
loss = Operator(
    id="loss",
    kind="shirley",
    inputs=["resolution"],
    energy_axis="binding",
    parameters={"k": Parameter(value=0.05)},
)
graph = FitGraph(nodes=[line], operators=[resolution, loss])
```

| Operator | Curve | Parameters | In the model |
|---|---|---|---|
| `kind="broaden"` | $\sum_j w_j\, f(x - j\,\Delta x)$ with $\sum_j w_j = 1$; `kernel` is `gaussian`, `lorentzian`, `voigt` or `tabulated` | `sigma`, `gamma`, both, or none | in place of its inputs |
| `kind="shirley"` | $k \int f(x')\,dx'$ over all $x'$ of higher kinetic energy | `k` | added |
| `kind="tougaard"` | $\int \frac{b\,T}{(c + T^2)^2}\, f(x')\,dx'$ with the loss $T = \lvert x' - x \rvert$ | `b`, `c` | added |

- **Points.** Every dataset needs equally spaced points: a step that differs from the mean by more than
  $5 \cdot 10^{-4}$ of it raises an error of kind `non_uniform_grid`. Interpolate such data first.
    - Points close to an even grid are as good as even ones, and an evaluation takes about twice as long. Close means
      that every point lies within 1/256 of a step of the even grid through the first and the last point. An even axis
      stored as `float32` does so, also when it is shifted afterwards (`x - 285`), and so does one written with enough
      decimals; where the rounding is larger, the steps differ too much and the axis is refused. A value is then interpolated between two even grids, moved by the
      smallest and the largest offset. For lines with five points or more per full width, the error is below 1 % of the
      change that the offsets of the points themselves make.
    - All other steps within the limit are taken too, but each point then has a sum of its own, which takes much
      longer. The step of such an axis drifts, so that its middle is more than 1/256 of a step beside the
      even grid. `FitResult.operators` calls this `"pointwise"`.
- **Sampling.** The integrals are sums over the step of the data, so lines and kernels have to be resolved by it. For a
  Gaussian line and a Gaussian kernel of the same $\sigma$, the error relative to the height of the line is below $10^{-9}$ at
  1.5 steps, about $10^{-4}$ at one step and 10 % at half a step.
- **Masks.** A mask changes nothing at the other points: the sums run over masked points as over any others.
- **Ends.** A convolution evaluates its inputs beyond the ends of the data, so a model must be defined there. The
  table of a `reference` has to reach further than the data by the window and the shift; the error `OutOfTableError`
  names the first point that needs more. Give a shorter `window`, a longer table or one with `extrapolate=True`. A
  background counts what lies inside the data; what lies beyond belongs to a constant.
- **Window.** The kernel reaches as far as the data are long, or $8\sigma$ for a Gaussian whose `sigma` is fixed or has
  finite bounds, or as far as `window` says. A Lorentzian has long tails: what lies beyond the window is cut off, and the
  rest is scaled to area 1. A `window` shorter than the step is refused.
  Give the `sigma` of a resolution function a bound to make a fit faster.
- **Evaluating a fitted graph.** `evaluate`, `evaluate_components`, `FitGraph.eval` and `FitGraph.eval_components` take the
  step, the default window and the range of the integrals from the `x` they are given, not from the data of the fit. On a
  part of the range they give another curve, without an error: a background misses the lines outside that part. Evaluate
  at all points of the fitted dataset, masked ones included, and cut the result: `evaluate(graph, result.parameters, data)[part]`.
  A graph with a `dataset_index` also needs the number of the dataset, `dataset=0` for the first.
- **Backgrounds** depend on their inputs alone. List the lines, not a constant below them. The inputs can be other operators.
- **Limits.** Four limits bound what the operators of a graph may read and keep, and with it the memory of a fit.
    - A chain, each operator an input of the next, has at most 32 operators.
    - The model reads a curve in at most 1024 ways, counted through all operators. A thousand lines can have a kernel and a background
      each, but one line cannot be the input of 1024 backgrounds.
    - The values that the operators read in one evaluation are at most 32 times those that the graph has at its data points: at
      each point one for the curve of every node and operator and one for each of their parameters. If the
      steps are equal only within the tolerance, it is 16 times. Up to 262,144 values are always allowed. More than
      400 million on one dataset never are, with the values of the kernels of all datasets and their transforms. That is a last barrier, not a
      safe size: one Jacobian at this limit can need 5 to 40 GB. A batch and a multi-start fit run
      their large fits on fewer threads, so that the operators of the fits that run at once keep at most 268,435,456 values
      together, or one such fit runs alone. The results are the same.
    - Operators times datasets are at most 1,048,576 in one fit.

    A chain or ways beyond the limit raise a `ValidationError` when the `FitGraph` is built. Too many values, or too many
    operators on too many datasets, raise a `SpecError` of kind `invalid_operator` in the fit or the evaluation, because the count needs the data. For too many values, the message names the operator with which the
    limit is passed, which need not be the most expensive one, and what helps: a shorter `window` or kernel table, fewer nested
    operators, fewer inputs, or fewer operators or points. For operators times datasets, it names the first operator,
    and fewer datasets per fit help. A width that grows during a fit does not reach the limit, since the window stays the
    same. A graph within the limits can still take long, for example with points beside an equal grid.
- **Result.** `FitResult.components` holds the broadened curve of each node and the curve of each background, and they
  add up to `best_fit`. `FitResult.derived` (height, area, width) describes the line before the operators.
  `FitResult.operators` says how each operator was evaluated.
- **Solvers.** `varpro` refuses a graph with operators, and `auto` takes `trf`. `nnls` fits heights through operators
  whose parameters are all fixed. A node with a `dataset_index` cannot be an
  input, and `GlobalFitGraph` has no operators; use a `FitGraph` with several datasets.

### Parameter constraint surfaces

A parameter can be constrained (tied to another parameter's value or a formula) via **two equivalent surfaces**:

| Surface | Declaration | Note |
|---|---|---|
| `ExprEdge` | Add `ExprEdge(target_node=…, target_param=…, expression=…)` to `FitGraph.expr_edges` | Graph-level; best for multi-edge topologies built programmatically. |
| `Parameter.expr` | Set `expr="source_node.param"` on the target `Parameter` | Per-parameter; best for inline node construction. |

Both surfaces resolve through the **same** dependency-ordered, cycle-checked tied-plan evaluator. The constraint is applied on every solver iteration, so the converged result is numerically identical regardless of which surface is used. References must use fully-qualified `node_id.param` form (e.g. `"g1.sigma"`).

**What an expression may hold.** Numbers, references, parentheses, `+ - * /`, a sign, `sqrt(...)` and powers, written `^` or `**`: `"sqrt(g1.sigma^2 + 0.25)"`. A power binds more tightly than a sign in front of it (`-g1.sigma^2` is $-(\sigma^2)$) and its exponent is a number, not a parameter. There are no other functions. The derivative of every tie is exact. The same grammar serves [quantities of your own](../../explanation/parameter-model.md#quantities-you-ask-for) (`FitGraph.derived`), which are calculated once after the fit.

**One tie for each parameter.** If the same `node.param` is targeted by both a `Parameter.expr` and an `ExprEdge`, building the `FitGraph` raises a `ValidationError` (`two ties set ...`). Fix by removing one surface — pick either `ExprEdge` *or* `Parameter.expr` for each tie, never both.

**A tie needs a finite value.** A tie that divides by zero, that takes the square root or a fractional power of a negative number, or whose value is infinite or not a number, at the initial values of a fit or at the values given to `evaluate` and `evaluate_components` raises `SpecError` with kind `tie_evaluation_failed`, naming the tied parameter and the cause. During a fit, a step to such a point is rejected and the fit goes on. Zero and very small values are allowed, as far as the model can use them. The square root of zero has a value but no finite derivative: a fit that starts at such a point, or reaches it, ends with `success=False` and names the tie. Keep the operand positive with a bound or a small constant.

**`vary` is irrelevant when `expr` is set.** The engine excludes any parameter whose `Parameter.expr` is non-`None` from the free set regardless of the `vary` flag. By convention set `vary=False` to make the intent obvious, but the engine would honour the tie either way.

!!! warning "Global-solver stochasticity"

    Ties from either surface compile to the same tied-plan. The LM-family solvers (`lm`/`trf`/`geodesic`/`dogleg`/`newton-cg`/`irls`) apply it on every iteration. The `global` (differential-evolution) solver applies it to every candidate of the search, and again in the refinement of the best candidates and of your start values. Both surfaces reach the identical result on every solver. Note the `global` solver is a stochastic global optimiser and is not guaranteed to find the global optimum on hard multi-modal landscapes.

!!! note "Ties with VarPro"

    Variable projection (`solver="varpro"`) follows a tie in which a nonlinear parameter, such as a centre or a width,
    equals another one as it is: `Parameter.expr="a.sigma"`, the same as an `expr_edge`, or a shared parameter. Any other
    expression, and a tie of a parameter that it solves for linearly, is refused with an error that names the tied
    parameter; use `solver="lm"`, `"trf"` or `"geodesic"` there. `auto` never picks VarPro for a tied graph.

[^fritsch-butland-1984]: Fritsch, F. N. & Butland, J. (1984). "A Method for Constructing Local
    Monotone Piecewise Cubic Interpolants." *SIAM Journal on Scientific and Statistical
    Computing* 5(2), 300–304. https://doi.org/10.1137/0905021
[^fano-1961]: Fano, U. (1961). "Effects of Configuration Interaction on Intensities and
    Phase Shifts." *Physical Review* 124(6), 1866–1878.
    https://doi.org/10.1103/physrev.124.1866
[^breit-wigner-1936]: Breit, G. & Wigner, E. (1936). "Capture of Slow Neutrons." *Physical
    Review* 49(7), 519–531. https://doi.org/10.1103/physrev.49.519
[^doniach-sunjic-1970]: Doniach, S. & Šunjić, M. (1970). "Many-electron singularity in
    X-ray photoemission and X-ray line spectra from metals." *Journal of Physics C: Solid
    State Physics* 3(2), 285–291. https://doi.org/10.1088/0022-3719/3/2/010
[^kuchiev-sheinerman-1989]: Kuchiev, M. Yu. & Sheinerman, S. A. (1989). "Post-collision interaction
    in atomic processes." *Soviet Physics Uspekhi* 32(7), 569–587.
    https://doi.org/10.1070/PU1989v032n07ABEH002731
[^armen-1987]: Armen, G. B., Tulkki, J., Åberg, T. & Crasemann, B. (1987). "Quantum theory of
    post-collision interaction in inner-shell photoionization: Final-state interaction between two
    continuum electrons." *Physical Review A* 36(12), 5606–5614. https://doi.org/10.1103/PhysRevA.36.5606
[^grushka-1972]: Grushka, E. (1972). "Characterization of exponentially modified Gaussian
    peaks in chromatography." *Analytical Chemistry* 44(11), 1733–1738.
    https://doi.org/10.1021/ac60319a011
[^azzalini-1985]: Azzalini, A. (1985). "A class of distributions which includes the
    normal ones." *Scandinavian Journal of Statistics* 12, 171–178.
[^kohlrausch-1854]: Kohlrausch, R. (1854). "Theorie des elektrischen Rückstandes in der
    Leidener Flasche." *Annalen der Physik* 167(1), 56–82.
    https://doi.org/10.1002/andp.18541670103
[^williams-watts-1970]: Williams, G. & Watts, D. C. (1970). "Non-symmetrical dielectric
    relaxation behaviour arising from a simple empirical decay function." *Transactions
    of the Faraday Society* 66, 80. https://doi.org/10.1039/tf9706600080
[^pearson-1916]: Pearson, K. (1916). "Mathematical contributions to the theory of
    evolution. XIX. Second supplement to a memoir on skew variation." *Philosophical
    Transactions of the Royal Society A* 216, 429–457.
    https://doi.org/10.1098/rsta.1916.0009
[^hall-1977]: Hall, M. M., Veeraraghavan, V. G., Rubin, H. & Winchell, P. G. (1977). "The
    approximation of symmetric X-ray peaks by Pearson type VII distributions." *Journal
    of Applied Crystallography* 10(1), 66–68. https://doi.org/10.1107/s0021889877012849
[^student-1908]: Student (1908). "The Probable Error of a Mean." *Biometrika* 6(1), 1.
    https://doi.org/10.1093/biomet/6.1.1
[^richards-1959]: Richards, F. J. (1959). "A Flexible Growth Function for Empirical Use."
    *Journal of Experimental Botany* 10(2), 290–301. https://doi.org/10.1093/jxb/10.2.290
[^tauc-1966]: Tauc, J., Grigorovici, R. & Vancu, A. (1966). "Optical Properties and
    Electronic Structure of Amorphous Germanium." *physica status solidi (b)* 15(2),
    627–637. https://doi.org/10.1002/pssb.19660150224
[^wertheim-1974]: Wertheim, G. K., Butler, M. A., West, K. W. & Buchanan, D. N. E. (1974).
    "Determination of the Gaussian and Lorentzian content of experimental line shapes."
    *Review of Scientific Instruments* 45(11), 1369–1371. https://doi.org/10.1063/1.1686503
[^ida-2000]: Ida, T., Ando, M. & Toraya, H. (2000). "Extended pseudo-Voigt function for
    approximating the Voigt profile." *Journal of Applied Crystallography* 33(6),
    1311–1316. https://doi.org/10.1107/s0021889800010219
[^johnson-faddeeva]: Johnson, S. G. (2012). *Faddeeva Package* (MIT licence).
    http://ab-initio.mit.edu/Faddeeva — combines the continued fraction of Gautschi
    (1970) and Poppe & Wijers (1990) for large $|z|$ with Algorithm 916 of
    Zaghloul, M. R. & Ali, A. N. (2011), *ACM Trans. Math. Softw.* 38(2), 15
    (https://doi.org/10.1145/2049673.2049679). Cited here for the numerical method
    `true_voigt` implements (the Faddeeva-function evaluation) and for the `erfcx` of `exp_gaussian`, not as the Voigt
    profile's own origin.
[^box-hunter-1978]: Box, G. P., Hunter, W. G. & Hunter, J. S. (1978). *Statistics for
    Experimenters.* New York, NY: Wiley, pp. 483–487.
[^misra-1978]: Misra, D., NIST (1978). *Dental Research Monomolecular Adsorption Study.*
[^bennett-1994]: Bennett, L., Swartzendruber, L. & Brown, H., NIST (1994).
    *Superconductivity Magnetization Modeling.*
[^ratkowsky-1983]: Ratkowsky, D. A. (1983). *Nonlinear Regression Modeling.* New York,
    NY: Marcel Dekker.
[^chwirut-1979]: Chwirut, D., NIST (1979). *Ultrasonic Reference Block Study.*
[^kowalik-osborne-1978]: Kowalik, J. S. & Osborne, M. R. (1978). *Methods for
    Unconstrained Optimization Problems.* New York, NY: Elsevier North-Holland.
