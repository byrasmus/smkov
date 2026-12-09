# Mathematical Method and Numerical Scheme

`smkov` solves forward semi-Markov multi-state equations and evaluates
expected state- and transition-dependent flows (such as payments, healthcare
costs, QALYs, maintenance expenses, or rewards) simultaneously over large
heterogeneous populations. This document states how transition intensities can
be estimated from data, the continuous-time model, the second-order
discretization, the exact algorithmic specializations in the engine, and the
prior art behind the method.

## 1. Estimating transition intensities

The projection takes the intensities $\mu_{ij}(t, d; x)$ as given. They can come
from rate tables, functions or any fitted model. This section describes the
generalized linear models fitted by the shared engine
([`smkov/glm.h`](../core/include/smkov/glm.h), `sm_glm()` in R); see the
[worked R example](../frontends/r/vignettes/from-data.Rmd).

### Events and exposure

For one transition $i \to j$, split the observed time in state $i$ into intervals
over which $t$, $d$ and $x$ can be taken as constant. Interval $r$ has the
exposure $E_r$ (time at risk in state $i$) and $N_r$ observed transitions to
$j$. A competing exit or the end of observation ends the exposure without an
event. With a constant intensity $\mu_r$ on each interval, the likelihood
factorizes over transitions, and as a function of $\mu_r$ the factor of interval
$r$ is that of a Poisson count with mean $E_r \mu_r$:

```math
N_r \sim \mathrm{Poisson}(E_r \mu_r), \qquad
\log (E_r \mu_r) = z_r^\top \beta + \log E_r .
```

Each transition is therefore a Poisson regression with a log link and the offset
$\log E_r$. The design row $z_r$ can hold functions of calendar time, age,
duration and covariates, so a semi-Markov intensity is one in which duration
enters the design. The fitted intensity is the prediction at unit exposure,
with $z(t, d, x)$ the design row at that point:

```math
\mu_{ij}(t, d; x) = \exp \bigl( z(t, d, x)^\top \beta \bigr).
```

### Model and objective

In general a response $y_r$ with prior weight $w_r$ has mean $\mu_r$, linear
predictor $g(\mu_r) = \eta_r = z_r^\top \beta + o_r$ with offset $o_r$, and
variance $\phi V(\mu_r) / w_r$. The families are Gaussian, binomial, Poisson,
Gamma, inverse Gaussian, Tweedie, negative binomial and the quasi-likelihood
families. With deviance $D(\beta)$, the engine minimizes

```math
\tfrac{1}{2} D(\beta) + \sum_k \lambda_k
  \Bigl( \tfrac{1 - \alpha}{2} \beta_k^2 + \alpha \lvert \beta_k \rvert \Bigr),
\qquad \lambda_k = \omega \lambda v_k ,
```

where $\lambda \ge 0$ is the penalty strength, $\alpha \in [0, 1]$ mixes ridge
and lasso, $v_k$ is the penalty factor of coefficient $k$ (by default 0 for the
intercept and 1 otherwise), and $\omega$ is the total prior weight (or 1, if the
penalty is not scaled by it). Without a penalty ($\lambda = 0$) this is maximum
likelihood.

### Iteratively reweighted least squares

At the current $\beta$ each row has a working weight and a score term,

```math
W_r = w_r \frac{(\mathrm{d}\mu_r / \mathrm{d}\eta_r)^2}{V(\mu_r)}, \qquad
u_r = w_r \frac{\mathrm{d}\mu_r / \mathrm{d}\eta_r}{V(\mu_r)} (y_r - \mu_r),
```

and without an L1 penalty the step $\delta$ solves

```math
(\mathbf{Z}^\top W \mathbf{Z} + R) \, \delta = \mathbf{Z}^\top u - R \beta,
```

where $\mathbf{Z}$ holds the design rows, $W = \mathrm{diag}(W_r)$ and $R$ is the
diagonal matrix of the ridge penalties $\lambda_k (1 - \alpha)$. The matrix
$\mathbf{Z}^\top W \mathbf{Z}$ is accumulated from the numeric, categorical and
interaction blocks of the design, so the dense design matrix is never formed.

- A Cholesky factorization with pivoting detects rank deficiency; redundant
  columns are reported as aliased. When the normal equations lose too many
  digits, an unpenalized or ridge fit of up to 2048 columns switches to a
  streaming Householder QR factorization of $W^{1/2} \mathbf{Z}$.
- A step that raises the objective is halved, with diagonal
  (Levenberg–Marquardt) damping as a further fallback.
- With an L1 penalty, each step minimizes the local quadratic model by
  coordinate descent (proximal Newton).
- Convergence requires a small relative change of the objective, below the
  `epsilon` control, together with a small step and score. An unpenalized
  Gaussian model with identity link is solved in one step.
- The dispersion $\phi$ is 1 for the binomial, Poisson and negative binomial
  families and otherwise estimated from the residuals. The covariance of $\beta$
  is $\phi$ times the inverse of $\mathbf{Z}^\top W \mathbf{Z} + R$ at the final
  $\beta$, over the columns that are not aliased.
- An unknown negative binomial shape $\theta$ is estimated by alternating the fit
  at a fixed $\theta$ with Newton iterations on the profile likelihood of
  $\theta$, starting from a Poisson fit.

### Exact row compression

Rows with the same covariates and offset enter the score and the information only
through their total weight and weighted mean response, so they can be replaced by
one row. For a Poisson or quasi-Poisson model with log link the offsets need not
agree: rows with the same covariates combine into one row with response
$\sum_r w_r y_r$ and offset $\log \sum_r w_r e^{o_r}$. Compression changes the
cost, not the estimate. It is applied when enough rows repeat, and not when a
negative binomial $\theta$ is estimated.

## 2. Continuous-time semi-Markov model

Consider a finite state space $\lbrace 1, \dots, S \rbrace$ with directed
transitions $i \to j$ between distinct states. Each transition has a
non-negative intensity (hazard rate) $\mu_{ij}(t, d; x)$ that may depend on the
following inputs.

- Projection time $t$ between 0 and the horizon $H$.
- Elapsed duration $d \ge 0$ since entering state $i$.
- Individual covariates and parameters $x$.

The total exit intensity $\mu_{i\cdot}(t, d; x)$ sums $\mu_{ij}(t, d; x)$ over
all destinations $j \ne i$.

An intensity is an instantaneous event rate per unit time. Section 1 describes
how to estimate it from observed transitions and exposure.

The process starts in a discrete state with known starting duration $d_0 \ge 0$.
The occupancy distribution in state $i$ at time $t$ consists of two parts.

### Initial point mass

The mass $m_i(t)$ remains in the starting state until its first transition.
It is located at exact duration $d = d_0 + t$.

```math
\frac{\mathrm{d} m_i}{\mathrm{d} t}(t) = -\mu_{i\cdot}(t, d_0 + t; x)\, m_i(t).
```

### Continuous duration density

The density $p_i(t, d)$ describes mass that entered state $i$ at time $s$, with
$0 \lt s \le t$. For $d \gt 0$, it is transported along characteristics on which
projection time and elapsed duration advance at the same rate.

```math
\frac{\partial p_i}{\partial t} + \frac{\partial p_i}{\partial d}
  = -\mu_{i\cdot}(t, d; x)\, p_i(t, d).
```

All incoming transitions contribute to the boundary inflow at $d = 0$.

```math
\begin{aligned}
p_j(t, 0) &= \sum_{i \ne j} \biggl[ m_i(t)\, \mu_{ij}(t, d_0 + t; x) \\
  &\qquad + \int_0^t p_i(t, d)\, \mu_{ij}(t, d; x)\, \mathrm{d}d \biggr].
\end{aligned}
```

### Total occupancy

An initial mixture applies the same equations to each starting state. When
normalisation is requested, masses are divided by their total for each
individual. If the total exceeds double range, each mass is first divided
by the largest mass before summing. A row with all masses zero stays zero.

The occupancy probability combines the initial mass with the continuous density.

```math
\mathbb{P}(Z_t = i \mid x) = m_i(t) + \int_0^t p_i(t, d)\, \mathrm{d}d.
```

Tracking $m_i(t)$ explicitly preserves exact starting durations $d_0$.

### Factors locked in at a transition

A payment after a transition can be scaled by a factor $\rho(\tau)$ that is
fixed at the time $\tau$ of that transition, such as the reduction of the
benefits when a life insurance policy is made paid-up. The expected payments
then need the $\rho$-modified probability (Buchardt, Møller & Schmidt, 2015),

```math
p^{\rho}_j(t) = \mathbb{E} \bigl[ \mathbf{1}_{\lbrace Z_t = j \rbrace} \rho(\tau) \bigr],
```

where $j$ is a state reached after the conversion and $\tau$ is the time of the
latest conversion. This needs no separate
scheme. Copy the states reached by the transition, and split its intensity
$\mu$ into $\rho \mu$ to the first copy and $(1 - \rho) \mu$ to the second, with
$0 \le \rho \le 1$. The first copy has occupancy $p^{\rho}_j$, and the two copies
add up to the occupancy without the split. This follows from the forward
equations being linear. The copies must have identical outgoing rates. If
both copies return to the same original state, a later conversion applies
the factor for that new conversion. See the
[worked example](../frontends/r/vignettes/policyholder-behaviour.Rmd).

## 3. Second-order midpoint discretization

Divide the horizon $H$ into $N = H / h$ uniform steps of length $h$, the
reciprocal of `steps_per_unit`. Step $n$ starts at $nh$ and ends at $(n + 1) h$,
with midpoint $(n + \tfrac{1}{2}) h$. Duration cell $k$ covers the interval
$[kh, (k + 1) h)$, with midpoint $(k + \tfrac{1}{2}) h$. The mass in state $i$
and duration cell $k$ at the start of step $n$ is $q_{ik}^{(n)}$.

### Survival and exit transfer along characteristics

For each active cell $k$, evaluate the total exit intensity at the time and
duration midpoints. For an initial point mass, use duration $d_0$ plus the time
midpoint. Multiplying the intensity by $h$ gives the step hazard integral
$\Lambda$. Surviving mass shifts from cell $k$ to cell $k + 1$.

```math
q_{i, k+1}^{(n+1)} = q_{ik}^{(n)} \exp(-\Lambda).
```

Total mass leaving state $i$ from cell $k$ during the step is
$q_{ik}^{(n)} (1 - e^{-\Lambda})$, split across exits $i \to j$ in proportion to
$\mu_{ij} / \mu_{i\cdot}$. With

```math
\varphi(\Lambda) = \frac{1 - e^{-\Lambda}}{\Lambda},
```

the transfer to exit $j$ is $q_{ik}^{(n)} h \mu_{ij} \varphi(\Lambda)$. The
implementation evaluates $\varphi$ with a smooth polynomial expansion near
$\Lambda = 0$ to avoid catastrophic cancellation.

### Inflow into the first duration cell

Mass entering state $j$ during step $n$ arrives on average at the step midpoint
and experiences half a step of exit hazard in state $j$ before the next step.
This gives second-order accuracy for multi-jump chains within a step. The
survivors are shared equally between cells 0 and 1, so that in a probability
recorded at a grid time, cell $k$ stands for duration $kh$.

### Order of accuracy

For smooth intensities and payments, the global discretization error is $O(h^2)$.
Convergence verification against closed-form integrals is included in
[`frontends/r/vignettes/validation.Rmd`](../frontends/r/vignettes/validation.Rmd).

## 4. Cashflows and valuation views in one pass

All expected payments are accumulated during the same forward sweep, so
requesting probabilities and multiple valuation bases never re-solves the
state equations. Four payment primitives are supported:

- **State payment rates** $b_i(t, d; x)$ are integrated against midpoint survival
  weights $q_{ik}^{(n)} h \exp(-\Lambda/2)$, with the analogous calculation for
  initial point masses and fresh inflow (evaluated at midpoint duration
  $d = h/2$, whereas chained transitions out of fresh inflow within the same step
  are evaluated at $d = 0$).
- **Transition lump sums** $b_{ij}(t, d; x)$ are multiplied by the step transfer
  mass along $i \to j$.
- **Scheduled events** use the pre-step state distribution at the grid step
  matching the specified calendar time.
- **Duration events** are evaluated when continuous density or an initial
  point mass crosses the specified elapsed duration.

Each **view** applies a time-dependent weight or discount factor $w(t)$ (for
example $e^{-rt}$ or a yield curve), optionally groups components, and records
either a periodic cashflow stream or a single cumulative present value.

## 5. Exact specializations and optional approximations

Without changing the numerical contract (IEEE-754 float64 parity up to FMA
rounding, and $O(\varepsilon_{\text{mach}} \log N)$ / $\le 10^{-13} \max|\text{ref}|$
for the FFT Volterra solver), the engine automatically applies structural
optimizations:

- **Reachability and cashflow pruning:** Unreachable states and intensities
  that cannot influence any requested output are removed before solving.
- **Markov and absorbing collapse:** States whose exit hazards and payments do
  not depend on duration $d$ (and whose duration density is not requested) are
  tracked as a single scalar mass instead of a duration array.
- **Active duration support:** Each state tracks its live non-zero duration
  range and skips empty cells.
- **Axis splitting and IR compilation:** Expressions are decomposed by the axes
  they actually depend on (`t`, `d`, covariates) so duration-free terms are
  tabulated once before the solve.
- **Runtime-fused C++ kernels:** Model topology and factor layouts are unfolded
  at compile time into a cached per-structure kernel with SIMD row loops.
- **Specialized exact solvers:**
  - *Time-homogeneous semi-Markov models:* solved in $O(N \log^2 N)$ via a
    divide-and-conquer radix-2 FFT Volterra solver.
  - *Pure point-mass / competing-risk models:* solved with a parallel-in-time
    SIMD prefix scan when portfolio size alone does not saturate CPU cores.
  - *Acyclic duration models:* swept in registers across 4 cohorts per SIMD
    lane to eliminate density-array traffic.
- **Exact pre-solve portfolio aggregation:** Because the forward equations are
  linear in the initial distribution, `aggregate = TRUE` collapses individuals
  with identical active covariates and starting durations into weighted
  super-individuals and returns exact portfolio totals.

When a user explicitly supplies **`duration_limits()`**, the solver applies
controlled approximations: clamping intensities or payments above a duration
cutoff $L$, or merging duration density older than $P$ into a single tail cell.
Tail merging reduces work from $O(N^2)$ to $O(N P / h)$. See
[`frontends/r/vignettes/long-horizons.Rmd`](../frontends/r/vignettes/long-horizons.Rmd).

## 6. References and prior art

The continuous-time semi-Markov framework and multi-state reward/cashflow
equations draw on established biostatistics, reliability, and actuarial
literature, as does the estimation of intensities:

- McCullagh, P., & Nelder, J. A. (1989). *Generalized Linear Models* (2nd
  ed.). Chapman & Hall.
- Holford, T. R. (1980). *The analysis of rates and of survivorship using
  log-linear models.* Biometrics, 36(2), 299–305.
- Laird, N., & Olivier, D. (1981). *Covariance analysis of censored survival
  data using log-linear analysis techniques.* Journal of the American
  Statistical Association, 76(374), 231–240.
- Friedman, J., Hastie, T., & Tibshirani, R. (2010). *Regularization paths for
  generalized linear models via coordinate descent.* Journal of Statistical
  Software, 33(1), 1–22.
- Hoem, J. M. (1972). *Inhomogeneous semi-Markov processes, select actuarial
  tables, and duration-dependence in demography.* In Population Dynamics,
  Academic Press.
- Andersen, P. K., Borgan, Ø., Gill, R. D., & Keiding, N. (1993).
  *Statistical Models Based on Counting Processes.* Springer.
- Norberg, R. (1995). *Differential equations for moments of present values in
  life insurance.* Insurance: Mathematics and Economics, 17(2), 171–180.
- Buchardt, K., Møller, T., & Schmidt, K. B. (2015). *Cash flows and
  policyholder behaviour in the semi-Markov life insurance setup.* Scandinavian
  Actuarial Journal, 2015(8), 660–688.

Several user-facing modeling concepts in `smkov` — declarative state spaces,
function-signature dependency inference, shared derived fields, exact initial
point masses, and fused probability/cashflow views — were
inspired by [JACT](https://github.com/stojl/jact), as was the approach to the
semi-Markov forward equations. The native GLM fitter and the path from an R
fit to projected rates are smkov designs. They use the shared C++17 engine,
with CPU SIMD and optional OpenCL float64. The IR compiler, specialized
solvers, and C ABI are also independent implementations.
