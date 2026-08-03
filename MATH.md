<!-- Copyright 2026 Regit.io — Nicolas Koenig -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Mathematical specification

This document is the mathematical contract for regit-svi 2.0. It derives the
formulas used by the library, states their domains, and separates theorem-level
claims from finite-precision diagnostics. API examples belong in
[README.md](README.md); this file explains what those APIs mean.

The labels below are deliberate:

- **Necessary and sufficient**: passing and failing have the theorem's stated
  global meaning, provided its hypotheses hold.
- **Necessary**: failure proves a violation; passing does not prove freedom.
- **Sufficient**: passing proves freedom on the stated support; failure is
  inconclusive.
- **Numerical search**: a reproducible floating-point search with recorded
  domains and uncertainty, not a formal proof.
- **Bounded scan**: sampled evidence on one finite interval only.

## Contents

1. [Market coordinates and units](#1-market-coordinates-and-units)
2. [Raw SVI geometry](#2-raw-svi-geometry)
3. [Black prices, the density factor, and tails](#3-black-prices-the-density-factor-and-tails)
4. [Martini–Mingone characterization](#4-martinimingone-characterization)
5. [Jump-Wings coordinates](#5-jump-wings-coordinates)
6. [SSVI and its Raw slice](#6-ssvi-and-its-raw-slice)
7. [Supported smoothing families](#7-supported-smoothing-families)
8. [Calendar order and surface interpolation](#8-calendar-order-and-surface-interpolation)
9. [Quasi-explicit Raw calibration](#9-quasi-explicit-raw-calibration)
10. [Direct least-squares refinement](#10-direct-least-squares-refinement)
11. [Constrained SSVI calibration](#11-constrained-ssvi-calibration)
12. [Numerical algorithms and evidence](#12-numerical-algorithms-and-evidence)
13. [Density integration and moments](#13-density-integration-and-moments)
14. [Binary64 limitations and the oracle](#14-binary64-limitations-and-the-oracle)
15. [Traceability matrix](#15-traceability-matrix)

## 1. Market coordinates and units

Let K be a strictly positive strike, F a strictly positive forward, t a
strictly positive year fraction, and sigma_B the Black implied volatility.
The library works in forward log-moneyness and total implied variance:

    k = log(K/F) = log(K) - log(F),
    w(k,t) = sigma_B(k,t)^2 t.

Computing k as a difference of logarithms avoids constructing K/F, which may
overflow even when the logarithmic result is finite. These coordinates remove
discounting and the forward scale from the smile formula. Variance is
dimensionless; t has units of years and sigma_B has units year^(-1/2).

The public newtypes encode the following domains:

| Quantity | Mathematical domain | Library invariant |
| --- | --- | --- |
| Log-moneyness k | k in R | finite |
| Maturity t | t > 0 | finite and strictly positive |
| Total variance w | w >= 0 | finite and non-negative |

The plain-f64 convention helpers implement the displayed formulas without
validation. Their preconditions are finite inputs, K>0, F>0, and t>=0 where
applicable; invalid inputs follow ordinary IEEE-754 propagation. Use the
validated newtypes and fallible model workflows when a typed domain failure is
required.

At a zero total-variance point, implied volatility is defined algebraically,
but formulas containing 1/w or 1/sqrt(w) are singular. The density API
therefore requires strictly positive pointwise variance.

## 2. Raw SVI geometry

### 2.1 Definition and constructor domain

Raw SVI is

    w(k) = a + b [rho (k-m) + sqrt((k-m)^2 + sigma^2)].

Set

    u = k-m,
    r = sqrt(u^2 + sigma^2).

The validated domain is

    a,m in R,    b >= 0,    |rho| < 1,    sigma > 0,
    a + b sigma sqrt(1-rho^2) >= 0,

with every input finite. The last inequality is not merely a convenient local
check: it is exactly the condition that w(k) be non-negative for every real k.
The constructor also requires the derived w_min and ATM value w(0) to be finite
binary64 values.

Value and derivative paths evaluate r with hypot(u,sigma), avoiding an
unnecessary overflow in u^2+sigma^2. To avoid losing the small radial
correction when rho u and r nearly cancel in a wing, the value path uses

    rho u+r =
      (1+rho)u + sigma^2/(r+u),     u>=0,
      (rho-1)u + sigma^2/(r-u),     u<0.

The first derivative uses the corresponding rationalized unit-slope identity,
and the second derivative evaluates

    w'' = b (sigma/r)^2/r

rather than forming sigma^2 or r^3 separately. These rewrites extend the
representable extreme-wing domain; public fallible consumers still reject
non-finite derived results.

RawSvi::total_variance, w_prime, and w_double_prime are infallible formula
kernels. Their k precondition is finite; they do not turn an invalid coordinate
into ParamError and may return an IEEE-754 non-finite value outside the
precondition. RawSvi::implied_vol and higher-level fallible consumers validate
their coordinates and derived result.

### 2.2 First and second derivatives

Since dr/dk = u/r,

    w'(k) = b (rho + u/r).

Differentiate u/r:

    d(u/r)/dk
      = (r - u dr/dk)/r^2
      = (r^2-u^2)/r^3
      = sigma^2/r^3.

Therefore

    w''(k) = b sigma^2/r^3 >= 0.

For b>0 the curve is strictly convex. For b=0 it is the constant w(k)=a;
rho, m, and sigma no longer affect the curve.

### 2.3 Minimum

For b>0, the stationary point solves

    rho + u/r = 0,
    u^2 = rho^2(u^2+sigma^2).

The sign in the first equation selects

    u_min = -rho sigma/sqrt(1-rho^2),
    k_min = m - rho sigma/sqrt(1-rho^2).

At that point

    r_min = sigma/sqrt(1-rho^2),

and hence

    rho u_min + r_min = sigma sqrt(1-rho^2),
    w_min = a + b sigma sqrt(1-rho^2).

Thus w_min>=0 is necessary and sufficient for non-negative total variance.
For b=0 every k minimizes the constant curve; the accessor's displayed
k_min is only the stationary formula's canonical value.

### 2.4 ATM value and wing asymptotics

At forward money, k=0:

    w_0 = w(0) = a + b[-rho m + sqrt(m^2+sigma^2)].

Using

    sqrt((k-m)^2+sigma^2)
      = |k-m| + sigma^2/(2|k-m|) + O(|k|^-3),

gives the right wing

    w(k)
      = b(1+rho) k + [a-b(1+rho)m] + O(k^-1),
      k -> +infinity,

and the left wing

    w(k)
      = b(1-rho)|k| + [a+b(1-rho)m] + O(|k|^-1),
      k -> -infinity.

Define the non-negative asymptotic slopes

    s_R = b(1+rho),
    s_L = b(1-rho).

They drive both the Jump-Wings coordinates and the tail tests below.

### 2.5 Degenerate variance cases

Two cases must not be folded into the regular positive-slice theorem:

1. If b=0 and a>0, w is a positive constant and the density factor is
   analytically non-negative. The library labels this case analytic
   necessary-and-sufficient.
2. If b=0 and a=0, the Black/density formulas are singular. The assessment is
   indeterminate rather than a positive arbitrage-free conclusion.
3. If b>0 and w_min=0, the zero is isolated. Martini–Mingone's isolated-zero
   result makes it a butterfly violation; k_min is returned as the witness.

## 3. Black prices, the density factor, and tails

### 3.1 Normalized Black call

With the forward normalized to one and K/F=exp(k), the undiscounted normalized
Black call is

    C(k) = N(d_+) - exp(k) N(d_-),

where

    d_+(k) = -k/sqrt(w(k)) + sqrt(w(k))/2,
    d_-(k) = -k/sqrt(w(k)) - sqrt(w(k))/2,
    d_+ - d_- = sqrt(w).

Static butterfly freedom requires convexity of the call as a function of
strike, together with the relevant call boundary conditions.

### 3.2 Derivation of the density factor

Differentiate the Black call twice with respect to strike, allowing w to vary
with k. After collecting the strictly positive Gaussian prefactor, the sign is
controlled by

    g(k)
      = [1 - k w'/(2w)]^2
        - (w'/2)^2 (1/w + 1/4)
        + w''/2.

Equivalently, expand the square:

    g
      = 1 - k w'/w
        + k^2(w')^2/(4w^2)
        - (w')^2/(4w)
        - (w')^2/16
        + w''/2.

The public no-arbitrage function evaluates the factored form from the exact
Raw w, w', and w''. The function g is dimensionless and is not itself a
probability density.

### 3.3 Log-strike and strike density

Let q_k be the density with respect to log-strike k. The implemented function
named risk_neutral_density returns

    q_k(k)
      = g(k) exp[-d_-(k)^2/2] / sqrt(2 pi w(k)).

Because K=F exp(k) and dK/dk=K, the density with respect to strike is

    p_K(K) = q_k(log(K/F))/K.

Thus on a regular positive slice the pointwise signs of q_k, p_K, and g agree.
The distinction matters for normalization and moments:

    integral_0^infinity p_K(K) dK
      = integral_-infinity^infinity q_k(k) dk,

    E[K/F]
      = integral_-infinity^infinity exp(k) q_k(k) dk

when the relevant mass and moment exist.

### 3.4 Wing conditions and boundary strictness

Lee's moment asymptotics yield the Raw wing bounds

    s_R = b(1+rho) < 2,
    s_L = b(1-rho) <= 2.

The right inequality is strict: at s_R=2 the normalized call does not tend to
zero as K tends to infinity. On the left, s_L<=2 is the density-factor bound.
The stronger strict condition

    s_L < 2

excludes an atom at K=0 and gives unit continuous positive-strike mass under
the remaining regularity hypotheses. A clean density-factor test with
s_L=2 must therefore not be advertised as a unit-mass conclusion.

The public wing_bound_ok check implements strict right and non-strict left
bounds. assess_raw handles equality and tolerance explicitly:

- exact s_R=2 is a violation;
- values beyond the tolerance band are violations;
- values inside the uncertainty band are indeterminate;
- exact s_L=2 selects the theorem's equality branch.

## 4. Martini–Mingone characterization

This section records the reduction behind assess_raw. The theorem is analytic;
the library's maximization step is floating-point numerical evidence and is
classified accordingly.

### 4.1 Dimensionless normalization

For b>0 and w_min>0 define

    ell = (k-m)/sigma,
    alpha = a/sigma,
    mu = m/sigma,
    N(ell) = alpha + b[rho ell + sqrt(ell^2+1)].

Then

    k = sigma(ell+mu),
    w(k) = sigma N(ell),
    w'(k) = N'(ell),
    w''(k) = N''(ell)/sigma,

with

    N' = b[rho + ell/sqrt(ell^2+1)],
    N'' = b/(ell^2+1)^(3/2).

The stationary location of N is

    ell_* = -rho/sqrt(1-rho^2).

The implementation rejects non-finite or subnormal alpha, mu, b, or rho as an
indeterminate numerical domain rather than silently continuing.

### 4.2 Split into G1 and G2

Substitute k=sigma(ell+mu), w=sigma N, w'=N', and
w''=N''/sigma into g:

    1 - k w'/(2w)
      = 1 - N'(ell+mu)/(2N).

The two square-related factors are

    A_+ = 1 - N'[(ell+mu)/(2N) + 1/4],
    A_- = 1 - N'[(ell+mu)/(2N) - 1/4].

Their product is

    G1(ell) = A_+ A_-.

The remaining curvature term is

    G2(ell) = N'' - (N')^2/(2N).

Direct expansion verifies

    g(sigma(ell+mu))
      = G1(ell) + G2(ell)/(2 sigma).

This identity isolates sigma from the shape parameters alpha, b, rho, and mu.

### 4.3 Fukasawa interval

The Fukasawa conditions make G1 positive. The boundary functions used by the
implementation are

    h_+(ell) = (N')^2(1-N'/2) - 2NN'',
    h_-(ell) = (N')^2(1+N'/2) - 2NN''.

Starting just outside ell_*, the code doubles the search distance until it
brackets:

- the left root of h_- when the left slope is not the equality branch;
- the right root of h_+ when the right slope is not the equality branch.

Each bracket is reduced by sign-preserving bisection. At the roots, the
admissible mu endpoints are evaluated as

    mu_lower
      = 2N(ell_L)[1/N'(ell_L)+1/4] - ell_L,

    mu_upper
      = 2N(ell_R)[1/N'(ell_R)-1/4] - ell_R.

For a wing equality branch the corresponding limiting formula is used:

    mu_lower = -alpha/2     when s_L=2,
    mu_upper =  alpha/2     when s_R=2.

The four theoretical combinations are conventionally B1 through B4:

| Branch | s_L=2 | s_R=2 | Roots used |
| --- | ---: | ---: | --- |
| B1 | no | no | left h_- and right h_+ |
| B2 | yes | no | right h_+ |
| B3 | no | yes | left h_- |
| B4 | yes | yes | limiting endpoints only |

The strict call boundary rejects exact s_R=2 before a regular successful
assessment, so right-equality branches remain documented for formula
traceability but cannot produce a no-violation result through assess_raw.

The necessary Fukasawa condition is

    mu_lower < mu < mu_upper.

An invalid interval or a mu outside it beyond the scaled tolerance is a
violation. A value within the tolerance band is indeterminate.

### 4.4 Roots of G2

For a regular admissible normalized slice, G2 is positive near the center and
negative in the exterior wings. The code starts from ell=0 and doubles an
outward distance until it brackets one root on each side:

    ell_1 < 0 < ell_2,
    G2(ell_1)=G2(ell_2)=0.

It records both sign-preserving root brackets, residuals, and evaluation
counts. Failure to establish either bracket is indeterminate.

Inside [ell_1,ell_2], G2>=0 and G1>0, so g is positive for every sigma>0. On
the exterior domains G2<0, and

    g>=0
      iff sigma >= -G2/(2G1).

Consequently define

    sigma_star
      = sup { -G2(ell)/(2G1(ell)):
              ell in (-infinity,ell_1] union [ell_2,infinity) }.

Under the theorem's hypotheses, global non-negativity of g is equivalent to

    sigma >= sigma_star.

### 4.5 Implemented compactified search

The infinite exterior domains are compactified by

    h = 1/ell.

They become

    [1/ell_1, 0] and [0, 1/ell_2].

At h=0 the limiting objective is set to zero. On other grid points the
objective is

    max(0, -G2(1/h)/(2G1(1/h))).

The implementation evaluates nested dyadic grids at levels 8 through 15.
Level L has 2^L intervals on each compact domain. At level 15 the recorded
subdivision count is twice 2^15. The selected sigma_star is the largest
sampled value across all levels, and argmax_ell is its sampled location.

The numerical optimization-error estimate is

    epsilon_opt
      = |best_15 - best_14|
        + Delta_h [1+|best_15|],

where Delta_h is the largest level-15 compact-cell width. This is an explicit,
reproducible heuristic error estimate. It is not a verified Lipschitz bound
and therefore does not transform the grid search into an analytic proof.

The final comparison uses the caller's absolute boundary tolerance, a relative
binary64 scale term 64 epsilon_machine, and epsilon_opt. It also evaluates g at
the sampled maximizer mapped back to

    k_witness = sigma argmax_ell + m.

The classification is:

- ViolationDetected only when sigma-sigma_star is below the combined
  uncertainty band and g(k_witness) is negative beyond its scaled boundary
  band;
- NoViolationDetected only when sigma-sigma_star is above the combined band
  and the witness evaluation is finite;
- Indeterminate otherwise.

The returned signed margin is the smaller of sigma-sigma_star and the Raw tail
margin. The witness field records k_witness, including on a clean or
indeterminate completed search as the searched worst location.

Every regular successful result therefore carries NumericalSearch evidence,
not AnalyticNecessaryAndSufficient evidence. The record includes stage,
compact domains, tolerances, optimization error, counts, roots, the Fukasawa
interval, sigma_star, argmax_ell, and termination.

## 5. Jump-Wings coordinates

### 5.1 Forward Raw to Jump-Wings map

For maturity t>0 and strictly positive ATM variance w_0, define

    v_t       = w_0/t,
    psi_t     = b[rho-m/sqrt(m^2+sigma^2)]/(2sqrt(w_0)),
    p_t       = b(1-rho)/sqrt(w_0),
    c_t       = b(1+rho)/sqrt(w_0),
    v_tilde_t = w_min/t.

The tuple consists of ATM variance rate, ATM skew, normalized put-wing slope,
normalized call-wing slope, minimum variance rate, and t. The public
constructor checks finite values, v_t>0, p_t>=0, c_t>=0,
v_tilde_t>=0, and t>0. It also rejects tuples for which either represented
total variance, v_t t or v_tilde_t t, overflows to a non-finite value.

The forward map exists for a positive flat Raw slice: p_t=c_t=psi_t=0.
That tuple does not identify the unused Raw shape parameters, so the inverse
rightly rejects it.

### 5.2 Stable identifiable inverse

Let

    w = v_t t,
    b = sqrt(w)(c_t+p_t)/2,
    rho = (c_t-p_t)/(c_t+p_t),
    beta = rho - 2 psi_t sqrt(w)/b,
    R = sqrt(1-rho^2),
    B = sqrt(1-beta^2),
    delta = t(v_t-v_tilde_t).

For a Raw preimage, beta=m/r where r=sqrt(m^2+sigma^2). The implemented stable
scale is

    A = 1/2[(rho-beta)^2 + (R-B)^2].

This is the non-negative half squared Euclidean distance between two points on
the unit semicircle. It avoids the cancellation in older algebraic inverse
forms. On the identifiable domain

    p_t>0, c_t>0, v_tilde_t<v_t, |beta|<1, A>64 epsilon_machine,

the inverse is

    r = delta/(bA),
    m = beta r,
    sigma = B r,
    a = v_tilde_t t - b sigma R.

The recovered tuple is passed through RawSvi::new.

### 5.3 Non-identifiable cases

The inverse intentionally rejects rather than invents canonical parameters:

- p_t=0 or c_t=0 puts rho at a boundary or removes an identifiable wing;
- p_t+c_t=0 gives b=0 and a flat smile;
- |beta|>=1 cannot give a strictly positive sigma;
- A near zero destroys the radial scale;
- v_tilde_t=v_t puts the Raw minimum at ATM but leaves the positive radial
  scale unidentified.

Note the two easy-to-confuse statements:

    beta=0  iff m=0,

but m=0 does not generally place the minimum at ATM when rho is nonzero; and

    v_tilde_t=v_t  iff the minimum value equals the ATM value,

which does not by itself identify m and sigma.

## 6. SSVI and its Raw slice

### 6.1 Surface definition

Let theta=w(0,t)>0, |rho|<1, and phi(theta)>0. SSVI is

    w(k,theta)
      = theta/2 [
          1 + rho phi(theta) k
          + sqrt((phi(theta)k+rho)^2 + 1-rho^2)
        ].

At k=0 the square root is one, so w(0,theta)=theta exactly.

### 6.2 Derivation of the Raw map

For a fixed theta abbreviate phi=phi(theta) and compare with Raw SVI. Choose

    b = theta phi/2,
    m = -rho/phi,
    sigma = sqrt(1-rho^2)/phi.

Then

    k-m = k+rho/phi,

and

    b sqrt((k-m)^2+sigma^2)
      = theta/2 sqrt((phi k+rho)^2+1-rho^2).

Also

    b rho(k-m)
      = theta/2 [rho phi k + rho^2].

To leave the SSVI constant term theta/2, set

    a = theta(1-rho^2)/2.

Therefore the exact fixed-theta Raw representation is

    a     = theta(1-rho^2)/2,
    b     = theta phi/2,
    rho   = rho,
    m     = -rho/phi,
    sigma = sqrt(1-rho^2)/phi.

The map is one-way in the API. A generic Raw slice need not lie in one common
SSVI surface family.

### 6.3 Calendar condition: Theorem 4.1

On a declared theta support, Gatheral–Jacquier Theorem 4.1 states the
calendar condition

    d theta_t/dt >= 0,

and, writing q(theta)=theta phi(theta),

    0 <= dq/dtheta <= U(rho) phi(theta),

where

    U(rho) = [1+sqrt(1-rho^2)]/rho^2

for rho nonzero, with the limiting upper bound infinite at rho=0.

For the two built-in phi families, the library evaluates their analytic
q-derivatives across the declared theta values. Empty or invalid support is
indeterminate. For adjacent theta difference Delta, the implemented boundary
tolerance is 10^-12:

- Delta < -10^-12 is a detected violation;
- -10^-12 <= Delta < 0 is indeterminate;
- Delta >= 0 passes the ordering condition.

Satisfaction carries analytic necessary-and-sufficient evidence on the
declared support; it is not a statement outside that support.

### 6.4 Butterfly condition: Theorem 4.2

Theorem 4.2 gives the sufficient conditions

    theta phi(theta) (1+|rho|) < 4,
    theta phi(theta)^2 (1+|rho|) <= 4.

The first inequality is strict. Passing both produces analytic sufficient
evidence at that theta or across the explicitly supplied set. Failure is
Indeterminate, not ViolationDetected, because the theorem is not necessary.

global_butterfly_assessment evaluates family-specific envelopes that make both
inequalities hold for every theta>0. Its conclusion remains sufficient.

## 7. Supported smoothing families

### 7.1 Heston-like phi

For lambda>0 and x=lambda theta,

    phi_H(theta)
      = [1-(1-exp(-x))/x]/x
      = [x-1+exp(-x)]/x^2.

The numerator cancels near x=0. Expanding exp(-x) gives

    phi_H
      = 1/2 - x/6 + x^2/24 - x^3/120 + x^4/720
        - x^5/5040 + O(x^6).

The implementation uses the polynomial through x^4 when |x|<=10^-4 and uses
exp_m1 outside that neighborhood.

With q=theta phi_H,

    q(theta) = [x-1+exp(-x)]/(lambda x),

so

    dq/dtheta
      = [1-(1+x)exp(-x)]/x^2
      = 1/2 - x/3 + x^2/8 - x^3/30 + x^4/144 + O(x^5).

The family obeys the Theorem 4.1 derivative bounds for its valid parameter
domain. A global sufficient Theorem 4.2 envelope is

    lambda >= (1+|rho|)/4.

The public assessment reports the margin

    lambda - (1+|rho|)/4.

### 7.2 Modified power law

For eta>0 and 0<gamma<1,

    phi_P(theta)
      = eta/[theta^gamma(1+theta)^(1-gamma)].

Then

    q(theta)=theta phi_P(theta)
      = eta [theta/(1+theta)]^(1-gamma),

and logarithmic differentiation gives

    dq/dtheta
      = q(theta)(1-gamma)/[theta(1+theta)]
      = phi_P(theta)(1-gamma)/(1+theta).

Hence 0<q'<phi for all theta>0, satisfying the family part of Theorem 4.1.

For the first Theorem 4.2 expression,

    theta phi_P(theta)
      = eta [theta/(1+theta)]^(1-gamma) <= eta.

Thus it suffices that, with C=1+|rho|,

    eta < 4/C.

For the second expression,

    theta phi_P(theta)^2
      = eta^2 theta^(1-2gamma)/(1+theta)^(2-2gamma).

If 0<gamma<1/2, its maximum occurs where

    (1-2gamma)/theta = (2-2gamma)/(1+theta),
    theta_* = 1-2gamma,

and the maximum excluding eta^2 is

    H_gamma
      = (1-2gamma)^(1-2gamma)
        /(2-2gamma)^(2-2gamma).

At gamma=1/2 the supremum is H_gamma=1 as theta tends to zero. Therefore a
closed, conservative global sufficient envelope implemented by the library is

    0<gamma<=1/2,
    eta <= min(4/C, 2/sqrt(C H_gamma)).

The first theorem inequality is strict, while the implementation's global
margin uses the closed 4/C endpoint. Near that endpoint, callers should
interpret zero margin conservatively and can verify declared theta values
with butterfly_assessment. For gamma>1/2,
theta phi(theta)^2 diverges as theta tends to zero, so no all-positive-theta
envelope of this form exists even though a finite market support may pass.

## 8. Calendar order and surface interpolation

### 8.1 Arbitrary Raw slices

For t_1<t_2 define

    D(k) = w(k,t_2)-w(k,t_1).

The pair has no calendar-spread arbitrage exactly when

    D(k)>=0 for every real k.

The public calendar_scan does not solve the global Raw ordering problem. It
samples D on a finite effective interval and optionally refines one nearby
sign change. A minimum inside the recorded tolerance band is unresolved and
does not set the violation flag. A material negative sampled witness is still
bounded evidence at that sampled point, not a characterization of unobserved
strikes.

### 8.2 Constructor guarantees

A slice-backed Surface requires:

- a non-empty caller-provided sequence;
- finite, strictly positive, strictly increasing maturities;
- non-decreasing ATM total variance between adjacent slices.

It does not sort the input and does not establish D(k)>=0 away from ATM.
Callers needing broader evidence must run the calendar diagnostic on their
domain. A Surface is therefore a validated interpolation container, not by
construction a globally arbitrage-free surface.

An SSVI-backed Surface uses a TermStructure with strictly increasing
maturities, positive theta values, and non-decreasing theta.

### 8.3 Interpolation

For t_j<t<t_{j+1}, define

    lambda_t = (t-t_j)/(t_{j+1}-t_j).

A slice-backed surface evaluates

    w(k,t)
      = (1-lambda_t)w(k,t_j)+lambda_t w(k,t_{j+1}).

If the adjacent slices are globally ordered at every k, this convex
combination preserves that order inside the interval. ATM ordering alone is
not sufficient to invoke the premise.

An SSVI-backed surface first linearly interpolates theta(t), then evaluates
the SSVI closed form w(k,theta(t)).

### 8.4 Extrapolation

Outside the knot range the implementation holds implied volatility flat:

    w(k,t) = [t/t_0] w(k,t_0),    0<=t<=t_0,

    w(k,t) = [t/t_n] w(k,t_n),    t>=t_n.

For a slice-backed surface, scaling w by t/t_k is not a Raw parameter
interpolation; it is direct total-variance scaling. It preserves
non-negativity and constant volatility but may eventually push linear wing
slopes through butterfly limits.

Both Surface::total_variance and Surface::implied_vol reject non-finite k and
non-finite or non-positive t with ParamError. Once validated, lower
extrapolation therefore uses a strictly positive t/t_0 multiplier.

## 9. Quasi-explicit Raw calibration

### 9.1 Weighted objective

For quotes (k_i,w_i,omega_i) with omega_i>=0, calibration minimizes

    S = sum_i omega_i [w_model(k_i)-w_i]^2.

Zero-weight quotes are omitted from the effective fit. At least five
positive-weight quotes at sufficiently distinct strikes are required.

### 9.2 Affine reduction

Fix nonlinear m and sigma>0 and define

    y_i = (k_i-m)/sigma,
    z_i = sqrt(y_i^2+1),
    c = b sigma,
    d = rho b sigma.

Raw SVI becomes affine:

    w_i_model = a + d y_i + c z_i.

With x=(a,d,c)^T and design row Phi_i=(1,y_i,z_i), the inner objective is

    S(x)=sum_i omega_i(Phi_i x-w_i)^2.

The unconstrained stationary point solves the normal equations

    A x = r,
    A = sum_i omega_i Phi_i^T Phi_i,
    r = sum_i omega_i Phi_i^T w_i.

Before the full 3-by-3 solve, each design column is scaled to unit weighted
norm. With D_jj=sqrt(A_jj), the solver uses

    A_normalized = D^-1 A D^-1,
    r_normalized = D^-1 r,

solves the normalized SPD system by Cholesky, and unscales x. A determinant
threshold proportional to 256 epsilon_machine times the cube of the
normalized matrix one-norm rejects a numerically rank-deficient full design.
The reported condition_estimate is

    ||A_normalized||_1 ||A_normalized^-1||_1

at the selected outer (m,sigma), or infinity for a rejected full-rank solve.
It describes the normalized unconstrained design even when the best feasible
inner candidate lies on a face.

### 9.3 Compact inner domain

Writing w_max=max_i w_i, the implemented Zeliade domain is

    0 <= a <= w_max,
    0 <= c <= 4 sigma,
    |d| <= c,
    |d| <= 4 sigma-c.

It is a compact convex polytope. The inner code considers the unconstrained
stationary point and exhaustively enumerates constrained stationary candidates
on every face, edge, and vertex. Reduced 2-by-2 systems are also diagonally
scaled and rejected when their normalized determinant is no larger than
128 epsilon_machine. In exact arithmetic a convex quadratic attains its
polytope minimum among those candidates. Linear solves, feasibility epsilons,
rank thresholds, and comparisons are still binary64 operations.

### 9.4 Outer search and recovery

The remaining objective

    S_*(m,sigma) = min_(a,d,c in D) S

is non-convex. The code uses coordinates (m,log sigma) and Nelder–Mead. The
default multi-start grid uses five m seeds spanning and slightly extending the
quoted range, and four sigma seeds proportional to the quoted strike span.
DeterministicSingleStart reduces each seed set to its first entry.

At the selected outer result:

    b = c/sigma,
    rho = d/c        when |c|>10^-300,
    rho = 0          otherwise.

The closed inner polytope permits |d|=c, but Raw requires the open domain
|rho|<1. The implementation does not clamp such a boundary optimum into a
different model. It tries to construct each outer candidate with the exact
ratio and discards a candidate that is not representable as a valid Raw slice.
Its comparison objective is recomputed from the constructed Raw value.

BestEffort starts with a valid flat slice at the weighted mean quote variance
as an explicit fallback. A finite eligible outer candidate replaces it only
when its recomputed objective is lower. The report retains a non-converged
termination unless a converged start supplies the selected result.

Multi-start Nelder–Mead is a deterministic heuristic, not a certificate of
the global outer minimum. Strict constraint mode accepts only converged,
representable outer candidates; best-effort mode may select a finite
iteration-limit candidate or the explicit flat fallback.

## 10. Direct least-squares refinement

### 10.1 Feasible coordinate map

The five unconstrained optimizer coordinates are mapped to a valid Raw domain:

    rho = tanh(r_hat),
    b = exp(b_hat),
    sigma = exp(sigma_hat),
    w_min = exp(v_hat),
    a = w_min - b sigma sqrt(1-rho^2).

The seed transformation floors w_min, b, and sigma at 10^-12 before taking
logs and clips the seed rho to [-0.999999,0.999999] before atanh. Those are
initial-coordinate safeguards, not post-fit repairs. Optimized physical values
come from the exact exp/tanh map; m remains unconstrained. This
parameterization makes the constructor's global non-negative-variance
condition hold by construction.

### 10.2 Raw model Jacobian

For physical parameters (a,b,rho,m,sigma), with u=k-m and
r=sqrt(u^2+sigma^2),

    partial w/partial a     = 1,
    partial w/partial b     = rho u+r,
    partial w/partial rho   = b u,
    partial w/partial m     = -b(rho+u/r),
    partial w/partial sigma = b sigma/r.

The calibrator composes these derivatives with the coordinate transforms by
the chain rule, including the dependence of a on b, rho, sigma, and w_min.
Each observation passed to LM contains the residual, weight, and transformed
Jacobian row.

### 10.3 Levenberg–Marquardt step

For residual vector r and Jacobian J, the implementation forms the weighted
normal system. In schematic form the damped step delta solves

    (J^T W J + lambda diag(J^T W J)) delta = -J^T W r.

The diagonal is floored before damping. Cholesky solves the trial system;
failed solves increase damping. A gain ratio compares actual cost reduction
with the damped quadratic prediction. Positive improving steps are accepted,
with damping reduced; rejected or non-finite steps increase damping.

Termination is preserved as one of objective convergence, step convergence,
iteration limit, stagnation, singular model, or non-finite evaluation. An
iteration cap is not relabeled success.

### 10.4 Calibration pipeline

calibrate_slice first obtains the quasi-explicit result and then, when
configured, polishes it with direct LM. refine starts from a caller-supplied
Raw seed. The returned report includes:

- algorithm, starts attempted, selected-start index, and tolerance;
- iterations, evaluations, and termination reason;
- weighted objective, RMSE, maximum absolute residual, quote counts, omitted
  quotes, distinct strikes, and total weight;
- the optimizer-coordinate transform and repair/invalid-candidate policy;
- recomputed b, correlation, sigma, minimum-variance, and arbitrage margins;
- the normalized-design condition estimate when the quasi-explicit solver
  supplies one; and
- an independent Raw arbitrage assessment.

Hard constraint mode rejects a final result whose assessment is not
NoViolationDetected. BestEffort preserves the evidence for caller policy.
Neither a small RMSE nor optimizer convergence implies no arbitrage.

## 11. Constrained SSVI calibration

### 11.1 Data model

Each SsviMaturity contains a positive maturity t, positive ATM total variance
theta, and its quotes. Maturities must be strictly increasing and theta must
be non-decreasing for a calendar-admissible data set.

The Heston-like family has two fitted coordinates and requires at least two
positive-weight observations at sufficiently distinct strikes. The modified-
power family has three fitted coordinates and requires at least three such
observations plus two numerically distinct theta levels. Strike distinctness
uses the scale-aware threshold

    |k_i-k_j| > 10^-12 [1+max(|k_i|,|k_j|)],

and adjacent ordered theta levels are counted as distinct when

    theta_j-theta_previous
      > 64 epsilon_machine [1+max(theta_j,theta_previous)].

Failure returns InsufficientEffectiveQuotes or, for the second modified-power
identifiability check, InsufficientThetaLevels.

The objective sums weighted squared differences between SSVI values
w(k_i,theta_j) and quote total variances across all maturities.

### 11.2 Hard-feasible parameter maps

For an unconstrained coordinate r, both families use

    rho = (1-32 epsilon_machine)tanh(r),
    C = 1+|rho|.

For the Heston family an unconstrained coordinate x maps to

    lambda = C/4 + exp(x).

For modified power law, with logistic(x)=1/(1+exp(-x)),

    gamma = 0.5 logistic(x_gamma),
    eta_max = min(4/C,2/sqrt(C H_gamma)),
    eta = eta_max logistic(x_eta).

The physical candidates are therefore strictly inside |rho|<1, lambda>C/4,
0<gamma<1/2, and 0<eta<eta_max when the binary64 transforms remain finite.
No projection is applied after optimization; non-finite or otherwise invalid
candidates lie outside the objective domain. Final butterfly and calendar
assessments are independently recomputed and included in
SurfaceCalibrationReport.

### 11.3 Search and report semantics

Surface calibration uses deterministic multi-start Nelder–Mead unless
single-start initialization is selected. The report records algorithm,
attempted and selected starts, tolerance, parameterization/invalid-candidate
policy, recomputed correlation/phi/butterfly/calendar margins,
iteration/evaluation counts, termination, aggregate residual diagnostics, and
separate butterfly and calendar assessments.

Strict mode requires optimizer convergence and successful final assessments.
Best-effort may return a finite candidate with non-success termination or
inconclusive evidence. Hard-feasible coordinates encode sufficient
conditions; they do not make the non-convex least-squares optimum global.

## 12. Numerical algorithms and evidence

### 12.1 Cholesky

The private solver factors a finite symmetric positive-definite matrix

    A = L L^T

and performs forward and backward substitution. A non-positive pivot,
non-finite input, mismatched dimensions, or non-finite solution returns no
solution. It does not regularize an indefinite matrix into a different
problem.

### 12.2 Nelder–Mead

The simplex coefficients are

    reflection=1, expansion=2, contraction=1/2, shrink=1/2.

Nonzero start coordinates receive a five-percent axis step; a near-zero
coordinate receives 0.00025. Objective non-finites rank as +infinity.
Convergence requires both:

    objective spread <= tolerance,
    simplex diameter <= max(sqrt(tolerance),tolerance).

The method is local and derivative-free. Convergence means the simplex met
these numerical stopping criteria, not that the point is a global optimum.

### 12.3 Brent-style root refinement

The private root finder requires finite endpoint values with opposite signs
or an exact endpoint root. It combines inverse quadratic interpolation/secant
steps with bisection safeguards and keeps a sign-changing bracket when
evaluations remain finite.

The helper returns no root on a non-finite evaluation, invalid bracket, or
iteration-cap exhaustion. A scan can therefore report
refinement_attempted=true with refinement=None: a sign-changing sampled
bracket triggered the solve, but no converged root evidence was produced. The
Martini–Mingone assessment uses a separate bisection routine that records
brackets, residuals, evaluation counts, and stage termination.

A successful RootEvidence contains the returned root estimate, final bracket,
absolute residual at that root, function-evaluation count, and RootTermination:
ExactRoot for an endpoint or iterate whose binary64 value is exactly zero, or
BracketTolerance when the retained bracket met its width tolerance.

### 12.4 Bounded butterfly scan

Given finite caller bounds k_lo<k_hi, butterfly_scan sets

    effective_lo = k_lo-1,
    effective_hi = k_hi+1.

It evaluates exactly 401 equally spaced g values. If the three signed terms
of g at sample j are t1_j, t2_j, and t3_j, the recorded scale-aware tolerance
is

    tau_g = 128 epsilon_machine
            max_j [1+|t1_j|+|t2_j|+|t3_j|].

Only min_j g_j < -tau_g sets violation_observed. A minimum in the boundary
band [-tau_g,tau_g] is unresolved evidence even though the direct diagnostic's
boolean flag is false. A non-finite bound, unordered/equal bounds, interval
overflow, or non-finite evaluation is an error. The diagnostic returns:

- whether a sample below -tau_g was observed;
- the minimum sampled g and its k;
- at most one Brent-refined zero from the sign-changing adjacent pair nearest
  the worst sampled k;
- requested_domain=(k_lo,k_hi), requested_points=401, effective ScanConfig
  including tau_g, and samples_evaluated=401;
- refinement_attempted and optional RootEvidence containing the returned root,
  final bracket, absolute residual at that root, root-solve evaluation count,
  and exact-root or bracket-tolerance termination.

It does not return every violation interval, count non-finite points and keep
going, or prove the unbounded wings. A false violation flag means no sampled
value lay below -tau_g on that effective interval.

### 12.5 Bounded calendar scan

calendar_scan uses the same 401 points, one-unit expansion, and error policy
for

    D(k)=w_late(k)-w_early(k).

Writing W for the maximum of 1 and the absolute early/late variances on the
grid, it records

    tau_D = 128 epsilon_machine W,

and flags a violation only when min_j D_j < -tau_D. It returns the minimum
sampled difference, its location, violation flag, and at most one crossing
refined from the sign-changing adjacent pair nearest the worst sample. The
band [-tau_D,tau_D] is unresolved. Surface aggregation maps a non-violating
adjacent minimum at or below +tau_D to Indeterminate. The scan does not
implement analytic Raw tail-intercept filters. Global Raw calendar ordering
therefore remains outside any bounded conclusion.

Calendar ScanEvidence exposes the same requested/effective domain, resolution,
sample, and refinement fields as butterfly evidence. For a slice-backed
Surface, scan_count records adjacent scans, total_samples_evaluated aggregates
their work, and selected_scan identifies the represented pair whose per-scan
configuration, sample count, and optional refinement metadata are retained.
Pair selection first ranks the semantic class

    ViolationDetected > Indeterminate-band > NoViolationDetected,

then, within one class, selects the smallest normalized minimum

    min_difference/tau_D.

The aggregate assessment's margin, witness, selected ScanEvidence
configuration, sample count, and refinement metadata all come from that
deterministically selected adjacent pair. This prevents a numerically more
negative but high-uncertainty observation from displacing a material
violation.

### 12.6 Evidence and status are independent axes

ArbitrageStatus is one of:

- NoViolationDetected;
- ViolationDetected;
- Indeterminate.

ArbitrageEvidence records why: analytic necessary-and-sufficient, analytic
necessary, analytic sufficient, numerical search, or bounded scan. Consumers
must inspect both. For example:

- failure of a necessary wing condition is ViolationDetected;
- failure of SSVI's sufficient butterfly condition is Indeterminate;
- a bounded sample below its recorded negative tolerance is a concrete local
  witness;
- a clean bounded scan is not global freedom;
- a regular Raw pass is theorem-guided NumericalSearch, not analytic proof.

The signed margin is comparable only within the condition that produced it.
The optional witness is a k-location when one exists.

## 13. Density integration and moments

### 13.1 Pointwise evaluation

risk_neutral_density first validates finite k and positive finite w(k), then
evaluates g and d_- and returns

    q_k(k)=g(k) exp(-d_-^2/2)/sqrt(2 pi w(k)).

Exact zero or negative variance returns NonPositiveVariance. A positive
variance too small for numerically meaningful division returns the distinct
IllConditionedVariance error. A non-finite result returns
NonFiniteEvaluation. A negative finite density is returned because it is
useful as an arbitrage witness.

### 13.2 Composite Simpson rule

For finite k_lo<k_hi and n>0, integral uses 2n equal panels:

    h=(k_hi-k_lo)/(2n),

    integral q_k dk
      approximately h/3 [
        q_0+q_2n
        +4 sum_(odd i) q_i
        +2 sum_(even interior i) q_i
      ].

density_report evaluates two nested Simpson grids:

- the coarse estimate calls integral with n and therefore uses 2n panels;
- the fine estimate calls integral with 2n and therefore uses 4n panels;
- the minimum density is sampled on the fine 4n+1-point grid;
- the reported integral is the fine estimate;
- the quadrature-only Richardson estimate is

      integration_error = |I_4n-I_2n|/15.

The report also stores the requested domain and fine panel count 4n. The
Richardson value estimates Simpson discretization error on that finite window.
It does not estimate probability mass outside the window, validate asymptotic
tail assumptions, or prove convergence. A mass near one is bounded numerical
validation only.

For each fine-grid point, density_report also evaluates the g factor and its
signed-term scale S_j from Section 12.4. It sets violation_observed only if

    g_j < -128 epsilon_machine S_j

at some sample. Because q_k and g have the same sign on a regular point, a set
flag implies a negative sampled density. The converse need not hold inside the
evaluation band: min_density may be slightly negative while the violation flag
remains false and the observation is unresolved.

### 13.3 Mass and forward moment

For a regular slice with strict left mass condition, the theoretical
continuous mass is

    M_0 = integral_-infinity^infinity q_k(k) dk = 1.

Forward normalization additionally implies

    M_1 = integral_-infinity^infinity exp(k)q_k(k) dk = 1

under the call-tail/moment hypotheses. The public API integrates q_k only; it
does not expose a first-moment helper. Tests or downstream code can integrate
exp(k)q_k(k) separately, taking care that exp(k) itself can overflow on an
overly wide binary64 window.

## 14. Binary64 limitations and the oracle

All library numerics use IEEE-754 binary64. Important consequences include:

- overflow or underflow can occur even for mathematically finite expressions;
- near-cancelling Heston and JW expressions need stable rewrites;
- comparisons near strict theorem boundaries need an explicit uncertainty
  policy;
- optimizer convergence and root residuals depend on scale;
- a denser floating grid is still not a proof over a continuum.

The infallible formula kernels deliberately expose those IEEE semantics.
RawSvi value/derivative methods require finite k; Phi::eval requires a finite
theta in its family's mathematical domain; Ssvi::total_variance requires
finite k and positive finite theta; and g, d_minus, and d_plus additionally
require a regular strictly positive pointwise variance. These functions may
return NaN or infinity when a precondition is violated. Validated constructors
and fallible diagnostics, density, conversions, implied-volatility, and
surface APIs provide typed failures where their contracts specify them.

The repository's Python oracle uses mpmath at higher precision to evaluate
formulas and adversarial fixtures independently of the Rust implementation.
It is a development and regression oracle, not a runtime dependency and not a
formal verifier. See [tools/oracle/README.md](tools/oracle/README.md) and
[tools/oracle/THIRD_PARTY.md](tools/oracle/THIRD_PARTY.md).

Reproducible numerical evidence should preserve:

1. the exact input parameters and units;
2. requested and effective domains;
3. tolerances and precision;
4. algorithms, iteration/evaluation counts, and termination;
5. residuals, brackets, optimization uncertainty, and witnesses;
6. the distinction between theorem support and searched support.

## 15. Traceability matrix

| Contract | Formula or conclusion | Rust implementation | Principal tests/oracle | Primary source |
| --- | --- | --- | --- | --- |
| Market coordinates | k=log K-log F, w=sigma_B^2 t | src/market/conventions.rs, src/market/units.rs | market unit/convention tests | Black convention |
| Raw value/domain | Section 2.1 | src/smile/raw.rs | raw unit and property tests | Gatheral 2004; Gatheral–Jacquier 2014 §3.1 |
| Raw derivatives/minimum | Sections 2.2–2.3 | src/smile/raw.rs | derivative finite differences, minimum properties | direct differentiation |
| Wing asymptotics | Section 2.4 | src/smile/raw.rs | wing accessor tests, oracle cases | Lee 2004 |
| Density factor g | Section 3.2 | src/no_arb/butterfly.rs | butterfly and density tests | Gatheral–Jacquier 2014 Eq. 2.1 |
| Log-strike density | Section 3.3 | src/density.rs | density mass/sign tests, oracle | Breeden–Litzenberger 1978; Gatheral–Jacquier 2014 |
| Raw wing checks | Section 3.4 | src/no_arb/butterfly.rs | strict/equality boundary tests | Lee 2004; Martini–Mingone 2022 |
| Raw global reduction | Section 4 | src/no_arb/butterfly.rs | adversarial assessment tests, oracle | Martini–Mingone 2022 Thm. 6.2 |
| Raw/JW forward map | Section 5.1 | src/smile/conversion.rs | round-trip and degeneracy tests | Gatheral–Jacquier 2014 §3.2 |
| Stable JW inverse | Section 5.2 | src/smile/conversion.rs | round-trip/no-preimage tests, oracle | algebraic reformulation of JW map |
| SSVI/Raw map | Section 6.2 | src/surface/ssvi.rs, src/smile/conversion.rs | slice equivalence tests | Gatheral–Jacquier 2014 Eq. 4.1 |
| SSVI calendar | Section 6.3 | src/surface/ssvi.rs | family/support calendar tests, oracle | Gatheral–Jacquier 2014 Thm. 4.1 |
| SSVI butterfly | Section 6.4 | src/surface/ssvi.rs | point/support/global-envelope tests | Gatheral–Jacquier 2014 Thm. 4.2 |
| Heston-like phi | Section 7.1 | src/surface/ssvi.rs | small-x and envelope tests, oracle | Gatheral–Jacquier 2014 §4 |
| Modified-power phi | Section 7.2 | src/surface/ssvi.rs | gamma boundary/envelope tests, oracle | Gatheral–Jacquier 2014 Eq. 4.5 |
| Raw calendar scan | Section 12.5 | src/no_arb/calendar.rs | crossing/clean/error tests | pointwise calendar definition |
| Surface interpolation | Section 8 | src/surface/interpolation.rs, src/surface/term_structure.rs | interpolation/order/extrapolation tests | Gatheral 2006 Ch. 3 |
| Quasi-explicit fit | Section 9 | src/calibration/quasi_explicit.rs | recovery/domain/degeneracy tests | De Marco–Martini 2012 |
| Direct LM fit | Section 10 | src/calibration/least_squares.rs, src/numerics/levenberg_marquardt.rs | recovery/termination/Jacobian tests | Levenberg 1944; Marquardt 1963 |
| SSVI fit | Section 11 | src/calibration/surface.rs | family recovery/constraint tests | Gatheral–Jacquier conditions |
| Simpson integration | Section 13.2 | src/density.rs | mass and invalid-domain tests | composite Simpson rule |
| High-precision oracle | Section 14 | tools/oracle/oracle.py | tools/oracle/test_oracle.py | mpmath documentation |

## Primary references

1. J. Gatheral, “A parsimonious arbitrage-free implied volatility
   parameterization with application to the valuation of volatility
   derivatives,” Global Derivatives & Risk Management, Madrid, 2004.
2. J. Gatheral and A. Jacquier, “Arbitrage-free SVI volatility surfaces,”
   Quantitative Finance 14(1), 59–71, 2014; arXiv:1204.0646.
3. C. Martini and A. Mingone, “No arbitrage SVI,” SIAM Journal on Financial
   Mathematics 13(1), 227–261, 2022; arXiv:2005.03340.
4. C. Martini and S. De Marco, “Quasi-Explicit Calibration of Gatheral's SVI
   Model,” Zeliade White Paper ZWP-0005, revision 1.2.0, 2012.
5. R. W. Lee, “The Moment Formula for Implied Volatility at Extreme
   Strikes,” Mathematical Finance 14(3), 469–480, 2004.
6. D. Breeden and R. Litzenberger, “Prices of State-Contingent Claims Implicit
   in Option Prices,” Journal of Business 51(4), 621–651, 1978.
7. J. Gatheral, The Volatility Surface: A Practitioner's Guide, Wiley, 2006.
8. K. Levenberg, “A Method for the Solution of Certain Non-Linear Problems in
   Least Squares,” Quarterly of Applied Mathematics 2, 164–168, 1944.
9. D. Marquardt, “An Algorithm for Least-Squares Estimation of Nonlinear
   Parameters,” SIAM Journal on Applied Mathematics 11(2), 431–441, 1963.

---

*Part of [Regit OS](https://www.regit.io) — the operating system for investment products. From Luxembourg.*
