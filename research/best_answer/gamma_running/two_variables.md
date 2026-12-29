# Theorem 19 with fewer variables

Working notes, for the computation behind `Tilted` in Lean. Nothing here is proven but where it says so; "tried" means numbers on a grid.

## What is to be shown

`X` has the Gamma law of the shape `k`, rate 1; `ψ, ψ'` at `k`. For every `k > 0` and `s` there are `α, λ` with

- (i) `ψ' - 2 s + s² x - α (log x - ψ) + λ (k - x) > 0` for all `x > 0`;
- (ii) for all `q > 0`, with `h = q^k e^{-q} / Γ(k, q)`, `μ = E[log(X / q) | X > q]`, `V = Var(log X | X > q)`, `m = k - q + h` (tried to 25 digits against the integrals):

      ψ' - V - 2 s h μ + s² h m  ≥  α (log q + μ - ψ) + λ h.

`V`, `μ`, `h` and `ψ, ψ'` are all that is not elementary.

## Only `s ≥ 1 / k` is needed (proven here)

At a point with no slope in the rate, the slope of the path is `s = (d + Σ w h μ) / (d k + Σ w h (m - 1))`, `d` the weight of the failures. And `m - k μ ≤ 1`:
`T(q) = S(q) - ∫_q (1 - k / x) S dx` goes to 0 as `q` grows and has the slope `-S m / q < 0`, so `T > 0`, which says that. So `k μ ≥ m - 1` and `s ≥ 1 / k`.
In the page's `σ`, `s = (1 + ε σ) / k`: only `σ ≥ 0`.

## The direction `s` drops out: two variables are left

Let `α` and `λ` be polynomials in `s`, of degree 1 or 2, with coefficients that depend on `k` alone. Then both sides are quadratics in `s`, and each condition is that a 2 by 2 matrix is not negative: (i) in `(k, x)`, elementary, and (ii) in `(k, q)`.
On the page's scale (`ε = 1/√k`, `P, Q, t, ℓ, S`), with `a = a0 + a1 σ + a2 σ²` and `b = b0 + b1 σ + b2 σ²`, `H = f / ∫_z f`, `R = H - Q`, `P̄ = E[P | z > q] - ℓ`, `M = E[P | z > q] - P(q)`, `W = Var(P | z > q)`:

    (i)   σ² (1 + b2 Q + a2 (P - ℓ)) + σ (b1 Q + a1 (P - ℓ)) + S + a0 (P - ℓ) + b0 Q > 0
    (ii)  σ² (H (R - ε + b2) + a2 P̄) + 2 σ (H (M - 1 + b1 / 2) + a1 P̄ / 2) + S - W + a0 P̄ + b0 H ≥ 0

- Shapes up to 3 (tried; the page has it up to 2): `α = 0`, `λ = (2 s - c) / k`, which is the page's (J).
- Large shapes, the limit `ε = 0` (proven, by the moments of a Normal): `a0 = 1/2`, `b1 = 1`, the others 0 give (i) `= (σ + z/2)² + 1/4` and (ii) `= H (H - z) (σ + z/2)²`, exactly.
- In between (tried at ε = 0 to 0.7071, `σ` on the whole line): there are such numbers for every ε, found by linear programming, but the room is small, 0.05 to 0.5% of the size of the terms.
- On `0 ≤ σ ≤ 1` alone the room is 4% (ε = 0) to 18% (ε = 0.7); on 1 to 3 it is 0.1 to 4%.

Towards `z → -∞` (ii) becomes a perfect square whatever the choice: that end is always to be done by hand (`σ ≈ -P / Q` there), as the page does from `z ≤ -3`.

## Where no table is needed

With `u = √E` and `δ(z) = E[ω | > z] - ω(z)`, `S(q) A_q = ∫_q f (E - δ²)`, which is 0 at both ends. So one change of sign of `E - δ²`, from - to +, is enough. `δ' = H δ - ω'`, so each of
`δ + u` and `u - δ` changes sign as `H` crosses `r = (u' ∓ ω') / u`, and `1 - F - f / r` has the slope `f (-r² + Q r + r') / r²`: elementary. Tried: this shows (ii) for `σ` from -1 to 0 at every shape above 2, and up to 0.2 where `ε ≥ 0.4`, with wide room in `a` and `b`; not for larger `σ`, where `E - δ²` changes sign three times.
