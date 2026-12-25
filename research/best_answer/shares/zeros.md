# Step 1. Zeros (`zi=True`) that separate

Working notes. A share `f0` of the units fails at age 0; the rest follow a law
with distribution function `F0` on the ages above 0, `F0(0) = 0`:

    F(x) = f0 + (1 - f0) F0(x),   S(x) = (1 - f0) S0(x)   for x >= 0.

`f0` is in `[0, 1)`. An offset must be 0 or more, or `F0(0) = 0` fails; no
proof is given with one. `F0` may itself have a limited share (`lfp=True`):
`F0 = q G` with `G` a proper law and `q` in `(0, 1]`. In the package's own
parameter `p` (the share that ever fails, zeros included) `p = f0 + (1 - f0) q`,
so `(f0, q)` and `(f0, p)` with `f0 < p <= 1` are one to one.

*Read by a second reader (at 719c60da): it holds. The points on a fixed total share, the offset and `n0 = m = 0` are theirs.*

## 1. What a row says

`tl` is a row's age at entry, and "from the start" means `tl <= 0`: the package
counts the zeros in a window that opens at 0. The rest of the likelihood is
the plain law's.

| Row | Chance or density | Entered from the start | Entered at `tl > 0`: divided by `S(tl)` |
|---|---|---|---|
| failed at 0 | `f0` | `f0` | can't be in the data |
| failed at `x > 0` | `(1 - f0) f(x)` | `(1 - f0) f(x)` | `f(x) / S0(tl)` |
| running at `x >= 0` | `(1 - f0) S0(x)` | the same | `S0(x) / S0(tl)` |
| failed in `(a, b]`, `a > 0` | `(1 - f0) (F0(b) - F0(a))` | the same | `(F0(b) - F0(a)) / S0(tl)` |
| found failed by `x`, or failed in `[0, x]` | `f0 + (1 - f0) F0(x)` | the same: **does not split** | failed in `(tl, x]`: the row above |

A window that ends at `tr`:

- entered at `tl > 0`: divided by `(1 - f0) (F0(tr) - F0(tl))`, and `1 - f0`
  cancels again;
- from the start: divided by `f0 + (1 - f0) F0(tr)`, which **does not split**.

## 2. The claim

Let `n0` be the weight of the zeros and `m` that of the other rows that entered
from the start. If no row is found failed by an age (or in an interval from 0)
and no window from the start has an end, then

    L(f0, theta) = n0 log f0 + m log(1 - f0) + L0(theta),                    (1)

with `L0` the log-likelihood of the law without zeros on the rows other than the
zeros, with their own windows. *Proof*: take the logs of the table and add. ∎

So the maximum over `(f0, theta)` is the maximum over each by itself:

- `n0 > 0`, `m > 0`: the best `f0` is `n0/(n0 + m)`, and no other.
- `n0 = 0`, `m > 0`: it is 0, which is a member.
- `n0 > 0`, `m = 0`: `L` rises all the way to `f0 = 1`, which is not a member:
  there is no maximum. (Every unit that isn't a zero entered late. Such data
  say nothing against "every unit fails at 0". The package refuses them, unless `f0` is held, or there is an offset: those fits it makes on purpose, for their likelihood-ratio bounds.)
- `n0 = m = 0`: `f0` is not in `L` at all.

In the first two cases:

- **There is a maximum exactly when `L0` has one.** What is refused of the plain
  law on the other rows is refused here, and what is proven there is proven here.
- **How far a fit can be short.** `L0`'s own proof bounds `L0`'s part. `f0`'s part
  is concave in `f0`, so it is at most `|d/df0| * |best f0 - f0|`, the slope taken
  at the fit's `f0`. The two add up.
- *A fixed `f0`* leaves `L0` alone, and so does a fixed parameter of the law. **A fixed total share does not**: with
  `p = P` held, `q = (P - f0)/(1 - f0)` has `f0` in it. Example (the second reader's): two zeros, failures at 1, 2, 3 and
  4.5, two running at 6, a Weibull, `P = 0.8`: the best `f0` is 0.26164, not 2/8. (At `P = 1` it splits again.)
- *`n0 = m = 0`*: where `L0` has a maximum every `f0` reaches it: many best answers, not one.

## 3. Late entry

(1) holds with late entry. What changes is the estimate: a unit that entered
at `tl > 0` is not in `m`. The best `f0` is `n0/(n0 + m)`, not `n0/n`.

## 4. With a limited share as well

(1) holds with `theta` = (the law's parameters, `q`). So a fit with both options
is a fit with `lfp` alone to the rows that are not zeros, and `f0` by counting.

## 5. Rows that do not split: a mirror image

Take rows found failed by an age (weights `m_j`, at `x_j`), all from the start and
without windows that end. With `psi = log(1 - f0) <= 0`:

    zero:                    log(1 - e^psi)
    found failed by x:       log(1 - e^(psi + log S0(x)))
    failed at x > 0:         psi + log f(x)
    running at x:            psi + log S0(x)
    failed in (a, b], a > 0: psi + log(F0(b) - F0(a))

This is the likelihood of a *limited share* read backwards in time: put `-y` for
`y` (the age or its log), and `S0` becomes a distribution function, "running"
becomes "found failed", and the rows that may be zeros become the units still
running, with the share `1 - f0` for `p`. So everything in `limited.md` holds for
it, with the smallest-value law and the largest-value law changing places.

For the Exponential and the Rayleigh `log S0(x)` is linear in the rate, and
`log(1 - e^v)` is concave in `v`, so `L` is concave in `(psi, rate)` together,
whatever the censoring. One proof by planes is enough.

With late entry too: `-log S0(tl)` is linear in the rate.

## 6. Open

- Windows from the start that end (`tr`), with zeros.
- `lfp` and `zi` together with rows found failed by an age: `log(f0 + (1 - f0) q G)`
  has both shares in it.
- Discrete families with a value at 0 of their own (`F0(0) > 0`): (1) needs
  `F0(0) = 0`. The package proves nothing for them with `zi=True`.
