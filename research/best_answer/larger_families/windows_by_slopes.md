# Windows by slopes: how a log-concave family can run off with truncated rows

One page, before any code. Not checked by anyone else yet.

**Setting.** `y` is the scale on which the family's density `f` is log-concave
(the log age for the families in this folder). A unit is in the data because it
failed in its window `[l, r]`, and its range is `[s, e]`, cut to the window. It
adds `log P(range) - log P(window)`, or `log f(y) - log P(window)` if it failed
at the known `y`. Every term stays the same when `f` is multiplied by a
constant. So `L` depends only on the **slope** `w = (log f)'`, a function that
never rises, with values in `[-inf, +inf]`.

**1. Every way out has a limit slope.** Any sequence of such functions has a
subsequence that converges at every `y` but countably many (Helly's selection
theorem, on the extended reals). So any parameters running off have a
subsequence whose slopes tend to a limit slope `w*` that never rises. Where `w*`
is finite, on an interval `(a, b)`, put `W = ∫ w*` there. `e^W` is continuous
inside it, even where `w*` jumps.

**2. Each unit's part tends to a limit fixed by `w*`.** Take one window.

- **Bounded window that meets `(a, b)`:** the law inside the window tends to
  density `e^W` there, 0 elsewhere. Convergence is dominated on the window.
- **Bounded window with `w* = +inf` throughout:** all its mass goes to the
  window's upper end. With `-inf` it goes to the lower end.
- **Window open to the left:** let `T` be the integral of `e^W` out to `-inf`.
  - `T` finite: nothing escapes. The slope bound `w_n >= w_n(-A)` left of `-A`
    caps the tail at `e^{W_n(-A)}/w_n(-A)`, and that goes to 0 along a sequence
    of `A`. A share can't leak out while the rest converges.
  - `T` infinite: by Fatou the whole share goes to `-inf`. A unit then gets
    chance 1 if its range is open to the left, and 0 if not.
  - The mirror image holds for windows open to the right.
- **Window open both ways:** mass can escape both ways only if `w* = 0`
  everywhere. That is the flat law, and the share `p` it fails at once is a free
  number.
- **Where `w*` jumps from `+inf` to `-inf` at an age `c`:** the mass gathers at
  `c`, split between just below and just above in a share that is again free.
  This is the "one age" law, intervals that only touch included.

So a way out is a limit slope `w*`, plus at most one free share.

**3. `L` is bounded on the way out unless an exact failure's density goes to
infinity.** Censored units stay at or below 0. An exact failure at `y` tends to
`e^{W(y)} / ∫_window e^W`. At an end of `(a, b)` its limit is at most the value
from inside (as in step 6 of section 1 of the README). The density goes to
infinity, and `L` can have no upper limit, in only three cases:

- the one-age law at the failure's age;
- `w* = +inf` on its whole window, with the failure at its own `tr`;
- `w* = -inf` on its whole window, with the failure at its own `tl`.

`L` has no upper limit exactly when one of these leaves every other unit a
chance above 0. Example: failed at 1 with `tr = 1`, and failed at 3 and at 5
without windows. For a GeneralizedGamma, `L` reaches 2.6, 11.3 and 52.9 as it
runs off, without end (`own_tr.py`).

**4. So, as before:** the limit objects form a closed set, and `L` is upper
semicontinuous on it. The highest value `B` over the limits that aren't
members is reached. There is a best answer exactly when some member has
`L >= B`, and `B` is a search over a short list. The list depends only on the
family:

| Family | Slopes of the members (`t, q, b > 0`) | Limit slopes that aren't members |
|---|---|---|
| GeneralizedGamma | `t - q e^{by}`, its mirror image, `a - s y` (Normal) | one age; constants (flat if 0, else a power law); `t >= 0` up to `c` then `-inf`; `+inf` up to `c` then `-t`; `-q e^{by}`; `q e^{-by}` |
| GeneralizedF | `r1 - (r1 + r2) / (1 + e^{-b(y - m)})` | all of the above, GeneralizedGamma members too; `r1` up to `m` then `-r2`; the members' form with `r1 = 0` or `r2 = 0` |

The last two kinds in each row have no finite mass on one side. They count only
where every window is closed on that side, or where the units whose windows are
open on it are found failed (or still running) in a range open to it.

**What isn't shown yet**

- The convergence in step 2 at the ends of `(a, b)` inside a window, with
  `w_n -> ±inf` there. Dominated convergence needs a written envelope.
- Step 3 where an exact failure is at a window's edge and `w*` jumps there.
- That the table lists every pointwise limit. It came by hand.
- How to search the list fast. For a fixed limit slope, the remaining numbers
  enter as in a location and scale family, but concavity isn't checked.
- Uniqueness ("one peak"): nothing here.
