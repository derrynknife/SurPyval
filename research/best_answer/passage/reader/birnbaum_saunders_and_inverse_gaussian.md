# BirnbaumSaunders and InverseGaussian, any censoring, no windows

By a reader, by hand, before seeing what the authors have written. A row says that the unit
failed in `[l, r]`, `0 <= l <= r <= inf`; rows with `[0, inf]` are left out. An *age that explains every
row* is a `t` in `[0, inf]` that is in every `[l, r]`, ends included. (So all rows "failed by" have `t = 0`,
all "still running" `t = inf`.) `l()` is the log-likelihood, up to a constant.

## BirnbaumSaunders: settled

`F(t) = Phi(z_t)`, `z_t = u sqrt(t) - v / sqrt(t)`, with `u = 1/(alpha sqrt(beta)) > 0`, `v = sqrt(beta)/alpha > 0`:
one-to-one and smooth both ways. So `z_t` is *linear* in `(u, v)`.

**Theorem 1.** *Under any censoring `l` is concave on `Q = {u, v >= 0}`, and strictly but where all rows are
one-sided at one age. Let no age explain every row. Then there is a highest point exactly when `l`
rises into `{u, v > 0}` from its best point on the edge `u = 0` and from its best point on the edge `v = 0`.
It is the only stationary point. If one age explains every row there is none, but for units all looked at once, at
one age in `(0, inf)`, some failed and some not, where a whole curve is the best.*

**Proof.** An exact row adds `-z^2/2 + log(u/sqrt(t) + v/t^1.5)`, a range `log(Phi(z_r) - Phi(z_l))`. The first is concave, the
second too, as the log of an integral of a log-concave function over a range whose ends are linear (Prekopa). The vectors
`(sqrt(t), -1/sqrt(t))` of two ages are independent, and so are the two of one exact row (that of `z` and `(1/sqrt(t), 1/t^1.5)`): so
two ages, or one exact row, make it strict.
*Far out.* Along `s (p, q)`, `z_t` goes to `+inf` for `t > q/p` and to `-inf` for `t < q/p`: the law gathers at `q/p`. A row that doesn't hold that age goes to
`-inf`. If no age explains every row, `l` goes to `-inf` in every direction, and for a concave function that is closed
that means that its level sets are bounded: `l` has a highest point on `Q`, and one on each edge. (The directions are taken from the corner, where `l` can be `-inf`: for a closed concave function a direction along which it goes to `-inf` from one point where it is finite does so from every such point.)
*The edges.* `u = 0` is the law with `F = Phi(-v/sqrt(t))`, under which half never fail; `v = 0` that under which half fail at once; neither is
a member. If the highest point of `Q` is on `u = 0`, it is the best point there, and `l` doesn't rise from it. The other way round: let
`l` not rise in `u` from the best point of `u = 0`. If that has `v > 0`, the slope in `v` is 0 there; so by concavity it is the highest of `Q`, and the only one by
strictness. If it is the corner, the slope in `v` is at most 0 too: the same. (At the corner `l` is finite only for one-sided rows, and smooth.) So there is none
inside. The same for `v = 0`. A stationary point of a strictly concave function is its highest.
*One age `t`.* If `t` can be moved inside every range, `l` goes to 0 along its direction, which no member reaches. With an exact row at `t`
the density grows as `s`, the others stay at 1/2 or more: no limit. If ranges only touch at `t`, `n_1` ending and `n_2` starting there, every member has
at most `n_1 log F(t) + n_2 log(1 - F(t))`, so at most the best split, which is approached (with `z_t` held, `s` to infinity); equality needs every row to be one-sided at `t`. []

## InverseGaussian

It is the time at which `B_s + m s` first reaches `p`, `B` a Brownian motion, `p = sqrt(lambda) > 0`, `m = sqrt(lambda)/mu > 0`. The density is
`p (2 pi t^3)^(-1/2) exp(-(p - m t)^2 / (2 t))`, that is

    f_(p,m)(t) = e^(p m) e^(-m^2 t/2) f_(p,0)(t),                                (1)

with `f_(p,0)` the law of an infinite mean, `F_0(t) = 2 Phi(-p/sqrt(t))`: the edge `m = 0`, no member.

**Lemma.** *(a) An exact row is concave in `(p, m)`. (b) So is a row still running, for all real `m`. (c) A unit found failed is not.
(d) On the edge, `V(p) = l(p, 0)` is concave in `log p` for any rows.*
**Proof.** (a) `log p` less a square over `2t`. (b) `S(t) = P(B_s + m s < p for s <= t)`; for finitely many `s` this is a Gaussian measure of a convex set that is
convex in `(path, p, m)` jointly, so log-concave (Prekopa); take limits. (c) With `d = (p - m t)/sqrt(t)` held and `s = (p + m t)/sqrt(t)`, `F = phi(d) (R(d) + R(s))`, `R` Mills' ratio. `R` is
log-convex, so `R'' R > R'^2`, and `log(R(d) + R(s))` is convex in `s`. (d) `log T = 2 log p - 2 log|N|`, a location family with a log-concave density. []

**Theorem 2.** *Let no age explain every row. Let `p_0` be the best point of the edge (unique), and*

    rise = (rows with r < inf) - sum over rows still running of F_0(l) / (1 - F_0(l))   at p_0.

*(i) If `rise > 0`, there is a highest point. (ii) If no row is still running, there is always one. (iii) With exact and running
rows alone there is one exactly when `rise > 0`, and it is the only stationary point. (iv) For any rows: if `rise <= 0`, no member with `p <= p_0` is above the edge's best.
(If one age explains every row: none, but for the level case, as in Theorem 1.)*

**Proof.** *`p_0`.* By (d), strictly, as the density is strictly log-concave; and `V` goes to `-inf` as `p` goes to 0 or to `inf`, as some row has `l > 0` and some `r < inf`. So there is one `p_0`.
*The ways out.* `m` to a finite number and `p` to 0, or `m` to infinity and `p` to a finite number: the law gathers at 0. `p` to infinity, `m` finite: all fail after any age.
Both to infinity, `p/m` to `t` in `[0, inf]`: the standard deviation over the mean, `1/sqrt(p m)`, goes to 0: gathers at `t`. In all of these some row goes to `-inf`; an exact row's density grows at most
as a power of `p` and `m` while a row that is missed falls exponentially. What is left is `m` to 0 with `p` to a number: `V(p)`. So a member that is at or above `V(p_0)` proves a highest point, and without one there is none.
*(i)* By (1) a row with `r < inf` has the slope `p` in `m` at `m = 0`, and one still running, `1 - e^(pm) int_0^l e^(-m^2 s/2) f_(p,0)`, the slope `-p F_0/(1 - F_0)`. The sum is `p_0 rise`: positive, so some member is above `V(p_0)`.
*(ii)* The rise is then the number of rows.
*(iii)* By (a), (b) `l` is concave on `{p > 0, m >= 0}`, strictly with an exact row (without one all are running, `t = inf`). If the slope in `m` at `(p_0, 0)` is at most 0, as that in `p` is 0, it is the highest point there.
*(iv)* By (1) a row with `r < inf` is at most `p m` above its value at `(p, 0)`. By (b) one still running is below its tangent in `m`. So

    l(p, m) <= V(p) + m p rise(p),   rise(p) as above at p.                      (2)

`F_0/(1 - F_0)` falls as `p` grows, so `rise(p) <= rise(p_0) <= 0` for `p <= p_0`. []

**Not proven.** For data with units found failed or intervals *and* units still running:
- whether `rise <= 0` proves that there is none. What is missing is `p > p_0` in (2), where the cross term `(p - p_0) m` is not paid for;
- how many peaks there are: by (c) concavity in `(p, m)` can't show that it is one.

*Evidence, not proof.* For 644 members on a grid, a linear programme over all weights of rows with ends at 24 ages (exact, ranges, running, found failed) looked for data with `rise < 0`
and that member above the edge: there was none, on that grid. In 3,420 random samples of units looked at once each, none had two clear peaks. So I would try to prove both, and not look for a counterexample.
Until then: `rise <= 0` settles nothing, and the fit has to beat `V(p_0)`.
