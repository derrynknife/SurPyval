# The covering theorem, proven by hand

What `surpyval/utils/box_proof.py` rests on, written out by a reader of it at
911d4015. No sample is used below. The last section says which steps the
module's own text has, and which it leaves out.

## Setting

`R` is a product of closed bounded intervals in `d` parameters, and `L` a
function on `R` with values in `[-inf, inf)`, given by a formula. (Where the
formula divides by a quantity that is 0, or adds `inf` and `-inf`, `L` is not defined, and "every point"
below is every point where it is.) `e_i` is the unit step in parameter `i`.

**What is enclosed.** For a closed box `B` in `R` the code works out numbers with

- (E0) `L(x) <= U(B)` for every `x` in `B`;
- (E1) `dL/dx_i` at `x` is in a range `G_i(B)`, for every `x` in `B` where `L`
  is finite;
- (E2) if the ranges of the second derivatives over `B` are all finite, `L` is
  finite and twice continuously differentiable on `B`, and they hold them.

## Lemma 1 (enclosures)

*Let every operation and function used have these properties: given ranges
that hold its arguments' values and derivatives, it returns ranges that hold
its own; and it returns no bound on a derivative where the derivative fails to
exist or to be continuous. Then (E0) to (E2) hold for the whole formula.*

**Proof.** By induction on the number of operations. A parameter itself has the
range of the box, the slope 1 and no second derivative. For a sum, a product and
a function of one or more quantities the derivatives are given by the sum, product
and chain rules, which are sums of products of numbers that the ranges hold.
Rounding: the exact result of `+ - * /` lies between the two neighbours of the
rounded one, and the ranges take those. []

So what is left to prove is one statement for each function. For the elementary
ones it is monotonicity, and the trust in numpy's four functions. For the others
see Lemma 5.

## Lemma 2 (a box is done)

*Let `c` be the centre of `B`, `r_i` its half widths, `p` any point of `B`, and
(E2) finite. Let `m >= 0` be such that `v' H v <= m sum (v_i / r_i)^2` for every
`v` and every matrix `H` within the ranges of the second derivatives. Then on `B`*

    L(x) <= U(B),
    L(x) <= L(c) + sum_i max|G_i| r_i,
    L(x) <= L(p) + sum_i max over x_i of [ g_i (x_i - p_i) + (m/2) ((x_i - p_i)/r_i)^2 ],

*with `g` the slope at `p`.*

**Proof.** The first is (E0). `B` is convex, so the segment from `c` or `p` to `x` is
in it. The second is the mean value theorem along the segment. The third is
Taylor's theorem along it: with `v = x - p`, `L(x) = L(p) + g'v + v'Hv/2`, `H` the
second derivative at a point of the segment. Each parameter's bracket is convex in
`x_i`, so its maximum is at an end of the interval. []

**The number `m`.** Put `M_ij = r_i H_ij r_j`, so that `v'Hv = w'Mw` with `w_i = v_i /
r_i`. For an orthogonal `V`, the largest eigenvalue of `M` is that of `V'MV`, and by
Gershgorin's theorem at most the largest over the rows of the diagonal entry plus the
others' absolute values. The code's `V` is orthogonal to 1e-12, which changes
`|V^-1 w|^2` by a relative amount below 1e-11: that is added.

## Theorem 1 (covering)

*Let `P` be a closed box (possibly empty) and let `R` less `P` be covered by finitely
many closed boxes, each obtained from the first ones by these moves:*

- *halve: a box is replaced by two whose union it is;*
- *face: if `G_i(B)` is above 0 (below 0) and `B` reaches the upper (lower) end of
  `R` in `i`, `B` is replaced by its face there;*
- *done: a box with a ceiling from Lemma 2 at most `K` is put aside;*
- *drop: if `U(B) < inf`, `G_i(B)` is above 0 (below 0), and `B` does not reach that
  end of `R`, `B` is put aside.*

*Suppose that along each line in direction `i` on which `G_i(B)` has a sign, `L`
is continuous as a function to `[-inf, inf)` and differentiable where it is finite. If
no box is left, then*

    L(x) <= max(K, sup of L over P)   for every x in R.

*If no box was dropped, `L <= K` on all of `R` outside `P`.*

**Step 1 (a signed slope).** Let `G_i(B)` be at or above `s > 0`, and let `x` and
`x + h e_i` be in `B`, `h > 0`, `L(x) > -inf`. Then `L(x + h e_i) >= L(x) + s h`.
On the segment let `t` be the first place where `L` is `-inf`, if there is one. Before
it `L` is differentiable with a slope of at least `s`, so it stays at or above
`L(x)`; by continuity it does at `t` too: a contradiction. So `L` is finite on the
segment, and the mean value theorem gives the claim. The same downwards for
`G_i <= -s`.

**Step 2 (halve and face).** Halving loses no point. By step 1 every point of `B` is
at or below the point of the face on the same line, so a bound on the face is one on
`B`. This proves the last sentence of the theorem.

**Step 3 (drop).** *(An earlier version chose the next box among the final ones. Another reader found the gap: once a box has been replaced by its face, the final boxes need not hold the points just beyond a neighbour's face. This version keeps every box, and goes down through the faces.)*

Think of the boxes as a tree. A box that is not halved is an *end box*: done, dropped, or *faced* (replaced by its face, which starts a tree of its own). The first boxes cover `R` less `P`, halving loses no point, so

- (T) the end boxes of the first trees cover `R` less `P`, and the end boxes of a face's tree cover that face. All are closed, and there are finitely many.

Let `S` be the supremum of `L` over `R`, and suppose `S > K` and `S > sup over P`. `S < inf`: each end box has a finite `U`, a ceiling, or a face that is no lower (step 1), and so on down. Take `x_n` in `R` with `L(x_n)` rising to `S` and tending to a point `z` (`R` is compact). For large `n`, `L(x_n)` is finite and above
`K` and the supremum over `P`, so `x_n` is not in `P` nor in a done box. This stays true of every point below, as `L` never falls.

*(a) Let `B` be a box that holds the `x_n` for infinitely many `n`, and on which `L` rises in `i`. Then `z` is on its upper face in `i`.* If not, `x_n` can be moved up in `i` by a fixed length `q > 0` inside `B`, for all large `n`, and `L` is then at least `L(x_n) + s q`, above `S` for large `n`: a contradiction. The same downwards.
*So replace the coordinate `i` of `x_n` by that of `z`:* the new points are in `B`, `L` has not fallen, they tend to `z`. They are also in every box that held the old ones: that is a product of intervals that holds `x_n` and `z`, and each coordinate of a new point is that of one or the other.

*The state.* A set `D` of directions, each with a side (up or down), such that for each `i` in `D`: some earlier box that holds all the points has a slope in `i` that points to that side; the coordinate `i` of every `x_n` is `z_i`; and `z_i` is not the end of `R` on that side. At the start `D` is empty. Let `x_n(u)` be `x_n` moved by `u > 0` to its side in every direction of `D`.

*(b) One round adds a direction to `D`.* The ends of all boxes, of `P` and of `R` in each direction are finitely many numbers. Take `u_0` below the gap from `z_i` to the next of them on its side, for each `i` in `D`. A closed box that holds `x_n(u)` for one `u` in `(0, u_0)` holds it for every `u` in `[0, u_0]`, `x_n` itself included. `x_n(u)` is in `R`, and not in `P`, as `x_n`
is not. So by (T) some end box `B` of the first trees holds `x_n(u)`, `0 <= u <= u_0`, for infinitely many `n`; keep those `n`. `B` holds `x_n`, so it is not done.

*No direction `i` of `D` is the one that `B` is faced or dropped for.* If its slope pointed to the same side, `z` would be on that face of `B` by (a), but `B` holds points beyond `z_i`. If to the other, the slope of `L` at `x_n`, where `L` is finite, would have two signs, by `B` and by the earlier box.

*If `B` is faced, for `j`,* `z` is on that face by (a). Move the `x_n` to it: then the `x_n(u)` are on it too, as `j` is not in `D`. By (T) an end box of the face's tree holds them, for infinitely many `n`. Go on with that one: it is not done, and the argument above holds of it for `D`. It is not faced or dropped for `j` again: it has no width in `j` and lies at the end of `R` to which `L` rises, so a move for `j` could only
be a drop towards the other end, and the slope in `j` at `x_n` would have two signs. So this happens for each direction once at most, and after at most `d` faces the end box is dropped, for some `i`, not in `D`. Then `z` is on its face in `i` by (a), and that is not at the end of `R`, by the rule for a drop. Move the `x_n` to it. `D` with `i`, on that side, is a state as asked: the earlier boxes still hold the points.

*(c)* After at most `d` rounds `D` holds every direction, and the next end box cannot be faced or dropped for any, nor be done. So `S > max(K, sup over P)` is impossible. []

**The maximum need not be attained** for this. If `L` is continuous to `[-inf, inf)`, one
can take a highest point `z` of `R` itself, and step 3 is two lines: `z` cannot be in a
dropped box, inside or on the far face, as the slope there is not 0.

**Where the supposition holds.** Step 1 asks that `L` does not jump against a signed slope along a line in `i`. Step 3 (b) asks besides that two boxes that hold a point do not have slopes of opposite signs in the same `i`, also where `L` is finite there and has no slope. All functions of `enclosures` are smooth inside their domains and `-inf`, or without an upper bound, beyond, but for three. For each it is enough that
*every* box that holds the point has a slope whose range reaches the same infinity, in each `i` along which there is a jump: then no box there has a sign against the jump (step 1), and no two have opposite signs (step 3).

- *0 times infinity* (`w log v` at `w = v = 0`): the product is not defined there, or 0 by a rule, and is `-inf` for `v = 0`, `w > 0`. At `v = 0` every box in which `w` moves has a slope that reaches the same infinity. (To refuse a sign there is more than is needed, and enough.)
- *`1/x`:* over a box that holds `x = 0` the slope has no bound in any parameter that `x` depends on, on either side, so there is no sign there; in the other parameters `x` does not move.
- *`x^p` at `x = 0`:* as a function of `p` it is `inf`, 1, 0 for `p` below, at and above 0. At `p = 0` it is finite and has no slope in `p`, so (E1) says nothing of that point. Every box that holds it has a range of the slope in `p` that reaches `-inf` with a factor above 0, and `inf` with one below: the same for all of them. If the factor is 0 there, the term is 0 along `p`, and (E1) holds.
  (At `p = 1`, `x = 0` its slopes have a bound and are not continuous: (E2) has to be refused there, as Lemma 1 asks.)

`L` is also not defined where a formula adds `inf` and `-inf`, as `logaddexp(a, b) = b + softplus(a - b)` does at `b = -inf` (a weight of 0). The incomplete functions of `enclosures_special.py` (`P(a, x)` jumps at `a = x = 0`) are **not** covered by this paragraph.

## Theorem 2 (the peak)

*Let `t = f + S u` with `S` invertible, `B` a box round `f`, and `|S'H(t)S + I| <= e < 1`
in the norm for every `t` in `B`. Let `g` be the slope of `L` in `u` at `f`. Then in `B`*

    L(f + S u) <= L(f) + |g||u| - (1 - e)|u|^2 / 2,

*so `L <= L(f) + |g|^2 / (2(1 - e))` there, and `L` is strictly concave on `B`. If the ball `|u| <= 2|g| / (1 - e)`
is inside `B`, `B` holds exactly one highest point, and it is in the ball.*

**Proof.** Taylor's theorem along the segment from `f`, as in Lemma 2, with
`u'S'HSu <= -(1 - e)|u|^2`. The right side is largest at `|u| = |g|/(1 - e)`. Beyond the
ball it is below `L(f)`. The ball is compact and `L` continuous on it, so it has a highest
point, at or above `L(f)`, and nothing in `B` outside the ball is as high. Two highest points
contradict strict concavity. The norm is at most the root of the sum of the squares of the
entries. `S` is invertible, as `S'HS` is. []

*With a parameter at an end of its space:* if the slope off the end is below 0 over `B`, by
step 1 every point of `B` is below the one on the end, and strictly unless it is on it. Then the theorem
in the others.

## Theorem 3 (the whole parameter space)

*Let `T` be the parameter space, `R` a part of it, `L <= O` on `T` outside `R`, `f` in `R`, `P`
the box of Theorem 2 with gap `q`, and `K >= L(f)`. If Theorem 1 ends with every ceiling at most `C <= K`,
then `L <= max(L(f) + q, C, O)` on `T`. If also `C < L(f)` and `O <= L(f)`, there is a highest point,
and if `O < L(f)` and the ball of Theorem 2 is inside `P`, there is only one.*

**Proof.** The first is Theorem 1 with `C` for `K`, Theorem 2 and the bound `O`. If `C < L(f)`, then by Theorem 1
used with `C` for `K` the supremum over `R` is that over `P` and `R`, a compact set on which `L` is continuous: it is
attained, and it is at least `O`. Every highest point in `R` is in `P`: at another one, in a
dropped box, `L` would rise further inside `R`. In `P` there is only one. []

`O` is the model's own theorem. Without one, nothing is said of the whole parameter space.

## Lemma 5 (the shape of the functions)

Each range over an interval is taken from its ends, which needs the function to rise or
fall, or its turning point to be known.

- `log1p_ratio`, `exp_ratio`, digamma, trigamma: averages or integrals of functions that
  keep their sign, so each derivative has one sign.
- `log1mexp`, `softplus`, `expit`: elementary.
- **A cut-off law.** *Let `W` have a log-concave density and `V(z)` be the variance of `W` given
  `W < z`. Then `V` does not fall as `z` rises.* **Proof.** With `m(z)` the mean and `r(z) >= 0` the density at
  `z` over the probability below it, `V' = r [(z - m)^2 - V]`. `D = z - W` given `W < z`
  has a log-concave density on `(0, inf)`, so its survival function `F` is log-concave and its mean residual life
  does not rise. So `E D^2 = 2 int F(x) (mean residual life at x) dx <= 2 (E D)^2`, and `V = Var D <= (E D)^2 =
  (z - m)^2`. []
  This gives two claims that the modules only state: the second derivative of `log Phi`, which is `V - 1`, only rises;
  and the variance of `log t` under a cut-off gamma law is at most that of the whole one (`log t` has the density
  `exp(a w - e^w)`, log-concave).
- **Corners of the incomplete functions.** If the ratio of two densities rises with `t`, the mean of a rising function is
  at least as large under the first (the covariance of two rising functions is not below 0). In `a`, the ratio is
  a power of `t`; in `b`, of `1 - t`; for the cut, 0 beyond it. The means are of functions that only fall or only rise
  and do not depend on the arguments but through the fixed `X`, or, for the gamma law, of `w = log(x/t)`, whose
  density `exp(-a w - x e^-w)` has the ratio `exp(-(x' - x) e^-w)`, which rises.
- Laplace's continued fraction and Stirling's series lie in turn above and below their limits: classical.
- The quadrature's error: the theorem cited in `enclosures_special.py`, applied right.

## What the module's text has and what it leaves out

| Step | In the text at 911d4015 |
|---|---|
| Lemma 1 | said, not proven |
| Lemma 2, `m` | proven, in short |
| Theorem 1 for a continuous `L` | proven but for one case: the highest point on the far face of a dropped box |
| Theorem 1 where `L` can jump | **not proven**: the text argues from a highest point, and point 5 of its list says that there may be none |
| Theorem 2 | proven |
| Theorem 3 | proven, in pieces |
| Lemma 5, cut-off variance | **stated without a proof or a source**, in both modules |
| Lemma 5, the rest | proven or cited, but for Stirling's series and the continued fraction, which are named without a source |

Assumed, and not mathematics: the processor rounds `+ - * /` to the nearest number, and
numpy's `exp`, `expm1`, `log` and `log1p` are within 8 units in the last place.
