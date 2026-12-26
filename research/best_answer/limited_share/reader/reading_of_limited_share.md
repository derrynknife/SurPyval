# A reading of docs/proofs/limited_share.rst (84a066db), and what it leaves open that can be closed

By hand; no sample is used here. Theorems 1 to 7 and both lemmas are proven as written, on what they take from the first page
(its Theorems 1, 2, 5, 6 and Lemma 1, read again for this).

Theorem 6 is about exact weights with `W <= n_F`; the page says that this is assumed of rounded ones. See "The rounding of W" below.

## 1. No member is level with S where the code refuses (closes the third point of "What is not proven here")

`e_1 < ... < e_K` are the ends of the rows, `G_k` the share failed by `e_k`; the *cells* are `(-inf, e_1], (e_1, e_2], ..., (e_K, inf]` with "never" in the last; `q_0, ..., q_K >= 0` are their masses, with the sum 1. Every row is a set of
neighbouring cells, and its probability `P_i` is the sum of their masses (a failed row from `e_a` to `e_b`: the cells between; a running one at `e_a`: those after it). `n` is the total weight.

**Theorem A.** *Let no failed row be exact, some row be a failed one, and let `S > -inf` be the highest log-likelihood of any choice of the masses `q` (what the code calls unbeaten). Let `(v, w)` be the best step at `e_m`, `e_m` the earliest end of a failed row.*

1. *With three ages or more (`K >= 3`) no member has a log-likelihood of `S` or more: there is no highest point.*
2. *With `K = 2`, some member has it exactly when `m = 1` and `0 < v < w < 1`, and with `K = 1` exactly when `v < 1`. Then a whole curve of members has.*

*Proof.* No member is above `S`, as its shares are one choice of `q`. Suppose that one is level. The log-likelihood is a sum of strictly concave functions of the `P_i`, which are linear in `q`; two best choices with a different `P_i` would have a better one halfway.
So the member has the same `P_i` as the best step. All its masses are above 0, as `0 < G_1 < ... < G_K < 1`. So it is a highest point of a concave function inside the simplex, and the slopes `s_c = sum over the rows that hold cell c of n_i / P_i` are the same at every cell.
Between the two cells on either side of `e_k` that sum gains the rows that start at `e_k` and loses those that end there. So

    (*)  at every e_k,   sum of n_i / P_i over the rows that start at e_k  =  the same over those that end there.

Every `e_k` is an end of some row, so both sides are above 0: at every age some row starts and some failed row ends. No failed row ends before `e_m`, so `m = 1`. As `S > -inf`, no failed row starts after `e_1` (Lemma 1 of the page). So at each
`e_k`, `k >= 2`, the rows that start are running ones, and there is one: its `P_i` is `1 - G_k` in the member and `1 - w` in the step. So `G_k = w` for every `k >= 2`. As `G_2 < G_3`, `K <= 2`. That is 1.

Let `K = 2`. A level member has `m = 1`; the failed rows that end at `e_1` have `P = G_1 = v`, and `G_2 = w` as shown, so `0 < v < w < 1`. The other way round, with `m = 1` and those shares take any `p` with `w < p < 1`: `b > 0` and `a` with `Phi(b e_1 - a) = v/p` and `Phi(b e_2 - a) = w/p` exist, one pair for each `p`, and that member is level.
Let `K = 1`. Then `m = 1`, no row says anything of what comes after `e_1`, and the best is at `G_1 = v`. A member has `G_1 < 1`, and any number in `(0, 1)` is one of a curve of them. []

**"Unbeaten" is a check with a proof too.** For any masses `q`, with `P_i` of the best step and `P_i(q)`, `sum n_i log(P_i(q)/P_i) <= sum n_i (P_i(q)/P_i - 1) = sum_c q_c s_c - n <= max_c s_c - n`. So `S` is the best of all choices exactly when no cell has `s_c > n`. (If one has, a little mass moved there gains, as the masses of
the step cannot all have `s_c > n`: `sum q_c s_c = n` at the step.) The code allows `max s_c - n <= 1e-9 max(1, |S|)`: so a refusal says that no member is above `S` by more than that. For counts the exact comparison could be made; for the theorem "none" the allowance is an assumption about rounding and is to be named.

## 2. The Gamma and the Beta with a limited share

**Theorem B.** *Let some failed row be an exact failure. There is a highest point if and only if no single age explains every failed row. If none is exact, but some failed row is a range with both ends inside the support, there is one if no single age explains every failed row.*

*Proof.* `C`, the log-likelihood of the failed rows alone with `p = 1`, goes to `-inf` along every sequence that leaves the compact sets of the parameters: "existence_gamma_and_beta.md", the first half of the proof of (i). (A failed row whose range ends where the support does is, in `C`, the row of a unit running at its start.)
The first half of the page's proof of Theorem 1 uses nothing else. For the second, hold `p = 1/2` and let laws gather at the age `t`, which is that of the exact failure, with `F(t) = 1/2`. The density at `t` grows without end; every other failed row tends to at least a quarter, or grows; a running row is at least `1/2`. []

So the condition of the two rows "Gamma, Beta" (and "... with units found failed or intervals", with an exact failure) can name a theorem.

**What the code does with it is not that for one kind of row.** A Beta's unit that failed between `l` and 1 is a *failed* row: it needs the share. `_maximum_exists.failure_ranges` gives a range that reaches the end of the support no end, and `_limited_share` takes every row with no end for a running one. So on failures at 0.5 and 0.5 and one in (0.7, 1] it refuses
(the age 0.5 "explains every unit that failed"), though Theorem B gives a highest point; with no running unit `p = 1` is best, and it is that of the Beta without a share on 0.5, 0.5 and a unit running at 0.7: 7.7515, 5.3521.

## 3. The rounding of W (closes "believed, and not proven" after Theorem 6)

Let the code take `phi_1` so low that the computed sum is at most `n_F (1 - d)`, `d` more than the relative error of adding up the weights (`1e-12` is ample below some thousand rows). Then the exact sum of the *computed* weights is at most `n_F`. That is all that is needed: a weight that is not quite the slope of
the tangent at `(theta-hat, phi_1)` is the slope of the tangent at a point a rounding error away, so the tangent still is above `h`, and touches within the square of that error. The price is about `d n_F |phi_1|`. The assumption that is left is only the one on the slopes of `U`.
