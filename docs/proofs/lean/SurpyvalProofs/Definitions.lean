import Mathlib

/-!
# What the theorems are about

The data, the Weibull and its log-likelihood, as in SurPyval. Every theorem on the Weibull in this
folder uses these definitions, so they are the part to compare with the package:

* a row is one line of `Weibull.fit(x, c, n, tl, tr)`, with the censoring codes `c = 0, 1, -1, 2` (there `n` is
  whole, and a weight is `w`; `x` is two ages where `c = 2`, and one without a second is `running` here);
* `alpha` is the scale and `beta` the shape, `S(x) = exp(-(x / alpha) ^ beta)`;
* `logLik` is `model.log_likelihood_at([alpha, beta])`.

Two habits of Lean matter here. `Real.log 0` is `0` and not minus infinity, and `x / 0` is `0`. So the
theorems ask for legal rows (`Row.Legal`), and `Row.seenChance_pos` and `Row.windowChance_pos` below
prove that no log of a legal row is taken of `0`.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The Weibull -/

/-- The chance to live longer than the age `x` (`Weibull.sf`). -/
noncomputable def surv (alpha beta x : ℝ) : ℝ := exp (-(x / alpha) ^ beta)

/-- The density at the age `x` (`Weibull.df`). -/
noncomputable def dens (alpha beta x : ℝ) : ℝ :=
  beta / alpha * (x / alpha) ^ (beta - 1) * exp (-(x / alpha) ^ beta)

/-- The chance to fail after the age `p` and by `q`. `q` is an age, or `⊤` for "no end". For an age `q`
it is `F(q) - F(p)`, the same number as `S(p) - S(q)`; without an end it is `S(p)`. -/
noncomputable def between (alpha beta p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => surv alpha beta p
  | (q : ℝ) => surv alpha beta p - surv alpha beta q

/-! ## The data -/

/-- What is known of one unit. -/
inductive Seen where
  /-- it failed at the age `x` (`c = 0`) -/
  | failedAt (x : ℝ)
  /-- it was still running at the age `x` (`c = 1`) -/
  | running (x : ℝ)
  /-- it was found failed at the age `x` (`c = -1`) -/
  | failedBy (x : ℝ)
  /-- it failed after the age `a` and by `b` (`c = 2`) -/
  | failedBetween (a b : ℝ)

/-- One row of the data: `n` units of which the same is known, each in the data only because it failed
after the age `l` and by `r`, its *window*. -/
structure Row where
  /-- what is known (`x` and `c`) -/
  seen : Seen
  /-- the start of the window (`tl`); `0` for a unit watched from the start -/
  l : ℝ
  /-- the end of the window (`tr`); `⊤` for a window without an end -/
  r : WithTop ℝ
  /-- how many units (`n`), or a weight; it need not be a whole number -/
  n : ℝ

/-- The rows that make sense: a weight above `0`, and ages in the window. A failure at a known age comes
after the start of its window, and may be at its end. A legal row may say nothing: a unit still running at the
age it came in, or a range that is the whole window, adds `0`. -/
def Row.Legal (row : Row) : Prop :=
  0 < row.n ∧ 0 ≤ row.l ∧
    match row.seen with
    | .failedAt x => row.l < x ∧ (x : WithTop ℝ) ≤ row.r
    | .running x => row.l ≤ x ∧ (x : WithTop ℝ) < row.r
    | .failedBy x => row.l < x ∧ (x : WithTop ℝ) ≤ row.r
    | .failedBetween a b => row.l ≤ a ∧ a < b ∧ (b : WithTop ℝ) ≤ row.r

/-! ## The log-likelihood -/

/-- The chance of what is known of a unit, the density for a failure at a known age. A unit still
running fails by the end of its window, and one found failed failed after the start of it. -/
noncomputable def Row.seenChance (alpha beta : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => dens alpha beta x
  | .running x => between alpha beta x row.r
  | .failedBy x => between alpha beta row.l x
  | .failedBetween a b => between alpha beta a b

/-- The chance of its window. -/
noncomputable def Row.windowChance (alpha beta : ℝ) (row : Row) : ℝ :=
  between alpha beta row.l row.r

/-- What a row adds to the log-likelihood: the log of the chance of what is known, given the window. -/
noncomputable def Row.logLik (alpha beta : ℝ) (row : Row) : ℝ :=
  row.n * (log (row.seenChance alpha beta) - log (row.windowChance alpha beta))

/-- The log-likelihood of the data. -/
noncomputable def logLik (rows : List Row) (alpha beta : ℝ) : ℝ :=
  (rows.map (Row.logLik alpha beta)).sum

/-! ## Peaks -/

/-- `(alpha, beta)` is a *top*: near it, in both parameters at once, no point is higher. A level stretch
consists of tops. -/
def IsTop (rows : List Row) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧
    ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), logLik rows p.1 p.2 ≤ logLik rows alpha beta

/-- `(alpha, beta)` is a *peak*: near it every other point is lower. -/
def IsPeak (rows : List Row) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧
    ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), p ≠ (alpha, beta) → logLik rows p.1 p.2 < logLik rows alpha beta

/-- `(alpha, beta)` is a *best answer*: no Weibull is higher. -/
def IsBest (rows : List Row) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧
    ∀ a b : ℝ, 0 < a → 0 < b → logLik rows a b ≤ logLik rows alpha beta

/-- One age `t` *explains* a row: what is known starts by `t` if it starts later than its window, and
ends at `t` or later if it ends sooner than its window. (So a failure at the end of its own window is explained
by every later `t`: with all failures at `t`, those that its window lets through are at its end.) -/
def Row.ExplainedBy (t : ℝ) (row : Row) : Prop :=
  match row.seen with
  | .failedAt x => x ≤ t ∧ ((x : WithTop ℝ) < row.r → t ≤ x)
  | .running x => row.l < x → x ≤ t
  | .failedBy x => (x : WithTop ℝ) < row.r → t ≤ x
  | .failedBetween a b => (row.l < a → a ≤ t) ∧ ((b : WithTop ℝ) < row.r → t ≤ b)

/-- One age explains every row. -/
def OneAgeExplains (rows : List Row) : Prop := ∃ t : ℝ, 0 < t ∧ ∀ row ∈ rows, row.ExplainedBy t

/-! ## Checks of the definitions -/

/-- Between two ages the chance is the difference of the shares failed. -/
lemma between_eq_ff (alpha beta p q : ℝ) :
    between alpha beta p (q : WithTop ℝ) = (1 - surv alpha beta q) - (1 - surv alpha beta p) := by
  simp only [between]; ring

/-- Everything lives longer than the age `0`: a window from `0` without an end takes nothing away. -/
lemma surv_zero {alpha beta : ℝ} (hb : 0 < beta) : surv alpha beta 0 = 1 := by
  simp [surv, zero_rpow hb.ne']

lemma window_from_zero {alpha beta : ℝ} (hb : 0 < beta) : between alpha beta 0 ⊤ = 1 :=
  surv_zero hb

lemma surv_lt {alpha beta p q : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hp : 0 ≤ p) (hpq : p < q) :
    surv alpha beta q < surv alpha beta p := by
  unfold surv
  have : (p / alpha) ^ beta < (q / alpha) ^ beta :=
    rpow_lt_rpow (by positivity) (by gcongr) hb
  gcongr

lemma between_pos {alpha beta p : ℝ} {q : WithTop ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hp : 0 ≤ p)
    (hpq : (p : WithTop ℝ) < q) : 0 < between alpha beta p q := by
  induction q with
  | top => exact exp_pos _
  | coe q => exact sub_pos.mpr (surv_lt ha hb hp (WithTop.coe_lt_coe.mp hpq))

lemma dens_pos {alpha beta x : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hx : 0 < x) :
    0 < dens alpha beta x := by
  unfold dens; positivity

/-- The window of a legal row has a chance above `0`. -/
lemma Row.windowChance_pos {row : Row} (h : row.Legal) {alpha beta : ℝ} (ha : 0 < alpha)
    (hb : 0 < beta) : 0 < row.windowChance alpha beta := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hl, h⟩ := h
  refine between_pos ha hb hl ?_
  cases seen with
  | failedAt x => exact lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.1) h.2
  | running x => exact lt_of_le_of_lt (WithTop.coe_le_coe.mpr h.1) h.2
  | failedBy x => exact lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.1) h.2
  | failedBetween a b =>
    exact lt_of_lt_of_le (WithTop.coe_lt_coe.mpr (lt_of_le_of_lt h.1 h.2.1)) h.2.2

/-- What is known of a legal row has a chance above `0`. -/
lemma Row.seenChance_pos {row : Row} (h : row.Legal) {alpha beta : ℝ} (ha : 0 < alpha)
    (hb : 0 < beta) : 0 < row.seenChance alpha beta := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hl, h⟩ := h
  cases seen with
  | failedAt x => exact dens_pos ha hb (lt_of_le_of_lt hl h.1)
  | running x => exact between_pos ha hb (le_trans hl h.1) h.2
  | failedBy x => exact between_pos ha hb hl (WithTop.coe_lt_coe.mpr h.1)
  | failedBetween a b => exact between_pos ha hb (le_trans hl h.1) (WithTop.coe_lt_coe.mpr h.2.1)

end Surpyval

#print axioms Surpyval.Row.seenChance_pos
#print axioms Surpyval.Row.windowChance_pos
