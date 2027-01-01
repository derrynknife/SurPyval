import SurpyvalProofs.MeasureWindowCells

/-!
# Units seen through windows: the Gumbel and the GumbelLEV

Theorem 35, part 1, and Theorem 36, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for the two families of extreme
values: the Gumbel, `F y = 1 - exp (-exp ((y - μ) / σ))`, and the GumbelLEV, `F y = exp (-exp (-(y - μ) / σ))`, both with any `μ` and a `σ` above 0.

A plotted point `i` has an age `x i`, which can be any real number, a weight `w i` above 0, a plotted chance `p i` from 0 to 1, and a window `(a i, b i]` with
`a i < x i < b i`. A window without a start has `a i = ⊥`, minus infinity, and one without an end `b i = ⊤`, infinity (`Ages`). The law's chance at `i` is given the
window, `(F (x i) - F (a i)) / (F (b i) - F (a i))` with `F ⊥ = 0` and `F ⊤ = 1` (`chanceIn`), and the measure is `Σ w i (chanceIn i - p i) ^ 2` (`gumbelSquares`,
`levSquares`), to be made small.

**Both are Weibulls.** The Gumbel `(μ, σ)` is the Weibull with the scale `exp μ` and the shape `1 / σ` at the ages `exp x i`, where a window without a start has the start 0.
The GumbelLEV `(μ, σ)` is the Gumbel `(-μ, σ)` at the ages `-x i`, in the windows `[-b i, -a i)`, with `1 - p i` for `p i`. (These laws have no mass at a single age, so that it
does not matter which end a window holds.)

* `gumbel_squares`, `lev_squares`: the sums of squares agree, member for member, and `gumbel_least`, `lev_least`: so do the best answers.
* `gumbel_units`: nor does it matter in what units the ages are, and where they begin.
* `IsGumbelLimit` and `IsLevLimit` list the limit laws on the scale of the ages themselves, as the page has them. `gumbel_closure`, `lev_closure`: the lists are exactly
  right. The laws that members come as near to as one likes, at the points, are the members themselves and these, and no others.
* `gumbel_least_iff`, `lev_least_iff` (Theorem 35, part 1): there is a best answer if and only if some member is no worse than every limit law.
* `gumbel_lowest_exists`, `lev_lowest_exists`: of the members and the limit laws together one is always the lowest. `gumbel_none_of_limit`, `lev_none_of_limit`: a limit
  law that is better than every member leaves no best answer.
* `gumbel_fit_by_cells`, `gumbel_best_by_cells`, `gumbel_none_by_cells` and the same with `lev` (Theorem 36, part 3): what rectangles that cover all members prove of a
  fit. The rectangles are those of `MeasureWindowCells.lean`, for the Weibull's points (`start`, `exp`, `finish`).

**Taken as known**, as in `MeasureWindowCells.lean`: that the numbers `A₁`, `A₂` and `B` by which a rectangle is settled bound the second derivatives over it, and in the
two theorems `none_by_cells` that the sum of squares is above that of the limit in the part left out; the package works these out. All of it is about exact numbers. A
bound on the rounding is not proven.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowGumbel

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells

set_option linter.unusedSectionVars false

/-! ## The laws and the points -/

/-- A Gumbel's chance of failure by the age `y`, which can be any real number. -/
noncomputable def gumbel (μ σ y : ℝ) : ℝ := 1 - exp (-exp ((y - μ) / σ))

/-- A GumbelLEV's chance of failure by the age `y`. -/
noncomputable def gumbelLEV (μ σ y : ℝ) : ℝ := exp (-exp (-(y - μ) / σ))

/-- The chance by the start of a window: 0 for a window without a start, `⊥`. -/
noncomputable def atStart (F : ℝ → ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (a : ℝ) => F a

/-- The chance by the end of a window: 1 for a window without an end, `⊤`. -/
noncomputable def atEnd (F : ℝ → ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (b : ℝ) => F b

/-- The chance of failure by the age `x` given the window `(a, b]`, for any law `F`: `(F x - F a) / (F b - F a)`. -/
noncomputable def chanceIn (F : ℝ → ℝ) (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ) : ℝ := (F x - atStart F a) / (atEnd F b - atStart F a)

/-- The start of a window on the scale of `exp y`: 0 for none. -/
noncomputable def start : WithBot ℝ → ℝ
  | ⊥ => 0
  | (a : ℝ) => exp a

/-- The end of a window on the scale of `exp y`: infinite for none. -/
noncomputable def finish : WithTop ℝ → WithTop ℝ
  | ⊤ => ⊤
  | (b : ℝ) => (exp b : ℝ)

/-- The start of a window turned round: `-b` for the end `b`, and none for none. -/
def turnEnd : WithTop ℝ → WithBot ℝ
  | ⊤ => ⊥
  | (b : ℝ) => ((-b : ℝ) : WithBot ℝ)

/-- The end of a window turned round: `-a` for the start `a`, and none for none. -/
def turnStart : WithBot ℝ → WithTop ℝ
  | ⊥ => ⊤
  | (a : ℝ) => ((-a : ℝ) : WithTop ℝ)

/-- The start of a window from `l` on, in units of `c`. -/
noncomputable def startIn (l c : ℝ) : WithBot ℝ → WithBot ℝ
  | ⊥ => ⊥
  | (a : ℝ) => (((a - l) / c : ℝ) : WithBot ℝ)

/-- The end of a window from `l` on, in units of `c`. -/
noncomputable def endIn (l c : ℝ) : WithTop ℝ → WithTop ℝ
  | ⊤ => ⊤
  | (b : ℝ) => (((b - l) / c : ℝ) : WithTop ℝ)

lemma start_nonneg (a : WithBot ℝ) : 0 ≤ start a := by
  induction a using WithBot.recBotCoe with
  | bot => exact le_rfl
  | coe a => exact (exp_pos a).le

lemma start_lt {a : WithBot ℝ} {x : ℝ} (h : a < x) : start a < exp x := by
  induction a using WithBot.recBotCoe with
  | bot => exact exp_pos x
  | coe a => exact exp_lt_exp.mpr (WithBot.coe_lt_coe.mp h)

lemma start_le {A a : WithBot ℝ} (h : A ≤ a) : start A ≤ start a := by
  induction A using WithBot.recBotCoe with
  | bot => exact start_nonneg a
  | coe A =>
    induction a using WithBot.recBotCoe with
    | bot => exact absurd h (by simp)
    | coe a => exact exp_le_exp.mpr (WithBot.coe_le_coe.mp h)

lemma lt_finish {b : WithTop ℝ} {x : ℝ} (h : (x : WithTop ℝ) < b) : ((exp x : ℝ) : WithTop ℝ) < finish b := by
  induction b using WithTop.recTopCoe with
  | top => exact WithTop.coe_lt_top _
  | coe b => exact WithTop.coe_lt_coe.mpr (exp_lt_exp.mpr (WithTop.coe_lt_coe.mp h))

lemma turnEnd_lt {b : WithTop ℝ} {x : ℝ} (h : (x : WithTop ℝ) < b) : turnEnd b < ((-x : ℝ) : WithBot ℝ) := by
  induction b using WithTop.recTopCoe with
  | top => exact WithBot.bot_lt_coe _
  | coe b => exact WithBot.coe_lt_coe.mpr (neg_lt_neg (WithTop.coe_lt_coe.mp h))

lemma lt_turnStart {a : WithBot ℝ} {x : ℝ} (h : a < (x : WithBot ℝ)) : ((-x : ℝ) : WithTop ℝ) < turnStart a := by
  induction a using WithBot.recBotCoe with
  | bot => exact WithTop.coe_lt_top _
  | coe a => exact WithTop.coe_lt_coe.mpr (neg_lt_neg (WithBot.coe_lt_coe.mp h))

section One

variable {μ σ x : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

/-- **The Gumbel is the Weibull at `exp y`.** -/
theorem gumbel_eq (μ σ y : ℝ) : gumbel μ σ y = weibull (exp μ) (1 / σ) (exp y) := by
  rw [gumbel, weibull, ← exp_sub, ← exp_mul, mul_one_div]

/-- **The GumbelLEV is the Gumbel the other way round.** -/
theorem lev_eq (μ σ y : ℝ) : gumbelLEV μ σ y = 1 - gumbel (-μ) σ (-y) := by
  have e : -(y - μ) / σ = (-y - -μ) / σ := by ring
  rw [gumbelLEV, gumbel, e]; ring

/-- The chance of a Gumbel given the window is that of the Weibull given the window on the scale of `exp y`. -/
lemma gumbel_given (hσ : 0 < σ) : chanceIn (gumbel μ σ) a x b = given (exp μ) (1 / σ) (start a) (exp x) (finish b) := by
  have s : atStart (gumbel μ σ) a = weibull (exp μ) (1 / σ) (start a) := by
    induction a using WithBot.recBotCoe with
    | bot => simp [atStart, start, weibull, zero_rpow (inv_pos.mpr hσ).ne']
    | coe a => exact gumbel_eq μ σ a
  have t : atEnd (gumbel μ σ) b = weibullBy (exp μ) (1 / σ) (finish b) := by
    induction b using WithTop.recTopCoe with
    | top => rfl
    | coe b => exact gumbel_eq μ σ b
  rw [chanceIn, given, s, t, gumbel_eq]

lemma gumbel_mem (hσ : 0 < σ) (ha : a < x) (hb : (x : WithTop ℝ) < b) : chanceIn (gumbel μ σ) a x b ∈ Ioo (0 : ℝ) 1 := by
  rw [gumbel_given hσ]
  exact given_mem (exp_pos μ) (one_div_pos.mpr hσ) (start_nonneg a) (start_lt ha) (lt_finish hb)

/-- The chance of a GumbelLEV given the window is 1 less that of the Gumbel given the window turned round. -/
lemma lev_given (hσ : 0 < σ) (ha : a < x) (hb : (x : WithTop ℝ) < b) :
    chanceIn (gumbelLEV μ σ) a x b = 1 - chanceIn (gumbel (-μ) σ) (turnEnd b) (-x) (turnStart a) := by
  have s : atStart (gumbelLEV μ σ) a = 1 - atEnd (gumbel (-μ) σ) (turnStart a) := by
    induction a using WithBot.recBotCoe with
    | bot => simp [atStart, atEnd, turnStart]
    | coe a => exact lev_eq μ σ a
  have t : atEnd (gumbelLEV μ σ) b = 1 - atStart (gumbel (-μ) σ) (turnEnd b) := by
    induction b using WithTop.recTopCoe with
    | top => simp [atStart, atEnd, turnEnd]
    | coe b => exact lev_eq μ σ b
  have k := (gumbel_mem (μ := -μ) hσ (turnEnd_lt hb) (lt_turnStart ha)).1
  rw [chanceIn] at k ⊢
  rw [chanceIn, s, t, lev_eq]
  have hne : atEnd (gumbel (-μ) σ) (turnStart a) - atStart (gumbel (-μ) σ) (turnEnd b) ≠ 0 := fun h => by rw [h, div_zero] at k; exact lt_irrefl _ k
  rw [eq_sub_iff_add_eq, show 1 - atStart (gumbel (-μ) σ) (turnEnd b) - (1 - atEnd (gumbel (-μ) σ) (turnStart a)) =
    atEnd (gumbel (-μ) σ) (turnStart a) - atStart (gumbel (-μ) σ) (turnEnd b) by ring, ← add_div, div_eq_one_iff_eq hne]
  ring

/-- An age in other units, from another beginning. -/
lemma gumbel_moved {c : ℝ} (l y : ℝ) (hc : 0 < c) : gumbel ((μ - l) / c) (σ / c) ((y - l) / c) = gumbel μ σ y := by
  rw [gumbel, gumbel, ← sub_div, div_div_div_cancel_right₀ hc.ne', sub_sub_sub_cancel_right]

lemma start_moved {c : ℝ} (l : ℝ) (hc : 0 < c) : atStart (gumbel ((μ - l) / c) (σ / c)) (startIn l c a) = atStart (gumbel μ σ) a := by
  induction a using WithBot.recBotCoe with
  | bot => change (0 : ℝ) = 0; rfl
  | coe a => exact gumbel_moved l a hc

lemma end_moved {c : ℝ} (l : ℝ) (hc : 0 < c) : atEnd (gumbel ((μ - l) / c) (σ / c)) (endIn l c b) = atEnd (gumbel μ σ) b := by
  induction b using WithTop.recTopCoe with
  | top => change (1 : ℝ) = 1; rfl
  | coe b => exact gumbel_moved l b hc

end One

/-! ## The limit laws on the scale of the ages -/

/-- **Gumbel: the even hazard**, `0 < l < ∞`: the chance `(1 - exp (-l (x - a))) / (1 - exp (-l (b - a)))`, `1 - exp (-l (x - a))` without an end, and 1 without a start. -/
noncomputable def even (l : ℝ) (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ) : ℝ :=
  match a, b with
  | ⊥, _ => 1
  | (a : ℝ), ⊤ => 1 - exp (-(l * (x - a)))
  | (a : ℝ), (b : ℝ) => (1 - exp (-(l * (x - a)))) / (1 - exp (-(l * (b - a))))

/-- **Gumbel: the even hazard with `l = 0`**: the chance `(x - a) / (b - a)`, and 0 without an end. For a point without a start it is 1 if it has an end, and `q` if it has
none: the page's `1 - exp (-h)`, one number for all of them. -/
noncomputable def flat (q : ℝ) (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ) : ℝ :=
  match a, b with
  | ⊥, ⊤ => q
  | ⊥, (_ : ℝ) => 1
  | (_ : ℝ), ⊤ => 0
  | (a : ℝ), (b : ℝ) => (x - a) / (b - a)

/-- **Gumbel: the power law**, `0 < β < ∞`: the chance `(exp (β x) - exp (β a)) / (exp (β b) - exp (β a))`, `exp (β x) / exp (β b)` without a start, and 0 without an
end. -/
noncomputable def power (β : ℝ) (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ) : ℝ :=
  match a, b with
  | _, ⊤ => 0
  | ⊥, (b : ℝ) => exp (β * x) / exp (β * b)
  | (a : ℝ), (b : ℝ) => (exp (β * x) - exp (β * a)) / (exp (β * b) - exp (β * a))

/-- **GumbelLEV: the even hazard the other way round**, `0 < l < ∞`: 1 less the chance `(1 - exp (-l (b - x))) / (1 - exp (-l (b - a)))`. Without a start that is
`exp (-l (b - x))`, and without an end 0. -/
noncomputable def levEven (l : ℝ) (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ) : ℝ :=
  match a, b with
  | _, ⊤ => 0
  | ⊥, (b : ℝ) => exp (-(l * (b - x)))
  | (a : ℝ), (b : ℝ) => 1 - (1 - exp (-(l * (b - x)))) / (1 - exp (-(l * (b - a))))

/-- **GumbelLEV: the same with `l = 0`**: the chance `(x - a) / (b - a)`, 1 without a start, and 0 without an end; for the points with neither one number `q` for all. (It
is the law `flat` of the Gumbel.) -/
noncomputable def levFlat (q : ℝ) (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ) : ℝ := flat q a x b

/-- **GumbelLEV: the power law the other way round**, `0 < β < ∞`: 1 less the chance `(exp (-β x) - exp (-β b)) / (exp (-β a) - exp (-β b))`. Without an end that is
`1 - exp (-β x) / exp (-β a)`, and without a start 1. -/
noncomputable def levPower (β : ℝ) (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ) : ℝ :=
  match a, b with
  | ⊥, _ => 1
  | (a : ℝ), ⊤ => 1 - exp (-(β * x)) / exp (-(β * a))
  | (a : ℝ), (b : ℝ) => 1 - (exp (-(β * x)) - exp (-(β * b))) / (exp (-(β * a)) - exp (-(β * b)))

section Limits

variable {l q β x : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

lemma even_is (hl : 0 < l) : evenHazard l (start a) (exp x) (finish b) = even l a x b := by
  have e : ∀ u v : ℝ, (exp u / exp v) ^ l = exp (-(l * (v - u))) := fun u v => by rw [← exp_sub, ← exp_mul]; congr 1; ring
  induction a using WithBot.recBotCoe with
  | bot => exact evenHazard_start hl _ _
  | coe a =>
    induction b using WithTop.recTopCoe with
    | top => simp only [evenHazard, start, finish, even, e]
    | coe b => simp only [evenHazard, start, finish, even, e]

lemma flat_is : evenZero q (start a) (exp x) (finish b) = flat q a x b := by
  have e : ∀ u v : ℝ, log (exp v / exp u) = v - u := fun u v => by rw [← exp_sub, log_exp]
  induction a using WithBot.recBotCoe with
  | bot =>
    induction b using WithTop.recTopCoe with
    | top => simp [evenZero, start, finish, flat]
    | coe b => simp [evenZero, start, finish, flat]
  | coe a =>
    induction b using WithTop.recTopCoe with
    | top => simp [evenZero, start, finish, flat, exp_ne_zero]
    | coe b => simp only [evenZero, start, finish, flat, exp_ne_zero, ite_false, e]

lemma power_is (hβ : 0 < β) : powerLaw β (start a) (exp x) (finish b) = power β a x b := by
  have e : ∀ u : ℝ, exp u ^ β = exp (β * u) := fun u => by rw [← exp_mul, mul_comm]
  induction b using WithTop.recTopCoe with
  | top => cases a <;> rfl
  | coe b =>
    induction a using WithBot.recBotCoe with
    | bot => simp only [powerLaw, start, finish, power, e, zero_rpow hβ.ne', sub_zero]
    | coe a => simp only [powerLaw, start, finish, power, e]

lemma step_is {t : ℝ} : step (exp t) q (exp x) = step t q x := by simp only [step, exp_lt_exp, exp_eq_exp]

lemma step_turned {t : ℝ} : 1 - step (-t) q (-x) = step t (1 - q) x := by
  rcases lt_trichotomy x t with h | h | h
  · simp [step, h, h.not_gt, h.ne]
  · simp [step, h]
  · simp [step, h, h.not_gt, h.ne']

lemma even_turned : 1 - even l (turnEnd b) (-x) (turnStart a) = levEven l a x b := by
  have e : ∀ u v : ℝ, -u - -v = v - u := fun u v => by ring
  induction b using WithTop.recTopCoe with
  | top => cases a <;> simp [even, levEven, turnEnd]
  | coe b =>
    induction a using WithBot.recBotCoe with
    | bot => simp only [even, levEven, turnEnd, turnStart, e, sub_sub_cancel]
    | coe a => simp only [even, levEven, turnEnd, turnStart, e]

lemma flat_turned (ha : a < x) (hb : (x : WithTop ℝ) < b) : 1 - flat q (turnEnd b) (-x) (turnStart a) = levFlat (1 - q) a x b := by
  have e : ∀ u v : ℝ, -u - -v = v - u := fun u v => by ring
  induction b using WithTop.recTopCoe with
  | top =>
    induction a using WithBot.recBotCoe with
    | bot => simp [flat, levFlat, turnEnd, turnStart]
    | coe a => exact sub_self (1 : ℝ)
  | coe b =>
    induction a using WithBot.recBotCoe with
    | bot => simp [flat, levFlat, turnEnd, turnStart]
    | coe a =>
      have h : b - a ≠ 0 := (sub_pos.mpr ((WithBot.coe_lt_coe.mp ha).trans (WithTop.coe_lt_coe.mp hb))).ne'
      simp only [flat, levFlat, turnEnd, turnStart, e]
      field_simp
      ring

lemma power_turned : 1 - power β (turnEnd b) (-x) (turnStart a) = levPower β a x b := by
  induction a using WithBot.recBotCoe with
  | bot => cases b <;> simp [power, levPower, turnStart]
  | coe a =>
    induction b using WithTop.recTopCoe with
    | top => simp only [power, levPower, turnEnd, turnStart, mul_neg]
    | coe b => simp only [power, levPower, turnEnd, turnStart, mul_neg]

end Limits

/-! ## The points, the members and the measures -/

variable {ι : Type*} [Fintype ι]

/-- What the plotted points are: the age `x i`, any real number, inside its window `(a i, b i]` and before the end of it, the plotted chance `p i`, and the weight `w i`.
A point without a start has `a i = ⊥`, and one without an end `b i = ⊤`. Nothing is asked of their order, and points can share an age. -/
structure Ages (w p : ι → ℝ) (a : ι → WithBot ℝ) (x : ι → ℝ) (b : ι → WithTop ℝ) : Prop where
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1
  after : ∀ i, a i < x i
  before : ∀ i, (x i : WithTop ℝ) < b i

/-- The sum of squares of the Gumbel `(μ, σ)`, to be made small. -/
noncomputable def gumbelSquares (w p : ι → ℝ) (a : ι → WithBot ℝ) (x : ι → ℝ) (b : ι → WithTop ℝ) (μ σ : ℝ) : ℝ :=
  ∑ i, w i * (chanceIn (gumbel μ σ) (a i) (x i) (b i) - p i) ^ 2

/-- The sum of squares of the GumbelLEV `(μ, σ)`. -/
noncomputable def levSquares (w p : ι → ℝ) (a : ι → WithBot ℝ) (x : ι → ℝ) (b : ι → WithTop ℝ) (μ σ : ℝ) : ℝ :=
  ∑ i, w i * (chanceIn (gumbelLEV μ σ) (a i) (x i) (b i) - p i) ^ 2

/-- A best answer of a family with the sums of squares `S (μ, σ)`: no member has a smaller one. -/
def Best (S : ℝ → ℝ → ℝ) (μ σ : ℝ) : Prop := 0 < σ ∧ ∀ μ' σ', 0 < σ' → S μ σ ≤ S μ' σ'

/-- The Gumbels, by their chances at the points. -/
def gumbels (a : ι → WithBot ℝ) (x : ι → ℝ) (b : ι → WithTop ℝ) : Set (ι → ℝ) := {F | ∃ μ σ, 0 < σ ∧ F = fun i => chanceIn (gumbel μ σ) (a i) (x i) (b i)}

/-- The GumbelLEVs, by their chances at the points. -/
def levs (a : ι → WithBot ℝ) (x : ι → ℝ) (b : ι → WithTop ℝ) : Set (ι → ℝ) := {F | ∃ μ σ, 0 < σ ∧ F = fun i => chanceIn (gumbelLEV μ σ) (a i) (x i) (b i)}

/-- **The limit laws of the Gumbel** (Theorem 35, part 1), by their chances at the points, on the scale of the ages.

* `zero` and `one`: 0 at every age, and 1 at every age (the step at an age after all of them, or before; the even hazard with an infinite `l`);
* `step`: 0 before an age `t`, one number `q` from 0 to 1 at it, and 1 after it;
* `even`: the even hazard with `0 < l < ∞`;
* `flat`: the same with `l = 0`, and one number `q = 1 - exp (-h)`, `0 ≤ h ≤ ∞`, for all points with neither a start nor an end;
* `power`: the power law with `0 < β < ∞`. -/
inductive IsGumbelLimit (a : ι → WithBot ℝ) (x : ι → ℝ) (b : ι → WithTop ℝ) : (ι → ℝ) → Prop
  | zero : IsGumbelLimit a x b fun _ => 0
  | one : IsGumbelLimit a x b fun _ => 1
  | step {t q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1) : IsGumbelLimit a x b fun i => step t q (x i)
  | even {l : ℝ} (hl : 0 < l) : IsGumbelLimit a x b fun i => even l (a i) (x i) (b i)
  | flat {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1) : IsGumbelLimit a x b fun i => flat q (a i) (x i) (b i)
  | power {β : ℝ} (hβ : 0 < β) : IsGumbelLimit a x b fun i => power β (a i) (x i) (b i)

/-- **The limit laws of the GumbelLEV**: the steps, and 1 less the others of the Gumbel with the ages turned round. -/
inductive IsLevLimit (a : ι → WithBot ℝ) (x : ι → ℝ) (b : ι → WithTop ℝ) : (ι → ℝ) → Prop
  | zero : IsLevLimit a x b fun _ => 0
  | one : IsLevLimit a x b fun _ => 1
  | step {t q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1) : IsLevLimit a x b fun i => step t q (x i)
  | even {l : ℝ} (hl : 0 < l) : IsLevLimit a x b fun i => levEven l (a i) (x i) (b i)
  | flat {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1) : IsLevLimit a x b fun i => levFlat q (a i) (x i) (b i)
  | power {β : ℝ} (hβ : 0 < β) : IsLevLimit a x b fun i => levPower β (a i) (x i) (b i)

variable {w p x : ι → ℝ} {a : ι → WithBot ℝ} {b : ι → WithTop ℝ} {μ σ : ℝ}

/-- The Gumbel's points as points of a Weibull: the ages are `exp x i`, and the windows from `start (a i)` to `finish (b i)`. -/
theorem weibull_points (hs : Ages w p a x b) : Points w p (fun i => start (a i)) (fun i => exp (x i)) fun i => finish (b i) :=
  ⟨hs.weight, hs.chance, fun _ => start_nonneg _, fun i => start_lt (hs.after i), fun i => lt_finish (hs.before i)⟩

/-- The GumbelLEV's points as points of a Gumbel: the ages are `-x i`, the windows `[-b i, -a i)`, and the plotted chances `1 - p i`. -/
theorem turned_points (hs : Ages w p a x b) : Ages w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) fun i => turnStart (a i) :=
  ⟨hs.weight, fun i => ⟨by linarith [(hs.chance i).2], by linarith [(hs.chance i).1]⟩, fun i => turnEnd_lt (hs.before i), fun i => lt_turnStart (hs.after i)⟩

/-! ## The sums of squares agree, member for member -/

/-- **The Gumbel is fitted as the Weibull of `exp y`.** The sum of squares of the Gumbel `(μ, σ)` is that of the Weibull with the scale `exp μ` and the shape `1 / σ`. -/
theorem gumbel_squares (hσ : 0 < σ) : gumbelSquares w p a x b μ σ =
    squares w p (fun i => start (a i)) (fun i => exp (x i)) (fun i => finish (b i)) (exp μ) (1 / σ) :=
  Finset.sum_congr rfl fun i _ => by rw [gumbel_given hσ]

/-- **The GumbelLEV is fitted as the Gumbel of `-y`.** The sum of squares of the GumbelLEV `(μ, σ)` is that of the Gumbel `(-μ, σ)` at the points turned round. -/
theorem lev_squares (hs : Ages w p a x b) (hσ : 0 < σ) : levSquares w p a x b μ σ =
    gumbelSquares w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (a i)) (-μ) σ :=
  Finset.sum_congr rfl fun i _ => by rw [lev_given hσ (hs.after i) (hs.before i)]; ring

/-- Each Weibull is that of a Gumbel, by the same sum of squares. -/
lemma weibull_squares {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) : squares w p (fun i => start (a i)) (fun i => exp (x i)) (fun i => finish (b i)) α β =
    gumbelSquares w p a x b (log α) (1 / β) := by rw [gumbel_squares (one_div_pos.mpr hβ), exp_log hα, one_div_one_div]

/-- The Gumbel `(μ, σ)` is a best answer if and only if the Weibull `(exp μ, 1 / σ)` is one at the ages `exp y`. -/
theorem gumbel_least : Best (gumbelSquares w p a x b) μ σ ↔
    0 < σ ∧ IsLeast w p (fun i => start (a i)) (fun i => exp (x i)) (fun i => finish (b i)) (exp μ) (1 / σ) := by
  constructor
  · rintro ⟨hσ, h⟩
    refine ⟨hσ, exp_pos μ, one_div_pos.mpr hσ, fun α β hα hβ => ?_⟩
    rw [← gumbel_squares hσ, weibull_squares hα hβ]
    exact h _ _ (one_div_pos.mpr hβ)
  · rintro ⟨hσ, h⟩
    refine ⟨hσ, fun μ' σ' hσ' => ?_⟩
    rw [gumbel_squares hσ, gumbel_squares hσ']
    exact h.2.2 _ _ (exp_pos μ') (one_div_pos.mpr hσ')

/-- The GumbelLEV `(μ, σ)` is a best answer if and only if the Gumbel `(-μ, σ)` is one at the points turned round. -/
theorem lev_least (hs : Ages w p a x b) : Best (levSquares w p a x b) μ σ ↔
    Best (gumbelSquares w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) fun i => turnStart (a i)) (-μ) σ := by
  constructor
  · rintro ⟨hσ, h⟩
    refine ⟨hσ, fun μ' σ' hσ' => ?_⟩
    have k := h (-μ') σ' hσ'
    rwa [lev_squares hs hσ, lev_squares hs hσ', neg_neg] at k
  · rintro ⟨hσ, h⟩
    refine ⟨hσ, fun μ' σ' hσ' => ?_⟩
    rw [lev_squares hs hσ, lev_squares hs hσ']
    exact h _ _ hσ'

lemma gumbel_exists : (∃ μ σ, Best (gumbelSquares w p a x b) μ σ) ↔
    ∃ α β, IsLeast w p (fun i => start (a i)) (fun i => exp (x i)) (fun i => finish (b i)) α β := by
  constructor
  · rintro ⟨μ, σ, h⟩; exact ⟨_, _, (gumbel_least.mp h).2⟩
  · rintro ⟨α, β, h⟩
    refine ⟨log α, 1 / β, gumbel_least.mpr ⟨one_div_pos.mpr h.2.1, ?_⟩⟩
    rwa [exp_log h.1, one_div_one_div]

lemma lev_exists (hs : Ages w p a x b) : (∃ μ σ, Best (levSquares w p a x b) μ σ) ↔
    ∃ μ σ, Best (gumbelSquares w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) fun i => turnStart (a i)) μ σ := by
  constructor
  · rintro ⟨μ, σ, h⟩; exact ⟨_, _, (lev_least hs).mp h⟩
  · rintro ⟨μ, σ, h⟩; exact ⟨-μ, σ, (lev_least hs).mpr (by rwa [neg_neg])⟩

/-- **Other units.** With every age, and every end of a window, taken from `l` on and in units of `c > 0`, the Gumbel `((μ - l) / c, σ / c)` has the sum of squares that
`(μ, σ)` has. (The package takes the ages from the last one on, over their range.) -/
theorem gumbel_units {c : ℝ} (l : ℝ) (hc : 0 < c) :
    gumbelSquares w p (fun i => startIn l c (a i)) (fun i => (x i - l) / c) (fun i => endIn l c (b i)) ((μ - l) / c) (σ / c) = gumbelSquares w p a x b μ σ :=
  Finset.sum_congr rfl fun i _ => by rw [chanceIn, chanceIn, start_moved l hc, end_moved l hc, gumbel_moved l _ hc]

/-! ## Theorem 35, part 1 -/

/-- The Gumbels are, by their chances at the points, the Weibulls at `exp y`. -/
lemma gumbels_eq : gumbels a x b = members (fun i => start (a i)) (fun i => exp (x i)) fun i => finish (b i) := by
  ext F
  constructor
  · rintro ⟨μ, σ, hσ, rfl⟩; exact ⟨exp μ, 1 / σ, exp_pos μ, one_div_pos.mpr hσ, funext fun i => gumbel_given hσ⟩
  · rintro ⟨α, β, hα, hβ, rfl⟩
    refine ⟨log α, 1 / β, one_div_pos.mpr hβ, funext fun i => ?_⟩
    rw [gumbel_given (one_div_pos.mpr hβ), exp_log hα, one_div_one_div, chances]

omit [Fintype ι] in
lemma same_law {P : (ι → ℝ) → Prop} {F G : ι → ℝ} (h : P F) (e : ∀ i, F i = G i) : P G := funext e ▸ h

/-- The limit laws of the Gumbel are those of the Weibull at `exp y`. -/
lemma gumbel_limit_iff {L : ι → ℝ} : IsGumbelLimit a x b L ↔ IsLimitLaw (fun i => start (a i)) (fun i => exp (x i)) (fun i => finish (b i)) L := by
  constructor
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | step hq => exact same_law (.step (exp_pos _) hq) fun i => step_is
    | even hl => exact same_law (.even hl) fun i => even_is hl
    | flat hq => exact same_law (.evenZero hq) fun i => flat_is
    | power hβ => exact same_law (.power hβ) fun i => power_is hβ
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | @step t q ht hq => exact same_law (.step (t := log t) hq) fun i => by rw [← step_is, exp_log ht]
    | even hl => exact same_law (.even hl) fun i => (even_is hl).symm
    | evenZero hq => exact same_law (.flat hq) fun i => flat_is.symm
    | power hβ => exact same_law (.power hβ) fun i => (power_is hβ).symm

/-- The GumbelLEVs are 1 less the Gumbels at the points turned round. -/
lemma levs_eq (hs : Ages w p a x b) :
    levs a x b = (fun F : ι → ℝ => 1 - F) '' gumbels (fun i => turnEnd (b i)) (fun i => -x i) fun i => turnStart (a i) := by
  ext F
  constructor
  · rintro ⟨μ, σ, hσ, rfl⟩
    exact ⟨_, ⟨-μ, σ, hσ, rfl⟩, funext fun i => (lev_given hσ (hs.after i) (hs.before i)).symm⟩
  · rintro ⟨_, ⟨μ, σ, hσ, rfl⟩, rfl⟩
    refine ⟨-μ, σ, hσ, funext fun i => ?_⟩
    rw [lev_given hσ (hs.after i) (hs.before i), neg_neg]; rfl

/-- The limit laws of the GumbelLEV are 1 less those of the Gumbel at the points turned round. -/
lemma lev_limit_iff (hs : Ages w p a x b) {L : ι → ℝ} :
    IsLevLimit a x b L ↔ IsGumbelLimit (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (a i)) (1 - L) := by
  have turn : ∀ {q : ℝ}, q ∈ Icc (0 : ℝ) 1 → 1 - q ∈ Icc (0 : ℝ) 1 := fun hq => ⟨by linarith [hq.2], by linarith [hq.1]⟩
  have flip : ∀ {u v : ℝ}, 1 - u = v → u = 1 - v := fun h => by linarith
  constructor
  · intro h
    cases h with
    | zero => exact same_law .one fun i => (sub_zero (1 : ℝ)).symm
    | one => exact same_law .zero fun i => (sub_self (1 : ℝ)).symm
    | @step t q hq => exact same_law (.step (t := -t) (turn hq)) fun i => flip (by rw [step_turned, sub_sub_cancel])
    | even hl => exact same_law (.even hl) fun i => flip even_turned
    | flat hq => exact same_law (.flat (turn hq)) fun i => flip (by rw [flat_turned (hs.after i) (hs.before i), sub_sub_cancel])
    | power hβ => exact same_law (.power hβ) fun i => flip power_turned
  · intro h
    have back : ∀ {M : ι → ℝ}, IsGumbelLimit (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (a i)) M → IsLevLimit a x b (1 - M) := fun {M} h => by
      cases h with
      | zero => exact same_law .one fun i => (sub_zero (1 : ℝ)).symm
      | one => exact same_law .zero fun i => (sub_self (1 : ℝ)).symm
      | @step t q hq => exact same_law (.step (t := -t) (turn hq)) fun i => by rw [← step_turned, neg_neg]; rfl
      | even hl => exact same_law (.even hl) fun i => even_turned.symm
      | flat hq => exact same_law (.flat (turn hq)) fun i => (flat_turned (hs.after i) (hs.before i)).symm
      | power hβ => exact same_law (.power hβ) fun i => power_turned.symm
    have k := back h
    rwa [sub_sub_cancel] at k

lemma off_turned {L : ι → ℝ} : off w (fun i => 1 - p i) (1 - L) = off w p L :=
  Finset.sum_congr rfl fun i _ => by rw [Pi.sub_apply, Pi.one_apply]; ring

/-- **What the limits of Gumbels are.** The laws that Gumbels come as near to as one likes, by their chances at the points, are the Gumbels and the limit laws, all of
these and no others. -/
theorem gumbel_closure (hs : Ages w p a x b) : closure (gumbels a x b) = gumbels a x b ∪ {L | IsGumbelLimit a x b L} := by
  rw [gumbels_eq, closure_members (weibull_points hs)]
  congr 1; ext L; exact gumbel_limit_iff.symm

/-- **What the limits of GumbelLEVs are.** -/
theorem lev_closure (hs : Ages w p a x b) : closure (levs a x b) = levs a x b ∪ {L | IsLevLimit a x b L} := by
  have e : ∀ s : Set (ι → ℝ), (fun F : ι → ℝ => 1 - F) '' closure s = closure ((fun F : ι → ℝ => 1 - F) '' s) := (Homeomorph.subLeft (1 : ι → ℝ)).image_closure
  rw [levs_eq hs, ← e, gumbel_closure (turned_points hs), image_union]
  congr 1
  refine Subset.antisymm ?_ fun L (h : IsLevLimit a x b L) => ⟨1 - L, (lev_limit_iff hs).mp h, sub_sub_cancel _ _⟩
  rintro _ ⟨M, hM, rfl⟩
  exact (lev_limit_iff hs).mpr (by rw [sub_sub_cancel]; exact hM)

/-- Of the Gumbels and their limit laws together one is always the lowest. -/
theorem gumbel_lowest_exists (hs : Ages w p a x b) :
    ∃ L, (L ∈ gumbels a x b ∨ IsGumbelLimit a x b L) ∧ ∀ L', (L' ∈ gumbels a x b ∨ IsGumbelLimit a x b L') → off w p L ≤ off w p L' := by
  simp only [gumbels_eq, gumbel_limit_iff]
  exact lowest_exists (weibull_points hs)

/-- Of the GumbelLEVs and their limit laws together one is always the lowest. -/
theorem lev_lowest_exists (hs : Ages w p a x b) :
    ∃ L, (L ∈ levs a x b ∨ IsLevLimit a x b L) ∧ ∀ L', (L' ∈ levs a x b ∨ IsLevLimit a x b L') → off w p L ≤ off w p L' := by
  have e : ∀ L, (L ∈ levs a x b ∨ IsLevLimit a x b L) ↔ (1 - L ∈ gumbels (fun i => turnEnd (b i)) (fun i => -x i) fun i => turnStart (a i)) ∨
      IsGumbelLimit (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (a i)) (1 - L) := fun L => by
    rw [lev_limit_iff hs, levs_eq hs]
    exact or_congr_left ⟨by rintro ⟨M, hM, rfl⟩; simpa using hM, fun h => ⟨1 - L, h, sub_sub_cancel _ _⟩⟩
  obtain ⟨L, hL, low⟩ := gumbel_lowest_exists (turned_points hs)
  refine ⟨1 - L, (e _).mpr (by rwa [sub_sub_cancel]), fun L' hL' => ?_⟩
  have k := low _ ((e L').mp hL')
  rwa [off_turned, ← sub_sub_cancel 1 L, off_turned] at k

/-- **Theorem 35, part 1, for the Gumbel.** There is a best answer if and only if some Gumbel is no worse than every limit law. -/
theorem gumbel_least_iff (hs : Ages w p a x b) :
    (∃ μ σ, Best (gumbelSquares w p a x b) μ σ) ↔ ∃ μ σ, 0 < σ ∧ ∀ L, IsGumbelLimit a x b L → gumbelSquares w p a x b μ σ ≤ off w p L := by
  rw [gumbel_exists, window_least_iff_no_worse (weibull_points hs)]
  simp only [gumbel_limit_iff]
  constructor
  · rintro ⟨α, β, hα, hβ, h⟩; exact ⟨log α, 1 / β, one_div_pos.mpr hβ, fun L hL => (weibull_squares hα hβ).symm.trans_le (h L hL)⟩
  · rintro ⟨μ, σ, hσ, h⟩; exact ⟨exp μ, 1 / σ, exp_pos μ, one_div_pos.mpr hσ, fun L hL => (gumbel_squares hσ).symm.trans_le (h L hL)⟩

/-- **Theorem 35, part 1, for the GumbelLEV.** There is a best answer if and only if some GumbelLEV is no worse than every limit law. -/
theorem lev_least_iff (hs : Ages w p a x b) :
    (∃ μ σ, Best (levSquares w p a x b) μ σ) ↔ ∃ μ σ, 0 < σ ∧ ∀ L, IsLevLimit a x b L → levSquares w p a x b μ σ ≤ off w p L := by
  rw [lev_exists hs, gumbel_least_iff (turned_points hs)]
  constructor
  · rintro ⟨μ, σ, hσ, h⟩
    refine ⟨-μ, σ, hσ, fun L hL => ?_⟩
    rw [lev_squares hs hσ, neg_neg, ← off_turned]
    exact h _ ((lev_limit_iff hs).mp hL)
  · rintro ⟨μ, σ, hσ, h⟩
    refine ⟨-μ, σ, hσ, fun L hL => ?_⟩
    rw [← lev_squares hs hσ, ← sub_sub_cancel 1 L, off_turned]
    exact h _ ((lev_limit_iff hs).mpr (by rwa [sub_sub_cancel]))

/-- One limit law that is better than every Gumbel leaves no best answer. -/
theorem gumbel_none_of_limit (hs : Ages w p a x b) {L : ι → ℝ} (hL : IsGumbelLimit a x b L) (h : ∀ μ σ, 0 < σ → off w p L < gumbelSquares w p a x b μ σ) :
    ¬∃ μ σ, Best (gumbelSquares w p a x b) μ σ := by
  rw [gumbel_least_iff hs]
  rintro ⟨μ, σ, hσ, k⟩
  exact absurd (k L hL) (not_le.mpr (h μ σ hσ))

/-- One limit law that is better than every GumbelLEV leaves no best answer. -/
theorem lev_none_of_limit (hs : Ages w p a x b) {L : ι → ℝ} (hL : IsLevLimit a x b L) (h : ∀ μ σ, 0 < σ → off w p L < levSquares w p a x b μ σ) :
    ¬∃ μ σ, Best (levSquares w p a x b) μ σ := by
  rw [lev_least_iff hs]
  rintro ⟨μ, σ, hσ, k⟩
  exact absurd (k L hL) (not_le.mpr (h μ σ hσ))

/-! ## Theorem 36, part 3 -/

/-- The coordinate `h` of a Gumbel, its cumulative hazard `exp ((y - μ) / σ)` between two ages `A < P`: `exp ((P - μ) / σ) - exp ((A - μ) / σ)`, without the second
term for `A = ⊥`. The other coordinate is `β = 1 / σ`. -/
noncomputable def gumbelHeight (A : WithBot ℝ) (P μ σ : ℝ) : ℝ :=
  exp ((P - μ) / σ) - match A with
  | ⊥ => 0
  | (A : ℝ) => exp ((A - μ) / σ)

/-- It is the `h` of the Weibull. -/
lemma height_is {A : WithBot ℝ} {P : ℝ} (hσ : 0 < σ) : height (start A) (exp P) (exp μ) (1 / σ) = gumbelHeight A P μ σ := by
  have e : ∀ y : ℝ, (exp y / exp μ) ^ (1 / σ) = exp ((y - μ) / σ) := fun y => by rw [← exp_sub, ← exp_mul, mul_one_div]
  induction A using WithBot.recBotCoe with
  | bot => simp only [height, gumbelHeight, start, e, zero_div, zero_rpow (one_div_pos.mpr hσ).ne']
  | coe A => simp only [height, gumbelHeight, start, e]

variable {A : WithBot ℝ} {P f : ℝ} {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep}

/-- The Gumbel `(μ, σ)` is in one of the rectangles: of `(h, β)`, by its `h` and `β = 1 / σ`, or of `(α, β)`, by `α = exp μ`. -/
def GumbelCovered (A : WithBot ℝ) (P : ℝ) (flat : κ → Rect) (steep : κ' → Steep) (μ σ : ℝ) : Prop :=
  (∃ k, (flat k).Holds (gumbelHeight A P μ σ) (1 / σ)) ∨ ∃ k, (steep k).Holds (exp μ) (1 / σ)

lemma covered_is (hσ : 0 < σ) : Covered (start A) (exp P) flat steep (exp μ) (1 / σ) ↔ GumbelCovered A P flat steep μ σ := by
  rw [Covered, height_is hσ, GumbelCovered]

/-- The package's cover leaves no Gumbel out: rectangles of `(h, β)` for all pairs with `β` up to `t`, and for those with `h` up to 1; and rectangles of `(α, β)` for
`β` from `t` up and the `α = exp μ` with `μ` up to the last age `P`. -/
theorem gumbel_covers {t : ℝ} (hP : A < P) (cover : ∀ h β, 0 < h → 0 < β → β ≤ t ∨ h ≤ 1 → ∃ k, (flat k).Holds h β)
    (cover' : ∀ μ β, μ ≤ P → 0 < β → t ≤ β → ∃ k, (steep k).Holds (exp μ) β) (hσ : 0 < σ) : GumbelCovered A P flat steep μ σ := by
  rw [← covered_is hσ]
  refine covers (start_nonneg A) (start_lt hP) cover (fun α β hα hαP hβ ht => ?_) (exp_pos μ) (one_div_pos.mpr hσ)
  rw [← exp_log hα]
  exact cover' _ β ((log_le_iff_le_exp hα).mpr hαP) hβ ht

/-- What it is for the rectangles to be settled for the number `f` at the Gumbel's points: each of them is so for the Weibull of `exp y`, by one of the ways of
`MeasureWindowCells.lean`. `P` is the last age and `A` the first start (any `A < P` with no start before `A` will do). -/
structure AllSettled (w p : ι → ℝ) (a : ι → WithBot ℝ) (x : ι → ℝ) (b : ι → WithTop ℝ) (A : WithBot ℝ) (P f : ℝ) (flat : κ → Rect) (steep : κ' → Steep) : Prop where
  before : A < P
  first : ∀ i, A ≤ a i
  sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0
  sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0
  settled : ∀ k, Settled w p (fun i => start (a i)) (fun i => exp (x i)) (fun i => finish (b i)) (start A) (exp P) f (flat k)
  settled' : ∀ k, SteepSettled w p (fun i => start (a i)) (fun i => exp (x i)) (fun i => finish (b i)) f (steep k)

lemma gumbel_covered_bound (hs : Ages w p a x b) (hc : AllSettled w p a x b A P f flat steep) (hσ : 0 < σ) (c : GumbelCovered A P flat steep μ σ) :
    f ≤ gumbelSquares w p a x b μ σ := by
  rw [gumbel_squares hσ]
  exact covered_bound (weibull_points hs) (start_nonneg A) (start_lt hc.before) (fun i => start_le (hc.first i)) hc.sides hc.sides' hc.settled hc.settled' (exp_pos μ)
    (one_div_pos.mpr hσ) ((covered_is hσ).mpr c)

/-- **Theorem 36, part 3, for the Gumbel.** Every Gumbel is in one of the rectangles, and each of these is settled for the number `f`. Then no Gumbel has a sum of
squares below `f`. -/
theorem gumbel_fit_by_cells (hs : Ages w p a x b) (hc : AllSettled w p a x b A P f flat steep) (cover : ∀ μ σ, 0 < σ → GumbelCovered A P flat steep μ σ) :
    ∀ μ σ, 0 < σ → f ≤ gumbelSquares w p a x b μ σ := fun μ σ hσ => gumbel_covered_bound hs hc hσ (cover μ σ hσ)

/-- **A best Gumbel, by a cover.** The rectangles are settled for `f`, and every Gumbel is in one of them or has its `h` between `u₀` and `u₁` and its `1 / σ` between
`v₀` and `v₁`, all four above 0. One of these has a sum of squares of at most `f`. Then there is a best answer. -/
theorem gumbel_best_by_cells {u₀ u₁ v₀ v₁ μ₀ σ₀ : ℝ} (hs : Ages w p a x b) (hc : AllSettled w p a x b A P f flat steep) (hu : 0 < u₀) (hv : 0 < v₀)
    (hσ₀ : 0 < σ₀) (hin : gumbelHeight A P μ₀ σ₀ ∈ Icc u₀ u₁ ∧ 1 / σ₀ ∈ Icc v₀ v₁) (hf : gumbelSquares w p a x b μ₀ σ₀ ≤ f)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight A P μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ GumbelCovered A P flat steep μ σ) :
    ∃ μ σ, Best (gumbelSquares w p a x b) μ σ := by
  have hA := start_nonneg A
  have hP := start_lt hc.before
  have pσ := one_div_pos.mpr hσ₀
  rw [gumbel_exists]
  refine best_by_cells (h₀ := height (start A) (exp P) (exp μ₀) (1 / σ₀)) (β₀ := 1 / σ₀) (weibull_points hs) hA hP (fun i => start_le (hc.first i)) hu hv
    (by rw [height_is hσ₀]; exact hin) ?_ hc.sides hc.sides' hc.settled hc.settled' fun α β hα hβ => ?_
  · rw [← squares_by_height (weibull_points hs) hA hP (exp_pos μ₀) pσ, ← gumbel_squares hσ₀]; exact hf
  · have k := cover (log α) (1 / β) (one_div_pos.mpr hβ)
    rwa [← covered_is (one_div_pos.mpr hβ), ← height_is (one_div_pos.mpr hβ), exp_log hα, one_div_one_div] at k

/-- **No best Gumbel, by a cover.** `L` is a limit law with a sum of squares below `f`. The rectangles are settled for `f`, and every Gumbel is in one of them or in a part
`N` left out, in which each is above `L` (that is taken as known here). Then there is no best answer. -/
theorem gumbel_none_by_cells {N : ℝ → ℝ → Prop} {L : ι → ℝ} (hs : Ages w p a x b) (hc : AllSettled w p a x b A P f flat steep) (hL : IsGumbelLimit a x b L)
    (hf : off w p L < f) (rises : ∀ μ σ, 0 < σ → N μ σ → off w p L < gumbelSquares w p a x b μ σ)
    (cover : ∀ μ σ, 0 < σ → N μ σ ∨ GumbelCovered A P flat steep μ σ) : ¬∃ μ σ, Best (gumbelSquares w p a x b) μ σ :=
  gumbel_none_of_limit hs hL fun μ σ hσ => (cover μ σ hσ).elim (rises μ σ hσ) fun k => hf.trans_le (gumbel_covered_bound hs hc hσ k)

/-- **Theorem 36, part 3, for the GumbelLEV.** The rectangles are settled for the number `f` at the points turned round (the ages `-x i`, the windows `[-b i, -a i)` and
the plotted chances `1 - p i`; `P` is the last of these ages and `A` the first of these starts), and every Gumbel is in one of them. Then no GumbelLEV has a sum of squares
below `f`. -/
theorem lev_fit_by_cells (hs : Ages w p a x b)
    (hc : AllSettled w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (a i)) A P f flat steep)
    (cover : ∀ μ σ, 0 < σ → GumbelCovered A P flat steep μ σ) : ∀ μ σ, 0 < σ → f ≤ levSquares w p a x b μ σ := fun μ σ hσ => by
  rw [lev_squares hs hσ]
  exact gumbel_fit_by_cells (turned_points hs) hc cover (-μ) σ hσ

/-- **A best GumbelLEV, by a cover**, as for the Gumbel, at the points turned round. The GumbelLEV `(μ, σ)` is there the Gumbel `(-μ, σ)`. -/
theorem lev_best_by_cells {u₀ u₁ v₀ v₁ μ₀ σ₀ : ℝ} (hs : Ages w p a x b)
    (hc : AllSettled w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (a i)) A P f flat steep) (hu : 0 < u₀) (hv : 0 < v₀)
    (hσ₀ : 0 < σ₀) (hin : gumbelHeight A P (-μ₀) σ₀ ∈ Icc u₀ u₁ ∧ 1 / σ₀ ∈ Icc v₀ v₁) (hf : levSquares w p a x b μ₀ σ₀ ≤ f)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight A P μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ GumbelCovered A P flat steep μ σ) :
    ∃ μ σ, Best (levSquares w p a x b) μ σ := by
  rw [lev_exists hs]
  exact gumbel_best_by_cells (turned_points hs) hc hu hv hσ₀ hin (by rwa [← lev_squares hs hσ₀]) cover

/-- **No best GumbelLEV, by a cover**, as for the Gumbel, at the points turned round. `L` is a limit law of the GumbelLEV. -/
theorem lev_none_by_cells {N : ℝ → ℝ → Prop} {L : ι → ℝ} (hs : Ages w p a x b)
    (hc : AllSettled w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (a i)) A P f flat steep) (hL : IsLevLimit a x b L)
    (hf : off w p L < f) (rises : ∀ μ σ, 0 < σ → N (-μ) σ → off w p L < levSquares w p a x b μ σ)
    (cover : ∀ μ σ, 0 < σ → N μ σ ∨ GumbelCovered A P flat steep μ σ) : ¬∃ μ σ, Best (levSquares w p a x b) μ σ :=
  lev_none_of_limit hs hL fun μ σ hσ => (cover (-μ) σ hσ).elim (rises μ σ hσ) fun k => by
    rw [lev_squares hs hσ]
    exact hf.trans_le (gumbel_covered_bound (turned_points hs) hc hσ k)

end Surpyval.MeasureWindowGumbel

#print axioms Surpyval.MeasureWindowGumbel.gumbel_squares
#print axioms Surpyval.MeasureWindowGumbel.lev_squares
#print axioms Surpyval.MeasureWindowGumbel.gumbel_least
#print axioms Surpyval.MeasureWindowGumbel.lev_least
#print axioms Surpyval.MeasureWindowGumbel.gumbel_units
#print axioms Surpyval.MeasureWindowGumbel.gumbel_closure
#print axioms Surpyval.MeasureWindowGumbel.lev_closure
#print axioms Surpyval.MeasureWindowGumbel.gumbel_lowest_exists
#print axioms Surpyval.MeasureWindowGumbel.lev_lowest_exists
#print axioms Surpyval.MeasureWindowGumbel.gumbel_least_iff
#print axioms Surpyval.MeasureWindowGumbel.lev_least_iff
#print axioms Surpyval.MeasureWindowGumbel.gumbel_none_of_limit
#print axioms Surpyval.MeasureWindowGumbel.lev_none_of_limit
#print axioms Surpyval.MeasureWindowGumbel.gumbel_covers
#print axioms Surpyval.MeasureWindowGumbel.gumbel_fit_by_cells
#print axioms Surpyval.MeasureWindowGumbel.gumbel_best_by_cells
#print axioms Surpyval.MeasureWindowGumbel.gumbel_none_by_cells
#print axioms Surpyval.MeasureWindowGumbel.lev_fit_by_cells
#print axioms Surpyval.MeasureWindowGumbel.lev_best_by_cells
#print axioms Surpyval.MeasureWindowGumbel.lev_none_by_cells
