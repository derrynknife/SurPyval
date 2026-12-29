import SurpyvalProofs.NormalRegression
import SurpyvalProofs.NormalHazard
import SurpyvalProofs.NormalEnds

/-!
# Likelihood-ratio bounds with no end, on truncated data

The corollary to Theorem 1 of `docs/proofs/truncated.rst`, with the part of that theorem that it rests on: the log-likelihood of the exponential law that
falls (`fallLik`), or rises (`riseLik`), is reached by members of the family whose location runs off.

The seven families of a place and a spread are four laws (`Law`) of the age (`Normal`, `Logistic`, `Gumbel`, `GumbelLEV`) or of its log (`LogNormal`,
`LogLogistic`, `Weibull`). `m` is the location (`mu`, or `log alpha`) and `s` the spread (`sigma`, or `1 / beta`). A row is a `LineRow` of
`NormalRegression.lean`: what is known of `n` units, in a window from `l` to `r`, either of which can be without an end.

* `open_falling_reached`, `open_rising_reached`: the members, and what their log-likelihood tends to;
* `open_bounds_falling`, `open_bounds_rising`: **the corollary**.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedOpenBounds

/-! ## The four laws, and the likelihood -/

/-- The four laws of `z = (y - m) / s`. -/
inductive Law where
  /-- `Normal`, `LogNormal` -/
  | normal
  /-- `Logistic`, `LogLogistic` -/
  | logistic
  /-- the smallest value's: `Gumbel`, `Weibull` -/
  | smallest
  /-- the largest value's: `GumbelLEV` -/
  | largest

/-- The chance to be above `z`. -/
noncomputable def Law.sf : Law → ℝ → ℝ
  | normal, z => tailN z / allArea
  | logistic, z => 1 / (1 + exp z)
  | smallest, z => exp (-exp z)
  | largest, z => 1 - exp (-exp (-z))

/-- The density at `z`. -/
noncomputable def Law.pdf : Law → ℝ → ℝ
  | normal, z => bell z / allArea
  | logistic, z => exp z / (1 + exp z) ^ 2
  | smallest, z => exp (z - exp z)
  | largest, z => exp (-z - exp (-z))

/-- The chance to be above the place `x`, which can be without an end. -/
noncomputable def above (w : Law) (m s : ℝ) : EReal → ℝ
  | ⊥ => 1
  | ⊤ => 0
  | (x : ℝ) => w.sf ((x - m) / s)

lemma above_bot (w : Law) (m s : ℝ) : above w m s ⊥ = 1 := rfl
lemma above_top (w : Law) (m s : ℝ) : above w m s ⊤ = 0 := rfl
lemma above_coe (w : Law) (m s x : ℝ) : above w m s (x : EReal) = w.sf ((x - m) / s) := rfl

/-- The chance to be above `a` and at most `b`. -/
noncomputable def chance (w : Law) (m s : ℝ) (a b : EReal) : ℝ := above w m s a - above w m s b

/-- What a row adds to the log-likelihood. -/
noncomputable def rowLik (w : Law) (m s : ℝ) (row : LineRow) : ℝ :=
  row.n * ((match row.seen with
    | .at y => log (w.pdf ((y - m) / s) / s)
    | .within a b => log (chance w m s a b)) - log (chance w m s row.l row.r))

/-- The log-likelihood. -/
noncomputable def lik (w : Law) (rows : List LineRow) (m s : ℝ) : ℝ := (rows.map (rowLik w m s)).sum

/-! ## The exponential laws -/

/-- The integral of `exp (-(k * y))` over the places above `a` and at most `b`. -/
noncomputable def mass (k : ℝ) (a b : EReal) : ℝ := ∫ y in {y : ℝ | a < y ∧ (y : EReal) ≤ b}, exp (-(k * y))

/-- What a row whose window starts at a number adds for the exponential law cut to its window. (`fallLik` and `riseLik` leave out the rows that add nothing.) -/
noncomputable def expRow (k : ℝ) (row : LineRow) : ℝ :=
  row.n * ((match row.seen with
    | .at y => log (exp (-(k * y)))
    | .within a b => log (mass k a b)) - log (mass k row.l row.r))

open Classical in
/-- `X₊(H)`: the sum over the rows whose window starts at a number. -/
noncomputable def fallLik (H : ℝ) (rows : List LineRow) : ℝ := (rows.map fun r => if r.l = ⊥ then 0 else expRow H r).sum

open Classical in
/-- `X₋(H)`: the sum over the rows whose window ends at a number, for the law that rises. -/
noncomputable def riseLik (H : ℝ) (rows : List LineRow) : ℝ := (rows.map fun r => if r.r = ⊤ then 0 else expRow (-H) r).sum

/-- The falling law is not ruled out: no row whose window has no start is known to have lived to some age. -/
def FallAllowed (rows : List LineRow) : Prop := ∀ r ∈ rows, r.l = ⊥ → ∃ b, r.seen = .within ⊥ b

/-- The rising law is not ruled out: no row whose window has no end is known to have failed by some age. -/
def RiseAllowed (rows : List LineRow) : Prop := ∀ r ∈ rows, r.r = ⊤ → ∃ a, r.seen = .within a ⊤

/-- What is asked of a row here: less than `LineRow.Legal`, so that it holds of the mirror image too. -/
def Fits (row : LineRow) : Prop :=
  row.l < row.r ∧ match row.seen with
    | .at y => row.l ≤ y ∧ (y : EReal) ≤ row.r
    | .within a b => row.l ≤ a ∧ a < b ∧ b ≤ row.r

lemma fits_of_legal {row : LineRow} (h : row.Legal) : Fits row := by
  refine ⟨LineRow.window h, ?_⟩
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y => exact ⟨h.1.le, h.2⟩
  | within a b => exact h

/-! ## The way out -/

/-- Along `t`, some multiple of the chance to be above a place, and of the density there, tends to that of the exponential law with the rate `H`. -/
structure Way (w : Law) (H : ℝ) (m s C : ℝ → ℝ) : Prop where
  s_pos : ∀ᶠ t in atTop, 0 < s t
  C_pos : ∀ᶠ t in atTop, 0 < C t
  C_top : Tendsto C atTop atTop
  sf : ∀ y : ℝ, Tendsto (fun t => C t * w.sf ((y - m t) / s t)) atTop (𝓝 (exp (-(H * y))))
  pdf : ∀ y : ℝ, Tendsto (fun t => C t * (w.pdf ((y - m t) / s t) / s t)) atTop (𝓝 (H * exp (-(H * y))))
  time : ∀ z : ℝ, Tendsto (fun t => m t + s t * z) atTop atBot

lemma logistic_way {H : ℝ} (hH : 0 < H) : Way .logistic H (fun t => -t / H) (fun _ => 1 / H) (fun t => exp t) := by
  have e : ∀ y t : ℝ, (y - -t / H) / (1 / H) = H * y + t := fun y t => by field_simp; ring
  have h0 : ∀ y : ℝ, Tendsto (fun t => exp (-t) + exp (H * y)) atTop (𝓝 (exp (H * y))) := fun y => by
    simpa using (tendsto_exp_neg_atTop_nhds_zero).add_const (exp (H * y))
  have e1 : ∀ y t : ℝ, exp t * (1 / (1 + exp (H * y + t))) = (exp (-t) + exp (H * y))⁻¹ := fun y t => by
    rw [exp_neg, exp_add]; have := exp_pos t; have := exp_pos (H * y); field_simp
  refine ⟨.of_forall fun _ => by positivity, .of_forall fun t => exp_pos t, tendsto_exp_atTop, fun y => ?_, fun y => ?_, fun z => ?_⟩
  · simp only [Law.sf, e, e1]
    rw [exp_neg]; exact (h0 y).inv₀ (exp_pos _).ne'
  · simp only [Law.pdf, e]
    have e2 : ∀ t : ℝ, exp t * (exp (H * y + t) / (1 + exp (H * y + t)) ^ 2 / (1 / H)) = H * exp (H * y) * ((exp (-t) + exp (H * y))⁻¹) ^ 2 := fun t => by
      rw [exp_neg, exp_add]; have := exp_pos t; have := exp_pos (H * y); field_simp
    simp only [e2]
    have := (((h0 y).inv₀ (exp_pos _).ne').pow 2).const_mul (H * exp (H * y))
    convert this using 2
    rw [exp_neg]; have := exp_pos (H * y); field_simp
  · have : Tendsto (fun t : ℝ => t * (-1 / H) + 1 / H * z) atTop atBot :=
      tendsto_atBot_add_const_right _ _ (tendsto_id.atTop_mul_const_of_neg (div_neg_of_neg_of_pos (by norm_num) hH))
    refine this.congr fun t => by ring

/-- `(1 - exp (-(c * x))) / x` with `x` going to `0`. -/
lemma small_share (c : ℝ) : Tendsto (fun t : ℝ => exp t * (1 - exp (-(c * exp (-t))))) atTop (𝓝 c) := by
  have d : HasDerivAt (fun x : ℝ => 1 - exp (-(c * x))) c 0 := by
    have h := ((((hasDerivAt_id (0:ℝ)).const_mul c).neg).exp).const_sub 1
    exact h.congr_deriv (by simp)
  have h1 : Tendsto (fun t : ℝ => exp (-t)) atTop (𝓝[≠] 0) :=
    tendsto_nhdsWithin_iff.2 ⟨tendsto_exp_neg_atTop_nhds_zero, .of_forall fun t => (exp_pos _).ne'⟩
  have h2 := (hasDerivAt_iff_tendsto_slope_zero.1 d).comp h1
  refine h2.congr fun t => ?_
  simp [exp_neg]

lemma largest_way {H : ℝ} (hH : 0 < H) : Way .largest H (fun t => -t / H) (fun _ => 1 / H) (fun t => exp t) := by
  have e : ∀ y t : ℝ, (y - -t / H) / (1 / H) = H * y + t := fun y t => by field_simp; ring
  have e1 : ∀ y t : ℝ, exp (-(H * y + t)) = exp (-(H * y)) * exp (-t) := fun y t => by rw [← exp_add]; ring_nf
  refine ⟨.of_forall fun _ => by positivity, .of_forall fun t => exp_pos t, tendsto_exp_atTop, fun y => ?_, fun y => ?_, (logistic_way hH).time⟩
  · simp only [Law.sf, e, e1]
    exact small_share _
  · have h : Tendsto (fun t : ℝ => H * exp (-(H * y)) * exp (-(exp (-(H * y)) * exp (-t)))) atTop (𝓝 (H * exp (-(H * y)) * exp (-(exp (-(H * y)) * 0)))) :=
      ((continuous_exp.tendsto _).comp (tendsto_exp_neg_atTop_nhds_zero.const_mul _).neg).const_mul _
    simp only [mul_zero, neg_zero, exp_zero, mul_one] at h
    refine h.congr fun t => ?_
    simp only [Law.pdf, e]
    rw [show -(H * y + t) - exp (-(H * y + t)) = -(H * y) + -t + -(exp (-(H * y)) * exp (-t)) by rw [e1]; ring, exp_add, exp_add, exp_neg t]
    have := exp_pos t; field_simp

/-- `t * (exp (y / t) - 1)` with `t` going to infinity. -/
lemma small_slope (y : ℝ) : Tendsto (fun t : ℝ => t * (exp (y / t) - 1)) atTop (𝓝 y) := by
  have d : HasDerivAt (fun x : ℝ => exp (y * x)) y 0 := by
    have h := ((hasDerivAt_id (0:ℝ)).const_mul y).exp
    exact h.congr_deriv (by simp)
  have h1 : Tendsto (fun t : ℝ => t⁻¹) atTop (𝓝[≠] 0) :=
    tendsto_nhdsWithin_iff.2 ⟨tendsto_inv_atTop_zero, (eventually_gt_atTop 0).mono fun t ht => (inv_pos.2 ht).ne'⟩
  have h2 := (hasDerivAt_iff_tendsto_slope_zero.1 d).comp h1
  refine h2.congr fun t => ?_
  simp [div_eq_mul_inv]

lemma smallest_way {H : ℝ} (hH : 0 < H) : Way .smallest H (fun t => -(t * log (H * t))) (fun t => t) (fun t => exp (H * t)) := by
  have hz : ∀ y t : ℝ, 0 < t → exp ((y - -(t * log (H * t))) / t) = H * t + H * (t * (exp (y / t) - 1)) := fun y t ht => by
    rw [show (y - -(t * log (H * t))) / t = y / t + log (H * t) by
      rw [sub_neg_eq_add, add_div, mul_div_cancel_left₀ _ ht.ne'], exp_add, exp_log (by positivity)]; ring
  have h0 : ∀ y : ℝ, Tendsto (fun t => exp (-(H * (t * (exp (y / t) - 1))))) atTop (𝓝 (exp (-(H * y)))) := fun y =>
    (continuous_exp.tendsto _).comp ((small_slope y).const_mul H).neg
  have h1 : ∀ y : ℝ, Tendsto (fun t : ℝ => exp (y / t)) atTop (𝓝 1) := fun y => by
    have := (continuous_exp.tendsto _).comp ((tendsto_const_nhds (x := y)).div_atTop (tendsto_id (α := ℝ)))
    rwa [exp_zero] at this
  have hlog : Tendsto (fun t => log (H * t)) atTop atTop := tendsto_log_atTop.comp (tendsto_id.const_mul_atTop hH)
  refine ⟨eventually_gt_atTop 0, .of_forall fun t => exp_pos _, tendsto_exp_atTop.comp (tendsto_id.const_mul_atTop hH), fun y => ?_, fun y => ?_, fun z => ?_⟩
  · refine (h0 y).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht
    simp only [Law.sf]
    rw [hz y t ht, ← exp_add]; congr 1; ring
  · have := ((h0 y).mul (h1 y)).const_mul H
    rw [mul_one] at this
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht
    simp only [Law.pdf]
    rw [sub_eq_add_neg _ (exp _), exp_add, hz y t ht, show exp (-(H * t + H * (t * (exp (y / t) - 1)))) = exp (-(H * t)) * exp (-(H * (t * (exp (y / t) - 1)))) by
      rw [← exp_add]; ring_nf, exp_neg (H * t)]
    have := exp_pos (H * t); field_simp; ring
  · have h : Tendsto (fun t : ℝ => t * (z - log (H * t))) atTop atBot :=
      tendsto_id.atTop_mul_atBot₀ (tendsto_atBot_add_const_left _ z (tendsto_neg_atTop_atBot.comp hlog))
    exact h.congr fun t => by ring

/-- `z` times the chance to be above `z`, over the density. -/
lemma mills : Tendsto (fun z => z * tailN z / bell z) atTop (𝓝 1) := by
  have h1 : Tendsto (fun z : ℝ => 1 - 1 / z ^ 2) atTop (𝓝 1) := by simpa using (inv_far 2 (by norm_num)).const_sub 1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' h1 tendsto_const_nhds ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with z hz
    have h := (tailN_far hz).1
    have hb := bell_pos z
    rw [le_div_iff₀ hb]
    calc (1 - 1 / z ^ 2) * bell z = z * (bell z * (1 / z - 1 / z ^ 3)) := by field_simp
      _ ≤ z * tailN z := by gcongr
  · filter_upwards [eventually_gt_atTop 0] with z hz
    have h := (tailN_far hz).2.1
    have hb := bell_pos z
    rw [div_le_one hb]
    calc z * tailN z ≤ z * (bell z * (1 / z)) := by gcongr
      _ = bell z := by field_simp

lemma normal_way {H : ℝ} (hH : 0 < H) : Way .normal H (fun t => -(H * t ^ 2)) (fun t => t) (fun t => H * t * allArea / bell (H * t)) := by
  have hA := allArea_pos
  have hz : ∀ y t : ℝ, 0 < t → (y - -(H * t ^ 2)) / t = H * t + y / t := fun y t ht => by field_simp; ring
  have hb : ∀ y t : ℝ, 0 < t → bell (H * t + y / t) = bell (H * t) * exp (-(H * y + y ^ 2 / 2 * (1 / t ^ 2))) := fun y t ht => by
    rw [bell, bell, ← exp_add]; congr 1; field_simp; ring
  have h0 : ∀ y : ℝ, Tendsto (fun t : ℝ => exp (-(H * y + y ^ 2 / 2 * (1 / t ^ 2)))) atTop (𝓝 (exp (-(H * y)))) := fun y => by
    have := ((inv_far 2 (by norm_num)).const_mul (y ^ 2 / 2)).const_add (H * y)
    simp only [mul_zero, add_zero] at this
    exact (continuous_exp.tendsto _).comp this.neg
  have hy : ∀ y : ℝ, Tendsto (fun t : ℝ => y / t) atTop (𝓝 0) := fun y => (tendsto_const_nhds (x := y)).div_atTop tendsto_id
  have hHt : Tendsto (fun t : ℝ => H * t) atTop atTop := tendsto_id.const_mul_atTop hH
  have hfar : ∀ y : ℝ, Tendsto (fun t : ℝ => H * t + y / t) atTop atTop := fun y => hHt.atTop_add (hy y)
  refine ⟨eventually_gt_atTop 0, ?_, ?_, fun y => ?_, fun y => ?_, fun z => ?_⟩
  · filter_upwards [eventually_gt_atTop 0] with t ht
    have := bell_pos (H * t); positivity
  · refine tendsto_atTop_mono' _ ?_ (hHt.atTop_mul_const hA)
    filter_upwards [eventually_gt_atTop 0] with t ht
    have h1 : bell (H * t) ≤ 1 := by rw [bell]; exact exp_le_one_iff.2 (by nlinarith [sq_nonneg (H * t)])
    exact le_div_self (by positivity) (bell_pos _) h1
  · have hr : Tendsto (fun t : ℝ => H * t / (H * t + y / t)) atTop (𝓝 1) := by
      have h2 : Tendsto (fun t : ℝ => 1 - y / t / (H * t + y / t)) atTop (𝓝 1) := by simpa using ((hy y).div_atTop (hfar y)).const_sub 1
      refine h2.congr' ?_
      filter_upwards [(hfar y).eventually_gt_atTop 0] with t ht
      rw [eq_div_iff ht.ne', sub_mul, div_mul_cancel₀ _ ht.ne']; ring
    have := ((mills.comp (hfar y)).mul hr).mul (h0 y)
    simp only [one_mul] at this
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0, (hfar y).eventually_gt_atTop 0] with t ht hf
    simp only [Law.sf, Function.comp_apply, hz y t ht]
    have h3 := hb y t ht
    have h4 := bell_pos (H * t)
    have h5 := exp_pos (-(H * y + y ^ 2 / 2 * (1 / t ^ 2)))
    rw [h3]
    generalize exp (-(H * y + y ^ 2 / 2 * (1 / t ^ 2))) = E at *
    generalize H * t + y / t = Z at *
    field_simp
  · refine ((h0 y).const_mul H).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht
    simp only [Law.pdf, hz y t ht, hb y t ht]
    have h4 := bell_pos (H * t)
    field_simp
  · have h : Tendsto (fun t : ℝ => t * (z - H * t)) atTop atBot :=
      tendsto_id.atTop_mul_atBot₀ (tendsto_atBot_add_const_left _ z (tendsto_neg_atTop_atBot.comp hHt))
    exact h.congr fun t => by ring

/-- Every law has a way, and for the normal and the smallest value's the spread goes up without end on it. -/
lemma way_there (w : Law) {H : ℝ} (hH : 0 < H) : ∃ m s C, Way w H m s C ∧ (w = .normal ∨ w = .smallest → Tendsto s atTop atTop) := by
  cases w with
  | normal => exact ⟨_, _, _, normal_way hH, fun _ => tendsto_id⟩
  | logistic => exact ⟨_, _, _, logistic_way hH, fun h => by simp at h⟩
  | smallest => exact ⟨_, _, _, smallest_way hH, fun _ => tendsto_id⟩
  | largest => exact ⟨_, _, _, largest_way hH, fun h => by simp at h⟩

/-! ## The integrals of the exponential laws -/

/-- `exp (-(H * y))` at a place, `0` without an end. -/
noncomputable def expAbove (H : ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 0
  | (x : ℝ) => exp (-(H * x))

lemma expAbove_top (H : ℝ) : expAbove H ⊤ = 0 := rfl
lemma expAbove_coe (H x : ℝ) : expAbove H (x : EReal) = exp (-(H * x)) := rfl

lemma mass_fall {H : ℝ} (hH : 0 < H) (a : ℝ) {b : EReal} (hab : (a : EReal) < b) : mass H a b = (expAbove H a - expAbove H b) / H := by
  unfold mass
  induction b with
  | bot => exact absurd hab not_lt_bot
  | top =>
    have e : {y : ℝ | (a : EReal) < y ∧ (y : EReal) ≤ ⊤} = Ioi a := by ext y; simp
    have h := integral_exp_mul_Ioi (neg_lt_zero.2 hH) a
    simp only [neg_mul] at h
    rw [e, h, neg_div_neg_eq, expAbove_top, expAbove_coe, sub_zero]
  | coe b =>
    have e : {y : ℝ | (a : EReal) < y ∧ (y : EReal) ≤ b} = Ioc a b := by ext y; simp
    rw [e, ← intervalIntegral.integral_of_le (EReal.coe_lt_coe_iff.1 hab).le]
    have d : ∀ x ∈ uIcc a b, HasDerivAt (fun x => -exp (-(H * x)) / H) (exp (-(H * x))) x := fun x _ => by
      have h := (((((hasDerivAt_id x).const_mul H).neg).exp).neg).div_const H
      refine h.congr_deriv ?_
      simp; field_simp
    have hc : Continuous fun x : ℝ => exp (-(H * x)) := by fun_prop
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (hc.intervalIntegrable _ _), expAbove_coe, expAbove_coe]; ring

lemma expAbove_lt {H : ℝ} (hH : 0 < H) {a : ℝ} {b : EReal} (hab : (a : EReal) < b) : expAbove H b < expAbove H a := by
  induction b with
  | bot => exact absurd hab not_lt_bot
  | top => exact exp_pos _
  | coe b => exact exp_lt_exp.2 (by have := EReal.coe_lt_coe_iff.1 hab; nlinarith)

/-! ## A row on its way -/

variable {w : Law} {H : ℝ} {m s C : ℝ → ℝ}

lemma Way.above_to (h : Way w H m s C) {b : EReal} (hb : b ≠ ⊥) : Tendsto (fun t => C t * above w (m t) (s t) b) atTop (𝓝 (expAbove H b)) := by
  induction b with
  | bot => exact absurd rfl hb
  | top => simp only [above_top, expAbove_top, mul_zero]; exact tendsto_const_nhds
  | coe b => exact h.sf b

lemma Way.above_zero (h : Way w H m s C) {b : EReal} (hb : b ≠ ⊥) : Tendsto (fun t => above w (m t) (s t) b) atTop (𝓝 0) := by
  refine ((h.above_to hb).div_atTop h.C_top).congr' ?_
  filter_upwards [h.C_pos] with t ht
  field_simp

lemma Way.chance_to (h : Way w H m s C) (hH : 0 < H) {a : ℝ} {b : EReal} (hab : (a : EReal) < b) :
    Tendsto (fun t => log (C t * chance w (m t) (s t) a b)) atTop (𝓝 (log H + log (mass H a b))) := by
  have p := sub_pos.2 (expAbove_lt hH hab)
  rw [mass_fall hH a hab, ← log_mul hH.ne' (div_pos p hH).ne', mul_div_cancel₀ _ hH.ne']
  refine Tendsto.log ?_ p.ne'
  refine ((h.above_to (EReal.coe_ne_bot a)).sub (h.above_to (ne_bot_of_gt hab))).congr fun t => ?_
  simp only [chance]; ring

lemma Way.row_to (h : Way w H m s C) (hH : 0 < H) {row : LineRow} (hf : Fits row) (hl : row.l ≠ ⊥) :
    Tendsto (fun t => rowLik w (m t) (s t) row) atTop (𝓝 (expRow H row)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hlr, hs⟩ := hf
  dsimp only at hlr hs hl
  induction l with
  | bot => exact absurd rfl hl
  | top => exact absurd hlr not_top_lt
  | coe l =>
    have hw := h.chance_to hH hlr
    have pw : ∀ᶠ t in atTop, 0 < C t * chance w (m t) (s t) l r := by
      have p := sub_pos.2 (expAbove_lt hH hlr)
      have q := (h.above_to (EReal.coe_ne_bot l)).sub (h.above_to (ne_bot_of_gt hlr))
      filter_upwards [q.eventually_const_lt p] with t ht
      simp only [chance]; linarith
    cases seen with
    | «at» y =>
      have hy := (h.pdf y).log (mul_pos hH (exp_pos _)).ne'
      have := (hy.sub hw).const_mul n
      have e : n * (log (H * exp (-(H * y))) - (log H + log (mass H l r))) = expRow H ⟨.at y, l, r, n⟩ := by
        rw [log_mul hH.ne' (exp_pos _).ne']; simp only [expRow]; ring
      rw [e] at this
      refine this.congr' ?_
      have py : ∀ᶠ t in atTop, 0 < C t * (w.pdf ((y - m t) / s t) / s t) := (h.pdf y).eventually_const_lt (mul_pos hH (exp_pos _))
      filter_upwards [h.C_pos, pw, py] with t hC h1 h2
      simp only [rowLik]
      rw [log_mul hC.ne' (pos_of_mul_pos_right h2 hC.le).ne', log_mul hC.ne' (pos_of_mul_pos_right h1 hC.le).ne']; ring
    | within a b =>
      obtain ⟨h1, h2, h3⟩ := hs
      induction a with
      | bot => exact absurd h1 (not_le.2 (EReal.bot_lt_coe l))
      | top => exact absurd h2 not_top_lt
      | coe a =>
        have hr := h.chance_to hH h2
        have pr : ∀ᶠ t in atTop, 0 < C t * chance w (m t) (s t) a b := by
          have p := sub_pos.2 (expAbove_lt hH h2)
          have q := (h.above_to (EReal.coe_ne_bot a)).sub (h.above_to (ne_bot_of_gt h2))
          filter_upwards [q.eventually_const_lt p] with t ht
          simp only [chance]; linarith
        have := (hr.sub hw).const_mul n
        have e : n * (log H + log (mass H a b) - (log H + log (mass H l r))) = expRow H ⟨.within a b, l, r, n⟩ := by simp only [expRow]; ring
        rw [e] at this
        refine this.congr' ?_
        filter_upwards [h.C_pos, pw, pr] with t hC h1 h2
        simp only [rowLik]
        rw [log_mul hC.ne' (pos_of_mul_pos_right h2 hC.le).ne', log_mul hC.ne' (pos_of_mul_pos_right h1 hC.le).ne']; ring

lemma Way.row_none (h : Way w H m s C) {row : LineRow} (hf : Fits row) (hl : row.l = ⊥) {b : EReal} (hb : row.seen = .within ⊥ b) :
    Tendsto (fun t => rowLik w (m t) (s t) row) atTop (𝓝 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hlr, hs⟩ := hf
  dsimp only at hlr hs hl hb
  subst hl hb
  have one : ∀ {e : EReal}, ⊥ < e → Tendsto (fun t => log (chance w (m t) (s t) ⊥ e)) atTop (𝓝 0) := fun {e} he => by
    have := ((h.above_zero he.ne').const_sub 1).log (by norm_num)
    simpa only [chance, above_bot, sub_zero, log_one] using this
  simpa [rowLik] using ((one hs.2.1).sub (one hlr)).const_mul n

lemma Way.lik_to (h : Way w H m s C) (hH : 0 < H) {rows : List LineRow} (hf : ∀ r ∈ rows, Fits r) (ha : FallAllowed rows) :
    Tendsto (fun t => lik w rows (m t) (s t)) atTop (𝓝 (fallLik H rows)) := by
  classical
  induction rows with
  | nil => simp [lik, fallLik]
  | cons r rows ih =>
    have h1 := ih (fun q hq => hf q (List.mem_cons_of_mem _ hq)) fun q hq => ha q (List.mem_cons_of_mem _ hq)
    simp only [lik, fallLik, List.map_cons, List.sum_cons] at h1 ⊢
    refine Tendsto.add ?_ h1
    split_ifs with hl
    · obtain ⟨b, hb⟩ := ha r List.mem_cons_self hl
      exact h.row_none (hf r List.mem_cons_self) hl hb
    · exact h.row_to hH (hf r List.mem_cons_self) hl

/-! ## The bounds -/

/-- `m` and `s` are allowed at a level with the critical value `c`, where `L` is the most that the log-likelihood comes to. -/
def Allowed (w : Law) (rows : List LineRow) (L c m s : ℝ) : Prop := 0 < s ∧ 2 * (L - lik w rows m s) ≤ c

lemma falling_core (w : Law) {rows : List LineRow} (hf : ∀ r ∈ rows, Fits r) (ha : FallAllowed rows) {H L c : ℝ} (hH : 0 < H) (hc : 2 * (L - fallLik H rows) < c)
    (M z y : ℝ) {ε : ℝ} (hε : 0 < ε) : ∃ m s, Allowed w rows L c m s ∧ m < M ∧ m + s * z < M ∧ w.sf ((y - m) / s) < ε ∧ (w = .normal ∨ w = .smallest → M < s) := by
  obtain ⟨m, s, C, h, hs⟩ := way_there w hH
  have h1 := ((h.lik_to hH hf ha).const_sub L).const_mul 2
  have h2 : ∀ᶠ t in atTop, w = .normal ∨ w = .smallest → M < s t := by
    by_cases hw : w = .normal ∨ w = .smallest
    · filter_upwards [(hs hw).eventually_gt_atTop M] with t ht _ using ht
    · exact .of_forall fun t ht => absurd ht hw
  have h0 := h.time 0
  simp only [mul_zero, add_zero] at h0
  obtain ⟨t, a1, a2, a3, a4, a5, a6⟩ := (h1.eventually_lt_const hc |>.and <| h.s_pos.and <| (h0.eventually_lt_atBot M).and <|
    ((h.time z).eventually_lt_atBot M).and <| ((h.above_zero (EReal.coe_ne_bot y)).eventually_lt_const hε).and h2).exists
  exact ⟨m t, s t, ⟨a2, a1.le⟩, a3, a4, a5, a6⟩

/-- Of **Theorem 1** of truncated.rst, the sentence "the four are reached" for the law that falls: for every rate `H` there are members, with the location going
down without end, whose log-likelihood tends to `X₊(H)`. -/
theorem open_falling_reached (w : Law) {rows : List LineRow} (h : ∀ r ∈ rows, r.Legal) (ha : FallAllowed rows) {H : ℝ} (hH : 0 < H) :
    ∃ m s : ℝ → ℝ, (∀ᶠ t in atTop, 0 < s t) ∧ Tendsto (fun t => lik w rows (m t) (s t)) atTop (𝓝 (fallLik H rows)) ∧ Tendsto m atTop atBot := by
  obtain ⟨m, s, C, hw, -⟩ := way_there w hH
  have h0 := hw.time 0
  simp only [mul_zero, add_zero] at h0
  exact ⟨m, s, hw.s_pos, hw.lik_to hH (fun r hr => fits_of_legal (h r hr)) ha, h0⟩

/-- **The corollary to Theorem 1** of truncated.rst, for the law that falls. `L` is the least upper bound of the log-likelihood, `X` that of `X₊(H)` over `H > 0`, and
`2 (L - X)` is below the critical value `c`. Then there are allowed members with a location, and with a time by which any given share has failed (`m + s * z`, with `z` the law's own
quantile), below any number; with a chance to live beyond any given `y` as near to 0 as one likes; and, for the normal law and the smallest value's, with a spread above any number. -/
theorem open_bounds_falling (w : Law) {rows : List LineRow} (h : ∀ r ∈ rows, r.Legal) (ha : FallAllowed rows) {L X c : ℝ}
    (hX : IsLUB ((fun H => fallLik H rows) '' Ioi 0) X) (hc : 2 * (L - X) < c) :
    (∀ M, ∃ m s, Allowed w rows L c m s ∧ m < M) ∧ (∀ z M, ∃ m s, Allowed w rows L c m s ∧ m + s * z < M) ∧
    (∀ y, ∀ ε > 0, ∃ m s, Allowed w rows L c m s ∧ w.sf ((y - m) / s) < ε) ∧
    (w = .normal ∨ w = .smallest → ∀ M, ∃ m s, Allowed w rows L c m s ∧ M < s) := by
  obtain ⟨_, ⟨H, hH, rfl⟩, hlt, -⟩ := hX.exists_between (show L - c / 2 < X by linarith)
  dsimp only at hlt
  have key := fun M z y (ε : ℝ) (hε : 0 < ε) => falling_core w (fun r hr => fits_of_legal (h r hr)) ha (L := L) (c := c) hH (by linarith) M z y hε
  refine ⟨fun M => ?_, fun z M => ?_, fun y ε hε => ?_, fun hw M => ?_⟩
  · obtain ⟨m, s, h1, h2, -⟩ := key M 0 0 1 one_pos; exact ⟨m, s, h1, h2⟩
  · obtain ⟨m, s, h1, -, h2, -⟩ := key M z 0 1 one_pos; exact ⟨m, s, h1, h2⟩
  · obtain ⟨m, s, h1, -, -, h2, -⟩ := key 0 0 y ε hε; exact ⟨m, s, h1, h2⟩
  · obtain ⟨m, s, h1, -, -, -, h2⟩ := key M 0 0 1 one_pos; exact ⟨m, s, h1, h2 hw⟩

/-! ## The mirror image -/

/-- The law of `-z`. -/
def Law.flip : Law → Law
  | normal => normal
  | logistic => logistic
  | smallest => largest
  | largest => smallest

lemma sf_flip (w : Law) (z : ℝ) : w.flip.sf (-z) = 1 - w.sf z := by
  cases w with
  | normal =>
    have h := area_eq_tail (-z)
    have hA := allArea_pos.ne'
    rw [neg_neg] at h
    simp only [Law.flip, Law.sf]
    rw [eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq hA]
    have h2 : tailN (-z) = area z := by rw [area_eq_tail z]
    rw [h2]; unfold tailN; ring
  | logistic =>
    simp only [Law.flip, Law.sf]
    rw [exp_neg]; have := exp_pos z; field_simp; ring
  | smallest => simp [Law.flip, Law.sf]
  | largest => simp [Law.flip, Law.sf]

lemma pdf_flip (w : Law) (z : ℝ) : w.flip.pdf (-z) = w.pdf z := by
  cases w with
  | normal => simp only [Law.flip, Law.pdf, bell_neg]
  | logistic =>
    simp only [Law.flip, Law.pdf]
    rw [exp_neg]; have := exp_pos z; field_simp; ring
  | smallest => simp [Law.flip, Law.pdf]
  | largest => simp [Law.flip, Law.pdf]

lemma above_flip (w : Law) (m s : ℝ) (e : EReal) : above w.flip (-m) s (-e) = 1 - above w m s e := by
  induction e with
  | bot => simp [above_top, above_bot]
  | top => simp [above_top, above_bot]
  | coe x =>
    rw [← EReal.coe_neg, above_coe, above_coe, ← sf_flip]; congr 1; ring

lemma chance_mirror (w : Law) (m s : ℝ) (a b : EReal) : chance w.flip (-m) s (-b) (-a) = chance w m s a b := by
  simp only [chance, above_flip]; ring

lemma rowLik_flip (w : Law) (m s : ℝ) (row : LineRow) : rowLik w.flip (-m) s row.flip = rowLik w m s row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    simp only [rowLik, LineRow.flip, chance_mirror]
    rw [show (-y - -m) / s = -((y - m) / s) by ring, pdf_flip]
  | within a b => simp only [rowLik, LineRow.flip, chance_mirror]

lemma lik_flip (w : Law) (rows : List LineRow) (m s : ℝ) : lik w.flip (rows.map LineRow.flip) (-m) s = lik w rows m s := by
  simp only [lik, List.map_map]
  congr 1
  exact List.map_congr_left fun r _ => rowLik_flip w m s r

lemma fits_flip {row : LineRow} (h : Fits row) : Fits row.flip := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨h1, h2⟩ := h
  refine ⟨EReal.neg_lt_neg_iff.2 h1, ?_⟩
  cases seen with
  | «at» y => exact ⟨by simpa [LineRow.flip] using EReal.neg_le_neg_iff.2 h2.2, by simpa [LineRow.flip] using EReal.neg_le_neg_iff.2 h2.1⟩
  | within a b => exact ⟨EReal.neg_le_neg_iff.2 h2.2.2, EReal.neg_lt_neg_iff.2 h2.2.1, EReal.neg_le_neg_iff.2 h2.1⟩

lemma fall_flip {rows : List LineRow} (h : RiseAllowed rows) : FallAllowed (rows.map LineRow.flip) := by
  intro r hr hl
  obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hr
  obtain ⟨a, ha⟩ := h q hq (EReal.neg_eq_bot_iff.1 hl)
  exact ⟨-a, by simp [LineRow.flip, ha]⟩

/-- The integral of the law that rises is that of the mirror image. -/
lemma mass_flip (k : ℝ) (a b : EReal) : mass k (-b) (-a) = mass (-k) a b := by
  unfold mass
  have hA : MeasurableSet {y : ℝ | -b < (y : EReal) ∧ (y : EReal) ≤ -a} :=
    (measurableSet_lt measurable_const measurable_coe_real_ereal).inter (measurableSet_le measurable_coe_real_ereal measurable_const)
  have hB : MeasurableSet {y : ℝ | a < (y : EReal) ∧ (y : EReal) ≤ b} :=
    (measurableSet_lt measurable_const measurable_coe_real_ereal).inter (measurableSet_le measurable_coe_real_ereal measurable_const)
  rw [← integral_indicator hA, ← integral_indicator hB, ← integral_neg_eq_self]
  refine integral_congr_ae ?_
  have n1 : ∀ᵐ y : ℝ, (y : EReal) ≠ a := by
    induction a with
    | bot => exact .of_forall fun y => EReal.coe_ne_bot y
    | top => exact .of_forall fun y => EReal.coe_ne_top y
    | coe a => filter_upwards [compl_mem_ae_iff.2 (measure_singleton (μ := volume) a)] with y hy h using hy (EReal.coe_eq_coe_iff.1 h)
  have n2 : ∀ᵐ y : ℝ, (y : EReal) ≠ b := by
    induction b with
    | bot => exact .of_forall fun y => EReal.coe_ne_bot y
    | top => exact .of_forall fun y => EReal.coe_ne_top y
    | coe b => filter_upwards [compl_mem_ae_iff.2 (measure_singleton (μ := volume) b)] with y hy h using hy (EReal.coe_eq_coe_iff.1 h)
  filter_upwards [n1, n2] with y h1 h2
  have e : (-b < ((-y : ℝ) : EReal) ∧ ((-y : ℝ) : EReal) ≤ -a) ↔ (a < (y : EReal) ∧ (y : EReal) ≤ b) := by
    rw [EReal.coe_neg, EReal.neg_lt_neg_iff, EReal.neg_le_neg_iff]
    exact ⟨fun h => ⟨lt_of_le_of_ne h.2 (Ne.symm h1), h.1.le⟩, fun h => ⟨lt_of_le_of_ne h.2 h2, h.1.le⟩⟩
  simp only [indicator, mem_setOf_eq, e]
  congr 1; ring_nf

lemma riseLik_eq (H : ℝ) (rows : List LineRow) : riseLik H rows = fallLik H (rows.map LineRow.flip) := by
  classical
  simp only [riseLik, fallLik, List.map_map]
  congr 1
  refine List.map_congr_left fun r _ => ?_
  obtain ⟨seen, l, r, n⟩ := r
  simp only [Function.comp_apply, LineRow.flip, EReal.neg_eq_bot_iff]
  split_ifs with h
  · rfl
  · cases seen with
    | «at» y => simp only [expRow, mass_flip]; congr 3; ring_nf
    | within a b => simp only [expRow, mass_flip]

/-- The mirror image of `open_falling_reached`: for every rate `H` there are members, with the location going up without end, whose log-likelihood tends to `X₋(H)`. -/
theorem open_rising_reached (w : Law) {rows : List LineRow} (h : ∀ r ∈ rows, r.Legal) (ha : RiseAllowed rows) {H : ℝ} (hH : 0 < H) :
    ∃ m s : ℝ → ℝ, (∀ᶠ t in atTop, 0 < s t) ∧ Tendsto (fun t => lik w rows (m t) (s t)) atTop (𝓝 (riseLik H rows)) ∧ Tendsto m atTop atTop := by
  obtain ⟨m, s, C, hw, -⟩ := way_there w.flip hH
  have h0 := hw.time 0
  simp only [mul_zero, add_zero] at h0
  have hf : ∀ r ∈ rows.map LineRow.flip, Fits r := fun r hr => by
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hr; exact fits_flip (fits_of_legal (h q hq))
  refine ⟨fun t => -m t, s, hw.s_pos, ?_, tendsto_neg_atBot_atTop.comp h0⟩
  rw [riseLik_eq]
  refine (hw.lik_to hH hf (fall_flip ha)).congr fun t => ?_
  rw [← lik_flip w rows (-m t), neg_neg]

/-- **The corollary to Theorem 1** of truncated.rst, for the law that rises, the mirror image: `X` is the least upper bound of `X₋(H)`. There are allowed members with a location, and
with a time by which any given share has failed, above any number; with a chance to live beyond any given `y` as near to 1 as one likes; and, for the normal law and the largest value's,
with a spread above any number. -/
theorem open_bounds_rising (w : Law) {rows : List LineRow} (h : ∀ r ∈ rows, r.Legal) (ha : RiseAllowed rows) {L X c : ℝ}
    (hX : IsLUB ((fun H => riseLik H rows) '' Ioi 0) X) (hc : 2 * (L - X) < c) :
    (∀ M, ∃ m s, Allowed w rows L c m s ∧ M < m) ∧ (∀ z M, ∃ m s, Allowed w rows L c m s ∧ M < m + s * z) ∧
    (∀ y, ∀ ε > 0, ∃ m s, Allowed w rows L c m s ∧ 1 - ε < w.sf ((y - m) / s)) ∧
    (w = .normal ∨ w = .largest → ∀ M, ∃ m s, Allowed w rows L c m s ∧ M < s) := by
  obtain ⟨_, ⟨H, hH, rfl⟩, hlt, -⟩ := hX.exists_between (show L - c / 2 < X by linarith)
  dsimp only at hlt
  rw [riseLik_eq] at hlt
  have hf : ∀ r ∈ rows.map LineRow.flip, Fits r := fun r hr => by
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hr; exact fits_flip (fits_of_legal (h q hq))
  have key := fun M z y (ε : ℝ) (hε : 0 < ε) => falling_core w.flip hf (fall_flip ha) (L := L) (c := c) hH (by linarith) M z y hε
  have back : ∀ {m s}, Allowed w.flip (rows.map LineRow.flip) L c m s → Allowed w rows L c (-m) s := fun {m s} h => by
    refine ⟨h.1, ?_⟩
    rw [← lik_flip w rows (-m), neg_neg]; exact h.2
  refine ⟨fun M => ?_, fun z M => ?_, fun y ε hε => ?_, fun hw M => ?_⟩
  · obtain ⟨m, s, h1, h2, -⟩ := key (-M) 0 0 1 one_pos; exact ⟨-m, s, back h1, by linarith⟩
  · obtain ⟨m, s, h1, -, h2, -⟩ := key (-M) (-z) 0 1 one_pos; exact ⟨-m, s, back h1, by linarith⟩
  · obtain ⟨m, s, h1, -, -, h2, -⟩ := key 0 0 (-y) ε hε
    refine ⟨-m, s, back h1, ?_⟩
    rw [show (-y - m) / s = -((y - -m) / s) by ring, sf_flip] at h2; linarith
  · obtain ⟨m, s, h1, -, -, -, h2⟩ := key M 0 0 1 one_pos
    exact ⟨-m, s, back h1, h2 (by rcases hw with rfl | rfl <;> simp [Law.flip])⟩

/-- **The corollary to Theorem 1** of truncated.rst, for a law of the log of the age that falls (`LogNormal`, `LogLogistic`, `Weibull`), in the package's parameters: `alpha = exp m` and
the time by which a given share has failed go down to 0, and `beta = 1 / s` does for the Weibull. -/
theorem open_bounds_falling_log (w : Law) {rows : List LineRow} (h : ∀ r ∈ rows, r.Legal) (ha : FallAllowed rows) {L X c : ℝ}
    (hX : IsLUB ((fun H => fallLik H rows) '' Ioi 0) X) (hc : 2 * (L - X) < c) {A : ℝ} (hA : 0 < A) :
    (∃ m s, Allowed w rows L c m s ∧ exp m < A) ∧ (∀ z, ∃ m s, Allowed w rows L c m s ∧ exp (m + s * z) < A) ∧
    (w = .normal ∨ w = .smallest → ∃ m s, Allowed w rows L c m s ∧ 1 / s < A) := by
  obtain ⟨h1, h2, -, h4⟩ := open_bounds_falling w h ha hX hc
  refine ⟨?_, fun z => ?_, fun hw => ?_⟩
  · obtain ⟨m, s, a, b⟩ := h1 (log A); exact ⟨m, s, a, (lt_log_iff_exp_lt hA).1 b⟩
  · obtain ⟨m, s, a, b⟩ := h2 z (log A); exact ⟨m, s, a, (lt_log_iff_exp_lt hA).1 b⟩
  · obtain ⟨m, s, a, b⟩ := h4 hw (1 / A); exact ⟨m, s, a, (one_div_lt a.1 hA).2 b⟩

/-- The mirror image: `alpha` and the time by which a given share has failed go up without end. (`1 / beta` does for a law that the package does not have, the largest value's of the log.) -/
theorem open_bounds_rising_log (w : Law) {rows : List LineRow} (h : ∀ r ∈ rows, r.Legal) (ha : RiseAllowed rows) {L X c : ℝ}
    (hX : IsLUB ((fun H => riseLik H rows) '' Ioi 0) X) (hc : 2 * (L - X) < c) {A : ℝ} (hA : 0 < A) :
    (∃ m s, Allowed w rows L c m s ∧ A < exp m) ∧ (∀ z, ∃ m s, Allowed w rows L c m s ∧ A < exp (m + s * z)) := by
  obtain ⟨h1, h2, -⟩ := open_bounds_rising w h ha hX hc
  refine ⟨?_, fun z => ?_⟩
  · obtain ⟨m, s, a, b⟩ := h1 (log A); exact ⟨m, s, a, (log_lt_iff_lt_exp hA).1 b⟩
  · obtain ⟨m, s, a, b⟩ := h2 z (log A); exact ⟨m, s, a, (log_lt_iff_lt_exp hA).1 b⟩

#print axioms open_falling_reached
#print axioms open_rising_reached
#print axioms open_bounds_falling
#print axioms open_bounds_rising
#print axioms open_bounds_falling_log
#print axioms open_bounds_rising_log

end Surpyval.TruncatedOpenBounds
