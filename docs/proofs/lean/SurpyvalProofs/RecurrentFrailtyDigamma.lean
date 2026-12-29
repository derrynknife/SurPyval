import Mathlib

/-!
# The digamma function and its slope

What the section "The nested fit in hand" of `recurrent_frailty.rst` uses of the gamma function:
`gammaC a = a log a - log Γ(a)`, whose slope less 1 is `gap a = log a - F(a)`, with `F` the digamma
function; `gap` is above 0, falls, and goes to 0; and `F'(a) - 1 / a` is above 0 and falls.
-/

open Real Set Filter Topology

namespace Surpyval.RecurrentFrailtyDigamma

/-- `c(a) = a log a - log Γ(a)`. -/
noncomputable def gammaC (a : ℝ) : ℝ := a * log a - log (Gamma a)

/-- The digamma function `F`: the slope of `log Γ`. -/
noncomputable def digamma (a : ℝ) : ℝ := deriv Gamma a / Gamma a

/-- `k(a) = log a - F(a)`. -/
noncomputable def gap (a : ℝ) : ℝ := log a - digamma a

/-- `F'(a) - 1 / a`, as a series; that it is that is `digamma_hasDerivAt`. -/
noncomputable def bend (a : ℝ) : ℝ := ∑' n : ℕ, 1 / ((a + n) ^ 2 * (a + n + 1))

lemma gamma_differentiableAt {a : ℝ} (ha : 0 < a) : DifferentiableAt ℝ Gamma a :=
  differentiableAt_Gamma fun m => by
    have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    linarith

lemma logGamma_hasDerivAt {a : ℝ} (ha : 0 < a) : HasDerivAt (fun a => log (Gamma a)) (digamma a) a :=
  (gamma_differentiableAt ha).hasDerivAt.log (Gamma_pos_of_pos ha).ne'

lemma gammaC_hasDerivAt {a : ℝ} (ha : 0 < a) : HasDerivAt gammaC (1 + gap a) a := by
  have h := ((hasDerivAt_id a).mul (hasDerivAt_log ha.ne')).sub (logGamma_hasDerivAt ha)
  refine h.congr_deriv ?_
  rw [show (id a : ℝ) = a from rfl, mul_inv_cancel₀ ha.ne', gap]
  ring

lemma digamma_step {a : ℝ} (ha : 0 < a) : digamma (a + 1) = digamma a + 1 / a := by
  have h1 : HasDerivAt (fun x => Gamma (x + 1)) (deriv Gamma (a + 1)) a := by
    have := (gamma_differentiableAt (show 0 < a + 1 by linarith)).hasDerivAt
    exact HasDerivAt.comp_add_const a 1 this
  have h2 : HasDerivAt (fun x => x * Gamma x) (1 * Gamma a + a * deriv Gamma a) a :=
    (hasDerivAt_id a).mul (gamma_differentiableAt ha).hasDerivAt
  have h3 : (fun x => Gamma (x + 1)) =ᶠ[𝓝 a] fun x => x * Gamma x := by
    filter_upwards [lt_mem_nhds ha] with x hx using Gamma_add_one hx.ne'
  have h4 := (h2.congr_of_eventuallyEq h3).unique h1
  have hg := Gamma_pos_of_pos ha
  rw [digamma, digamma, ← h4, Gamma_add_one ha.ne']
  field_simp
  ring

/-- One step of `gap`. -/
noncomputable def drop (x : ℝ) : ℝ := 1 / x - log (1 + 1 / x)

lemma gap_step {a : ℝ} (ha : 0 < a) : gap a = drop a + gap (a + 1) := by
  have : log (1 + 1 / a) = log (a + 1) - log a := by
    rw [← log_div (by positivity) ha.ne']; congr 1; field_simp
  rw [gap, gap, digamma_step ha, drop, this]
  ring

lemma drop_pos {x : ℝ} (hx : 0 < x) : 0 < drop x := by
  have h := log_lt_sub_one_of_pos (show 0 < 1 + 1 / x by positivity) (by
    have : 0 < 1 / x := by positivity
    linarith)
  unfold drop; linarith

lemma drop_hasDerivAt {x : ℝ} (hx : 0 < x) : HasDerivAt drop (-(1 / (x ^ 2 * (x + 1)))) x := by
  have h1 : HasDerivAt (fun x : ℝ => 1 / x) (-(1 / x ^ 2)) x := by
    simpa [one_div] using hasDerivAt_inv hx.ne'
  have h2 := h1.sub ((h1.const_add 1).log (by positivity))
  refine HasDerivAt.congr_deriv (f := drop) h2 ?_
  field_simp
  ring

/-- The slope of the log of the gamma function is next to the log. -/
lemma gap_nonneg {a : ℝ} (ha : 0 < a) : 0 ≤ gap a := by
  have h := convexOn_log_Gamma.le_slope_of_hasDerivAt (x := a) (y := a + 1) ha (show 0 < a + 1 by linarith) (by linarith)
    (logGamma_hasDerivAt ha)
  rw [slope_def_field, Function.comp, Function.comp, Gamma_add_one ha.ne',
    log_mul ha.ne' (Gamma_pos_of_pos ha).ne'] at h
  have e : (log a + log (Gamma a) - log (Gamma a)) / (a + 1 - a) = log a := by
    rw [add_sub_cancel_right, add_sub_cancel_left, div_one]
  rw [e] at h
  unfold gap; linarith

lemma gap_le {a : ℝ} (ha : 0 < a) : gap (a + 1) ≤ log (a + 1) - log a := by
  have h := convexOn_log_Gamma.slope_le_of_hasDerivAt (x := a) (y := a + 1) ha (show 0 < a + 1 by linarith) (by linarith)
    (logGamma_hasDerivAt (by linarith))
  rw [slope_def_field, Function.comp, Function.comp, Gamma_add_one ha.ne',
    log_mul ha.ne' (Gamma_pos_of_pos ha).ne'] at h
  have e : (log a + log (Gamma a) - log (Gamma a)) / (a + 1 - a) = log a := by
    rw [add_sub_cancel_right, add_sub_cancel_left, div_one]
  rw [e] at h
  unfold gap; linarith

/-- `k(a)` goes to 0 as `a` grows. -/
lemma gap_tendsto : Tendsto gap atTop (𝓝 0) := by
  have h1 : Tendsto (fun a : ℝ => 1 / (a - 1)) atTop (𝓝 0) :=
    (tendsto_id.atTop_add tendsto_const_nhds : Tendsto (fun a : ℝ => a + -1) atTop atTop).const_div_atTop 1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h1 ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with a ha using gap_nonneg ha
  · filter_upwards [eventually_gt_atTop 1] with a ha
    have h2 := gap_le (show 0 < a - 1 by linarith)
    rw [sub_add_cancel] at h2
    refine h2.trans ?_
    rw [← log_div (by linarith) (by linarith)]
    have h3 := log_le_sub_one_of_pos (show 0 < a / (a - 1) by apply div_pos <;> linarith)
    refine h3.trans (le_of_eq ?_)
    have : a - 1 ≠ 0 := by linarith
    field_simp; ring

lemma gap_hasSum {a : ℝ} (ha : 0 < a) : HasSum (fun n : ℕ => drop (a + n)) (gap a) := by
  have hp : ∀ n : ℕ, 0 < a + n := fun n => by positivity
  rw [hasSum_iff_tendsto_nat_of_nonneg fun n => (drop_pos (hp n)).le]
  have h : ∀ N : ℕ, ∑ n ∈ Finset.range N, drop (a + n) = gap a - gap (a + N) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [Finset.sum_range_succ, ih, gap_step (hp N), Nat.cast_succ, ← add_assoc]; ring
  simp only [h]
  have h1 : Tendsto (fun N : ℕ => gap (a + N)) atTop (𝓝 0) :=
    gap_tendsto.comp (tendsto_const_nhds.add_atTop tendsto_natCast_atTop_atTop)
  simpa using tendsto_const_nhds.sub h1

lemma bend_summable {a : ℝ} (ha : 0 < a) : Summable fun n : ℕ => 1 / ((a + n) ^ 2 * (a + n + 1)) := by
  rw [← summable_nat_add_iff 1]
  have h := (summable_nat_add_iff 1).2 (Real.summable_one_div_nat_pow.2 (by norm_num : 1 < 2))
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) h
  refine one_div_le_one_div_of_le (by positivity) ?_
  have h1 : (0 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by positivity
  have h2 : ((n + 1 : ℕ) : ℝ) ^ 2 ≤ (a + (n + 1 : ℕ)) ^ 2 := by gcongr; linarith
  have h3 : 0 ≤ (a + ((n + 1 : ℕ) : ℝ)) ^ 2 := by positivity
  nlinarith [mul_nonneg h3 (show 0 ≤ a + ((n + 1 : ℕ) : ℝ) by positivity)]

lemma bend_le {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) : bend b ≤ bend a := by
  refine (bend_summable (ha.trans_le hab)).tsum_le_tsum (fun n => ?_) (bend_summable ha)
  refine one_div_le_one_div_of_le (by positivity) ?_
  gcongr

lemma bend_pos {a : ℝ} (ha : 0 < a) : 0 < bend a :=
  (bend_summable ha).tsum_pos (fun n => by positivity) 0 (by positivity)

lemma gap_hasDerivAt {a : ℝ} (ha : 0 < a) : HasDerivAt gap (-bend a) a := by
  have hs : ∀ y ∈ Ioi (a / 2), 0 < y := fun y hy => lt_trans (by positivity) (mem_Ioi.1 hy)
  have h := hasDerivAt_tsum_of_isPreconnected (g := fun (n : ℕ) x => drop (x + n))
    (g' := fun n x => -(1 / ((x + n) ^ 2 * (x + n + 1)))) (bend_summable (show 0 < a / 2 by positivity))
    isOpen_Ioi (convex_Ioi _).isPreconnected
    (fun n y hy => HasDerivAt.comp_add_const y (n : ℝ) (drop_hasDerivAt (by have := hs y hy; positivity)))
    (fun n y hy => by
      have h0 := hs y hy
      have h1 : a / 2 ≤ y := (mem_Ioi.1 hy).le
      rw [norm_neg, Real.norm_of_nonneg (by positivity)]
      refine one_div_le_one_div_of_le (by positivity) ?_
      gcongr)
    (show a ∈ Ioi (a / 2) from mem_Ioi.2 (by linarith)) (gap_hasSum ha).summable
    (show a ∈ Ioi (a / 2) from mem_Ioi.2 (by linarith))
  rw [tsum_neg] at h
  refine h.congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds ha] with x hx using (gap_hasSum hx).tsum_eq.symm

/-- The slope of the digamma function: `bend a` is `F'(a) - 1 / a`. -/
theorem digamma_hasDerivAt {a : ℝ} (ha : 0 < a) : HasDerivAt digamma (1 / a + bend a) a := by
  have h := (hasDerivAt_log ha.ne').sub (gap_hasDerivAt ha)
  have e : digamma = fun x => log x - gap x := by ext x; simp [gap]
  rw [e]; convert h using 1; ring

lemma bend_eq {a : ℝ} (ha : 0 < a) : bend a = deriv digamma a - 1 / a := by
  rw [(digamma_hasDerivAt ha).deriv]; ring

lemma gap_pos {a : ℝ} (ha : 0 < a) : 0 < gap a := by
  rw [gap_step ha]; have := drop_pos ha; have := gap_nonneg (show 0 < a + 1 by linarith); linarith

/-- `k` falls. -/
lemma gap_strictAnti : StrictAntiOn gap (Ioi 0) := by
  refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun a ha => (gap_hasDerivAt ha).continuousAt.continuousWithinAt) ?_
  intro a ha
  rw [interior_Ioi] at ha
  rw [(gap_hasDerivAt ha).deriv]
  have := bend_pos ha; linarith

/-- `c` is above its chord by at most the square of the length over 8 times `F' - 1 / a` at the lower
end. -/
theorem gammaC_chord {a₁ a₂ : ℝ} (h1 : 0 < a₁) (h12 : a₁ ≤ a₂) {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) (hst : s + t = 1) :
    gammaC (s * a₁ + t * a₂) ≤ s * gammaC a₁ + t * gammaC a₂ + (a₂ - a₁) ^ 2 / 8 * bend a₁ := by
  have hpos : ∀ x ∈ Icc a₁ a₂, 0 < x := fun x hx => h1.trans_le hx.1
  have hd : ∀ x, 0 < x → HasDerivAt (fun x => bend a₁ / 2 * x ^ 2 + gammaC x) (bend a₁ * x + (1 + gap x)) x :=
    fun x hx => by
      have := ((hasDerivAt_pow 2 x).const_mul (bend a₁ / 2)).add (gammaC_hasDerivAt hx)
      exact this.congr_deriv (by push_cast; ring)
  have hm : MonotoneOn (fun x => bend a₁ * x + (1 + gap x)) (Icc a₁ a₂) := by
    have hd2 : ∀ x, 0 < x → HasDerivAt (fun x => bend a₁ * x + (1 + gap x)) (bend a₁ - bend x) x := fun x hx => by
      have := ((hasDerivAt_id x).const_mul (bend a₁)).add ((gap_hasDerivAt hx).const_add 1)
      exact this.congr_deriv (by ring)
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun x hx => (hd2 x (hpos x hx)).continuousAt.continuousWithinAt)
      (fun x hx => (hd2 x (hpos x (interior_subset hx))).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(hd2 x (hpos x (interior_subset hx))).deriv]
    have := bend_le h1 (interior_subset hx).1; linarith
  have hconv : ConvexOn ℝ (Icc a₁ a₂) fun x => bend a₁ / 2 * x ^ 2 + gammaC x := by
    refine MonotoneOn.convexOn_of_deriv (convex_Icc _ _)
      (fun x hx => (hd x (hpos x hx)).continuousAt.continuousWithinAt)
      (fun x hx => (hd x (hpos x (interior_subset hx))).differentiableAt.differentiableWithinAt) ?_
    intro x hx y hy hxy
    rw [(hd x (hpos x (interior_subset hx))).deriv, (hd y (hpos y (interior_subset hy))).deriv]
    exact hm (interior_subset hx) (interior_subset hy) hxy
  have h := hconv.2 (left_mem_Icc.2 h12) (right_mem_Icc.2 h12) hs ht hst
  simp only [smul_eq_mul] at h
  obtain rfl : t = 1 - s := by linarith
  have h4 : bend a₁ / 2 * (s * (1 - s) * (a₂ - a₁) ^ 2) ≤ bend a₁ / 2 * (1 / 4 * (a₂ - a₁) ^ 2) := by
    have := (bend_pos h1).le
    have : s * (1 - s) ≤ 1 / 4 := by nlinarith [sq_nonneg (s - 1 / 2)]
    gcongr
  linarith

end Surpyval.RecurrentFrailtyDigamma

#print axioms Surpyval.RecurrentFrailtyDigamma.digamma_hasDerivAt
#print axioms Surpyval.RecurrentFrailtyDigamma.gammaC_chord
