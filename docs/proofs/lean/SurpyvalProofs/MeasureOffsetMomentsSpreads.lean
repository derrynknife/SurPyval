import SurpyvalProofs.MeasureOffsetMomentsOthers

/-!
# One window with an end: how wide the ages can be spread

Theorem 6 of `docs/proofs/moments_offset_windows.rst`. The window is `(a, b]` with `-∞ ≤ a < b < ∞`, and a Weibull with an offset `γ < b` has the mean `m` given the window.

* `spread_from_start` (part 1): if `γ ≥ a` its variance is below `V_γ`, which is no more than `V_a`.
* `spread_and_tilt` (part 2): if `γ ≤ a` its variance is below that of `T` for a shape above 1, the same for a shape of 1, and above it for a shape below 1.
* `spread_most` (part 3): in any case it is below the larger of `V_a` and `V_T`, and `widest_or_tilt`: that is `V_a` if `m` is before the middle of the window, and `V_T` if it is after it.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsSpreads

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsWindow MeasureOffsetMomentsDensity
  MeasureOffsetMomentsOthers

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Turns of a function that rises but for a factor -/

lemma two_inside {u : WithBot ℝ} {b : WithTop ℝ} (h : (openWindow u b).Nonempty) : ∃ x ∈ openWindow u b, ∃ y ∈ openWindow u b, x < y := by
  obtain ⟨x, hx⟩ := h
  obtain ⟨y, h1, h2⟩ := (((eventually_mem_set.mpr (after_open.mem_nhds hx)).filter_mono (nhdsWithin_le_nhds (s := Ioi x))).and (self_mem_nhdsWithin : Ioi x ∈ 𝓝[>] x)).exists
  exact ⟨x, hx, y, h1, h2⟩

/-- It does not go from above 0 to below. -/
lemma rising_turns {f q : ℝ → ℝ} {S : Set ℝ} (hq : ∀ x ∈ S, 0 < q x) (h : StrictMonoOn (fun x => q x * f x) S) : ¬TurnsFrom 1 2 f S := fun t => by
  obtain ⟨x, hx, y, hy, hxy, h1, h2⟩ := two_points t
  have := h hx hy hxy
  simp only [one_mul] at h1
  have a := mul_pos (hq x hx) h1
  have b := mul_pos (hq y hy) h2
  simp only at this; linarith

/-- And is not 0 throughout. -/
lemma rising_differs {f q : ℝ → ℝ} {u : WithBot ℝ} {b : WithTop ℝ} (hn : (openWindow u b).Nonempty) (h : StrictMonoOn (fun x => q x * f x) (openWindow u b)) : ∃ x ∈ openWindow u b, f x ≠ 0 := by
  obtain ⟨x, hx, y, hy, hxy⟩ := two_inside hn
  by_contra k
  push Not at k
  have := h hx hy hxy
  simp only [k x hx, k y hy, mul_zero, lt_irrefl] at this

/-- **The step of Theorem 6**: two laws with the same mean of which the log of the ratio of the densities has a slope that strictly rises, but for a factor above 0. The first is spread wider. -/
theorem wider {w₁ r₁ w₂ r₂ q : ℝ → ℝ} {u₁ a₁ a₂ : WithBot ℝ} {u₂ : ℝ} {b : WithTop ℝ} (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ ≤ (u₂ : WithBot ℝ))
    (e : meanOf (lawBy w₁ a₁ b) = meanOf (lawBy w₂ a₂ b)) (hq : ∀ x ∈ openWindow (u₂ : WithBot ℝ) b, 0 < q x)
    (h : StrictMonoOn (fun x => q x * (r₁ x - r₂ x)) (openWindow u₂ b)) : varOf (lawBy w₂ a₂ b) < varOf (lawBy w₁ a₁ b) := by
  obtain ⟨x, hx, hn⟩ := rising_differs G.some h
  exact var_order F G hu (not_same F G hu ⟨x, hx, sub_ne_zero.mp hn⟩) e (rising_turns hq h)

/-! ## The Weibull with its start -/

section Weib

variable {γ α β a : ℝ} {b : WithTop ℝ}

lemma weibull_early (hα : 0 < α) (hβ : 0 < β) (hγ : γ ≤ a) (hab : (a : WithTop ℝ) < b) : Begins (offsetDens γ α β) (logSlope γ (α ^ (-β)) β) a a b := by
  have s : Sees γ a b := by
    obtain ⟨d, d1, d2⟩ := exists_between hab
    lift d to ℝ using (d2.trans_le le_top).ne
    exact ⟨(WithTop.coe_le_coe.mpr hγ).trans_lt hab, d, WithBot.coe_lt_coe.mpr (WithTop.coe_lt_coe.mp d1), d2.le⟩
  have := weibull_begins hα hβ s
  rwa [max_eq_left (WithBot.coe_le_coe.mpr hγ)] at this

lemma weibull_late {a : WithBot ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : a ≤ (γ : WithBot ℝ)) (hb : (γ : WithTop ℝ) < b) : Begins (offsetDens γ α β) (logSlope γ (α ^ (-β)) β) γ a b := by
  have s : Sees γ a b := by
    obtain ⟨d, d1, d2⟩ := exists_between hb
    lift d to ℝ using (d2.trans_le le_top).ne
    exact ⟨hb, d, hγ.trans_lt (WithBot.coe_lt_coe.mpr (WithTop.coe_lt_coe.mp d1)), d2.le⟩
  have := weibull_begins hα hβ s
  rwa [max_eq_right hγ] at this

/-- `(x - γ)` times the slope of the log of the density. -/
lemma logSlope_mul {c x : ℝ} (hx : γ < x) : (x - γ) * logSlope γ c β x = (β - 1) - c * β * (x - γ) ^ β := by
  have h0 := sub_pos.mpr hx
  rw [logSlope, mul_sub, mul_div_cancel₀ _ h0.ne', rpow_sub_one h0.ne']; field_simp

/-- The slope falls for a shape above 1 and rises for one below. -/
lemma logSlope_ways {c : ℝ} (hc : 0 < c) (hβ : 0 < β) {x y : ℝ} (hx : γ < x) (hxy : x < y) :
    (1 < β → logSlope γ c β y < logSlope γ c β x) ∧ (β < 1 → logSlope γ c β x < logSlope γ c β y) := by
  have h0 := sub_pos.mpr hx
  have h1 : 0 < y - γ := by linarith
  have h2 : x - γ < y - γ := by linarith
  have cb := mul_pos hc hβ
  unfold logSlope
  constructor <;> intro h
  · have a := div_lt_div_of_pos_left (show 0 < β - 1 by linarith) h0 h2
    have b := mul_lt_mul_of_pos_left (rpow_lt_rpow h0.le h2 (show 0 < β - 1 by linarith)) cb
    linarith
  · have a := div_lt_div_of_pos_left (show 0 < 1 - β by linarith) h0 h2
    have b := mul_lt_mul_of_pos_left (rpow_lt_rpow_of_neg h0 h2 (show β - 1 < 0 by linarith)) cb
    have e1 : (β - 1) / (x - γ) = -((1 - β) / (x - γ)) := by ring
    have e2 : (β - 1) / (y - γ) = -((1 - β) / (y - γ)) := by ring
    rw [e1, e2]; linarith

end Weib

/-! ## Laws with the same density but for a factor -/

lemma law_scaled {w₁ r₁ w₂ r₂ : ℝ → ℝ} {u₁ u₂ a : WithBot ℝ} {b : WithTop ℝ} (F : Begins w₁ r₁ u₁ a b) (G : Begins w₂ r₂ u₂ a b) {C : ℝ} (hC : 0 < C)
    (h : ∀ x ∈ span a b, w₁ x = C * w₂ x) : lawBy w₁ a b = lawBy w₂ a b := by
  have p1 := F.probability
  have p2 := G.probability
  refine Measure.eq_of_cdf _ _ (StieltjesFunction.ext fun x => ?_)
  have m := span_meas a b
  rw [cdf_eq_real, cdf_eq_real, F.real measurableSet_Iic, G.real measurableSet_Iic, setIntegral_congr_fun m h,
    setIntegral_congr_fun (g := fun x => C * w₂ x) (m.inter measurableSet_Iic) fun x hx => h x hx.1, integral_const_mul, integral_const_mul, mul_div_mul_left _ _ hC.ne']

lemma tilt_real {c a b : ℝ} (hab : a < b) : Begins (fun x => exp (c * x)) (fun _ => c) a a b := tilt_begins (WithBot.coe_lt_coe.mpr hab) fun h => absurd h WithBot.coe_ne_bot

/-- An Exponential given a window that starts no earlier is a `T`. -/
lemma exponential_is_tilt {γ α a b : ℝ} (hα : 0 < α) (hγ : γ ≤ a) (hab : a < b) : lawGiven γ α 1 a b = tiltLaw (-(1 / α)) a b := by
  refine law_scaled (weibull_early hα one_pos hγ (WithTop.coe_lt_coe.mpr hab)) (tilt_real hab) (C := 1 / α * exp (γ / α)) (by positivity) fun x hx => ?_
  rw [span_real] at hx
  have h0 : 0 < x - γ := by linarith [hx.1]
  rw [offsetDens, ite_eq_right (not_le.mpr (by linarith [hx.1])), MeasureWindowMoments.dens_rate hα h0, MeasureWindowWeibull.rate, sub_self, rpow_zero, rpow_one, rpow_neg hα.le, rpow_one, mul_one,
    mul_one, mul_assoc, ← exp_add, one_div]
  congr 2; field_simp; ring

/-! ## Theorem 6 -/

/-- **Theorem 6, part 1**. Let a Weibull start in the window or at its start. Given the window its variance is below `V_γ`, that of the power law on `(γ, b]` with the same mean, and that is no
more than `V_a`. The window can be without a start. -/
theorem spread_from_start {γ α β b : ℝ} {a : WithBot ℝ} (hα : 0 < α) (hβ : 0 < β) (ha : a ≤ (γ : WithBot ℝ)) (hb : γ < b) :
    varOf (lawGiven γ α β a b) < widest b (meanOf (lawGiven γ α β a b)) γ ∧ widest b (meanOf (lawGiven γ α β a b)) γ ≤ widest b (meanOf (lawGiven γ α β a b)) a := by
  have F := weibull_late hα hβ ha (WithTop.coe_lt_coe.mpr hb)
  have m1 : γ < meanOf (lawGiven γ α β a b) := WithBot.coe_lt_coe.mp F.mean_inside.1
  have m2 : meanOf (lawGiven γ α β a b) < b := WithTop.coe_lt_coe.mp F.mean_inside.2
  obtain ⟨e1, ⟨-, e2⟩, -⟩ := rising_numbers m1 m2
  have G := power_begins (m1.trans m2) (Or.inr ⟨rfl, rising_exponent m1 m2⟩)
  have c := rpow_pos_of_pos hα (-β)
  constructor
  · rw [← e2]
    refine wider (q := fun x => x - γ) G F le_rfl e1 (fun x hx => sub_pos.mpr (WithBot.coe_lt_coe.mp hx.1)) fun x hx y hy hxy => ?_
    have hx := WithBot.coe_lt_coe.mp hx.1
    have hy := WithBot.coe_lt_coe.mp hy.1
    have p := mul_lt_mul_of_pos_left (rpow_lt_rpow (sub_pos.mpr hx).le (show x - γ < y - γ by linarith) hβ) (mul_pos c hβ)
    simp only
    rw [mul_sub, mul_sub, logSlope_mul hx, logSlope_mul hy, mul_div_cancel₀ _ (sub_pos.mpr hx).ne', mul_div_cancel₀ _ (sub_pos.mpr hy).ne']
    linarith
  · obtain ⟨f1, f2⟩ := widest_falls m2
    induction a using WithBot.recBotCoe with
    | bot => exact (f2 γ m1).2.le
    | coe a =>
      rcases (WithBot.coe_le_coe.mp ha).eq_or_lt with q | q
      · rw [q]
      · exact (f1 a γ q m1).le

/-- **Theorem 6, part 2**. Let a Weibull start no later than the window, and let `T` have its mean given the window. Its variance given the window is below `V_T` for a shape above 1, `V_T` for a shape
of 1, and above `V_T` for one below 1. -/
theorem spread_and_tilt {γ α β a b c : ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : γ ≤ a) (hab : a < b) (hc : meanOf (tiltLaw c a b) = meanOf (lawGiven γ α β a b)) :
    (1 < β → varOf (lawGiven γ α β a b) < varOf (tiltLaw c a b)) ∧ (β = 1 → varOf (lawGiven γ α β a b) = varOf (tiltLaw c a b)) ∧
      (β < 1 → varOf (tiltLaw c a b) < varOf (lawGiven γ α β a b)) := by
  have F := weibull_early hα hβ hγ (WithTop.coe_lt_coe.mpr hab)
  have T := tilt_real (c := c) hab
  have k := rpow_pos_of_pos hα (-β)
  have inn : ∀ {x}, x ∈ openWindow (a : WithBot ℝ) (b : WithTop ℝ) → γ < x := fun hx => hγ.trans_lt (WithBot.coe_lt_coe.mp hx.1)
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
  · refine wider (q := fun _ => 1) T F le_rfl hc (fun _ _ => one_pos) fun x hx y hy hxy => ?_
    have := (logSlope_ways k hβ (inn hx) hxy).1 h
    simp only; linarith
  · subst h
    rw [exponential_is_tilt hα hγ hab] at hc ⊢
    have s : StrictMono fun c => meanOf (tiltLaw c a b) := fun c c' h => tilt_mean_rises hab h
    rw [s.injective hc]
  · refine wider (q := fun _ => 1) F T le_rfl hc.symm (fun _ _ => one_pos) fun x hx y hy hxy => ?_
    have := (logSlope_ways k hβ (inn hx) hxy).2 h
    simp only; linarith

/-- For an offset before the window and a shape of 1 or less the variance is below `V_a`. -/
lemma spread_before_low {γ α β a b : ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : γ < a) (hab : a < b) (h1 : β ≤ 1) :
    varOf (lawGiven γ α β a b) < widest b (meanOf (lawGiven γ α β a b)) a := by
  have F := weibull_early hα hβ hγ.le (WithTop.coe_lt_coe.mpr hab)
  have m1 : a < meanOf (lawGiven γ α β a b) := WithBot.coe_lt_coe.mp F.mean_inside.1
  have m2 : meanOf (lawGiven γ α β a b) < b := WithTop.coe_lt_coe.mp F.mean_inside.2
  obtain ⟨e1, ⟨-, e2⟩, -⟩ := rising_numbers m1 m2
  have G := power_begins (m1.trans m2) (Or.inr ⟨rfl, rising_exponent m1 m2⟩)
  have c := rpow_pos_of_pos hα (-β)
  rw [← e2]
  refine wider (q := fun x => x - a) G F le_rfl e1 (fun x hx => sub_pos.mpr (WithBot.coe_lt_coe.mp hx.1)) fun x hx y hy hxy => ?_
  have hx := WithBot.coe_lt_coe.mp hx.1
  have hy := WithBot.coe_lt_coe.mp hy.1
  have x0 : 0 < x - γ := by linarith
  have y0 : 0 < y - γ := by linarith
  have e : ∀ z, a < z → (z - a) * (((meanOf (lawGiven γ α β a b) - a) / (b - meanOf (lawGiven γ α β a b)) - 1) / (z - a) - logSlope γ (α ^ (-β)) β z) =
      ((meanOf (lawGiven γ α β a b) - a) / (b - meanOf (lawGiven γ α β a b)) - 1) + (1 - β) * ((z - a) / (z - γ)) + α ^ (-β) * β * ((z - a) / (z - γ) * (z - γ) ^ β) := fun z hz => by
    have z0 : 0 < z - γ := by linarith
    have z1 := sub_pos.mpr hz
    rw [logSlope, rpow_sub_one z0.ne', mul_sub, mul_div_cancel₀ _ z1.ne']; field_simp; ring
  have s : (x - a) / (x - γ) < (y - a) / (y - γ) := by
    rw [div_lt_div_iff₀ x0 y0]; nlinarith [mul_pos (sub_pos.mpr hxy) (sub_pos.mpr hγ)]
  have s0 : 0 < (x - a) / (x - γ) := div_pos (by linarith) x0
  have p := mul_lt_mul'' s (rpow_lt_rpow x0.le (show x - γ < y - γ by linarith) hβ) s0.le (rpow_nonneg x0.le _)
  have p := mul_lt_mul_of_pos_left p (mul_pos c hβ)
  have p' := mul_le_mul_of_nonneg_left s.le (show 0 ≤ 1 - β by linarith)
  simp only
  rw [e x hx, e y hy]; linarith

/-- **Theorem 6, part 3**. In any case the variance given the window is below the larger of `V_a` and `V_T`. -/
theorem spread_most {γ α β b c : ℝ} {a : WithBot ℝ} (hα : 0 < α) (hβ : 0 < β) (hb : γ < b) (hab : a < (b : WithBot ℝ)) (hc : meanOf (tiltLaw c a b) = meanOf (lawGiven γ α β a b)) :
    varOf (lawGiven γ α β a b) < max (widest b (meanOf (lawGiven γ α β a b)) a) (varOf (tiltLaw c a b)) := by
  rcases le_or_gt a (γ : WithBot ℝ) with ha | ha
  · obtain ⟨h1, h2⟩ := spread_from_start hα hβ ha hb
    exact (h1.trans_le h2).trans_le (le_max_left _ _)
  · induction a using WithBot.recBotCoe with
    | bot => exact absurd ha (not_lt.mpr bot_le)
    | coe a =>
      have ha := WithBot.coe_lt_coe.mp ha
      have hab := WithBot.coe_lt_coe.mp hab
      rcases le_or_gt β 1 with q | q
      · exact (spread_before_low hα hβ ha hab q).trans_le (le_max_left _ _)
      · exact ((spread_and_tilt hα hβ ha.le hab hc).1 q).trans_le (le_max_right _ _)

/-- **Theorem 6, part 3, which is the larger**: `V_a` if the mean is before the middle of the window, `V_T` if it is after it, and they are the same if it is the middle. Without a start of the
window they are the same. -/
theorem widest_or_tilt {b m c : ℝ} {a : WithBot ℝ} (ha : a < (m : WithBot ℝ)) (hb : m < b) (h0 : a = ⊥ → 0 < c) (hc : meanOf (tiltLaw c a b) = m) :
    (∀ a' : ℝ, a = a' → (m - a' < b - m → varOf (tiltLaw c a b) < widest b m a) ∧ (m - a' = b - m → varOf (tiltLaw c a b) = widest b m a) ∧
      (b - m < m - a' → widest b m a < varOf (tiltLaw c a b))) ∧ (a = ⊥ → varOf (tiltLaw c a b) = widest b m a) := by
  constructor
  · rintro a' rfl
    have ha := WithBot.coe_lt_coe.mp ha
    have hab := ha.trans hb
    have d := sub_pos.mpr hb
    obtain ⟨e1, ⟨-, e2⟩, -⟩ := rising_numbers ha hb
    have P := power_begins hab (Or.inr ⟨rfl, rising_exponent ha hb⟩)
    have T := tilt_real (c := c) hab
    have hc' : meanOf (tiltLaw c a' b) = meanOf (risingTo a' b m) := hc.trans e1.symm
    have inn : ∀ {x}, x ∈ openWindow (a' : WithBot ℝ) (b : WithTop ℝ) → a' < x := fun hx => WithBot.coe_lt_coe.mp hx.1
    rw [← e2]
    refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
    · have k : (m - a') / (b - m) - 1 < 0 := by rw [sub_neg, div_lt_one d]; exact h
      refine wider (q := fun _ => 1) P T le_rfl hc'.symm (fun _ _ => one_pos) fun x hx y hy hxy => ?_
      have := div_lt_div_of_pos_left (neg_pos.mpr k) (sub_pos.mpr (inn hx)) (show x - a' < y - a' by linarith)
      rw [neg_div, neg_div] at this
      simp only; linarith
    · have k : (m - a') / (b - m) - 1 = 0 := by rw [h, div_self d.ne', sub_self]
      have same : risingTo a' b m = tiltLaw 0 a' b := by
        rw [k] at P
        rw [risingTo, distancePower, k]
        exact law_scaled P (tilt_real (c := 0) hab) one_pos fun x _ => by simp
      rw [same] at hc' ⊢
      have s : StrictMono fun c => meanOf (tiltLaw c a' b) := fun c c' h => tilt_mean_rises hab h
      rw [s.injective hc']
    · have k : 0 < (m - a') / (b - m) - 1 := by rw [sub_pos, one_lt_div d]; exact h
      refine wider (q := fun _ => 1) T P le_rfl hc' (fun _ _ => one_pos) fun x hx y hy hxy => ?_
      have := div_lt_div_of_pos_left k (sub_pos.mpr (inn hx)) (show x - a' < y - a' by linarith)
      simp only; linarith
  · rintro rfl
    obtain ⟨t1, t2⟩ := tilt_from_bot (h0 rfl) b
    rw [t2]
    change _ = (b - m) ^ 2
    rw [show b - m = 1 / c by linarith]

end Surpyval.MeasureOffsetMomentsSpreads

#print axioms Surpyval.MeasureOffsetMomentsSpreads.spread_from_start
#print axioms Surpyval.MeasureOffsetMomentsSpreads.spread_and_tilt
#print axioms Surpyval.MeasureOffsetMomentsSpreads.spread_most
#print axioms Surpyval.MeasureOffsetMomentsSpreads.widest_or_tilt
