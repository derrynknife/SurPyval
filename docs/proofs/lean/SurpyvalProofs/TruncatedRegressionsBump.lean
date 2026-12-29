import SurpyvalProofs.TruncatedRegressionsCurve
import SurpyvalProofs.TruncatedRegressionsLateSample
import SurpyvalProofs.NoWindows

/-!
# One group with a bump away from the shape 0

The first half of the proof of Theorem 21 of `docs/proofs/truncated_regressions.rst` (`TruncatedRegressionsGroupPeaks.lean` has the rest). One sample of units that all came late, on the log of the age: `bumpA` found failed by 5 that came
at 0, 4.5 still running at 4 that came at 2, and one that failed at 3 and came at 0. The page takes 10 for the first number and for the second one between 4 and 5 at which the highest log-likelihood over the scale, as a function of the shape, has
the slope 0 at the shape 0. Here the first number is `9 (exp (5/3) - 1) / 5 = 7.73`, which with 4.5 gives that slope exactly, so that all is in closed form.

`bumpCurve x` is that highest log-likelihood at the shape `x`. `bump_flat`: near 0 it moves by less than any multiple of `x`. `bump_line`: it moves by at most a line. `bump_up`: and it is highest at a shape above 0, by some number.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-- How many were found failed. -/
noncomputable def bumpA : ℝ := 9 * (exp (5 / 3) - 1) / 5

lemma bumpA_pos : 0 < bumpA := by
  have : (1 : ℝ) < exp (5 / 3) := one_lt_exp_iff.2 (by norm_num)
  unfold bumpA; linarith

/-- The hazard lived through from `p` to `q`, at the shape `x`, for a rate of 1. -/
noncomputable def lived (p q x : ℝ) : ℝ := cum (exp p) (exp q) x

lemma lived_pos {p q x : ℝ} (h : p < q) (hx : 0 ≤ x) : 0 < lived p q x := cum_pos_edge (exp_pos p).le (exp_lt_exp.2 h) hx (Or.inl (exp_pos p))
lemma lived_zero (p q : ℝ) : lived p q 0 = q - p := by unfold lived cum; rw [ite_eq_left rfl, log_exp, log_exp]
lemma lived_of_pos {p q x : ℝ} (hx : 0 < x) : lived p q x = (exp (x * q) - exp (x * p)) / x := by
  unfold lived cum; rw [ite_eq_right hx.ne', ← exp_mul, ← exp_mul, mul_comm q, mul_comm p]
lemma lived_slope {p q : ℝ} (h : p ≤ q) : HasDerivWithinAt (lived p q) ((q ^ 2 - p ^ 2) / 2) (Ioi 0) 0 := by
  have := cum_slope (exp_pos p) (exp_le_exp.2 h)
  rwa [log_exp, log_exp] at this

/-- The log-likelihood of the group at the shape `x` and the log `m` of the hazard at 0. -/
noncomputable def bumpLik (x m : ℝ) : ℝ := bumpA * log (1 - exp (-(exp m * lived 0 5 x))) - 4.5 * (exp m * lived 2 4 x) - exp m * lived 0 3 x + m + 3 * x - 3

/-- The group with every log of an age multiplied by `C` and every weight by `w`, and the covariates `z`. -/
noncomputable def bumpRows {p : ℕ} (w C : ℝ) (z : Fin p → ℝ) : List (PHRow p) :=
  [⟨⟨.failedBy (exp (5 * C)), 1, ⊤, w * bumpA⟩, z⟩, ⟨⟨.running (exp (4 * C)), exp (2 * C), ⊤, w * 4.5⟩, z⟩, ⟨⟨.failedAt (exp (3 * C)), 1, ⊤, w⟩, z⟩]

lemma lived_scale {C : ℝ} (hC : 0 < C) (p q x : ℝ) : cum (exp (p * C)) (exp (q * C)) x = C * lived p q (x * C) := by
  unfold lived cum
  by_cases hx : x = 0
  · subst hx; rw [zero_mul, ite_eq_left rfl, ite_eq_left rfl, log_exp, log_exp, log_exp, log_exp]; ring
  · rw [ite_eq_right hx, ite_eq_right (mul_ne_zero hx hC.ne'), ← exp_mul, ← exp_mul, ← exp_mul, ← exp_mul]
    rw [show q * C * x = q * (x * C) by ring, show p * C * x = p * (x * C) by ring]; field_simp

/-- What the group adds, by `bumpLik`. -/
lemma bumpRows_adds {p : ℕ} (w : ℝ) {C : ℝ} (hC : 0 < C) (z : Fin p → ℝ) (x : ℝ) (k : ℝ × (Fin p → ℝ)) :
    allAdds (bumpRows w C z) (x, k) = w * (bumpLik (x * C) (k.1 + k.2 ⬝ᵥ z + log C) + (3 - 3 * C - log C)) := by
  set m := k.1 + k.2 ⬝ᵥ z with hm
  have e1 : ∀ p q : ℝ, exp m * cum (exp (p * C)) (exp (q * C)) x = exp (m + log C) * lived p q (x * C) := fun p q => by rw [lived_scale hC, exp_add m (log C), exp_log hC]; ring
  have e2 : ∀ q : ℝ, exp m * cum 1 (exp (q * C)) x = exp (m + log C) * lived 0 q (x * C) := fun q => by simpa using e1 0 q
  simp only [allAdds, bumpRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, atRow, ← hm, log_exp, cum_self]
  rw [e2 5, e1, e2 3]
  unfold bumpLik; ring

lemma bumpRows_legal {p : ℕ} {w C : ℝ} (hw : 0 < w) (hC : 0 < C) (z : Fin p → ℝ) :
    (∀ r ∈ bumpRows w C z, r.row.Legal) ∧ (∀ r ∈ bumpRows w C z, 0 < r.row.l ∧ r.row.r = ⊤ ∧ r.z = z) := by
  constructor <;> intro r hr <;> simp only [bumpRows, List.mem_cons, List.not_mem_nil, or_false] at hr <;> rcases hr with rfl | rfl | rfl
  · exact ⟨mul_pos hw bumpA_pos, zero_le_one, one_lt_exp_iff.2 (by linarith), le_top⟩
  · exact ⟨mul_pos hw (by norm_num), (exp_pos _).le, exp_le_exp.2 (by linarith), WithTop.coe_lt_top _⟩
  · exact ⟨hw, zero_le_one, one_lt_exp_iff.2 (by linarith), le_top⟩
  · exact ⟨one_pos, rfl, rfl⟩
  · exact ⟨exp_pos _, rfl, rfl⟩
  · exact ⟨one_pos, rfl, rfl⟩

/-- Some rule for more rows would be one for these; and none is, as one failed at 3 and others were running at 4. -/
lemma bumpRows_no_rule {p : ℕ} {w C : ℝ} (hC : 0 < C) (z : Fin p → ℝ) {rows : List (PHRow p)} (hsub : ∀ r ∈ bumpRows w C z, r ∈ rows) : ¬RuleExplains rows := by
  rintro ⟨c, kappa, h⟩
  have h1 := h _ (hsub ⟨⟨.failedAt (exp (3 * C)), 1, ⊤, w⟩, z⟩ (by simp [bumpRows]))
  have h2 := h _ (hsub ⟨⟨.running (exp (4 * C)), exp (2 * C), ⊤, w * 4.5⟩, z⟩ (by simp [bumpRows]))
  have h1 := h1.2 (WithTop.coe_lt_top _)
  have h2 := h2 (exp_lt_exp.2 (by linarith))
  simp only at h1 h2
  have : exp (3 * C) < exp (4 * C) := exp_lt_exp.2 (by linarith)
  linarith

/-- The one group alone. -/
noncomputable def bumpCurve (x : ℝ) : ℝ := curveAt (bumpRows 1 1 (0 : Fin 0 → ℝ)) x

lemma bump_adds (x : ℝ) (k : ℝ × (Fin 0 → ℝ)) : allAdds (bumpRows 1 1 (0 : Fin 0 → ℝ)) (x, k) = bumpLik x k.1 := by
  rw [bumpRows_adds 1 one_pos, dotProduct_zero, log_one]; simp only [mul_one, add_zero, one_mul]; ring

lemma bumpLik_le {x : ℝ} (hx : 0 ≤ x) (m : ℝ) : bumpLik x m ≤ bumpCurve x := by
  obtain ⟨h1, h2⟩ := bumpRows_legal one_pos one_pos (0 : Fin 0 → ℝ)
  have := le_curveAt h1 hx (fun r hr => Or.inl (h2 r hr).1) (m, 0)
  rwa [bump_adds] at this

lemma bumpCurve_le {x c : ℝ} (h : ∀ m, bumpLik x m ≤ c) : bumpCurve x ≤ c := ciSup_le fun k => by rw [bump_adds]; exact h _

/-- Any place near the highest. -/
lemma bump_near (x : ℝ) {eps : ℝ} (he : 0 < eps) : ∃ m, bumpCurve x - eps < bumpLik x m := by
  obtain ⟨k, hk⟩ := exists_lt_of_lt_ciSup (show bumpCurve x - eps < ⨆ k, allAdds (bumpRows 1 1 (0 : Fin 0 → ℝ)) (x, k) from sub_lt_self _ he)
  rw [bump_adds] at hk; exact ⟨_, hk⟩

/-! ## Near the shape 0 -/

/-- The slope in the log of the rate at the hazard 1/3, and the part that bends. -/
noncomputable def bumpA5 (x : ℝ) : ℝ := 1 / 3 * lived 0 5 x
noncomputable def bumpB (x : ℝ) : ℝ := 1 / 3 * (4.5 * lived 2 4 x + lived 0 3 x)
noncomputable def bumpD (x : ℝ) : ℝ := bumpA * (bumpA5 x / (exp (bumpA5 x) - 1)) - bumpB x + 1

lemma bump_ceiling {x : ℝ} (hx : 0 ≤ x) (hD : 0 < bumpB x + bumpD x) (m : ℝ) : bumpLik x m ≤ bumpLik x (log (1 / 3)) + bumpD x ^ 2 / bumpB x := by
  have B0 : 0 < bumpB x := by unfold bumpB; have := lived_pos (show (2 : ℝ) < 4 by norm_num) hx; have := lived_pos (show (0 : ℝ) < 3 by norm_num) hx; linarith
  have a0 : 0 < bumpA5 x := by unfold bumpA5; have := lived_pos (show (0 : ℝ) < 5 by norm_num) hx; linarith
  set t := m - log (1 / 3) with ht
  have em : exp m = 1 / 3 * exp t := by rw [show m = log (1 / 3) + t by rw [ht]; ring, exp_add, exp_log (by norm_num)]
  -- the units found failed: a tangent
  have k1 : log (1 - exp (-(bumpA5 x * exp t))) ≤ log (1 - exp (-bumpA5 x)) + bumpA5 x / (exp (bumpA5 x) - 1) * t := by
    have d : HasDerivAt (fun z : ℝ => log (1 - exp (-exp z))) (bumpA5 x / (exp (bumpA5 x) - 1)) (log (bumpA5 x)) := by
      have e : 1 - exp (-exp (log (bumpA5 x))) ≠ 0 := by
        rw [exp_log a0]; have := exp_lt_one_iff.2 (show -bumpA5 x < 0 by linarith); linarith
      have k := (((hasDerivAt_exp (log (bumpA5 x))).fun_neg.exp).const_sub 1).log e
      refine k.congr_deriv ?_
      rw [exp_log a0] at e ⊢
      have q1 : exp (bumpA5 x) - 1 ≠ 0 := by have := one_lt_exp_iff.2 a0; linarith
      have q2 : exp (-bumpA5 x) * exp (bumpA5 x) = 1 := by rw [← exp_add]; simp
      rw [div_eq_div_iff e q1]; linear_combination (bumpA5 x) * q2
    by_cases t0 : t = 0
    · rw [t0, exp_zero, mul_one, mul_zero, add_zero]
    · have k := tangent strictConcave_logF d (z := log (bumpA5 x) + t) (fun h => t0 (by linarith))
      simp only [exp_add, exp_log a0, add_sub_cancel_left] at k
      exact k.le
  -- the others bend
  have r0 : 0 < 1 + bumpD x / bumpB x := by
    have : 1 + bumpD x / bumpB x = (bumpB x + bumpD x) / bumpB x := by field_simp
    rw [this]; exact div_pos hD B0
  have k2 := add_one_le_exp (t - log (1 + bumpD x / bumpB x))
  rw [exp_sub, exp_log r0, le_div_iff₀ r0] at k2
  have k3 := log_le_sub_one_of_pos r0
  have k4 : (bumpB x + bumpD x) * (t - bumpD x / bumpB x + 1) ≤ bumpB x * exp t := by
    have e : (1 + bumpD x / bumpB x) * bumpB x = bumpB x + bumpD x := by field_simp
    have h1 : (t - bumpD x / bumpB x + 1) * (1 + bumpD x / bumpB x) ≤ exp t := le_trans (mul_le_mul_of_nonneg_right (by linarith) r0.le) k2
    have := mul_le_mul_of_nonneg_left h1 B0.le
    calc _ = bumpB x * ((t - bumpD x / bumpB x + 1) * (1 + bumpD x / bumpB x)) := by rw [← e]; ring
      _ ≤ _ := this
  have k5 : (bumpB x + bumpD x) * (t - bumpD x / bumpB x + 1) = (bumpB x + bumpD x) * t + bumpB x - bumpD x ^ 2 / bumpB x := by field_simp; ring
  have k6 := mul_le_mul_of_nonneg_left k1 bumpA_pos.le
  have v : ∀ m, bumpLik x m = bumpA * log (1 - exp (-(exp m * lived 0 5 x))) - exp m * (4.5 * lived 2 4 x + lived 0 3 x) + m + 3 * x - 3 := fun m => by unfold bumpLik; ring
  rw [v, v, em, exp_log (show (0 : ℝ) < 1 / 3 by norm_num)]
  have e1 : 1 / 3 * exp t * lived 0 5 x = bumpA5 x * exp t := by unfold bumpA5; ring
  have e2 : 1 / 3 * exp t * (4.5 * lived 2 4 x + lived 0 3 x) = bumpB x * exp t := by unfold bumpB; ring
  have e3 : 1 / 3 * lived 0 5 x = bumpA5 x := rfl
  have e4 : 1 / 3 * (4.5 * lived 2 4 x + lived 0 3 x) = bumpB x := rfl
  rw [e1, e2, e3, e4]
  have e5 : bumpD x * t = bumpA * (bumpA5 x / (exp (bumpA5 x) - 1) * t) - bumpB x * t + t := by unfold bumpD; ring
  have e6 : m = log (1 / 3) + t := by rw [ht]; ring
  rw [e6]
  nlinarith

/-- At the shape 0. -/
lemma bump_at_zero : bumpA5 0 = 5 / 3 ∧ bumpB 0 = 4 ∧ bumpD 0 = 0 := by
  have h1 : bumpA5 0 = 5 / 3 := by unfold bumpA5; rw [lived_zero]; norm_num
  have h2 : bumpB 0 = 4 := by unfold bumpB; rw [lived_zero, lived_zero]; norm_num
  refine ⟨h1, h2, ?_⟩
  unfold bumpD; rw [h1, h2]; unfold bumpA
  have : exp (5 / 3) - 1 ≠ 0 := by have := one_lt_exp_iff.2 (show (0 : ℝ) < 5 / 3 by norm_num); linarith
  field_simp; norm_num

lemma bumpCurve_zero : bumpCurve 0 = bumpLik 0 (log (1 / 3)) := by
  obtain ⟨-, h2, h3⟩ := bump_at_zero
  refine le_antisymm (bumpCurve_le fun m => ?_) (bumpLik_le le_rfl _)
  have := bump_ceiling le_rfl (by rw [h2, h3]; norm_num) m
  rw [h3] at this; simpa using this

/-- **Near the shape 0** the curve moves by less than any multiple of the shape. -/
theorem bump_flat {eta : ℝ} (he : 0 < eta) : ∃ x0, 0 < x0 ∧ ∀ x, 0 < x → x ≤ x0 → |bumpCurve x - bumpCurve 0| ≤ eta * x := by
  obtain ⟨h1, h2, h3⟩ := bump_at_zero
  have q0 : exp (5 / 3) - 1 ≠ 0 := by have := one_lt_exp_iff.2 (show (0 : ℝ) < 5 / 3 by norm_num); linarith
  have d5 : HasDerivWithinAt bumpA5 (1 / 3 * ((5 ^ 2 - 0 ^ 2) / 2)) (Ioi 0) 0 := (lived_slope (by norm_num)).const_mul _
  have dB : HasDerivWithinAt bumpB (1 / 3 * (4.5 * ((4 ^ 2 - 2 ^ 2) / 2) + (3 ^ 2 - 0 ^ 2) / 2)) (Ioi 0) 0 := (((lived_slope (by norm_num)).const_mul _).add (lived_slope (by norm_num))).const_mul _
  -- the slope in the rate is 0 at 0 and has a slope itself
  obtain ⟨D', dD⟩ : ∃ D', HasDerivWithinAt bumpD D' (Ioi 0) 0 :=
    ⟨_, (((d5.div (d5.exp.sub_const 1) (by rw [h1]; exact q0)).const_mul bumpA).sub dB).add_const 1⟩
  -- the likelihood at the hazard 1/3 has the slope 0
  have dL : HasDerivWithinAt (fun x => bumpLik x (log (1 / 3))) 0 (Ioi 0) 0 := by
    have e : ∀ x, bumpLik x (log (1 / 3)) = bumpA * log (1 - exp (-bumpA5 x)) - bumpB x + log (1 / 3) + 3 * x - 3 := fun x => by
      unfold bumpLik bumpA5 bumpB; rw [exp_log (by norm_num)]; ring
    have k0 : 1 - exp (-bumpA5 0) ≠ 0 := by rw [h1]; have := exp_lt_one_iff.2 (show -(5 / 3 : ℝ) < 0 by norm_num); linarith
    have k1 := ((d5.fun_neg.exp.const_sub 1).log k0).const_mul bumpA
    have k2 : HasDerivWithinAt (fun x : ℝ => 3 * x) 3 (Ioi 0) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).const_mul 3).hasDerivWithinAt
    have k := (((k1.sub dB).add_const (log (1 / 3))).add k2).sub_const 3
    refine (k.congr (fun x _ => e x) (e 0)).congr_deriv ?_
    rw [h1] at k0 ⊢
    have q2 : exp (-(5 / 3 : ℝ)) * exp (5 / 3) = 1 := by rw [← exp_add]; simp
    have q3 : exp (-(5 / 3 : ℝ)) / (1 - exp (-(5 / 3))) = 1 / (exp (5 / 3) - 1) := by rw [div_eq_div_iff k0 q0]; linear_combination q2
    have q4 : -(exp (-(5 / 3 : ℝ)) * -(1 / 3 * ((5 ^ 2 - 0 ^ 2) / 2))) / (1 - exp (-(5 / 3))) = 25 / 6 * (exp (-(5 / 3 : ℝ)) / (1 - exp (-(5 / 3)))) := by ring
    rw [q4, q3]; unfold bumpA; field_simp; norm_num
  have pos : ∀ᶠ x : ℝ in 𝓝[>] 0, 0 < x := self_mem_nhdsWithin
  have sl := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl (0 : ℝ) h)).1 dL
  have sD := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl (0 : ℝ) h)).1 dD
  have cB := dB.continuousWithinAt.tendsto
  have cD := dD.continuousWithinAt.tendsto
  rw [h2] at cB; rw [h3] at cD
  have quad : Tendsto (fun x => slope bumpD 0 x * bumpD x / bumpB x) (𝓝[>] 0) (𝓝 0) := by
    have := (sD.mul cD).div cB (by norm_num)
    rw [mul_zero, zero_div] at this; exact this
  have all := (((sl.eventually_const_lt (show -eta < 0 by linarith)).and (sl.eventually_lt_const (show 0 < eta / 2 by linarith))).and (quad.eventually_lt_const (show 0 < eta / 2 by linarith))).and
    ((cB.add cD).eventually_const_lt (show (0 : ℝ) < 4 + 0 by norm_num))
  obtain ⟨x0, p0, hx0⟩ := mem_nhdsGT_iff_exists_Ioc_subset.1 all
  refine ⟨x0, p0, fun x h0 hx => ?_⟩
  obtain ⟨⟨⟨k1, k2⟩, k3⟩, k4⟩ := hx0 ⟨h0, hx⟩
  simp only [slope_def_field, sub_zero, h3] at k1 k2 k3
  rw [lt_div_iff₀ h0] at k1
  rw [div_lt_iff₀ h0] at k2
  have k3 : bumpD x ^ 2 / bumpB x ≤ eta / 2 * x := by
    have e : bumpD x / x * bumpD x / bumpB x = bumpD x ^ 2 / bumpB x / x := by ring
    rw [e, div_lt_iff₀ h0] at k3; exact k3.le
  rw [bumpCurve_zero, abs_le]
  constructor
  · have := bumpLik_le h0.le (log (1 / 3)); linarith
  · have := bumpCurve_le fun m => bump_ceiling h0.le k4 m; linarith

/-! ## Anywhere, and the bump -/

lemma bump_facts : (∀ r ∈ bumpRows 1 1 (0 : Fin 0 → ℝ), r.row.Legal) ∧ (∀ r ∈ bumpRows 1 1 (0 : Fin 0 → ℝ), 0 < r.row.l) ∧ ¬RuleExplains (bumpRows 1 1 (0 : Fin 0 → ℝ)) := by
  obtain ⟨h1, h2⟩ := bumpRows_legal one_pos one_pos (0 : Fin 0 → ℝ)
  exact ⟨h1, fun r hr => (h2 r hr).1, bumpRows_no_rule one_pos _ fun r hr => hr⟩

/-- The curve moves by at most a line. -/
theorem bump_line : ∃ C, 0 ≤ C ∧ ∀ x, 0 ≤ x → |bumpCurve x - bumpCurve 0| ≤ C * (1 + x) := by
  obtain ⟨h1, h2, h3⟩ := bump_facts
  obtain ⟨b, hb, hmax⟩ := curveAt_highest h1 h2 h3
  have low : ∀ x, 0 ≤ x → bumpA * log (1 - exp (-1)) - 18 - x ≤ bumpCurve x := fun x hx => by
    refine le_trans ?_ (bumpLik_le hx (-(4 * x)))
    have l5 : 1 ≤ exp (-(4 * x)) * lived 0 5 x ∧ exp (-(4 * x)) * lived 2 4 x ≤ 2 ∧ exp (-(4 * x)) * lived 0 3 x ≤ 3 := by
      rcases eq_or_lt_of_le hx with h | h
      · subst h; rw [lived_zero, lived_zero, lived_zero]; norm_num
      · rw [lived_of_pos h, lived_of_pos h, lived_of_pos h]
        have e : ∀ a : ℝ, exp (-(4 * x)) * exp (x * a) = exp (x * (a - 4)) := fun a => by rw [← exp_add]; ring_nf
        have f : ∀ a b : ℝ, exp (-(4 * x)) * ((exp (x * a) - exp (x * b)) / x) = (exp (x * (a - 4)) - exp (x * (b - 4))) / x := fun a b => by rw [← e, ← e]; ring
        rw [f, f, f, le_div_iff₀ h, div_le_iff₀ h, div_le_iff₀ h]
        have t1 := add_one_le_exp (x * (5 - 4))
        have t2 : exp (x * (0 - 4)) ≤ 1 := exp_le_one_iff.2 (by linarith)
        have t3 : exp (x * (4 - 4)) = 1 := by norm_num
        have t4 := add_one_le_exp (x * (2 - 4))
        have t5 : exp (x * (3 - 4)) * exp (-(3 * x)) = exp (x * (0 - 4)) := by rw [← exp_add]; ring_nf
        have t6 := add_one_le_exp (-(3 * x))
        have t7 : exp (x * (3 - 4)) ≤ 1 := exp_le_one_iff.2 (by linarith)
        have t8 := exp_pos (x * (3 - 4))
        refine ⟨by linarith, by rw [t3]; linarith, ?_⟩
        rw [← t5]; nlinarith
    obtain ⟨m1, m2, m3⟩ := l5
    have k : log (1 - exp (-1)) ≤ log (1 - exp (-(exp (-(4 * x)) * lived 0 5 x))) := by
      have : exp (-1 : ℝ) < 1 := exp_lt_one_iff.2 (by norm_num)
      exact log_le_log (by linarith) (by linarith [exp_le_exp.2 (neg_le_neg m1)])
    have := mul_le_mul_of_nonneg_left k bumpA_pos.le
    unfold bumpLik; linarith
  set M := |bumpCurve b - bumpCurve 0| + |bumpA * log (1 - exp (-1)) - 18 - bumpCurve 0| + 1 with hM
  refine ⟨M, by positivity, fun x hx => ?_⟩
  have a1 := abs_nonneg (bumpCurve b - bumpCurve 0)
  have a2 := abs_nonneg (bumpA * log (1 - exp (-1)) - 18 - bumpCurve 0)
  have M1 : 1 ≤ M := by linarith
  rw [abs_le]
  constructor
  · have := low x hx
    have := neg_abs_le (bumpA * log (1 - exp (-1)) - 18 - bumpCurve 0)
    nlinarith
  · have : bumpCurve x ≤ bumpCurve b := hmax x hx
    have := le_abs_self (bumpCurve b - bumpCurve 0)
    nlinarith

/-- **The bump**: at some shape between two others the curve is higher than at both, and than at 0, by some number. -/
theorem bump_up : ∃ b0 b b1 d, 0 < b0 ∧ b0 < b ∧ b < b1 ∧ 0 < d ∧ bumpCurve b0 ≤ bumpCurve b - d ∧ bumpCurve b1 ≤ bumpCurve b - d ∧ bumpCurve 0 ≤ bumpCurve b - d := by
  obtain ⟨h1, h2, h3⟩ := bump_facts
  obtain ⟨b, hb, hmax⟩ := curveAt_highest h1 h2 h3
  have up : bumpCurve 0 < bumpCurve b := by
    have k1 : bumpLik 3 (log 9 - 15) ≤ bumpCurve 3 := bumpLik_le (by norm_num) _
    have k2 : bumpCurve 3 ≤ bumpCurve b := hmax 3 (by norm_num)
    have k3 : bumpLik 0 (log (1 / 3)) < bumpLik 3 (log 9 - 15) := by
      unfold bumpLik
      rw [lived_zero, lived_zero, lived_zero, lived_of_pos (by norm_num), lived_of_pos (by norm_num), lived_of_pos (by norm_num), exp_log (by norm_num), exp_sub, exp_log (by norm_num)]
      have e : ∀ a b : ℝ, 9 / exp 15 * ((exp (3 * a) - exp (3 * b)) / 3) = 3 * (exp (3 * a - 15) - exp (3 * b - 15)) := fun a b => by rw [exp_sub, exp_sub]; field_simp; ring
      rw [e, e, e]
      have a1 : 7.73 ≤ bumpA := by unfold bumpA; dyadic_interval [prec := 60]
      have a2 : bumpA ≤ 7.7302 := by unfold bumpA; dyadic_interval [prec := 60]
      have b1 : log (1 - exp (-(1 / 3 * (5 - 0)))) ≤ -0.2 := by dyadic_interval [prec := 60]
      have b2 : -0.06 ≤ log (1 - exp (-(3 * (exp (3 * 5 - 15) - exp (3 * 0 - 15))))) := by dyadic_interval [prec := 60]
      have b3 : 4.5 * (3 * (exp (3 * 4 - 15) - exp (3 * 2 - 15))) + 3 * (exp (3 * 3 - 15) - exp (3 * 0 - 15)) ≤ 0.7 := by dyadic_interval [prec := 60]
      have b4 : log 9 - 15 + 3 * 3 - 3 - log (1 / 3) ≥ -5.8 := by dyadic_interval [prec := 60]
      have c1 := mul_le_mul_of_nonneg_left b1 bumpA_pos.le
      have c2 := mul_le_mul_of_nonneg_left b2 bumpA_pos.le
      linarith
    rw [bumpCurve_zero]; linarith
  have b0 : 0 < b := lt_of_le_of_ne hb fun e => by rw [← e] at up; exact lt_irrefl _ up
  set d := (bumpCurve b - bumpCurve 0) / 2 with hd
  have d0 : 0 < d := by linarith
  obtain ⟨x0, p0, hx0⟩ := bump_flat one_pos
  have b1 : 0 < min x0 (min (b / 2) d) := lt_min p0 (lt_min (by linarith) d0)
  obtain ⟨y, y1, y2⟩ := (((curveAt_falls h1 h3).eventually_le_atBot (bumpCurve 0)).and (eventually_gt_atTop b)).exists
  have y1 : bumpCurve y ≤ bumpCurve 0 := y1
  refine ⟨min x0 (min (b / 2) d), b, y, d, b1, ?_, y2, d0, ?_, by linarith, by linarith⟩
  · have := (min_le_right x0 (min (b / 2) d)).trans (min_le_left _ _); linarith
  · have k := (abs_le.1 (hx0 _ b1 (min_le_left _ _))).2
    have := (min_le_right x0 (min (b / 2) d)).trans (min_le_right _ _)
    linarith

#print axioms bump_flat
#print axioms bump_line
#print axioms bump_up

end Surpyval
