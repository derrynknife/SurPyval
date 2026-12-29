import SurpyvalProofs.DegradationGammaBest

/-!
# The gamma process without stress and without increments of 0

Theorem 2 (a) and Theorem 4 of `degradation_joint.rst`: one point at most has a slope of 0, so one peak at most; and at
any shape a computed number is a ceiling of what other parameters can gain.
-/

open Filter Topology Set Matrix Real ProbabilityTheory

namespace Surpyval.DegradationGammaPlain

open Surpyval.DegradationGammaShape Surpyval.DegradationGammaChance Surpyval.DegradationWiener Surpyval.DegradationGamma
open Surpyval.DegradationWienerExists Surpyval.DegradationGammaExists Surpyval.DegradationGammaBest

variable {ι : Type*} [Fintype ι] {y t : ι → ℝ} {z : ι → Fin 0 → ℝ} {d : ℝ}

/-- The negative log-likelihood in `(log alpha, log beta)`, written out. -/
noncomputable def plainCost (y t : ι → ℝ) (p : ℝ × ℝ) : ℝ :=
  ∑ j, (logG (exp p.1 * t j) - exp p.1 * t j * p.2 - (exp p.1 * t j - 1) * log (y j) + exp p.2 * y j)

/-- Its slope in `log alpha`, -/
noncomputable def slopeA (y t : ι → ℝ) (p : ℝ × ℝ) : ℝ := ∑ j, exp p.1 * t j * (psi (exp p.1 * t j) - p.2 - log (y j))

/-- and that in `log beta`. -/
noncomputable def slopeB (y t : ι → ℝ) (p : ℝ × ℝ) : ℝ := ∑ j, (exp p.2 * y j - exp p.1 * t j)

omit [Fintype ι] in
lemma shape_plain (α : ℝ) (g : Fin 0 → ℝ) (j : ι) : shape t z α g j = α * t j := by
  unfold shape onClock
  rw [show g ⬝ᵥ z j = 0 by simp [dotProduct], exp_zero, mul_one]

lemma above_all (hy : ∀ j, 0 < y j) : above y = Finset.univ := by ext j; simp [mem_above, hy j]

lemma zeros_none (hy : ∀ j, 0 < y j) : zeros y = ∅ := by ext j; simp [mem_zeros, hy j]

/-- `plainCost` is the negative log-likelihood. -/
lemma plainCost_eq (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) (a b : ℝ) (g : Fin 0 → ℝ) :
    -gammaLogLik y t z d (exp a) (exp b) g = plainCost y t (a, b) := by
  unfold gammaLogLik plainCost
  rw [zeros_none hy, above_all hy, Finset.sum_empty, add_zero, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hk : 0 < exp a * t j := mul_pos (exp_pos _) (ht j)
  rw [shape_plain, log_gammaPDF hk (exp_pos _) (hy j), log_exp]
  unfold rho
  rw [exp_log hk]
  ring

/-- The slopes of the negative log-likelihood. -/
theorem plainCost_slope (ht : ∀ j, 0 < t j) (p : ℝ × ℝ) : HasFDerivAt (plainCost y t)
    (slopeA y t p • ContinuousLinearMap.fst ℝ ℝ ℝ + slopeB y t p • ContinuousLinearMap.snd ℝ ℝ ℝ) p := by
  have h1 : HasFDerivAt (fun p : ℝ × ℝ => p.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) p := hasFDerivAt_fst
  have h2 : HasFDerivAt (fun p : ℝ × ℝ => p.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) p := hasFDerivAt_snd
  have each : ∀ j, HasFDerivAt (fun p : ℝ × ℝ => logG (exp p.1 * t j) - exp p.1 * t j * p.2
      - (exp p.1 * t j - 1) * log (y j) + exp p.2 * y j)
      ((exp p.1 * t j * (psi (exp p.1 * t j) - p.2 - log (y j))) • ContinuousLinearMap.fst ℝ ℝ ℝ
        + (exp p.2 * y j - exp p.1 * t j) • ContinuousLinearMap.snd ℝ ℝ ℝ) p := by
    intro j
    have hk : 0 < exp p.1 * t j := mul_pos (exp_pos _) (ht j)
    have k1 := h1.exp.mul_const (t j)
    have k2 := (hasDerivAt_logG hk).comp_hasFDerivAt p k1
    have k3 := ((k2.fun_sub (k1.fun_mul h2)).fun_sub ((k1.sub_const 1).mul_const (log (y j)))).fun_add
      (h2.exp.mul_const (y j))
    refine k3.congr_fderiv ?_
    ext <;> simp <;> ring
  have := HasFDerivAt.fun_sum (u := Finset.univ) fun j _ => each j
  refine this.congr_fderiv ?_
  rw [Finset.sum_add_distrib, ← Finset.sum_smul, ← Finset.sum_smul]
  rfl

/-- `log k - psi k` falls strictly. -/
lemma gap_falls {k k' : ℝ} (hk : 0 < k) (h : k < k') : DegradationGammaShape.gap k' < DegradationGammaShape.gap k := by
  have hk' := hk.trans h
  have h1 := mul_gap_anti (mem_Ioi.2 hk) (mem_Ioi.2 hk') h
  have h1 : k' * DegradationGammaShape.gap k' < k * DegradationGammaShape.gap k := h1
  have h2 := mul_gap_gt hk'
  have h3 : 0 < DegradationGammaShape.gap k' := (gap_nonneg hk').lt_of_ne fun h => by rw [← h] at h2; linarith
  by_contra hcon
  have := mul_le_mul_of_nonneg_left (not_lt.1 hcon) hk.le
  nlinarith

/-- **Theorem 2 (a), one flat point** of degradation_joint.rst. One point at most has a slope of 0. -/
theorem gamma_plain_one_flat [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) {p p' : ℝ × ℝ}
    (h : slopeA y t p = 0 ∧ slopeB y t p = 0) (h' : slopeA y t p' = 0 ∧ slopeB y t p' = 0) : p = p' := by
  have hT : 0 < ∑ j, t j := Finset.sum_pos (fun j _ => ht j) Finset.univ_nonempty
  have hY : 0 < ∑ j, y j := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  have rate : ∀ p, slopeB y t p = 0 → p.2 = p.1 + (log (∑ j, t j) - log (∑ j, y j)) := by
    intro p h
    unfold slopeB at h
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, sub_eq_zero] at h
    have := congrArg log h
    rw [log_mul (exp_pos _).ne' hY.ne', log_mul (exp_pos _).ne' hT.ne', log_exp, log_exp] at this
    linarith
  -- with the best rate the slope in `log alpha` rises strictly
  have key : ∀ p, slopeA y t p = 0 → slopeB y t p = 0 →
      ∑ j, t j * DegradationGammaShape.gap (exp p.1 * t j) = ∑ j, t j * (log (t j) - log (y j) - (log (∑ j, t j) - log (∑ j, y j))) := by
    intro p h1 h2
    have h3 : slopeA y t p = exp p.1 * ∑ j, (t j * (log (t j) - log (y j) - (log (∑ j, t j) - log (∑ j, y j)))
        - t j * DegradationGammaShape.gap (exp p.1 * t j)) := by
      unfold slopeA
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      unfold DegradationGammaShape.gap
      rw [rate p h2, log_mul (exp_pos _).ne' (ht j).ne', log_exp]
      ring
    rw [h1, eq_comm, mul_eq_zero, Finset.sum_sub_distrib] at h3
    linarith [h3.resolve_left (exp_pos _).ne']
  have he : p.1 = p'.1 := by
    have h0 := (key p h.1 h.2).trans (key p' h'.1 h'.2).symm
    have falls : ∀ a b : ℝ, a < b → ∑ j, t j * DegradationGammaShape.gap (exp b * t j) < ∑ j, t j * DegradationGammaShape.gap (exp a * t j) := by
      intro a b hab
      refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun j _ => mul_lt_mul_of_pos_left ?_ (ht j)
      exact gap_falls (mul_pos (exp_pos _) (ht j)) (mul_lt_mul_of_pos_right (exp_lt_exp.2 hab) (ht j))
    rcases lt_trichotomy p.1 p'.1 with hl | hl | hl
    · exact absurd h0 (falls _ _ hl).ne'
    · exact hl
    · exact absurd h0 (falls _ _ hl).ne
  exact Prod.ext he (by rw [rate p h.2, rate p' h'.2, he])

lemma flat_of_local (ht : ∀ j, 0 < t j) {p : ℝ × ℝ} (h : IsLocalMin (plainCost y t) p) :
    slopeA y t p = 0 ∧ slopeB y t p = 0 := by
  have h0 := h.hasFDerivAt_eq_zero (plainCost_slope ht p)
  constructor
  · simpa using congrArg (fun f : ℝ × ℝ →L[ℝ] ℝ => f (1, 0)) h0
  · simpa using congrArg (fun f : ℝ × ℝ →L[ℝ] ℝ => f (0, 1)) h0

/-- **Theorem 2 (a), one peak** of degradation_joint.rst. The likelihood, in `(log alpha, log beta)`, has one peak at
most. -/
theorem gamma_plain_one_peak [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) {p p' : ℝ × ℝ}
    (h : IsLocalMax (fun p : ℝ × ℝ => gammaLogLik y t z d (exp p.1) (exp p.2) 0) p)
    (h' : IsLocalMax (fun p : ℝ × ℝ => gammaLogLik y t z d (exp p.1) (exp p.2) 0) p') : p = p' := by
  have e : (fun p : ℝ × ℝ => gammaLogLik y t z d (exp p.1) (exp p.2) 0) = fun p => -plainCost y t p := by
    funext p; rw [← plainCost_eq (z := z) (d := d) ht hy p.1 p.2 0, neg_neg]
  rw [e] at h h'
  have a : ∀ {p}, IsLocalMax (fun p => -plainCost y t p) p → IsLocalMin (plainCost y t) p := fun h => by
    simpa using h.neg
  exact gamma_plain_one_flat ht hy (flat_of_local ht (a h)) (flat_of_local ht (a h'))

/-- **Theorem 1 in plain words** of degradation_joint.rst. Without stress and without increments of 0 there is a best
answer if and only if two increments have different rates `y j / t j`. -/
theorem gamma_plain_best_iff [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) (hd : 0 < d) :
    (∃ α β g, IsGammaBest y t z d α β g) ↔ ∃ i j, y i / t i ≠ y j / t j := by
  obtain ⟨j₀⟩ := ‹Nonempty ι›
  have e : ∀ (g : Fin 0 → ℝ) j, g ⬝ᵥ z j = 0 := fun g j => by simp [dotProduct]
  have hz : Spans z := fun c g h => ⟨by simpa [e] using h j₀, Subsingleton.elim _ _⟩
  rw [gamma_best_iff ht ⟨j₀, hy j₀⟩ hd hz]
  constructor
  · rintro ⟨h, -⟩
    by_contra hcon
    push Not at hcon
    refine h ⟨log (y j₀ / t j₀), 0, fun j _ => ?_, fun j hj => absurd (hy j) hj⟩
    rw [e, add_zero, exp_log (div_pos (hy _) (ht _)), hcon j₀ j]
    field_simp [(ht j).ne']
  · rintro ⟨i, j, h⟩
    refine ⟨?_, ?_⟩
    · rintro ⟨w, g, h1, -⟩
      refine h ?_
      have a : ∀ i, y i / t i = exp w := fun i => by
        rw [← h1 i (hy i), e, add_zero]; field_simp [(ht i).ne']
      rw [a, a]
    · rintro ⟨_, _, _, _, k, hk, _⟩
      exact hk (hy k)

/-- **Theorem 4** of degradation_joint.rst. At any `alpha`, with `r = 1`, that is `beta = K / Y`, let
`b = - sum rho' (log k j)` and `x = K D / b`. No parameters have a log-likelihood more than `b (x - 1 - log x)` above the
one there. `D > 0`: where all rates are the same there is no ceiling, and no best answer. -/
theorem gamma_plain_ceiling [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) (hd : 0 < d) {α : ℝ} (hα : 0 < α)
    (hD : 0 < entropy Finset.univ (fun j => t j / ∑ i, t i) (fun j => y j / ∑ i, y i)) :
    let K := α * ∑ j, t j
    let b := -∑ j, rhoSlope (log (α * t j))
    let x := K * entropy Finset.univ (fun j => t j / ∑ i, t i) (fun j => y j / ∑ i, y i) / b
    ∀ α' β' g', 0 < α' → 0 < β' →
      gammaLogLik y t z d α' β' g' ≤ gammaLogLik y t z d α (K / ∑ j, y j) 0 + b * (x - 1 - log x) := by
  intro K b x α' β' g' hα' hβ'
  have hT : 0 < ∑ j, t j := Finset.sum_pos (fun j _ => ht j) Finset.univ_nonempty
  have hY : 0 < ∑ j, y j := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  have hA : ∃ j, 0 < y j := by obtain ⟨j⟩ := ‹Nonempty ι›; exact ⟨j, hy j⟩
  set D := entropy Finset.univ (fun j => t j / ∑ i, t i) (fun j => y j / ∑ i, y i) with hDdef
  have hK : 0 < K := mul_pos hα hT
  have hb : 0 < b := by
    refine neg_pos.2 (Finset.sum_neg (fun j _ => ?_) Finset.univ_nonempty)
    linarith [(gamma_rho_slope_between (log (α * t j))).2]
  have hall : ∀ α g, allShape y t z α g = α * ∑ j, t j := fun α g => by
    unfold allShape
    rw [above_all hy, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => shape_plain α g j
  have hrise : allRise y = ∑ j, y j := by unfold allRise; rw [above_all hy]
  have parts : ∀ α β g, 0 < α → 0 < β → -gammaLogLik y t z d α β g = (∑ j, log (y j)) + α * (∑ j, t j) * D
      + (∑ j, rho (log (α * t j))) + α * (∑ j, t j) * bend (β * (∑ j, y j) / (α * ∑ j, t j)) := by
    intro α β g hα hβ
    have h := gamma_in_parts (z := z) ht hA hd hα hβ g
    rw [zeros_none hy, Finset.sum_empty, sub_zero, hall, hrise, above_all hy] at h
    rw [h]
    have e1 : entropy Finset.univ (fun j => shape t z α g j / (α * ∑ j, t j)) (fun j => y j / ∑ j, y j) = D := by
      rw [hDdef]
      congr 1
      funext j
      rw [shape_plain, mul_div_mul_left _ _ hα.ne']
    rw [e1]
    simp only [shape_plain]
  have p0 := parts α (K / ∑ j, y j) 0 hα (by positivity)
  have p1 := parts α' β' g' hα' hβ'
  have hr0 : bend (K / (∑ j, y j) * (∑ j, y j) / (α * ∑ j, t j)) = 0 := by
    rw [div_mul_cancel₀ _ hY.ne', div_self hK.ne']; simp [bend]
  rw [hr0, mul_zero, add_zero] at p0
  have hr1 : 0 ≤ α' * (∑ j, t j) * bend (β' * (∑ j, y j) / (α' * ∑ j, t j)) :=
    mul_nonneg (by positivity) (bend_nonneg (by positivity))
  -- the tangent of the part of the shapes
  have tangent : ∀ v w, rho v + rhoSlope v * (w - v) ≤ rho w := by
    intro v w
    rcases lt_trichotomy v w with h | h | h
    · have := gamma_rho_convex.convexOn.le_slope_of_hasDerivAt (mem_univ v) (mem_univ w) h (gamma_rho_hasDerivAt v)
      rw [slope_def_field, le_div_iff₀ (sub_pos.2 h)] at this
      linarith
    · subst h; simp
    · have := gamma_rho_convex.convexOn.slope_le_of_hasDerivAt (mem_univ w) (mem_univ v) h (gamma_rho_hasDerivAt v)
      rw [slope_def_field, div_le_iff₀ (sub_pos.2 h)] at this
      linarith
  have hsum : (∑ j, rho (log (α * t j))) - b * (log α' - log α) ≤ ∑ j, rho (log (α' * t j)) := by
    have e : b * (log α' - log α) = -∑ j, rhoSlope (log (α * t j)) * (log α' - log α) := by
      simp only [b]; rw [neg_mul, Finset.sum_mul]
    rw [e, sub_neg_eq_add, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    have := tangent (log (α * t j)) (log (α' * t j))
    have e2 : log (α' * t j) - log (α * t j) = log α' - log α := by
      rw [log_mul hα'.ne' (ht j).ne', log_mul hα.ne' (ht j).ne']; ring
    rwa [e2] at this
  -- the least of `K' D - b log K'`
  have hx : 0 < x := by positivity
  have hleast := log_le_sub_one_of_pos (show 0 < α' * (∑ j, t j) * D / b by positivity)
  have e3 : log (α' * (∑ j, t j) * D / b) = log α' - log α + log x := by
    simp only [x, K]
    rw [log_div (by positivity) hb.ne', log_div (by positivity) hb.ne', log_mul (by positivity) hD.ne',
      log_mul (by positivity) hD.ne', log_mul hα'.ne' hT.ne', log_mul hα.ne' hT.ne']
    ring
  rw [e3] at hleast
  have h4 := mul_le_mul_of_nonneg_left hleast hb.le
  have e4 : b * (α' * (∑ j, t j) * D / b - 1) = α' * (∑ j, t j) * D - b := by field_simp
  have e5 : b * (x - 1 - log x) = α * (∑ j, t j) * D - b - b * log x := by
    have e6 : b * x = α * (∑ j, t j) * D := by
      have : x = α * (∑ j, t j) * D / b := rfl
      rw [this]; field_simp
    rw [← e6]; ring
  rw [e4] at h4
  rw [e5]
  linarith

/-- Where two rates differ, `D > 0`. -/
theorem gamma_plain_entropy_pos [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) (h : ∃ i j, y i / t i ≠ y j / t j) :
    0 < entropy Finset.univ (fun j => t j / ∑ i, t i) (fun j => y j / ∑ i, y i) := by
  have hT : 0 < ∑ j, t j := Finset.sum_pos (fun j _ => ht j) Finset.univ_nonempty
  have hY : 0 < ∑ j, y j := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  have h1 : ∀ j ∈ Finset.univ, 0 ≤ t j / ∑ i, t i := fun j _ => (div_pos (ht j) hT).le
  have h2 : ∀ j ∈ Finset.univ, 0 < y j / ∑ i, y i := fun j _ => div_pos (hy j) hY
  have h3 : ∑ j, t j / ∑ i, t i = ∑ j, y j / ∑ i, y i := by
    rw [← Finset.sum_div, ← Finset.sum_div, div_self hT.ne', div_self hY.ne']
  refine (entropy_nonneg h1 h2 h3).lt_of_ne fun h0 => ?_
  have h4 := entropy_zero h1 h2 h3 h0.symm
  obtain ⟨i, j, hne⟩ := h
  have a : ∀ i, y i / t i = (∑ i, y i) / ∑ i, t i := fun i => by
    have := h4 i (Finset.mem_univ i)
    rw [div_eq_div_iff hT.ne' hY.ne'] at this
    rw [div_eq_div_iff (ht i).ne' hT.ne']
    linarith
  exact hne (by rw [a, a])

end Surpyval.DegradationGammaPlain

#print axioms Surpyval.DegradationGammaPlain.gamma_plain_one_flat
#print axioms Surpyval.DegradationGammaPlain.gamma_plain_one_peak
#print axioms Surpyval.DegradationGammaPlain.gamma_plain_best_iff
#print axioms Surpyval.DegradationGammaPlain.gamma_plain_ceiling
#print axioms Surpyval.DegradationGammaPlain.gamma_plain_entropy_pos
