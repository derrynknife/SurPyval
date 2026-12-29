import SurpyvalProofs.DegradationDirections

/-!
# The Wiener process: when there is a best answer

The increments `y j` over the times `t j > 0` at the stresses `z j` are normal with the mean `mu * tau j` and the
variance `v * tau j`, `tau j = t j * exp (g ⬝ᵥ z j)` the time on the clock of the coefficients `g`. That is
`WienerProcess` of SurPyval, with `v = sigma^2`. Lemma 6 and Theorem 8 of `degradation_joint.rst`.
-/

open Filter Topology Set Matrix Real

namespace Surpyval.DegradationWiener

open Surpyval.DegradationDirections

variable {ι : Type*} [Fintype ι] {q : ℕ}

/-- The time `t j` on the clock of the coefficients `g`. -/
noncomputable def onClock (t : ι → ℝ) (z : ι → Fin q → ℝ) (g : Fin q → ℝ) (j : ι) : ℝ := t j * exp (g ⬝ᵥ z j)

/-- The log-likelihood of a Wiener process with the drift `mu`, the variance `v` of a unit of time and the coefficients
`g` of the stresses. -/
noncomputable def wienerLogLik (y t : ι → ℝ) (z : ι → Fin q → ℝ) (mu v : ℝ) (g : Fin q → ℝ) : ℝ :=
  ∑ j, log (ProbabilityTheory.gaussianPDFReal (mu * onClock t z g j) (v * onClock t z g j).toNNReal (y j))

/-- A *best answer*: no other parameters have a higher likelihood. -/
def IsWienerBest (y t : ι → ℝ) (z : ι → Fin q → ℝ) (mu v : ℝ) (g : Fin q → ℝ) : Prop :=
  0 < v ∧ ∀ mu' v' g', 0 < v' → wienerLogLik y t z mu' v' g' ≤ wienerLogLik y t z mu v g

/-- The stresses measured from their mean. -/
noncomputable def centred (z : ι → Fin q → ℝ) (j : ι) : Fin q → ℝ := z j - (Fintype.card ι : ℝ)⁻¹ • ∑ i, z i

/-- `Y`, the sum of the increments. -/
def total (y : ι → ℝ) : ℝ := ∑ j, y j

/-- `T`, the sum of the times on a clock. -/
noncomputable def allTime (t : ι → ℝ) (s : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ := ∑ j, onClock t s g j

/-- `A = ∑ y j ^ 2 / t j * exp (-(g ⬝ᵥ s j))`, over the increments in `G`. -/
noncomputable def squares (G : Finset ι) (y t : ι → ℝ) (s : ι → Fin q → ℝ) : (Fin q → ℝ) → ℝ :=
  expSum G (fun j => y j ^ 2 / t j) s

/-- `S = A - Y ^ 2 / T`. -/
noncomputable def left (y t : ι → ℝ) (s : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ :=
  squares Finset.univ y t s g - total y ^ 2 / allTime t s g

variable {y t : ι → ℝ} {z s : ι → Fin q → ℝ}

omit [Fintype ι] in
lemma onClock_pos (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) (j : ι) : 0 < onClock t z g j := mul_pos (ht j) (exp_pos _)

lemma allTime_nonneg (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) : 0 ≤ allTime t s g :=
  Finset.sum_nonneg fun j _ => (onClock_pos ht g j).le

lemma allTime_pos [Nonempty ι] (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) : 0 < allTime t s g :=
  Finset.sum_pos (fun j _ => onClock_pos ht g j) Finset.univ_nonempty

lemma centred_sum (z : ι → Fin q → ℝ) : ∑ j, centred z j = 0 := by
  rcases isEmpty_or_nonempty ι with h | h
  · simp
  · have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    simp only [centred, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ]
    rw [← Nat.cast_smul_eq_nsmul ℝ, smul_smul, mul_inv_cancel₀ hn, one_smul, sub_self]

/-- To measure the stresses from their mean changes `mu` and `v` alone. -/
lemma wienerLogLik_centred (mu v : ℝ) (g : Fin q → ℝ) :
    wienerLogLik y t z mu v g = wienerLogLik y t (centred z) (mu * exp (g ⬝ᵥ ((Fintype.card ι : ℝ)⁻¹ • ∑ i, z i)))
      (v * exp (g ⬝ᵥ ((Fintype.card ι : ℝ)⁻¹ • ∑ i, z i))) g := by
  have h : ∀ j, onClock t z g j = exp (g ⬝ᵥ ((Fintype.card ι : ℝ)⁻¹ • ∑ i, z i)) * onClock t (centred z) g j := by
    intro j
    simp only [onClock, centred, dotProduct_sub]
    rw [mul_left_comm, ← exp_add]; congr 2; ring
  simp only [wienerLogLik, h, mul_assoc]

/-- The log-likelihood written out. -/
lemma wienerLogLik_eq (ht : ∀ j, 0 < t j) (hs : ∑ j, s j = 0) {mu v : ℝ} (hv : 0 < v) (g : Fin q → ℝ) :
    wienerLogLik y t s mu v g = -(Fintype.card ι * log (2 * π) + (∑ j, log (t j)) + Fintype.card ι * log v
      + (left y t s g + (total y ^ 2 / allTime t s g - 2 * mu * total y + mu ^ 2 * allTime t s g)) / v) / 2 := by
  have h1 : ∀ j, log (ProbabilityTheory.gaussianPDFReal (mu * onClock t s g j) (v * onClock t s g j).toNNReal (y j))
      = -(log (2 * π) + log (t j) + g ⬝ᵥ s j + log v
        + (y j ^ 2 / t j * exp (-(g ⬝ᵥ s j)) - 2 * mu * y j + mu ^ 2 * onClock t s g j) / v) / 2 := by
    intro j
    have hc := onClock_pos (z := s) ht g j
    have hvc : 0 < v * onClock t s g j := mul_pos hv hc
    rw [ProbabilityTheory.gaussianPDFReal, Real.coe_toNNReal _ hvc.le, log_mul (by positivity) (exp_ne_zero _), log_exp,
      log_inv, log_sqrt (by positivity), log_mul (by positivity) hvc.ne', log_mul hv.ne' hc.ne']
    have e1 : log (onClock t s g j) = log (t j) + g ⬝ᵥ s j := by
      rw [onClock, log_mul (ht j).ne' (exp_ne_zero _), log_exp]
    have e2 : y j ^ 2 / t j * exp (-(g ⬝ᵥ s j)) = y j ^ 2 / onClock t s g j := by
      rw [onClock, exp_neg]; field_simp
    rw [e1, e2]
    field_simp
    ring
  rw [wienerLogLik, Finset.sum_congr rfl fun j _ => h1 j]
  have h2 : ∑ j, g ⬝ᵥ s j = 0 := by rw [← dotProduct_sum, hs, dotProduct_zero]
  simp only [left, squares, expSum, total, allTime, neg_div]
  rw [Finset.sum_neg_distrib, ← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib,
    Finset.sum_add_distrib, h2, ← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  ring

/-- `S` is a sum of squares: `∑ (y j - Y / T * tau j) ^ 2 / tau j`. -/
lemma left_eq (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) :
    left y t s g = ∑ j, (y j - total y / allTime t s g * onClock t s g j) ^ 2 / onClock t s g j := by
  rcases isEmpty_or_nonempty ι with h | h
  · simp [left, squares, expSum, total]
  have hT := (allTime_pos (s := s) ht g).ne'
  have h1 : ∀ j, (y j - total y / allTime t s g * onClock t s g j) ^ 2 / onClock t s g j
      = y j ^ 2 / t j * exp (-(g ⬝ᵥ s j)) - 2 * (total y / allTime t s g) * y j
        + (total y / allTime t s g) ^ 2 * onClock t s g j := by
    intro j
    have hc := (onClock_pos (z := s) ht g j).ne'
    have e2 : y j ^ 2 / t j * exp (-(g ⬝ᵥ s j)) = y j ^ 2 / onClock t s g j := by
      rw [onClock, exp_neg]; field_simp
    rw [e2]; field_simp; ring
  rw [Finset.sum_congr rfl fun j _ => h1 j, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
    ← Finset.mul_sum]
  change _ = _ - 2 * (total y / allTime t s g) * total y + (total y / allTime t s g) ^ 2 * allTime t s g
  simp only [left, squares, expSum]
  field_simp
  ring

lemma left_nonneg (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) : 0 ≤ left y t s g := by
  rw [left_eq ht]
  exact Finset.sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (onClock_pos ht g j).le

/-- **Lemma 6** of degradation_joint.rst, first half. At each clock `g` with `S > 0` the best drift is `Y / T` and the best
variance `S / n`, and no others are as good; twice the negative log-likelihood is then `n * log S` but for a constant. -/
theorem wiener_best_at_clock [Nonempty ι] (ht : ∀ j, 0 < t j) (hs : ∑ j, s j = 0) (g : Fin q → ℝ)
    (hS : 0 < left y t s g) :
    (∀ mu v, 0 < v → wienerLogLik y t s mu v g ≤
        wienerLogLik y t s (total y / allTime t s g) (left y t s g / Fintype.card ι) g) ∧
      (∀ mu v, 0 < v → wienerLogLik y t s mu v g =
          wienerLogLik y t s (total y / allTime t s g) (left y t s g / Fintype.card ι) g →
        mu = total y / allTime t s g ∧ v = left y t s g / Fintype.card ι) ∧
      -2 * wienerLogLik y t s (total y / allTime t s g) (left y t s g / Fintype.card ι) g =
        Fintype.card ι * log (left y t s g) + (Fintype.card ι * log (2 * π) + (∑ j, log (t j))
          - Fintype.card ι * log (Fintype.card ι) + Fintype.card ι) := by
  have hn : (0:ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hT := allTime_pos (s := s) ht g
  set S := left y t s g with hSdef
  set T := allTime t s g with hTdef
  set Y := total y with hYdef
  set n : ℝ := (Fintype.card ι : ℝ) with hndef
  have hv0 : 0 < S / n := div_pos hS hn
  have e0 : wienerLogLik y t s (Y / T) (S / n) g = -(n * log (2 * π) + (∑ j, log (t j)) + n * log (S / n) + n) / 2 := by
    rw [wienerLogLik_eq ht hs hv0, ← hSdef, ← hTdef, ← hYdef, ← hndef]
    have : (S + (Y ^ 2 / T - 2 * (Y / T) * Y + (Y / T) ^ 2 * T)) / (S / n) = n := by field_simp; ring
    rw [this]
  -- how much is lost elsewhere
  have key : ∀ mu v, 0 < v → wienerLogLik y t s (Y / T) (S / n) g - wienerLogLik y t s mu v g =
      (n * ((S / n) / v - 1 - log ((S / n) / v)) + T * (mu - Y / T) ^ 2 / v) / 2 := by
    intro mu v hv
    rw [e0, wienerLogLik_eq ht hs hv, ← hSdef, ← hTdef, ← hYdef, ← hndef, log_div hv0.ne' hv.ne']
    field_simp
    ring
  have hpos : ∀ mu v, 0 < v → 0 ≤ n * ((S / n) / v - 1 - log ((S / n) / v)) ∧ 0 ≤ T * (mu - Y / T) ^ 2 / v := by
    intro mu v hv
    have := log_le_sub_one_of_pos (div_pos hv0 hv)
    exact ⟨mul_nonneg hn.le (by linarith), by positivity⟩
  refine ⟨fun mu v hv => ?_, fun mu v hv he => ?_, ?_⟩
  · have := key mu v hv; have := hpos mu v hv; linarith
  · have h1 := key mu v hv
    obtain ⟨h2, h3⟩ := hpos mu v hv
    rw [he, sub_self] at h1
    have h4 : T * (mu - Y / T) ^ 2 / v = 0 := by linarith
    have h5 : n * ((S / n) / v - 1 - log ((S / n) / v)) = 0 := by linarith
    constructor
    · have : (mu - Y / T) ^ 2 = 0 := by
        rcases div_eq_zero_iff.mp h4 with h | h
        · exact (mul_eq_zero.mp h).resolve_left hT.ne'
        · exact absurd h hv.ne'
      exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
    · by_contra hne
      have hr : (S / n) / v ≠ 1 := fun h => hne ((div_eq_one_iff_eq hv.ne').mp h).symm
      have := log_lt_sub_one_of_pos (div_pos hv0 hv) hr
      have : 0 < n * ((S / n) / v - 1 - log ((S / n) / v)) := mul_pos hn (by linarith)
      linarith
  · rw [e0, log_div hS.ne' hn.ne']; ring

/-- **Lemma 6** of degradation_joint.rst, second half. Where `S = 0` on some clock the likelihood has no upper limit. -/
theorem wiener_no_limit_if_exact [Nonempty ι] (ht : ∀ j, 0 < t j) (hs : ∑ j, s j = 0) (g : Fin q → ℝ)
    (hS : left y t s g = 0) (M : ℝ) : ∃ mu v, 0 < v ∧ M < wienerLogLik y t s mu v g := by
  have hn : (0:ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hT := allTime_pos (s := s) ht g
  have h1 : Tendsto (fun v => -(Fintype.card ι * log (2 * π) + (∑ j, log (t j)) + Fintype.card ι * log v) / 2)
      (𝓝[>] 0) atTop := by
    refine Tendsto.atTop_div_const two_pos (tendsto_neg_atBot_atTop.comp ?_)
    exact tendsto_atBot_add_const_left _ _ (tendsto_log_nhdsGT_zero.const_mul_atBot hn)
  obtain ⟨v, h2, hv⟩ := ((h1.eventually_gt_atTop M).and self_mem_nhdsWithin).exists
  refine ⟨total y / allTime t s g, v, hv, ?_⟩
  rw [wienerLogLik_eq ht hs hv, hS]
  have : (0 + (total y ^ 2 / allTime t s g - 2 * (total y / allTime t s g) * total y
      + (total y / allTime t s g) ^ 2 * allTime t s g)) / v = 0 := by
    rw [div_eq_zero_iff]; left; field_simp; ring
  rw [this, add_zero]
  exact h2

/-- With `S > 0` on every clock, the best answers are at the clocks at which `S` is least. -/
lemma wiener_best_iff_least [Nonempty ι] (ht : ∀ j, 0 < t j) (hS : ∀ g, 0 < left y t (centred z) g) :
    (∃ mu v g, IsWienerBest y t z mu v g) ↔ ∃ g, ∀ g', left y t (centred z) g ≤ left y t (centred z) g' := by
  have hs := centred_sum z
  have hn : (0:ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hval : ∀ g g', (left y t (centred z) g ≤ left y t (centred z) g' ↔
      wienerLogLik y t (centred z) (total y / allTime t (centred z) g') (left y t (centred z) g' / Fintype.card ι) g' ≤
      wienerLogLik y t (centred z) (total y / allTime t (centred z) g) (left y t (centred z) g / Fintype.card ι) g) := by
    intro g g'
    have h1 := (wiener_best_at_clock ht hs g (hS g)).2.2
    have h2 := (wiener_best_at_clock ht hs g' (hS g')).2.2
    rw [← log_le_log_iff (hS g) (hS g'), ← mul_le_mul_iff_right₀ hn]
    constructor <;> intro h <;> linarith
  let e : (Fin q → ℝ) → ℝ := fun g => exp (g ⬝ᵥ ((Fintype.card ι : ℝ)⁻¹ • ∑ i, z i))
  have he : ∀ g, 0 < e g := fun g => exp_pos _
  constructor
  · rintro ⟨mu, v, g, hv, hb⟩
    refine ⟨g, fun g' => (hval g g').mpr ?_⟩
    have h1 := hb (total y / allTime t (centred z) g' / e g') (left y t (centred z) g' / Fintype.card ι / e g') g'
      (div_pos (div_pos (hS g') hn) (he g'))
    rw [wienerLogLik_centred, wienerLogLik_centred mu, div_mul_cancel₀ _ (he g').ne', div_mul_cancel₀ _ (he g').ne'] at h1
    exact h1.trans ((wiener_best_at_clock ht hs g (hS g)).1 _ _ (mul_pos hv (he g)))
  · rintro ⟨g, hg⟩
    refine ⟨total y / allTime t (centred z) g / e g, left y t (centred z) g / Fintype.card ι / e g, g,
      div_pos (div_pos (hS g) hn) (he g), fun mu' v' g' hv' => ?_⟩
    rw [wienerLogLik_centred, wienerLogLik_centred (total y / allTime t (centred z) g / e g),
      div_mul_cancel₀ _ (he g).ne', div_mul_cancel₀ _ (he g).ne']
    exact ((wiener_best_at_clock ht hs g' (hS g')).1 _ _ (mul_pos hv' (he g'))).trans ((hval g g').mp (hg g'))

end Surpyval.DegradationWiener

#print axioms Surpyval.DegradationWiener.wiener_best_at_clock
#print axioms Surpyval.DegradationWiener.wiener_no_limit_if_exact
