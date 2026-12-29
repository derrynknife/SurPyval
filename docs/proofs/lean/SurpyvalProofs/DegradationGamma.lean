import SurpyvalProofs.DegradationGammaShape
import SurpyvalProofs.DegradationGammaChance
import SurpyvalProofs.DegradationWienerExists

/-!
# The gamma process: its likelihood in three parts

The increments `y j` over the times `t j > 0` at the stresses `z j` are `Gamma(k j, beta)` with the shape
`k j = alpha * t j * exp (g ⬝ᵥ z j)`. One that is recorded as 0 is known to be at most `d > 0`. That is `GammaProcess` of
SurPyval. Lemma 4 of `degradation_joint.rst`: the negative log-likelihood is a relative entropy, a part of the shapes, a
part of the rate and a part of the increments of 0.
-/

open Filter Topology Set Matrix Real ProbabilityTheory

namespace Surpyval.DegradationGamma

open Surpyval.DegradationGammaShape Surpyval.DegradationGammaChance Surpyval.DegradationWiener

variable {ι : Type*} [Fintype ι] {q : ℕ}

/-- The shape `k j` of the increment `j`. -/
noncomputable def shape (t : ι → ℝ) (z : ι → Fin q → ℝ) (α : ℝ) (g : Fin q → ℝ) (j : ι) : ℝ := α * onClock t z g j

open Classical in
/-- `A`, the increments above 0. -/
noncomputable def above (y : ι → ℝ) : Finset ι := Finset.univ.filter fun j => 0 < y j

open Classical in
/-- `Z`, the others. -/
noncomputable def zeros (y : ι → ℝ) : Finset ι := Finset.univ.filter fun j => ¬0 < y j

/-- The log-likelihood of a gamma process with the shape `alpha` a unit of time, the rate `beta` and the coefficients `g`
of the stresses: a density for an increment above 0, and for another the chance of at most `d`. -/
noncomputable def gammaLogLik (y t : ι → ℝ) (z : ι → Fin q → ℝ) (d α β : ℝ) (g : Fin q → ℝ) : ℝ :=
  (∑ j ∈ above y, log (gammaPDFReal (shape t z α g j) β (y j)))
    + ∑ j ∈ zeros y, log (cdf (gammaMeasure (shape t z α g j) β) d)

/-- A *best answer*: no other parameters have a higher likelihood. -/
def IsGammaBest (y t : ι → ℝ) (z : ι → Fin q → ℝ) (d α β : ℝ) (g : Fin q → ℝ) : Prop :=
  0 < α ∧ 0 < β ∧ ∀ α' β' g', 0 < α' → 0 < β' → gammaLogLik y t z d α' β' g' ≤ gammaLogLik y t z d α β g

/-- `K`, the sum of the shapes of the increments above 0. -/
noncomputable def allShape (y t : ι → ℝ) (z : ι → Fin q → ℝ) (α : ℝ) (g : Fin q → ℝ) : ℝ :=
  ∑ j ∈ above y, shape t z α g j

/-- `Y`, the sum of the increments above 0. -/
noncomputable def allRise (y : ι → ℝ) : ℝ := ∑ j ∈ above y, y j

/-- The relative entropy of the shares `p` from the shares `r`. -/
noncomputable def entropy (F : Finset ι) (p r : ι → ℝ) : ℝ := ∑ j ∈ F, p j * log (p j / r j)

/-- `r - 1 - log r`. -/
noncomputable def bend (r : ℝ) : ℝ := r - 1 - log r

variable {y t : ι → ℝ} {z : ι → Fin q → ℝ} {d α β : ℝ} {g : Fin q → ℝ}

lemma mem_above {j : ι} : j ∈ above y ↔ 0 < y j := by classical simp [above]

lemma mem_zeros {j : ι} : j ∈ zeros y ↔ ¬0 < y j := by classical simp [zeros]

omit [Fintype ι] in
lemma shape_pos (ht : ∀ j, 0 < t j) (hα : 0 < α) (g : Fin q → ℝ) (j : ι) : 0 < shape t z α g j :=
  mul_pos hα (onClock_pos ht g j)

lemma allShape_pos (ht : ∀ j, 0 < t j) (hα : 0 < α) (hA : ∃ j, 0 < y j) (g : Fin q → ℝ) : 0 < allShape y t z α g :=
  Finset.sum_pos (fun j _ => shape_pos ht hα g j) (hA.imp fun _ h => mem_above.2 h)

lemma allRise_pos (hA : ∃ j, 0 < y j) : 0 < allRise y :=
  Finset.sum_pos (fun _ h => mem_above.1 h) (hA.imp fun _ h => mem_above.2 h)

omit [Fintype ι] in
/-- A relative entropy is at least 0. -/
lemma entropy_nonneg {F : Finset ι} {p r : ι → ℝ} (hp : ∀ j ∈ F, 0 ≤ p j) (hr : ∀ j ∈ F, 0 < r j)
    (h : ∑ j ∈ F, p j = ∑ j ∈ F, r j) : 0 ≤ entropy F p r := by
  have : ∑ j ∈ F, (p j - r j) ≤ entropy F p r := by
    refine Finset.sum_le_sum fun j hj => ?_
    rcases (hp j hj).eq_or_lt with h0 | h0
    · rw [← h0]; simp [(hr j hj).le]
    · have h1 := log_le_sub_one_of_pos (div_pos (hr j hj) h0)
      have h2 : log (p j / r j) = -log (r j / p j) := by rw [← log_inv, inv_div]
      have h3 : p j * (r j / p j - 1) = r j - p j := by field_simp
      rw [h2]
      nlinarith [mul_le_mul_of_nonneg_left h1 h0.le]
  rw [Finset.sum_sub_distrib, h, sub_self] at this
  exact this

omit [Fintype ι] in
/-- and is 0 only where the shares are the same. -/
lemma entropy_zero {F : Finset ι} {p r : ι → ℝ} (hp : ∀ j ∈ F, 0 ≤ p j) (hr : ∀ j ∈ F, 0 < r j)
    (h : ∑ j ∈ F, p j = ∑ j ∈ F, r j) (h0 : entropy F p r = 0) : ∀ j ∈ F, p j = r j := by
  have each : ∀ j ∈ F, 0 ≤ p j * log (p j / r j) - (p j - r j) ∧
      (p j * log (p j / r j) - (p j - r j) = 0 → p j = r j) := by
    intro j hj
    rcases (hp j hj).eq_or_lt with h0 | h0
    · rw [← h0]; simp [(hr j hj).le]; exact fun h => h.symm
    · have hq := div_pos (hr j hj) h0
      have h2 : log (p j / r j) = -log (r j / p j) := by rw [← log_inv, inv_div]
      have h3 : p j * (r j / p j - 1) = r j - p j := by field_simp
      constructor
      · rw [h2]
        nlinarith [mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos hq) h0.le]
      · intro he
        by_contra hne
        have hne' : r j / p j ≠ 1 := fun h => hne ((div_eq_one_iff_eq h0.ne').1 h).symm
        rw [h2] at he
        nlinarith [mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos hq hne') h0]
  have hs : ∑ j ∈ F, (p j * log (p j / r j) - (p j - r j)) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, h, sub_self, sub_zero]; exact h0
  intro j hj
  exact (each j hj).2 ((Finset.sum_eq_zero_iff_of_nonneg fun i hi => (each i hi).1).1 hs j hj)

lemma bend_nonneg {r : ℝ} (hr : 0 < r) : 0 ≤ bend r := by unfold bend; linarith [log_le_sub_one_of_pos hr]

lemma bend_pos {r : ℝ} (hr : 0 < r) (h : r ≠ 1) : 0 < bend r := by unfold bend; linarith [log_lt_sub_one_of_pos hr h]

/-- What one increment above 0 adds. -/
lemma log_gammaPDF {k y : ℝ} (hk : 0 < k) (hβ : 0 < β) (hy : 0 < y) :
    log (gammaPDFReal k β y) = -(rho (log k) + k * log k - k) + k * log β + (k - 1) * log y - β * y := by
  have hG := Gamma_pos_of_pos hk
  unfold gammaPDFReal rho logG
  rw [ite_eq_left hy.le, log_mul (by positivity) (exp_pos _).ne', log_mul (by positivity) (by positivity),
    log_div (by positivity) hG.ne', log_exp, log_rpow hβ, log_rpow hy, exp_log hk]
  ring

/-- **Lemma 4** of degradation_joint.rst. The negative log-likelihood in its parts, `K D`, the sum of the `rho (log k j)`,
`K (r - 1 - log r)` with `r = beta Y / K`, and the logs of the chances `P(k j, beta d)`; `sum log y j` is the constant. -/
theorem gamma_in_parts (ht : ∀ j, 0 < t j) (hA : ∃ j, 0 < y j) (hd : 0 < d) (hα : 0 < α) (hβ : 0 < β)
    (g : Fin q → ℝ) :
    -gammaLogLik y t z d α β g = (∑ j ∈ above y, log (y j))
      + allShape y t z α g * entropy (above y) (fun j => shape t z α g j / allShape y t z α g) (fun j => y j / allRise y)
      + (∑ j ∈ above y, rho (log (shape t z α g j)))
      + allShape y t z α g * bend (β * allRise y / allShape y t z α g)
      - ∑ j ∈ zeros y, log (chance (shape t z α g j) (β * d)) := by
  have hK := allShape_pos (z := z) ht hα hA g
  have hY := allRise_pos hA
  have h1 : ∑ j ∈ zeros y, log (cdf (gammaMeasure (shape t z α g j) β) d)
      = ∑ j ∈ zeros y, log (chance (shape t z α g j) (β * d)) :=
    Finset.sum_congr rfl fun j _ => by rw [gamma_cdf_eq_chance (shape_pos ht hα g j) hβ hd.le]
  have h2 : allShape y t z α g
      * entropy (above y) (fun j => shape t z α g j / allShape y t z α g) (fun j => y j / allRise y)
      = ∑ j ∈ above y, (shape t z α g j * log (shape t z α g j) - shape t z α g j * log (y j)
        + shape t z α g j * (log (allRise y) - log (allShape y t z α g))) := by
    unfold entropy
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hk := shape_pos (z := z) ht hα g j
    have hy := mem_above.1 hj
    rw [log_div (by positivity) (by positivity), log_div hk.ne' hK.ne', log_div hy.ne' hY.ne']
    field_simp
    ring
  have h3 : allShape y t z α g * bend (β * allRise y / allShape y t z α g)
      = β * allRise y - allShape y t z α g
        - allShape y t z α g * (log β + log (allRise y) - log (allShape y t z α g)) := by
    unfold bend
    rw [log_div (by positivity) hK.ne', log_mul hβ.ne' hY.ne']
    field_simp
  have h4 : ∑ j ∈ above y, log (gammaPDFReal (shape t z α g j) β (y j))
      = ∑ j ∈ above y, (-(rho (log (shape t z α g j)) + shape t z α g j * log (shape t z α g j) - shape t z α g j)
        + shape t z α g j * log β + (shape t z α g j - 1) * log (y j) - β * y j) :=
    Finset.sum_congr rfl fun j hj => log_gammaPDF (shape_pos ht hα g j) hβ (mem_above.1 hj)
  have h5 : allShape y t z α g * (log β + log (allRise y) - log (allShape y t z α g))
      = ∑ j ∈ above y, shape t z α g j * (log β + log (allRise y) - log (allShape y t z α g)) := by
    rw [← Finset.sum_mul]; rfl
  have h6 : β * allRise y = ∑ j ∈ above y, β * y j := by unfold allRise; rw [Finset.mul_sum]
  have h7 : allShape y t z α g = ∑ j ∈ above y, shape t z α g j := rfl
  unfold gammaLogLik
  rw [h1, h2, h3, h4, h5, h6]
  nth_rewrite 2 [h7]
  rw [neg_add, sub_eq_add_neg _ (∑ j ∈ zeros y, _), ← Finset.sum_neg_distrib]
  congr 1
  simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The shares of the shapes. -/
lemma shares_sum (ht : ∀ j, 0 < t j) (hA : ∃ j, 0 < y j) (hα : 0 < α) (g : Fin q → ℝ) :
    ∑ j ∈ above y, shape t z α g j / allShape y t z α g = 1 := by
  rw [← Finset.sum_div]; exact div_self (allShape_pos ht hα hA g).ne'

lemma rise_shares_sum (hA : ∃ j, 0 < y j) : ∑ j ∈ above y, y j / allRise y = 1 := by
  rw [← Finset.sum_div]; exact div_self (allRise_pos hA).ne'

/-- **Lemma 4 (the parts)** of degradation_joint.rst. Each part but that of the shapes is at least 0, and `D = 0` only
where the shares of the shapes are those of the increments. -/
theorem gamma_parts_nonneg (ht : ∀ j, 0 < t j) (hA : ∃ j, 0 < y j) (hd : 0 < d) (hα : 0 < α) (hβ : 0 < β)
    (g : Fin q → ℝ) :
    0 ≤ entropy (above y) (fun j => shape t z α g j / allShape y t z α g) (fun j => y j / allRise y)
      ∧ 0 ≤ bend (β * allRise y / allShape y t z α g)
      ∧ (∀ j, 0 ≤ -log (chance (shape t z α g j) (β * d)))
      ∧ (entropy (above y) (fun j => shape t z α g j / allShape y t z α g) (fun j => y j / allRise y) = 0 →
        ∀ j ∈ above y, shape t z α g j / allShape y t z α g = y j / allRise y) := by
  have hK := allShape_pos (z := z) ht hα hA g
  have hY := allRise_pos hA
  have hp : ∀ j ∈ above y, 0 ≤ shape t z α g j / allShape y t z α g := fun j _ =>
    (div_pos (shape_pos ht hα g j) hK).le
  have hr : ∀ j ∈ above y, 0 < y j / allRise y := fun j hj => div_pos (mem_above.1 hj) hY
  have hs := (shares_sum (z := z) ht hA hα g).trans (rise_shares_sum hA).symm
  refine ⟨entropy_nonneg hp hr hs, bend_nonneg (by positivity), fun j => ?_, entropy_zero hp hr hs⟩
  have hk := shape_pos (z := z) ht hα g j
  have := log_nonpos (chance_pos hk (mul_pos hβ hd)).le (chance_lt_one hk (mul_pos hβ hd).le).le
  linarith

end Surpyval.DegradationGamma

#print axioms Surpyval.DegradationGamma.gamma_in_parts
#print axioms Surpyval.DegradationGamma.gamma_parts_nonneg
