import SurpyvalProofs.DegradationGammaBest
import SurpyvalProofs.DegradationCovers

/-!
# The gamma process with stress: a floor over a simplex

Theorem 5 of `degradation_joint.rst`: with the best rate the cost of the shares `p` of a clock is
`exp kappa * D g + sum rho (kappa + log p j)`; on a simplex of coefficients it lies above a number that its corners give.
-/

open Filter Topology Set Matrix Real

namespace Surpyval.DegradationGammaCover

open Surpyval.DegradationGammaShape Surpyval.DegradationGammaChance Surpyval.DegradationWiener Surpyval.DegradationGamma
open Surpyval.DegradationWienerExists Surpyval.DegradationGammaExists Surpyval.DegradationGammaBest

variable {ι : Type*} [Fintype ι] {q : ℕ}

/-- `p j`, the share of the increment `j` in the time on the clock. -/
noncomputable def share (t : ι → ℝ) (z : ι → Fin q → ℝ) (g : Fin q → ℝ) (j : ι) : ℝ := onClock t z g j / allTime t z g

/-- `D`, the relative entropy of the shares from those of the increments. -/
noncomputable def gammaD (y t : ι → ℝ) (z : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ :=
  entropy Finset.univ (share t z g) fun j => y j / total y

/-- `sum rho (log k j)`, the part of the shapes, at `(kappa, g)`, `kappa` the log of the sum of the shapes. -/
noncomputable def gammaR (t : ι → ℝ) (z : ι → Fin q → ℝ) (p : ℝ × (Fin q → ℝ)) : ℝ :=
  ∑ j, rho (p.1 + log (share t z p.2 j))

/-- `N` with `r = 1`, less `sum log y j`. -/
noncomputable def coverCost (y t : ι → ℝ) (z : ι → Fin q → ℝ) (κ : ℝ) (g : Fin q → ℝ) : ℝ :=
  exp κ * gammaD y t z g + gammaR t z (κ, g)

variable {y t : ι → ℝ} {z : ι → Fin q → ℝ} {d : ℝ}

lemma share_pos [Nonempty ι] (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) (j : ι) : 0 < share t z g j :=
  div_pos (onClock_pos ht g j) (allTime_pos ht g)

lemma share_sum [Nonempty ι] (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) : ∑ j, share t z g j = 1 := by
  unfold share
  rw [← Finset.sum_div]; exact div_self (allTime_pos ht g).ne'

lemma log_share [Nonempty ι] (ht : ∀ j, 0 < t j) (g : Fin q → ℝ) (j : ι) :
    log (share t z g j) = log (t j) + g ⬝ᵥ z j - log (allTime t z g) := by
  unfold share onClock
  rw [log_div (mul_pos (ht j) (exp_pos _)).ne' (allTime_pos ht g).ne', log_mul (ht j).ne' (exp_pos _).ne', log_exp]

lemma above_univ (hy : ∀ j, 0 < y j) : above y = Finset.univ := by ext j; simp [mem_above, hy j]

lemma zeros_empty (hy : ∀ j, 0 < y j) : zeros y = ∅ := by ext j; simp [mem_zeros, hy j]

/-- Without increments of 0 the negative log-likelihood is `coverCost`, the constant and the part of the rate. -/
lemma cost_parts [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) (hd : 0 < d) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β)
    (g : Fin q → ℝ) :
    -gammaLogLik y t z d α β g = (∑ j, log (y j)) + coverCost y t z (log (α * allTime t z g)) g
      + α * allTime t z g * bend (β * total y / (α * allTime t z g)) := by
  have hA : ∃ j, 0 < y j := by obtain ⟨j⟩ := ‹Nonempty ι›; exact ⟨j, hy j⟩
  have hT := allTime_pos (s := z) ht g
  have h := gamma_in_parts (z := z) ht hA hd hα hβ g
  have hK : allShape y t z α g = α * allTime t z g := by
    unfold allShape allTime; rw [above_univ hy, Finset.mul_sum]; rfl
  have hY : allRise y = total y := by unfold allRise total; rw [above_univ hy]
  rw [zeros_empty hy, Finset.sum_empty, sub_zero, hK, hY, above_univ hy] at h
  rw [h]
  have e1 : (fun j => shape t z α g j / (α * allTime t z g)) = share t z g := by
    funext j; unfold shape share; rw [mul_div_mul_left _ _ hα.ne']
  have e2 : ∑ j, rho (log (shape t z α g j)) = gammaR t z (log (α * allTime t z g), g) := by
    unfold gammaR
    refine Finset.sum_congr rfl fun j _ => ?_
    congr 1
    unfold shape
    rw [← log_mul (by positivity) (share_pos ht g j).ne']
    congr 1
    unfold share; field_simp
  rw [e1, e2]
  unfold coverCost gammaD
  rw [exp_log (by positivity)]
  ring

/-- **The cost with the best rate** (Theorem 5 of degradation_joint.rst, its setting). No rate does better than `r = 1`,
and `r = 1` gives `coverCost`. -/
theorem gamma_cover_cost [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) (hd : 0 < d) {α : ℝ} (hα : 0 < α)
    (g : Fin q → ℝ) :
    (∀ β, 0 < β → (∑ j, log (y j)) + coverCost y t z (log (α * allTime t z g)) g ≤ -gammaLogLik y t z d α β g) ∧
      -gammaLogLik y t z d α (α * allTime t z g / total y) g
        = (∑ j, log (y j)) + coverCost y t z (log (α * allTime t z g)) g := by
  have hT := allTime_pos (s := z) ht g
  have hY : 0 < total y := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  constructor
  · intro β hβ
    rw [cost_parts ht hy hd hα hβ g]
    have := mul_nonneg (mul_pos hα hT).le (bend_nonneg (show 0 < β * total y / (α * allTime t z g) by positivity))
    linarith
  · rw [cost_parts ht hy hd hα (by positivity) g, div_mul_cancel₀ _ hY.ne', div_self (by positivity)]
    simp [bend]

/-! ## The part of the shapes is convex -/

lemma log_allTime_convex [Nonempty ι] (ht : ∀ j, 0 < t j) : ConvexOn ℝ univ fun g => log (allTime t z g) := by
  have := Surpyval.DegradationCovers.log_sum_convex Finset.univ_nonempty (fun j _ => ht j) fun j => -z j
  refine this.congr fun g _ => ?_
  simp only [DegradationDirections.expSum, allTime, onClock, dotProduct_neg, neg_neg]

lemma gammaR_convex [Nonempty ι] (ht : ∀ j, 0 < t j) : ConvexOn ℝ univ (gammaR t z) := by
  have hT := log_allTime_convex (z := z) ht
  refine ⟨convex_univ, fun x _ w _ a b ha hb hab => ?_⟩
  unfold gammaR
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  have h1 := hT.2 (mem_univ x.2) (mem_univ w.2) ha hb hab
  have h2 : a * (x.1 + log (share t z x.2 j)) + b * (w.1 + log (share t z w.2 j))
      ≤ (a • x + b • w).1 + log (share t z (a • x + b • w).2 j) := by
    simp only [log_share ht, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct,
      smul_eq_mul] at h1 ⊢
    nlinarith [congrArg (· * log (t j)) hab]
  exact (gamma_rho_falls.antitone h2).trans (gamma_rho_convex.convexOn.2 (mem_univ _) (mem_univ _) ha hb hab)

/-! ## A floor from a linear floor of `D` -/

/-- **Theorem 5, second part** of degradation_joint.rst, with any lower bound `l` of `D` that is linear in `g`. The value
`a`, the slope `-b` in `kappa` and the slopes `h` in `g` of the part of the shapes are taken at any `(kappa, c)`. -/
theorem gamma_cover_simplex [Nonempty ι] (ht : ∀ j, 0 < t j) {κ' : Type*} {v : κ' → Fin q → ℝ} {c : Fin q → ℝ} {κ : ℝ}
    {R' : ℝ × (Fin q → ℝ) →L[ℝ] ℝ} (hR : HasFDerivAt (gammaR t z) R' (κ, c)) {l₀ : ℝ} {l₁ : (Fin q → ℝ) →L[ℝ] ℝ}
    (hl : ∀ g ∈ convexHull ℝ (range v), l₀ + l₁ (g - c) ≤ gammaD y t z g) (hpos : ∀ i, 0 < l₀ + l₁ (v i - c)) :
    let a := gammaR t z (κ, c)
    let b := -R' (1, 0)
    let h : (Fin q → ℝ) → ℝ := fun e => R' (0, e)
    ∀ (k : ℝ) (g : Fin q → ℝ), g ∈ convexHull ℝ (range v) →
      ∃ i, a + b * (1 - log b + κ) + h (v i - c) + b * log (l₀ + l₁ (v i - c)) ≤ coverCost y t z k g := by
  intro a b h k g hg
  -- the slope in `kappa` is below 0
  have hb : 0 < b := by
    have h1 : HasDerivAt (fun x : ℝ => gammaR t z (x, c)) (R' (1, 0)) κ := by
      have h2 : HasDerivAt (fun x : ℝ => (x, c)) ((1 : ℝ), (0 : Fin q → ℝ)) κ :=
        (hasDerivAt_id' κ).prodMk (hasDerivAt_const κ c)
      exact HasFDerivAt.comp_hasDerivAt κ hR h2
    have h3 : HasDerivAt (fun x : ℝ => gammaR t z (x, c)) (∑ j, rhoSlope (κ + log (share t z c j))) κ := by
      unfold gammaR
      refine HasDerivAt.fun_sum fun j _ => ?_
      simpa using (gamma_rho_hasDerivAt (κ + log (share t z c j))).comp_add_const κ _
    have h4 := h1.unique h3
    have h5 : ∑ j, rhoSlope (κ + log (share t z c j)) < 0 := Finset.sum_neg
      (fun j _ => by linarith [(gamma_rho_slope_between (κ + log (share t z c j))).2]) Finset.univ_nonempty
    simp only [b]
    rw [h4]; linarith
  let C : Set (Fin q → ℝ) := {x | 0 < l₀ + l₁ (x - c)}
  have line : ∀ (x w : Fin q → ℝ) (α β : ℝ), α + β = 1 →
      l₀ + l₁ (α • x + β • w - c) = α * (l₀ + l₁ (x - c)) + β * (l₀ + l₁ (w - c)) := by
    intro x w α β hαβ
    have e : α • x + β • w - c = α • (x - c) + β • (w - c) := by
      rw [smul_sub, smul_sub, ← add_sub_add_comm, ← add_smul, hαβ, one_smul]
    rw [e, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
    linear_combination -l₀ * hαβ
  have hC : Convex ℝ C := by
    intro x hx w hw α β hα hβ hαβ
    show 0 < l₀ + l₁ (α • x + β • w - c)
    rw [line x w α β hαβ]
    have hx : 0 < l₀ + l₁ (x - c) := hx
    have hw : 0 < l₀ + l₁ (w - c) := hw
    rcases hα.eq_or_lt with h0 | h0
    · have : β = 1 := by linarith
      rw [← h0, this]; linarith
    · have := mul_pos h0 hx
      have := mul_nonneg hβ hw.le
      linarith
  let F : (Fin q → ℝ) → ℝ := fun x => a + b * (1 - log b + κ) + h (x - c) + b * log (l₀ + l₁ (x - c))
  have hF : ConcaveOn ℝ C F := by
    refine ⟨hC, fun x hx w hw α β hα hβ hαβ => ?_⟩
    have h1 : α * log (l₀ + l₁ (x - c)) + β * log (l₀ + l₁ (w - c))
        ≤ log (α * (l₀ + l₁ (x - c)) + β * (l₀ + l₁ (w - c))) :=
      strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hw) hα hβ hαβ
    simp only [smul_eq_mul]
    have h2 := mul_le_mul_of_nonneg_left h1 hb.le
    simp only [F]
    rw [line x w α β hαβ]
    have e : h (α • x + β • w - c) = α * h (x - c) + β * h (w - c) := by
      have e : α • x + β • w - c = α • (x - c) + β • (w - c) := by
        rw [smul_sub, smul_sub, ← add_sub_add_comm, ← add_smul, hαβ, one_smul]
      simp only [h]
      rw [e, show ((0 : ℝ), α • (x - c) + β • (w - c)) = α • ((0 : ℝ), x - c) + β • ((0 : ℝ), w - c) by ext <;> simp,
        map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
    rw [e]
    have hβ' : β = 1 - α := by linarith
    subst hβ'
    linarith
  have hgC : g ∈ C := by
    refine (convexHull_min ?_ hC) hg
    rintro _ ⟨i, rfl⟩; exact hpos i
  obtain ⟨_, ⟨i, rfl⟩, hw⟩ := hF.exists_le_of_mem_convexHull (by rintro _ ⟨i, rfl⟩; exact hpos i) hg
  refine ⟨i, ?_⟩
  refine le_trans hw ?_
  -- the tangent of the part of the shapes
  have h1 := Surpyval.DegradationCovers.tangent_below (gammaR_convex (z := z) ht) (mem_univ (κ, c)) (mem_univ (k, g)) hR
  have h2 : R' ((k, g) - (κ, c)) = -b * (k - κ) + h (g - c) := by
    have : (k, g) - (κ, c) = (k - κ) • ((1 : ℝ), (0 : Fin q → ℝ)) + ((0 : ℝ), g - c) := by ext <;> simp
    rw [this, map_add, map_smul, smul_eq_mul]
    simp only [b, h]; ring
  rw [h2] at h1
  have hgl : 0 < l₀ + l₁ (g - c) := hgC
  have h3 := mul_le_mul_of_nonneg_left (hl g hg) (exp_pos k).le
  have h4 := log_le_sub_one_of_pos (show 0 < exp k * (l₀ + l₁ (g - c)) / b by positivity)
  rw [log_div (by positivity) hb.ne', log_mul (exp_pos k).ne' hgl.ne', log_exp] at h4
  have h5 := mul_le_mul_of_nonneg_left h4 hb.le
  have h6 : b * (exp k * (l₀ + l₁ (g - c)) / b - 1) = exp k * (l₀ + l₁ (g - c)) - b := by field_simp
  rw [h6] at h5
  simp only [F, coverCost]
  linarith

end Surpyval.DegradationGammaCover

#print axioms Surpyval.DegradationGammaCover.gamma_cover_cost
#print axioms Surpyval.DegradationGammaCover.gamma_cover_simplex
