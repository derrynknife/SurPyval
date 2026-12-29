import SurpyvalProofs.EquivalenceClimb

/-!
# Two clocks, an Exponential: what tangent planes prove

`docs/proofs/equivalence_ageing.rst`, "The fit in hand" for an Exponential, any censoring and late entry. The log-likelihood is concave in the rates `(u, v)` (Theorem 4) over `u, v ≥ 0`; the model has `u > 0`, `k = v / u`. The code takes tangent planes near the fit, or, for a fit at `k = 0`, at places with
`v = 0` whose slope in `v` is not above 0, and a ceiling of the edge `u = 0`.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalencePlanes

open Surpyval.EquivalenceExponential Surpyval.EquivalenceClimb

variable {ι : Type*} [Fintype ι] {n : ι → ℝ} {d : ι → Known} {e : ι → ℝ × ℝ}

/-- A tangent plane of the log-likelihood is a ceiling of it. `(a, w)` are the slopes in `u` and in `v`. -/
lemma plane_above (hn : ∀ i, 0 < n i) {x : ℝ × ℝ} (hx : x ∈ Dom d) {a w : ℝ} (hs : HasFDerivAt (ell n d e) (a • ContinuousLinearMap.fst ℝ ℝ ℝ + w • ContinuousLinearMap.snd ℝ ℝ ℝ) x) {y : ℝ × ℝ} (hy : y ∈ Dom d) :
    ell n d e y ≤ ell n d e x + a * (y.1 - x.1) + w * (y.2 - x.2) := by
  have conc := (two_clocks_exponential hn d e).1
  have h1 : HasDerivAt (fun t : ℝ => x + t • (y - x)) (y - x) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
  have h2 : HasFDerivAt (ell n d e) (a • ContinuousLinearMap.fst ℝ ℝ ℝ + w • ContinuousLinearMap.snd ℝ ℝ ℝ) (x + (0 : ℝ) • (y - x)) := by simpa using hs
  have h3 : HasDerivAt (fun t : ℝ => ell n d e (x + t • (y - x))) (a * (y.1 - x.1) + w * (y.2 - x.2)) 0 := by
    simpa [Function.comp_def] using h2.comp_hasDerivAt (0 : ℝ) h1
  have h4 := Surpyval.GeneralBest.le_tangent conc hx hy h3
  linarith

/-- The ceiling of the planes, and the best answer that they prove. Take places `x j` with their slopes `(a j, w j)`, and weights `c j` whose mix of the slopes is 0 in `u` and not above 0 in `v` (at a fit with `k > 0` it is 0 in both; at one with `k = 0` every `w j ≤ 0`). Then no parameters are above
the mix of the planes at `(0, 0)`. If besides along every way out of the quarter `u, v ≥ 0` some plane falls, and everything on the edge `u = 0` is below a value `F` that is reached in the model, there is a best answer. -/
theorem two_clocks_planes {κ : Type*} [Fintype κ] [Nonempty κ] (hn : ∀ i, 0 < n i) {x : κ → ℝ × ℝ} (hx : ∀ j, x j ∈ Dom d) {a w c : κ → ℝ}
    (hs : ∀ j, HasFDerivAt (ell n d e) (a j • ContinuousLinearMap.fst ℝ ℝ ℝ + w j • ContinuousLinearMap.snd ℝ ℝ ℝ) (x j)) :
    ((∀ j, 0 ≤ c j) → ∑ j, c j = 1 → ∑ j, c j * a j = 0 → ∑ j, c j * w j ≤ 0 → ∀ y ∈ Dom d, ell n d e y ≤ ∑ j, c j * (ell n d e (x j) - a j * (x j).1 - w j * (x j).2)) ∧
      ((∀ y : ℝ × ℝ, 0 ≤ y.1 → 0 ≤ y.2 → y ≠ 0 → ∃ j, a j * y.1 + w j * y.2 < 0) → ∀ x0 ∈ Dom d, 0 < x0.1 → (∀ y ∈ Dom d, y.1 = 0 → ell n d e y < ell n d e x0) →
        ∃ b ∈ Dom d, 0 < b.1 ∧ ∀ y ∈ Dom d, ell n d e y ≤ ell n d e b) := by
  classical
  have planes := fun j y (hy : y ∈ Dom d) => plane_above hn (hx j) (hs j) hy
  constructor
  · intro hc hc1 ha hw y hy
    have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => mul_le_mul_of_nonneg_left (planes j y hy) (hc j)
    rw [← Finset.sum_mul, hc1, one_mul] at h1
    have e1 : ∑ j, c j * (ell n d e (x j) + a j * (y.1 - (x j).1) + w j * (y.2 - (x j).2)) =
        ∑ j, c j * (ell n d e (x j) - a j * (x j).1 - w j * (x j).2) + (∑ j, c j * a j) * y.1 + (∑ j, c j * w j) * y.2 := by
      rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun j _ => by ring
    rw [e1, ha, zero_mul, add_zero] at h1
    have := mul_nonpos_of_nonpos_of_nonneg hw hy.2.1; linarith
  · intro hout x0 hx0 hx01 hedge
    set F := ell n d e x0 with hF
    -- the lowest plane falls by `δ` for each unit of the way
    set K : Set Plane := {y | 0 ≤ y 0} ∩ {y | 0 ≤ y 1} ∩ Metric.sphere 0 1 with hK
    have c0 : Continuous fun y : Plane => y 0 := by fun_prop
    have c1 : Continuous fun y : Plane => y 1 := by fun_prop
    have hKc : IsCompact K := (isCompact_sphere (0 : Plane) 1).inter_left ((isClosed_le continuous_const c0).inter (isClosed_le continuous_const c1))
    set low : Plane → ℝ := fun y => Finset.univ.inf' Finset.univ_nonempty fun j => a j * y 0 + w j * y 1 with hlow
    have clow : Continuous low := Continuous.finset_inf'_apply _ fun j _ => (continuous_const.mul c0).add (continuous_const.mul c1)
    obtain ⟨del, hdel, hfall⟩ : ∃ del > 0, ∀ y ∈ K, low y ≤ -del := by
      rcases K.eq_empty_or_nonempty with h | h
      · exact ⟨1, one_pos, fun y hy => by rw [h] at hy; exact hy.elim⟩
      · obtain ⟨y, hy, hm⟩ := hKc.exists_isMaxOn h clow.continuousOn
        have hy0 : (pair y) ≠ 0 := fun h0 => by
          have h1 : y = 0 := by ext i; fin_cases i; exacts [congrArg Prod.fst h0, congrArg Prod.snd h0]
          have h2 := hy.2; rw [h1] at h2; simp at h2
        obtain ⟨j, hj⟩ := hout (pair y) hy.1.1 hy.1.2 hy0
        have : low y < 0 := (Finset.inf'_le _ (Finset.mem_univ j)).trans_lt hj
        exact ⟨-low y, by linarith, fun z hz => by rw [neg_neg]; exact hm hz⟩
    set M := Finset.univ.sup' Finset.univ_nonempty fun j => ell n d e (x j) - a j * (x j).1 - w j * (x j).2 with hM
    have bound : ∀ y : Plane, pair y ∈ Dom d → F ≤ ell n d e (pair y) → y ∈ Metric.closedBall (0 : Plane) (max 0 ((M - F) / del)) := fun y hy h => by
      rw [mem_closedBall_zero_iff]
      rcases eq_or_ne y 0 with h0 | h0
      · rw [h0, norm_zero]; exact le_max_left _ _
      · refine le_trans ?_ (le_max_right _ _)
        have hny : 0 < ‖y‖ := norm_pos_iff.2 h0
        have hin : ‖y‖⁻¹ • y ∈ K := by
          refine ⟨⟨?_, ?_⟩, ?_⟩
          · simpa using mul_nonneg (inv_pos.2 hny).le (show 0 ≤ y 0 from hy.1)
          · simpa using mul_nonneg (inv_pos.2 hny).le (show 0 ≤ y 1 from hy.2.1)
          · rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hny.ne']
        have h1 := hfall _ hin
        obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty fun j => a j * (‖y‖⁻¹ • y) 0 + w j * (‖y‖⁻¹ • y) 1
        have h2 : a j * (‖y‖⁻¹ • y) 0 + w j * (‖y‖⁻¹ • y) 1 ≤ -del := by rw [← hj]; exact h1
        have h3 : a j * (‖y‖⁻¹ • y) 0 + w j * (‖y‖⁻¹ • y) 1 = ‖y‖⁻¹ * (a j * y 0 + w j * y 1) := by simp; ring
        rw [h3, inv_mul_le_iff₀ hny] at h2
        have h4 := planes j (pair y) hy
        have h5 : ell n d e (x j) - a j * (x j).1 - w j * (x j).2 ≤ M := Finset.le_sup' (fun j => ell n d e (x j) - a j * (x j).1 - w j * (x j).2) (Finset.mem_univ j)
        have h6 : ell n d e (pair y) ≤ ell n d e (x j) + a j * (y 0 - (x j).1) + w j * (y 1 - (x j).2) := h4
        rw [le_div_iff₀ hdel]; linarith
    set R := max 0 ((M - F) / del)
    obtain ⟨delta, d0, hd⟩ := keeps (e := e) hn 0 R F
    set B : Set Plane := ({y | 0 ≤ y 0} ∩ {y | 0 ≤ y 1} ∩ ⋂ (i) (r) (_ : (d i).logOf = some r), {y | delta i ≤ haz (pair y) r}) ∩ Metric.closedBall 0 R with hB
    have hBc : IsCompact B := (isCompact_closedBall (0 : Plane) R).inter_left (((isClosed_le continuous_const c0).inter (isClosed_le continuous_const c1)).inter
      (isClosed_iInter fun i => isClosed_iInter fun r => isClosed_iInter fun _ => isClosed_le continuous_const (smooth_haz r).continuous))
    have hBpos : ∀ y ∈ B, pair y ∈ Dom d := fun y hy => ⟨hy.1.1.1, hy.1.1.2, fun i r hi => by
      have := hy.1.2; simp only [mem_iInter] at this; exact (d0 i).trans_le (this i r hi)⟩
    have hcont : ContinuousOn (fun y : Plane => ell n d e (pair y)) B := fun y hy => (smooth_clocks (hBpos y hy).2.2).continuousAt.continuousWithinAt
    have inB : ∀ y : Plane, pair y ∈ Dom d → F ≤ ell n d e (pair y) → y ∈ B := fun y hy h =>
      ⟨⟨⟨hy.1, hy.2.1⟩, by simp only [mem_iInter]; exact fun i r hi => hd y (bound y hy h) hy h i r hi⟩, bound y hy h⟩
    have onto : ∀ y : ℝ × ℝ, ∃ z : Plane, pair z = y := fun y => ⟨!₂[y.1, y.2], by simp [pair]⟩
    obtain ⟨z0, hz0⟩ := onto x0
    have hz0B : z0 ∈ B := inB z0 (by rw [hz0]; exact hx0) (by rw [hz0])
    obtain ⟨z, hz, hm⟩ := hBc.exists_isMaxOn ⟨z0, hz0B⟩ hcont
    have top : ∀ y ∈ B, ell n d e (pair y) ≤ ell n d e (pair z) := fun y hy => isMaxOn_iff.1 hm y hy
    have hF2 : F ≤ ell n d e (pair z) := by have := top z0 hz0B; rwa [hz0] at this
    refine ⟨pair z, hBpos z hz, ?_, fun y hy => ?_⟩
    · refine lt_of_le_of_ne (hBpos z hz).1 fun h => ?_
      exact absurd (hedge _ (hBpos z hz) h.symm) (not_lt.2 hF2)
    · obtain ⟨y', rfl⟩ := onto y
      by_cases h : F ≤ ell n d e (pair y')
      · exact top y' (inB y' hy h)
      · exact (not_le.1 h).le.trans hF2

end Surpyval.EquivalencePlanes

#print axioms Surpyval.EquivalencePlanes.two_clocks_planes
