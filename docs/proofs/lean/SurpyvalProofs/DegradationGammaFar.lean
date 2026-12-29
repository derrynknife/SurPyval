import SurpyvalProofs.DegradationGammaFloor

/-!
# The gamma process with stress: far away

Theorem 5 of `degradation_joint.rst` whole, and Theorem 6: from the boundary of a simplex about the fit a floor of the cost
everywhere outside it.
-/

open Filter Topology Set Matrix Real

namespace Surpyval.DegradationGammaFar

open Surpyval.DegradationWiener Surpyval.DegradationGamma Surpyval.DegradationGammaCover Surpyval.DegradationGammaFloor
open Surpyval.DegradationWienerExists Surpyval.DegradationGammaShape Surpyval.DegradationCovers

variable {ι : Type*} [Fintype ι] {q : ℕ} {y t : ι → ℝ} {z : ι → Fin q → ℝ}

/-- **Theorem 5** of degradation_joint.rst, whole. Over the simplex with the corners `v i` and the centre `c`, with
`l e = D c + D'(c) e - wid ^ 2 * rad ^ 2 / 8 * max 0 (om - 1)` above 0 at each corner, the cost with the best rate is at every
`k` at least the least over the corners of `a + b (1 - log b + kappa) + h (v i - c) + b log (l (v i - c))`. -/
theorem gamma_cover_whole [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) {κ' : Type*} {v : κ' → Fin q → ℝ}
    {c : Fin q → ℝ} {κ rad wid om : ℝ} (hrad : 0 ≤ rad) (hwid : 0 ≤ wid)
    (h1 : ∀ i, (v i - c) ⬝ᵥ (v i - c) ≤ rad ^ 2) (h2 : ∀ i j, (z i - z j) ⬝ᵥ (z i - z j) ≤ wid ^ 2)
    (h3 : ∀ i j, ratio y t z c i - ratio y t z c j + rad * wid ≤ om)
    {D' : (Fin q → ℝ) →L[ℝ] ℝ} (hD : HasFDerivAt (gammaD y t z) D' c)
    {R' : ℝ × (Fin q → ℝ) →L[ℝ] ℝ} (hR : HasFDerivAt (gammaR t z) R' (κ, c)) :
    let l : (Fin q → ℝ) → ℝ := fun e => gammaD y t z c + D' e - wid ^ 2 * rad ^ 2 / 8 * max 0 (om - 1)
    let b := -R' (1, 0)
    (∀ i, 0 < l (v i - c)) → ∀ (k : ℝ) (g : Fin q → ℝ), g ∈ convexHull ℝ (range v) →
      ∃ i, gammaR t z (κ, c) + b * (1 - log b + κ) + R' (0, v i - c) + b * log (l (v i - c)) ≤ coverCost y t z k g := by
  intro l b hpos k g hg
  have e : ∀ x, l x = (gammaD y t z c - wid ^ 2 * rad ^ 2 / 8 * max 0 (om - 1)) + D' x := fun x => by simp only [l]; ring
  have := gamma_cover_simplex (y := y) ht hR (l₀ := gammaD y t z c - wid ^ 2 * rad ^ 2 / 8 * max 0 (om - 1)) (l₁ := D')
    (fun g hg => by
      have := gamma_entropy_floor ht hy hrad hwid h1 h2 h3 hD hg
      linarith) (fun i => by rw [← e]; exact hpos i) k g hg
  simpa only [← e] using this

open Classical in
/-- The sum of the shares `w` over the increments at the stress `s`. -/
noncomputable def atStress (z : ι → Fin q → ℝ) (w : ι → ℝ) (s : Fin q → ℝ) : ℝ := ∑ i with z i = s, w i

/-- The relative entropy of the two shares `c`, `1 - c` from `Q`, `1 - Q`. -/
noncomputable def two (c Q : ℝ) : ℝ := c * log (c / Q) + (1 - c) * log ((1 - c) / (1 - Q))

/-- The least over `kappa` of `exp kappa * e + sum rho (log k j)`. -/
noncomputable def lowCost (t : ι → ℝ) (z : ι → Fin q → ℝ) (e : ℝ) (g : Fin q → ℝ) : ℝ :=
  ⨅ κ : ℝ, (exp κ * e + gammaR t z (κ, g))

omit [Fintype ι] in
/-- To put shares together does not raise a relative entropy. -/
lemma merged_le {F : Finset ι} {p r : ι → ℝ} (hp : ∀ j ∈ F, 0 < p j) (hr : ∀ j ∈ F, 0 < r j) :
    (∑ j ∈ F, p j) * log ((∑ j ∈ F, p j) / ∑ j ∈ F, r j) ≤ ∑ j ∈ F, p j * log (p j / r j) := by
  rcases F.eq_empty_or_nonempty with rfl | hF
  · simp
  have hP : 0 < ∑ j ∈ F, p j := Finset.sum_pos hp hF
  have hR : 0 < ∑ j ∈ F, r j := Finset.sum_pos hr hF
  set P := ∑ j ∈ F, p j with hPd
  set R := ∑ j ∈ F, r j with hRd
  have h1 : ∀ j ∈ F, p j * log (P / R) + (p j - r j * (P / R)) ≤ p j * log (p j / r j) := by
    intro j hj
    have h2 := log_le_sub_one_of_pos (show 0 < r j * (P / R) / p j from div_pos (mul_pos (hr j hj) (div_pos hP hR)) (hp j hj))
    rw [log_div (mul_pos (hr j hj) (div_pos hP hR)).ne' (hp j hj).ne', log_mul (hr j hj).ne' (div_pos hP hR).ne'] at h2
    rw [log_div (hp j hj).ne' (hr j hj).ne']
    have h3 := mul_le_mul_of_nonneg_left h2 (hp j hj).le
    have h4 : p j * (r j * (P / R) / p j - 1) = r j * (P / R) - p j := by have := (hp j hj).ne'; field_simp
    rw [h4] at h3
    linarith
  have h5 := Finset.sum_le_sum h1
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul, ← hPd, ← hRd] at h5
  have : R * (P / R) = P := by field_simp
  linarith

/-- The entropy of two shares falls in the first up to `Q`. -/
lemma two_falls {P c Q : ℝ} (hP : 0 < P) (hPc : P ≤ c) (hc : c < Q) (hQ : Q < 1) : two c Q ≤ two P Q := by
  have hc0 : 0 < c := hP.trans_le hPc
  have h1 := log_le_sub_one_of_pos (div_pos hc0 hP)
  have h2 := log_le_sub_one_of_pos (show 0 < (1 - c) / (1 - P) from div_pos (by linarith) (by linarith))
  have a1 := mul_le_mul_of_nonneg_left h1 hP.le
  have a2 := mul_le_mul_of_nonneg_left h2 (show 0 ≤ 1 - P by linarith)
  have e1 : P * (c / P - 1) = c - P := by field_simp
  have e2 : (1 - P) * ((1 - c) / (1 - P) - 1) = P - c := by have : 1 - P ≠ 0 := by linarith
                                                            field_simp; ring
  rw [e1, log_div hc0.ne' hP.ne'] at a1
  rw [e2, log_div (by linarith) (by linarith)] at a2
  have b1 : log c ≤ log Q := log_le_log hc0 hc.le
  have b2 : log (1 - Q) ≤ log (1 - c) := log_le_log (by linarith) (by linarith)
  unfold two
  rw [log_div hc0.ne' (hc0.trans hc).ne', log_div (by linarith) (by linarith), log_div hP.ne' (hc0.trans hc).ne',
    log_div (by linarith) (by linarith)]
  nlinarith [mul_nonneg (sub_nonneg.2 hPc) (sub_nonneg.2 b1), mul_nonneg (sub_nonneg.2 hPc) (sub_nonneg.2 b2)]

variable [Nonempty ι]

/-- Where a group has a smaller share than `c`, the relative entropy is at least that of `c`. -/
lemma entropy_of_group (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) {s : Fin q → ℝ} {j : ι} (hj : z j = s) {c : ℝ}
    {g : Fin q → ℝ} (h1 : atStress z (share t z g) s < c) (h2 : c < atStress z (fun j => y j / total y) s) :
    two c (atStress z (fun j => y j / total y) s) ≤ gammaD y t z g := by
  classical
  have hY : 0 < total y := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  have hp := share_pos (z := z) ht g
  have hr : ∀ j, 0 < y j / total y := fun j => div_pos (hy j) hY
  have s1 := Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => z i = s) (share t z g)
  have s2 := Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => z i = s) (fun j => y j / total y)
  rw [share_sum ht] at s1
  have hq1 : ∑ j, y j / total y = 1 := by rw [← Finset.sum_div]; exact div_self hY.ne'
  rw [hq1] at s2
  have eP : atStress z (share t z g) s = ∑ i with z i = s, share t z g i := by unfold atStress; congr!
  have eQ : atStress z (fun j => y j / total y) s = ∑ i with z i = s, y i / total y := by unfold atStress; congr!
  rw [← eP] at s1
  rw [← eQ] at s2
  set PP := atStress z (share t z g) s with hPP
  set QQ := atStress z (fun j => y j / total y) s with hQQ
  have hmem : (Finset.univ.filter fun i => z i = s).Nonempty := ⟨j, by simp [hj]⟩
  have hP0 : 0 < PP := by rw [eP]; exact Finset.sum_pos (fun i _ => hp i) hmem
  have hQ1 : QQ ≤ 1 := by
    have : 0 ≤ ∑ i with ¬z i = s, y i / total y := Finset.sum_nonneg fun i _ => (hr i).le
    linarith
  -- the rest is not empty, as `P < 1`
  have hrest : (Finset.univ.filter fun i => ¬z i = s).Nonempty := by
    by_contra hcon
    rw [Finset.not_nonempty_iff_eq_empty] at hcon
    rw [hcon, Finset.sum_empty] at s1
    linarith
  have hQ : QQ < 1 := by
    have : 0 < ∑ i with ¬z i = s, y i / total y := Finset.sum_pos (fun i _ => hr i) hrest
    linarith
  refine (two_falls hP0 h1.le h2 hQ).trans ?_
  have m1 := merged_le (F := Finset.univ.filter fun i => z i = s) (fun i _ => hp i) (fun i _ => hr i)
  have m2 := merged_le (F := Finset.univ.filter fun i => ¬z i = s) (fun i _ => hp i) (fun i _ => hr i)
  rw [← eP, ← eQ] at m1
  rw [show ∑ i with ¬z i = s, share t z g i = 1 - PP by linarith,
    show ∑ i with ¬z i = s, y i / total y = 1 - QQ by linarith] at m2
  have s3 := Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => z i = s)
    (fun j => share t z g j * log (share t z g j / (y j / total y)))
  have : gammaD y t z g = ∑ j, share t z g j * log (share t z g j / (y j / total y)) := rfl
  rw [this, ← s3]
  exact add_le_add m1 m2

/-- The share of a group is `exp` of a concave function. -/
lemma group_convex (ht : ∀ j, 0 < t j) (c : (Fin q → ℝ) → ℝ) (hc : ∀ j, 0 < c (z j)) :
    Convex ℝ {g : Fin q → ℝ | ∀ j, c (z j) ≤ atStress z (share t z g) (z j)} := by
  classical
  have form : ∀ g j, atStress z (share t z g) (z j) = (∑ i with z i = z j, t i) * exp (g ⬝ᵥ z j) / allTime t z g := by
    intro g j
    unfold atStress share onClock
    rw [Finset.sum_mul, Finset.sum_div]
    refine Finset.sum_congr (by congr!) fun i hi => ?_
    rw [(Finset.mem_filter.1 hi).2]
  have htau : ∀ j, 0 < ∑ i with z i = z j, t i := fun j => Finset.sum_pos (fun i _ => ht i) ⟨j, by simp⟩
  have iff : ∀ g j, c (z j) ≤ atStress z (share t z g) (z j)
      ↔ log (allTime t z g) ≤ log (∑ i with z i = z j, t i) + g ⬝ᵥ z j - log (c (z j)) := by
    intro g j
    have hT := allTime_pos (s := z) ht g
    rw [form, ← log_le_log_iff (hc j) (div_pos (mul_pos (htau j) (exp_pos _)) hT),
      log_div (mul_pos (htau j) (exp_pos _)).ne' hT.ne', log_mul (htau j).ne' (exp_pos _).ne', log_exp]
    constructor <;> intro h <;> linarith
  intro x hx w hw α β hα hβ hαβ j
  have hx := (iff x j).1 (hx j)
  have hw := (iff w j).1 (hw j)
  rw [iff]
  have h1 := (log_allTime_convex (z := z) ht).2 (mem_univ x) (mem_univ w) hα hβ hαβ
  simp only [smul_eq_mul] at h1
  refine h1.trans ?_
  have h2 := mul_le_mul_of_nonneg_left hx hα
  have h3 := mul_le_mul_of_nonneg_left hw hβ
  have e : (α • x + β • w) ⬝ᵥ z j = α * (x ⬝ᵥ z j) + β * (w ⬝ᵥ z j) := by
    simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]
  rw [e]
  have hβ' : β = 1 - α := by linarith
  subst hβ'
  linarith

lemma lowCost_bdd (ht : ∀ j, 0 < t j) {e : ℝ} (he : 0 < e) (g : Fin q → ℝ) :
    BddBelow (range fun κ : ℝ => exp κ * e + gammaR t z (κ, g)) := by
  let b : ℝ := Fintype.card ι / 2
  have hb : 0 < b := by have : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
                        positivity
  refine ⟨b + b * log (e / b) - (∑ j, log (share t z g j)) / 2, ?_⟩
  rintro _ ⟨κ, rfl⟩
  have h1 : -(b * κ) - (∑ j, log (share t z g j)) / 2 ≤ gammaR t z (κ, g) := by
    have : ∑ j, -(κ + log (share t z g j)) / 2 = -(b * κ) - (∑ j, log (share t z g j)) / 2 := by
      rw [← Finset.sum_div, Finset.sum_neg_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
        nsmul_eq_mul]
      simp only [b]; ring
    rw [← this]
    exact Finset.sum_le_sum fun j _ => rho_ge_half _
  have h2 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (show 0 < exp κ * (e / b) by positivity)) hb.le
  rw [log_mul (exp_pos _).ne' (by positivity), log_exp] at h2
  have h3 : b * (exp κ * (e / b) - 1) = exp κ * e - b := by field_simp
  rw [h3] at h2
  show _ ≤ exp κ * e + gammaR t z (κ, g)
  linarith

/-- The least over one variable of a function that is convex in all is convex. -/
lemma lowCost_convex (ht : ∀ j, 0 < t j) {e : ℝ} (he : 0 < e) : ConvexOn ℝ univ (lowCost t z e) := by
  refine ⟨convex_univ, fun x _ w _ α β hα hβ hαβ => ?_⟩
  refine le_of_forall_pos_le_add fun ε hε => ?_
  obtain ⟨k₁, h1⟩ := exists_lt_of_ciInf_lt (show lowCost t z e x < lowCost t z e x + ε by linarith)
  obtain ⟨k₂, h2⟩ := exists_lt_of_ciInf_lt (show lowCost t z e w < lowCost t z e w + ε by linarith)
  have h3 : lowCost t z e (α • x + β • w) ≤ exp (α * k₁ + β * k₂) * e + gammaR t z (α * k₁ + β * k₂, α • x + β • w) :=
    ciInf_le (lowCost_bdd ht he _) (α * k₁ + β * k₂)
  have h4 := (gammaR_convex (z := z) ht).2 (mem_univ (k₁, x)) (mem_univ (k₂, w)) hα hβ hαβ
  have h5 := convexOn_exp.2 (mem_univ k₁) (mem_univ k₂) hα hβ hαβ
  have e1 : α • (k₁, x) + β • (k₂, w) = (α * k₁ + β * k₂, α • x + β • w) := by ext <;> simp
  rw [e1] at h4
  simp only [smul_eq_mul] at h4 h5 ⊢
  have h6 := mul_le_mul_of_nonneg_right h5 he.le
  have h7 := mul_le_mul_of_nonneg_left h1.le hα
  have h8 := mul_le_mul_of_nonneg_left h2.le hβ
  have h9 : α * ε + β * ε = ε := by rw [← add_mul, hαβ, one_mul]
  nlinarith

/-- **Theorem 6** of degradation_joint.rst. `P g s` and `Q s` are the sums of the shares over the increments at the stress `s`;
`0 < c s < Q s` at each stress, and `e > 0` is at most each entropy of the two shares `c s` and `1 - c s`. Let a set `K` (the page's simplex)
hold a point `g₀` with every `P ≥ c`, and let on its whole boundary some `P < c` and the least cost `lowCost` be at least
`L` and that at `g₀`. Then the cost with the best rate is at least `L` outside `K`. -/
theorem gamma_cover_outside (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) {c : (Fin q → ℝ) → ℝ} {e L : ℝ}
    (hc : ∀ j, 0 < c (z j) ∧ c (z j) < atStress z (fun j => y j / total y) (z j)) (he : 0 < e)
    (hec : ∀ j, e ≤ two (c (z j)) (atStress z (fun j => y j / total y) (z j))) {K : Set (Fin q → ℝ)} {g₀ : Fin q → ℝ}
    (h0 : g₀ ∈ K) (hg₀ : ∀ j, c (z j) ≤ atStress z (share t z g₀) (z j))
    (hb : ∀ w ∈ frontier K, (∃ j, atStress z (share t z w) (z j) < c (z j)) ∧
      max L (lowCost t z e g₀) ≤ lowCost t z e w) {g : Fin q → ℝ} (hg : g ∉ K) (k : ℝ) : L ≤ coverCost y t z k g := by
  obtain ⟨w, hw, θ, hθ, hwe⟩ := meets_boundary h0 hg
  obtain ⟨⟨j, hj⟩, hw2⟩ := hb w hw
  have hθ0 : 0 < θ := by
    refine lt_of_le_of_ne hθ.1 fun h => ?_
    rw [← h] at hwe
    simp only [sub_zero, one_smul, zero_smul, add_zero] at hwe
    rw [hwe] at hj
    exact absurd (hg₀ j) (not_le.2 hj)
  -- outside, too, some group has a smaller share
  have hout : ∃ i, atStress z (share t z g) (z i) < c (z i) := by
    by_contra hcon
    push Not at hcon
    have := (group_convex (z := z) ht c fun j => (hc j).1) hg₀ hcon (sub_nonneg.2 hθ.2) hθ.1 (by ring)
    rw [← hwe] at this
    exact absurd (this j) (not_le.2 hj)
  obtain ⟨i, hi⟩ := hout
  have h1 : e ≤ gammaD y t z g := (hec i).trans (entropy_of_group ht hy rfl hi (hc i).2)
  have h2 : lowCost t z e g ≤ exp k * e + gammaR t z (k, g) := ciInf_le (lowCost_bdd ht he g) k
  have h3 := no_lower_beyond (lowCost_convex (z := z) ht he) hθ hθ0 hwe ((le_max_right _ _).trans hw2)
  have h4 := mul_le_mul_of_nonneg_left h1 (exp_pos k).le
  unfold coverCost
  linarith [(le_max_left _ _).trans hw2]

end Surpyval.DegradationGammaFar

#print axioms Surpyval.DegradationGammaFar.gamma_cover_whole
#print axioms Surpyval.DegradationGammaFar.gamma_cover_outside
