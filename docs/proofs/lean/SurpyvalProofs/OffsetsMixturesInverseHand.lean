import SurpyvalProofs.OffsetsMixturesInverse

/-!
# An InverseGaussian with an offset: the fit in hand

Theorem 4 of `docs/proofs/offsets_mixtures.rst`: the slope `K` of the best log-likelihood `P` in `s`, its sign next to the first
failure, and what a cell with a sign of `K'` says. That cells cover the range on given data is a computation of the package.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesInverseHand

open OffsetsMixturesInverse

variable {ι : Type*} [Fintype ι] {x n : ι → ℝ} {x₁ : ℝ}

/-- `C'` of the page. -/
noncomputable def pC1 (n d : ι → ℝ) (s : ℝ) : ℝ := E n fun i => -(d i ^ 3 / (1 + s * d i) ^ 2)

/-- `C''` of the page. -/
noncomputable def pC2 (n d : ι → ℝ) (s : ℝ) : ℝ := E n fun i => 2 * (d i ^ 4 / (1 + s * d i) ^ 3)

/-- `K` of the page, the slope of `P`. -/
noncomputable def pK (n d : ι → ℝ) (s : ℝ) : ℝ := 3 / 2 * s * pC n d s - pC1 n d s / (2 * pC n d s)

lemma E_slope {g g' : ι → ℝ → ℝ} {s : ℝ} (h : ∀ i, HasDerivAt (g i) (g' i s) s) :
    HasDerivAt (fun s => E n fun i => g i s) (E n fun i => g' i s) s := by
  unfold E
  exact (HasDerivAt.fun_sum fun i _ => (h i).const_mul (n i)).div_const _

lemma C_slope (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) :
    HasDerivAt (pC n (d x n x₁)) (pC1 n (d x n x₁) s) s ∧ HasDerivAt (pC1 n (d x n x₁)) (pC2 n (d x n x₁) s) s := by
  have hl (i : ι) : HasDerivAt (fun s => 1 + s * d x n x₁ i) (d x n x₁ i) s := by
    simpa using ((hasDerivAt_id s).mul_const (d x n x₁ i)).const_add 1
  constructor
  · refine E_slope (g' := fun i s => -(d x n x₁ i ^ 3 / (1 + s * d x n x₁ i) ^ 2)) fun i => ?_
    have h0 := (one_add_pos h hs i).ne'
    exact ((hasDerivAt_const s (d x n x₁ i ^ 2)).div (hl i) h0).congr_deriv (by ring)
  · refine E_slope (g' := fun i s => 2 * (d x n x₁ i ^ 4 / (1 + s * d x n x₁ i) ^ 3)) fun i => ?_
    have h0 := (one_add_pos h hs i).ne'
    exact (((hasDerivAt_const s (d x n x₁ i ^ 3)).div ((hl i).pow 2) (pow_ne_zero 2 h0)).neg).congr_deriv (by
      simp only [Pi.pow_apply]; push_cast; field_simp; ring)

/-- `D' = s C`. -/
lemma D_slope (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) : HasDerivAt (pD n (d x n x₁)) (s * pC n (d x n x₁) s) s := by
  have hl (i : ι) : HasDerivAt (fun s => 1 + s * d x n x₁ i) (d x n x₁ i) s := by
    simpa using ((hasDerivAt_id s).mul_const (d x n x₁ i)).const_add 1
  have h1 : HasDerivAt (fun s => E n fun i => log (1 + s * d x n x₁ i)) (E n fun i => d x n x₁ i / (1 + s * d x n x₁ i)) s :=
    E_slope (g := fun i s => log (1 + s * d x n x₁ i)) (g' := fun i s => d x n x₁ i / (1 + s * d x n x₁ i))
      fun i => (hl i).log (one_add_pos h hs i).ne'
  have e : (E n fun i => d x n x₁ i / (1 + s * d x n x₁ i)) = -(s * pC n (d x n x₁) s) := by
    have : (fun i => d x n x₁ i / (1 + s * d x n x₁ i)) = fun i => d x n x₁ i + -s * (d x n x₁ i ^ 2 / (1 + s * d x n x₁ i)) := by
      funext i; have := (one_add_pos h hs i).ne'
      generalize d x n x₁ i = a at this ⊢
      rw [eq_comm, eq_div_iff this, add_mul, mul_assoc, div_mul_cancel₀ _ this]; ring
    rw [this, E_add, E_mul, d_mean h, pC]; ring
  rw [e] at h1
  exact h1.neg.congr_deriv (neg_neg _)

/-- **Theorem 4**, before it: the slope of `P` is `K`. -/
theorem inverse_offset_slope (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) :
    HasDerivAt (pP n (d x n x₁)) (pK n (d x n x₁) s) s := by
  have hC := pC_pos h hs
  refine (((D_slope h hs).const_mul (3 / 2)).sub (((C_slope h hs).1.log hC.ne').const_mul (1 / 2))).congr_deriv ?_
  unfold pK; field_simp

/-- After Theorem 4: `K' = 3/2 C + 3/2 s C' - C'' / (2 C) + (C' / C)² / 2`, from which the cells take their bounds. -/
theorem inverse_offset_second_slope (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) :
    HasDerivAt (pK n (d x n x₁)) (3 / 2 * pC n (d x n x₁) s + 3 / 2 * s * pC1 n (d x n x₁) s -
      pC2 n (d x n x₁) s / (2 * pC n (d x n x₁) s) + (pC1 n (d x n x₁) s / pC n (d x n x₁) s) ^ 2 / 2) s := by
  have hC := (pC_pos h hs).ne'
  obtain ⟨h1, h2⟩ := C_slope h hs
  have h3 := ((((hasDerivAt_id s).const_mul (3 / 2)).mul h1)).sub (h2.div (h1.const_mul 2) (mul_ne_zero two_ne_zero hC))
  refine h3.congr_deriv ?_
  simp only [id]; field_simp; ring

open Classical in
/-- `c'` of Theorem 4: the slope of `c = E[d² / (1 + s d); d > -1]`. -/
noncomputable def restC1 (x n : ι → ℝ) (x₁ s : ℝ) : ℝ :=
  E n fun i => if x i = x₁ then 0 else -(d x n x₁ i ^ 3 / (1 + s * d x n x₁ i) ^ 2)

/-- It is the slope of `c`, also at `s = 1`. -/
lemma restC_slope (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) : HasDerivAt (restC x n x₁) (restC1 x n x₁ s) s := by
  classical
  have key (i : ι) : HasDerivAt (fun s : ℝ => if x i = x₁ then 0 else d x n x₁ i ^ 2 / (1 + s * d x n x₁ i))
      (if x i = x₁ then 0 else -(d x n x₁ i ^ 3 / (1 + s * d x n x₁ i) ^ 2)) s := by
    by_cases hi : x i = x₁
    · simp only [hi, ite_true]; exact hasDerivAt_const s 0
    · simp only [hi, ite_false]
      have h0 := (later_pos h hi hs).ne'
      have hl : HasDerivAt (fun s => 1 + s * d x n x₁ i) (d x n x₁ i) s := by
        simpa using ((hasDerivAt_id s).mul_const (d x n x₁ i)).const_add 1
      exact ((hasDerivAt_const s (d x n x₁ i ^ 2)).div hl h0).congr_deriv (by ring)
  exact E_slope (g := fun i s => if x i = x₁ then 0 else d x n x₁ i ^ 2 / (1 + s * d x n x₁ i))
    (g' := fun i s => if x i = x₁ then 0 else -(d x n x₁ i ^ 3 / (1 + s * d x n x₁ i) ^ 2)) key

lemma C1_split (h : Ages x n x₁) (s : ℝ) : pC1 n (d x n x₁) s = share x n x₁ / (1 - s) ^ 2 + restC1 x n x₁ s := by
  classical
  have : (fun i => -(d x n x₁ i ^ 3 / (1 + s * d x n x₁ i) ^ 2)) =
      fun i => 1 / (1 - s) ^ 2 * (if x i = x₁ then 1 else 0) +
        if x i = x₁ then 0 else -(d x n x₁ i ^ 3 / (1 + s * d x n x₁ i) ^ 2) := by
    funext i
    split_ifs with hi
    · rw [(d_ge h i).2.mpr hi]; ring_nf
    · ring
  rw [pC1, this, E_add, E_mul, restC1, share]; ring

/-- **Theorem 4 (a)** of offsets_mixtures.rst: with bounds on `c` and `c'` for `s` from `1 - e` to 1 the condition of the page
says that `P` falls all the way to the first failure. -/
theorem inverse_offset_falls_at_end (h : Ages x n x₁) {e cTop cLow : ℝ} (he : 0 < e) (he1 : e ≤ 1)
    (hc : ∀ s ∈ Icc (1 - e) 1, restC x n x₁ s ≤ cTop) (hc' : ∀ s ∈ Icc (1 - e) 1, cLow ≤ restC1 x n x₁ s)
    (hg : 0 < share x n x₁ + min (e ^ 2 * cLow) 0)
    (hcond : 3 / 2 * (share x n x₁ + e * cTop) - (share x n x₁ + min (e ^ 2 * cLow) 0) / (2 * (share x n x₁ + e * cTop)) < 0) :
    ∀ s ∈ Ico (1 - e) 1, pK n (d x n x₁) s < 0 := by
  intro s hs
  have hs01 : s ∈ Ico (0 : ℝ) 1 := ⟨by linarith [hs.1], hs.2⟩
  have hsI : s ∈ Icc (1 - e) 1 := ⟨hs.1, hs.2.le⟩
  set f := share x n x₁ with hf
  have hf0 : 0 < f := share_pos h
  have hv : 0 < 1 - s := by linarith [hs.2]
  have hve : 1 - s ≤ e := by linarith [hs.1]
  have c0 := restC_nonneg h ⟨hs01.1, hs01.2.le⟩
  have c1 := hc s hsI
  have c2 := hc' s hsI
  set v := 1 - s with hvdef
  -- `v K` is at most the number of the condition
  have a1 : 0 < f + v * restC x n x₁ s := by have := mul_nonneg hv.le c0; linarith
  have a2 : f + v * restC x n x₁ s ≤ f + e * cTop := by
    have := mul_le_mul hve c1 c0 he.le; linarith
  have a3 : f + min (e ^ 2 * cLow) 0 ≤ f + v ^ 2 * restC1 x n x₁ s := by
    have h2 : v ^ 2 * cLow ≤ v ^ 2 * restC1 x n x₁ s := mul_le_mul_of_nonneg_left c2 (sq_nonneg v)
    have h3 : min (e ^ 2 * cLow) 0 ≤ v ^ 2 * cLow := by
      rcases le_or_gt 0 cLow with h4 | h4
      · exact (min_le_right _ _).trans (mul_nonneg (sq_nonneg v) h4)
      · have : v ^ 2 ≤ e ^ 2 := pow_le_pow_left₀ hv.le hve 2
        exact (min_le_left _ _).trans (by nlinarith)
    linarith
  have e1 : v * pK n (d x n x₁) s = 3 / 2 * s * (f + v * restC x n x₁ s) -
      (f + v ^ 2 * restC1 x n x₁ s) / (2 * (f + v * restC x n x₁ s)) := by
    have h1 : pC n (d x n x₁) s = (f + v * restC x n x₁ s) / v := by rw [C_split h, ← hf, ← hvdef]; field_simp
    have h2 : pC1 n (d x n x₁) s = (f + v ^ 2 * restC1 x n x₁ s) / v ^ 2 := by rw [C1_split h, ← hf, ← hvdef]; field_simp
    rw [pK, h1, h2]; field_simp
  have b1 : 3 / 2 * s * (f + v * restC x n x₁ s) ≤ 3 / 2 * (f + e * cTop) := by nlinarith [hs01.1, hs.2]
  have b2 : (f + min (e ^ 2 * cLow) 0) / (2 * (f + e * cTop)) ≤ (f + v ^ 2 * restC1 x n x₁ s) / (2 * (f + v * restC x n x₁ s)) :=
    div_le_div₀ (hg.le.trans a3) a3 (by linarith) (by linarith)
  have : v * pK n (d x n x₁) s < 0 := by rw [e1]; linarith
  by_contra hn
  exact absurd (mul_nonneg hv.le (not_lt.mp hn)) (not_le.mpr this)

/-- **Theorem 4 (b)** of offsets_mixtures.rst: on a cell on which the slope of `K` is nowhere 0, `K` is 0 at one place at most,
and it is so inside the cell exactly where `K` has different signs at the two ends. -/
theorem inverse_offset_cell {a b : ℝ} (hab : a < b) {K' : ℝ → ℝ}
    (hK : ∀ s ∈ Icc a b, HasDerivAt (pK n (d x n x₁)) (K' s) s) (h0 : ∀ s ∈ Icc a b, K' s ≠ 0) :
    (∀ s ∈ Icc a b, ∀ t ∈ Icc a b, pK n (d x n x₁) s = 0 → pK n (d x n x₁) t = 0 → s = t) ∧
      ((∃ s ∈ Ioo a b, pK n (d x n x₁) s = 0) ↔ pK n (d x n x₁) a * pK n (d x n x₁) b < 0) := by
  set K := pK n (d x n x₁) with hKdef
  have hc : ContinuousOn K (Icc a b) := fun s hs => (hK s hs).continuousAt.continuousWithinAt
  have hsign := hasDerivWithinAt_forall_lt_or_forall_gt_of_forall_ne (m := 0) (convex_Icc a b) (fun s hs => (hK s hs).hasDerivWithinAt) h0
  have hmono : StrictMonoOn K (Icc a b) ∨ StrictAntiOn K (Icc a b) := by
    rcases hsign with h1 | h1
    · right
      exact strictAntiOn_of_deriv_neg (convex_Icc a b) hc fun s hs => by
        have := interior_subset hs; rw [(hK s this).deriv]; exact h1 s this
    · left
      exact strictMonoOn_of_deriv_pos (convex_Icc a b) hc fun s hs => by
        have := interior_subset hs; rw [(hK s this).deriv]; exact h1 s this
  have ma : a ∈ Icc a b := left_mem_Icc.mpr hab.le
  have mb : b ∈ Icc a b := right_mem_Icc.mpr hab.le
  refine ⟨fun s hs t ht h1 h2 => ?_, ⟨?_, fun hlt => ?_⟩⟩
  · rcases hmono with hm | hm
    · exact hm.injOn hs ht (h1.trans h2.symm)
    · exact hm.injOn hs ht (h1.trans h2.symm)
  · rintro ⟨s, hs, h1⟩
    have hs' := Ioo_subset_Icc_self hs
    rcases hmono with hm | hm
    · have e1 := hm ma hs' hs.1; have e2 := hm hs' mb hs.2
      rw [h1] at e1 e2; exact mul_neg_of_neg_of_pos e1 e2
    · have e1 := hm ma hs' hs.1; have e2 := hm hs' mb hs.2
      rw [h1] at e1 e2; exact mul_neg_of_pos_of_neg e1 e2
  · rcases mul_neg_iff.mp hlt with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · obtain ⟨s, hs, e⟩ := intermediate_value_Ioo' hab.le hc ⟨h2, h1⟩
      exact ⟨s, hs, e⟩
    · obtain ⟨s, hs, e⟩ := intermediate_value_Ioo hab.le hc ⟨h1, h2⟩
      exact ⟨s, hs, e⟩

/-- After Theorem 4: next to a peak between `s₁` and `s₂`, `P` is above its value at `s₁` by at most the length of the stretch
times the largest slope in it. -/
theorem inverse_offset_gap (h : Ages x n x₁) {a b M : ℝ} (ha : 0 ≤ a) (hb : b < 1) (hM : ∀ s ∈ Icc a b, |pK n (d x n x₁) s| ≤ M)
    {s : ℝ} (hs : s ∈ Icc a b) : pP n (d x n x₁) s ≤ pP n (d x n x₁) a + (b - a) * M := by
  have hab : a ≤ b := hs.1.trans hs.2
  have ma : a ∈ Icc a b := left_mem_Icc.mpr hab
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM a ma)
  have := (convex_Icc a b).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := pP n (d x n x₁)) (f' := pK n (d x n x₁)) (C := M)
    (fun t (ht : t ∈ Icc a b) => (inverse_offset_slope h ⟨ha.trans ht.1, lt_of_le_of_lt ht.2 hb⟩).hasDerivWithinAt) (fun t ht => hM t ht) ma hs
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hs.1)] at this
  have h1 := (le_abs_self _).trans this
  have h2 : M * (s - a) ≤ M * (b - a) := mul_le_mul_of_nonneg_left (by linarith [hs.2]) hM0
  linarith

end Surpyval.OffsetsMixturesInverseHand

#print axioms Surpyval.OffsetsMixturesInverseHand.inverse_offset_slope
#print axioms Surpyval.OffsetsMixturesInverseHand.inverse_offset_second_slope
#print axioms Surpyval.OffsetsMixturesInverseHand.inverse_offset_falls_at_end
#print axioms Surpyval.OffsetsMixturesInverseHand.inverse_offset_cell
#print axioms Surpyval.OffsetsMixturesInverseHand.inverse_offset_gap
