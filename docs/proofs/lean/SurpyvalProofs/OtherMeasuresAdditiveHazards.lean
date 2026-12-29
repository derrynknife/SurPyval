import Mathlib

/-!
# Lin and Ying's equations for additive hazards

`docs/proofs/other_measures.rst`, Theorem 19: `A β = b` has a solution if no unit fails at the age 0, it is the only one exactly if `A`
has full rank, the solutions are the lowest points of a parabola, and how far any `β` is above the lowest. And the example without a
solution, with a failure at the age 0.
-/

open Real Set MeasureTheory Matrix Filter

namespace Surpyval.OtherMeasuresAdditiveHazards

/-! ## Linear algebra -/

section algebra
variable {p : ℕ} {A : Matrix (Fin p) (Fin p) ℝ} {b : Fin p → ℝ}

/-- `P(β) = β' A β / 2 - b' β` -/
noncomputable def parabola (A : Matrix (Fin p) (Fin p) ℝ) (b be : Fin p → ℝ) : ℝ := (be ⬝ᵥ A *ᵥ be) / 2 - b ⬝ᵥ be

lemma swap (hs : Aᵀ = A) (u v : Fin p → ℝ) : u ⬝ᵥ A *ᵥ v = v ⬝ᵥ A *ᵥ u := by
  rw [dotProduct_mulVec, ← mulVec_transpose, hs, dotProduct_comm]

/-- "As `A` is symmetric, a `b` at right angles to everything that `A` takes to 0 is some `A β`." -/
lemma solvable (hs : Aᵀ = A) (h : ∀ d, A *ᵥ d = 0 → d ⬝ᵥ b = 0) : ∃ be, A *ᵥ be = b := by
  by_contra hno
  push Not at hno
  have hb : b ∉ LinearMap.range A.mulVecLin := by rintro ⟨be, hbe⟩; exact hno be (by simpa using hbe)
  obtain ⟨f, hf, hf0⟩ := Submodule.exists_dual_map_eq_bot_of_notMem hb inferInstance
  -- the functional as a vector
  set c : Fin p → ℝ := fun j => f (Pi.single j 1) with hc
  have h1 : ∀ x : Fin p → ℝ, f x = c ⬝ᵥ x := fun x => by
    conv_lhs => rw [pi_eq_sum_univ' x, map_sum]
    simp only [map_smul, smul_eq_mul, dotProduct, hc]
    exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  have h2 : ∀ v, c ⬝ᵥ A *ᵥ v = 0 := fun v => by
    rw [← h1]
    have : f (A *ᵥ v) ∈ Submodule.map f (LinearMap.range A.mulVecLin) := ⟨A *ᵥ v, ⟨v, by simp⟩, rfl⟩
    rw [hf0] at this; simpa using this
  have h3 : A *ᵥ c = 0 := by
    have := h2 (A *ᵥ c)
    rw [swap hs, dotProduct_comm] at this
    have h4 : (A *ᵥ c) ⬝ᵥ (A *ᵥ c) = 0 := by rw [← this, dotProduct_comm]
    exact dotProduct_self_eq_zero.mp h4
  exact hf (by rw [h1]; exact h c h3)

/-- completing the square -/
lemma parabola_add (hs : Aᵀ = A) (be d : Fin p → ℝ) :
    parabola A b (be + d) = parabola A b be + d ⬝ᵥ (A *ᵥ be - b) + (d ⬝ᵥ A *ᵥ d) / 2 := by
  unfold parabola
  rw [mulVec_add, dotProduct_add, dotProduct_add, add_dotProduct, add_dotProduct, swap hs be d, dotProduct_sub,
    dotProduct_comm d b]; ring

/-- the solutions are the lowest points -/
lemma lowest_iff (hs : Aᵀ = A) (hpos : ∀ d, 0 ≤ d ⬝ᵥ A *ᵥ d) (be : Fin p → ℝ) :
    (∀ y, parabola A b be ≤ parabola A b y) ↔ A *ᵥ be = b := by
  constructor
  · intro h
    set v := A *ᵥ be - b with hv
    by_contra hne
    have hv0 : v ≠ 0 := sub_ne_zero.mpr hne
    have h1 : 0 < v ⬝ᵥ v := lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_self_nonneg _) fun h => hv0 (dotProduct_self_eq_zero.mp h.symm)
    have h2 := hpos v
    -- a small step against `v` goes lower
    set s := v ⬝ᵥ v / (v ⬝ᵥ A *ᵥ v + 1) with hsd
    have hs0 : 0 < s := by positivity
    have h3 := h (be + (-s) • v)
    rw [parabola_add hs, ← hv, smul_dotProduct, mulVec_smul, smul_dotProduct, dotProduct_smul] at h3
    simp only [smul_eq_mul] at h3
    have h4 : s * (v ⬝ᵥ A *ᵥ v) ≤ v ⬝ᵥ v := by
      rw [hsd, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
    nlinarith [mul_le_mul_of_nonneg_left h4 hs0.le, mul_pos hs0 h1]
  · intro h y
    have h1 := parabola_add (b := b) hs be (y - be)
    rw [add_sub_cancel, h, sub_self, dotProduct_zero] at h1
    have := hpos (y - be); linarith

/-- "It is the only one if and only if `A` has full rank." -/
lemma only_iff (h : ∃ be, A *ᵥ be = b) : (∃! be, A *ᵥ be = b) ↔ IsUnit A.det := by
  constructor
  · rintro ⟨be, hbe, hu⟩
    by_contra hdet
    rw [isUnit_iff_ne_zero, not_not] at hdet
    obtain ⟨v, hv, hAv⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet
    have := hu (be + v) (by simp only [mulVec_add, hAv, add_zero]; exact hbe)
    exact hv (by simpa using this)
  · intro hdet
    obtain ⟨be, hbe⟩ := h
    refine ⟨be, hbe, fun y hy => ?_⟩
    rw [← one_mulVec y, ← nonsing_inv_mul _ hdet, ← mulVec_mulVec, hy, ← hbe, mulVec_mulVec, nonsing_inv_mul _ hdet, one_mulVec]

/-- the height above the lowest point -/
lemma height (hs : Aᵀ = A) (hdet : IsUnit A.det) {best : Fin p → ℝ} (hbest : A *ᵥ best = b) (be : Fin p → ℝ) :
    parabola A b be - parabola A b best = ((A *ᵥ be - b) ⬝ᵥ A⁻¹ *ᵥ (A *ᵥ be - b)) / 2 := by
  have h1 := parabola_add (b := b) hs best (be - best)
  rw [add_sub_cancel, hbest, sub_self, dotProduct_zero, add_zero] at h1
  have h2 : A⁻¹ *ᵥ (A *ᵥ be - b) = be - best := by
    rw [← hbest, ← mulVec_sub, mulVec_mulVec, nonsing_inv_mul _ hdet, one_mulVec]
  rw [h1, h2, ← hbest, ← mulVec_sub, dotProduct_comm]; ring

end algebra

/-! ## The equations -/

variable {ι : Type*} [Fintype ι] {p : ℕ}

section data
variable (x : ι → ℝ) (failed : ι → Prop) (z : ι → Fin p → ℝ)

open Classical in
/-- the units at risk at the age `t` -/
noncomputable def atRisk (t : ℝ) : Finset ι := Finset.univ.filter fun i => t ≤ x i

/-- the mean of the covariates over a set of units, `Z̄` -/
noncomputable def meanOf (R : Finset ι) (j : Fin p) : ℝ := (∑ i ∈ R, z i j) / R.card

/-- `A = ∫ ∑ (Z - Z̄)(Z - Z̄)' dt`, from the age 0 -/
noncomputable def lhs : Matrix (Fin p) (Fin p) ℝ := fun j k => ∫ t in Ioi (0 : ℝ),
  ∑ i ∈ atRisk x t, (z i j - meanOf z (atRisk x t) j) * (z i k - meanOf z (atRisk x t) k)

open Classical in
/-- `b = ∑ (Z_i - Z̄(t_i))` over the events -/
noncomputable def rhs (j : Fin p) : ℝ := ∑ i with failed i, (z i j - meanOf z (atRisk x (x i)) j)

end data

variable {x : ι → ℝ} {failed : ι → Prop} {z : ι → Fin p → ℝ}

lemma mem_atRisk {t : ℝ} {i : ι} : i ∈ atRisk x t ↔ t ≤ x i := by simp [atRisk]

/-- What depends on the time through the units at risk alone has an integral, if it is 0 with nobody at risk. -/
lemma step_int {G : Finset ι → ℝ} (h0 : G ∅ = 0) : IntegrableOn (fun t => G (atRisk x t)) (Ioi 0) := by
  classical
  let : MeasurableSpace (Finset ι) := ⊤
  have hm : Measurable (atRisk x) := by
    refine measurable_to_countable' fun S => ?_
    have : atRisk x ⁻¹' {S} = ⋂ i, {t | t ≤ x i ↔ i ∈ S} := by
      ext t; simp [Finset.ext_iff, mem_atRisk]
    rw [this]
    refine MeasurableSet.iInter fun i => ?_
    by_cases h : i ∈ S
    · simp only [h, iff_true]; exact measurableSet_Iic
    · simp only [h, iff_false, not_le]; exact measurableSet_Ioi
  have hmG : Measurable fun t => G (atRisk x t) := (measurable_from_top (f := G)).comp hm
  obtain ⟨M, hM⟩ : ∃ M, ∀ i, x i ≤ M := (Set.finite_range x).bddAbove.imp fun M hM i => hM ⟨i, rfl⟩
  obtain ⟨C, hC⟩ : ∃ C, ∀ S, |G S| ≤ C := (Set.finite_range fun S => |G S|).bddAbove.imp fun C hC S => hC ⟨S, rfl⟩
  have h1 : IntegrableOn (fun t => G (atRisk x t)) (Ioc 0 M) :=
    Measure.integrableOn_of_bounded (M := C) (by simp) hmG.aestronglyMeasurable (Eventually.of_forall fun t => hC _)
  have h2 : (fun t => G (atRisk x t)) = (Iic M).indicator fun t => G (atRisk x t) := by
    funext t
    by_cases h : t ≤ M
    · rw [indicator_of_mem (mem_Iic.mpr h)]
    · rw [indicator_of_notMem (by simpa using h)]
      have : atRisk x t = ∅ := by
        ext i; simp only [mem_atRisk, Finset.notMem_empty, iff_false, not_le]; exact (hM i).trans_lt (not_le.mp h)
      rw [this, h0]
  rw [h2]
  refine (integrable_indicator_iff measurableSet_Iic).mpr ?_
  rw [IntegrableOn, Measure.restrict_restrict measurableSet_Iic, inter_comm, Ioi_inter_Iic]
  exact h1

lemma lhs_symm : (lhs x z)ᵀ = lhs x z := by
  ext j k; simp only [transpose_apply, lhs]; congr 1; funext t; exact Finset.sum_congr rfl fun i _ => mul_comm _ _

/-- `d' A d` is the integral of a sum of squares -/
lemma lhs_form (d : Fin p → ℝ) : d ⬝ᵥ lhs x z *ᵥ d = ∫ t in Ioi (0 : ℝ),
    ∑ i ∈ atRisk x t, (∑ j, d j * (z i j - meanOf z (atRisk x t) j)) ^ 2 := by
  have hint : ∀ j k, IntegrableOn (fun t => d j * ((∑ i ∈ atRisk x t, (z i j - meanOf z (atRisk x t) j) *
      (z i k - meanOf z (atRisk x t) k)) * d k)) (Ioi 0) := fun j k =>
    step_int (x := x) (G := fun R => d j * ((∑ i ∈ R, (z i j - meanOf z R j) * (z i k - meanOf z R k)) * d k)) (by simp)
  have h1 : d ⬝ᵥ lhs x z *ᵥ d = ∑ j, ∑ k, ∫ t in Ioi (0 : ℝ), d j * ((∑ i ∈ atRisk x t, (z i j - meanOf z (atRisk x t) j) *
      (z i k - meanOf z (atRisk x t) k)) * d k) := by
    simp only [dotProduct, mulVec, lhs, Finset.mul_sum, integral_const_mul, integral_mul_const]
  rw [h1, Finset.sum_congr rfl fun j _ => (integral_finsetSum _ fun k _ => hint j k).symm,
    ← integral_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => hint j k]
  congr 1; funext t
  have h2 : ∀ i, (∑ j, d j * (z i j - meanOf z (atRisk x t) j)) ^ 2 =
      ∑ j, ∑ k, d j * ((z i j - meanOf z (atRisk x t) j) * (z i k - meanOf z (atRisk x t) k) * d k) := fun i => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring
  simp only [h2, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm' (t' := Finset.univ) (s' := fun _ => atRisk x t) (by simp)]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]

lemma lhs_pos (d : Fin p → ℝ) : 0 ≤ d ⬝ᵥ lhs x z *ᵥ d := by
  rw [lhs_form]; exact integral_nonneg fun t => Finset.sum_nonneg fun i _ => sq_nonneg _

/-- "`d' b = 0`": what `A` takes to 0 is at right angles to `b`, if no unit fails at the age 0. -/
lemma rhs_kernel (hx : ∀ i, failed i → 0 < x i) {d : Fin p → ℝ} (hd : lhs x z *ᵥ d = 0) : d ⬝ᵥ rhs x failed z = 0 := by
  classical
  have h0 : ∫ t in Ioi (0 : ℝ), ∑ i ∈ atRisk x t, (∑ j, d j * (z i j - meanOf z (atRisk x t) j)) ^ 2 = 0 := by
    rw [← lhs_form, hd, dotProduct_zero]
  have hint : IntegrableOn (fun t => ∑ i ∈ atRisk x t, (∑ j, d j * (z i j - meanOf z (atRisk x t) j)) ^ 2) (Ioi 0) :=
    step_int (x := x) (G := fun R => ∑ i ∈ R, (∑ j, d j * (z i j - meanOf z R j)) ^ 2) (by simp)
  have hae := (integral_eq_zero_iff_of_nonneg (fun t => Finset.sum_nonneg fun i _ => sq_nonneg _) hint).mp h0
  have hmean : ∀ R : Finset ι, R.Nonempty → ∀ i, ∑ j, d j * (z i j - meanOf z R j) = d ⬝ᵥ z i - (∑ k ∈ R, d ⬝ᵥ z k) / R.card := by
    intro R hR i
    have : ∑ j, d j * meanOf z R j = (∑ k ∈ R, d ⬝ᵥ z k) / R.card := by
      simp only [meanOf, dotProduct, mul_div_assoc', ← Finset.sum_div, Finset.mul_sum]
      rw [Finset.sum_comm]
    rw [← this, dotProduct, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun j _ => by ring
  -- each event has the mean of its risk set
  have hev : ∀ i, failed i → ∑ j, d j * (z i j - meanOf z (atRisk x (x i)) j) = 0 := fun i hi => by
    have hpos := hx i hi
    -- a time before `x i` at which the squares are 0
    obtain ⟨t, ht, ht0⟩ : ∃ t ∈ Ioc 0 (x i), ∑ i ∈ atRisk x t, (∑ j, d j * (z i j - meanOf z (atRisk x t) j)) ^ 2 = 0 := by
      by_contra hno
      push Not at hno
      have h1 : (volume.restrict (Ioi (0 : ℝ))) (Ioc 0 (x i)) = 0 := by
        refine measure_mono_null (fun t ht => ?_) hae
        exact hno t ht
      rw [Measure.restrict_apply measurableSet_Ioc, inter_eq_left.mpr Ioc_subset_Ioi_self, Real.volume_Ioc] at h1
      simp at h1; linarith
    have hne : (atRisk x t).Nonempty := ⟨i, mem_atRisk.mpr ht.2⟩
    have hsq : ∀ k ∈ atRisk x t, d ⬝ᵥ z k = (∑ k ∈ atRisk x t, d ⬝ᵥ z k) / (atRisk x t).card := fun k hk => by
      have h2 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg _).mp ht0 k hk
      rw [hmean _ hne] at h2
      have := pow_eq_zero_iff (two_ne_zero) |>.mp h2
      linarith
    have hne' : (atRisk x (x i)).Nonempty := ⟨i, mem_atRisk.mpr le_rfl⟩
    have hsame : ∀ k ∈ atRisk x (x i), d ⬝ᵥ z k = d ⬝ᵥ z i := fun k hk => by
      rw [hsq k (mem_atRisk.mpr (ht.2.trans (mem_atRisk.mp hk))), hsq i (mem_atRisk.mpr ht.2)]
    rw [hmean _ hne', Finset.sum_congr rfl hsame, Finset.sum_const, nsmul_eq_mul,
      mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hne'.card_pos.ne'), sub_self]
  simp only [dotProduct, rhs, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_eq_zero fun i hi => hev i (Finset.mem_filter.mp hi).2

/-- **Theorem 19** of other_measures.rst, for data in which no unit fails at the age 0: Lin and Ying's equations have a solution; it is the
only one exactly if `A` has full rank; the solutions are the lowest points of the parabola; and with full rank `P(β)` is above its lowest
value by `r' A⁻¹ r / 2`, `r = A β - b`. -/
theorem hazards_solution (hx : ∀ i, failed i → 0 < x i) :
    (∃ be, lhs x z *ᵥ be = rhs x failed z) ∧ ((∃! be, lhs x z *ᵥ be = rhs x failed z) ↔ IsUnit (lhs x z).det) ∧
    (∀ be, (∀ y, parabola (lhs x z) (rhs x failed z) be ≤ parabola (lhs x z) (rhs x failed z) y) ↔ lhs x z *ᵥ be = rhs x failed z) ∧
    (IsUnit (lhs x z).det → ∀ best, lhs x z *ᵥ best = rhs x failed z → ∀ be,
      parabola (lhs x z) (rhs x failed z) be - parabola (lhs x z) (rhs x failed z) best =
        ((lhs x z *ᵥ be - rhs x failed z) ⬝ᵥ (lhs x z)⁻¹ *ᵥ (lhs x z *ᵥ be - rhs x failed z)) / 2) := by
  have h := solvable (lhs_symm (x := x) (z := z)) fun d hd => rhs_kernel (failed := failed) hx hd
  exact ⟨h, only_iff h, lowest_iff lhs_symm lhs_pos, fun hdet best hbest be => height lhs_symm hdet hbest be⟩

/-- With `A` of full rank there is one solution whatever the ages. -/
theorem hazards_full_rank (h : IsUnit (lhs x z).det) : ∃! be, lhs x z *ᵥ be = rhs x failed z := by
  have h1 : ∃ be, lhs x z *ᵥ be = rhs x failed z := ⟨(lhs x z)⁻¹ *ᵥ rhs x failed z, by rw [mulVec_mulVec, mul_nonsing_inv _ h, one_mulVec]⟩
  exact (only_iff h1).mpr h

/-- With a failure at the age 0 there can be no solution: ages 0, 1 and 2, all failures, with the covariate 1, 0 and 0. -/
theorem hazards_none_at_zero : ¬∃ be, lhs ![0, 1, 2] (fun i : Fin 3 => fun _ : Fin 1 => (![1, 0, 0] : Fin 3 → ℝ) i) *ᵥ be =
    rhs ![0, 1, 2] (fun _ => True) fun i : Fin 3 => fun _ : Fin 1 => (![1, 0, 0] : Fin 3 → ℝ) i := by
  classical
  set x : Fin 3 → ℝ := ![0, 1, 2] with hxd
  set z : Fin 3 → Fin 1 → ℝ := fun i _ => (![1, 0, 0] : Fin 3 → ℝ) i with hz
  have hA : lhs x z = 0 := by
    ext j k
    simp only [lhs, Matrix.zero_apply]
    refine setIntegral_eq_zero_of_forall_eq_zero fun t ht => ?_
    have h0 : ∀ i ∈ atRisk x t, ∀ j, z i j = 0 := fun i hi j => by
      have h1 := mem_atRisk.mp hi
      fin_cases i
      · exact absurd h1 (not_le.mpr (by simpa [hxd] using ht))
      · rfl
      · rfl
    have h1 : ∀ j, meanOf z (atRisk x t) j = 0 := fun j => by
      rw [meanOf, Finset.sum_eq_zero fun i hi => h0 i hi j, zero_div]
    exact Finset.sum_eq_zero fun i hi => by rw [h0 i hi j, h1 j]; ring
  rintro ⟨be, hbe⟩
  rw [hA, zero_mulVec] at hbe
  have h1 := congrFun hbe 0
  have r0 : atRisk x (x 0) = {0, 1, 2} := by ext i; rw [mem_atRisk]; fin_cases i <;> simp [hxd]
  have r1 : atRisk x (x 1) = {1, 2} := by ext i; rw [mem_atRisk]; fin_cases i <;> simp [hxd]
  have r2 : atRisk x (x 2) = {2} := by ext i; rw [mem_atRisk]; fin_cases i <;> simp [hxd]
  have c0 : ({0, 1, 2} : Finset (Fin 3)).card = 3 := by decide
  have c1 : ({1, 2} : Finset (Fin 3)).card = 2 := by decide
  simp only [rhs, Finset.filter_true, Fin.sum_univ_three, meanOf, r0, r1, r2, c0, c1] at h1
  simp [hz, Finset.sum_insert] at h1
  norm_num at h1

end Surpyval.OtherMeasuresAdditiveHazards

#print axioms Surpyval.OtherMeasuresAdditiveHazards.hazards_solution
#print axioms Surpyval.OtherMeasuresAdditiveHazards.hazards_full_rank
#print axioms Surpyval.OtherMeasuresAdditiveHazards.hazards_none_at_zero
