import Mathlib

/-!
# Intervals from simulated values that are exact

`docs/proofs/other_measures.rst`, "The interval" in the proofs of Theorems 27 and 32. The value of the data and `m` simulated ones are independent and have one law. If no single value has a chance
above 0, the value of the data is below the `j`-th smallest simulated one with the chance `j / (m + 1)` (`exact_rank`). For a statistic of the ages `z` that have a density no value has one if the statistic
changes whenever a number is added to all the ages (`null_by_shift`), or whenever all are multiplied by a number (`null_by_stretch`): the sets on which it has the one value would be too many that do not meet and are as large as
each other.
-/

open Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.OtherMeasuresExact

/-! ## The `j`-th smallest -/

open Classical in
/-- `q` is the `j`-th smallest of the values `r`: fewer than `j` are below it, and `j` or more are at most `q`. -/
def IsJth {m : ℕ} (r : Fin m → ℝ) (j : ℕ) (q : ℝ) : Prop := (Finset.univ.filter fun i => r i < q).card < j ∧ j ≤ (Finset.univ.filter fun i => r i ≤ q).card

open Classical in
/-- A value is below the `j`-th smallest exactly if fewer than `j` are at most that value. -/
lemma below_jth {m j : ℕ} {r : Fin m → ℝ} {q : ℝ} (h : IsJth r j q) (d : ℝ) : d < q ↔ (Finset.univ.filter fun i => r i ≤ d).card < j := by
  constructor
  · intro k
    exact (Finset.card_le_card fun i hi => by simp only [Finset.mem_filter] at hi ⊢; exact ⟨hi.1, hi.2.trans_lt k⟩).trans_lt h.1
  · intro k; by_contra e
    exact absurd ((h.2.trans (Finset.card_le_card fun i hi => by simp only [Finset.mem_filter] at hi ⊢; exact ⟨hi.1, hi.2.trans (not_lt.1 e)⟩))) k.not_ge

open Classical in
/-- Of different numbers, `j` have fewer than `j` others at or below them. -/
lemma rank_count {N j : ℕ} (hj : j ≤ N) {r : Fin N → ℝ} (inj : Function.Injective r) : (Finset.univ.filter fun k => (Finset.univ.filter fun i => i ≠ k ∧ r i ≤ r k).card < j).card = j := by
  -- the numbers in order
  set σ := Tuple.sort r
  have mono : StrictMono (r ∘ σ) := (Tuple.monotone_sort r).strictMono_of_injective (inj.comp σ.injective)
  have rank : ∀ l, (Finset.univ.filter fun i => i ≠ σ l ∧ r i ≤ r (σ l)).card = l := fun l => by
    have : (Finset.univ.filter fun i => i ≠ σ l ∧ r i ≤ r (σ l)) = (Finset.Iio l).map σ.toEmbedding := by
      ext i
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_map, Finset.mem_Iio, Equiv.coe_toEmbedding]
      constructor
      · rintro ⟨h1, h2⟩
        refine ⟨σ.symm i, ?_, by simp⟩
        have : (r ∘ σ) (σ.symm i) ≤ (r ∘ σ) l := by simpa using h2
        exact lt_of_le_of_ne (mono.le_iff_le.1 this) fun e => h1 (by rw [← e]; simp)
      · rintro ⟨a, ha, rfl⟩
        exact ⟨fun e => ha.ne (σ.injective e), (mono ha).le⟩
    rw [this, Finset.card_map, Fin.card_Iio]
  have : (Finset.univ.filter fun k => (Finset.univ.filter fun i => i ≠ k ∧ r i ≤ r k).card < j) = (Finset.univ.filter fun l : Fin N => (l : ℕ) < j).map σ.toEmbedding := by
    ext k
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_map, Equiv.coe_toEmbedding]
    constructor
    · intro h; refine ⟨σ.symm k, ?_, by simp⟩
      have := rank (σ.symm k); simp only [Equiv.apply_symm_apply] at this; rwa [this] at h
    · rintro ⟨l, hl, rfl⟩; rwa [rank l]
  rw [this, Finset.card_map, Fin.card_filter_val_lt, min_eq_right hj]

/-! ## Independent values of one law -/

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr]

omit [IsProbabilityMeasure Pr] in
/-- Independent values without a single value of a chance above 0 are different. -/
lemma values_differ [IsProbabilityMeasure Pr] {N : ℕ} {R : Fin N → Ω → ℝ} (ind : iIndepFun R Pr) (me : ∀ i, AEMeasurable (R i) Pr) (na : ∀ i c, Pr {ω | R i ω = c} = 0) :
    ∀ᵐ ω ∂Pr, Function.Injective fun i => R i ω := by
  have : ∀ᵐ ω ∂Pr, ∀ i j, i ≠ j → R i ω ≠ R j ω := by
    rw [ae_all_iff]; intro i; rw [ae_all_iff]; intro j
    by_cases hij : i = j
    · exact .of_forall fun _ k => absurd hij k
    have e := (indepFun_iff_map_prod_eq_prod_map_map (me i) (me j)).1 (ind.indepFun hij)
    have pi := (Measure.isProbabilityMeasure_map_iff (me i)).2 (inferInstance : IsProbabilityMeasure Pr)
    have pj := (Measure.isProbabilityMeasure_map_iff (me j)).2 (inferInstance : IsProbabilityMeasure Pr)
    have ms : MeasurableSet {q : ℝ × ℝ | q.1 = q.2} := measurableSet_eq_fun measurable_fst measurable_snd
    have z : (Pr.map (R i)).prod (Pr.map (R j)) {q | q.1 = q.2} = 0 := by
      rw [Measure.prod_apply ms, lintegral_eq_zero_iff' (measurable_measure_prodMk_left ms).aemeasurable]
      refine .of_forall fun x => ?_
      have : Prod.mk x ⁻¹' {q : ℝ × ℝ | q.1 = q.2} = {x} := by ext y; simp [eq_comm]
      simp only [this, Pi.zero_apply]
      rw [Measure.map_apply_of_aemeasurable (me j) (measurableSet_singleton x)]; exact na j x
    rw [← e, Measure.map_apply_of_aemeasurable ((me i).prodMk (me j)) ms] at z
    exact (measure_eq_zero_iff_ae_notMem.1 z).mono fun ω hω _ k => hω k
  filter_upwards [this] with ω hω i j e
  by_contra k; exact hω i j k e

open Classical in
/-- **The interval** of Theorems 27 and 32 of other_measures.rst: of `m + 1` independent values of one law, in which no single value has a chance above 0, the first is below the `j`-th smallest of the others with the
chance `j / (m + 1)`. -/
theorem exact_rank {m j : ℕ} (hj : j ≤ m + 1) {R : Fin (m + 1) → Ω → ℝ} (ind : iIndepFun R Pr) (alike : ∀ i, IdentDistrib (R i) (R 0) Pr Pr) (na : ∀ c, Pr {ω | R 0 ω = c} = 0) :
    Pr.real {ω | (Finset.univ.filter fun i : Fin m => R i.succ ω ≤ R 0 ω).card < j} = j / (m + 1) := by
  have me : ∀ i, AEMeasurable (R i) Pr := fun i => (alike i).aemeasurable_fst
  -- the event for the value `k`, on the space of the values
  set E : Fin (m + 1) → Set (Fin (m + 1) → ℝ) := fun k => {r | (Finset.univ.filter fun i => i ≠ k ∧ r i ≤ r k).card < j} with hE
  have mE : ∀ k, MeasurableSet (E k) := fun k => by
    have c : Measurable fun r : Fin (m + 1) → ℝ => ∑ i, if i ≠ k ∧ r i ≤ r k then (1:ℕ) else 0 := by
      refine Finset.measurable_sum _ fun i _ => Measurable.ite ?_ measurable_const measurable_const
      by_cases h : i = k
      · simp [h]
      · simp only [ne_eq, h, not_false_eq_true, true_and]; exact measurableSet_le (measurable_pi_apply i) (measurable_pi_apply k)
    have : E k = (fun r : Fin (m + 1) → ℝ => ∑ i, if i ≠ k ∧ r i ≤ r k then (1:ℕ) else 0) ⁻¹' Iio j := by
      ext r; simp only [hE, mem_ofPred_eq, mem_preimage, mem_Iio, Finset.card_filter]
    rw [this]; exact c measurableSet_Iio
  have mj : AEMeasurable (fun ω i => R i ω) Pr := AEMeasurable.of_eval me
  -- it has the same chance for every `k`
  have same : ∀ k, Pr.real {ω | (fun i => R i ω) ∈ E k} = Pr.real {ω | (fun i => R i ω) ∈ E 0} := fun k => by
    set σ := Equiv.swap 0 k
    have l1 := (iIndepFun_iff_map_fun_eq_pi_map me).1 ind
    have l2 := (iIndepFun_iff_map_fun_eq_pi_map fun i => me (σ i)).1 (ind.precomp σ.injective)
    simp only [fun i => (alike i).map_eq] at l1 l2
    have mj' : AEMeasurable (fun ω i => R (σ i) ω) Pr := AEMeasurable.of_eval fun i => me _
    have a : Pr.map (fun ω i => R i ω) (E 0) = Pr.map (fun ω i => R (σ i) ω) (E 0) := by rw [l1, l2]
    rw [Measure.map_apply_of_aemeasurable mj (mE 0), Measure.map_apply_of_aemeasurable mj' (mE 0)] at a
    have b : (fun ω i => R (σ i) ω) ⁻¹' E 0 = {ω | (fun i => R i ω) ∈ E k} := by
      ext ω
      simp only [hE, mem_preimage, mem_ofPred_eq]
      have : (Finset.univ.filter fun i => i ≠ 0 ∧ R (σ i) ω ≤ R (σ 0) ω).map σ.toEmbedding = Finset.univ.filter fun i => i ≠ k ∧ R i ω ≤ R k ω := by
        ext i
        simp only [Finset.mem_map, Finset.mem_filter, Finset.mem_univ, true_and, Equiv.coe_toEmbedding]
        have s0 : σ 0 = k := Equiv.swap_apply_left _ _
        rw [s0]
        constructor
        · rintro ⟨a, ⟨h1, h2⟩, rfl⟩; exact ⟨fun e => h1 (σ.injective (e.trans s0.symm)), h2⟩
        · rintro ⟨h1, h2⟩; exact ⟨σ.symm i, ⟨fun e => h1 (by rw [← s0, ← e]; simp), by simpa using h2⟩, by simp⟩
      rw [← this, Finset.card_map]
    rw [b] at a
    unfold Measure.real; rw [← a]; rfl
  -- and with probability 1 it is so for `j` of them
  have total : ∑ k, Pr.real {ω | (fun i => R i ω) ∈ E k} = j := by
    have nm : ∀ k, NullMeasurableSet {ω | (fun i => R i ω) ∈ E k} Pr := fun k => mj.nullMeasurableSet_preimage (mE k)
    have i1 : ∀ k, Pr.real {ω | (fun i => R i ω) ∈ E k} = ∫ ω, {ω | (fun i => R i ω) ∈ E k}.indicator (fun _ => (1:ℝ)) ω ∂Pr := fun k => by
      rw [integral_indicator₀ (nm k)]; simp
    simp only [i1]
    rw [← integral_finsetSum _ fun k _ => (integrable_const _).indicator₀ (nm k)]
    have : ∀ᵐ ω ∂Pr, ∑ k, {ω | (fun i => R i ω) ∈ E k}.indicator (fun _ => (1:ℝ)) ω = j := by
      filter_upwards [values_differ ind me fun i c => by
        have := (alike i).measure_mem_eq (measurableSet_singleton c)
        simp only [mem_singleton_iff, preimage] at this; rw [this]; exact na c] with ω hω
      simp only [Set.indicator_apply, mem_ofPred_eq]
      rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
      exact_mod_cast rank_count hj hω
    rw [integral_congr_ae this]; simp
  simp only [same, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at total
  have e : {ω | (Finset.univ.filter fun i : Fin m => R i.succ ω ≤ R 0 ω).card < j} = {ω | (fun i => R i ω) ∈ E 0} := by
    ext ω
    simp only [hE, mem_ofPred_eq]
    have : (Finset.univ.filter fun i : Fin m => R i.succ ω ≤ R 0 ω).map (Fin.succEmb m) = Finset.univ.filter fun i => i ≠ 0 ∧ R i ω ≤ R 0 ω := by
      ext i
      simp only [Finset.mem_map, Finset.mem_filter, Finset.mem_univ, true_and, Fin.coe_succEmb]
      constructor
      · rintro ⟨a, h, rfl⟩; exact ⟨Fin.succ_ne_zero a, h⟩
      · rintro ⟨h1, h2⟩; obtain ⟨a, rfl⟩ := Fin.exists_succ_eq.2 h1; exact ⟨a, h2, rfl⟩
    rw [← this, Finset.card_map]
  rw [e, eq_div_iff (by positivity), mul_comm]
  push_cast at total; exact total

/-! ## No single value -/

section Null
variable {ι : Type*} [Fintype ι]

/-- A set of ages that a common shift moves off itself has the size 0. -/
lemma null_by_shift {E : Set (ι → ℝ)} (hE : MeasurableSet E) (off : ∀ z ∈ E, ∀ s : ℝ, s ≠ 0 → (fun i => z i + s) ∉ E) : volume E = 0 := by
  by_contra k
  have c := Measure.countable_meas_pos_of_disjoint_iUnion (μ := (volume : Measure (ι → ℝ))) (As := fun s : ℝ => (fun z : ι → ℝ => z + fun _ => s) ⁻¹' E)
    (fun s => hE.preimage (measurable_id.add_const _)) fun s t hst => Set.disjoint_left.2 fun z h1 h2 => by
      refine off _ h1 (t - s) (sub_ne_zero.2 (Ne.symm hst)) ?_
      have : (fun i => (z + fun _ => s : ι → ℝ) i + (t - s)) = z + fun _ => t := by funext i; simp
      rw [this]; exact h2
  have all : {s : ℝ | 0 < volume ((fun z : ι → ℝ => z + fun _ => s) ⁻¹' E)} = univ := eq_univ_of_forall fun s => by
    simp only [mem_ofPred_eq, measure_preimage_add_right]; exact pos_iff_ne_zero.2 k
  rw [all] at c; exact not_countable_univ c

/-- A set of ages that a common stretch moves off itself has the size 0. -/
lemma null_by_stretch {E : Set (ι → ℝ)} (hE : MeasurableSet E) (off : ∀ z ∈ E, ∀ s : ℝ, 0 < s → s ≠ 1 → (fun i => s * z i) ∉ E) : volume E = 0 := by
  by_contra k
  have c := Measure.countable_meas_pos_of_disjoint_iUnion (μ := (volume : Measure (ι → ℝ))) (As := fun s : ℝ => (fun z : ι → ℝ => Real.exp s • z) ⁻¹' E)
    (fun s => hE.preimage (measurable_const_smul _)) fun s t hst => Set.disjoint_left.2 fun z h1 h2 => by
      refine off _ h1 (Real.exp (t - s)) (Real.exp_pos _) (fun e => hst ?_) ?_
      · have := Real.exp_eq_one_iff _ |>.1 e; linarith
      · have : (fun i => Real.exp (t - s) * (Real.exp s • z) i) = Real.exp t • z := by
          funext i; simp only [Pi.smul_apply, smul_eq_mul]; rw [← mul_assoc, ← Real.exp_add]; ring_nf
        rw [this]; exact h2
  have all : {s : ℝ | 0 < volume ((fun z : ι → ℝ => Real.exp s • z) ⁻¹' E)} = univ := eq_univ_of_forall fun s => by
    simp only [mem_ofPred_eq]
    rw [Measure.addHaar_preimage_smul _ (Real.exp_pos s).ne']
    refine ENNReal.mul_pos ?_ k
    rw [ne_eq, ENNReal.ofReal_eq_zero, not_le]; positivity
  rw [all] at c; exact not_countable_univ c

end Null

end Surpyval.OtherMeasuresExact

#print axioms Surpyval.OtherMeasuresExact.exact_rank
#print axioms Surpyval.OtherMeasuresExact.null_by_shift
#print axioms Surpyval.OtherMeasuresExact.null_by_stretch
