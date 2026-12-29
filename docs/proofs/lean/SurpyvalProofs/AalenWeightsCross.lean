import SurpyvalProofs.AalenWeightsModel

/-!
# The products of what a unit adds at two times have the mean 0

**Theorem 1**, the second part, of `docs/proofs/aalen_weights.rst`: where the model holds for every unit and there is no penalty, part (2) of the robust variance
has the mean 0, wherever the expectations exist.
-/

open MeasureTheory Set
open Matrix hiding gram

namespace Surpyval.AalenWeightsModel

open Surpyval.AalenWeightsAlgebra Surpyval.AalenWeightsCounting

set_option linter.unusedSectionVars false

variable {Ω : Type*} {m : MeasurableSpace Ω} {𝓕 : Filtration ℝ m} {P : Measure Ω} {ι p : Type*} [Fintype ι] [DecidableEq ι] [Fintype p] [DecidableEq p]

namespace Study

variable (D : Study 𝓕 P ι p) (Q : Matrix p p ℝ)

open Classical in
/-- What unit `i` adds at the failure of `j` times what it adds at that of `k`, if both are event times of the fit up to `t`. -/
noncomputable def cross (t : ℝ) (a b : p) (i j k : ι) (ω : Ω) : ℝ :=
  if (ω ∈ D.N.fails j ∧ D.N.T j ω ≤ t ∧ D.Going Q (D.N.T j ω) ω) ∧ (ω ∈ D.N.fails k ∧ D.N.T k ω ≤ t ∧ D.Going Q (D.N.T k ω) ω) then
    influence (D.at_ ω (D.N.T j ω)) Q (D.at_ ω (D.N.T j ω)).F i a * influence (D.at_ ω (D.N.T k ω)) Q (D.at_ ω (D.N.T k ω)).F i b
  else 0

/-- What unit `i` would add at `s` if `j` alone failed then. -/
noncomputable def sole (j i : ι) (s : ℝ) (ω : Ω) (c : p) : ℝ := ((if i = j then 1 else 0) - D.X i s ω ⬝ᵥ D.g Q j s ω) * D.g Q i s ω c

lemma sole_known (j i : ι) (c : p) : KnownBefore 𝓕 fun s ω => D.sole Q j i s ω c := by
  have h1 : KnownBefore 𝓕 fun s ω => D.X i s ω ⬝ᵥ D.g Q j s ω := by
    simp only [dotProduct]
    exact KnownBefore.sum fun c _ => (D.X_known i c).times (D.g_known Q j c)
  exact (h1.map (f := fun x => (if i = j then 1 else 0) - x) (measurable_const.sub measurable_id)).times (D.g_known Q i c)

/-- No two units fail at one time. -/
lemma ae_apart : ∀ᵐ ω ∂P, ∀ j k, j ≠ k → ω ∈ D.N.fails j → ω ∈ D.N.fails k → D.N.T j ω ≠ D.N.T k ω :=
  ae_all_iff.2 fun j => ae_all_iff.2 fun k => by
    by_cases h : j = k
    · exact Filter.Eventually.of_forall fun ω hc => absurd h hc
    · filter_upwards [D.N.apart j k h] with ω hω _ using hω

lemma influence_sole {ω : Ω} (hω : ∀ j k, j ≠ k → ω ∈ D.N.fails j → ω ∈ D.N.fails k → D.N.T j ω ≠ D.N.T k ω) {j : ι} (hj : ω ∈ D.N.fails j)
    (hg : D.Going Q (D.N.T j ω) ω) (i : ι) (c : p) :
    influence (D.at_ ω (D.N.T j ω)) Q (D.at_ ω (D.N.T j ω)).F i c = D.sole Q j i (D.N.T j ω) ω c := by
  classical
  have F : (D.at_ ω (D.N.T j ω)).F = {j} := by
    ext k
    simp only [at_, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · rintro ⟨h1, h2⟩
      by_contra hc
      exact hω k j hc h1 hj h2
    · rintro rfl; exact ⟨hj, rfl⟩
  have G : ∀ i, D.g Q i (D.N.T j ω) ω = gain (D.at_ ω (D.N.T j ω)) Q i := fun i => if_pos hg
  rw [influence, AalenWeightsAlgebra.residual, stepOf, F, Finset.sum_singleton, sole, G, G]
  simp only [Finset.mem_singleton, Pi.smul_apply, smul_eq_mul]
  rfl

/-- What unit `i` added at the failure of `k`, if that was before `s`. -/
noncomputable def earlier (i k : ι) (b : p) (s : ℝ) (ω : Ω) : ℝ :=
  open Classical in if ω ∈ D.N.fails k ∧ D.N.T k ω < s then D.sole Q k i (D.N.T k ω) ω b else 0

lemma sole_zero {j i : ι} {s : ℝ} {ω : Ω} {c : p} (h : ¬ D.Going Q s ω) : D.sole Q j i s ω c = 0 := by
  rw [sole, g, g, if_neg h, if_neg h]; simp

variable [IsProbabilityMeasure P]

/-- The products in which the failure of `k` is the earlier one: their sum over the later failures has the mean 0. -/
lemma mean_later {b : ℝ → Ω → p → ℝ} (hm : ∀ s ω, ∀ i ∈ D.R s ω, D.N.rate i s ω = D.X i s ω ⬝ᵥ b s ω) {t : ℝ} (ht : 0 ≤ t) (a c : p) (i k : ι)
    (hi : ∀ j, Integrable (fun ω => D.N.value j (fun s ω => D.sole 0 j i s ω a * D.earlier 0 i k c s ω) t ω) P) :
    ∑ j, ∫ ω, D.N.value j (fun s ω => D.sole 0 j i s ω a * D.earlier 0 i k c s ω) t ω ∂P = 0 := by
  have kn : ∀ j, KnownBefore 𝓕 fun s ω => D.sole 0 j i s ω a * D.earlier 0 i k c s ω := fun j =>
    (D.sole_known 0 j i a).times (D.N.earlier_known k (D.sole_known 0 k i c))
  have h := fun j => D.N.mean_excess j (kn j) ht (hi j)
  rw [Finset.sum_congr rfl fun j _ => (h j).2.2, ← integral_finsetSum _ fun j _ => (h j).2.1]
  refine integral_eq_zero_of_ae ?_
  filter_upwards [ae_all_iff.2 fun j => (h j).1] with ω hω
  simp only [Failures.drift, Pi.zero_apply]
  rw [← integral_finsetSum _ fun j _ => hω j]
  refine integral_eq_zero_of_ae (Filter.Eventually.of_forall fun s => ?_)
  simp only [Pi.zero_apply]
  by_cases hg : D.Going 0 s ω
  · by_cases hR : i ∈ D.R s ω
    · have e := D.aalen_target (hm s ω) hg
      have e2 : ∑ j, D.N.rate j s ω * (D.X i s ω ⬝ᵥ D.g 0 j s ω) = D.N.rate i s ω := by
        rw [hm s ω i hR]
        conv_rhs => rw [← e, dotProduct_sum]
        exact Finset.sum_congr rfl fun j _ => by rw [dotProduct_smul, smul_eq_mul]
      have e3 : ∑ j, D.sole 0 j i s ω a * D.earlier 0 i k c s ω * D.N.rate j s ω =
          (∑ j, ((if i = j then 1 else 0) * D.N.rate j s ω) - ∑ j, D.N.rate j s ω * (D.X i s ω ⬝ᵥ D.g 0 j s ω)) * (D.g 0 i s ω a * D.earlier 0 i k c s ω) := by
        rw [← Finset.sum_sub_distrib, Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by rw [sole]; ring
      rw [e3, e2]; simp
    · have z : D.g 0 i s ω = 0 := by
        rw [g, if_pos hg, gain, if_neg]; exact hR
      simp [sole, z]
  · simp [D.sole_zero 0 hg]

/-- One product, by which failure is the later. -/
lemma cross_split (t : ℝ) (a c : p) (i : ι) {j k : ι} (hjk : j ≠ k) :
    ∀ᵐ ω ∂P, D.cross 0 t a c i j k ω = D.N.value j (fun s ω => D.sole 0 j i s ω a * D.earlier 0 i k c s ω) t ω +
      D.N.value k (fun s ω => D.sole 0 k i s ω c * D.earlier 0 i j a s ω) t ω ∧
      |D.N.value j (fun s ω => D.sole 0 j i s ω a * D.earlier 0 i k c s ω) t ω| ≤ |D.cross 0 t a c i j k ω| ∧
      |D.N.value k (fun s ω => D.sole 0 k i s ω c * D.earlier 0 i j a s ω) t ω| ≤ |D.cross 0 t a c i j k ω| := by
  classical
  filter_upwards [D.ae_apart] with ω hω
  by_cases h1 : ω ∈ D.N.fails j <;> by_cases h2 : ω ∈ D.N.fails k
  · -- both fail; say `cross` as a product of the two soles
    have cr : D.cross 0 t a c i j k ω = if D.N.T j ω ≤ t ∧ D.N.T k ω ≤ t then D.sole 0 j i (D.N.T j ω) ω a * D.sole 0 k i (D.N.T k ω) ω c else 0 := by
      by_cases g1 : D.Going 0 (D.N.T j ω) ω
      · by_cases g2 : D.Going 0 (D.N.T k ω) ω
        · simp only [cross, h1, h2, g1, g2, true_and, and_true, D.influence_sole 0 hω h1 g1, D.influence_sole 0 hω h2 g2]
        · simp [cross, g2, D.sole_zero 0 g2]
      · simp [cross, g1, D.sole_zero 0 g1]
    rw [cr]
    simp only [Failures.value, earlier, h1, h2, true_and]
    rcases lt_or_gt_of_ne (hω j k hjk h1 h2) with h | h
    · by_cases h3 : D.N.T k ω ≤ t
      · simp [h, h.not_gt, h3, h.le.trans h3, mul_comm]; positivity
      · simp [h.not_gt, h3]
    · by_cases h3 : D.N.T j ω ≤ t
      · simp [h, h.not_gt, h3, h.le.trans h3]; positivity
      · simp [h.not_gt, h3]
  all_goals simp [cross, Failures.value, earlier, h1, h2]

/-- Part (2) of `V(t)` in the entry `a, c`, as Theorem 1 has it for any data. -/
noncomputable def partTwo (t : ℝ) (ω : Ω) : Matrix p p ℝ :=
  ∑ s ∈ (D.times Q ω).filter (· ≤ t), ∑ u ∈ ((D.times Q ω).filter (· ≤ t)).erase s,
    ∑ i, vecMulVec (influence (D.at_ ω s) Q (D.at_ ω s).F i) (influence (D.at_ ω u) Q (D.at_ ω u).F i)

omit [IsProbabilityMeasure P] in
/-- It is made of the products for two failures. -/
lemma partTwo_eq (t : ℝ) (a c : p) : ∀ᵐ ω ∂P, D.partTwo Q t ω a c = ∑ i, ∑ j, ∑ k ∈ Finset.univ.erase j, D.cross Q t a c i j k ω := by
  classical
  filter_upwards [D.ae_apart] with ω hω
  set S := (D.times Q ω).filter (· ≤ t) with hS
  have memS : ∀ s, s ∈ S ↔ ∃ j, (ω ∈ D.N.fails j ∧ D.N.T j ω ≤ t ∧ D.Going Q (D.N.T j ω) ω) ∧ D.N.T j ω = s := fun s => by
    simp only [hS, times, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨⟨j, h1, rfl⟩, h2⟩, h3⟩; exact ⟨j, ⟨h1, h3, h2⟩, rfl⟩
    · rintro ⟨j, ⟨h1, h3, h2⟩, rfl⟩; exact ⟨⟨⟨j, h1, rfl⟩, h2⟩, h3⟩
  set J : Finset ι := Finset.univ.filter fun j => ω ∈ D.N.fails j ∧ D.N.T j ω ≤ t ∧ D.Going Q (D.N.T j ω) ω with hJ
  have memJ : ∀ j, j ∈ J ↔ ω ∈ D.N.fails j ∧ D.N.T j ω ≤ t ∧ D.Going Q (D.N.T j ω) ω := fun j => by simp [hJ]
  have SJ : S = J.image fun j => D.N.T j ω := by
    ext s; rw [memS, Finset.mem_image]; exact exists_congr fun j => by rw [memJ]
  have inj : Set.InjOn (fun j => D.N.T j ω) J := fun j hj k hk h => by
    by_contra hc
    exact hω j k hc ((memJ j).1 hj).1 ((memJ k).1 hk).1 h
  let f : ℝ → ι → p → ℝ := fun s i => influence (D.at_ ω s) Q (D.at_ ω s).F i
  have e1 : D.partTwo Q t ω a c = ∑ j ∈ J, ∑ k ∈ J.erase j, ∑ i, f (D.N.T j ω) i a * f (D.N.T k ω) i c := by
    rw [partTwo, ← hS, Matrix.sum_apply, SJ, Finset.sum_image inj]
    refine Finset.sum_congr rfl fun j hj => ?_
    have er : (J.image fun j => D.N.T j ω).erase (D.N.T j ω) = (J.erase j).image fun j => D.N.T j ω := by
      ext s
      simp only [Finset.mem_erase, Finset.mem_image]
      constructor
      · rintro ⟨h1, k, hk, rfl⟩; exact ⟨k, ⟨fun e => h1 (by rw [e]), hk⟩, rfl⟩
      · rintro ⟨k, ⟨h1, hk⟩, rfl⟩; exact ⟨fun e => h1 (inj hk hj e), k, hk, rfl⟩
    rw [er, Matrix.sum_apply, Finset.sum_image (inj.mono fun k hk => Finset.mem_of_mem_erase hk)]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Matrix.sum_apply]; rfl
  have e2 : ∀ i j k, D.cross Q t a c i j k ω = if j ∈ J ∧ k ∈ J then f (D.N.T j ω) i a * f (D.N.T k ω) i c else 0 := fun i j k => by
    rw [cross]; simp only [memJ]; rfl
  have e3 : ∀ i, ∑ j, ∑ k ∈ Finset.univ.erase j, D.cross Q t a c i j k ω = ∑ j ∈ J, ∑ k ∈ J.erase j, f (D.N.T j ω) i a * f (D.N.T k ω) i c := fun i => by
    rw [← Finset.sum_subset (Finset.subset_univ J)]
    · refine Finset.sum_congr rfl fun j hj => ?_
      rw [← Finset.sum_subset (Finset.erase_subset_erase j (Finset.subset_univ J))]
      · exact Finset.sum_congr rfl fun k hk => by rw [e2, if_pos ⟨hj, Finset.mem_of_mem_erase hk⟩]
      · intro k hk hk'
        rw [e2, if_neg]
        exact fun hc => hk' (Finset.mem_erase.2 ⟨(Finset.mem_erase.1 hk).1, hc.2⟩)
    · intro j _ hj
      exact Finset.sum_eq_zero fun k _ => by rw [e2, if_neg fun hc => hj hc.1]
  rw [e1, Finset.sum_congr rfl fun i _ => e3 i, Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_comm

/-- **Theorem 1**, the second part, of aalen_weights.rst. Where the model holds for every unit at risk, `λᵢ = Xᵢ' b`, and there is no penalty, part (2) of the
robust variance, the products of what a unit adds at two different times, has the mean 0 in every entry, if the products for two failures have means. -/
theorem aalen_cross_mean {b : ℝ → Ω → p → ℝ} (hm : ∀ s ω, ∀ i ∈ D.R s ω, D.N.rate i s ω = D.X i s ω ⬝ᵥ b s ω) {t : ℝ} (ht : 0 ≤ t) (a c : p)
    (hi : ∀ i j k, j ≠ k → Integrable (D.cross 0 t a c i j k) P) : ∫ ω, D.partTwo 0 t ω a c ∂P = 0 := by
  classical
  let A : ι → ι → ι → Ω → ℝ := fun i j k => D.N.value j (fun s ω => D.sole 0 j i s ω a * D.earlier 0 i k c s ω) t
  let B : ι → ι → ι → Ω → ℝ := fun i j k => D.N.value k (fun s ω => D.sole 0 k i s ω c * D.earlier 0 i j a s ω) t
  have kA : ∀ i j k, Measurable (A i j k) := fun i j k => D.N.value_measurable j ((D.sole_known 0 j i a).times (D.N.earlier_known k (D.sole_known 0 k i c))) ht
  have kB : ∀ i j k, Measurable (B i j k) := fun i j k => D.N.value_measurable k ((D.sole_known 0 k i c).times (D.N.earlier_known j (D.sole_known 0 j i a))) ht
  have selfA : ∀ i j, A i j j = 0 := fun i j => by
    funext ω; simp only [A, Failures.value, earlier]; split_ifs with h1 h2
    · exact absurd h2.2 (lt_irrefl _)
    · simp
    · rfl
  have selfB : ∀ i j, B i j j = 0 := fun i j => by
    funext ω; simp only [B, Failures.value, earlier]; split_ifs with h1 h2
    · exact absurd h2.2 (lt_irrefl _)
    · simp
    · rfl
  have iA : ∀ i j k, Integrable (A i j k) P := fun i j k => by
    by_cases h : j = k
    · subst h; rw [selfA]; exact integrable_zero _ _ _
    · exact (hi i j k h).mono (kA i j k).aestronglyMeasurable (by filter_upwards [D.cross_split t a c i h] with ω hω using hω.2.1)
  have iB : ∀ i j k, Integrable (B i j k) P := fun i j k => by
    by_cases h : j = k
    · subst h; rw [selfB]; exact integrable_zero _ _ _
    · exact (hi i j k h).mono (kB i j k).aestronglyMeasurable (by filter_upwards [D.cross_split t a c i h] with ω hω using hω.2.2)
  have e : (fun ω => D.partTwo 0 t ω a c) =ᵐ[P] fun ω => ∑ i, ∑ j, ∑ k, (A i j k ω + B i j k ω) := by
    have all : ∀ᵐ ω ∂P, ∀ i j k, j ≠ k → D.cross 0 t a c i j k ω = A i j k ω + B i j k ω :=
      ae_all_iff.2 fun i => ae_all_iff.2 fun j => ae_all_iff.2 fun k => by
        by_cases h : j = k
        · exact Filter.Eventually.of_forall fun ω hc => absurd h hc
        · filter_upwards [D.cross_split t a c i h] with ω hω _ using hω.1
    filter_upwards [D.partTwo_eq 0 t a c, all] with ω h1 h2
    rw [h1]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), selfA, selfB]
    simp only [Pi.zero_apply, add_zero, zero_add]
    exact Finset.sum_congr rfl fun k hk => h2 i j k (Finset.ne_of_mem_erase hk).symm
  have iAB : ∀ i j k, Integrable (fun ω => A i j k ω + B i j k ω) P := fun i j k => (iA i j k).add (iB i j k)
  rw [integral_congr_ae e, integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => iAB i j k]
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => iAB i j k,
    Finset.sum_congr rfl fun j _ => integral_finsetSum _ fun k _ => iAB i j k,
    Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => integral_add (iA i j k) (iB i j k)]
  simp only [Finset.sum_add_distrib]
  have z1 : ∑ j, ∑ k, ∫ ω, A i j k ω ∂P = 0 := by
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun k _ => D.mean_later hm ht a c i k fun j => iA i j k
  have z2 : ∑ j, ∑ k, ∫ ω, B i j k ω ∂P = 0 := Finset.sum_eq_zero fun j _ => D.mean_later hm ht c a i j fun k => iB i j k
  rw [z1, z2, add_zero]

omit [IsProbabilityMeasure P] in
/-- The robust variance of the fit is part (1) and `partTwo`: Theorem 1 for any data, along each outcome. -/
lemma robust_eq (t : ℝ) (ω : Ω) : robust (D.at_ ω) Q (D.times Q ω) t =
    ∑ s ∈ (D.times Q ω).filter (· ≤ t), squares (D.at_ ω s) Q + D.partTwo Q t ω := aalen_two_parts _ _ _ _

end Study

end Surpyval.AalenWeightsModel

#print axioms Surpyval.AalenWeightsModel.Study.aalen_cross_mean
