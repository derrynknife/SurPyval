import SurpyvalProofs.AalenWeightsAlgebra
import SurpyvalProofs.AalenWeightsMean

/-!
# The variance of Aalen's additive model with weights: what holds in the mean

**Theorem 1** (its second part) and **Theorem 3** of `docs/proofs/aalen_weights.rst`.

A `Study` has units whose failures have intensities given the past, no two at one time. Who is at risk, the covariates and the weights are known just before each
time. The fit stops at the first event time at which `A` has no inverse: `Study.times` are the event times before that, and `Study.g` is `gᵢ = wᵢ A⁻¹ Xᵢ` up to
there and 0 from there on. (Lean's inverse of a matrix that has none is 0, so that `g` is 0 also at a time without an inverse at which nobody fails.)
-/

open MeasureTheory Set
open Matrix hiding gram
open scoped ENNReal

namespace Surpyval.AalenWeightsModel

open Surpyval.AalenWeightsAlgebra Surpyval.AalenWeightsCounting

set_option linter.unusedSectionVars false

variable {Ω : Type*} {m : MeasurableSpace Ω} {𝓕 : Filtration ℝ m} {P : Measure Ω} {ι p : Type*} [Fintype ι] [DecidableEq ι] [Fintype p] [DecidableEq p]

/-- Units watched while they fail: who is at risk, their covariates and weights, all known just before each time. -/
structure Study (𝓕 : Filtration ℝ m) (P : Measure Ω) (ι p : Type*) where
  /-- the failures of the units and their intensities -/
  N : Failures 𝓕 P ι
  /-- who is at risk -/
  R : ℝ → Ω → Finset ι
  /-- the covariates, with a leading 1 -/
  X : ι → ℝ → Ω → p → ℝ
  /-- the weights -/
  w : ι → ℝ → Ω → ℝ
  R_known : ∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | i ∈ R x.1 x.2}
  X_known : ∀ i c, KnownBefore 𝓕 fun s ω => X i s ω c
  w_known : ∀ i, KnownBefore 𝓕 (w i)
  /-- only units at risk fail -/
  at_risk : ∀ i s ω, i ∉ R s ω → N.rate i s ω = 0

namespace Study

variable (D : Study 𝓕 P ι p) (Q : Matrix p p ℝ)

open Classical in
/-- What the page has at the time `s`. -/
noncomputable def at_ (ω : Ω) (s : ℝ) : Moment ι p where
  R := D.R s ω
  F := Finset.univ.filter fun i => ω ∈ D.N.fails i ∧ D.N.T i ω = s
  X := fun i => D.X i s ω
  w := fun i => D.w i s ω

/-- The fit has not stopped by `s`: `A` has an inverse there and at each event time before. -/
def Going (s : ℝ) (ω : Ω) : Prop :=
  IsUnit (gram (D.at_ ω s) Q) ∧ ∀ i, ω ∈ D.N.fails i → D.N.T i ω < s → IsUnit (gram (D.at_ ω (D.N.T i ω)) Q)

open Classical in
/-- The event times of the fit. -/
noncomputable def times (ω : Ω) : Finset ℝ :=
  ((Finset.univ.filter fun i => ω ∈ D.N.fails i).image fun i => D.N.T i ω).filter fun s => D.Going Q s ω

open Classical in
/-- `gᵢ`, and 0 from where the fit stops. -/
noncomputable def g (i : ι) (s : ℝ) (ω : Ω) : p → ℝ := if D.Going Q s ω then gain (D.at_ ω s) Q i else 0

/-- The estimate `B(t)`. -/
noncomputable def est (t : ℝ) (ω : Ω) : p → ℝ := ∑ s ∈ (D.times Q ω).filter (· ≤ t), stepOf (D.at_ ω s) Q (D.at_ ω s).F

/-- What it is about: `B*(t) = ∫ ∑ gᵢ λᵢ ds`. -/
noncomputable def target (t : ℝ) (ω : Ω) (c : p) : ℝ := ∑ i, ∫ s in Ioc 0 t, D.g Q i s ω c * D.N.rate i s ω

/-! ### What is known just before each time -/

lemma measurable_inv_entry (a b : p) : Measurable fun M : p → p → ℝ => (Matrix.of M)⁻¹ a b := by
  have h : (fun M : p → p → ℝ => (Matrix.of M)⁻¹ a b) = fun M => (Matrix.of M).det⁻¹ * (Matrix.of M).adjugate a b := by
    funext M; rw [Matrix.inv_def, Ring.inverse_eq_inv']; rfl
  have c : Continuous fun M : p → p → ℝ => Matrix.of M := continuous_id
  rw [h]
  exact (c.matrix_det.measurable.inv).mul (c.matrix_adjugate.matrix_elem a b).measurable

lemma gram_known (a b : p) : KnownBefore 𝓕 fun s ω => gram (D.at_ ω s) Q a b := by
  classical
  have e : (fun s ω => gram (D.at_ ω s) Q a b) = fun s ω => ∑ i, (if i ∈ D.R s ω then D.w i s ω * (D.X i s ω a * D.X i s ω b) else 0) + Q a b := by
    funext s ω
    rw [gram, Matrix.add_apply, Matrix.sum_apply, ← Finset.sum_filter]
    simp [at_, vecMulVec_apply]
  rw [e]
  refine ((KnownBefore.sum fun i _ => ?_).pair (known_const (Q a b))).map (f := fun x : ℝ × ℝ => x.1 + x.2) (measurable_fst.add measurable_snd)
  exact KnownBefore.ite ((D.w_known i).times ((D.X_known i a).times (D.X_known i b))) (known_const 0) (D.R_known i)

lemma gram_known' : KnownBefore 𝓕 fun s ω => (fun a b => gram (D.at_ ω s) Q a b : p → p → ℝ) :=
  known_pi fun a => known_pi fun b => D.gram_known Q a b

lemma gain_known (i : ι) (c : p) : KnownBefore 𝓕 fun s ω => gain (D.at_ ω s) Q i c := by
  classical
  have e : (fun s ω => gain (D.at_ ω s) Q i c) = fun s ω => if i ∈ D.R s ω then D.w i s ω * ∑ b, (gram (D.at_ ω s) Q)⁻¹ c b * D.X i s ω b else 0 := by
    funext s ω
    by_cases h : i ∈ D.R s ω <;> simp [gain, at_, h, Matrix.mulVec, dotProduct]
  rw [e]
  refine KnownBefore.ite ((D.w_known i).times (KnownBefore.sum fun b _ => KnownBefore.times ?_ (D.X_known i b))) (known_const 0) (D.R_known i)
  exact (D.gram_known' Q).map (measurable_inv_entry c b)

lemma unit_known : MeasurableSet[predictable 𝓕] {x : ℝ × Ω | IsUnit (gram (D.at_ x.2 x.1) Q)} := by
  have c : Continuous fun M : p → p → ℝ => Matrix.of M := continuous_id
  have h : KnownBefore 𝓕 fun s ω => (gram (D.at_ ω s) Q).det := (D.gram_known' Q).map (f := fun M => (Matrix.of M).det) c.matrix_det.measurable
  have := h (measurableSet_singleton (0 : ℝ)).compl
  convert this using 1
  ext x
  simp [Matrix.isUnit_iff_isUnit_det]

lemma going_known : MeasurableSet[predictable 𝓕] {x : ℝ × Ω | D.Going Q x.1 x.2} := by
  classical
  have e : {x : ℝ × Ω | D.Going Q x.1 x.2} = {x : ℝ × Ω | IsUnit (gram (D.at_ x.2 x.1) Q)} ∩
      ⋂ i, {x : ℝ × Ω | (if x.2 ∈ D.N.fails i ∧ D.N.T i x.2 < x.1 then (if IsUnit (gram (D.at_ x.2 (D.N.T i x.2)) Q) then (0 : ℝ) else 1) else 0) = 0} := by
    ext x
    simp only [mem_setOf_eq, mem_inter_iff, mem_iInter, Going]
    refine and_congr_right fun _ => forall_congr' fun i => ?_
    by_cases h1 : x.2 ∈ D.N.fails i <;> by_cases h2 : D.N.T i x.2 < x.1 <;> by_cases h3 : IsUnit (gram (D.at_ x.2 (D.N.T i x.2)) Q) <;> simp [h1, h2, h3]
  rw [e]
  refine @MeasurableSet.inter _ (predictable 𝓕) _ _ (D.unit_known Q) (@MeasurableSet.iInter _ _ (predictable 𝓕) _ _ fun i => ?_)
  have := D.N.earlier_known i (H := fun s ω => if IsUnit (gram (D.at_ ω s) Q) then (0 : ℝ) else 1) (KnownBefore.ite (known_const 0) (known_const 1) (D.unit_known Q))
  exact this (measurableSet_singleton (0 : ℝ))

lemma g_known (i : ι) (c : p) : KnownBefore 𝓕 fun s ω => D.g Q i s ω c := by
  classical
  have e : (fun s ω => D.g Q i s ω c) = fun s ω => if D.Going Q s ω then gain (D.at_ ω s) Q i c else 0 := by
    funext s ω; by_cases h : D.Going Q s ω <;> simp [g, h]
  rw [e]
  exact KnownBefore.ite (D.gain_known Q i c) (known_const 0) (D.going_known Q)

/-- Whether a failure would be set aside is known just before each time. -/
lemma aside_known (i : ι) : MeasurableSet[predictable 𝓕] {x : ℝ × Ω | 1 / 2 < leverage (D.at_ x.2 x.1) Q i} := by
  have : KnownBefore 𝓕 fun s ω => leverage (D.at_ ω s) Q i := by
    simp only [leverage, dotProduct]
    exact KnownBefore.sum fun c _ => (D.X_known i c).times (D.gain_known Q i c)
  have h := this (measurableSet_Ioi (a := (1 / 2 : ℝ)))
  convert h using 1
  rfl

/-! ### Sums over the event times -/

open Classical in
/-- A sum over the event times and the units that fail then is one over the units. -/
lemma sum_events (φ : ι → ℝ → Ω → ℝ) (t : ℝ) (ω : Ω) :
    ∑ s ∈ (D.times Q ω).filter (· ≤ t), ∑ i ∈ (D.at_ ω s).F, φ i s ω = ∑ i, D.N.value i (fun s ω => if D.Going Q s ω then φ i s ω else 0) t ω := by
  have e : ∀ i, D.N.value i (fun s ω => if D.Going Q s ω then φ i s ω else 0) t ω =
      ∑ s ∈ (D.times Q ω).filter (· ≤ t), if ω ∈ D.N.fails i ∧ D.N.T i ω = s then φ i s ω else 0 := fun i => by
    by_cases h : ω ∈ D.N.fails i ∧ D.N.T i ω ≤ t ∧ D.Going Q (D.N.T i ω) ω
    · obtain ⟨h1, h2, h3⟩ := h
      rw [Finset.sum_eq_single (D.N.T i ω)]
      · simp [Failures.value, h1, h2, h3]
      · intro s _ hs; rw [if_neg]; exact fun hc => hs hc.2.symm
      · intro hn
        refine absurd ?_ hn
        simp only [times, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
        exact ⟨⟨⟨i, h1, rfl⟩, h3⟩, h2⟩
    · rw [Finset.sum_eq_zero]
      · rw [Failures.value]
        split_ifs with a b
        · exact absurd ⟨a.1, a.2, b⟩ h
        · rfl
        · rfl
      · intro s hs
        rw [if_neg]
        rintro ⟨a, rfl⟩
        obtain ⟨b, c⟩ := Finset.mem_filter.1 hs
        exact h ⟨a, c, (Finset.mem_filter.1 b).2⟩
  rw [Finset.sum_congr rfl fun i _ => e i, Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [at_, Finset.sum_filter]

open Classical in
/-- The same for some of the failures. -/
lemma sum_some (q : ι → ℝ → Ω → Prop) (φ : ι → ℝ → Ω → ℝ) (t : ℝ) (ω : Ω) :
    ∑ s ∈ (D.times Q ω).filter (· ≤ t), ∑ i ∈ (D.at_ ω s).F.filter (fun i => q i s ω), φ i s ω =
      ∑ i, D.N.value i (fun s ω => if D.Going Q s ω then (if q i s ω then φ i s ω else 0) else 0) t ω := by
  rw [← D.sum_events Q (fun i s ω => if q i s ω then φ i s ω else 0)]
  exact Finset.sum_congr rfl fun s _ => Finset.sum_filter _ _

lemma est_eq (t : ℝ) (ω : Ω) (c : p) : D.est Q t ω c = ∑ i, D.N.value i (fun s ω => D.g Q i s ω c) t ω := by
  classical
  rw [est, Finset.sum_apply]
  simp only [stepOf, Finset.sum_apply]
  rw [D.sum_events Q (fun i s ω => gain (D.at_ ω s) Q i c)]
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1; funext s ω
  by_cases h : D.Going Q s ω <;> simp [g, h]

/-! ### Theorem 3 -/

/-- The part of the estimate that the failures `q` make, and of what it is about: with `D = 1` those that are set aside, with `1 - D` the others. -/
noncomputable def estOf (q : ι → ℝ → Ω → Prop) (t : ℝ) (ω : Ω) (c : p) : ℝ :=
  open Classical in ∑ s ∈ (D.times Q ω).filter (· ≤ t), ∑ i ∈ (D.at_ ω s).F.filter (fun i => q i s ω), gain (D.at_ ω s) Q i c

@[inherit_doc estOf]
noncomputable def targetOf (q : ι → ℝ → Ω → Prop) (t : ℝ) (ω : Ω) (c : p) : ℝ :=
  open Classical in ∑ i, ∫ s in Ioc 0 t, (if q i s ω then D.g Q i s ω c else 0) * D.N.rate i s ω

/-- The counts: `∑ gᵢ gᵢ' dNᵢ` over the failures `q`. -/
noncomputable def countsOf (q : ι → ℝ → Ω → Prop) (t : ℝ) (ω : Ω) : Matrix p p ℝ :=
  open Classical in ∑ s ∈ (D.times Q ω).filter (· ≤ t), ∑ i ∈ (D.at_ ω s).F.filter (fun i => q i s ω), vecMulVec (gain (D.at_ ω s) Q i) (gain (D.at_ ω s) Q i)

variable [IsProbabilityMeasure P]

/-- The heart of Theorem 3, for two sets of failures `q` and `r`, known just before each time: the mean of the product of the two errors is that of the counts of
the failures in both. -/
lemma mean_of_counts {q r : ι → ℝ → Ω → Prop} (hq : ∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | q i x.1 x.2})
    (hr : ∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | r i x.1 x.2}) {c t : ℝ} (ht : 0 ≤ t) (hg : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω a, |D.g Q i s ω a| ≤ c) (a b : p) :
    Integrable (fun ω => (D.estOf Q q t ω a - D.targetOf Q q t ω a) * (D.estOf Q r t ω b - D.targetOf Q r t ω b)) P ∧
      ∫ ω, (D.estOf Q q t ω a - D.targetOf Q q t ω a) * (D.estOf Q r t ω b - D.targetOf Q r t ω b) ∂P =
        ∫ ω, D.countsOf Q (fun i s ω => q i s ω ∧ r i s ω) t ω a b ∂P := by
  classical
  have ex : ∀ (q : ι → ℝ → Ω → Prop) ω a, D.estOf Q q t ω a - D.targetOf Q q t ω a =
      ∑ i, D.N.excess i (fun s ω => if q i s ω then D.g Q i s ω a else 0) t ω := fun q ω a => by
    simp only [Failures.excess, Finset.sum_sub_distrib]
    congr 1
    rw [estOf, D.sum_some Q q (fun i s ω => gain (D.at_ ω s) Q i a)]
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1; funext s ω
    by_cases h : D.Going Q s ω <;> simp [g, h]
  have kn : ∀ {q : ι → ℝ → Ω → Prop}, (∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | q i x.1 x.2}) → ∀ a i,
      KnownBefore 𝓕 fun s ω => if q i s ω then D.g Q i s ω a else 0 := fun hq a i => KnownBefore.ite (D.g_known Q i a) (known_const 0) (hq i)
  have bd : ∀ (q : ι → ℝ → Ω → Prop) (a : p) i, ∀ s ∈ Ioc 0 t, ∀ ω, |if q i s ω then D.g Q i s ω a else 0| ≤ c := fun q a i s hs ω => by
    split_ifs
    · exact hg i s hs ω a
    · rw [abs_zero]; exact (abs_nonneg _).trans (hg i s hs ω a)
  obtain ⟨h1, h2⟩ := D.N.mean_square (kn hq a) (kn hr b) (bd q a) (bd r b) ht
  simp only [ex]
  refine ⟨h1, h2.trans ?_⟩
  have iv : ∀ i, Integrable (fun ω => D.N.value i (fun s ω => (if q i s ω then D.g Q i s ω a else 0) * if r i s ω then D.g Q i s ω b else 0) t ω) P := fun i => by
    have := (D.N.excess_products i i (kn hq a i) (kn hr b i) (bd q a i) (bd r b i) ht)
    exact D.N.value_integrable i ((kn hq a i).times (kn hr b i)) (c := c * c) (fun s hs ω => by
      rw [abs_mul]; exact mul_le_mul (bd q a i s hs ω) (bd r b i s hs ω) (abs_nonneg _) ((abs_nonneg _).trans (bd q a i s hs ω))) ht
  rw [← integral_finsetSum _ fun i _ => iv i]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
  simp only [countsOf, Matrix.sum_apply]
  refine Eq.trans ?_ ((D.sum_some Q (fun i s ω => q i s ω ∧ r i s ω) (fun i s ω => vecMulVec (gain (D.at_ ω s) Q i) (gain (D.at_ ω s) Q i) a b) t ω).symm.trans
    (by congr!))
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1; funext s ω
  by_cases h : D.Going Q s ω <;> by_cases h1 : q i s ω <;> by_cases h2 : r i s ω <;> simp [g, h, h1, h2, vecMulVec_apply]

/-- **Theorem 3** of aalen_weights.rst. With bounded `gᵢ` the mean square of `B - B*` is the mean of the counts `∑ gᵢ gᵢ' dNᵢ`, entry by entry. -/
theorem aalen_mean {c t : ℝ} (ht : 0 ≤ t) (hg : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω a, |D.g Q i s ω a| ≤ c) (a b : p) :
    Integrable (fun ω => (D.est Q t ω a - D.target Q t ω a) * (D.est Q t ω b - D.target Q t ω b)) P ∧
      ∫ ω, (D.est Q t ω a - D.target Q t ω a) * (D.est Q t ω b - D.target Q t ω b) ∂P =
        ∫ ω, (∑ s ∈ (D.times Q ω).filter (· ≤ t), counts (D.at_ ω s) Q) a b ∂P := by
  classical
  have h := D.mean_of_counts Q (q := fun _ _ _ => True) (r := fun _ _ _ => True) (fun i => by simp) (fun i => by simp) ht hg a b
  have e1 : ∀ ω a, D.estOf Q (fun _ _ _ => True) t ω a = D.est Q t ω a := fun ω a => by simp [estOf, est, stepOf, Finset.sum_apply]
  have e2 : ∀ ω a, D.targetOf Q (fun _ _ _ => True) t ω a = D.target Q t ω a := fun ω a => by simp [targetOf, target]
  have e3 : ∀ ω, D.countsOf Q (fun _ _ _ => True ∧ True) t ω = ∑ s ∈ (D.times Q ω).filter (· ≤ t), counts (D.at_ ω s) Q := fun ω => by simp [countsOf, counts]
  simpa only [e1, e2, e3] using h

/-- **Theorem 3** of aalen_weights.rst, the last part. The error is that of the failures that are set aside and that of the others. The mean of the squares of each is
that of its own counts, and that of their products is 0, so that the mean squares add up. The counts of those set aside are the second sum of the variance
(`variance` of `AalenWeightsAlgebra.lean`), so this has exactly the mean that it stands for. -/
theorem aalen_mean_parts {c t : ℝ} (ht : 0 ≤ t) (hg : ∀ i, ∀ s ∈ Ioc 0 t, ∀ ω a, |D.g Q i s ω a| ≤ c) (a b : p) :
    let far := fun i s ω => 1 / 2 < leverage (D.at_ ω s) Q i
    let near := fun i s ω => ¬ 1 / 2 < leverage (D.at_ ω s) Q i
    (∀ᵐ ω ∂P, D.est Q t ω a - D.target Q t ω a = (D.estOf Q far t ω a - D.targetOf Q far t ω a) + (D.estOf Q near t ω a - D.targetOf Q near t ω a)) ∧
    ∫ ω, (D.estOf Q far t ω a - D.targetOf Q far t ω a) * (D.estOf Q far t ω b - D.targetOf Q far t ω b) ∂P =
      ∫ ω, (∑ s ∈ (D.times Q ω).filter (· ≤ t), ∑ i ∈ aside (D.at_ ω s) Q, vecMulVec (gain (D.at_ ω s) Q i) (gain (D.at_ ω s) Q i)) a b ∂P ∧
    ∫ ω, (D.estOf Q near t ω a - D.targetOf Q near t ω a) * (D.estOf Q near t ω b - D.targetOf Q near t ω b) ∂P =
      ∫ ω, (∑ s ∈ (D.times Q ω).filter (· ≤ t), ∑ i ∈ kept (D.at_ ω s) Q, vecMulVec (gain (D.at_ ω s) Q i) (gain (D.at_ ω s) Q i)) a b ∂P ∧
    ∫ ω, (D.estOf Q far t ω a - D.targetOf Q far t ω a) * (D.estOf Q near t ω b - D.targetOf Q near t ω b) ∂P = 0 ∧
    ∫ ω, (D.est Q t ω a - D.target Q t ω a) * (D.est Q t ω b - D.target Q t ω b) ∂P =
      ∫ ω, (D.estOf Q far t ω a - D.targetOf Q far t ω a) * (D.estOf Q far t ω b - D.targetOf Q far t ω b) ∂P +
        ∫ ω, (D.estOf Q near t ω a - D.targetOf Q near t ω a) * (D.estOf Q near t ω b - D.targetOf Q near t ω b) ∂P := by
  classical
  intro far near
  have kf : ∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | far i x.1 x.2} := fun i => D.aside_known Q i
  have kn : ∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | near i x.1 x.2} := fun i => @MeasurableSet.compl _ _ (predictable 𝓕) (D.aside_known Q i)
  have ff := D.mean_of_counts Q kf kf ht hg a b
  have nn := D.mean_of_counts Q kn kn ht hg a b
  have fn := D.mean_of_counts Q kf kn ht hg a b
  have ta : ∀ ω a, (∀ i, IntegrableOn (fun s => D.g Q i s ω a * D.N.rate i s ω) (Ioc 0 t)) → D.target Q t ω a = D.targetOf Q far t ω a + D.targetOf Q near t ω a := by
    intro ω a h
    rw [target, targetOf, targetOf, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have cutI : ∀ q : ι → ℝ → Ω → Prop, (∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | q i x.1 x.2}) →
        IntegrableOn (fun s => (if q i s ω then D.g Q i s ω a else 0) * D.N.rate i s ω) (Ioc 0 t) := fun q hq => by
      have ms : MeasurableSet {s : ℝ | q i s ω} := (predictable_le 𝓕 _ (hq i)).preimage measurable_prodMk_right
      refine (Integrable.indicator (h i) ms).congr (Filter.Eventually.of_forall fun s => ?_)
      by_cases hs : q i s ω <;> simp [indicator, hs]
    rw [← integral_add (cutI far kf) (cutI near kn)]
    refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
    by_cases hs : far i s ω
    · have : ¬ near i s ω := not_not.2 hs
      simp [hs, this]
    · have : near i s ω := hs
      simp [hs, this]
  have es : ∀ ω a, D.est Q t ω a = D.estOf Q far t ω a + D.estOf Q near t ω a := fun ω a => by
    rw [est, Finset.sum_apply, estOf, estOf, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [stepOf, Finset.sum_apply]
    rw [← Finset.sum_filter_add_sum_filter_not _ (fun i => far i s ω)]
    congr 1
    congr!
  have ai : ∀ a, ∀ᵐ ω ∂P, ∀ i, IntegrableOn (fun s => D.g Q i s ω a * D.N.rate i s ω) (Ioc 0 t) := fun a =>
    ae_all_iff.2 fun i => D.N.ae_integrable i (D.g_known Q i a) (fun s hs ω => hg i s hs ω a) ht
  have z : ∀ q r : ι → ℝ → Ω → Prop, (∀ i s ω, ¬ (q i s ω ∧ r i s ω)) → ∀ ω, D.countsOf Q (fun i s ω => q i s ω ∧ r i s ω) t ω = 0 := fun q r h ω => by
    simp [countsOf, h]
  have cr : ∫ ω, (D.estOf Q far t ω a - D.targetOf Q far t ω a) * (D.estOf Q near t ω b - D.targetOf Q near t ω b) ∂P = 0 := by
    rw [fn.2]; simp [z far near fun i s ω h => h.2 h.1]
  have nf := D.mean_of_counts Q kn kf ht hg a b
  have cr' : ∫ ω, (D.estOf Q near t ω a - D.targetOf Q near t ω a) * (D.estOf Q far t ω b - D.targetOf Q far t ω b) ∂P = 0 := by
    rw [nf.2]; simp [z near far fun i s ω h => h.1 h.2]
  refine ⟨?_, ?_, ?_, cr, ?_⟩
  · filter_upwards [ai a] with ω h
    rw [es, ta ω a h]; ring
  · rw [ff.2]; simp only [and_self, countsOf, aside]; congr!
  · rw [nn.2]; simp only [and_self, countsOf, kept]; congr!
  · have e : (fun ω => (D.est Q t ω a - D.target Q t ω a) * (D.est Q t ω b - D.target Q t ω b)) =ᵐ[P] fun ω =>
        (D.estOf Q far t ω a - D.targetOf Q far t ω a) * (D.estOf Q far t ω b - D.targetOf Q far t ω b) +
        (D.estOf Q near t ω a - D.targetOf Q near t ω a) * (D.estOf Q near t ω b - D.targetOf Q near t ω b) +
        ((D.estOf Q far t ω a - D.targetOf Q far t ω a) * (D.estOf Q near t ω b - D.targetOf Q near t ω b) +
        (D.estOf Q near t ω a - D.targetOf Q near t ω a) * (D.estOf Q far t ω b - D.targetOf Q far t ω b)) := by
      filter_upwards [ai a, ai b] with ω h1 h2
      rw [es, es, ta ω a h1, ta ω b h2]; ring
    have s1 := ff.1.add nn.1
    have s2 := fn.1.add nf.1
    rw [integral_congr_ae e, integral_two ff.1 nn.1 fn.1 nf.1, cr, cr', add_zero, add_zero]

/-- The parenthesis of Theorem 3: where the model holds for every unit at risk, `λᵢ = Xᵢ' b`, and there is no penalty, `dB* = b ds` as long as the fit goes on. -/
theorem aalen_target {s : ℝ} {ω : Ω} {b : p → ℝ} (hm : ∀ i ∈ D.R s ω, D.N.rate i s ω = D.X i s ω ⬝ᵥ b) (h : D.Going 0 s ω) :
    ∑ i, D.N.rate i s ω • D.g 0 i s ω = b := by
  refine solve_unique h.1 ?_
  rw [Matrix.mulVec_sum, gram_mulVec, ← Finset.sum_subset (Finset.subset_univ (D.R s ω))]
  · refine Finset.sum_congr rfl fun i hi => ?_
    have hi' : i ∈ (D.at_ ω s).R := hi
    rw [mulVec_smul, g, if_pos h, gram_gain h.1 hi', smul_smul, hm i hi, mul_comm]; rfl
  · intro i _ hi
    rw [D.at_risk i s ω hi, zero_smul, mulVec_zero]

end Study

end Surpyval.AalenWeightsModel

#print axioms Surpyval.AalenWeightsModel.Study.aalen_mean
#print axioms Surpyval.AalenWeightsModel.Study.aalen_mean_parts
#print axioms Surpyval.AalenWeightsModel.Study.aalen_target
