import Mathlib

/-!
# Failures with intensities, and the mean of the product of two sums over them

What `docs/proofs/aalen_weights.rst` needs of counting processes, from the definition of an intensity alone.

* `predictable`, `KnownBefore`: what is *known just before* a time, given what is known up to each time (`𝓕`).
* `Failures`: failures `a` (of a unit, or of a unit by a cause), each of which happens once or not at all, no two at one time, with the intensities `rate a`:
  for whatever is known just before each time, the mean of its value at the failure is the mean of its integral against the intensity.
* `products`: the identity of non-negative integrals from which the variance of a sum of such failures less what was expected of them follows.
-/

open MeasureTheory Set
open scoped ENNReal

namespace Surpyval.AalenWeightsCounting

set_option linter.unusedSectionVars false

variable {Ω : Type*} {m : MeasurableSpace Ω}

/-- What is known just before each time after 0: made of the sets "from `u` on, in the event `A`", where `A` is known at `u`. -/
def predictable (𝓕 : Filtration ℝ m) : MeasurableSpace (ℝ × Ω) :=
  MeasurableSpace.generateFrom {S | ∃ u A, 0 ≤ u ∧ MeasurableSet[𝓕 u] A ∧ S = Ioi u ×ˢ A}

/-- A quantity that changes with time and is known just before each time. -/
def KnownBefore {E : Type*} [MeasurableSpace E] (𝓕 : Filtration ℝ m) (H : ℝ → Ω → E) : Prop :=
  Measurable[predictable 𝓕] fun x : ℝ × Ω => H x.1 x.2

/-- Failures `a`, each of which happens at most once, no two of them at one time, with their intensities given the past. -/
structure Failures (𝓕 : Filtration ℝ m) (P : Measure Ω) (α : Type*) where
  /-- where the failure happens at all -/
  fails : α → Set Ω
  /-- when it does -/
  T : α → Ω → ℝ
  /-- its intensity -/
  rate : α → ℝ → Ω → ℝ
  T_pos : ∀ a, ∀ ω ∈ fails a, 0 < T a ω
  /-- whether it has happened is known at each time -/
  seen : ∀ a s, MeasurableSet[𝓕 s] (fails a ∩ {ω | T a ω ≤ s})
  /-- no two at one time -/
  apart : ∀ a b, a ≠ b → ∀ᵐ ω ∂P, ω ∈ fails a → ω ∈ fails b → T a ω ≠ T b ω
  rate_nonneg : ∀ a s ω, 0 ≤ rate a s ω
  rate_known : ∀ a, KnownBefore 𝓕 (rate a)
  /-- what makes `rate a` the intensity: the mean of what is known just before the failure is that of its integral against `rate a` -/
  intensity : ∀ a (C : ℝ → Ω → ℝ≥0∞), KnownBefore 𝓕 C →
    ∫⁻ ω in fails a, C (T a ω) ω ∂P = ∫⁻ ω, (∫⁻ s in Ioi (0 : ℝ), C s ω * ENNReal.ofReal (rate a s ω)) ∂P

/-- `f` on a set and 0 off it can be measured, over any choice of what is known. -/
lemma measurable_on {β : Type*} (mβ : MeasurableSpace β) {f : β → ℝ≥0∞} {S : Set β} (hf : Measurable f) (hS : MeasurableSet S) :
    Measurable (S.indicator f) := hf.indicator hS

section known

variable {𝓕 : Filtration ℝ m}

lemma measurableSet_from {u : ℝ} (hu : 0 ≤ u) {A : Set Ω} (hA : MeasurableSet[𝓕 u] A) :
    MeasurableSet[predictable 𝓕] (Ioi u ×ˢ A) :=
  MeasurableSpace.measurableSet_generateFrom ⟨u, A, hu, hA, rfl⟩

lemma predictable_le (𝓕 : Filtration ℝ m) : predictable 𝓕 ≤ (inferInstance : MeasurableSpace (ℝ × Ω)) := by
  refine MeasurableSpace.generateFrom_le ?_
  rintro _ ⟨u, A, -, hA, rfl⟩
  exact measurableSet_Ioi.prod (𝓕.le u A hA)

lemma KnownBefore.measurable {E : Type*} [MeasurableSpace E] {H : ℝ → Ω → E} (h : KnownBefore 𝓕 H) :
    Measurable fun x : ℝ × Ω => H x.1 x.2 := Measurable.mono h (predictable_le 𝓕) le_rfl

/-- That a time is not past `t` is known. -/
lemma measurableSet_upto {t : ℝ} (ht : 0 ≤ t) : MeasurableSet[predictable 𝓕] {x : ℝ × Ω | x.1 ≤ t} := by
  have := (measurableSet_from (𝓕 := 𝓕) ht (A := univ) MeasurableSet.univ).compl
  convert this using 1
  ext x; simp

/-- A map to the times and events is one that keeps what is known if it does for the sets that this is made of. -/
lemma measurable_to {β : Type*} [mβ : MeasurableSpace β] {f : β → ℝ × Ω}
    (h : ∀ u A, 0 ≤ u → MeasurableSet[𝓕 u] A → MeasurableSet (f ⁻¹' (Ioi u ×ˢ A))) : @Measurable β (ℝ × Ω) mβ (predictable 𝓕) f := by
  refine @measurable_generateFrom _ _ mβ _ _ ?_
  rintro _ ⟨u, A, hu, hA, rfl⟩
  exact h u A hu hA

lemma known_of {E : Type*} [MeasurableSpace E] {F : ℝ × Ω → E} (h : Measurable[predictable 𝓕] F) {H : ℝ → Ω → E}
    (e : ∀ s ω, F (s, ω) = H s ω) : KnownBefore 𝓕 H := by
  have : F = fun x : ℝ × Ω => H x.1 x.2 := funext fun x => e x.1 x.2
  rw [KnownBefore, ← this]; exact h

lemma upto_known {H : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) {t : ℝ} (ht : 0 ≤ t) :
    KnownBefore 𝓕 fun s ω => if s ≤ t then H s ω else 0 :=
  known_of (measurable_on (predictable 𝓕) hH (measurableSet_upto ht)) fun s ω => by simp [indicator]

lemma KnownBefore.at_time {E : Type*} [MeasurableSpace E] {H : ℝ → Ω → E} (h : KnownBefore 𝓕 H) (s : ℝ) : Measurable (H s) :=
  h.measurable.comp measurable_prodMk_left

lemma KnownBefore.along {E : Type*} [MeasurableSpace E] {H : ℝ → Ω → E} (h : KnownBefore 𝓕 H) (ω : Ω) : Measurable fun s => H s ω :=
  h.measurable.comp measurable_prodMk_right

end known

namespace Failures

variable {𝓕 : Filtration ℝ m} {P : Measure Ω} {α : Type*} (N : Failures 𝓕 P α)

/-- The value of `H` at the failure `a`, if that has happened by `t`. -/
noncomputable def at_ (a : α) (H : ℝ → Ω → ℝ≥0∞) (t : ℝ) (ω : Ω) : ℝ≥0∞ :=
  open Classical in if ω ∈ N.fails a ∧ N.T a ω ≤ t then H (N.T a ω) ω else 0

/-- The same if it has happened before `t`. -/
noncomputable def before (a : α) (H : ℝ → Ω → ℝ≥0∞) (t : ℝ) (ω : Ω) : ℝ≥0∞ :=
  open Classical in if ω ∈ N.fails a ∧ N.T a ω < t then H (N.T a ω) ω else 0

/-- What was expected of `H` at the failure `a` up to `t`: the integral against the intensity. -/
noncomputable def expected (a : α) (H : ℝ → Ω → ℝ≥0∞) (t : ℝ) (ω : Ω) : ℝ≥0∞ :=
  ∫⁻ s in Ioc 0 t, H s ω * ENNReal.ofReal (N.rate a s ω)

lemma region (a : α) {u : ℝ} (hu : 0 ≤ u) {A : Set Ω} (hA : MeasurableSet[𝓕 u] A) :
    MeasurableSet[predictable 𝓕] {x : ℝ × Ω | (x.2 ∈ N.fails a ∧ N.T a x.2 < x.1) ∧ u < N.T a x.2 ∧ x.2 ∈ A} := by
  have e : {x : ℝ × Ω | (x.2 ∈ N.fails a ∧ N.T a x.2 < x.1) ∧ u < N.T a x.2 ∧ x.2 ∈ A} =
      ⋃ q : {q : ℚ // u < q}, Ioi (q : ℝ) ×ˢ ((A ∩ (N.fails a ∩ {ω | N.T a ω ≤ (q : ℝ)})) \ (N.fails a ∩ {ω | N.T a ω ≤ u})) := by
    ext ⟨s, ω⟩
    simp only [mem_setOf_eq, mem_iUnion, mem_prod, mem_Ioi, mem_diff, mem_inter_iff, not_and, not_le]
    constructor
    · rintro ⟨⟨h1, h2⟩, h3, h4⟩
      obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn h2
      exact ⟨⟨q, h3.trans hq1⟩, hq2, ⟨h4, h1, hq1.le⟩, fun _ => h3⟩
    · rintro ⟨⟨q, hq⟩, h1, ⟨h2, h3, h4⟩, h5⟩
      exact ⟨⟨h3, lt_of_le_of_lt h4 h1⟩, h5 h3, h2⟩
  rw [e]
  refine MeasurableSet.iUnion fun q => ?_
  have hq : u ≤ (q : ℝ) := q.2.le
  exact measurableSet_from (hu.trans hq) (((𝓕.mono hq _ hA).inter (N.seen a _)).diff (𝓕.mono hq _ (N.seen a u)))

/-- What has happened before a time, with the value that `H` had then, is known just before that time. -/
lemma before_known (a : α) {H : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) : KnownBefore 𝓕 (N.before a H) := by
  classical
  let f : ℝ × Ω → ℝ × Ω := fun x => if x.2 ∈ N.fails a ∧ N.T a x.2 < x.1 then (N.T a x.2, x.2) else (0, x.2)
  have hf : @Measurable _ _ (predictable 𝓕) (predictable 𝓕) f := by
    refine @measurable_to _ _ _ _ (predictable 𝓕) _ fun u A hu hA => ?_
    convert N.region a hu hA using 1
    ext x
    by_cases h : x.2 ∈ N.fails a ∧ N.T a x.2 < x.1
    · simp [f, h]
    · simp [f, h, hu.not_gt]
  have hB : MeasurableSet[predictable 𝓕] {x : ℝ × Ω | x.2 ∈ N.fails a ∧ N.T a x.2 < x.1} := by
    convert N.region a le_rfl (A := univ) MeasurableSet.univ using 1
    ext x
    exact ⟨fun h => ⟨h, N.T_pos a _ h.1, trivial⟩, fun h => h.1⟩
  have := (@Measurable.comp _ _ _ (predictable 𝓕) (predictable 𝓕) _ _ _ hH hf)
  have := measurable_on (predictable 𝓕) this hB
  refine known_of this fun s ω => ?_
  by_cases h : ω ∈ N.fails a ∧ N.T a ω < s
  · simp [indicator, before, f, h]
  · simp [indicator, before, h]

/-- An integral up to a time of what is known is known just before it. -/
lemma integral_known {H : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) : KnownBefore 𝓕 fun s ω => ∫⁻ u in Ioc 0 s, H u ω := by
  classical
  let f : (ℝ × Ω) × ℝ → ℝ × Ω := fun x => if 0 < x.2 ∧ x.2 < x.1.1 then (x.2, x.1.2) else (0, x.1.2)
  have reg : ∀ u A, 0 ≤ u → MeasurableSet[𝓕 u] A →
      MeasurableSet[@Prod.instMeasurableSpace _ _ (predictable 𝓕) _] {x : (ℝ × Ω) × ℝ | u < x.2 ∧ x.2 < x.1.1 ∧ x.1.2 ∈ A} := by
    intro u A hu hA
    have e : {x : (ℝ × Ω) × ℝ | u < x.2 ∧ x.2 < x.1.1 ∧ x.1.2 ∈ A} = ⋃ q : {q : ℚ // u < q}, (Ioi (q : ℝ) ×ˢ A) ×ˢ Ioc u (q : ℝ) := by
      ext ⟨⟨s, ω⟩, v⟩
      simp only [mem_setOf_eq, mem_iUnion, mem_prod, mem_Ioi, mem_Ioc]
      constructor
      · rintro ⟨h1, h2, h3⟩
        obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn h2
        exact ⟨⟨q, h1.trans hq1⟩, ⟨hq2, h3⟩, h1, hq1.le⟩
      · rintro ⟨⟨q, hq⟩, ⟨h1, h2⟩, h3, h4⟩
        exact ⟨h3, lt_of_le_of_lt h4 h1, h2⟩
    rw [e]
    refine MeasurableSet.iUnion fun q => ?_
    exact @MeasurableSet.prod _ _ (predictable 𝓕) _ _ _ (measurableSet_from (hu.trans q.2.le) (𝓕.mono q.2.le _ hA)) measurableSet_Ioc
  have hf : @Measurable _ _ (@Prod.instMeasurableSpace _ _ (predictable 𝓕) _) (predictable 𝓕) f := by
    refine @measurable_to _ _ _ _ (@Prod.instMeasurableSpace _ _ (predictable 𝓕) _) _ fun u A hu hA => ?_
    convert reg u A hu hA using 1
    ext x
    by_cases h : 0 < x.2 ∧ x.2 < x.1.1
    · simp [f, h]
    · simp only [f, h, if_false, mem_preimage, mem_prod, mem_Ioi, hu.not_gt, false_and, mem_setOf_eq, false_iff]
      rintro ⟨h1, h2, -⟩
      exact h ⟨hu.trans_lt h1, h2⟩
  have hB : MeasurableSet[@Prod.instMeasurableSpace _ _ (predictable 𝓕) _] {x : (ℝ × Ω) × ℝ | 0 < x.2 ∧ x.2 < x.1.1} := by
    convert reg 0 univ le_rfl MeasurableSet.univ using 1
    ext x; simp
  have h1 := measurable_on (@Prod.instMeasurableSpace _ _ (predictable 𝓕) _)
    (@Measurable.comp _ _ _ (@Prod.instMeasurableSpace _ _ (predictable 𝓕) _) (predictable 𝓕) _ _ _ hH hf) hB
  have h2 := @Measurable.lintegral_prod_right' _ _ (predictable 𝓕) _ (volume : Measure ℝ) _ _ h1
  refine known_of h2 fun s ω => ?_
  change _ = ∫⁻ u in Ioc 0 s, H u ω
  rw [setLIntegral_congr Ioo_ae_eq_Ioc.symm, ← lintegral_indicator measurableSet_Ioo]
  refine lintegral_congr fun v => ?_
  by_cases h : 0 < v ∧ v < s
  · simp [indicator, f, h]
  · have h' : v ∉ Ioo 0 s := h
    simp [indicator, h, h']

lemma rate_known' (a : α) : KnownBefore 𝓕 fun s ω => ENNReal.ofReal (N.rate a s ω) :=
  @Measurable.ennreal_ofReal _ (predictable 𝓕) _ (N.rate_known a)

lemma _root_.Surpyval.AalenWeightsCounting.KnownBefore.mul {H K : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) (hK : KnownBefore 𝓕 K) :
    KnownBefore 𝓕 fun s ω => H s ω * K s ω := @Measurable.mul _ _ _ _ (predictable 𝓕) _ _ _ hH hK

lemma expected_known (a : α) {H : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) : KnownBefore 𝓕 (N.expected a H) :=
  integral_known (hH.mul (N.rate_known' a))

/-- **What an intensity is**, up to a time. -/
lemma mean_at (a : α) {H : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) {t : ℝ} (ht : 0 ≤ t) :
    ∫⁻ ω, N.at_ a H t ω ∂P = ∫⁻ ω, N.expected a H t ω ∂P := by
  classical
  have hm : MeasurableSet (N.fails a) := by
    have : N.fails a = ⋃ n : ℕ, N.fails a ∩ {ω | N.T a ω ≤ n} := by
      ext ω
      simp only [mem_iUnion, mem_inter_iff, mem_setOf_eq]
      exact ⟨fun h => (exists_nat_ge (N.T a ω)).imp fun n hn => ⟨h, hn⟩, fun ⟨_, h, _⟩ => h⟩
    rw [this]
    exact MeasurableSet.iUnion fun n => 𝓕.le _ _ (N.seen a n)
  have hC := upto_known hH ht
  have := N.intensity a _ hC
  rw [← lintegral_indicator hm] at this
  convert this using 1
  · refine lintegral_congr fun ω => ?_
    by_cases h : ω ∈ N.fails a <;> by_cases h' : N.T a ω ≤ t <;> simp [at_, indicator, h, h']
  · refine lintegral_congr fun ω => ?_
    rw [expected, ← Ioi_inter_Iic, inter_comm, ← Measure.restrict_restrict measurableSet_Iic, ← lintegral_indicator measurableSet_Iic]
    refine lintegral_congr fun s => ?_
    by_cases h : s ≤ t <;> simp [indicator, h]

/-! ### The mean of a product -/

lemma at_measurable (a : α) {H : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) {t : ℝ} (ht : 0 ≤ t) : Measurable (N.at_ a H t) := by
  classical
  have := (N.before_known a (upto_known hH ht)).at_time (t + 1)
  convert this using 1
  funext ω
  by_cases h : ω ∈ N.fails a <;> by_cases h' : N.T a ω ≤ t
  · simp [at_, before, h, h', lt_of_le_of_lt h' (lt_add_one t)]
  · simp [at_, before, h, h']
  · simp [at_, before, h]
  · simp [at_, before, h]

lemma expected_measurable (a : α) {H : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) (t : ℝ) : Measurable (N.expected a H t) :=
  (N.expected_known a hH).at_time t

/-- The product of the values at two failures that happen at one time, by `t`. -/
noncomputable def both (a b : α) (H K : ℝ → Ω → ℝ≥0∞) (t : ℝ) (ω : Ω) : ℝ≥0∞ :=
  open Classical in if (ω ∈ N.fails a ∧ ω ∈ N.fails b ∧ N.T a ω = N.T b ω) ∧ N.T a ω ≤ t then H (N.T a ω) ω * K (N.T b ω) ω else 0

lemma at_mul_at (a b : α) (H K : ℝ → Ω → ℝ≥0∞) (t : ℝ) (ω : Ω) :
    N.at_ a H t ω * N.at_ b K t ω =
      N.at_ b (fun s ω => K s ω * N.before a H s ω) t ω + N.at_ a (fun s ω => H s ω * N.before b K s ω) t ω + N.both a b H K t ω := by
  classical
  by_cases ha : ω ∈ N.fails a <;> by_cases hb : ω ∈ N.fails b
  · rcases lt_trichotomy (N.T a ω) (N.T b ω) with h | h | h
    · by_cases h1 : N.T b ω ≤ t
      · simp [at_, before, both, ha, hb, h, h1, h.le.trans h1, h.not_gt, h.ne, mul_comm]
      · simp [at_, before, both, ha, hb, h, h1, h.not_gt, h.ne]
    · by_cases h1 : N.T b ω ≤ t
      · simp [at_, before, both, ha, hb, h, h1]
      · simp [at_, before, both, ha, hb, h, h1]
    · by_cases h1 : N.T a ω ≤ t
      · simp [at_, before, both, ha, hb, h, h1, h.le.trans h1, h.not_gt, h.ne']
      · simp [at_, before, both, ha, hb, h, h1, h.not_gt, h.ne']
  all_goals simp [at_, before, both, ha, hb]

lemma split_Ioc {f : ℝ → ℝ≥0∞} {r t : ℝ} (h0 : 0 ≤ r) (h : r ≤ t) : ∫⁻ u in Ioc 0 t, f u = (∫⁻ u in Ioc 0 r, f u) + ∫⁻ u in Ioc r t, f u := by
  rw [← lintegral_union measurableSet_Ioc, Ioc_union_Ioc_eq_Ioc h0 h]
  rw [Set.disjoint_left]
  exact fun x hx hy => absurd hx.2 (not_le.2 hy.1)

lemma at_mul_expected (a b : α) {H K : ℝ → Ω → ℝ≥0∞} (hK : KnownBefore 𝓕 K) (t : ℝ) (ω : Ω) :
    N.at_ a H t ω * N.expected b K t ω =
      N.expected b (fun s ω => K s ω * N.before a H s ω) t ω + N.at_ a (fun s ω => H s ω * N.expected b K s ω) t ω := by
  classical
  have mK : Measurable fun s => K s ω * ENNReal.ofReal (N.rate b s ω) := (hK.along ω).mul ((N.rate_known' b).along ω)
  by_cases h : ω ∈ N.fails a ∧ N.T a ω ≤ t
  · have e : N.expected b (fun s ω => K s ω * N.before a H s ω) t ω =
        H (N.T a ω) ω * ∫⁻ s in Ioc (N.T a ω) t, K s ω * ENNReal.ofReal (N.rate b s ω) := by
      rw [← lintegral_const_mul _ mK, expected, split_Ioc (N.T_pos a ω h.1).le h.2]
      have z : ∫⁻ s in Ioc 0 (N.T a ω), K s ω * N.before a H s ω * ENNReal.ofReal (N.rate b s ω) = 0 := by
        rw [setLIntegral_congr_fun (g := fun _ => 0) measurableSet_Ioc, lintegral_zero]
        intro s hs
        simp [before, hs.2.not_gt]
      rw [z, zero_add]
      refine setLIntegral_congr_fun measurableSet_Ioc fun s hs => ?_
      simp only [before, h.1, hs.1, and_self, if_true]
      ring
    rw [e, at_, at_, if_pos h, if_pos h, expected, expected, split_Ioc (N.T_pos a ω h.1).le h.2]
    ring
  · have e : N.expected b (fun s ω => K s ω * N.before a H s ω) t ω = 0 := by
      rw [expected, setLIntegral_congr_fun (g := fun _ => 0) measurableSet_Ioc, lintegral_zero]
      intro s hs
      have : ¬ (ω ∈ N.fails a ∧ N.T a ω < s) := fun hc => h ⟨hc.1, hc.2.le.trans hs.2⟩
      simp [before, this]
    rw [e, at_, at_, if_neg h, if_neg h, zero_mul, zero_add]

/-- The product of two integrals up to `t`, by which of the two times is the later. -/
lemma integral_mul_integral {f g : ℝ → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) (t : ℝ) :
    (∫⁻ u in Ioc 0 t, f u) * ∫⁻ v in Ioc 0 t, g v =
      (∫⁻ u in Ioc 0 t, f u * ∫⁻ v in Ioc 0 u, g v) + ∫⁻ v in Ioc 0 t, g v * ∫⁻ u in Ioc 0 v, f u := by
  have mG : Measurable fun u : ℝ => ∫⁻ v in Ioc 0 u, g v :=
    Monotone.measurable fun u v huv => lintegral_mono_set (Ioc_subset_Ioc_right huv)
  have e1 : (∫⁻ u in Ioc 0 t, f u) * ∫⁻ v in Ioc 0 t, g v =
      ∫⁻ u in Ioc 0 t, ((f u * ∫⁻ v in Ioc 0 u, g v) + f u * ∫⁻ v in Ioc u t, g v) := by
    rw [← lintegral_mul_const _ hf]
    refine setLIntegral_congr_fun measurableSet_Ioc fun u hu => ?_
    change f u * _ = _
    rw [split_Ioc hu.1.le hu.2, mul_add]
  have mfG : Measurable fun u => f u * ∫⁻ v in Ioc 0 u, g v := hf.mul mG
  rw [e1, lintegral_add_left mfG]
  congr 1
  have e2 : ∀ u ∈ Ioc 0 t, f u * ∫⁻ v in Ioc u t, g v = ∫⁻ v in Ioc 0 t, if u < v then f u * g v else 0 := fun u hu => by
    have z : ∫⁻ v in Ioc 0 u, (if u < v then f u * g v else 0) = 0 := by
      rw [setLIntegral_congr_fun (g := fun _ => 0) measurableSet_Ioc, lintegral_zero]
      intro v hv; simp [hv.2.not_gt]
    rw [split_Ioc (f := fun v => if u < v then f u * g v else 0) hu.1.le hu.2, z, zero_add, ← lintegral_const_mul _ hg]
    exact setLIntegral_congr_fun measurableSet_Ioc fun v hv => by simp [hv.1]
  have e3 : ∀ v ∈ Ioc 0 t, g v * ∫⁻ u in Ioc 0 v, f u = ∫⁻ u in Ioc 0 t, if u < v then f u * g v else 0 := fun v hv => by
    rw [split_Ioc (f := fun u => if u < v then f u * g v else 0) hv.1.le hv.2, setLIntegral_congr_fun (s := Ioc v t) (g := fun _ => 0) measurableSet_Ioc,
      lintegral_zero, add_zero, ← lintegral_const_mul _ hf, setLIntegral_congr Ioo_ae_eq_Ioc.symm, setLIntegral_congr (Ioo_ae_eq_Ioc (a := (0 : ℝ)) (b := v)).symm]
    · exact setLIntegral_congr_fun measurableSet_Ioo fun u hu => by simp [hu.2, mul_comm]
    · intro u hu; simp [hu.1.not_gt]
  rw [setLIntegral_congr_fun measurableSet_Ioc e2, setLIntegral_congr_fun measurableSet_Ioc e3]
  refine lintegral_lintegral_swap ?_
  refine Measurable.aemeasurable (Measurable.ite (measurableSet_lt measurable_fst measurable_snd) ?_ measurable_const)
  exact (hf.comp measurable_fst).mul (hg.comp measurable_snd)

lemma expected_mul_expected (a b : α) {H K : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) (hK : KnownBefore 𝓕 K) (t : ℝ) (ω : Ω) :
    N.expected a H t ω * N.expected b K t ω =
      N.expected a (fun s ω => H s ω * N.expected b K s ω) t ω + N.expected b (fun s ω => K s ω * N.expected a H s ω) t ω := by
  have mH : Measurable fun s => H s ω * ENNReal.ofReal (N.rate a s ω) := (hH.along ω).mul ((N.rate_known' a).along ω)
  have mK : Measurable fun s => K s ω * ENNReal.ofReal (N.rate b s ω) := (hK.along ω).mul ((N.rate_known' b).along ω)
  rw [expected, expected, integral_mul_integral mH mK]
  congr 1
  · exact lintegral_congr fun s => by change _ * N.expected b K s ω = _; ring
  · exact lintegral_congr fun s => by change _ * N.expected a H s ω = _; ring

/-- **The product of two sums over failures.** For `H` and `K` known just before each time and not below 0, with `X`, `Y` their values at the failures `a` and
`b`, and `I`, `L` what was expected: the means of `X Y` and `I L` are together those of `X L` and `I Y`, and that of the product where both happen at one time. -/
theorem products (a b : α) {H K : ℝ → Ω → ℝ≥0∞} (hH : KnownBefore 𝓕 H) (hK : KnownBefore 𝓕 K) {t : ℝ} (ht : 0 ≤ t) :
    ∫⁻ ω, N.at_ a H t ω * N.at_ b K t ω ∂P + ∫⁻ ω, N.expected a H t ω * N.expected b K t ω ∂P =
      ∫⁻ ω, N.at_ a H t ω * N.expected b K t ω ∂P + ∫⁻ ω, N.expected a H t ω * N.at_ b K t ω ∂P + ∫⁻ ω, N.both a b H K t ω ∂P := by
  have k1 : KnownBefore 𝓕 fun s ω => K s ω * N.before a H s ω := hK.mul (N.before_known a hH)
  have k2 : KnownBefore 𝓕 fun s ω => H s ω * N.before b K s ω := hH.mul (N.before_known b hK)
  have k3 : KnownBefore 𝓕 fun s ω => H s ω * N.expected b K s ω := hH.mul (N.expected_known b hK)
  have k4 : KnownBefore 𝓕 fun s ω => K s ω * N.expected a H s ω := hK.mul (N.expected_known a hH)
  have e1 : ∫⁻ ω, N.at_ a H t ω * N.at_ b K t ω ∂P = ∫⁻ ω, N.expected b (fun s ω => K s ω * N.before a H s ω) t ω ∂P +
      ∫⁻ ω, N.expected a (fun s ω => H s ω * N.before b K s ω) t ω ∂P + ∫⁻ ω, N.both a b H K t ω ∂P := by
    have ms : Measurable fun ω => N.at_ b (fun s ω => K s ω * N.before a H s ω) t ω + N.at_ a (fun s ω => H s ω * N.before b K s ω) t ω :=
      (N.at_measurable b k1 ht).add (N.at_measurable a k2 ht)
    rw [lintegral_congr fun ω => N.at_mul_at a b H K t ω, lintegral_add_left ms,
      lintegral_add_left (N.at_measurable b k1 ht), N.mean_at b k1 ht, N.mean_at a k2 ht]
  have e2 : ∫⁻ ω, N.at_ a H t ω * N.expected b K t ω ∂P = ∫⁻ ω, N.expected b (fun s ω => K s ω * N.before a H s ω) t ω ∂P +
      ∫⁻ ω, N.expected a (fun s ω => H s ω * N.expected b K s ω) t ω ∂P := by
    rw [lintegral_congr fun ω => N.at_mul_expected a b hK t ω, lintegral_add_left (N.expected_measurable b k1 t), N.mean_at a k3 ht]
  have e3 : ∫⁻ ω, N.expected a H t ω * N.at_ b K t ω ∂P = ∫⁻ ω, N.expected a (fun s ω => H s ω * N.before b K s ω) t ω ∂P +
      ∫⁻ ω, N.expected b (fun s ω => K s ω * N.expected a H s ω) t ω ∂P := by
    rw [lintegral_congr fun ω => (mul_comm _ _).trans (N.at_mul_expected b a hH t ω), lintegral_add_left (N.expected_measurable a k2 t), N.mean_at b k4 ht]
  have e4 : ∫⁻ ω, N.expected a H t ω * N.expected b K t ω ∂P = ∫⁻ ω, N.expected a (fun s ω => H s ω * N.expected b K s ω) t ω ∂P +
      ∫⁻ ω, N.expected b (fun s ω => K s ω * N.expected a H s ω) t ω ∂P := by
    rw [lintegral_congr fun ω => N.expected_mul_expected a b hH hK t ω, lintegral_add_left (N.expected_measurable a k3 t)]
  rw [e1, e2, e3, e4]
  ring

/-- Two failures do not happen at one time, -/
lemma both_ne {a b : α} (hab : a ≠ b) (H K : ℝ → Ω → ℝ≥0∞) (t : ℝ) : ∫⁻ ω, N.both a b H K t ω ∂P = 0 := by
  rw [lintegral_congr_ae (g := fun _ => 0), lintegral_zero]
  filter_upwards [N.apart a b hab] with ω h
  rw [both, if_neg]
  exact fun hc => h hc.1.1 hc.1.2.1 hc.1.2.2

/-- and one does with itself. -/
lemma both_self (a : α) (H K : ℝ → Ω → ℝ≥0∞) (t : ℝ) (ω : Ω) : N.both a a H K t ω = N.at_ a (fun s ω => H s ω * K s ω) t ω := by
  classical
  by_cases h : ω ∈ N.fails a ∧ N.T a ω ≤ t
  · rw [both, at_, if_pos ⟨⟨h.1, h.1, rfl⟩, h.2⟩, if_pos h]
  · rw [both, at_, if_neg fun hc => h ⟨hc.1.1, hc.2⟩, if_neg h]

end Failures

end Surpyval.AalenWeightsCounting

#print axioms Surpyval.AalenWeightsCounting.Failures.products
