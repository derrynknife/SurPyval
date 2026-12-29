import SurpyvalProofs.AalenWeightsCurves

/-!
# The mean square error of the weighted Kaplan-Meier curve and of the incidences

**Theorems 5 (a) and 6** of `docs/proofs/aalen_weights.rst`. A `Cohort` has units at risk with weights, and failures `a` of a unit (`unit a`): of one cause (`α = ι`)
or of several (`α = ι × κ`). `share a` is `wⱼ / r`, the leverage; `km` is the weighted Kaplan-Meier curve, with ties as SurPyval has them, and `kmBefore` its value
just before a time.
-/

open MeasureTheory Set
open scoped ENNReal

namespace Surpyval.AalenWeightsCurves

open Surpyval.AalenWeightsCounting

set_option linter.unusedSectionVars false

variable {Ω : Type*} {m : MeasurableSpace Ω} {𝓕 : Filtration ℝ m} {P : Measure Ω} {α ι : Type*} [Fintype α] [DecidableEq α] [Fintype ι] [DecidableEq ι]

/-- Units at risk with weights, known just before each time, and their failures. -/
structure Cohort (𝓕 : Filtration ℝ m) (P : Measure Ω) (α ι : Type*) where
  /-- the failures and their intensities -/
  N : Failures 𝓕 P α
  /-- whose failure it is -/
  unit : α → ι
  /-- who is at risk -/
  R : ℝ → Ω → Finset ι
  /-- the weights -/
  w : ι → ℝ → Ω → ℝ
  R_known : ∀ i, MeasurableSet[predictable 𝓕] {x : ℝ × Ω | i ∈ R x.1 x.2}
  w_known : ∀ i, KnownBefore 𝓕 (w i)
  w_pos : ∀ i s ω, i ∈ R s ω → 0 < w i s ω
  /-- only units at risk fail -/
  at_risk : ∀ a s ω, unit a ∉ R s ω → N.rate a s ω = 0

namespace Cohort

variable (D : Cohort 𝓕 P α ι)

/-- The weight at risk. -/
noncomputable def risk (s : ℝ) (ω : Ω) : ℝ := ∑ i ∈ D.R s ω, D.w i s ω

/-- `wⱼ / r` for a unit at risk, 0 for another. -/
noncomputable def share (a : α) (s : ℝ) (ω : Ω) : ℝ := if D.unit a ∈ D.R s ω then D.w (D.unit a) s ω / D.risk s ω else 0

open Classical in
/-- Who fails at `s`. -/
noncomputable def failing (s : ℝ) (ω : Ω) : Finset α := Finset.univ.filter fun a => ω ∈ D.N.fails a ∧ D.N.T a ω = s

open Classical in
/-- The event times. -/
noncomputable def times (ω : Ω) : Finset ℝ := (Finset.univ.filter fun a => ω ∈ D.N.fails a).image fun a => D.N.T a ω

/-- The weighted Kaplan-Meier curve: `∏ (1 - d / r)` over the event times up to `t`. -/
noncomputable def km (t : ℝ) (ω : Ω) : ℝ := ∏ s ∈ (D.times ω).filter (· ≤ t), (1 - ∑ a ∈ D.failing s ω, D.share a s ω)

/-- Its value just before `t`. -/
noncomputable def kmBefore (t : ℝ) (ω : Ω) : ℝ := ∏ s ∈ (D.times ω).filter (· < t), (1 - ∑ a ∈ D.failing s ω, D.share a s ω)

/-- The hazard that the weighted curve is about: `∑ wᵢ λᵢ / r`. -/
noncomputable def hazard (s : ℝ) (ω : Ω) : ℝ := ∑ a, D.share a s ω * D.N.rate a s ω

/-- `S*(t) = exp (-∫ ∑ wᵢ λᵢ / r)`. -/
noncomputable def surv (t : ℝ) (ω : Ω) : ℝ := Real.exp (-cum (fun s => D.hazard s ω) t)

/-! ### Bounds, and what is known -/

lemma risk_pos {i : ι} {s : ℝ} {ω : Ω} (h : i ∈ D.R s ω) : 0 < D.risk s ω := Finset.sum_pos (fun i hi => D.w_pos i s ω hi) ⟨i, h⟩

lemma share_mem (a : α) (s : ℝ) (ω : Ω) : 0 ≤ D.share a s ω ∧ D.share a s ω ≤ 1 := by
  rw [share]; split_ifs with h
  · have r := D.risk_pos h
    refine ⟨div_nonneg (D.w_pos _ s ω h).le r.le, (div_le_one r).2 ?_⟩
    exact Finset.single_le_sum (f := fun i => D.w i s ω) (fun i hi => (D.w_pos i s ω hi).le) h
  · exact ⟨le_rfl, zero_le_one⟩

lemma risk_known : KnownBefore 𝓕 D.risk := by
  classical
  have e : D.risk = fun s ω => ∑ i, if i ∈ D.R s ω then D.w i s ω else 0 := by
    funext s ω; rw [risk, ← Finset.sum_filter]; congr 1; ext i; simp
  rw [e]
  exact KnownBefore.sum fun i _ => KnownBefore.ite (D.w_known i) (known_const 0) (D.R_known i)

lemma share_known (a : α) : KnownBefore 𝓕 (D.share a) := by
  have h : KnownBefore 𝓕 fun s ω => D.w (D.unit a) s ω / D.risk s ω :=
    ((D.w_known (D.unit a)).pair D.risk_known).map (f := fun x : ℝ × ℝ => x.1 / x.2) (measurable_fst.div measurable_snd)
  exact KnownBefore.ite h (known_const 0) (D.R_known (D.unit a))

lemma hazard_known : KnownBefore 𝓕 D.hazard := KnownBefore.sum fun a _ => (D.share_known a).times (D.N.rate_known a)

lemma hazard_nonneg (s : ℝ) (ω : Ω) : 0 ≤ D.hazard s ω := Finset.sum_nonneg fun a _ => mul_nonneg (D.share_mem a s ω).1 (D.N.rate_nonneg a s ω)

/-- An integral of what is known is known just before each time. -/
lemma cum_known {H : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) (H0 : ∀ s ω, 0 ≤ H s ω) : KnownBefore 𝓕 fun s ω => cum (fun u => H u ω) s := by
  have h := (Failures.integral_known hH.ofReal).map (f := ENNReal.toReal) ENNReal.measurable_toReal
  convert h using 1
  funext s ω
  exact integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun u => H0 u ω) (hH.along ω).aestronglyMeasurable

/-- The curve before a time as a product over the failures, where no two are at one time. -/
noncomputable def alive (s : ℝ) (ω : Ω) : ℝ := open Classical in ∏ a, (1 - if ω ∈ D.N.fails a ∧ D.N.T a ω < s then D.share a (D.N.T a ω) ω else 0)

lemma alive_known : KnownBefore 𝓕 D.alive := by
  classical
  have : ∀ S : Finset α, KnownBefore 𝓕 fun s ω => ∏ a ∈ S, (1 - if ω ∈ D.N.fails a ∧ D.N.T a ω < s then D.share a (D.N.T a ω) ω else 0) := fun S => by
    induction S using Finset.induction_on with
    | empty => simpa using known_const (𝓕 := 𝓕) (1 : ℝ)
    | insert a S ha ih =>
      simp only [Finset.prod_insert ha]
      exact KnownBefore.times ((D.N.earlier_known a (D.share_known a)).map (f := fun x => 1 - x) (measurable_const.sub measurable_id)) ih
  exact this Finset.univ

lemma alive_mem (s : ℝ) (ω : Ω) : 0 ≤ D.alive s ω ∧ D.alive s ω ≤ 1 := by
  classical
  have h : ∀ a, 0 ≤ (1 - if ω ∈ D.N.fails a ∧ D.N.T a ω < s then D.share a (D.N.T a ω) ω else 0) ∧
      (1 - if ω ∈ D.N.fails a ∧ D.N.T a ω < s then D.share a (D.N.T a ω) ω else 0) ≤ 1 := fun a => by
    split_ifs
    · have := D.share_mem a (D.N.T a ω) ω; constructor <;> linarith
    · simp
  exact ⟨Finset.prod_nonneg fun a _ => (h a).1, Finset.prod_le_one₀ (fun a _ => (h a).1) fun a _ => (h a).2⟩

/-! ### Outcomes without ties -/

/-- No two failures at one time. -/
def NoTies (ω : Ω) : Prop := ∀ a b, a ≠ b → ω ∈ D.N.fails a → ω ∈ D.N.fails b → D.N.T a ω ≠ D.N.T b ω

lemma ae_noTies : ∀ᵐ ω ∂P, D.NoTies ω := ae_all_iff.2 fun a => ae_all_iff.2 fun b => by
  by_cases h : a = b
  · exact Filter.Eventually.of_forall fun ω hc => absurd h hc
  · filter_upwards [D.N.apart a b h] with ω hω _ using hω

open Classical in
/-- Who has failed by `t`. -/
noncomputable def failed (t : ℝ) (ω : Ω) : Finset α := Finset.univ.filter fun a => ω ∈ D.N.fails a ∧ D.N.T a ω ≤ t

section path

variable {D} {ω : Ω} (hω : D.NoTies ω)
include hω

lemma failing_eq {a : α} (ha : ω ∈ D.N.fails a) : D.failing (D.N.T a ω) ω = {a} := by
  classical
  ext b
  simp only [failing, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
  constructor
  · rintro ⟨h1, h2⟩; by_contra hc; exact hω b a hc h1 ha h2
  · rintro rfl; exact ⟨ha, rfl⟩

lemma injOn : Set.InjOn (fun a => D.N.T a ω) {a | ω ∈ D.N.fails a} := fun a ha b hb h => by
  by_contra hc; exact hω a b hc ha hb h

open Classical in
lemma km_eq {q : ℝ → Prop} : ∏ s ∈ (D.times ω).filter (fun s => q s), (1 - ∑ a ∈ D.failing s ω, D.share a s ω) =
    ∏ a ∈ Finset.univ.filter (fun a => ω ∈ D.N.fails a ∧ q (D.N.T a ω)), (1 - D.share a (D.N.T a ω) ω) := by
  have e : (D.times ω).filter (fun s => q s) = (Finset.univ.filter fun a => ω ∈ D.N.fails a ∧ q (D.N.T a ω)).image fun a => D.N.T a ω := by
    ext s
    simp only [times, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨a, h1, rfl⟩, h2⟩; exact ⟨a, ⟨h1, h2⟩, rfl⟩
    · rintro ⟨a, ⟨h1, h2⟩, rfl⟩; exact ⟨⟨a, h1, rfl⟩, h2⟩
  rw [e, Finset.prod_image]
  · refine Finset.prod_congr rfl fun a ha => ?_
    rw [failing_eq hω (Finset.mem_filter.1 ha).2.1, Finset.sum_singleton]
  · intro a ha b hb h
    simp only [Finset.coe_filter, Finset.mem_univ, true_and, mem_setOf_eq] at ha hb
    exact injOn hω ha.1 hb.1 h

lemma kmBefore_eq (s : ℝ) : D.kmBefore s ω = D.alive s ω := by
  classical
  rw [kmBefore, alive]
  refine Eq.trans (by congr!) ((km_eq hω (q := fun u => u < s)).trans ((Finset.prod_filter _ _).trans (Finset.prod_congr rfl fun a _ => ?_)))
  split_ifs <;> simp

lemma mem_failed {t : ℝ} {a : α} : a ∈ D.failed t ω ↔ ω ∈ D.N.fails a ∧ D.N.T a ω ≤ t := by simp [failed]

/-- The curve up to `t`, less what each failure took off it. -/
lemma km_steps (t : ℝ) : D.km t ω = 1 - ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω := by
  classical
  have h1 : D.km t ω = ∏ a ∈ D.failed t ω, (1 - D.share a (D.N.T a ω) ω) := by
    have := km_eq hω (q := fun u => u ≤ t)
    refine Eq.trans ?_ this
    rw [km]
  rw [h1, prod_steps (D.failed t ω) (fun a => D.N.T a ω) (fun a => D.share a (D.N.T a ω) ω)
    ((injOn hω).mono fun a ha => ((mem_failed hω).1 (Finset.mem_coe.1 ha)).1)]
  congr 1
  refine Finset.sum_congr rfl fun a ha => ?_
  congr 1
  rw [← kmBefore_eq hω, kmBefore]
  have := km_eq hω (q := fun u => u < D.N.T a ω)
  refine Eq.trans ?_ (Eq.trans this.symm (by congr!))
  refine Finset.prod_congr ?_ fun _ _ => rfl
  ext b
  simp only [Finset.mem_filter, mem_failed hω, Finset.mem_univ, true_and]
  exact ⟨fun h => ⟨h.1.1, h.2⟩, fun h => ⟨⟨h.1, h.2.le.trans ((mem_failed hω).1 ha).2⟩, h.2⟩⟩

/-- Just before a time up to `t`. -/
lemma alive_steps {s t : ℝ} (hs : s ≤ t) :
    D.alive s ω = 1 - ∑ a ∈ D.failed t ω, if D.N.T a ω < s then D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω else 0 := by
  classical
  have h1 : D.alive s ω = ∏ a ∈ (D.failed t ω).filter (fun a => D.N.T a ω < s), (1 - D.share a (D.N.T a ω) ω) := by
    rw [← kmBefore_eq hω, kmBefore]
    refine Eq.trans (by congr!) ((km_eq hω (q := fun u => u < s)).trans ?_)
    refine Finset.prod_congr ?_ fun _ _ => rfl
    ext b
    simp only [Finset.mem_filter, mem_failed hω, Finset.mem_univ, true_and]
    exact ⟨fun h => ⟨⟨h.1, h.2.le.trans hs⟩, h.2⟩, fun h => ⟨h.1.1, h.2⟩⟩
  rw [h1, prod_steps _ (fun a => D.N.T a ω) (fun a => D.share a (D.N.T a ω) ω)
    ((injOn hω).mono fun a ha => ((mem_failed hω).1 (Finset.mem_filter.1 (Finset.mem_coe.1 ha)).1).1), Finset.sum_filter]
  congr 1
  refine Finset.sum_congr rfl fun a ha => ?_
  split_ifs with hc
  · congr 1
    rw [← kmBefore_eq hω, kmBefore]
    refine Eq.trans ?_ (Eq.trans (km_eq hω (q := fun u => u < D.N.T a ω)).symm (by congr!))
    refine Finset.prod_congr ?_ fun _ _ => rfl
    ext b
    simp only [Finset.mem_filter, mem_failed hω, Finset.mem_univ, true_and]
    exact ⟨fun h => ⟨h.1.1.1, h.2⟩, fun h => ⟨⟨⟨h.1, h.2.le.trans ((mem_failed hω).1 ha).2⟩, h.2.trans hc⟩, h.2⟩⟩
  · rfl

omit hω in
lemma sum_value (H : α → ℝ → Ω → ℝ) (t : ℝ) : ∑ a, D.N.value a (H a) t ω = ∑ a ∈ D.failed t ω, H a (D.N.T a ω) ω := by
  classical
  rw [failed, Finset.sum_filter]
  exact Finset.sum_congr rfl fun a _ => rfl

/-- A sum over the event times and those who fail then. -/
lemma sum_times (φ : α → ℝ → ℝ) (t : ℝ) : ∑ s ∈ (D.times ω).filter (· ≤ t), ∑ a ∈ D.failing s ω, φ a s = ∑ a ∈ D.failed t ω, φ a (D.N.T a ω) := by
  classical
  have e : (D.times ω).filter (· ≤ t) = (D.failed t ω).image fun a => D.N.T a ω := by
    ext s
    simp only [times, failed, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨a, h1, rfl⟩, h2⟩; exact ⟨a, ⟨h1, h2⟩, rfl⟩
    · rintro ⟨a, ⟨h1, h2⟩, rfl⟩; exact ⟨⟨a, h1, rfl⟩, h2⟩
  rw [e, Finset.sum_image fun a ha b hb h => injOn hω ((mem_failed hω).1 ha).1 ((mem_failed hω).1 hb).1 h]
  exact Finset.sum_congr rfl fun a ha => by rw [failing_eq hω ((mem_failed hω).1 ha).1, Finset.sum_singleton]

end path

/-! ### Theorem 5 (a) -/

variable [IsProbabilityMeasure P]

lemma ae_hazard_integrable {t : ℝ} (ht : 0 ≤ t) : ∀ᵐ ω ∂P, IntegrableOn (fun s => D.hazard s ω) (Ioc 0 t) := by
  have := fun a => D.N.ae_integrable a (D.share_known a) (c := 1) (t := t) (fun s _ ω => by
    rw [abs_of_nonneg (D.share_mem a s ω).1]; exact (D.share_mem a s ω).2) ht
  filter_upwards [ae_all_iff.2 this] with ω h
  exact integrable_finsetSum _ fun a _ => h a

/-- `e^Λ`, `Λ` the integral of a hazard `l`, times `l` can be integrated. -/
lemma exp_cum_integrable {l : ℝ → ℝ} {t : ℝ} (ht : 0 ≤ t) (hl : IntegrableOn l (Ioc 0 t)) : IntegrableOn (fun s => l s * Real.exp (cum l s)) (Ioc 0 t) := by
  obtain ⟨a, -⟩ := cum_ac ht hl
  have ac := exp_ac a
  obtain ⟨B', hB'⟩ := ac.exists_bound
  have co := ac.continuousOn
  rw [uIcc_of_le ht] at co hB'
  have e : EqOn (fun s => Real.exp (cum l s)) (fun s => Real.exp (∫ u in (0 : ℝ)..s, l u)) (Ioc 0 t) := fun s hs => by simp only [cum_eq hs.1.le]
  refine Integrable.mul_bdd (c := B') hl (((co.mono Ioc_subset_Icc_self).congr e).aestronglyMeasurable measurableSet_Ioc)
    ((ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun s hs => ?_))
  rw [cum_eq hs.1.le]; exact hB' s (Ioc_subset_Icc_self hs)

omit [IsProbabilityMeasure P] in
/-- An integral of the curve before each time and any `q`. -/
lemma integral_alive {ω : Ω} (hω : D.NoTies ω) {q : ℝ → ℝ} {t : ℝ} (hq : IntegrableOn q (Ioc 0 t)) :
    ∫ s in Ioc 0 t, D.alive s ω * q s = (∫ s in Ioc 0 t, q s) -
      ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω * ∫ s in Ioc (D.N.T a ω) t, q s := by
  rw [← integral_steps (D.failed t ω) (fun a => D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω)
    (fun a ha => ⟨D.N.T_pos a ω ((mem_failed hω).1 ha).1, ((mem_failed hω).1 ha).2⟩) hq]
  exact setIntegral_congr_fun measurableSet_Ioc fun s hs => congrArg (· * q s) (alive_steps hω hs.2)

omit [IsProbabilityMeasure P] in
/-- Along an outcome without ties `1 - Ŝ(t) / S*(t)` is what the failures give less an integral. -/
lemma ratio_path {ω : Ω} (hω : D.NoTies ω) {t : ℝ} (ht : 0 ≤ t) (hl : IntegrableOn (fun s => D.hazard s ω) (Ioc 0 t)) :
    ∑ a ∈ D.failed t ω, D.alive (D.N.T a ω) ω * Real.exp (cum (fun u => D.hazard u ω) (D.N.T a ω)) * D.share a (D.N.T a ω) ω -
      ∫ s in Ioc 0 t, D.alive s ω * (D.hazard s ω * Real.exp (cum (fun u => D.hazard u ω) s)) = 1 - D.km t ω / D.surv t ω := by
  have τ : ∀ a ∈ D.failed t ω, 0 < D.N.T a ω ∧ D.N.T a ω ≤ t := fun a ha =>
    ⟨D.N.T_pos a ω ((mem_failed hω).1 ha).1, ((mem_failed hω).1 ha).2⟩
  have e : ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω *
      ∫ s in Ioc (D.N.T a ω) t, D.hazard s ω * Real.exp (cum (fun u => D.hazard u ω) s) =
      ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω *
        (Real.exp (cum (fun u => D.hazard u ω) t) - Real.exp (cum (fun u => D.hazard u ω) (D.N.T a ω))) :=
    Finset.sum_congr rfl fun a ha => by rw [integral_exp_cum hl (τ a ha).1.le (τ a ha).2]
  rw [integral_alive D hω (exp_cum_integrable ht hl), integral_exp_cum hl le_rfl ht, e, km_steps hω, surv, Real.exp_neg, div_inv_eq_mul]
  have c0 : cum (fun u => D.hazard u ω) 0 = 0 := by simp [cum]
  rw [c0, Real.exp_zero, sub_mul, one_mul, Finset.sum_mul]
  simp only [mul_sub, Finset.sum_sub_distrib]
  have : ∑ a ∈ D.failed t ω, D.alive (D.N.T a ω) ω * Real.exp (cum (fun u => D.hazard u ω) (D.N.T a ω)) * D.share a (D.N.T a ω) ω =
      ∑ a ∈ D.failed t ω, D.share a (D.N.T a ω) ω * D.alive (D.N.T a ω) ω * Real.exp (cum (fun u => D.hazard u ω) (D.N.T a ω)) :=
    Finset.sum_congr rfl fun a _ => by ring
  rw [this]; ring

/-- **Theorem 5 (a)** of aalen_weights.rst. With bounded hazards the mean square of `Ŝ(t) / S*(t) - 1` is the mean of the sum over the failures of
`(Ŝ(s-) / S*(s))² hⱼ²`. (Where nobody is at risk `h` is 0 and `S*` stays: the theorem needs no condition on who is at risk.) -/
theorem kaplan_meier_mean_square {C t : ℝ} (ht : 0 ≤ t) (hC : ∀ a, ∀ s ∈ Ioc 0 t, ∀ ω, D.N.rate a s ω ≤ C) :
    Integrable (fun ω => (D.km t ω / D.surv t ω - 1) ^ 2) P ∧ ∫ ω, (D.km t ω / D.surv t ω - 1) ^ 2 ∂P =
      ∫ ω, ∑ s ∈ (D.times ω).filter (· ≤ t), ∑ a ∈ D.failing s ω, (D.kmBefore s ω / D.surv s ω) ^ 2 * D.share a s ω ^ 2 ∂P := by
  classical
  let H : α → ℝ → Ω → ℝ := fun a s ω => D.alive s ω * Real.exp (cum (fun u => D.hazard u ω) s) * D.share a s ω
  have kH : ∀ a, KnownBefore 𝓕 (H a) := fun a =>
    (D.alive_known.times ((cum_known D.hazard_known D.hazard_nonneg).map Real.measurable_exp)).times (D.share_known a)
  set B : ℝ := Fintype.card α * |C| with hB
  have hz : ∀ s ∈ Ioc 0 t, ∀ ω, D.hazard s ω ≤ B := fun s hs ω => by
    rw [hB, ← nsmul_eq_mul]
    refine (Finset.sum_le_card_nsmul _ _ _ fun a _ => ?_).trans_eq (by rw [Finset.card_univ])
    calc _ ≤ 1 * |C| := mul_le_mul (D.share_mem a s ω).2 ((hC a s hs ω).trans (le_abs_self C)) (D.N.rate_nonneg a s ω) zero_le_one
      _ = |C| := one_mul _
  have B0 : 0 ≤ B := by positivity
  have cb : ∀ s ∈ Ioc 0 t, ∀ ω, cum (fun u => D.hazard u ω) s ≤ B * t := fun s hs ω => by
    refine le_trans ?_ (mul_le_mul_of_nonneg_left hs.2 B0)
    rw [cum]
    have : ∫ u in Ioc 0 s, D.hazard u ω ≤ ∫ u in Ioc 0 s, B := by
      refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun u => D.hazard_nonneg u ω) (integrable_const B) ?_
      exact (ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun u hu => hz u ⟨hu.1, hu.2.trans hs.2⟩ ω)
    refine this.trans_eq ?_
    simp [hs.1.le, mul_comm]
  have bH : ∀ a, ∀ s ∈ Ioc 0 t, ∀ ω, |H a s ω| ≤ Real.exp (B * t) := fun a s hs ω => by
    have e0 := Real.exp_pos (cum (fun u => D.hazard u ω) s)
    rw [abs_of_nonneg (mul_nonneg (mul_nonneg (D.alive_mem s ω).1 e0.le) (D.share_mem a s ω).1)]
    calc _ ≤ 1 * Real.exp (B * t) * 1 := by
          refine mul_le_mul (mul_le_mul (D.alive_mem s ω).2 (Real.exp_le_exp.2 (cb s hs ω)) e0.le zero_le_one) (D.share_mem a s ω).2 (D.share_mem a s ω).1 ?_
          positivity
      _ = _ := by ring
  have iH : ∀ᵐ ω ∂P, ∀ a, IntegrableOn (fun s => H a s ω * D.N.rate a s ω) (Ioc 0 t) := ae_all_iff.2 fun a => D.N.ae_integrable a (kH a) (bH a) ht
  obtain ⟨h1, h2⟩ := D.N.mean_square kH kH bH bH ht
  -- along an outcome the error is the sum of the excesses
  have key : ∀ᵐ ω ∂P, (D.km t ω / D.surv t ω - 1) ^ 2 = (∑ a, D.N.excess a (H a) t ω) * ∑ a, D.N.excess a (H a) t ω := by
    filter_upwards [D.ae_noTies, D.ae_hazard_integrable ht, iH] with ω hω hl hi
    have dr : ∑ a, D.N.drift a (H a) t ω = ∫ s in Ioc 0 t, D.alive s ω * (D.hazard s ω * Real.exp (cum (fun u => D.hazard u ω) s)) := by
      simp only [Failures.drift]
      rw [← integral_finsetSum _ fun a _ => hi a]
      refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
      simp only [H]
      rw [hazard, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun a _ => by ring
    have ex : ∑ a, D.N.excess a (H a) t ω = 1 - D.km t ω / D.surv t ω := by
      simp only [Failures.excess, Finset.sum_sub_distrib]
      rw [sum_value, dr]
      exact D.ratio_path hω ht hl
    rw [ex]; ring
  refine ⟨h1.congr (by filter_upwards [key] with ω h using h.symm), ?_⟩
  rw [integral_congr_ae key, h2, ← integral_finsetSum _ fun a _ => D.N.value_integrable a ((kH a).times (kH a)) (c := Real.exp (B * t) * Real.exp (B * t))
    (fun s hs ω => by rw [abs_mul]; exact mul_le_mul (bH a s hs ω) (bH a s hs ω) (abs_nonneg _) (Real.exp_pos _).le) ht]
  refine integral_congr_ae ?_
  filter_upwards [D.ae_noTies] with ω hω
  rw [sum_value, sum_times hω (fun a s => (D.kmBefore s ω / D.surv s ω) ^ 2 * D.share a s ω ^ 2)]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [H, kmBefore_eq hω, surv, Real.exp_neg, div_inv_eq_mul]
  ring

end Cohort

end Surpyval.AalenWeightsCurves

#print axioms Surpyval.AalenWeightsCurves.Cohort.kaplan_meier_mean_square
