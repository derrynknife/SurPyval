import SurpyvalProofs.AalenWeightsCounting

/-!
# The mean square of a sum over failures, less what was expected of it

With real numbers instead of those of `AalenWeightsCounting.lean`: `N.excess a H t` is the value of `H` at the failure `a` if that is by `t`, less the integral of
`H` against its intensity up to `t` (`∫ H dM` on the page).

* `mean_excess`: its mean is 0, where that of the value exists.
* `excess_products`: for bounded `H` and `K` the mean of the product of two of them is 0 for two failures, and that of `H K` at the failure for one.
* `mean_square`: what follows for a sum over all failures.
-/

open MeasureTheory Set
open scoped ENNReal

namespace Surpyval.AalenWeightsCounting

set_option linter.unusedSectionVars false

variable {Ω : Type*} {m : MeasurableSpace Ω} {𝓕 : Filtration ℝ m} {P : Measure Ω} {α : Type*}

lemma measurable_on' {β : Type*} (mβ : MeasurableSpace β) {f : β → ℝ} {S : Set β} (hf : Measurable f) (hS : MeasurableSet S) :
    Measurable (S.indicator f) := hf.indicator hS

lemma measurable_ite' {β : Type*} (mβ : MeasurableSpace β) {f g : β → ℝ} {q : β → Prop} [DecidablePred q] (hf : Measurable f) (hg : Measurable g)
    (hq : MeasurableSet {x | q x}) : Measurable fun x => if q x then f x else g x := Measurable.ite hq hf hg

lemma measurable_pair' {β E F : Type*} (mβ : MeasurableSpace β) [MeasurableSpace E] [MeasurableSpace F] {f : β → E} {g : β → F} (hf : Measurable f)
    (hg : Measurable g) : Measurable fun x => (f x, g x) := hf.prodMk hg

lemma integral_four {f g h k : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P) (hh : Integrable h P) (hk : Integrable k P) :
    ∫ ω, (f ω - g ω - h ω + k ω) ∂P = ∫ ω, f ω ∂P - ∫ ω, g ω ∂P - ∫ ω, h ω ∂P + ∫ ω, k ω ∂P := by
  have e1 : Integrable (fun ω => f ω - g ω) P := hf.sub hg
  have e2 : Integrable (fun ω => f ω - g ω - h ω) P := e1.sub hh
  rw [integral_add e2 hk, integral_sub e1 hh, integral_sub hf hg]

lemma integral_four' {f g h k : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P) (hh : Integrable h P) (hk : Integrable k P) :
    ∫ ω, (f ω + g ω - (h ω + k ω)) ∂P = ∫ ω, f ω ∂P + ∫ ω, g ω ∂P - (∫ ω, h ω ∂P + ∫ ω, k ω ∂P) := by
  have e1 : Integrable (fun ω => f ω + g ω) P := hf.add hg
  have e2 : Integrable (fun ω => h ω + k ω) P := hh.add hk
  rw [integral_sub e1 e2, integral_add hf hg, integral_add hh hk]

lemma integral_two {f g h k : Ω → ℝ} (hf : Integrable f P) (hg : Integrable g P) (hh : Integrable h P) (hk : Integrable k P) :
    ∫ ω, (f ω + g ω + (h ω + k ω)) ∂P = ∫ ω, f ω ∂P + ∫ ω, g ω ∂P + (∫ ω, h ω ∂P + ∫ ω, k ω ∂P) := by
  have e1 : Integrable (fun ω => f ω + g ω) P := hf.add hg
  have e2 : Integrable (fun ω => h ω + k ω) P := hh.add hk
  rw [integral_add e1 e2, integral_add hf hg, integral_add hh hk]

lemma KnownBefore.ofReal {H : ℝ → Ω → ℝ} (h : KnownBefore 𝓕 H) : KnownBefore 𝓕 fun s ω => ENNReal.ofReal (H s ω) :=
  @Measurable.ennreal_ofReal _ (predictable 𝓕) _ h

lemma KnownBefore.map {E F : Type*} [MeasurableSpace E] [MeasurableSpace F] {H : ℝ → Ω → E} (h : KnownBefore 𝓕 H) {f : E → F} (hf : Measurable f) :
    KnownBefore 𝓕 fun s ω => f (H s ω) := @Measurable.comp _ _ _ (predictable 𝓕) _ _ _ _ hf h

lemma KnownBefore.pair {E F : Type*} [MeasurableSpace E] [MeasurableSpace F] {H : ℝ → Ω → E} {K : ℝ → Ω → F} (h : KnownBefore 𝓕 H) (k : KnownBefore 𝓕 K) :
    KnownBefore 𝓕 fun s ω => (H s ω, K s ω) := measurable_pair' (predictable 𝓕) h k

lemma KnownBefore.times {H K : ℝ → Ω → ℝ} (h : KnownBefore 𝓕 H) (k : KnownBefore 𝓕 K) : KnownBefore 𝓕 fun s ω => H s ω * K s ω :=
  (h.pair k).map (f := fun x : ℝ × ℝ => x.1 * x.2) (measurable_fst.mul measurable_snd)

lemma KnownBefore.ite {H K : ℝ → Ω → ℝ} (h : KnownBefore 𝓕 H) (k : KnownBefore 𝓕 K) {q : ℝ → Ω → Prop} [∀ s ω, Decidable (q s ω)]
    (hq : MeasurableSet[predictable 𝓕] {x : ℝ × Ω | q x.1 x.2}) : KnownBefore 𝓕 fun s ω => if q s ω then H s ω else K s ω :=
  measurable_ite' (predictable 𝓕) h k hq

lemma known_const {E : Type*} [MeasurableSpace E] (c : E) : KnownBefore 𝓕 fun (_ : ℝ) (_ : Ω) => c := @measurable_const _ _ _ (predictable 𝓕) _

lemma KnownBefore.sum {κ : Type*} {S : Finset κ} {H : κ → ℝ → Ω → ℝ} (h : ∀ i ∈ S, KnownBefore 𝓕 (H i)) : KnownBefore 𝓕 fun s ω => ∑ i ∈ S, H i s ω := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using known_const (𝓕 := 𝓕) (0 : ℝ)
  | insert a S ha ih =>
    simp only [Finset.sum_insert ha]
    exact ((h a (Finset.mem_insert_self _ _)).pair (ih fun i hi => h i (Finset.mem_insert_of_mem hi))).map (f := fun x : ℝ × ℝ => x.1 + x.2)
      (measurable_fst.add measurable_snd)

lemma known_pi {κ : Type*} [Countable κ] {E : κ → Type*} [∀ i, MeasurableSpace (E i)] {H : ℝ → Ω → ∀ i, E i} (h : ∀ i, KnownBefore 𝓕 fun s ω => H s ω i) :
    KnownBefore 𝓕 H := @measurable_pi_lambda _ _ _ (predictable 𝓕) _ _ h

namespace Failures

variable (N : Failures 𝓕 P α)

/-- The value of `H` at the failure `a`, if that has happened by `t`. -/
noncomputable def value (a : α) (H : ℝ → Ω → ℝ) (t : ℝ) (ω : Ω) : ℝ :=
  open Classical in if ω ∈ N.fails a ∧ N.T a ω ≤ t then H (N.T a ω) ω else 0

/-- What was expected of it: the integral of `H` against the intensity, up to `t`. -/
noncomputable def drift (a : α) (H : ℝ → Ω → ℝ) (t : ℝ) (ω : Ω) : ℝ := ∫ s in Ioc 0 t, H s ω * N.rate a s ω

/-- The one less the other: `∫ H dM` up to `t`, with `M = N - ∫ rate`. -/
noncomputable def excess (a : α) (H : ℝ → Ω → ℝ) (t : ℝ) (ω : Ω) : ℝ := N.value a H t ω - N.drift a H t ω

/-! ### Values not below 0 -/

lemma value_eq (a : α) {H : ℝ → Ω → ℝ} (h0 : ∀ s ω, 0 ≤ H s ω) (t : ℝ) (ω : Ω) :
    N.value a H t ω = (N.at_ a (fun s ω => ENNReal.ofReal (H s ω)) t ω).toReal := by
  classical
  by_cases h : ω ∈ N.fails a ∧ N.T a ω ≤ t
  · rw [value, at_, if_pos h, if_pos h, ENNReal.toReal_ofReal (h0 _ _)]
  · rw [value, at_, if_neg h, if_neg h, ENNReal.toReal_zero]

lemma drift_eq (a : α) {H : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) (h0 : ∀ s ω, 0 ≤ H s ω) (t : ℝ) (ω : Ω) :
    N.drift a H t ω = (N.expected a (fun s ω => ENNReal.ofReal (H s ω)) t ω).toReal := by
  rw [drift, integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun s => mul_nonneg (h0 s ω) (N.rate_nonneg a s ω))
    ((hH.along ω).mul ((N.rate_known a).along ω)).aestronglyMeasurable, expected]
  congr 1
  exact lintegral_congr fun s => ENNReal.ofReal_mul (h0 s ω)

variable [IsProbabilityMeasure P]

lemma at_le_const (a : α) {H : ℝ → Ω → ℝ≥0∞} {c : ℝ≥0∞} (hc : ∀ s ω, H s ω ≤ c) (t : ℝ) (ω : Ω) : N.at_ a H t ω ≤ c := by
  classical
  rw [at_]; split_ifs
  · exact hc _ _
  · exact zero_le

lemma expected_le_const (a : α) {H : ℝ → Ω → ℝ≥0∞} {c : ℝ≥0∞} (hc : ∀ s ω, H s ω ≤ c) (t : ℝ) (ω : Ω) :
    N.expected a H t ω ≤ c * N.expected a (fun _ _ => 1) t ω := by
  rw [expected, expected, ← lintegral_const_mul _ (by simpa using (N.rate_known' a).along ω)]
  exact lintegral_mono fun s => by rw [one_mul]; exact mul_le_mul_left (hc s ω) _

lemma one_known : KnownBefore 𝓕 fun (_ : ℝ) (_ : Ω) => (1 : ℝ≥0∞) := @measurable_const _ _ _ (predictable 𝓕) _

lemma mean_total_le (a : α) {t : ℝ} (ht : 0 ≤ t) : ∫⁻ ω, N.expected a (fun _ _ => 1) t ω ∂P ≤ 1 := by
  rw [← N.mean_at a one_known ht]
  exact (lintegral_mono fun ω => N.at_le_const a (fun _ _ => le_rfl) t ω).trans (by simp)

/-- The integral of the intensity has a square with a mean, as the failure happens once at most. -/
lemma mean_square_le (a : α) {t : ℝ} (ht : 0 ≤ t) : ∫⁻ ω, N.expected a (fun _ _ => 1) t ω * N.expected a (fun _ _ => 1) t ω ∂P ≤ 2 := by
  have k : KnownBefore 𝓕 fun s ω => 1 * N.expected a (fun _ _ => 1) s ω := one_known.mul (N.expected_known a one_known)
  rw [lintegral_congr fun ω => N.expected_mul_expected a a one_known one_known t ω, lintegral_add_left (N.expected_measurable a k t), ← N.mean_at a k ht]
  have : ∫⁻ ω, N.at_ a (fun s ω => 1 * N.expected a (fun _ _ => 1) s ω) t ω ∂P ≤ 1 := by
    refine (lintegral_mono fun ω => ?_).trans (N.mean_total_le a ht)
    classical
    rw [at_]; split_ifs with h
    · rw [one_mul]; exact lintegral_mono_set (Ioc_subset_Ioc_right h.2)
    · exact zero_le
  calc _ ≤ (1 : ℝ≥0∞) + 1 := add_le_add this this
    _ = 2 := one_add_one_eq_two

lemma mean_cross_ne_top (a b : α) {t : ℝ} (ht : 0 ≤ t) : ∫⁻ ω, N.expected a (fun _ _ => 1) t ω * N.expected b (fun _ _ => 1) t ω ∂P ≠ ∞ := by
  refine ne_top_of_le_ne_top (b := 2 + 2) (by simp) ?_
  refine le_trans ?_ (add_le_add (N.mean_square_le a ht) (N.mean_square_le b ht))
  have k : Measurable fun ω => N.expected a (fun _ _ => 1) t ω * N.expected a (fun _ _ => 1) t ω :=
    (N.expected_measurable a one_known t).mul (N.expected_measurable a one_known t)
  rw [← lintegral_add_left k]
  refine lintegral_mono fun ω => ?_
  rcases le_total (N.expected a (fun _ _ => 1) t ω) (N.expected b (fun _ _ => 1) t ω) with h | h
  · exact (mul_le_mul_left h _).trans le_add_self
  · exact (mul_le_mul_right h _).trans le_self_add

section bounded

variable {H K : ℝ → Ω → ℝ≥0∞} {c : ℝ≥0∞} {t : ℝ}

lemma finite_at_at (a b : α) (hc : c ≠ ∞) (cH : ∀ s ω, H s ω ≤ c) (cK : ∀ s ω, K s ω ≤ c) :
    ∫⁻ ω, N.at_ a H t ω * N.at_ b K t ω ∂P ≠ ∞ :=
  ne_top_of_le_ne_top (ENNReal.mul_ne_top hc hc)
    ((lintegral_mono fun ω => mul_le_mul' (N.at_le_const a cH t ω) (N.at_le_const b cK t ω)).trans (by simp))

lemma finite_at_expected (a b : α) (ht : 0 ≤ t) (hc : c ≠ ∞) (cH : ∀ s ω, H s ω ≤ c) (cK : ∀ s ω, K s ω ≤ c) :
    ∫⁻ ω, N.at_ a H t ω * N.expected b K t ω ∂P ≠ ∞ := by
  refine ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.mul_ne_top hc hc) (ne_top_of_le_ne_top ENNReal.one_ne_top (N.mean_total_le b ht))) ?_
  rw [← lintegral_const_mul _ (N.expected_measurable b one_known t)]
  refine lintegral_mono fun ω => ?_
  rw [mul_assoc]
  exact mul_le_mul' (N.at_le_const a cH t ω) (N.expected_le_const b cK t ω)

lemma finite_expected_expected (a b : α) (ht : 0 ≤ t) (hc : c ≠ ∞) (cH : ∀ s ω, H s ω ≤ c) (cK : ∀ s ω, K s ω ≤ c) :
    ∫⁻ ω, N.expected a H t ω * N.expected b K t ω ∂P ≠ ∞ := by
  refine ne_top_of_le_ne_top (ENNReal.mul_ne_top (ENNReal.mul_ne_top hc hc) (N.mean_cross_ne_top a b ht)) ?_
  have k : Measurable fun ω => N.expected a (fun _ _ => 1) t ω * N.expected b (fun _ _ => 1) t ω :=
    (N.expected_measurable a one_known t).mul (N.expected_measurable b one_known t)
  rw [← lintegral_const_mul _ k]
  refine lintegral_mono fun ω => (mul_le_mul' (N.expected_le_const a cH t ω) (N.expected_le_const b cK t ω)).trans_eq ?_
  ring

end bounded

open Classical in
/-- For bounded `H, K` not below 0 the mean of the product of two excesses is 0 for two failures, and that of `H K` at the failure for one. -/
lemma products_nonneg (a b : α) {H K : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) (hK : KnownBefore 𝓕 K) (H0 : ∀ s ω, 0 ≤ H s ω) (K0 : ∀ s ω, 0 ≤ K s ω)
    {c : ℝ} (cH : ∀ s ω, H s ω ≤ c) (cK : ∀ s ω, K s ω ≤ c) {t : ℝ} (ht : 0 ≤ t) :
    Integrable (fun ω => N.excess a H t ω * N.excess b K t ω) P ∧
      ∫ ω, N.excess a H t ω * N.excess b K t ω ∂P = if a = b then ∫ ω, N.value a (fun s ω => H s ω * K s ω) t ω ∂P else 0 := by
  set H' := fun s ω => ENNReal.ofReal (H s ω) with hH'
  set K' := fun s ω => ENNReal.ofReal (K s ω) with hK'
  have kH : KnownBefore 𝓕 H' := hH.ofReal
  have kK : KnownBefore 𝓕 K' := hK.ofReal
  have bH : ∀ s ω, H' s ω ≤ ENNReal.ofReal c := fun s ω => ENNReal.ofReal_le_ofReal (cH s ω)
  have bK : ∀ s ω, K' s ω ≤ ENNReal.ofReal c := fun s ω => ENNReal.ofReal_le_ofReal (cK s ω)
  have f1 := N.finite_at_at (t := t) a b ENNReal.ofReal_ne_top bH bK
  have f2 := N.finite_at_expected a b ht ENNReal.ofReal_ne_top bH bK
  have f3 := N.finite_at_expected b a ht ENNReal.ofReal_ne_top bK bH
  simp_rw [mul_comm (N.at_ b K' t _)] at f3
  have f4 := N.finite_expected_expected a b ht ENNReal.ofReal_ne_top bH bK
  have m1 : Measurable fun ω => N.at_ a H' t ω * N.at_ b K' t ω := (N.at_measurable a kH ht).mul (N.at_measurable b kK ht)
  have m2 : Measurable fun ω => N.at_ a H' t ω * N.expected b K' t ω := (N.at_measurable a kH ht).mul (N.expected_measurable b kK t)
  have m3 : Measurable fun ω => N.expected a H' t ω * N.at_ b K' t ω := (N.expected_measurable a kH t).mul (N.at_measurable b kK ht)
  have m4 : Measurable fun ω => N.expected a H' t ω * N.expected b K' t ω := (N.expected_measurable a kH t).mul (N.expected_measurable b kK t)
  have i1 := integrable_toReal_of_lintegral_ne_top m1.aemeasurable f1
  have i2 := integrable_toReal_of_lintegral_ne_top m2.aemeasurable f2
  have i3 := integrable_toReal_of_lintegral_ne_top m3.aemeasurable f3
  have i4 := integrable_toReal_of_lintegral_ne_top m4.aemeasurable f4
  have e : (fun ω => N.excess a H t ω * N.excess b K t ω) = fun ω => (N.at_ a H' t ω * N.at_ b K' t ω).toReal + (N.expected a H' t ω * N.expected b K' t ω).toReal -
      ((N.at_ a H' t ω * N.expected b K' t ω).toReal + (N.expected a H' t ω * N.at_ b K' t ω).toReal) := by
    funext ω
    rw [excess, excess, N.value_eq a H0, N.value_eq b K0, N.drift_eq a hH H0, N.drift_eq b hK K0]
    simp only [ENNReal.toReal_mul]
    ring
  have key := N.products a b kH kK ht
  have fD : ∫⁻ ω, N.both a b H' K' t ω ∂P ≠ ∞ := by
    refine ne_top_of_le_ne_top (ENNReal.add_ne_top.2 ⟨f1, f4⟩) ?_
    rw [key]; exact le_add_self
  have key' := congrArg ENNReal.toReal key
  rw [ENNReal.toReal_add f1 f4, ENNReal.toReal_add (ENNReal.add_ne_top.2 ⟨f2, f3⟩) fD, ENNReal.toReal_add f2 f3] at key'
  refine ⟨e ▸ (i1.add i4).sub (i2.add i3), ?_⟩
  rw [e, integral_four' i1 i4 i2 i3, integral_toReal m1.aemeasurable (ae_lt_top m1 f1),
    integral_toReal m2.aemeasurable (ae_lt_top m2 f2), integral_toReal m3.aemeasurable (ae_lt_top m3 f3), integral_toReal m4.aemeasurable (ae_lt_top m4 f4), key',
    add_sub_cancel_left]
  split_ifs with h
  · subst h
    have k : KnownBefore 𝓕 fun s ω => H' s ω * K' s ω := kH.mul kK
    have e2 : ∀ ω, N.value a (fun s ω => H s ω * K s ω) t ω = (N.at_ a (fun s ω => H' s ω * K' s ω) t ω).toReal := fun ω => by
      rw [N.value_eq a fun s ω => mul_nonneg (H0 s ω) (K0 s ω)]
      congr 2; funext s ω; exact ENNReal.ofReal_mul (H0 s ω)
    rw [lintegral_congr fun ω => N.both_self a H' K' t ω, integral_congr_ae (Filter.Eventually.of_forall e2),
      integral_toReal (N.at_measurable a k ht).aemeasurable]
    refine Filter.Eventually.of_forall fun ω => lt_of_le_of_lt (N.at_le_const a (c := ENNReal.ofReal c * ENNReal.ofReal c) (fun s ω => mul_le_mul' (bH s ω) (bK s ω)) t ω) ?_
    exact ENNReal.mul_lt_top ENNReal.ofReal_lt_top ENNReal.ofReal_lt_top
  · rw [N.both_ne h, ENNReal.toReal_zero]

omit [IsProbabilityMeasure P] in
/-- What has happened before a time, with the value then, is known just before it. -/
lemma earlier_known (a : α) {H : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) :
    KnownBefore 𝓕 fun s ω => open Classical in if ω ∈ N.fails a ∧ N.T a ω < s then H (N.T a ω) ω else 0 := by
  classical
  have h1 := N.before_known a hH.ofReal
  have h2 := N.before_known a (hH.map (f := fun x => -x) measurable_neg).ofReal
  have := (h1.pair h2).map (f := fun x : ℝ≥0∞ × ℝ≥0∞ => x.1.toReal - x.2.toReal) (measurable_fst.ennreal_toReal.sub measurable_snd.ennreal_toReal)
  convert this using 1
  funext s ω
  simp only [before]
  split_ifs with h
  · rcases le_total 0 (H (N.T a ω) ω) with h | h
    · rw [ENNReal.toReal_ofReal h, ENNReal.ofReal_of_nonpos (by linarith)]; simp
    · rw [ENNReal.toReal_ofReal (by linarith : 0 ≤ -H (N.T a ω) ω), ENNReal.ofReal_of_nonpos h]; simp
  · simp

/-! ### Any bounded values -/

lemma ae_rate_integrable (a : α) {t : ℝ} (ht : 0 ≤ t) : ∀ᵐ ω ∂P, IntegrableOn (fun s => N.rate a s ω) (Ioc 0 t) := by
  have h : ∫⁻ ω, N.expected a (fun _ _ => 1) t ω ∂P ≠ ∞ := ne_top_of_le_ne_top ENNReal.one_ne_top (N.mean_total_le a ht)
  filter_upwards [ae_lt_top (N.expected_measurable a one_known t) h] with ω hω
  refine ⟨((N.rate_known a).along ω).aestronglyMeasurable, ?_⟩
  rw [hasFiniteIntegral_iff_norm]
  refine lt_of_le_of_lt (le_of_eq ?_) hω
  exact lintegral_congr fun s => by rw [one_mul, Real.norm_of_nonneg (N.rate_nonneg a s ω)]

lemma ae_integrable (a : α) {H : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) {c t : ℝ} (cH : ∀ s ∈ Ioc 0 t, ∀ ω, |H s ω| ≤ c) (ht : 0 ≤ t) :
    ∀ᵐ ω ∂P, IntegrableOn (fun s => H s ω * N.rate a s ω) (Ioc 0 t) := by
  filter_upwards [N.ae_rate_integrable a ht] with ω h
  exact h.bdd_mul (c := c) (hH.along ω).aestronglyMeasurable
    ((ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun s hs => by rw [Real.norm_eq_abs]; exact cH s hs ω))

lemma value_add (a : α) (H K : ℝ → Ω → ℝ) (x y : ℝ) (t : ℝ) (ω : Ω) :
    N.value a (fun s ω => x * H s ω + y * K s ω) t ω = x * N.value a H t ω + y * N.value a K t ω := by
  classical
  simp only [value]; split_ifs <;> ring

lemma excess_add (a : α) {H K : ℝ → Ω → ℝ} (x y : ℝ) {t : ℝ} {ω : Ω} (iH : IntegrableOn (fun s => H s ω * N.rate a s ω) (Ioc 0 t))
    (iK : IntegrableOn (fun s => K s ω * N.rate a s ω) (Ioc 0 t)) :
    N.excess a (fun s ω => x * H s ω + y * K s ω) t ω = x * N.excess a H t ω + y * N.excess a K t ω := by
  have : N.drift a (fun s ω => x * H s ω + y * K s ω) t ω = x * N.drift a H t ω + y * N.drift a K t ω := by
    rw [drift, drift, drift, ← integral_const_mul, ← integral_const_mul, ← integral_add (iH.const_mul x) (iK.const_mul y)]
    exact integral_congr_ae (Filter.Eventually.of_forall fun s => by ring)
  rw [excess, excess, excess, this, value_add]; ring

lemma excess_congr (a : α) {H K : ℝ → Ω → ℝ} {t : ℝ} (h : ∀ s ∈ Ioc 0 t, ∀ ω, H s ω = K s ω) (ω : Ω) :
    N.excess a H t ω = N.excess a K t ω ∧ N.value a H t ω = N.value a K t ω := by
  classical
  have v : N.value a H t ω = N.value a K t ω := by
    rw [value, value]; split_ifs with hc
    · exact h _ ⟨N.T_pos a ω hc.1, hc.2⟩ ω
    · rfl
  refine ⟨?_, v⟩
  rw [excess, excess, v, drift, drift, setIntegral_congr_fun measurableSet_Ioc fun s hs => by rw [h s hs ω]]

/-- `H` on the times after 0 up to `t`, and 0 elsewhere. -/
noncomputable def cut (t : ℝ) (H : ℝ → Ω → ℝ) (s : ℝ) (ω : Ω) : ℝ := open Classical in if 0 < s ∧ s ≤ t then H s ω else 0

lemma cut_known {H : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) {t : ℝ} (ht : 0 ≤ t) : KnownBefore 𝓕 (cut t H) := by
  classical
  have h1 : MeasurableSet[predictable 𝓕] {x : ℝ × Ω | 0 < x.1 ∧ x.1 ≤ t} := by
    have := (measurableSet_from (𝓕 := 𝓕) le_rfl (A := univ) MeasurableSet.univ)
    have := @MeasurableSet.inter _ (predictable 𝓕) _ _ this (measurableSet_upto ht)
    convert this using 1
    ext x; simp
  have := measurable_on' (predictable 𝓕) hH h1
  exact known_of this fun s ω => by simp [indicator, cut]

open Classical in
/-- **The mean of the product of two excesses**, for `H` and `K` known just before each time and bounded up to `t`: 0 for two failures, and for one that of
`H K` at the failure. -/
theorem excess_products (a b : α) {H K : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) (hK : KnownBefore 𝓕 K) {c t : ℝ} (cH : ∀ s ∈ Ioc 0 t, ∀ ω, |H s ω| ≤ c)
    (cK : ∀ s ∈ Ioc 0 t, ∀ ω, |K s ω| ≤ c) (ht : 0 ≤ t) :
    Integrable (fun ω => N.excess a H t ω * N.excess b K t ω) P ∧
      ∫ ω, N.excess a H t ω * N.excess b K t ω ∂P = if a = b then ∫ ω, N.value a (fun s ω => H s ω * K s ω) t ω ∂P else 0 := by
  -- the parts above and below 0, cut to the times up to `t`
  let p : (ℝ → Ω → ℝ) → ℝ → Ω → ℝ := fun G s ω => max (cut t G s ω) 0
  let n : (ℝ → Ω → ℝ) → ℝ → Ω → ℝ := fun G s ω => max (-cut t G s ω) 0
  have p0 : ∀ G s ω, 0 ≤ p G s ω := fun G s ω => le_max_right _ _
  have n0 : ∀ G s ω, 0 ≤ n G s ω := fun G s ω => le_max_right _ _
  have kp : ∀ {G}, KnownBefore 𝓕 G → KnownBefore 𝓕 (p G) := fun h => (cut_known h ht).map (f := fun x => max x 0) (measurable_id.max measurable_const)
  have kn : ∀ {G}, KnownBefore 𝓕 G → KnownBefore 𝓕 (n G) := fun h => (cut_known h ht).map (f := fun x => max (-x) 0) (measurable_neg.max measurable_const)
  have bc : ∀ {G : ℝ → Ω → ℝ}, (∀ s ∈ Ioc 0 t, ∀ ω, |G s ω| ≤ c) → ∀ s ω, |cut t G s ω| ≤ max c 0 := fun {G} h s ω => by
    rw [cut]; split_ifs with hs
    · exact (h s hs ω).trans (le_max_left _ _)
    · simp
  have bp : ∀ {G : ℝ → Ω → ℝ}, (∀ s ∈ Ioc 0 t, ∀ ω, |G s ω| ≤ c) → ∀ s ω, p G s ω ≤ max c 0 := fun h s ω =>
    max_le ((le_abs_self _).trans (bc h s ω)) (le_max_right _ _)
  have bn : ∀ {G : ℝ → Ω → ℝ}, (∀ s ∈ Ioc 0 t, ∀ ω, |G s ω| ≤ c) → ∀ s ω, n G s ω ≤ max c 0 := fun h s ω =>
    max_le ((neg_le_abs _).trans (bc h s ω)) (le_max_right _ _)
  have dec : ∀ G : ℝ → Ω → ℝ, ∀ s ∈ Ioc 0 t, ∀ ω, G s ω = 1 * p G s ω + (-1) * n G s ω := fun G s hs ω => by
    have : cut t G s ω = G s ω := if_pos hs
    simp only [p, n, this]
    rcases le_total 0 (G s ω) with h | h
    · rw [max_eq_left h, max_eq_right (by linarith)]; ring
    · rw [max_eq_right h, max_eq_left (by linarith)]; ring
  have split : ∀ (d : α) {G : ℝ → Ω → ℝ}, KnownBefore 𝓕 G → (∀ s ∈ Ioc 0 t, ∀ ω, |G s ω| ≤ c) →
      ∀ᵐ ω ∂P, N.excess d G t ω = N.excess d (p G) t ω - N.excess d (n G) t ω := fun d {G} h hc => by
    filter_upwards [N.ae_integrable d (kp h) (c := max c 0) (fun s _ ω => by rw [abs_of_nonneg (p0 G s ω)]; exact bp hc s ω) ht,
      N.ae_integrable d (kn h) (c := max c 0) (fun s _ ω => by rw [abs_of_nonneg (n0 G s ω)]; exact bn hc s ω) ht] with ω i1 i2
    rw [(N.excess_congr d (dec G) ω).1, N.excess_add d 1 (-1) i1 i2]; ring
  obtain ⟨i1, e1⟩ := N.products_nonneg a b (kp hH) (kp hK) (p0 H) (p0 K) (bp cH) (bp cK) ht
  obtain ⟨i2, e2⟩ := N.products_nonneg a b (kp hH) (kn hK) (p0 H) (n0 K) (bp cH) (bn cK) ht
  obtain ⟨i3, e3⟩ := N.products_nonneg a b (kn hH) (kp hK) (n0 H) (p0 K) (bn cH) (bp cK) ht
  obtain ⟨i4, e4⟩ := N.products_nonneg a b (kn hH) (kn hK) (n0 H) (n0 K) (bn cH) (bn cK) ht
  have e : (fun ω => N.excess a H t ω * N.excess b K t ω) =ᵐ[P] fun ω => N.excess a (p H) t ω * N.excess b (p K) t ω - N.excess a (p H) t ω * N.excess b (n K) t ω -
      N.excess a (n H) t ω * N.excess b (p K) t ω + N.excess a (n H) t ω * N.excess b (n K) t ω := by
    filter_upwards [split a hH cH, split b hK cK] with ω h1 h2
    rw [h1, h2]; ring
  refine ⟨(((i1.sub i2).sub i3).add i4).congr e.symm, ?_⟩
  rw [integral_congr_ae e, integral_four i1 i2 i3 i4, e1, e2, e3, e4]
  split_ifs with h
  · have iv : ∀ {F G : ℝ → Ω → ℝ}, KnownBefore 𝓕 F → KnownBefore 𝓕 G → (∀ s ω, 0 ≤ F s ω) → (∀ s ω, 0 ≤ G s ω) → (∀ s ω, F s ω ≤ max c 0) →
        (∀ s ω, G s ω ≤ max c 0) → Integrable (fun ω => N.value a (fun s ω => F s ω * G s ω) t ω) P := fun {F G} kF kG F0 G0 bF bG => by
      have k : KnownBefore 𝓕 fun s ω => ENNReal.ofReal (F s ω * G s ω) := (kF.times kG).ofReal
      have := integrable_toReal_of_lintegral_ne_top (μ := P) (N.at_measurable a k ht).aemeasurable
        (ne_top_of_le_ne_top (b := ENNReal.ofReal (max c 0 * max c 0)) ENNReal.ofReal_ne_top
          ((lintegral_mono fun ω => N.at_le_const a (fun s ω => ENNReal.ofReal_le_ofReal (mul_le_mul (bF s ω) (bG s ω) (G0 s ω) (le_max_right _ _))) t ω).trans (by simp)))
      exact this.congr (Filter.Eventually.of_forall fun ω => (N.value_eq a (fun s ω => mul_nonneg (F0 s ω) (G0 s ω)) t ω).symm)
    have j1 := iv (kp hH) (kp hK) (p0 H) (p0 K) (bp cH) (bp cK)
    have j2 := iv (kp hH) (kn hK) (p0 H) (n0 K) (bp cH) (bn cK)
    have j3 := iv (kn hH) (kp hK) (n0 H) (p0 K) (bn cH) (bp cK)
    have j4 := iv (kn hH) (kn hK) (n0 H) (n0 K) (bn cH) (bn cK)
    rw [← integral_four j1 j2 j3 j4]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only [value]
    split_ifs with hc
    · have hs : N.T a ω ∈ Ioc 0 t := ⟨N.T_pos a ω hc.1, hc.2⟩
      simp only [dec H _ hs, dec K _ hs]; ring
    · ring
  · ring

lemma value_measurable (a : α) {H : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) {t : ℝ} (ht : 0 ≤ t) : Measurable (N.value a H t) := by
  classical
  have := (N.earlier_known a (cut_known hH ht)).at_time (t + 1)
  convert this using 1
  funext ω
  by_cases h : ω ∈ N.fails a <;> by_cases h' : N.T a ω ≤ t
  · simp [value, cut, h, h', N.T_pos a ω h, lt_of_le_of_lt h' (lt_add_one t)]
  · simp [value, cut, h, h']
  · simp [value, h]
  · simp [value, h]

/-- A bounded value has a mean. -/
lemma value_integrable (a : α) {H : ℝ → Ω → ℝ} (hH : KnownBefore 𝓕 H) {c t : ℝ} (cH : ∀ s ∈ Ioc 0 t, ∀ ω, |H s ω| ≤ c) (ht : 0 ≤ t) :
    Integrable (fun ω => N.value a H t ω) P := by
  classical
  refine Integrable.of_bound (C := max c 0) (N.value_measurable a hH ht).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_)
  rw [Real.norm_eq_abs, value]; split_ifs with h
  · exact (cH _ ⟨N.T_pos a ω h.1, h.2⟩ ω).trans (le_max_left _ _)
  · simp

/-! ### The mean of one excess -/

/-- **The mean of the value at a failure is that of what was expected**, for any `C` known just before each time, wherever the first exists. -/
theorem mean_excess (a : α) {C : ℝ → Ω → ℝ} (hC : KnownBefore 𝓕 C) {t : ℝ} (ht : 0 ≤ t) (hi : Integrable (fun ω => N.value a C t ω) P) :
    (∀ᵐ ω ∂P, IntegrableOn (fun s => C s ω * N.rate a s ω) (Ioc 0 t)) ∧ Integrable (fun ω => N.drift a C t ω) P ∧
      ∫ ω, N.value a C t ω ∂P = ∫ ω, N.drift a C t ω ∂P := by
  classical
  let p : ℝ → Ω → ℝ := fun s ω => max (C s ω) 0
  let n : ℝ → Ω → ℝ := fun s ω => max (-C s ω) 0
  have p0 : ∀ s ω, 0 ≤ p s ω := fun s ω => le_max_right _ _
  have n0 : ∀ s ω, 0 ≤ n s ω := fun s ω => le_max_right _ _
  have kp : KnownBefore 𝓕 p := hC.map (f := fun x => max x 0) (measurable_id.max measurable_const)
  have kn : KnownBefore 𝓕 n := hC.map (f := fun x => max (-x) 0) (measurable_neg.max measurable_const)
  have dec : ∀ s ω, C s ω = p s ω - n s ω := fun s ω => by
    simp only [p, n]
    rcases le_total 0 (C s ω) with h | h
    · rw [max_eq_left h, max_eq_right (by linarith)]; ring
    · rw [max_eq_right h, max_eq_left (by linarith)]; ring
  -- a part not below 0 whose value is at most that of `|C|`
  have part : ∀ G : ℝ → Ω → ℝ, KnownBefore 𝓕 G → (∀ s ω, 0 ≤ G s ω) → (∀ s ω, G s ω ≤ |C s ω|) →
      (∀ᵐ ω ∂P, IntegrableOn (fun s => G s ω * N.rate a s ω) (Ioc 0 t)) ∧ Integrable (fun ω => N.drift a G t ω) P ∧
        Integrable (fun ω => N.value a G t ω) P ∧ ∫ ω, N.value a G t ω ∂P = ∫ ω, N.drift a G t ω ∂P := fun G kG G0 Gle => by
    have mv := N.at_measurable a kG.ofReal ht
    have md := N.expected_measurable a kG.ofReal t
    have fv : ∫⁻ ω, N.at_ a (fun s ω => ENNReal.ofReal (G s ω)) t ω ∂P ≠ ∞ := by
      refine ne_top_of_le_ne_top hi.hasFiniteIntegral.ne (lintegral_mono fun ω => ?_)
      simp only [at_, value]; split_ifs
      · rw [Real.enorm_eq_ofReal_abs]; exact ENNReal.ofReal_le_ofReal (Gle _ _)
      · exact zero_le
    have fd := (N.mean_at a kG.ofReal ht) ▸ fv
    have av := ae_lt_top mv fv
    have ad := ae_lt_top md fd
    refine ⟨?_, ?_, ?_, ?_⟩
    · filter_upwards [ad] with ω hω
      refine ⟨((kG.along ω).mul ((N.rate_known a).along ω)).aestronglyMeasurable, ?_⟩
      rw [hasFiniteIntegral_iff_norm]
      refine lt_of_le_of_lt (le_of_eq ?_) hω
      exact lintegral_congr fun s => by rw [Real.norm_of_nonneg (mul_nonneg (G0 s ω) (N.rate_nonneg a s ω)), ENNReal.ofReal_mul (G0 s ω)]
    · exact (integrable_toReal_of_lintegral_ne_top md.aemeasurable fd).congr (Filter.Eventually.of_forall fun ω => (N.drift_eq a kG G0 t ω).symm)
    · exact (integrable_toReal_of_lintegral_ne_top mv.aemeasurable fv).congr (Filter.Eventually.of_forall fun ω => (N.value_eq a G0 t ω).symm)
    · rw [integral_congr_ae (Filter.Eventually.of_forall fun ω => N.value_eq a G0 t ω), integral_congr_ae (Filter.Eventually.of_forall fun ω => N.drift_eq a kG G0 t ω),
        integral_toReal mv.aemeasurable av, integral_toReal md.aemeasurable ad, N.mean_at a kG.ofReal ht]
  obtain ⟨p1, p2, p3, p4⟩ := part p kp p0 fun s ω => max_le (le_abs_self _) (abs_nonneg _)
  obtain ⟨n1, n2, n3, n4⟩ := part n kn n0 fun s ω => max_le (neg_le_abs _) (abs_nonneg _)
  have ev : ∀ ω, N.value a C t ω = N.value a p t ω - N.value a n t ω := fun ω => by
    simp only [value]; split_ifs
    · exact dec _ _
    · ring
  have ed : (fun ω => N.drift a C t ω) =ᵐ[P] fun ω => N.drift a p t ω - N.drift a n t ω := by
    filter_upwards [p1, n1] with ω h1 h2
    rw [drift, drift, drift, ← integral_sub h1 h2]
    exact integral_congr_ae (Filter.Eventually.of_forall fun s => by simp only [dec s ω]; ring)
  refine ⟨?_, (p2.sub n2).congr ed.symm, ?_⟩
  · filter_upwards [p1, n1] with ω h1 h2
    refine (h1.sub h2).congr (Filter.Eventually.of_forall fun s => ?_)
    simp only [Pi.sub_apply, dec s ω]; ring
  · rw [integral_congr_ae ed, integral_congr_ae (Filter.Eventually.of_forall ev), integral_sub p3 n3, integral_sub p2 n2, p4, n4]

variable [Fintype α]

/-- **The mean of the product of two sums of excesses** over all failures is that of the sum of the products at the failures. -/
theorem mean_square {H K : α → ℝ → Ω → ℝ} (hH : ∀ a, KnownBefore 𝓕 (H a)) (hK : ∀ a, KnownBefore 𝓕 (K a)) {c t : ℝ} (cH : ∀ a, ∀ s ∈ Ioc 0 t, ∀ ω, |H a s ω| ≤ c)
    (cK : ∀ a, ∀ s ∈ Ioc 0 t, ∀ ω, |K a s ω| ≤ c) (ht : 0 ≤ t) :
    Integrable (fun ω => (∑ a, N.excess a (H a) t ω) * ∑ a, N.excess a (K a) t ω) P ∧
      ∫ ω, (∑ a, N.excess a (H a) t ω) * ∑ a, N.excess a (K a) t ω ∂P = ∑ a, ∫ ω, N.value a (fun s ω => H a s ω * K a s ω) t ω ∂P := by
  classical
  have h := fun a b => N.excess_products a b (hH a) (hK b) (cH a) (cK b) ht
  simp only [Finset.sum_mul_sum]
  refine ⟨integrable_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (h a b).1, ?_⟩
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (h a b).1]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun b _ => (h a b).1, Finset.sum_congr rfl fun b _ => (h a b).2]
  simp

end Failures

end Surpyval.AalenWeightsCounting

#print axioms Surpyval.AalenWeightsCounting.Failures.mean_square
#print axioms Surpyval.AalenWeightsCounting.Failures.mean_excess
