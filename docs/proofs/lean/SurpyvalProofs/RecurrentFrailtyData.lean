import SurpyvalProofs.FrailtyNone

/-!
# Recurrent events with a frailty: the data, the likelihood, and what a direction does

The data of `recurrent_frailty.rst`: clusters of items watched over windows, the events, and the
log-likelihood `L = S ⬝ φ + ∑ g, ψ (n g) (A g φ)`. The law of the frailty is any measure `μ`
with `IsFrailty μ`. Lemma 1 and Theorem 1 of the page are here.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyData

/-- The parameters `φ = (a, b, γ)`: the level, the shape (or the slope), and the coefficients. -/
abbrev Param (κ : Type*) := ℝ × ℝ × (κ → ℝ)

/-- `w ⬝ φ` with `w = (1, v, z)`: the log of the intensity at `v` of an item with covariates `z`. -/
def lin {κ : Type*} [Fintype κ] (φ : Param κ) (v : ℝ) (z : κ → ℝ) : ℝ :=
  φ.1 + φ.2.1 * v + φ.2.2 ⬝ᵥ z

/-- The data of a fit. `κ` are the covariates, `ι` the windows, `γ` the clusters and `F` the events.
The window `i` belongs to the cluster `group i` and has the covariates `z i`; it ends at `hi i` and
starts at `lo i`, where `none` is age 0 of a power law, `v = -∞`. The event `f` is at `v f` in the
window `at f`. `power` says that the process is a power law, whose shape is above 0. -/
structure Watch (κ ι γ F : Type*) where
  power : Prop
  lo : ι → Option ℝ
  hi : ι → ℝ
  z : ι → κ → ℝ
  group : ι → γ
  «at» : F → ι
  v : F → ℝ
  late : ¬ power → ∀ i, lo i ≠ none
  length : ∀ i, ∀ p, lo i = some p → p < hi i
  inside : ∀ f, v f ≤ hi («at» f) ∧ ∀ p, lo («at» f) = some p → p < v f

namespace Watch

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Watch κ ι γ F)

/-- What was watched in a window: from its start (left out) to its end. -/
def stretch (i : ι) : Set ℝ := (d.lo i).elim (Iic (d.hi i)) fun p => Ioc p (d.hi i)

/-- The parameters that the model allows: for a power law the shape is above 0. -/
def range : Set (Param κ) := {φ | d.power → 0 < φ.2.1}

/-- The integrated intensity of a window at a frailty of 1. -/
noncomputable def piece (φ : Param κ) (i : ι) : ℝ := ∫ v in d.stretch i, exp (lin φ v (d.z i))

/-- `A g φ`: the integrated intensity of all that was watched in a cluster, at a frailty of 1. -/
noncomputable def area (φ : Param κ) (g : γ) : ℝ := ∑ i with d.group i = g, d.piece φ i

/-- `n g`: the number of events of a cluster. -/
def count (g : γ) : ℕ := (Finset.univ.filter fun f : F => d.group (d.at f) = g).card

/-- The events' part of the log-likelihood, `S ⬝ φ`. -/
noncomputable def events (φ : Param κ) : ℝ := ∑ f, lin φ (d.v f) (d.z (d.at f))

/-- The log-likelihood, but for a constant, where the frailty has the law `μ`. -/
noncomputable def logLik (φ : Param κ) (μ : Measure ℝ) : ℝ :=
  d.events φ + ∑ g, psi μ (d.count g) (d.area φ g)

/-- Two points that give the same intensity everywhere watched are the same point. -/
def Spans : Prop := ∀ x : Param κ, (∀ i, ∀ v ∈ d.stretch i, lin x v (d.z i) = 0) → x = 0

/-- A direction of the page: `w ⬝ x = 0` at every event and `w ⬝ x ≤ 0` everywhere watched. -/
def Direction (x : Param κ) : Prop :=
  x ≠ 0 ∧ (∀ f, lin x (d.v f) (d.z (d.at f)) = 0) ∧ ∀ i, ∀ v ∈ d.stretch i, lin x v (d.z i) ≤ 0

end Watch

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Watch κ ι γ F)

/-! ## The integrated intensity -/

lemma lin_add (φ x : Param κ) (v : ℝ) (z : κ → ℝ) : lin (φ + x) v z = lin φ v z + lin x v z := by
  simp only [lin, Prod.fst_add, Prod.snd_add, add_dotProduct]; ring

lemma lin_smul (t : ℝ) (x : Param κ) (v : ℝ) (z : κ → ℝ) : lin (t • x) v z = t * lin x v z := by
  simp only [lin, Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring

lemma lin_continuous (φ : Param κ) (z : κ → ℝ) : Continuous fun v => lin φ v z := by
  unfold lin; fun_prop

lemma stretch_none {i : ι} (h : d.lo i = none) : d.stretch i = Iic (d.hi i) := by
  simp [Watch.stretch, h]

lemma stretch_some {i : ι} {p : ℝ} (h : d.lo i = some p) : d.stretch i = Ioc p (d.hi i) := by
  simp [Watch.stretch, h]

lemma stretch_measurable (i : ι) : MeasurableSet (d.stretch i) := by
  rcases h : d.lo i with _ | p
  · rw [stretch_none d h]; exact measurableSet_Iic
  · rw [stretch_some d h]; exact measurableSet_Ioc

/-- Every window holds a bounded stretch that ends where it ends. -/
lemma stretch_part (i : ι) : ∃ p, p < d.hi i ∧ Ioc p (d.hi i) ⊆ d.stretch i := by
  rcases h : d.lo i with _ | p
  · exact ⟨d.hi i - 1, by linarith, by rw [stretch_none d h]; exact fun v hv => hv.2⟩
  · exact ⟨p, d.length i p h, by rw [stretch_some d h]⟩

lemma event_mem (f : F) : d.v f ∈ d.stretch (d.at f) := by
  obtain ⟨h1, h2⟩ := d.inside f
  rcases h : d.lo (d.at f) with _ | p
  · rw [stretch_none d h]; exact h1
  · rw [stretch_some d h]; exact ⟨h2 p h, h1⟩

lemma piece_integrable {φ : Param κ} (hφ : φ ∈ d.range) (i : ι) :
    IntegrableOn (fun v => exp (lin φ v (d.z i))) (d.stretch i) := by
  rcases h : d.lo i with _ | p
  · rw [stretch_none d h]
    have hb : 0 < φ.2.1 := hφ (by by_contra hp; exact d.late hp i h)
    have := (integrableOn_exp_mul_Iic hb (d.hi i)).const_mul (exp (φ.1 + φ.2.2 ⬝ᵥ d.z i))
    refine IntegrableOn.congr_fun this (fun v _ => ?_) measurableSet_Iic
    simp only [lin, ← exp_add]; ring_nf
  · rw [stretch_some d h]
    exact ((lin_continuous φ (d.z i)).rexp.integrableOn_Icc).mono_set Ioc_subset_Icc_self

lemma stretch_ne_null (i : ι) : volume (d.stretch i) ≠ 0 := by
  obtain ⟨p, hp, hs⟩ := stretch_part d i
  refine fun h => absurd (measure_mono_null hs h) ?_
  simp [hp]

lemma piece_pos {φ : Param κ} (hφ : φ ∈ d.range) (i : ι) : 0 < d.piece φ i := by
  have : NeZero (volume.restrict (d.stretch i)) :=
    ⟨by rw [Ne, Measure.restrict_eq_zero]; exact stretch_ne_null d i⟩
  exact integral_exp_pos (piece_integrable d hφ i)

lemma area_nonneg {φ : Param κ} (hφ : φ ∈ d.range) (g : γ) : 0 ≤ d.area φ g :=
  Finset.sum_nonneg fun i _ => (piece_pos d hφ i).le

lemma area_pos_of_window {φ : Param κ} (hφ : φ ∈ d.range) (i : ι) : 0 < d.area φ (d.group i) :=
  Finset.sum_pos' (fun i _ => (piece_pos d hφ i).le) ⟨i, by simp, piece_pos d hφ i⟩

lemma count_ne_zero {g : γ} (h : d.count g ≠ 0) : ∃ f, d.group (d.at f) = g := by
  obtain ⟨f, hf⟩ := Finset.card_ne_zero.1 h
  exact ⟨f, by simpa using hf⟩

/-- A cluster has a positive area, or nothing was watched in it and it adds nothing. -/
lemma area_pos_or (g : γ) :
    (∀ φ ∈ d.range, 0 < d.area φ g) ∨ (d.count g = 0 ∧ ∀ φ, d.area φ g = 0) := by
  by_cases h : ∃ i, d.group i = g
  · obtain ⟨i, rfl⟩ := h
    exact Or.inl fun φ hφ => area_pos_of_window d hφ i
  · push Not at h
    refine Or.inr ⟨?_, fun φ => ?_⟩
    · by_contra hc
      obtain ⟨f, hf⟩ := count_ne_zero d hc
      exact h _ hf
    · exact Finset.sum_eq_zero fun i hi => absurd (by simpa using hi) (h i)

/-! ## Lemma 1 -/

/-- **Lemma 1** of recurrent_frailty.rst. The log of the integrated intensity of a cluster is convex
in the parameters. -/
theorem recurrent_log_area_convex (g : γ) : ConvexOn ℝ d.range fun φ => log (d.area φ g) := by
  have hconv : Convex ℝ d.range := by
    intro φ hφ φ' hφ' s t hs ht hst hp
    have h1 := hφ hp
    have h2 := hφ' hp
    simp only [Prod.snd_add, Prod.smul_snd, Prod.fst_add, Prod.smul_fst, smul_eq_mul]
    rcases hs.eq_or_lt with rfl | hs
    · have : t = 1 := by linarith
      subst this; linarith
    · have := mul_pos hs h1; have := mul_nonneg ht h2.le; linarith
  refine ⟨hconv, fun φ hφ φ' hφ' s t hs ht hst => ?_⟩
  rcases area_pos_or d g with hpos | ⟨-, h0⟩
  swap
  · simp [h0]
  have hA := hpos φ hφ
  have hA' := hpos φ' hφ'
  have hm := hconv hφ hφ' hs ht hst
  have hAm := hpos _ hm
  set c := s * log (d.area φ g) + t * log (d.area φ' g) with hc
  -- each window, over the bound
  have hwin : ∀ i, exp (-c) * d.piece (s • φ + t • φ') i ≤
      s / d.area φ g * d.piece φ i + t / d.area φ' g * d.piece φ' i := by
    intro i
    have i1 := piece_integrable d hφ i
    have i2 := piece_integrable d hφ' i
    unfold Watch.piece
    rw [← integral_const_mul, ← integral_const_mul, ← integral_const_mul,
      ← integral_add (i1.const_mul _) (i2.const_mul _)]
    refine integral_mono ((piece_integrable d hm i).const_mul _)
      ((i1.const_mul _).add (i2.const_mul _)) fun v => ?_
    have := convexOn_exp.2 (mem_univ (lin φ v (d.z i) - log (d.area φ g)))
      (mem_univ (lin φ' v (d.z i) - log (d.area φ' g))) hs ht hst
    simp only [smul_eq_mul, exp_sub, exp_log hA, exp_log hA'] at this
    simp only [← exp_add, lin_add, lin_smul]
    calc _ = exp (s * (lin φ v (d.z i) - log (d.area φ g)) +
          t * (lin φ' v (d.z i) - log (d.area φ' g))) := by rw [hc]; ring_nf
      _ ≤ _ := this.trans_eq (by ring)
  have hsum : exp (-c) * d.area (s • φ + t • φ') g ≤ 1 := by
    calc _ = ∑ i with d.group i = g, exp (-c) * d.piece (s • φ + t • φ') i := by
          rw [Watch.area, Finset.mul_sum]
      _ ≤ ∑ i with d.group i = g,
          (s / d.area φ g * d.piece φ i + t / d.area φ' g * d.piece φ' i) :=
          Finset.sum_le_sum fun i _ => hwin i
      _ = s / d.area φ g * d.area φ g + t / d.area φ' g * d.area φ' g := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; rfl
      _ = 1 := by field_simp; exact hst
  have : d.area (s • φ + t • φ') g ≤ exp c := by
    rw [exp_neg, inv_mul_le_iff₀ (exp_pos _)] at hsum; linarith
  simpa [smul_eq_mul] using (log_le_log hAm this).trans_eq (log_exp c)

/-! ## Theorem 1 -/

/-- Along a direction the intensity of a window falls, unless it stays all over the window. -/
lemma piece_falls {φ x : Param κ} (hφ : φ ∈ d.range) (hφx : φ + x ∈ d.range) {i : ι}
    (hx : ∀ v ∈ d.stretch i, lin x v (d.z i) ≤ 0) :
    d.piece (φ + x) i ≤ d.piece φ i ∧
      ((∃ v ∈ d.stretch i, lin x v (d.z i) ≠ 0) → d.piece (φ + x) i < d.piece φ i) := by
  have i1 := piece_integrable d hφ i
  have i2 := piece_integrable d hφx i
  have hle : ∀ v ∈ d.stretch i, exp (lin (φ + x) v (d.z i)) ≤ exp (lin φ v (d.z i)) :=
    fun v hv => exp_le_exp.2 (by rw [lin_add]; linarith [hx v hv])
  refine ⟨setIntegral_mono_on i2 i1 (stretch_measurable d i) hle, ?_⟩
  rintro ⟨v₀, hv₀, hne⟩
  rw [← sub_pos]
  unfold Watch.piece
  rw [← integral_sub i1 i2]
  refine (integral_pos_iff_support_of_nonneg_ae ?_ (i1.sub i2)).2 ?_
  · filter_upwards [ae_restrict_mem (stretch_measurable d i)] with v hv
    simpa using hle v hv
  · -- the slope is an affine function of `v`, 0 at one point at most
    have hsub : {v | lin x v (d.z i) = 0}.Subsingleton := by
      intro v hv v' hv'
      by_contra hvv
      simp only [mem_ofPred_eq, lin] at hv hv'
      have h1 : x.2.1 * (v - v') = 0 := by linarith
      have h2 : x.2.1 = 0 := (mul_eq_zero.1 h1).resolve_right (sub_ne_zero.2 hvv)
      apply hne
      unfold lin
      rw [h2] at hv ⊢
      linarith
    have hnull : volume {v | lin x v (d.z i) = 0} = 0 := hsub.finite.measure_zero _
    rw [Measure.restrict_apply']
    swap
    · exact stretch_measurable d i
    refine lt_of_lt_of_le (pos_iff_ne_zero.2 ?_) (measure_mono (s := d.stretch i \
      {v | lin x v (d.z i) = 0}) ?_)
    · rw [measure_sdiff_null hnull]; exact stretch_ne_null d i
    · intro v hv
      refine ⟨?_, hv.1⟩
      rw [Function.mem_support, Pi.sub_apply, sub_ne_zero]
      intro h
      apply hv.2
      have := exp_injective h
      rw [lin_add] at this
      show lin x v (d.z i) = 0
      linarith

lemma direction_smul {x : Param κ} (hx : d.Direction x) {t : ℝ} (ht : 0 < t) :
    d.Direction (t • x) := by
  refine ⟨smul_ne_zero ht.ne' hx.1, fun f => ?_, fun i v hv => ?_⟩
  · rw [lin_smul, hx.2.1 f, mul_zero]
  · rw [lin_smul]; exact mul_nonpos_of_nonneg_of_nonpos ht.le (hx.2.2 i v hv)

/-- From any point a step along a direction, if need be a small one, stays in the range. -/
lemma direction_step (x : Param κ) {φ : Param κ} (hφ : φ ∈ d.range) :
    ∃ t : ℝ, 0 < t ∧ φ + t • x ∈ d.range := by
  by_cases hp : d.power
  · have hb := hφ hp
    refine ⟨φ.2.1 / (2 * (|x.2.1| + 1)), by positivity, fun _ => ?_⟩
    have h : φ.2.1 / (2 * (|x.2.1| + 1)) * |x.2.1| ≤ φ.2.1 / 2 := by
      rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
      nlinarith [abs_nonneg x.2.1]
    have h2 : φ.2.1 / (2 * (|x.2.1| + 1)) * -|x.2.1| ≤ φ.2.1 / (2 * (|x.2.1| + 1)) * x.2.1 :=
      mul_le_mul_of_nonneg_left (neg_abs_le _) (by positivity)
    simp only [Prod.snd_add, Prod.smul_snd, Prod.fst_add, Prod.smul_fst, smul_eq_mul]
    linarith
  · exact ⟨1, one_pos, fun h => absurd h hp⟩

/-- A whole step along a direction, where it stays in the range, raises the likelihood. -/
lemma direction_raises (hs : d.Spans) {x : Param κ} (hx : d.Direction x) {φ : Param κ}
    (hφ : φ ∈ d.range) (hφx : φ + x ∈ d.range) {μ : Measure ℝ} (hμ : IsFrailty μ) :
    d.logLik φ μ < d.logLik (φ + x) μ := by
  obtain ⟨hx0, hxe, hxw⟩ := hx
  have hev : d.events (φ + x) = d.events φ := by
    unfold Watch.events
    exact Finset.sum_congr rfl fun f _ => by rw [lin_add, hxe f, add_zero]
  have hfall : ∃ i, ∃ v ∈ d.stretch i, lin x v (d.z i) ≠ 0 := by
    by_contra h
    push Not at h
    exact hx0 (hs x h)
  obtain ⟨i, hi⟩ := hfall
  have hall : ∀ g, d.area (φ + x) g ≤ d.area φ g := fun g =>
    Finset.sum_le_sum fun i _ => (piece_falls d hφ hφx (hxw i)).1
  have hone : d.area (φ + x) (d.group i) < d.area φ (d.group i) :=
    Finset.sum_lt_sum (fun i _ => (piece_falls d hφ hφx (hxw i)).1)
      ⟨i, by simp, (piece_falls d hφ hφx (hxw i)).2 hi⟩
  unfold Watch.logLik
  rw [hev, add_lt_add_iff_left]
  refine Finset.sum_lt_sum (fun g _ => ?_) ⟨d.group i, Finset.mem_univ _, ?_⟩
  · rcases area_pos_or d g with h | ⟨-, h⟩
    · exact FrailtyNone.psi_mono hμ _ (h _ hφx) (hall g)
    · rw [h, h]
  · exact hμ.psi_lt _ (area_pos_of_window d hφx i) hone

/-- **Theorem 1** of recurrent_frailty.rst. If there is a direction, then whatever the law of the
frailty there is a higher point at the same law from every point: there is no best answer. -/
theorem recurrent_none_if_direction (hs : d.Spans) {x : Param κ} (hx : d.Direction x) {φ : Param κ}
    (hφ : φ ∈ d.range) :
    ∃ φ' ∈ d.range, ∀ μ, IsFrailty μ → d.logLik φ μ < d.logLik φ' μ := by
  obtain ⟨t, ht, hr⟩ := direction_step d x hφ
  exact ⟨_, hr, fun μ hμ => direction_raises d hs (direction_smul d hx ht) hφ hr hμ⟩

end Surpyval.RecurrentFrailtyData

#print axioms Surpyval.RecurrentFrailtyData.recurrent_log_area_convex
#print axioms Surpyval.RecurrentFrailtyData.recurrent_none_if_direction
