import SurpyvalProofs.RecurrentFrailtyBest
import SurpyvalProofs.FrailtyInvGaussAll

/-!
# Recurrent events with an inverse Gaussian frailty, and a power law watched late

Theorems 4 and 5 of `recurrent_frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyLevels Surpyval.FrailtyInvGaussAll
open Surpyval.FrailtyInvGauss
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyBest

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyInvGauss

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

/-- The direction `e` raises every log-intensity by 1. -/
def Level (d : Watch E ι γ F) (e : E) : Prop := ∀ i, d.level i e = 1 ∧ d.slope i e = 0

variable {d} {e : E}

lemma level_lin (he : Level d e) (φ : E) (t : ℝ) (i : ι) (v : ℝ) :
    d.lin (φ + t • e) i v = d.lin φ i v + t := by
  rw [lin_add, lin_smul, Watch.lin, Watch.lin, (he i).1, (he i).2]; ring

lemma level_range (he : Level d e) {φ : E} (hφ : φ ∈ d.range) (t : ℝ) : φ + t • e ∈ d.range := fun i hi => by
  rw [map_add, map_smul, (he i).2, smul_zero, add_zero]; exact hφ i hi

lemma level_area (he : Level d e) (φ : E) (t : ℝ) (g : γ) : d.area (φ + t • e) g = exp t * d.area φ g := by
  unfold Watch.area Watch.piece
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← integral_const_mul]
  refine integral_congr_ae (ae_of_all _ fun v => ?_)
  simp only [level_lin he, exp_add]; ring

lemma level_events (he : Level d e) (φ : E) (t : ℝ) :
    d.events (φ + t • e) = d.events φ + ∑ g, (d.count g : ℝ) * t := by
  unfold Watch.events
  simp only [level_lin he, Finset.sum_add_distrib]
  rw [RecurrentFrailtyUnbounded.sum_count d fun _ => t]

/-- With the level moved by `log ν` the likelihood at `θ = 1 / ν` is the one with the law of `u / ν`,
which there is at `ν = 0` too. -/
lemma logLik_far (he : Level d e) {φ : E} (hφ : φ ∈ d.range) {ν : ℝ} (hν : 0 < ν) :
    d.logLik φ (invGaussLaw (1 / ν)) = d.logLik (φ + log ν • e) (farLaw ν) := by
  unfold Watch.logLik
  rw [level_events he, add_assoc, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [level_area he, exp_log hν, psi, psi, mass_half hν, mass_far]
  have : 0 < mass (invGaussLaw (1 / ν)) (d.count g) (d.area φ g) := by
    have hF := invGaussLaw_isFrailty (θ := 1 / ν) (by positivity)
    rcases area_pos_or d g with h | ⟨hD, h⟩
    · exact hF.mass_pos _ (h φ hφ)
    · rw [h φ, hD]; exact hF.mass_zero_pos le_rfl
  rw [mass_half hν, mul_assoc] at this
  have h2 := (mul_pos_iff_of_pos_left (pow_pos hν _)).mp this
  rw [mul_assoc, log_mul (by positivity) h2.ne', log_pow]

lemma invGauss_best_on [Nonempty F] (he : Level d e) (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) {Z : Set E}
    (hZ : IsClosed Z) (hZe : ∀ φ ∈ Z, ∀ t : ℝ, φ + t • e ∈ Z) (hr : (Z ∩ d.range).Nonempty) :
    ∃ φ θ, BestOn d (Z ∩ d.range) invGaussLaw φ θ := by
  obtain ⟨C₁, c₁, hc₁, hT₁⟩ := FrailtyInvGaussBest.invGauss_tails 1 (Fintype.card F)
  obtain ⟨φ₁, h₁, θ₁, t₁, b₁⟩ := recurrent_best_bounded d hn hf hZ hr (isCompact_Icc (a := (0 : ℝ)) (b := 1))
    ⟨0, le_rfl, zero_le_one⟩ (fun _ h => invGaussLaw_isFrailty h.1) hc₁ hT₁
    fun D H hH => (FrailtyInvGaussBest.invGauss_continuousOn D hH).mono fun _ h => h.1
  obtain ⟨C, hC⟩ := far_tails (Fintype.card F)
  obtain ⟨φ₂, h₂, ν₂, t₂, b₂⟩ := recurrent_best_bounded (law := farLaw) d hn hf hZ hr
    (isCompact_Icc (a := (0 : ℝ)) (b := 1)) ⟨0, le_rfl, zero_le_one⟩ (fun κ h => farLaw_isFrailty h.1)
    (by norm_num) hC fun D H hH => (far_continuous D hH).continuousOn
  -- the second is not at the end
  have hν : 0 < ν₂ := by
    refine lt_of_le_of_ne t₂.1 fun h0 => ?_
    obtain ⟨f₀⟩ := ‹Nonempty F›
    have ev : ∀ᶠ κ in 𝓝[>] (0 : ℝ), ∀ g, 0 < d.area φ₂ g →
        psi (farLaw 0) (d.count g) (d.area φ₂ g) < psi (farLaw κ) (d.count g) (d.area φ₂ g) :=
      eventually_all.mpr fun g => by
        by_cases h : 0 < d.area φ₂ g
        · exact (far_rises _ h).mono fun _ h _ => h
        · exact Eventually.of_forall fun _ h' => absurd h' h
    have ev1 : ∀ᶠ κ in 𝓝[>] (0 : ℝ), κ < 1 := nhdsWithin_le_nhds (gt_mem_nhds one_pos)
    obtain ⟨κ, ⟨h1, h2⟩, h3⟩ := ((ev.and ev1).and self_mem_nhdsWithin).exists
    have h3 : 0 < κ := h3
    have := b₂ φ₂ h₂ κ ⟨h3.le, h2.le⟩
    rw [← h0] at this
    refine absurd this (not_le.mpr ?_)
    unfold Watch.logLik
    refine add_lt_add_of_le_of_lt le_rfl (Finset.sum_lt_sum (fun g _ => ?_)
      ⟨_, Finset.mem_univ _, h1 _ (area_pos_of_window d h₂.2 (d.at f₀))⟩)
    rcases area_pos_or d g with h | ⟨hD, h⟩
    · exact (h1 g (h φ₂ h₂.2)).le
    · have p0 := farLaw_isFrailty (κ := 0) le_rfl
      have p1 := farLaw_isFrailty h3.le
      rw [h φ₂, hD, RecurrentFrailtyUnbounded.psi_zero_zero p0, RecurrentFrailtyUnbounded.psi_zero_zero p1]
  -- the better of the two
  have r2 : φ₂ + -log ν₂ • e ∈ Z ∩ d.range := ⟨hZe _ h₂.1 _, level_range he h₂.2 _⟩
  have e2 : d.logLik (φ₂ + -log ν₂ • e) (invGaussLaw (1 / ν₂)) = d.logLik φ₂ (farLaw ν₂) := by
    rw [logLik_far he r2.2 hν]; congr 1; simp
  have all : ∀ φ' ∈ Z ∩ d.range, ∀ θ', 0 ≤ θ' → d.logLik φ' (invGaussLaw θ') ≤
      max (d.logLik φ₁ (invGaussLaw θ₁)) (d.logLik φ₂ (farLaw ν₂)) := by
    intro φ' hφ' θ' hθ'
    rcases le_total θ' 1 with h | h
    · exact (b₁ φ' hφ' θ' ⟨hθ', h⟩).trans (le_max_left _ _)
    · have hp : 0 < 1 / θ' := by positivity
      have h5 := logLik_far he hφ'.2 hp
      rw [one_div_one_div] at h5
      rw [h5]
      exact (b₂ _ ⟨hZe _ hφ'.1 _, level_range he hφ'.2 _⟩ _
        ⟨hp.le, by rw [div_le_one (by linarith)]; exact h⟩).trans (le_max_right _ _)
  rcases le_total (d.logLik φ₂ (farLaw ν₂)) (d.logLik φ₁ (invGaussLaw θ₁)) with h | h
  · exact ⟨φ₁, θ₁, h₁, t₁.1, fun φ' hφ' θ' hθ' => (all φ' hφ' θ' hθ').trans (by rw [max_eq_left h])⟩
  · refine ⟨φ₂ + -log ν₂ • e, 1 / ν₂, r2, by positivity, fun φ' hφ' θ' hθ' => ?_⟩
    rw [e2]; exact (all φ' hφ' θ' hθ').trans (by rw [max_eq_right h])

section shared

variable {κ : Type*} [Fintype κ] {power : Prop} {z : ι → κ → ℝ} {lo : ι → Option ℝ} {hi : ι → ℝ}
  {group : ι → γ} {«at» : F → ι} {v : F → ℝ} {h₁ : ¬ power → ∀ i, lo i ≠ none}
  {h₂ : ∀ i, ∀ p, lo i = some p → p < hi i}
  {h₃ : ∀ f, v f ≤ hi («at» f) ∧ ∀ p, lo («at» f) = some p → p < v f}

lemma shared_level : Level (shared power z lo hi group «at» v h₁ h₂ h₃) (1, 0, 0) := fun i => by
  simp [shared]

/-- **Theorem 4** of recurrent_frailty.rst (inverse Gaussian, exact). Let something be watched from age 0
if the process is a power law. There is a best answer if and only if there is no direction. -/
theorem recurrent_invGauss_iff [Nonempty F] (hs : (shared power z lo hi group «at» v h₁ h₂ h₃).Spans)
    (hf : power → ∃ i, lo i = none) :
    (∃ φ θ, Best (shared power z lo hi group «at» v h₁ h₂ h₃) invGaussLaw φ θ) ↔
      ∀ x, ¬ (shared power z lo hi group «at» v h₁ h₂ h₃).Direction x := by
  constructor
  · rintro ⟨φ, θ, hφ, hθ, hb⟩ x hx
    obtain ⟨φ', hφ', h⟩ := recurrent_none_if_direction _ hs hx hφ
    exact absurd (hb φ' hφ' θ hθ) (not_le.2 (h _ (invGaussLaw_isFrailty hθ)))
  · intro hn
    have a : Fresh (shared power z lo hi group «at» v h₁ h₂ h₃) := fun i hi' => by
      obtain ⟨i', h⟩ := hf hi'; exact ⟨i', h, rfl⟩
    simpa [Best] using invGauss_best_on shared_level hn a isClosed_univ (fun _ _ _ => trivial)
      (by simpa using shared_range)

/-! ## Theorem 5 -/

/-- A power law of which nothing is watched from age 0, with every real slope allowed: the same data, and
the same likelihood, without the condition that the shape is above 0. -/
abbrev late (z : ι → κ → ℝ) (lo : ι → Option ℝ) (hi : ι → ℝ) (group : ι → γ) («at» : F → ι) (v : F → ℝ)
    (hl : ∀ i, lo i ≠ none) (h₂ : ∀ i, ∀ p, lo i = some p → p < hi i)
    (h₃ : ∀ f, v f ≤ hi («at» f) ∧ ∀ p, lo («at» f) = some p → p < v f) : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F :=
  shared False z lo hi group «at» v (fun _ => hl) h₂ h₃

variable {hl : ∀ i, lo i ≠ none}

lemma late_range : (late z lo hi group «at» v hl h₂ h₃).range = univ := by
  ext φ; simp [Watch.range, late, shared]

/-- **Theorem 5, there is a highest value**, of recurrent_frailty.rst. Let nothing be watched from age 0,
let there be no direction, and for the gamma and the log-normal let some event be before the end of its
window. Then there is a highest point among those with the slope `b ≥ 0`. -/
theorem recurrent_late_highest (hn : ∀ x, ¬ (late z lo hi group «at» v hl h₂ h₃).Direction x) :
    ((∃ f, v f < hi («at» f)) →
      (∃ φ θ, BestOn (late z lo hi group «at» v hl h₂ h₃) {φ | 0 ≤ φ.2.1} gammaLaw φ θ) ∧
        ∃ φ θ, BestOn (late z lo hi group «at» v hl h₂ h₃) {φ | 0 ≤ φ.2.1} lognormalLaw φ θ) ∧
    (Nonempty F → ∃ φ θ, BestOn (late z lo hi group «at» v hl h₂ h₃) {φ | 0 ≤ φ.2.1} invGaussLaw φ θ) := by
  have hZ : IsClosed {φ : ℝ × ℝ × (κ → ℝ) | 0 ≤ φ.2.1} := isClosed_le continuous_const (by fun_prop)
  have hr : ({φ : ℝ × ℝ × (κ → ℝ) | 0 ≤ φ.2.1} ∩ (late z lo hi group «at» v hl h₂ h₃).range).Nonempty := by
    rw [late_range]; exact ⟨(0, 1, 0), by simp⟩
  have a : Fresh (late z lo hi group «at» v hl h₂ h₃) := fun i h => absurd h (by simp [late, shared])
  have e : {φ : ℝ × ℝ × (κ → ℝ) | 0 ≤ φ.2.1} ∩ (late z lo hi group «at» v hl h₂ h₃).range = {φ | 0 ≤ φ.2.1} := by
    rw [late_range, inter_univ]
  constructor
  · rintro ⟨f, hf⟩
    have : Nonempty F := ⟨f⟩
    have b : Early (late z lo hi group «at» v hl h₂ h₃) := fun _ => Or.inr ⟨f, rfl, before_own _ hf⟩
    have g1 := gamma_best_on _ hn a b hZ hr
    have g2 := lognormal_best_on _ hn a b hZ hr
    rw [e] at g1 g2
    exact ⟨g1, g2⟩
  · intro hF
    have g := invGauss_best_on (e := (1, 0, 0)) shared_level hn a hZ (fun φ hφ t => by
      have : 0 ≤ φ.2.1 := hφ
      simpa using this) hr
    rwa [e] at g

/-- **Theorem 5, there is none**, of recurrent_frailty.rst. Let nothing be watched from age 0 and let `S`
be the supremum of the log-likelihood on the line `b = 0`. If at every variance either it is below `S`
for all `b ≥ 0`, or some point with `b < 0` is higher than every point with `b ≥ 0`, there is no best
answer with `b > 0`. -/
theorem recurrent_late_none {law : ℝ → Measure ℝ} (hb : Bent law)
    (hs : (late z lo hi group «at» v hl h₂ h₃).Spans) {S : ℝ}
    (hS : IsLUB {L | ∃ φ : ℝ × ℝ × (κ → ℝ), φ.2.1 = 0 ∧ ∃ θ, 0 ≤ θ ∧
      (late z lo hi group «at» v hl h₂ h₃).logLik φ (law θ) = L} S)
    (h : ∀ θ, 0 ≤ θ →
      (∀ φ : ℝ × ℝ × (κ → ℝ), 0 ≤ φ.2.1 → (late z lo hi group «at» v hl h₂ h₃).logLik φ (law θ) < S) ∨
      ∃ φ' : ℝ × ℝ × (κ → ℝ), φ'.2.1 < 0 ∧ ∀ φ : ℝ × ℝ × (κ → ℝ), 0 ≤ φ.2.1 →
        (late z lo hi group «at» v hl h₂ h₃).logLik φ (law θ) <
          (late z lo hi group «at» v hl h₂ h₃).logLik φ' (law θ)) :
    ¬ ∃ φ θ, BestOn (late z lo hi group «at» v hl h₂ h₃) {φ | 0 < φ.2.1} law φ θ := by
  rintro ⟨φ, θ, hφ, hθ, hbest⟩
  have hφ : 0 < φ.2.1 := hφ
  have hc : ∀ θ, 0 ≤ θ → ConcaveOn ℝ univ fun ψ => (late z lo hi group «at» v hl h₂ h₃).logLik ψ (law θ) :=
    fun θ h => by
      have := (recurrent_strictly_concave (late z lo hi group «at» v hl h₂ h₃) hb hs h).concaveOn
      rwa [late_range] at this
  -- the points next to the line are as near to it as we like
  have hSL : S ≤ (late z lo hi group «at» v hl h₂ h₃).logLik φ (law θ) := by
    refine hS.2 ?_
    rintro _ ⟨ψ, hψ, θ', hθ', rfl⟩
    set a := (late z lo hi group «at» v hl h₂ h₃).logLik ψ (law θ') with ha
    set b := (late z lo hi group «at» v hl h₂ h₃).logLik φ (law θ') with hb'
    have ht : Tendsto (fun t : ℝ => (1 - t) * a + t * b) (𝓝[>] 0) (𝓝 a) := by
      have : Continuous fun t : ℝ => (1 - t) * a + t * b := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    refine le_of_tendsto ht ?_
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (gt_mem_nhds one_pos)] with t h0 h1
    have h0 : 0 < t := h0
    have h2 := (hc θ' hθ').2 (mem_univ ψ) (mem_univ φ) (sub_nonneg.2 h1.le) h0.le (by ring)
    have h3 := hbest ((1 - t) • ψ + t • φ) (by
      show 0 < ((1 - t) • ψ + t • φ).2.1
      simp only [Prod.snd_add, Prod.smul_snd, Prod.fst_add, Prod.smul_fst, smul_eq_mul, hψ]
      have := mul_pos h0 hφ
      linarith) θ' hθ'
    simp only [smul_eq_mul] at h2
    exact h2.trans h3
  rcases h θ hθ with h1 | ⟨φ', hφ', h1⟩
  · exact absurd (h1 φ hφ.le) (not_lt.2 hSL)
  · have h2 := h1 φ hφ.le
    have hd : 0 < φ.2.1 - φ'.2.1 := by linarith
    set t := φ.2.1 / (2 * (φ.2.1 - φ'.2.1)) with ht
    have ht0 : 0 < t := by positivity
    have ht1 : t ≤ 1 := by rw [ht, div_le_one (by positivity)]; linarith
    have htb : t * (φ.2.1 - φ'.2.1) = φ.2.1 / 2 := by rw [ht]; field_simp
    have h3 := (hc θ hθ).2 (mem_univ φ) (mem_univ φ') (sub_nonneg.2 ht1) ht0.le (by ring)
    have h4 := hbest ((1 - t) • φ + t • φ') (by
      show 0 < ((1 - t) • φ + t • φ').2.1
      simp only [Prod.snd_add, Prod.smul_snd, Prod.fst_add, Prod.smul_fst, smul_eq_mul]
      linarith) θ hθ
    simp only [smul_eq_mul] at h3
    nlinarith

end shared

end Surpyval.RecurrentFrailtyInvGauss

#print axioms Surpyval.RecurrentFrailtyInvGauss.recurrent_invGauss_iff
#print axioms Surpyval.RecurrentFrailtyInvGauss.recurrent_late_highest
#print axioms Surpyval.RecurrentFrailtyInvGauss.recurrent_late_none
