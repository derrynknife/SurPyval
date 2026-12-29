import SurpyvalProofs.RecurrentFrailtyConcave
import SurpyvalProofs.RecurrentFrailtyUnbounded
import SurpyvalProofs.FrailtyExists

/-!
# Recurrent events with a frailty: a best answer at a bounded variance

Lemma 4 of `recurrent_frailty.rst`: without a direction the parameters that are as good as a given point
are bounded, over any bounded range of the variance, and there is a best answer there.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyBounded

/-! ## Functionals that are not all at most 0 -/

section functionals

variable {E J : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E] [Fintype J]

/-- If at every point but 0 one of finitely many functionals is above 0, together they grow with the
length. -/
lemma functionals_grow (a : J → E →ₗ[ℝ] ℝ) (h : ∀ x, x ≠ 0 → ∃ j, 0 < a j x) :
    ∃ η, 0 < η ∧ ∀ x, η * ‖x‖ ≤ ∑ j, max (a j x) 0 := by
  have hc : Continuous fun x => ∑ j, max (a j x) 0 :=
    continuous_finsetSum _ fun j _ => (a j).continuous_of_finiteDimensional.max continuous_const
  have h0 : ∀ x, 0 ≤ ∑ j, max (a j x) 0 := fun x => Finset.sum_nonneg fun j _ => le_max_right _ _
  have := FiniteDimensional.proper_real E
  by_cases hne : (Metric.sphere (0 : E) 1).Nonempty
  · obtain ⟨y, hy, hmin⟩ := (isCompact_sphere (0 : E) 1).exists_isMinOn hne hc.continuousOn
    have hy1 : ‖y‖ = 1 := by simpa using hy
    obtain ⟨j, hj⟩ := h y (by rintro rfl; simp at hy1)
    have hpos : 0 < ∑ j, max (a j y) 0 :=
      Finset.sum_pos' (fun j _ => le_max_right _ _) ⟨j, Finset.mem_univ j, lt_max_of_lt_left hj⟩
    refine ⟨_, hpos, fun x => ?_⟩
    by_cases hx : x = 0
    · subst hx; simp
    · have hn : 0 < ‖x‖ := norm_pos_iff.2 hx
      have h1 := isMinOn_iff.1 hmin (‖x‖⁻¹ • x) (by simp [norm_smul, hn.ne'])
      have h2 : ∑ j, max (a j (‖x‖⁻¹ • x)) 0 = ‖x‖⁻¹ * ∑ j, max (a j x) 0 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [map_smul, smul_eq_mul, mul_max_of_nonneg _ _ (by positivity), mul_zero]
      rw [h2] at h1
      calc _ ≤ (‖x‖⁻¹ * ∑ j, max (a j x) 0) * ‖x‖ := by gcongr
        _ = _ := by field_simp
  · refine ⟨1, one_pos, fun x => ?_⟩
    have hx : x = 0 := by
      by_contra hx
      have hn : 0 < ‖x‖ := norm_pos_iff.2 hx
      exact hne ⟨‖x‖⁻¹ • x, by simp [norm_smul, hn.ne']⟩
    subst hx; simp

/-- So where none of them is more than a multiple of the log of the length, the length is bounded. -/
lemma bounded_of_log (a : J → E →ₗ[ℝ] ℝ) (h : ∀ x, x ≠ 0 → ∃ j, 0 < a j x) {C : ℝ} (hC : 0 ≤ C) :
    ∃ R, 0 ≤ R ∧ ∀ x, (∀ j, a j x ≤ C * (1 + log (1 + ‖x‖))) → ‖x‖ ≤ R := by
  obtain ⟨η, hη, hg⟩ := functionals_grow a h
  obtain ⟨r, hr⟩ := ((FrailtyExists.tendsto_log_ratio (Fintype.card J * C)).eventually
    (gt_mem_nhds hη)).exists_forall_of_atTop
  refine ⟨max r 1, by positivity, fun x hx => ?_⟩
  by_contra hcon
  push Not at hcon
  have h1 : 0 < ‖x‖ := lt_of_lt_of_le one_pos ((le_max_right r 1).trans hcon.le)
  have h2 := hr ‖x‖ ((le_max_left r 1).trans hcon.le)
  rw [div_lt_iff₀ h1] at h2
  have h3 : ∑ j, max (a j x) 0 ≤ ∑ _j : J, C * (1 + log (1 + ‖x‖)) :=
    Finset.sum_le_sum fun j _ => max_le (hx j) (by
      have := log_nonneg (show 1 ≤ 1 + ‖x‖ by linarith)
      positivity)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h3
  have := hg x
  linarith

end functionals

/-! ## The integrated intensity is at least about the intensity anywhere in it -/

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

/-- `w ⬝ φ` at `v` in the window `i`, as a linear function of `φ`. -/
def at' (i : ι) (v : ℝ) : E →ₗ[ℝ] ℝ := d.level i + v • d.slope i

lemma at'_eq (i : ι) (v : ℝ) (φ : E) : at' d i v φ = d.lin φ i v := by
  simp [at', Watch.lin, mul_comm]

/-- A place in a window or at its start: there are short stretches of the window next to it. -/
lemma near_stretch {i : ι} {v₀ : ℝ} (h1 : v₀ ≤ d.hi i) (h2 : ∀ p, d.lo i = some p → p ≤ v₀) :
    ∃ δ, 0 < δ ∧ ∀ η, 0 < η → η ≤ δ → ∃ q, Ioc q (q + η) ⊆ d.stretch i ∧ ∀ v ∈ Ioc q (q + η), |v - v₀| ≤ η := by
  have left : (∃ δ, 0 < δ ∧ Ioc (v₀ - δ) v₀ ⊆ d.stretch i) ∨ ∃ δ, 0 < δ ∧ Ioc v₀ (v₀ + δ) ⊆ d.stretch i := by
    rcases h : d.lo i with _ | p
    · exact Or.inl ⟨1, one_pos, by rw [stretch_none d h]; exact fun v hv => hv.2.trans h1⟩
    · rw [stretch_some d h]
      rcases (h2 p h).eq_or_lt with h3 | h3
      · refine Or.inr ⟨d.hi i - v₀, by have := d.length i p h; linarith, fun v hv => ⟨by rw [h3]; exact hv.1, ?_⟩⟩
        have := hv.2; linarith
      · exact Or.inl ⟨v₀ - p, by linarith, fun v hv => ⟨by have := hv.1; linarith, hv.2.trans h1⟩⟩
  rcases left with ⟨δ, hδ, hs⟩ | ⟨δ, hδ, hs⟩
  · refine ⟨δ, hδ, fun η hη hηδ => ⟨v₀ - η, fun v hv => hs ⟨by linarith [hv.1], by linarith [hv.2]⟩, fun v hv => ?_⟩⟩
    rw [abs_le]; constructor <;> linarith [hv.1, hv.2]
  · refine ⟨δ, hδ, fun η hη hηδ => ⟨v₀, fun v hv => hs ⟨hv.1, by linarith [hv.2]⟩, fun v hv => ?_⟩⟩
    rw [abs_le]; constructor <;> linarith [hv.1, hv.2]

lemma piece_le_area {φ : E} (hφ : φ ∈ d.range) (i : ι) : d.piece φ i ≤ d.area φ (d.group i) :=
  Finset.single_le_sum (f := fun i => d.piece φ i) (fun i _ => (piece_pos d hφ i).le) (by simp)

/-- The log of the integrated intensity is at least the log of the intensity at any place of a window,
less a multiple of the log of the length of the parameters. -/
lemma lin_le_log_area {i : ι} {v₀ : ℝ} (h1 : v₀ ≤ d.hi i) (h2 : ∀ p, d.lo i = some p → p ≤ v₀) :
    ∃ K, 0 ≤ K ∧ ∀ φ ∈ d.range,
      d.lin φ i v₀ ≤ log (d.area φ (d.group i)) + K * (1 + log (1 + ‖φ‖)) := by
  obtain ⟨δ, hδ, hs⟩ := near_stretch d h1 h2
  set B := ‖(d.slope i).toContinuousLinearMap‖ with hB
  have hB0 : 0 ≤ B := norm_nonneg _
  have hslope : ∀ φ, |d.slope i φ| ≤ B * ‖φ‖ := fun φ => by
    simpa using (d.slope i).toContinuousLinearMap.le_opNorm φ
  have hδ' : 0 < 1 / δ := by positivity
  have k1 : 0 ≤ log (1 + 1 / δ) := log_nonneg (by linarith)
  have k2 : 0 ≤ log (1 + B) := log_nonneg (by linarith)
  refine ⟨1 + log (1 + 1 / δ) + log (1 + B), by positivity, fun φ hφ => ?_⟩
  set b := |d.slope i φ| with hb
  have hb0 : 0 ≤ b := abs_nonneg _
  set η := min δ (1 / (1 + b)) with hη
  have hη0 : 0 < η := lt_min hδ (by positivity)
  obtain ⟨q, hq, hqv⟩ := hs η hη0 (min_le_left _ _)
  have hbη : b * η ≤ 1 := by
    calc b * η ≤ b * (1 / (1 + b)) := by gcongr; exact min_le_right _ _
      _ ≤ 1 := by rw [mul_one_div, div_le_one (by positivity)]; linarith
  have hpiece : η * exp (d.lin φ i v₀ - 1) ≤ d.piece φ i := by
    calc η * exp (d.lin φ i v₀ - 1) = ∫ _v in Ioc q (q + η), exp (d.lin φ i v₀ - 1) := by
          simp [hη0.le]
      _ ≤ ∫ v in Ioc q (q + η), exp (d.lin φ i v) := by
          refine setIntegral_mono_on (by simp) ((piece_integrable d hφ i).mono_set hq) measurableSet_Ioc
            fun v hv => exp_le_exp.2 ?_
          have e : d.lin φ i v = d.lin φ i v₀ + d.slope i φ * (v - v₀) := by unfold Watch.lin; ring
          have h3 : |d.slope i φ * (v - v₀)| ≤ 1 := by
            rw [abs_mul]; exact (mul_le_mul_of_nonneg_left (hqv v hv) hb0).trans hbη
          rw [e]; linarith [(abs_le.1 h3).1]
      _ ≤ _ := setIntegral_mono_set (piece_integrable d hφ i) (ae_of_all _ fun v => (exp_pos _).le)
          (ae_of_all _ hq)
  have h3 := log_le_log (by positivity) (hpiece.trans (piece_le_area d hφ i))
  rw [log_mul hη0.ne' (exp_pos _).ne', log_exp] at h3
  have h4 : -log η ≤ log (1 + 1 / δ) + log (1 + B) + log (1 + ‖φ‖) := by
    rw [← log_mul (by positivity) (by positivity), ← log_mul (by positivity) (by positivity), ← log_inv]
    refine log_le_log (by positivity) ?_
    have hφ0 := norm_nonneg φ
    have h5 : 1 + b ≤ (1 + B) * (1 + ‖φ‖) := by nlinarith [hslope φ]
    have h6 : 0 < 1 / δ := by positivity
    have h7 : 1 ≤ (1 + B) * (1 + ‖φ‖) := by linarith
    rw [mul_assoc]
    rcases min_choice δ (1 / (1 + b)) with h | h
    · rw [hη, h, ← one_div]; nlinarith
    · rw [hη, h, one_div, inv_inv]; nlinarith
  have h8 : 0 ≤ log (1 + ‖φ‖) := log_nonneg (by linarith [norm_nonneg φ])
  nlinarith [mul_nonneg k1 h8, mul_nonneg k2 h8]

/-- What a window from age 0 of a power law adds. -/
lemma piece_none {φ : E} (hφ : φ ∈ d.range) {i : ι} (h : d.lo i = none) :
    0 < d.slope i φ ∧ d.piece φ i = exp (d.lin φ i (d.hi i)) / d.slope i φ := by
  have hb : 0 < d.slope i φ := hφ i (by by_contra hp; exact d.late i hp h)
  refine ⟨hb, ?_⟩
  have e : (fun v => exp (d.lin φ i v)) = fun v => exp (d.level i φ) * exp (d.slope i φ * v) := by
    ext v; rw [Watch.lin, exp_add]
  rw [Watch.piece, e, stretch_none d h, integral_const_mul, integral_exp_mul_Iic hb, ← mul_div_assoc,
    ← exp_add, Watch.lin]

/-! ## Lemma 4 -/

/-- Every shape of a power law has a window from age 0. -/
def Fresh (d : Watch E ι γ F) : Prop := ∀ i, d.power i → ∃ i', d.lo i' = none ∧ d.slope i' = d.slope i

/-- The tests of a direction: the ends of the windows, their starts, and the events. -/
def test : ι ⊕ ι ⊕ F → E →ₗ[ℝ] ℝ
  | .inl i => at' d i (d.hi i)
  | .inr (.inl i) => (d.lo i).elim (-d.slope i) fun p => at' d i p
  | .inr (.inr f) => -at' d (d.at f) (d.v f)

lemma test_direction (hn : ∀ x, ¬ d.Direction x) (x : E) (hx : x ≠ 0) : ∃ j, 0 < test d j x := by
  by_contra hcon
  push Not at hcon
  have hw : ∀ i, ∀ v ∈ d.stretch i, d.lin x i v ≤ 0 := by
    intro i v hv
    have h1 : d.lin x i (d.hi i) ≤ 0 := by simpa [test, at'_eq] using hcon (.inl i)
    have h2 := hcon (.inr (.inl i))
    rcases h : d.lo i with _ | p
    · rw [stretch_none d h] at hv
      have h3 : 0 ≤ d.slope i x := by simpa [test, h] using h2
      have := mul_le_mul_of_nonneg_left (show v ≤ d.hi i from hv) h3
      unfold Watch.lin at h1 ⊢; linarith
    · rw [stretch_some d h] at hv
      have h3 : d.lin x i p ≤ 0 := by simpa [test, h, at'_eq] using h2
      unfold Watch.lin at h1 h3 ⊢
      rcases le_total 0 (d.slope i x) with h4 | h4
      · have := mul_le_mul_of_nonneg_left hv.2 h4; linarith
      · have := mul_le_mul_of_nonpos_left hv.1.le h4; linarith
  refine hn x ⟨hx, fun f => le_antisymm (hw _ _ (event_mem d f)) ?_, hw⟩
  have := hcon (.inr (.inr f))
  simpa [test, at'_eq] using this

/-- What a cluster of `n` events and integrated intensity `H` adds is at most this, by the bounds `C` and
`c` of the tails: with an event `C - c |log H| - n log H`, and without one `C - c (log H)₊`. -/
noncomputable def cap (C c : ℝ) (n : ℕ) (H : ℝ) : ℝ :=
  if n = 0 then C - c * max (log H) 0 else C - c * |log H| - n * log H

/-- The events' part and the caps of the clusters, with the log of each integrated intensity shared out
over its events. -/
lemma capped_split (C c : ℝ) (φ : E) : d.events φ + ∑ g, cap C c (d.count g) (d.area φ g) =
    ∑ f, (d.lin φ (d.at f) (d.v f) - log (d.area φ (d.group (d.at f)))) +
      ∑ g, (cap C c (d.count g) (d.area φ g) + d.count g * log (d.area φ g)) := by
  rw [Finset.sum_sub_distrib, RecurrentFrailtyUnbounded.sum_count d fun g => log (d.area φ g)]
  simp only [Finset.sum_add_distrib, Watch.events]
  ring

lemma logLik_le_capped {μ : Measure ℝ} (hμ : IsFrailty μ) {C c : ℝ} (hC : 0 ≤ C)
    (ht : Tails μ (Fintype.card F) C c) {φ : E} (hφ : φ ∈ d.range) :
    d.logLik φ μ ≤ d.events φ + ∑ g, cap C c (d.count g) (d.area φ g) := by
  unfold Watch.logLik
  have h : ∀ g, psi μ (d.count g) (d.area φ g) ≤ cap C c (d.count g) (d.area φ g) := fun g => by
    rcases area_pos_or d g with hp | ⟨h0, hz⟩
    · by_cases h0 : d.count g = 0
      · have := ht.2 _ (hp φ hφ)
        simpa [cap, h0, chi] using this
      · have := ht.1 (d.count g) (Nat.one_le_iff_ne_zero.2 h0) (Finset.card_le_univ _) _ (hp φ hφ)
        simp only [cap, h0, chi, ite_false] at this ⊢
        linarith
    · rw [h0, hz, RecurrentFrailtyUnbounded.psi_zero_zero hμ]; simpa [cap] using hC
  linarith [Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => h g]

/-- Lemma 4 for whatever is at most the events' part and the caps of the clusters. -/
theorem good_bounded_capped (hn : ∀ x, ¬ d.Direction x) {C c : ℝ} (hc : 0 < c) (M : ℝ) :
    ∃ R, 0 ≤ R ∧ ∀ φ ∈ d.range, -M ≤ d.events φ + ∑ g, cap C c (d.count g) (d.area φ g) →
      ‖φ‖ ≤ R ∧ ∀ i, d.lo i = none → exp (-R) ≤ d.slope i φ := by
  -- one constant for all the places that count
  choose k1 k1p k1h using fun i => lin_le_log_area d (i := i) (v₀ := d.hi i) le_rfl fun p h => (d.length i p h).le
  choose k2 k2p k2h using fun f => lin_le_log_area d (i := d.at f) (v₀ := d.v f) (d.inside f).1
    fun p h => ((d.inside f).2 p h).le
  have h3 : ∀ i, ∃ K, 0 ≤ K ∧ ∀ p, d.lo i = some p → ∀ φ ∈ d.range,
      d.lin φ i p ≤ log (d.area φ (d.group i)) + K * (1 + log (1 + ‖φ‖)) := fun i => by
    rcases h : d.lo i with _ | p
    · exact ⟨0, le_rfl, fun p hp => by simp at hp⟩
    · obtain ⟨K, hK, hh⟩ := lin_le_log_area d (i := i) (v₀ := p) (d.length i p h).le
        (fun p' hp' => by rw [h] at hp'; exact le_of_eq (Option.some.inj hp').symm)
      exact ⟨K, hK, fun p' hp' => by rw [← Option.some.inj hp']; exact hh⟩
  choose k3 k3p k3h using h3
  set K := ∑ i, k1 i + ∑ f, k2 f + ∑ i, k3 i with hK
  have s1 := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => k1p i
  have s2 := Finset.sum_nonneg fun f (_ : f ∈ Finset.univ) => k2p f
  have s3 := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => k3p i
  have hK0 : 0 ≤ K := by positivity
  have b1 : ∀ i, k1 i ≤ K := fun i => by
    have := Finset.single_le_sum (fun i _ => k1p i) (Finset.mem_univ i); linarith
  have b2 : ∀ f, k2 f ≤ K := fun f => by
    have := Finset.single_le_sum (fun f _ => k2p f) (Finset.mem_univ f); linarith
  have b3 : ∀ i, k3 i ≤ K := fun i => by
    have := Finset.single_le_sum (fun i _ => k3p i) (Finset.mem_univ i); linarith
  set N : ℝ := (Fintype.card F : ℝ) with hN
  set G : ℝ := (Fintype.card γ : ℝ) with hG
  have hN0 : 0 ≤ N := Nat.cast_nonneg _
  have hG0 : 0 ≤ G := Nat.cast_nonneg _
  -- the slack, as a multiple of `1 + log (1 + ‖φ‖)`
  set Q := |M| + N * K + (G + 1) * |C| with hQ
  have hQ0 : 0 ≤ Q := by positivity
  set D := Q + Q / c + K with hD
  have hD0 : 0 ≤ D := by positivity
  obtain ⟨R, hR0, hR⟩ := bounded_of_log (test d) (test_direction d hn) hD0
  -- the bounds at one good point
  have main : ∀ φ ∈ d.range, -M ≤ d.events φ + ∑ g, cap C c (d.count g) (d.area φ g) →
      (∀ i, log (d.area φ (d.group i)) ≤ Q / c * (1 + log (1 + ‖φ‖))) ∧
      ∀ f, |log (d.area φ (d.group (d.at f)))| ≤ Q / c * (1 + log (1 + ‖φ‖)) ∧
        -(Q * (1 + log (1 + ‖φ‖))) ≤ d.lin φ (d.at f) (d.v f) - log (d.area φ (d.group (d.at f))) := by
    intro φ hφ hL
    set U := 1 + log (1 + ‖φ‖) with hU
    have hU1 : 1 ≤ U := by
      have := log_nonneg (show 1 ≤ 1 + ‖φ‖ by linarith [norm_nonneg φ]); linarith
    rw [capped_split] at hL
    set a := fun f => d.lin φ (d.at f) (d.v f) - log (d.area φ (d.group (d.at f))) with ha
    set h := fun g => cap C c (d.count g) (d.area φ g) + d.count g * log (d.area φ g) with hh
    have haU : ∀ f, a f ≤ K * U := fun f => by
      have h1 := k2h f φ hφ
      have h2 := mul_le_mul_of_nonneg_right (b2 f) (show 0 ≤ U by linarith)
      simp only [ha]; linarith
    have hh1 : ∀ g, 0 < d.area φ g → d.count g ≠ 0 → h g ≤ |C| - c * |log (d.area φ g)| := fun g hg h0 => by
      simp only [hh, cap, h0, ite_false]; linarith [le_abs_self C]
    have hh0 : ∀ g, 0 < d.area φ g → h g ≤ |C| - c * max (log (d.area φ g)) 0 := fun g hg => by
      by_cases h0 : d.count g = 0
      · simp only [hh, cap, h0, ite_true, Nat.cast_zero, zero_mul, add_zero]; linarith [le_abs_self C]
      · have := hh1 g hg h0
        have h4 : max (log (d.area φ g)) 0 ≤ |log (d.area φ g)| := max_le (le_abs_self _) (abs_nonneg _)
        have := mul_le_mul_of_nonneg_left h4 hc.le
        linarith
    have hhC : ∀ g, h g ≤ |C| := fun g => by
      rcases area_pos_or d g with hp | ⟨h0, hz⟩
      · have := hh0 g (hp φ hφ)
        have : 0 ≤ c * max (log (d.area φ g)) 0 := mul_nonneg hc.le (le_max_right _ _)
        linarith
      · simp only [hh, h0, hz, cap]
        simpa using le_abs_self C
    have hsa : ∑ f, a f ≤ N * (K * U) := by
      have := Finset.sum_le_sum fun f (_ : f ∈ Finset.univ) => haU f
      simpa [hN] using this
    have hsh : ∑ g, h g ≤ G * |C| := by
      have := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => hhC g
      simpa [hG] using this
    have hMa : -M ≥ -|M| := neg_le_neg (le_abs_self M)
    have hQU : |M| + N * (K * U) + (G + 1) * |C| ≤ Q * U := by
      have h1 := mul_le_mul_of_nonneg_left hU1 (abs_nonneg M)
      have h2 := mul_le_mul_of_nonneg_left hU1 (show 0 ≤ (G + 1) * |C| by positivity)
      rw [hQ]; nlinarith
    have hg1 : ∀ g, ∑ g, h g ≤ h g + G * |C| := fun g => by
      have := FrailtyExists.term_ge (U := |C|) (S := ∑ g, h g) (abs_nonneg C) hhC le_rfl g
      linarith
    have hf1 : ∀ f, ∑ f, a f ≤ a f + N * (K * U) := fun f => by
      have := FrailtyExists.term_ge (U := K * U) (S := ∑ f, a f) (by positivity) haU le_rfl f
      linarith
    refine ⟨fun i => ?_, fun f => ⟨?_, ?_⟩⟩
    · have h1 := hh0 (d.group i) (area_pos_of_window d hφ i)
      have h2 := hg1 (d.group i)
      have h3 : c * max (log (d.area φ (d.group i))) 0 ≤ Q * U := by linarith
      have h4 : log (d.area φ (d.group i)) ≤ max (log (d.area φ (d.group i))) 0 := le_max_left _ _
      have h5 : max (log (d.area φ (d.group i))) 0 ≤ Q * U / c := by rw [le_div_iff₀ hc]; linarith
      calc _ ≤ Q * U / c := h4.trans h5
        _ = _ := by ring
    · have h0 : d.count (d.group (d.at f)) ≠ 0 := Finset.card_ne_zero.2 ⟨f, by simp⟩
      have h1 := hh1 (d.group (d.at f)) (area_pos_of_window d hφ (d.at f)) h0
      have h2 := hg1 (d.group (d.at f))
      have h3 : c * |log (d.area φ (d.group (d.at f)))| ≤ Q * U := by linarith
      calc _ ≤ Q * U / c := by rw [le_div_iff₀ hc]; linarith
        _ = _ := by ring
    · have := hf1 f
      have h4 : 0 ≤ |C| := abs_nonneg C
      show -(Q * U) ≤ a f
      linarith
  set B : ι → ℝ := fun i => ‖(at' d i (d.hi i)).toContinuousLinearMap‖ with hB
  have hB0 : ∀ i, 0 ≤ B i := fun i => norm_nonneg _
  have hBs : ∀ i, B i ≤ ∑ i, B i := fun i => Finset.single_le_sum (fun i _ => hB0 i) (Finset.mem_univ i)
  have hBs0 : 0 ≤ ∑ i, B i := Finset.sum_nonneg fun i _ => hB0 i
  have hlR : 0 ≤ log (1 + R) := log_nonneg (by linarith)
  have hQc : 0 ≤ Q / c := by positivity
  refine ⟨R + (∑ i, B i) * R + Q / c * (1 + log (1 + R)), by positivity, fun φ hφ hL => ?_⟩
  obtain ⟨m1, m2⟩ := main φ hφ hL
  have hφ0 := norm_nonneg φ
  set U := 1 + log (1 + ‖φ‖) with hU
  have hU1 : 1 ≤ U := by
    have := log_nonneg (show 1 ≤ 1 + ‖φ‖ by linarith); linarith
  have hKU : ∀ k, k ≤ K → k * U ≤ K * U := fun k hk => mul_le_mul_of_nonneg_right hk (by linarith)
  have hQU0 : 0 ≤ Q * U := by positivity
  have hKU0 : 0 ≤ K * U := by positivity
  have hQcU0 : 0 ≤ Q / c * U := by positivity
  have hDU : D * U = Q * U + Q / c * U + K * U := by rw [hD]; ring
  have hφR : ‖φ‖ ≤ R := by
    refine hR φ fun j => ?_
    rcases j with i | i | f
    · have h1 := k1h i φ hφ
      have h2 := m1 i
      have h3 := hKU _ (b1 i)
      show at' d i (d.hi i) φ ≤ D * U
      rw [at'_eq]; linarith
    · rcases h : d.lo i with _ | p
      · have h1 : 0 < d.slope i φ := (piece_none d hφ h).1
        have h2 : test d (.inr (.inl i)) φ = -d.slope i φ := by simp [test, h]
        rw [h2]
        have : 0 ≤ D * U := by positivity
        linarith
      · have h1 := k3h i p h φ hφ
        have h2 := m1 i
        have h3 := hKU _ (b3 i)
        have h4 : test d (.inr (.inl i)) φ = d.lin φ i p := by simp [test, h, at'_eq]
        rw [h4]; linarith
    · obtain ⟨h1, h2⟩ := m2 f
      have h3 := (abs_le.1 h1).1
      have h4 : test d (.inr (.inr f)) φ = -d.lin φ (d.at f) (d.v f) := by simp [test, at'_eq]
      rw [h4]; linarith
  have hBR : 0 ≤ (∑ i, B i) * R := by positivity
  have hQR : 0 ≤ Q / c * (1 + log (1 + R)) := by positivity
  refine ⟨by linarith, fun i hi => ?_⟩
  obtain ⟨hb, hp⟩ := piece_none d hφ hi
  have h1 := log_le_log (piece_pos d hφ i) (piece_le_area d hφ i)
  rw [hp, log_div (exp_pos _).ne' hb.ne', log_exp] at h1
  have h2 : |d.lin φ i (d.hi i)| ≤ B i * ‖φ‖ := by
    rw [← at'_eq]
    simpa using (at' d i (d.hi i)).toContinuousLinearMap.le_opNorm φ
  have h3 : B i * ‖φ‖ ≤ (∑ i, B i) * R := mul_le_mul (hBs i) hφR hφ0 hBs0
  have h4 : Q / c * U ≤ Q / c * (1 + log (1 + R)) := by
    refine mul_le_mul_of_nonneg_left ?_ hQc
    have := log_le_log (by linarith : 0 < 1 + ‖φ‖) (by linarith : 1 + ‖φ‖ ≤ 1 + R)
    linarith
  have h5 := m1 i
  have h6 := (abs_le.1 h2).1
  rw [← le_log_iff_exp_le hb]
  linarith

/-- **Lemma 4** of recurrent_frailty.rst (no way out at a bounded variance). Without a direction the
parameters where the log-likelihood is at least `-M`, at any of the laws with the same `Tails`, are
bounded; and the shapes there are not near 0. -/
theorem recurrent_good_bounded (hn : ∀ x, ¬ d.Direction x) {C c : ℝ} (hc : 0 < c) (M : ℝ) :
    ∃ R, 0 ≤ R ∧ ∀ φ ∈ d.range, ∀ μ, IsFrailty μ → Tails μ (Fintype.card F) C c → -M ≤ d.logLik φ μ →
      ‖φ‖ ≤ R ∧ ∀ i, d.lo i = none → exp (-R) ≤ d.slope i φ := by
  obtain ⟨R, hR, h⟩ := good_bounded_capped d hn (C := max C 0) hc M
  refine ⟨R, hR, fun φ hφ μ hμ ht hL => h φ hφ (hL.trans (logLik_le_capped d hμ (le_max_right _ _) ?_ hφ))⟩
  exact ⟨fun D h1 h2 H hH => (ht.1 D h1 h2 H hH).trans (by linarith [le_max_left C 0]),
    fun H hH => (ht.2 H hH).trans (by linarith [le_max_left C 0])⟩

/-! ## A best answer at a bounded variance -/

lemma log_area_continuousOn (g : γ) : ContinuousOn (fun φ => log (d.area φ g)) d.range :=
  (recurrent_log_area_convex d g).continuousOn (range_isOpen d)

lemma logLik_continuousOn {T : Type*} [TopologicalSpace T] {law : T → Measure ℝ} {K : Set T}
    (hF : ∀ t ∈ K, IsFrailty (law t)) (hc : ∀ D H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) :
    ContinuousOn (fun q : E × T => d.logLik q.1 (law q.2)) (d.range ×ˢ K) := by
  unfold Watch.logLik Watch.events
  refine ContinuousOn.add (continuousOn_finsetSum _ fun f _ => ?_) (continuousOn_finsetSum _ fun g _ => ?_)
  · have h1 : Continuous fun q : E × T => at' d (d.at f) (d.v f) q.1 :=
      (at' d (d.at f) (d.v f)).continuous_of_finiteDimensional.comp continuous_fst
    simpa only [at'_eq] using h1.continuousOn
  · rcases area_pos_or d g with hp | ⟨h0, hz⟩
    · refine ContinuousOn.log ?_ fun q hq => ((hF q.2 hq.2).mass_pos _ (hp _ hq.1)).ne'
      have h1 : ContinuousOn (fun q : E × T => d.area q.1 g) (d.range ×ˢ K) := by
        have h2 : ContinuousOn (fun φ => d.area φ g) d.range :=
          ((log_area_continuousOn d g).rexp).congr fun φ hφ => (exp_log (hp φ hφ)).symm
        exact h2.comp continuousOn_fst fun q hq => hq.1
      exact (FrailtyExists.mass_continuousOn hF (d.count g) (hc _)).comp
        (f := fun q : E × T => (q.2, d.area q.1 g)) (continuousOn_snd.prodMk h1)
        fun q hq => ⟨hq.2, hp _ hq.1⟩
    · refine (continuousOn_const (c := (0 : ℝ))).congr fun q hq => ?_
      simp only [h0, hz]
      exact RecurrentFrailtyUnbounded.psi_zero_zero (hF q.2 hq.2)

/-- A best answer over a closed set `Z` of the parameters and a compact set `K`, for any continuous
function that is at most the events' part and the caps of the clusters. -/
theorem best_of_capped {T : Type*} [TopologicalSpace T] {L : E → T → ℝ} {K : Set T} {Z : Set E}
    (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (hZ : IsClosed Z) (hr : (Z ∩ d.range).Nonempty)
    (hK : IsCompact K) (hK0 : K.Nonempty) {C c : ℝ} (hc0 : 0 < c)
    (ht : ∀ φ ∈ d.range, ∀ t ∈ K, L φ t ≤ d.events φ + ∑ g, cap C c (d.count g) (d.area φ g))
    (hc : ContinuousOn (fun q : E × T => L q.1 q.2) (d.range ×ˢ K)) :
    ∃ φ ∈ Z ∩ d.range, ∃ t ∈ K, ∀ φ' ∈ Z ∩ d.range, ∀ t' ∈ K, L φ' t' ≤ L φ t := by
  obtain ⟨t₀, ht₀⟩ := hK0
  obtain ⟨φ₀, hφZ, hφ₀⟩ := hr
  obtain ⟨R, -, hR⟩ := good_bounded_capped d hn (C := C) hc0 (-L φ₀ t₀)
  obtain ⟨Q, hQe⟩ : ∃ Q : Set E, ∀ φ, φ ∈ Q ↔ (‖φ‖ ≤ R ∧ ∀ i, d.lo i = none → exp (-R) ≤ d.slope i φ) ∧ φ ∈ Z :=
    ⟨{φ | _}, fun _ => Iff.rfl⟩
  have := FiniteDimensional.proper_real E
  have hQ : IsCompact Q := by
    have : Q = (Metric.closedBall 0 R ∩ ⋂ i ∈ {i | d.lo i = none}, {φ | exp (-R) ≤ d.slope i φ}) ∩ Z := by
      ext φ; rw [hQe]; simp
    rw [this]
    exact ((isCompact_closedBall _ _).inter_right (isClosed_biInter fun i _ =>
      isClosed_le continuous_const (d.slope i).continuous_of_finiteDimensional)).inter_right hZ
  have hQr : Q ⊆ d.range := fun φ hφ i hi => by
    obtain ⟨i', h1, h2⟩ := hf i hi
    rw [← h2]
    exact (exp_pos _).trans_le (((hQe φ).1 hφ).1.2 i' h1)
  have hin : ∀ φ' ∈ Z ∩ d.range, ∀ t' ∈ K, L φ₀ t₀ ≤ L φ' t' → φ' ∈ Q :=
    fun φ' hφ' t' ht' h => (hQe φ').2 ⟨hR φ' hφ'.2 (by rw [neg_neg]; exact h.trans (ht φ' hφ'.2 t' ht')), hφ'.1⟩
  have h1Q := hin φ₀ ⟨hφZ, hφ₀⟩ t₀ ht₀ le_rfl
  obtain ⟨q, hq, hbest⟩ := (hQ.prod hK).exists_isMaxOn ⟨(φ₀, t₀), h1Q, ht₀⟩ (hc.mono (prod_mono hQr (le_refl K)))
  have hb : ∀ φ' ∈ Q, ∀ t' ∈ K, L φ' t' ≤ L q.1 q.2 := fun φ' h t' h' => isMaxOn_iff.1 hbest (φ', t') ⟨h, h'⟩
  refine ⟨q.1, ⟨((hQe _).1 hq.1).2, hQr hq.1⟩, q.2, hq.2, fun φ' hφ' t' ht' => ?_⟩
  rcases le_total (L φ' t') (L φ₀ t₀) with h | h
  · exact h.trans (hb _ h1Q _ ht₀)
  · exact hb _ (hin φ' hφ' t' ht' h) _ ht'

/-- **Theorems 2 and 14 at a bounded variance**, of recurrent_frailty.rst, for any compact set `K` of laws
of one family: without a direction there is a best answer over the parameters (in a closed set `Z` of them)
and `K`. (With one law in `K` it is the best at a given variance, of Theorem 6.) -/
theorem recurrent_best_bounded {T : Type*} [TopologicalSpace T] {law : T → Measure ℝ} {K : Set T} {Z : Set E}
    (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (hZ : IsClosed Z) (hr : (Z ∩ d.range).Nonempty)
    (hK : IsCompact K) (hK0 : K.Nonempty)
    (hF : ∀ t ∈ K, IsFrailty (law t)) {C c : ℝ} (hc0 : 0 < c)
    (ht : ∀ t ∈ K, Tails (law t) (Fintype.card F) C c)
    (hc : ∀ D H, 0 < H → ContinuousOn (fun t => mass (law t) D H) K) :
    ∃ φ ∈ Z ∩ d.range, ∃ t ∈ K, ∀ φ' ∈ Z ∩ d.range, ∀ t' ∈ K, d.logLik φ' (law t') ≤ d.logLik φ (law t) :=
  best_of_capped d (L := fun φ t => d.logLik φ (law t)) hn hf hZ hr hK hK0 (C := max C 0) hc0
    (fun _ hφ t h => logLik_le_capped d (hF t h) (le_max_right _ _)
      ⟨fun D h1 h2 H hH => ((ht t h).1 D h1 h2 H hH).trans (by linarith [le_max_left C 0]),
        fun H hH => ((ht t h).2 H hH).trans (by linarith [le_max_left C 0])⟩ hφ)
    (logLik_continuousOn d hF hc)

end Surpyval.RecurrentFrailtyBounded

#print axioms Surpyval.RecurrentFrailtyBounded.recurrent_good_bounded
#print axioms Surpyval.RecurrentFrailtyBounded.recurrent_best_bounded
