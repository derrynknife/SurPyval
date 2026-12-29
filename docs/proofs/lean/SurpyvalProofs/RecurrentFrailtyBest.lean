import SurpyvalProofs.RecurrentFrailtyBounded
import SurpyvalProofs.FrailtyEnd

/-!
# Recurrent events with a frailty: when there is a best answer

Lemma 5 and Theorems 2, 14 and 19 of `recurrent_frailty.rst`: for the gamma and the log-normal frailty, for
the shared model and for the one with types of event.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyBounded

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyBest

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

/-! ## Lemma 5 -/

/-- The event `f` is before the end of a window of its cluster where the intensity is the same function:
its own window, or another one with the same covariates. -/
def Before (d : Watch E ι γ F) (f : F) : Prop := ∃ i, d.group i = d.group (d.at f) ∧
  d.level i = d.level (d.at f) ∧ d.slope i = d.slope (d.at f) ∧ d.v f < d.hi i

/-- Every slope that an event has is 0 for all parameters (a constant rate), or some event with it is
before the end of such a window. -/
def Early (d : Watch E ι γ F) : Prop := ∀ f, d.slope (d.at f) = 0 ∨
  ∃ f', d.slope (d.at f') = d.slope (d.at f) ∧ Before d f'

/-- A short stretch of a window on which the intensity is not below `exp k`. -/
lemma area_of_stretch {φ : E} (hφ : φ ∈ d.range) {i : ι} {q η k : ℝ} (hη : 0 < η)
    (hq : Ioc q (q + η) ⊆ d.stretch i) (hk : ∀ v ∈ Ioc q (q + η), k ≤ d.lin φ i v) :
    k + log η ≤ log (d.area φ (d.group i)) := by
  have h1 : η * exp k ≤ d.piece φ i := by
    calc η * exp k = ∫ _v in Ioc q (q + η), exp k := by simp [hη.le]
      _ ≤ ∫ v in Ioc q (q + η), exp (d.lin φ i v) :=
          setIntegral_mono_on (by simp) ((piece_integrable d hφ i).mono_set hq) measurableSet_Ioc
            fun v hv => exp_le_exp.2 (hk v hv)
      _ ≤ _ := setIntegral_mono_set (piece_integrable d hφ i) (ae_of_all _ fun v => (exp_pos _).le)
          (ae_of_all _ hq)
  have h2 := log_le_log (by positivity) (h1.trans (piece_le_area d hφ i))
  rw [log_mul hη.ne' (exp_pos k).ne', log_exp] at h2
  linarith

lemma lin_move (φ : E) (i : ι) (v v₀ : ℝ) : d.lin φ i v = d.lin φ i v₀ + d.slope i φ * (v - v₀) := by
  unfold Watch.lin; ring

/-- An event's term is at most the log of its slope, and a constant. -/
lemma term_le (f : F) : ∃ C, 0 ≤ C ∧ ∀ φ ∈ d.range,
    d.lin φ (d.at f) (d.v f) - log (d.area φ (d.group (d.at f))) ≤
      C + log (1 + max (d.slope (d.at f) φ) 0) := by
  obtain ⟨δ, hδ, hs⟩ : ∃ δ, 0 < δ ∧ Ioc (d.v f - δ) (d.v f) ⊆ d.stretch (d.at f) := by
    obtain ⟨h1, h2⟩ := d.inside f
    rcases h : d.lo (d.at f) with _ | p
    · exact ⟨1, one_pos, by rw [stretch_none d h]; exact fun v hv => hv.2.trans h1⟩
    · refine ⟨d.v f - p, by have := h2 p h; linarith, ?_⟩
      rw [stretch_some d h]
      exact fun v hv => ⟨by have := hv.1; linarith, hv.2.trans h1⟩
  have hδ' : 0 < 1 / δ := by positivity
  have k1 : 0 ≤ log (1 + 1 / δ) := log_nonneg (by linarith)
  refine ⟨1 + log (1 + 1 / δ), by positivity, fun φ hφ => ?_⟩
  set b := max (d.slope (d.at f) φ) 0 with hb
  have hb0 : 0 ≤ b := le_max_right _ _
  set η := min δ (1 / (1 + b)) with hη
  have hη0 : 0 < η := lt_min hδ (by positivity)
  have hbη : b * η ≤ 1 := by
    calc b * η ≤ b * (1 / (1 + b)) := by gcongr; exact min_le_right _ _
      _ ≤ 1 := by rw [mul_one_div, div_le_one (by positivity)]; linarith
  have h1 := area_of_stretch d hφ (i := d.at f) (q := d.v f - η) (η := η)
    (k := d.lin φ (d.at f) (d.v f) - 1) hη0
    (fun v hv => hs ⟨by have := hv.1; have := min_le_left δ (1 / (1 + b)); linarith, by have := hv.2; linarith⟩)
    fun v hv => by
      rw [lin_move d φ (d.at f) v (d.v f)]
      have h2 : -η ≤ v - d.v f := by linarith [hv.1]
      have h3 : v - d.v f ≤ 0 := by linarith [hv.2]
      have h4 := mul_le_mul_of_nonneg_left h2 hb0
      have h5 := mul_le_mul_of_nonpos_right (le_max_left (d.slope (d.at f) φ) 0) h3
      have h6 : b * (v - d.v f) ≤ d.slope (d.at f) φ * (v - d.v f) := h5
      linarith
  have h4 : -log η ≤ log (1 + 1 / δ) + log (1 + b) := by
    rw [← log_mul (by positivity) (by positivity), ← log_inv]
    refine log_le_log (by positivity) ?_
    rcases min_choice δ (1 / (1 + b)) with h | h
    · rw [hη, h, ← one_div]; nlinarith
    · rw [hη, h, one_div, inv_inv]; nlinarith
  linarith

/-- The term of an event before the end of its window falls with its slope. -/
lemma term_early {f : F} (hf : Before d f) : ∃ C e, 0 ≤ C ∧ 0 < e ∧ ∀ φ ∈ d.range,
    0 ≤ d.slope (d.at f) φ → d.lin φ (d.at f) (d.v f) - log (d.area φ (d.group (d.at f))) ≤
      C - e * d.slope (d.at f) φ := by
  obtain ⟨i, hg, hlev, hslo, hv⟩ := hf
  obtain ⟨p, hp, hs⟩ := stretch_part d i
  set e := (d.hi i - d.v f) / 2 with he
  have he0 : 0 < e := by rw [he]; linarith
  set η := min e (d.hi i - p) with hη
  have hη0 : 0 < η := lt_min he0 (by linarith)
  refine ⟨|log η|, e, abs_nonneg _, he0, fun φ hφ hb => ?_⟩
  have h1 := area_of_stretch d hφ (i := i) (q := d.hi i - η) (η := η)
    (k := d.lin φ (d.at f) (d.v f) + e * d.slope (d.at f) φ) hη0
    (fun v hv => hs ⟨by have := hv.1; have := min_le_right e (d.hi i - p); linarith, by have := hv.2; linarith⟩)
    fun v hv => by
      have h0 : d.lin φ i v = d.lin φ (d.at f) v := by unfold Watch.lin; rw [hlev, hslo]
      rw [h0, lin_move d φ (d.at f) v (d.v f)]
      have h2 : e ≤ v - d.v f := by
        have := hv.1; have := min_le_left e (d.hi i - p); linarith
      nlinarith
  rw [hg] at h1
  linarith [neg_abs_le (log η)]

lemma log_line {N e B : ℝ} (hN : 0 < N) (he : 0 < e) (hB : 0 ≤ B) :
    N * log (1 + B) - e * B ≤ e + N * |log (N / e)| := by
  have h1 := log_le_sub_one_of_pos (show 0 < (1 + B) / (N / e) by positivity)
  rw [log_div (by positivity) (by positivity)] at h1
  have h2 := mul_le_mul_of_nonneg_left h1 hN.le
  have h3 : N * ((1 + B) / (N / e) - 1) = e * (1 + B) - N := by field_simp
  have h4 := mul_le_mul_of_nonneg_left (le_abs_self (log (N / e))) hN.le
  linarith

/-- **Lemma 5** of recurrent_frailty.rst (a rate for each cluster). If for each slope some event is
before the end of its window, the events' part less `n g` times the log of each integrated intensity is
bounded. -/
theorem recurrent_rates_bounded (he : Early d) :
    ∃ M, 0 ≤ M ∧ ∀ φ ∈ d.range, d.events φ - ∑ g, d.count g * log (d.area φ g) ≤ M := by
  have hsplit : ∀ φ, d.events φ - ∑ g, d.count g * log (d.area φ g) =
      ∑ f, (d.lin φ (d.at f) (d.v f) - log (d.area φ (d.group (d.at f)))) := fun φ => by
    rw [Finset.sum_sub_distrib, RecurrentFrailtyUnbounded.sum_count d fun g => log (d.area φ g)]; rfl
  simp only [hsplit]
  rcases isEmpty_or_nonempty F with hF | hF
  · exact ⟨0, le_rfl, fun φ _ => by simp⟩
  choose C hC hCh using term_le d
  have h2 : ∀ f, ∃ D e, 0 ≤ D ∧ 0 < e ∧ (Before d f → ∀ φ ∈ d.range,
      0 ≤ d.slope (d.at f) φ → d.lin φ (d.at f) (d.v f) - log (d.area φ (d.group (d.at f))) ≤
        D - e * d.slope (d.at f) φ) := fun f => by
    by_cases hf : Before d f
    · obtain ⟨D, e, a, b, c⟩ := term_early d hf; exact ⟨D, e, a, b, fun _ => c⟩
    · exact ⟨0, 1, le_rfl, one_pos, fun h => absurd h hf⟩
  choose D e hD he0 hDh using h2
  set N : ℝ := (Fintype.card F : ℝ) with hN
  have hN0 : 0 < N := by rw [hN]; exact_mod_cast Fintype.card_pos
  have hX : ∀ f, 0 ≤ D f + e f + N * |log (N / e f)| := fun f => by
    have := hD f; have := he0 f; positivity
  refine ⟨∑ f, C f + ∑ f, (D f + e f + N * |log (N / e f)|),
    add_nonneg (Finset.sum_nonneg fun f _ => hC f) (Finset.sum_nonneg fun f _ => hX f), fun φ hφ => ?_⟩
  obtain ⟨f₀, -, hmax⟩ := Finset.exists_max_image Finset.univ (fun f => max (d.slope (d.at f) φ) 0)
    Finset.univ_nonempty
  set B := max (d.slope (d.at f₀) φ) 0 with hB
  have hB0 : 0 ≤ B := le_max_right _ _
  have hlB : 0 ≤ log (1 + B) := log_nonneg (by linarith)
  set a := fun f => d.lin φ (d.at f) (d.v f) - log (d.area φ (d.group (d.at f))) with ha
  have h3 : ∀ f, a f ≤ C f + log (1 + B) := fun f => (hCh f φ hφ).trans (by
    have h0 := le_max_right (d.slope (d.at f) φ) 0
    have := log_le_log (show 0 < 1 + max (d.slope (d.at f) φ) 0 by linarith)
      (show 1 + max (d.slope (d.at f) φ) 0 ≤ 1 + B by linarith [hmax f (Finset.mem_univ f)])
    linarith)
  have hCs : ∀ f, C f ≤ ∑ f, C f := fun f => Finset.single_le_sum (fun f _ => hC f) (Finset.mem_univ f)
  have hXs : ∀ f, D f + e f + N * |log (N / e f)| ≤ ∑ f, (D f + e f + N * |log (N / e f)|) := fun f =>
    Finset.single_le_sum (f := fun f => D f + e f + N * |log (N / e f)|) (fun f _ => hX f) (Finset.mem_univ f)
  rcases hB0.eq_or_lt with hB1 | hB1
  · -- no slope is above 0
    have h4 := Finset.sum_le_sum fun f (_ : f ∈ Finset.univ) => h3 f
    rw [← hB1] at h4
    simp only [add_zero, log_one] at h4
    have := Finset.sum_nonneg fun f (_ : f ∈ Finset.univ) => hX f
    simp only [ha] at h4 ⊢
    linarith
  · have hsB : d.slope (d.at f₀) φ = B := by
      rcases max_choice (d.slope (d.at f₀) φ) 0 with h | h
      · exact h.symm
      · rw [← hB] at h; exact absurd h hB1.ne'
    obtain ⟨f', hs', hv'⟩ := (he f₀).resolve_left fun h => by
      rw [h] at hsB; exact hB1.ne' (by simpa using hsB.symm)
    have h4 := hDh f' hv' φ hφ (by rw [hs', hsB]; exact hB0)
    rw [hs', hsB] at h4
    classical
    have h5 : ∑ f ∈ Finset.univ.erase f', a f ≤ ∑ f, C f + N * log (1 + B) := by
      calc _ ≤ ∑ f ∈ Finset.univ.erase f', (C f + log (1 + B)) := Finset.sum_le_sum fun f _ => h3 f
        _ ≤ ∑ f, (C f + log (1 + B)) := Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _)
            fun f _ _ => add_nonneg (hC f) hlB
        _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have h6 := Finset.sum_erase_add Finset.univ a (Finset.mem_univ f')
    have h7 := log_line hN0 (he0 f') hB0
    have h8 := hXs f'
    have h9 : a f' ≤ D f' - e f' * B := h4
    rw [← h6]
    linarith

/-! ## Theorems 2 and 14 -/

/-- With `n g` times the log of each integrated intensity in the place of Lemma 5's rates, the
log-likelihood goes to `-∞` with the variance, everywhere at once. -/
lemma logLik_falls [Nonempty F] (he : Early d) {law : ℝ → Measure ℝ}
    (hF : ∀ θ, 0 ≤ θ → IsFrailty (law θ)) (hU : FrailtyEnd.Flattens law) (M : ℝ) :
    ∃ Θ, 0 ≤ Θ ∧ ∀ θ, Θ ≤ θ → ∀ φ ∈ d.range, d.logLik φ (law θ) < M := by
  obtain ⟨B, -, hB⟩ := recurrent_rates_bounded d he
  choose! U hU1 hU2 using hU
  obtain ⟨f₀⟩ := ‹Nonempty F›
  set g₀ := d.group (d.at f₀) with hg₀
  have hD0 : d.count g₀ ≠ 0 := Finset.card_ne_zero.mpr ⟨f₀, by simp [g₀]⟩
  have hall : ∀ᶠ θ in atTop, ∀ g, 1 ≤ d.count g →
      U (d.count g) θ ≤ 0 ∧ ∀ H, 0 < H → chi (law θ) (d.count g) H ≤ U (d.count g) θ := by
    refine eventually_all.mpr fun g => ?_
    by_cases h : 1 ≤ d.count g
    · filter_upwards [(hU1 _ h).eventually_le_atBot 0, hU2 _ h] with θ a b _ using ⟨a, b⟩
    · exact Eventually.of_forall fun θ h' => absurd h' h
  obtain ⟨Θ, hΘ⟩ := ((hall.and ((hU1 _ (Nat.one_le_iff_ne_zero.mpr hD0)).eventually_lt_atBot
    (M - B))).and (eventually_ge_atTop 0)).exists_forall_of_atTop
  refine ⟨max Θ 0, le_max_right _ _, fun θ hθ φ hφ => ?_⟩
  obtain ⟨⟨h1, h2⟩, h3⟩ := hΘ θ ((le_max_left _ _).trans hθ)
  have hpos : ∀ g, d.count g ≠ 0 → 0 < d.area φ g := fun g h => by
    obtain ⟨f, rfl⟩ := count_ne_zero d h; exact area_pos_of_window d hφ _
  have hn (g) : chi (law θ) (d.count g) (d.area φ g) ≤ 0 := by
    by_cases h : 1 ≤ d.count g
    · exact ((h1 g h).2 _ (hpos g (by omega))).trans (h1 g h).1
    · rw [show d.count g = 0 by omega]; exact FrailtyEnd.chi_zero_le (hF θ h3) (area_nonneg d hφ g)
  have hs : ∑ g, chi (law θ) (d.count g) (d.area φ g) ≤ U (d.count g₀) θ := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ g₀)]
    have a := (h1 g₀ (Nat.one_le_iff_ne_zero.mpr hD0)).2 _ (hpos g₀ hD0)
    have b := Finset.sum_nonpos (s := Finset.univ.erase g₀) fun g _ => hn g
    linarith
  have h4 := hB φ hφ
  have h5 : d.logLik φ (law θ) = (d.events φ - ∑ g, d.count g * log (d.area φ g)) +
      ∑ g, chi (law θ) (d.count g) (d.area φ g) := by
    simp only [chi, Finset.sum_add_distrib, Watch.logLik]; ring
  rw [h5]; linarith

/-- `φ` and `θ` are best over the parameters in `S` and every variance. -/
def BestOn (d : Watch E ι γ F) (S : Set E) (law : ℝ → Measure ℝ) (φ : E) (θ : ℝ) : Prop :=
  φ ∈ S ∧ 0 ≤ θ ∧ ∀ φ' ∈ S, ∀ θ', 0 ≤ θ' → d.logLik φ' (law θ') ≤ d.logLik φ (law θ)

/-- The best answer over the parameters that the model allows and every variance. -/
def Best (d : Watch E ι γ F) (law : ℝ → Measure ℝ) (φ : E) (θ : ℝ) : Prop := BestOn d d.range law φ θ

theorem best_of_early [Nonempty F] (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (he : Early d) {Z : Set E}
    (hZ : IsClosed Z) (hr : (Z ∩ d.range).Nonempty) {law : ℝ → Measure ℝ} (hF : ∀ θ, 0 ≤ θ → IsFrailty (law θ))
    (hU : FrailtyEnd.Flattens law)
    (ht : ∀ Θ : ℝ, ∃ C c, 0 < c ∧ ∀ θ ∈ Icc 0 Θ, Tails (law θ) (Fintype.card F) C c)
    (hc : ∀ D : ℕ, ∀ H, 0 < H → ContinuousOn (fun θ => mass (law θ) D H) (Ici 0)) :
    ∃ φ θ, BestOn d (Z ∩ d.range) law φ θ := by
  obtain ⟨φ₀, hφ₀⟩ := hr
  obtain ⟨Θ, hΘ, h1⟩ := logLik_falls d he hF hU (d.logLik φ₀ (law 0))
  obtain ⟨C, c, hc0, hT⟩ := ht Θ
  obtain ⟨φ, hφ, θ, hθ, h2⟩ := recurrent_best_bounded d hn hf hZ ⟨φ₀, hφ₀⟩ (isCompact_Icc (a := 0) (b := Θ))
    ⟨0, le_rfl, hΘ⟩ (fun θ h => hF θ h.1) hc0 hT fun D H hH => (hc D H hH).mono fun θ h => h.1
  refine ⟨φ, θ, hφ, hθ.1, fun φ' hφ' θ' hθ' => ?_⟩
  rcases le_total θ' Θ with h | h
  · exact h2 φ' hφ' θ' ⟨hθ', h⟩
  · exact (h1 θ' h φ' hφ'.2).le.trans (h2 φ₀ hφ₀ 0 ⟨le_rfl, hΘ⟩)

lemma gamma_best_on [Nonempty F] (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (he : Early d) {Z : Set E}
    (hZ : IsClosed Z) (hr : (Z ∩ d.range).Nonempty) : ∃ φ θ, BestOn d (Z ∩ d.range) gammaLaw φ θ :=
  best_of_early d hn hf he hZ hr (fun _ h => gammaLaw_isFrailty h) FrailtyEnd.gamma_flattens
    (fun Θ => FrailtyGamma.gamma_tails Θ _) fun D _ hH => FrailtyGamma.gamma_continuousOn D hH

lemma lognormal_best_on [Nonempty F] (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (he : Early d) {Z : Set E}
    (hZ : IsClosed Z) (hr : (Z ∩ d.range).Nonempty) : ∃ φ θ, BestOn d (Z ∩ d.range) lognormalLaw φ θ :=
  best_of_early d hn hf he hZ hr (fun θ _ => lognormalLaw_isFrailty θ) FrailtyEnd.lognormal_flattens
    (fun Θ => FrailtyLognormal.lognormal_tails Θ _) fun D _ hH => FrailtyLognormal.lognormal_continuousOn D hH

lemma gamma_best [Nonempty F] (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (he : Early d)
    (hr : d.range.Nonempty) : ∃ φ θ, Best d gammaLaw φ θ := by
  simpa [Best] using gamma_best_on d hn hf he isClosed_univ (by simpa using hr)

lemma lognormal_best [Nonempty F] (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (he : Early d)
    (hr : d.range.Nonempty) : ∃ φ θ, Best d lognormalLaw φ θ := by
  simpa [Best] using lognormal_best_on d hn hf he isClosed_univ (by simpa using hr)

section shared

variable {κ : Type*} [Fintype κ] {power : Prop} {z : ι → κ → ℝ} {lo : ι → Option ℝ} {hi : ι → ℝ}
  {group : ι → γ} {«at» : F → ι} {v : F → ℝ} {h₁ : ¬ power → ∀ i, lo i ≠ none}
  {h₂ : ∀ i, ∀ p, lo i = some p → p < hi i}
  {h₃ : ∀ f, v f ≤ hi («at» f) ∧ ∀ p, lo («at» f) = some p → p < v f}

lemma before_own {f : F} (h : d.v f < d.hi (d.at f)) : Before d f := ⟨d.at f, rfl, rfl, rfl, h⟩

lemma shared_range : (shared power z lo hi group «at» v h₁ h₂ h₃).range.Nonempty :=
  ⟨(0, 1, 0), fun i _ => by simp [shared]⟩

/-- **Theorem 2** of recurrent_frailty.rst (enough, gamma and log-normal). Let there be no direction, let
some event be before the end of its window, and for a power law let something be watched from age 0. Then
there is a best answer, with a finite variance. -/
theorem recurrent_shared_best (hn : ∀ x, ¬ (shared power z lo hi group «at» v h₁ h₂ h₃).Direction x)
    (he : ∃ f, v f < hi («at» f)) (hf : power → ∃ i, lo i = none) :
    (∃ φ θ, Best (shared power z lo hi group «at» v h₁ h₂ h₃) gammaLaw φ θ) ∧
      ∃ φ θ, Best (shared power z lo hi group «at» v h₁ h₂ h₃) lognormalLaw φ θ := by
  obtain ⟨f, hf'⟩ := he
  have : Nonempty F := ⟨f⟩
  have a : Fresh (shared power z lo hi group «at» v h₁ h₂ h₃) := fun i hi' => by
    obtain ⟨i', h⟩ := hf hi'; exact ⟨i', h, rfl⟩
  have b : Early (shared power z lo hi group «at» v h₁ h₂ h₃) := fun _ => Or.inr ⟨f, rfl, before_own _ hf'⟩
  exact ⟨gamma_best _ hn a b shared_range, lognormal_best _ hn a b shared_range⟩

/-- **Theorem 19** of recurrent_frailty.rst (enough, gamma and log-normal). Let the covariates be the same
all through a cluster, let there be no direction, let some event be before the last `v` that was watched in
its cluster, and for a power law let something be watched from age 0. Then there is a best answer. -/
theorem recurrent_cluster_best (hz : ∀ i i', group i = group i' → z i = z i')
    (hn : ∀ x, ¬ (shared power z lo hi group «at» v h₁ h₂ h₃).Direction x)
    (he : ∃ f i, group i = group («at» f) ∧ v f < hi i) (hf : power → ∃ i, lo i = none) :
    (∃ φ θ, Best (shared power z lo hi group «at» v h₁ h₂ h₃) gammaLaw φ θ) ∧
      ∃ φ θ, Best (shared power z lo hi group «at» v h₁ h₂ h₃) lognormalLaw φ θ := by
  obtain ⟨f, i, hg, hf'⟩ := he
  have : Nonempty F := ⟨f⟩
  have a : Fresh (shared power z lo hi group «at» v h₁ h₂ h₃) := fun i hi' => by
    obtain ⟨i', h⟩ := hf hi'; exact ⟨i', h, rfl⟩
  have b : Early (shared power z lo hi group «at» v h₁ h₂ h₃) := fun _ => Or.inr ⟨f, rfl, i, hg, by
    simp only [shared]; rw [hz _ _ hg], rfl, hf'⟩
  exact ⟨gamma_best _ hn a b shared_range, lognormal_best _ hn a b shared_range⟩

end shared

section causes

variable {κ K : Type*} [Fintype κ] [Fintype K] [DecidableEq K] {base : K → Baseline} {z : ι → κ → ℝ}
  {lo : ι × K → Option ℝ} {hi : ι × K → ℝ} {group : ι → γ} {«at» : F → ι × K} {v : F → ℝ}
  {h₁ : ∀ q, base q.2 ≠ .power → lo q ≠ none} {h₂ : ∀ q, ∀ p, lo q = some p → p < hi q}
  {h₃ : ∀ f, v f ≤ hi («at» f) ∧ ∀ p, lo («at» f) = some p → p < v f}

/-- **Theorem 14** of recurrent_frailty.rst (`CauseSpecificFrailty`, enough). Let there be no direction,
let each type whose baseline has a shape or a slope have an event before the end of its window, and each
power law something watched from age 0. Then there is a best answer. -/
theorem recurrent_causes_best [Nonempty F]
    (hn : ∀ x, ¬ (causes base z lo hi group «at» v h₁ h₂ h₃).Direction x)
    (he : ∀ k, base k ≠ .rate → ∃ f, («at» f).2 = k ∧ v f < hi («at» f))
    (hf : ∀ k, base k = .power → ∃ i, lo (i, k) = none) :
    (∃ φ θ, Best (E := K ⊕ {k // base k ≠ .rate} ⊕ K × κ → ℝ) (causes base z lo hi group «at» v h₁ h₂ h₃) gammaLaw φ θ) ∧
      ∃ φ θ, Best (E := K ⊕ {k // base k ≠ .rate} ⊕ K × κ → ℝ) (causes base z lo hi group «at» v h₁ h₂ h₃) lognormalLaw φ θ := by
  have a : Fresh (causes base z lo hi group «at» v h₁ h₂ h₃) := fun q hq => by
    obtain ⟨i, h⟩ := hf q.2 hq; exact ⟨(i, q.2), h, rfl⟩
  have slopes : ∀ q q' : ι × K, q.2 = q'.2 → (causes base z lo hi group «at» v h₁ h₂ h₃).slope q =
      (causes base z lo hi group «at» v h₁ h₂ h₃).slope q' := by
    rintro ⟨i, k⟩ ⟨i', k'⟩ h
    have h : k = k' := h
    subst h; rfl
  have b : Early (causes base z lo hi group «at» v h₁ h₂ h₃) := fun f => by
    by_cases h : base («at» f).2 = .rate
    · left; simp [causes, h]
    · obtain ⟨f', h1, h2⟩ := he _ h
      exact Or.inr ⟨f', slopes _ _ h1, before_own _ h2⟩
  have c : (causes base z lo hi group «at» v h₁ h₂ h₃).range.Nonempty :=
    ⟨fun _ => 1, fun q hq => by
      have h : base q.2 = .power := hq
      simp [causes, h]⟩
  exact ⟨gamma_best _ hn a b c, lognormal_best _ hn a b c⟩

end causes

end Surpyval.RecurrentFrailtyBest

#print axioms Surpyval.RecurrentFrailtyBest.recurrent_rates_bounded
#print axioms Surpyval.RecurrentFrailtyBest.recurrent_shared_best
#print axioms Surpyval.RecurrentFrailtyBest.recurrent_cluster_best
#print axioms Surpyval.RecurrentFrailtyBest.recurrent_causes_best
