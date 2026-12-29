import SurpyvalProofs.RecurrentFrailtyLimit
import SurpyvalProofs.RecurrentFrailtyGumbel

/-!
# The Normal regression of the ends

For Theorem 21 of `recurrent_frailty.rst`: the regression whose supremum is the limit `B` (`regress`), the
likelihood of the ends for any shape (`shape`), a bound of it that keeps the parameters that count bounded, and
how near the two are when the shape is large.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded Surpyval.RecurrentFrailtyBest
open Surpyval.RecurrentFrailtyEnds Surpyval.RecurrentFrailtyGumbel

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyRegress

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  {d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F} {zc : γ → κ → ℝ} {V : γ → ℝ}

/-- The log-likelihood of the Normal regression of the ends, of Theorem 21: the density at `s g` for a cluster
with an event, less `log I g`, and the chance to be below `-s g` for the others; `s g = v g + x g ⬝ η`. -/
noncomputable def regress (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (zc : γ → κ → ℝ) (V : γ → ℝ)
    (η : ℝ × (κ → ℝ)) (ρ : ℝ) : ℝ :=
  ∑ f, (log (nor (place zc V (d.group (d.at f)) η / ρ) / ρ) - log (ending d V (d.group (d.at f)))) +
    ∑ g with d.count g = 0, log (cum (-place zc V g η / ρ))

/-- The log-likelihood of the ends `t` with the shape `1 / q`, but for constants. -/
noncomputable def shape (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (q ρ : ℝ) (t : γ → ℝ) : ℝ :=
  ∑ f, log (avg nor q ρ (t (d.group (d.at f))) / ρ) + ∑ g with d.count g = 0, log (avg cum q ρ (t g))

lemma nor_neg (y : ℝ) : nor (-y) = nor y := by simp [nor]

lemma regress_eq (η : ℝ × (κ → ℝ)) (ρ : ℝ) :
    regress d zc V η ρ = shape d 0 ρ (fun g => place zc V g η) - logEnds d V := by
  simp only [regress, shape, avg_zero, neg_div, nor_neg, Finset.sum_sub_distrib, logEnds]
  ring

/-! ## The distance from the ends -/

/-- The sum of the `|s g|` with an event, and of the `(s g)₊` without. -/
noncomputable def miss (d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F) (t : γ → ℝ) : ℝ :=
  ∑ f, |t (d.group (d.at f))| + ∑ g with d.count g = 0, max (t g) 0

lemma miss_nonneg (t : γ → ℝ) : 0 ≤ miss d t :=
  add_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.sum_nonneg fun _ _ => le_max_right _ _)

lemma place_continuous (g : γ) : Continuous fun η : ℝ × (κ → ℝ) => place zc V g η := by
  unfold place dotProduct
  fun_prop

/-- With no direction it is above 0 by a fixed number, and grows with the length of the parameters. -/
lemma miss_grows (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) : ∃ σ K, 0 < σ ∧ 0 ≤ K ∧
    ∀ η, σ ≤ miss d (fun g => place zc V g η) ∧ σ * ‖η‖ ≤ miss d (fun g => place zc V g η) + K := by
  classical
  -- a direction, from an `η` and a slope
  have dir : ∀ (b : ℝ) (η : ℝ × (κ → ℝ)), 0 ≤ b → (b ≠ 0 ∨ η ≠ 0) →
      (∀ f, b * V (d.group (d.at f)) + (η.1 + zc (d.group (d.at f)) ⬝ᵥ η.2) = 0) →
      (∀ g, d.count g = 0 → b * V g + (η.1 + zc g ⬝ᵥ η.2) ≤ 0) → False := by
    intro b η hb h0 h1 h2
    have hle : ∀ g, b * V g + (η.1 + zc g ⬝ᵥ η.2) ≤ 0 := fun g => by
      by_cases hc : d.count g = 0
      · exact h2 g hc
      · obtain ⟨f, rfl⟩ := count_ne_zero d hc; exact (h1 f).le
    have hlin : ∀ i v, d.lin (η.1, b, η.2) i v =
        b * V (d.group i) + (η.1 + zc (d.group i) ⬝ᵥ η.2) + b * (v - V (d.group i)) := fun i v => by
      rw [Watch.lin, h.level, h.slope]; ring
    refine hn (η.1, b, η.2) ⟨fun h3 => ?_, fun f => ?_, fun i v hv => ?_⟩
    · have a1 : η.1 = 0 := congrArg (fun p => p.1) h3
      have a2 : b = 0 := congrArg (fun p => p.2.1) h3
      have a3 : η.2 = 0 := congrArg (fun p => p.2.2) h3
      rcases h0 with h0 | h0
      · exact h0 a2
      · exact h0 (Prod.ext a1 a3)
    · rw [hlin, h.event, sub_self, mul_zero, add_zero]; exact h1 f
    · have h3 : v ≤ d.hi i := by
        rcases hl : d.lo i with _ | p
        · rw [stretch_none d hl] at hv; exact hv
        · rw [stretch_some d hl] at hv; exact hv.2
      have h4 : v - V (d.group i) ≤ 0 := by linarith [h.hi_le i]
      have := mul_nonpos_of_nonneg_of_nonpos hb h4
      rw [hlin]; linarith [hle (d.group i)]
  -- growth
  let x : γ → (ℝ × (κ → ℝ)) →ₗ[ℝ] ℝ := fun g =>
    LinearMap.fst ℝ ℝ (κ → ℝ) + (∑ k, zc g k • LinearMap.proj k) ∘ₗ LinearMap.snd ℝ ℝ (κ → ℝ)
  have hx : ∀ g η, x g η = η.1 + zc g ⬝ᵥ η.2 := fun g η => by
    simp [x, dotProduct]
  let a : F ⊕ F ⊕ {g // d.count g = 0} → (ℝ × (κ → ℝ)) →ₗ[ℝ] ℝ := fun
    | .inl f => x (d.group (d.at f))
    | .inr (.inl f) => -x (d.group (d.at f))
    | .inr (.inr g) => x g.1
  obtain ⟨σ₁, hσ₁, hg⟩ := functionals_grow a fun η hη => by
    by_contra hcon
    push Not at hcon
    refine dir 0 η le_rfl (Or.inr hη) (fun f => ?_) fun g hg => ?_
    · have h1 := hcon (.inl f)
      have h2 := hcon (.inr (.inl f))
      have h1 : x (d.group (d.at f)) η ≤ 0 := h1
      have h2 : -x (d.group (d.at f)) η ≤ 0 := h2
      rw [hx] at h1 h2
      linarith
    · have h1 : x g η ≤ 0 := hcon (.inr (.inr ⟨g, hg⟩))
      rw [hx] at h1; linarith
  set K₁ := ∑ f, |V (d.group (d.at f))| + ∑ g, |V g| with hK₁
  have hK₁0 : 0 ≤ K₁ := by positivity
  have hsum : ∀ η, σ₁ * ‖η‖ ≤ miss d (fun g => place zc V g η) + K₁ := fun η => by
    refine (hg η).trans ?_
    rw [Fintype.sum_sum_type, Fintype.sum_sum_type, ← add_assoc, ← Finset.sum_add_distrib]
    have h1 : ∑ f, (max (a (.inl f) η) 0 + max (a (.inr (.inl f)) η) 0) ≤
        ∑ f, (|place zc V (d.group (d.at f)) η| + |V (d.group (d.at f))|) := Finset.sum_le_sum fun f _ => by
      have h2 : max (x (d.group (d.at f)) η) 0 + max (-x (d.group (d.at f)) η) 0 = |x (d.group (d.at f)) η| := by
        rcases le_total 0 (x (d.group (d.at f)) η) with h | h
        · rw [max_eq_left h, max_eq_right (by linarith), abs_of_nonneg h, add_zero]
        · rw [max_eq_right h, max_eq_left (by linarith), abs_of_nonpos h, zero_add]
      have h3 : x (d.group (d.at f)) η = place zc V (d.group (d.at f)) η - V (d.group (d.at f)) := by
        rw [hx, place]; ring
      refine (le_of_eq h2).trans ?_
      rw [h3]; exact abs_sub _ _
    have h4 : ∑ g : {g // d.count g = 0}, max (a (.inr (.inr g)) η) 0 ≤
        ∑ g with d.count g = 0, max (place zc V g η) 0 + ∑ g, |V g| := by
      have h5 : ∑ g : {g // d.count g = 0}, max (x g.1 η) 0 = ∑ g with d.count g = 0, max (x g η) 0 := by
        rw [← Finset.sum_subtype_eq_sum_filter]
        exact Finset.sum_congr (by ext; simp) fun _ _ => rfl
      refine (le_of_eq h5).trans ?_
      have h6 : ∑ g with d.count g = 0, |V g| ≤ ∑ g, |V g| :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun _ _ _ => abs_nonneg _
      refine le_trans ?_ (add_le_add_right h6 _)
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun g _ => ?_
      rw [hx]
      refine max_le ?_ (add_nonneg (le_max_right _ _) (abs_nonneg _))
      have h7 := le_max_left (place zc V g η) 0
      have h8 := neg_abs_le (V g)
      unfold place at h7 ⊢; linarith
    simp only [Finset.sum_add_distrib] at h1 ⊢
    unfold miss; linarith
  -- and the least value
  have hc : Continuous fun η => miss d (fun g => place zc V g η) := by
    unfold miss
    refine (continuous_finsetSum _ fun f _ => (place_continuous _).abs).add
      (continuous_finsetSum _ fun g _ => (place_continuous g).max continuous_const)
  have hpos : ∀ η, 0 < miss d (fun g => place zc V g η) := fun η => by
    refine lt_of_le_of_ne (miss_nonneg _) fun h0 => ?_
    have h1 := (add_eq_zero_iff_of_nonneg (Finset.sum_nonneg fun f _ => abs_nonneg (place zc V (d.group (d.at f)) η))
      (Finset.sum_nonneg fun g _ => le_max_right (place zc V g η) 0)).1 h0.symm
    refine dir 1 η one_pos.le (Or.inl one_ne_zero) (fun f => ?_) fun g hg => ?_
    · have := (Finset.sum_eq_zero_iff_of_nonneg fun f _ => abs_nonneg _).1 h1.1 f (Finset.mem_univ f)
      have := abs_eq_zero.1 this
      unfold place at this; linarith
    · have := (Finset.sum_eq_zero_iff_of_nonneg fun g _ => le_max_right _ _).1 h1.2 g (by simp [hg])
      have := (le_max_left (place zc V g η) 0).trans this.le
      unfold place at this; linarith
  obtain ⟨η₀, -, hmin⟩ := (isCompact_closedBall (0 : ℝ × (κ → ℝ)) ((K₁ + 1) / σ₁)).exists_isMinOn
    ⟨0, by simp only [Metric.mem_closedBall, dist_self]; positivity⟩ hc.continuousOn
  set v := miss d (fun g => place zc V g η₀) with hv
  have hv0 : 0 < v := hpos η₀
  refine ⟨min σ₁ (min v 1), K₁, by positivity, hK₁0, fun η => ⟨?_, ?_⟩⟩
  · by_cases hη : ‖η‖ ≤ (K₁ + 1) / σ₁
    · exact ((min_le_right _ _).trans (min_le_left _ _)).trans (isMinOn_iff.1 hmin η (by simpa using hη))
    · push Not at hη
      rw [div_lt_iff₀ hσ₁] at hη
      have := hsum η
      exact ((min_le_right _ _).trans (min_le_right _ _)).trans (by linarith)
  · exact (mul_le_mul_of_nonneg_right (min_le_left _ _) (norm_nonneg η)).trans (hsum η)

/-! ## The bound -/

/-- What the likelihood of the ends is at most, for ends that are within `K₀ q` of `v + x ⬝ η`. -/
lemma shape_le {K₀ : ℝ} (hK₀ : 0 ≤ K₀) : ∃ C, ∀ q ρ : ℝ, 0 ≤ q → 0 < ρ → ∀ (η : ℝ × (κ → ℝ)) (t : γ → ℝ),
    (∀ g, |t g - place zc V g η| ≤ K₀ * q) → shape d q ρ t ≤
      C - Fintype.card F * log (max q ρ) - miss d (fun g => place zc V g η) / (2 * max q ρ) := by
  refine ⟨(Fintype.card F + Fintype.card γ) * (log 4 + K₀ / 2), fun q ρ hq hρ η t ht => ?_⟩
  set ε := max q ρ with hε
  have hε0 : 0 < ε := hρ.trans_le (le_max_right _ _)
  have hqε : q / ε ≤ 1 := (div_le_one hε0).2 (le_max_left _ _)
  have hl4 : 0 ≤ log 4 := log_nonneg (by norm_num)
  have shift : ∀ x y : ℝ, y ≤ x + K₀ * q → -(x / (2 * ε)) ≤ -(y / (2 * ε)) + K₀ / 2 := fun x y h => by
    have h1 : y / (2 * ε) ≤ x / (2 * ε) + K₀ / 2 * (q / ε) := by
      have : x / (2 * ε) + K₀ / 2 * (q / ε) = (x + K₀ * q) / (2 * ε) := by field_simp
      rw [this]; gcongr
    have := mul_le_of_le_one_right (show 0 ≤ K₀ / 2 by positivity) hqε
    linarith
  have h1 : ∀ f, log (avg nor q ρ (t (d.group (d.at f))) / ρ) ≤
      (log 4 + K₀ / 2) - log ε - |place zc V (d.group (d.at f)) η| / (2 * ε) := fun f => by
    set g := d.group (d.at f)
    have h2 := log_le_log (div_pos (avg_pos nor_continuous nor_pos nor_le_one q ρ (t g)) hρ) (avg_nor_le hq hρ hε (t g))
    rw [log_mul (by positivity) (exp_pos _).ne', log_div (by norm_num) hε0.ne', log_exp] at h2
    have h3 := shift |t g| |place zc V g η| (by
      have := abs_sub_abs_le_abs_sub (place zc V g η) (t g)
      rw [abs_sub_comm] at this; linarith [ht g])
    linarith
  have h2 : ∀ g, log (avg cum q ρ (t g)) ≤ (log 4 + K₀ / 2) - max (place zc V g η) 0 / (2 * ε) := fun g => by
    have h2 := log_le_log (avg_pos cum_continuous cum_pos cum_le_one q ρ (t g)) (avg_cum_le hq hρ hε (t g))
    rw [log_mul (by norm_num) (exp_pos _).ne', log_exp] at h2
    have h3 := shift (max (t g) 0) (max (place zc V g η) 0) (by
      have h4 := (abs_le.1 (ht g)).1
      have h5 := le_max_left (t g) 0
      have h6 := le_max_right (t g) 0
      exact max_le (by linarith) (by positivity))
    linarith
  have s1 := Finset.sum_le_sum fun f (_ : f ∈ Finset.univ) => h1 f
  have s2 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ.filter fun g => d.count g = 0) => h2 g
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.sum_div] at s1 s2
  have h3 : ((Finset.univ.filter fun g => d.count g = 0).card : ℝ) * (log 4 + K₀ / 2) ≤
      Fintype.card γ * (log 4 + K₀ / 2) := by
    gcongr; exact_mod_cast Finset.card_le_univ _
  unfold shape miss
  rw [add_div]
  linarith

/-- Where the likelihood of the ends is at least `M`, the scale is not next to 0 and the parameters are
bounded. -/
lemma region [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) {K₀ : ℝ} (hK₀ : 0 ≤ K₀) (M : ℝ) :
    ∃ ε₁ R, 0 < ε₁ ∧ ∀ q ρ : ℝ, 0 ≤ q → 0 < ρ → ∀ (η : ℝ × (κ → ℝ)) (t : γ → ℝ),
      (∀ g, |t g - place zc V g η| ≤ K₀ * q) → M ≤ shape d q ρ t → ε₁ ≤ max q ρ ∧ ‖η‖ ≤ R := by
  obtain ⟨σ, K, hσ, hK, hm⟩ := miss_grows h hn
  obtain ⟨C, hC⟩ := shape_le (d := d) (zc := zc) (V := V) hK₀
  have hF : 0 < (Fintype.card F : ℝ) := by exact_mod_cast Fintype.card_pos
  set m : ℝ := (Fintype.card F : ℝ)
  set X := (σ / 4 + m * |log (m / (σ / 4))| + |C - M|) / (σ / 4) + 1 with hX
  have hX0 : 0 < X := by positivity
  set U := exp ((C - M) / m) with hU
  refine ⟨1 / X, (2 * U * (|C - M| + m * log X) + K) / σ, by positivity, fun q ρ hq hρ η t ht hM => ?_⟩
  set ε := max q ρ with hε
  have hε0 : 0 < ε := hρ.trans_le (le_max_right _ _)
  obtain ⟨m1, m2⟩ := hm η
  set S := miss d (fun g => place zc V g η)
  have h1 : M ≤ C - m * log ε - S / (2 * ε) := hM.trans (hC q ρ hq hρ η t ht)
  have hS0 : 0 ≤ S / (2 * ε) := div_nonneg (hσ.le.trans m1) (by positivity)
  -- not next to 0
  have h2 : 1 / ε ≤ X := by
    have h3 := log_line hF (show 0 < σ / 4 by positivity) (show 0 ≤ 1 / ε by positivity)
    have h4 : log (1 / ε) ≤ log (1 + 1 / ε) := log_le_log (by positivity) (by linarith)
    rw [one_div, log_inv, ← one_div] at h4
    have h5 := mul_le_mul_of_nonneg_left h4 hF.le
    have h6 : σ / (2 * ε) ≤ S / (2 * ε) := by gcongr
    have h7 : σ / (2 * ε) = σ / 4 * (1 / ε) + σ / 4 * (1 / ε) := by field_simp; norm_num
    have h8 : σ / 4 * (1 / ε) ≤ σ / 4 + m * |log (m / (σ / 4))| + |C - M| := by
      have := le_abs_self (C - M); linarith
    have h9 : 1 / ε ≤ (σ / 4 + m * |log (m / (σ / 4))| + |C - M|) / (σ / 4) := by
      rw [le_div_iff₀ (by positivity)]; linarith
    linarith
  have h3 : 1 / X ≤ ε := by
    rw [div_le_iff₀ hX0]; rw [div_le_iff₀ hε0] at h2; linarith
  refine ⟨h3, ?_⟩
  -- and not large
  have h4 : ε ≤ U := by
    rw [hU, ← log_le_iff_le_exp hε0, le_div_iff₀ hF]; linarith
  have h5 : -log ε ≤ log X := by
    have := log_le_log (by positivity) h3
    rw [one_div, log_inv] at this; linarith
  have h6 : S / (2 * ε) ≤ |C - M| + m * log X := by
    have := mul_le_mul_of_nonneg_left h5 hF.le
    have := le_abs_self (C - M); linarith
  have h7 : S ≤ 2 * U * (|C - M| + m * log X) := by
    rw [div_le_iff₀ (by positivity)] at h6
    have h8 : 0 ≤ |C - M| + m * log X := by
      have hX1 : 1 ≤ X := by rw [hX]; have : 0 ≤ (σ / 4 + m * |log (m / (σ / 4))| + |C - M|) / (σ / 4) := by positivity
                             linarith
      have := log_nonneg hX1; positivity
    calc S ≤ (|C - M| + m * log X) * (2 * ε) := h6
      _ ≤ (|C - M| + m * log X) * (2 * U) := by gcongr
      _ = _ := by ring
  rw [le_div_iff₀ hσ]; linarith

/-! ## A large shape -/

lemma log_near {a b h₀ δ : ℝ} (h0 : 0 < h₀) (hb : h₀ ≤ b) (hab : |a - b| ≤ δ) (hδ : δ ≤ h₀ / 2) :
    |log a - log b| ≤ 2 * δ / h₀ := by
  obtain ⟨h1, h2⟩ := abs_le.1 hab
  have hb0 : 0 < b := h0.trans_le hb
  have ha0 : 0 < a := by linarith
  have ha : h₀ / 2 ≤ a := by linarith
  have hδ0 : 0 ≤ δ := (abs_nonneg _).trans hab
  have e1 : log a - log b ≤ (a - b) / b := by
    rw [← log_div ha0.ne' hb0.ne']
    have := log_le_sub_one_of_pos (div_pos ha0 hb0)
    rw [sub_div, div_self hb0.ne']; exact this
  have e2 : log b - log a ≤ (b - a) / a := by
    rw [← log_div hb0.ne' ha0.ne']
    have := log_le_sub_one_of_pos (div_pos hb0 ha0)
    rw [sub_div, div_self ha0.ne']; exact this
  have e3 : (a - b) / b ≤ 2 * δ / h₀ := by
    calc _ ≤ δ / b := by gcongr
      _ ≤ δ / (h₀ / 2) := by gcongr; linarith
      _ = _ := by field_simp
  have e4 : (b - a) / a ≤ 2 * δ / h₀ := by
    calc _ ≤ δ / a := by gcongr; linarith
      _ ≤ δ / (h₀ / 2) := by gcongr
      _ = _ := by field_simp
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- With `q` next to 0 the likelihood of the ends is next to the regression's, evenly over scales that are not
next to 0 and bounded parameters. -/
lemma shape_near {K₀ : ℝ} (hK₀ : 0 ≤ K₀) {ε₁ : ℝ} (hε₁ : 0 < ε₁) (R : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∃ q₀, 0 < q₀ ∧ ∀ q ρ : ℝ, 0 ≤ q → q ≤ q₀ → ε₁ ≤ ρ → ∀ (η : ℝ × (κ → ℝ)) (t : γ → ℝ), ‖η‖ ≤ R →
      (∀ g, |t g - place zc V g η| ≤ K₀ * q) →
        |shape d q ρ t - shape d 0 ρ (fun g => place zc V g η)| ≤ ε := by
  -- how far out the ends are
  have hP : ∀ g, ∃ P, ∀ η : ℝ × (κ → ℝ), ‖η‖ ≤ R → |place zc V g η| ≤ P := fun g => by
    obtain ⟨P, hP⟩ := (isCompact_closedBall (0 : ℝ × (κ → ℝ)) R).exists_bound_of_continuousOn
      (place_continuous (zc := zc) (V := V) g).continuousOn
    exact ⟨P, fun η hη => by simpa [Real.norm_eq_abs] using hP η (by simpa using hη)⟩
  choose P hP using hP
  set Y := (∑ g, |P g|) / ε₁ with hY
  have hY0 : 0 ≤ Y := by positivity
  set h₀ := min (nor Y) (cum (-Y)) with hh₀
  have h00 : 0 < h₀ := lt_min (nor_pos _) (cum_pos _)
  have hs : ∀ g ρ, ε₁ ≤ ρ → ∀ η : ℝ × (κ → ℝ), ‖η‖ ≤ R → |-place zc V g η / ρ| ≤ Y := fun g ρ hρ η hη => by
    have hρ0 := hε₁.trans_le hρ
    rw [abs_div, abs_neg, abs_of_pos hρ0]
    have h1 : |place zc V g η| ≤ ∑ g, |P g| := ((hP g η hη).trans (le_abs_self _)).trans
      (Finset.single_le_sum (f := fun g => |P g|) (fun _ _ => abs_nonneg _) (Finset.mem_univ g))
    rw [hY]; gcongr
  have ln : ∀ y, |y| ≤ Y → h₀ ≤ nor y := fun y hy => (min_le_left _ _).trans (by
    unfold nor
    have : y ^ 2 ≤ Y ^ 2 := by rw [← sq_abs y]; gcongr
    gcongr)
  have lc : ∀ y, |y| ≤ Y → h₀ ≤ cum y := fun y hy => (min_le_right _ _).trans (cum_mono (by
    have := (abs_le.1 hy).1; linarith))
  set N : ℝ := Fintype.card F + Fintype.card γ with hN
  have hN0 : 0 ≤ N := by positivity
  set a := (4 + K₀) / ε₁ with ha
  have ha0 : 0 < a := by positivity
  refine ⟨min (h₀ / 2 / a) (ε * h₀ / (2 * a * (N + 1))), by positivity, fun q ρ hq hq0 hρ η t hη ht => ?_⟩
  have hρ0 := hε₁.trans_le hρ
  have hd : a * q ≤ h₀ / 2 := by
    have := hq0.trans (min_le_left _ _)
    rw [le_div_iff₀ ha0] at this; linarith
  have hd2 : N * (2 * (a * q) / h₀) ≤ ε := by
    have h1 := hq0.trans (min_le_right _ _)
    rw [le_div_iff₀ (by positivity)] at h1
    rw [← mul_div_assoc, div_le_iff₀ h00]
    have : 0 ≤ q * (2 * a) := by positivity
    linarith
  have near : ∀ {h : ℝ → ℝ}, Continuous h → (∀ y, 0 < h y) → (∀ y, h y ≤ 1) → (∀ a b, |h a - h b| ≤ |a - b|) →
      (∀ y, |y| ≤ Y → h₀ ≤ h y) → ∀ g,
      |log (avg h q ρ (t g)) - log (avg h 0 ρ (place zc V g η))| ≤ 2 * (a * q) / h₀ := fun {h} hc h0 h1 hl hlow g => by
    rw [avg_zero]
    refine log_near h00 (hlow _ (hs g ρ hρ η hη)) ((avg_near hc h0 h1 hl hq hρ0 (t g) (place zc V g η)).trans ?_) hd
    calc _ ≤ (4 * q + K₀ * q) / ρ := by gcongr; exact ht g
      _ ≤ (4 * q + K₀ * q) / ε₁ := by gcongr
      _ = _ := by rw [ha]; ring
  have e : shape d q ρ t - shape d 0 ρ (fun g => place zc V g η) =
      ∑ f, (log (avg nor q ρ (t (d.group (d.at f)))) - log (avg nor 0 ρ (place zc V (d.group (d.at f)) η))) +
        ∑ g with d.count g = 0, (log (avg cum q ρ (t g)) - log (avg cum 0 ρ (place zc V g η))) := by
    have h1 : ∀ q t, log (avg nor q ρ t / ρ) = log (avg nor q ρ t) - log ρ := fun q t =>
      log_div (avg_pos nor_continuous nor_pos nor_le_one q ρ t).ne' hρ0.ne'
    simp only [shape, h1, Finset.sum_sub_distrib]
    ring
  rw [e]
  have s1 := (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun f (_ : f ∈ Finset.univ) =>
    near nor_continuous nor_pos nor_le_one nor_lip ln (d.group (d.at f)))
  have s2 := (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun g
    (_ : g ∈ Finset.univ.filter fun g => d.count g = 0) => near cum_continuous cum_pos cum_le_one cum_lip lc g)
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at s1 s2
  have h3 : ((Finset.univ.filter fun g => d.count g = 0).card : ℝ) * (2 * (a * q) / h₀) ≤
      Fintype.card γ * (2 * (a * q) / h₀) := by
    gcongr; exact_mod_cast Finset.card_le_univ _
  refine (abs_add_le _ _).trans ?_
  have : N * (2 * (a * q) / h₀) = Fintype.card F * (2 * (a * q) / h₀) + Fintype.card γ * (2 * (a * q) / h₀) := by
    rw [hN]; ring
  linarith

end Surpyval.RecurrentFrailtyRegress
