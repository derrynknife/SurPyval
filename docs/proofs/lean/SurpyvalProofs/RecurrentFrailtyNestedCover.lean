import SurpyvalProofs.RecurrentFrailtyNestedBetween

/-!
# Recurrent events with nested frailties: the fit in hand

Theorem 25 of `recurrent_frailty.rst`: where no best variance is 0, the variances can be cut into finitely
many cells whose ceilings, from Lemmas 9 and 10, show that nothing is more than `ε` above the best fit.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded Surpyval.RecurrentFrailtyBest
open Surpyval.RecurrentFrailtyNested Surpyval.RecurrentFrailtyNestedBest Surpyval.RecurrentFrailtyDigamma
open Surpyval.RecurrentFrailtyNestedBetween

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyNestedCover

variable {E ι γ κ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype κ] [Fintype F] [DecidableEq γ] [DecidableEq κ]
  {d : Watch E ι γ F} (clus : γ → κ)

/-! ## The bound of a cell -/

/-- What a side `[x₁, x₂]` of a cell costs: next to 0 the term of Lemma 10, with `n` events, and off 0 that
of Lemma 9, with `C` factors. -/
noncomputable def cost (n C x₁ x₂ : ℝ) : ℝ :=
  if x₁ = 0 then n * gap (1 / x₂) else (1 / x₁ - 1 / x₂) ^ 2 / 8 * C * (deriv digamma (1 / x₂) - 1 / (1 / x₂))

/-- The bound of a cell holds: any bound `P` at its corners off 0, and the costs of its two sides. -/
theorem recurrent_nested_cell (hw : Seen d) {x₁ x₂ y₁ y₂ P : ℝ} (hx₁ : 0 ≤ x₁) (hx : x₁ < x₂) (hy₁ : 0 ≤ y₁)
    (hy : y₁ < y₂) (hP : ∀ φ ∈ d.range, ∀ x ∈ ({x₁, x₂} : Set ℝ), ∀ y ∈ ({y₁, y₂} : Set ℝ), 0 < x → 0 < y →
      nestedLogLik d clus φ (gammaLaw x) (gammaLaw y) ≤ P) {φ : E} (hφ : φ ∈ d.range) {θc θi : ℝ}
    (hc : θc ∈ Icc x₁ x₂) (hi : θi ∈ Icc y₁ y₂) :
    nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤
      P + cost (Fintype.card F) (Fintype.card κ) x₁ x₂ + cost (Fintype.card F) (Fintype.card γ) y₁ y₂ := by
  have hx₂ : 0 < x₂ := hx₁.trans_lt hx
  have hy₂ : 0 < y₂ := hy₁.trans_lt hy
  have hc0 : 0 ≤ θc := hx₁.trans hc.1
  have hi0 : 0 ≤ θi := hy₁.trans hi.1
  have inv : ∀ {a b c : ℝ}, 0 < a → b ∈ Icc a c → 1 / b ∈ Icc (1 / c) (1 / a) := fun {a b c} ha hb =>
    ⟨one_div_le_one_div_of_le (ha.trans_le hb.1) hb.2, one_div_le_one_div_of_le ha hb.1⟩
  have bet := fun (a₁ a₂ b₁ b₂ a b : ℝ) (h1 : 0 < a₁) (h2 : 0 < b₁) (h3 : a ∈ Icc a₁ a₂) (h4 : b ∈ Icc b₁ b₂) h5 =>
    recurrent_nested_between clus hw (P := P) h1 h2 h3 h4 h5 hφ
  rcases hx₁.eq_or_lt with rfl | hx₁' <;> rcases hy₁.eq_or_lt with rfl | hy₁'
  · have h1 := (recurrent_nested_next clus hw hφ hc0 hi0 hx₂).1 hc.2
    have h2 := (recurrent_nested_next clus hw hφ hx₂.le hi0 hy₂).2 hi.2
    have h3 := hP φ hφ x₂ (by simp) y₂ (by simp) hx₂ hy₂
    simp only [cost, ite_true]
    linarith
  · have h1 := (recurrent_nested_next clus hw hφ hc0 hi0 hx₂).1 hc.2
    have h2 := bet (1 / x₂) (1 / x₂) (1 / y₂) (1 / y₁) (1 / x₂) (1 / θi) (by positivity) (by positivity)
      ⟨le_rfl, le_rfl⟩ (inv hy₁' hi) fun φ hφ x hx' y hy' => by
        have hx' : x = 1 / x₂ := by simpa using hx'
        have hy' : y = 1 / y₂ ∨ y = 1 / y₁ := by simpa using hy'
        rcases hy' with rfl | rfl <;> rw [hx', one_div_one_div, one_div_one_div]
        · exact hP φ hφ x₂ (by simp) y₂ (by simp) hx₂ hy₂
        · exact hP φ hφ x₂ (by simp) y₁ (by simp) hx₂ hy₁'
    rw [one_div_one_div, one_div_one_div] at h2
    simp only [cost, ite_true, hy₁'.ne', ite_false]
    rw [sub_self] at h2
    linarith
  · have h1 := (recurrent_nested_next clus hw hφ hc0 hi0 hy₂).2 hi.2
    have h2 := bet (1 / x₂) (1 / x₁) (1 / y₂) (1 / y₂) (1 / θc) (1 / y₂) (by positivity) (by positivity)
      (inv hx₁' hc) ⟨le_rfl, le_rfl⟩ fun φ hφ x hx' y hy' => by
        have hy' : y = 1 / y₂ := by simpa using hy'
        have hx' : x = 1 / x₂ ∨ x = 1 / x₁ := by simpa using hx'
        rcases hx' with rfl | rfl <;> rw [hy', one_div_one_div, one_div_one_div]
        · exact hP φ hφ x₂ (by simp) y₂ (by simp) hx₂ hy₂
        · exact hP φ hφ x₁ (by simp) y₂ (by simp) hx₁' hy₂
    rw [one_div_one_div, one_div_one_div] at h2
    simp only [cost, ite_true, hx₁'.ne', ite_false]
    rw [sub_self] at h2
    linarith
  · have h2 := bet (1 / x₂) (1 / x₁) (1 / y₂) (1 / y₁) (1 / θc) (1 / θi) (by positivity) (by positivity)
      (inv hx₁' hc) (inv hy₁' hi) fun φ hφ x hx' y hy' => by
        have hx' : x = 1 / x₂ ∨ x = 1 / x₁ := by simpa using hx'
        have hy' : y = 1 / y₂ ∨ y = 1 / y₁ := by simpa using hy'
        rcases hx' with rfl | rfl <;> rcases hy' with rfl | rfl <;> rw [one_div_one_div, one_div_one_div]
        · exact hP φ hφ x₂ (by simp) y₂ (by simp) hx₂ hy₂
        · exact hP φ hφ x₂ (by simp) y₁ (by simp) hx₂ hy₁'
        · exact hP φ hφ x₁ (by simp) y₂ (by simp) hx₁' hy₂
        · exact hP φ hφ x₁ (by simp) y₁ (by simp) hx₁' hy₁'
    rw [one_div_one_div, one_div_one_div] at h2
    simp only [cost, hx₁'.ne', hy₁'.ne', ite_false]
    linarith

/-! ## The costs are small for small cells -/

lemma bend_step {a : ℝ} (ha : 0 < a) : bend a = 1 / (a ^ 2 * (a + 1)) + bend (a + 1) := by
  rw [bend, (bend_summable ha).tsum_eq_zero_add]
  simp only [Nat.cast_zero, add_zero, Nat.cast_succ, bend]
  congr 1
  refine tsum_congr fun n => ?_
  rw [show a + (n + 1 : ℝ) = a + 1 + n by ring]

/-- Off 0 a cost goes to 0 with the length of the side, evenly from any `r > 0` on. -/
lemma cost_off {n C r : ℝ} (hC : 0 ≤ C) (hr : 0 < r) {ε : ℝ} (hε : 0 < ε) :
    ∃ η, 0 < η ∧ ∀ w, 0 < w → w ≤ η → ∀ x, r ≤ x → cost n C x (x + w) ≤ ε := by
  set K := 1 / r ^ 2 + bend 1 / r ^ 4 with hK
  have hb1 := bend_pos (one_pos : (0 : ℝ) < 1)
  have hK0 : 0 < K := by positivity
  refine ⟨min 1 (ε / (C * K + 1)), by positivity, fun w hw hwη x hx => ?_⟩
  have hx0 : 0 < x := hr.trans_le hx
  have hz : 0 < x + w := by positivity
  have h1 : 0 < 1 / (x + w) := by positivity
  rw [cost, ite_eq_right hx0.ne', ← bend_eq h1]
  have h2 : bend (1 / (x + w)) ≤ (x + w) ^ 2 + bend 1 := by
    rw [bend_step h1]
    have h3 := bend_le one_pos (show 1 ≤ 1 / (x + w) + 1 by linarith)
    have h4 : 1 / ((1 / (x + w)) ^ 2 * (1 / (x + w) + 1)) ≤ (x + w) ^ 2 := by
      rw [div_le_iff₀ (by positivity)]
      have : (x + w) ^ 2 * ((1 / (x + w)) ^ 2 * (1 / (x + w) + 1)) = 1 / (x + w) + 1 := by field_simp
      rw [this]; linarith
    linarith
  have h5 : (1 / x - 1 / (x + w)) ^ 2 = w ^ 2 * (1 / x ^ 2 * (1 / (x + w) ^ 2)) := by field_simp; ring
  have h6 : (1 / x ^ 2 * (1 / (x + w) ^ 2)) * ((x + w) ^ 2 + bend 1) ≤ K := by
    have e : (1 / x ^ 2 * (1 / (x + w) ^ 2)) * ((x + w) ^ 2 + bend 1) =
        1 / x ^ 2 + bend 1 * (1 / x ^ 2 * (1 / (x + w) ^ 2)) := by field_simp
    have h7 : 1 / x ^ 2 ≤ 1 / r ^ 2 := by gcongr
    have h8 : 1 / (x + w) ^ 2 ≤ 1 / r ^ 2 := by gcongr; linarith
    have h9 : 1 / x ^ 2 * (1 / (x + w) ^ 2) ≤ 1 / r ^ 2 * (1 / r ^ 2) := by gcongr
    have h10 := mul_le_mul_of_nonneg_left h9 hb1.le
    have h11 : bend 1 * (1 / r ^ 2 * (1 / r ^ 2)) = bend 1 / r ^ 4 := by field_simp
    rw [e, hK]; linarith
  have hw1 : w ≤ 1 := hwη.trans (min_le_left _ _)
  have hw2 : w * (C * K + 1) ≤ ε := by
    have := hwη.trans (min_le_right _ _)
    rwa [le_div_iff₀ (by positivity)] at this
  calc (1 / x - 1 / (x + w)) ^ 2 / 8 * C * bend (1 / (x + w))
      ≤ (1 / x - 1 / (x + w)) ^ 2 / 8 * C * ((x + w) ^ 2 + bend 1) := by gcongr
    _ = w ^ 2 / 8 * C * ((1 / x ^ 2 * (1 / (x + w) ^ 2)) * ((x + w) ^ 2 + bend 1)) := by rw [h5]; ring
    _ ≤ w ^ 2 / 8 * C * K := by gcongr
    _ ≤ w * (C * K) := by
        have h12 : w ^ 2 / 8 ≤ w := by nlinarith
        have h13 : 0 ≤ C * K := by positivity
        have := mul_le_mul_of_nonneg_right h12 h13
        linarith
    _ ≤ ε := by linarith

/-- Next to 0 it goes to 0 too. -/
lemma cost_next {n C : ℝ} {ε : ℝ} (hε : 0 < ε) : ∃ η, 0 < η ∧ ∀ w, 0 < w → w ≤ η → cost n C 0 w ≤ ε := by
  have h : Tendsto (fun δ : ℝ => n * gap (1 / δ)) (𝓝[>] 0) (𝓝 (n * 0)) := recurrent_nested_kappa.2.const_mul n
  rw [mul_zero] at h
  obtain ⟨u, hu, h1⟩ := (mem_nhdsGT_iff_exists_Ioc_subset).1 (h.eventually (gt_mem_nhds hε))
  refine ⟨u, hu, fun w h0 hw => ?_⟩
  rw [cost, ite_eq_left rfl]
  exact (h1 ⟨h0, hw⟩ : n * gap (1 / w) < ε).le

/-! ## The highest values next to the sides -/

lemma nested_ceiling (hw : Seen d) (Θ : ℝ) : ∃ C c, 0 < c ∧ ∀ φ ∈ d.range, ∀ t ∈ Icc 0 Θ ×ˢ Icc 0 Θ,
    nestedLogLik d clus φ (gammaLaw t.1) (gammaLaw t.2) ≤ d.events φ + ∑ g, cap C c (d.count g) (d.area φ g) := by
  obtain ⟨B, c, hc0, hc1, hB, hm⟩ := gamma_moments Θ
  have hG : (0 : ℝ) ≤ Fintype.card γ := Nat.cast_nonneg _
  have hcS : c / (Fintype.card γ + 1) * Fintype.card γ ≤ c := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
  have hc'c : c / (Fintype.card γ + 1) ≤ c := by
    rw [div_le_iff₀ (by positivity)]; nlinarith
  exact ⟨_, c / (Fintype.card γ + 1), by positivity, fun φ hφ t ht =>
    nested_capped clus hw (gammaLaw_isFrailty ht.1.1) (gammaLaw_isFrailty ht.2.1) (by positivity) hcS hB
      (tails_weaker (tails_of_moments (gammaLaw_isFrailty ht.2.1) hc0 hc1 hB (hm _ ht.2) _) hc'c) (hm _ ht.1) hφ⟩

/-- The points as good as a given height, up to a variance, are a compact set. -/
lemma nested_compact (hw : Seen d) (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (Θ M : ℝ) :
    IsCompact {q : E × ℝ × ℝ | q ∈ d.range ×ˢ (Icc 0 Θ ×ˢ Icc 0 Θ) ∧
      M ≤ nestedLogLik d clus q.1 (gammaLaw q.2.1) (gammaLaw q.2.2)} := by
  obtain ⟨C, c, hc0, hC⟩ := nested_ceiling clus hw Θ
  obtain ⟨R, -, hR⟩ := good_bounded_capped d hn (C := C) hc0 (-M)
  have := FiniteDimensional.proper_real E
  set Q : Set E := Metric.closedBall 0 R ∩ ⋂ i ∈ {i | d.lo i = none}, {φ | exp (-R) ≤ d.slope i φ} with hQd
  have hQ : IsCompact Q := (isCompact_closedBall _ _).inter_right (isClosed_biInter fun i _ =>
    isClosed_le continuous_const (d.slope i).continuous_of_finiteDimensional)
  have hQr : Q ⊆ d.range := fun φ hφ i hi => by
    obtain ⟨i', h1, h2⟩ := hf i hi
    rw [← h2]
    have h3 : exp (-R) ≤ d.slope i' φ := by simpa using mem_iInter₂.1 hφ.2 i' h1
    exact (exp_pos _).trans_le h3
  have hK : IsCompact (Q ×ˢ (Icc 0 Θ ×ˢ Icc 0 Θ)) := hQ.prod (isCompact_Icc.prod isCompact_Icc)
  have hcont := (nested_continuousOn clus hw).mono
    (prod_mono hQr (prod_mono (fun x h => h.1) fun x h => h.1) : Q ×ˢ (Icc 0 Θ ×ˢ Icc 0 Θ) ⊆ _)
  have h1 := hK.of_isClosed_subset (hcont.preimage_isClosed_of_isClosed hK.isClosed isClosed_Ici (t := Ici M))
    inter_subset_left
  convert h1 using 1
  ext q
  simp only [mem_ofPred_eq, mem_inter_iff, mem_preimage, mem_Ici, mem_prod]
  refine ⟨fun h => ⟨⟨?_, h.1.2⟩, h.2⟩, fun h => ⟨⟨hQr h.1.1, h.1.2⟩, h.2⟩⟩
  have h2 := hR q.1 h.1.1 (by rw [neg_neg]; exact h.2.trans (hC q.1 h.1.1 q.2 h.1.2))
  exact ⟨by simpa using h2.1, by simpa using h2.2⟩

/-- Where no best variance is 0, the log-likelihood is below the best by a fixed number wherever a variance
is small. -/
lemma nested_sides [Nonempty F] (hw : Seen d) (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (he : Early d)
    {φ₀ : E} {θc₀ θi₀ : ℝ} (hb : NestedBest d clus φ₀ θc₀ θi₀)
    (h0 : ∀ φ θc θi, NestedBest d clus φ θc θi → 0 < θc ∧ 0 < θi) :
    ∃ g δ, 0 < g ∧ 0 < δ ∧ ∀ φ ∈ d.range, ∀ θc θi, 0 ≤ θc → 0 ≤ θi → θc ≤ δ ∨ θi ≤ δ →
      nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤
        nestedLogLik d clus φ₀ (gammaLaw θc₀) (gammaLaw θi₀) - g := by
  set V := nestedLogLik d clus φ₀ (gammaLaw θc₀) (gammaLaw θi₀) with hV
  obtain ⟨Θ, hΘ, hfall⟩ := nested_falls clus hw he (fun θ hθ => gammaLaw_isFrailty hθ) FrailtyEnd.gamma_flattens (V - 1)
  have hcont := nested_continuousOn clus hw
  -- a height that no point with a variance of 0 reaches
  have side : ∃ g, 0 < g ∧ g ≤ 1 ∧ ∀ φ ∈ d.range, ∀ θc ∈ Icc 0 Θ, ∀ θi ∈ Icc 0 Θ, θc = 0 ∨ θi = 0 →
      nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) < V - g := by
    have hK := nested_compact clus hw hn hf Θ (V - 1)
    set K := {q : E × ℝ × ℝ | q ∈ d.range ×ˢ (Icc 0 Θ ×ˢ Icc 0 Θ) ∧
      V - 1 ≤ nestedLogLik d clus q.1 (gammaLaw q.2.1) (gammaLaw q.2.2)} with hKd
    have hK2 : IsCompact (K ∩ {q | q.2.1 = 0 ∨ q.2.2 = 0}) := by
      have e : {q : E × ℝ × ℝ | q.2.1 = 0 ∨ q.2.2 = 0} = {q | q.2.1 = 0} ∪ {q | q.2.2 = 0} := rfl
      rw [e]
      refine hK.inter_right (IsClosed.union ?_ ?_)
      · exact isClosed_eq (by fun_prop) continuous_const
      · exact isClosed_eq (by fun_prop) continuous_const
    by_cases hne : (K ∩ {q : E × ℝ × ℝ | q.2.1 = 0 ∨ q.2.2 = 0}).Nonempty
    · obtain ⟨q, hq, hmax⟩ := hK2.exists_isMaxOn hne (hcont.mono fun q hq =>
        ⟨hq.1.1.1, hq.1.1.2.1.1, hq.1.1.2.2.1⟩)
      have h1 : nestedLogLik d clus q.1 (gammaLaw q.2.1) (gammaLaw q.2.2) < V := by
        have h2 := hb.2.2.2 q.1 hq.1.1.1 q.2.1 q.2.2 hq.1.1.2.1.1 hq.1.1.2.2.1
        refine lt_of_le_of_ne h2 fun h3 => ?_
        have h4 := h0 q.1 q.2.1 q.2.2 ⟨hq.1.1.1, hq.1.1.2.1.1, hq.1.1.2.2.1, fun φ' hφ' a b ha hb' => by
          rw [h3]; exact hb.2.2.2 φ' hφ' a b ha hb'⟩
        rcases hq.2 with h | h
        · exact h4.1.ne' h
        · exact h4.2.ne' h
      set v := nestedLogLik d clus q.1 (gammaLaw q.2.1) (gammaLaw q.2.2) with hv
      refine ⟨min 1 ((V - v) / 2), lt_min one_pos (by linarith), min_le_left _ _, fun φ hφ a ha b hb' h => ?_⟩
      have g1 := min_le_left 1 ((V - v) / 2)
      have g2 := min_le_right 1 ((V - v) / 2)
      by_cases h5 : V - 1 ≤ nestedLogLik d clus φ (gammaLaw a) (gammaLaw b)
      · have h6 := isMaxOn_iff.1 hmax (φ, a, b) ⟨⟨⟨hφ, ha, hb'⟩, h5⟩, h⟩
        simp only at h6
        linarith
      · push Not at h5; linarith
    · refine ⟨1, one_pos, le_rfl, fun φ hφ a ha b hb' h => ?_⟩
      by_contra h5
      push Not at h5
      exact hne ⟨(φ, a, b), ⟨⟨hφ, ha, hb'⟩, h5⟩, h⟩
  obtain ⟨g, hg, hg1, hside⟩ := side
  have hK := nested_compact clus hw hn hf Θ (V - g)
  set K := {q : E × ℝ × ℝ | q ∈ d.range ×ˢ (Icc 0 Θ ×ˢ Icc 0 Θ) ∧
    V - g ≤ nestedLogLik d clus q.1 (gammaLaw q.2.1) (gammaLaw q.2.2)} with hKd
  have hδ : ∃ δ, 0 < δ ∧ ∀ q ∈ K, δ < min q.2.1 q.2.2 := by
    by_cases hne : K.Nonempty
    · obtain ⟨q, hq, hmin⟩ := hK.exists_isMinOn (f := fun q : E × ℝ × ℝ => min q.2.1 q.2.2) hne (by fun_prop)
      have h1 : 0 < min q.2.1 q.2.2 := by
        have a := hq.1.2.1.1
        have b := hq.1.2.2.1
        refine lt_min (lt_of_le_of_ne a fun h => ?_) (lt_of_le_of_ne b fun h => ?_)
        · exact absurd (hside q.1 hq.1.1 _ hq.1.2.1 _ hq.1.2.2 (Or.inl h.symm)) (not_lt.2 hq.2)
        · exact absurd (hside q.1 hq.1.1 _ hq.1.2.1 _ hq.1.2.2 (Or.inr h.symm)) (not_lt.2 hq.2)
      exact ⟨min q.2.1 q.2.2 / 2, by positivity, fun p hp => by
        have := isMinOn_iff.1 hmin p hp; linarith⟩
    · exact ⟨1, one_pos, fun q hq => absurd ⟨q, hq⟩ hne⟩
  obtain ⟨δ, hδ0, hδ⟩ := hδ
  refine ⟨g, δ, hg, hδ0, fun φ hφ a b ha hb' h => ?_⟩
  by_cases hin : a ≤ Θ ∧ b ≤ Θ
  · by_contra h5
    push Not at h5
    have h6 := hδ (φ, a, b) ⟨⟨hφ, ⟨ha, hin.1⟩, hb', hin.2⟩, h5.le⟩
    simp only [lt_min_iff] at h6
    rcases h with h | h
    · exact absurd h (not_le.2 h6.1)
    · exact absurd h (not_le.2 h6.2)
  · have h3 : Θ ≤ a ∨ Θ ≤ b := by
      by_contra hcon
      push Not at hcon
      exact hin ⟨hcon.1.le, hcon.2.le⟩
    have := hfall a b ha hb' h3 φ hφ
    linarith

/-! ## The splitting ends -/

/-- The bound of the cell `[i w, (i + 1) w] × [j w, (j + 1) w]` is at most `B`, with `U` the ceilings at
held variances. -/
def Fine (_d : Watch E ι γ F) (_clus : γ → κ) (U : ℝ → ℝ → ℝ) (B w : ℝ) (i j : ℕ) : Prop :=
  ∀ x ∈ ({(i : ℝ) * w, i * w + w} : Set ℝ), ∀ y ∈ ({(j : ℝ) * w, j * w + w} : Set ℝ), 0 < x → 0 < y →
    U x y + cost (Fintype.card F) (Fintype.card κ) (i * w) (i * w + w) +
      cost (Fintype.card F) (Fintype.card γ) (j * w) (j * w + w) ≤ B

/-- The cell is shown to be at most `B` by splitting it into four, and so on, `k` times at most: only a cell
whose own bound is above `B` is split. -/
def Settles (d : Watch E ι γ F) (clus : γ → κ) (U : ℝ → ℝ → ℝ) (B : ℝ) : ℕ → ℝ → ℕ → ℕ → Prop
  | 0, w, i, j => Fine d clus U B w i j
  | k + 1, w, i, j => Fine d clus U B w i j ∨
      ∀ a ∈ ({0, 1} : Set ℕ), ∀ b ∈ ({0, 1} : Set ℕ), Settles d clus U B k (w / 2) (2 * i + a) (2 * j + b)

/-- What is shown is so: in a cell that settles the log-likelihood is at most `B`. -/
theorem recurrent_nested_settled (hw : Seen d) {U : ℝ → ℝ → ℝ} {B : ℝ}
    (hU : ∀ φ ∈ d.range, ∀ x y, 0 < x → 0 < y → nestedLogLik d clus φ (gammaLaw x) (gammaLaw y) ≤ U x y) (k : ℕ) :
    ∀ (w : ℝ) (i j : ℕ), 0 < w → Settles d clus U B k w i j → ∀ φ ∈ d.range, ∀ θc ∈ Icc (i * w) (i * w + w),
      ∀ θi ∈ Icc (j * w) (j * w + w), nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤ B := by
  have fine : ∀ (w : ℝ) (i j : ℕ), 0 < w → Fine d clus U B w i j → ∀ φ ∈ d.range, ∀ θc ∈ Icc (i * w) (i * w + w),
      ∀ θi ∈ Icc (j * w) (j * w + w), nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤ B := by
    intro w i j hw0 h φ hφ θc hc θi hi
    have h1 := recurrent_nested_cell clus hw (P := B - cost (Fintype.card F) (Fintype.card κ) (i * w) (i * w + w) -
      cost (Fintype.card F) (Fintype.card γ) (j * w) (j * w + w)) (x₁ := i * w) (x₂ := i * w + w) (y₁ := j * w)
      (y₂ := j * w + w) (by positivity) (by linarith) (by positivity) (by linarith)
      (fun φ hφ x hx y hy hx0 hy0 => by have := h x hx y hy hx0 hy0; have := hU φ hφ x y hx0 hy0; linarith) hφ hc hi
    linarith
  induction k with
  | zero => exact fine
  | succ k ih =>
    intro w i j hw0 h φ hφ θc hc θi hi
    rcases h with h | h
    · exact fine w i j hw0 h φ hφ θc hc θi hi
    · have half : ∀ (i : ℕ) (θ : ℝ), θ ∈ Icc (i * w) (i * w + w) → ∃ a ∈ ({0, 1} : Set ℕ),
          θ ∈ Icc (((2 * i + a : ℕ) : ℝ) * (w / 2)) (((2 * i + a : ℕ) : ℝ) * (w / 2) + w / 2) := fun i θ hθ => by
        rcases le_total θ (i * w + w / 2) with h | h
        · refine ⟨0, by simp, ?_, ?_⟩ <;> push_cast <;> [linarith [hθ.1]; linarith]
        · refine ⟨1, by simp, ?_, ?_⟩ <;> push_cast <;> [linarith; linarith [hθ.2]]
      obtain ⟨a, ha, h1⟩ := half i θc hc
      obtain ⟨b, hb, h2⟩ := half j θi hi
      exact ih (w / 2) _ _ (by positivity) (h a ha b hb) φ hφ θc h1 θi h2

section climb
variable {U : ℝ → ℝ → ℝ} {B : ℝ}

lemma settles_of_fine {k : ℕ} {w : ℝ} {i j : ℕ} (h : Fine d clus U B w i j) : Settles d clus U B k w i j := by
  cases k with
  | zero => exact h
  | succ k => exact Or.inl h

/-- If all the cells of a kind settle once they are small, those that are larger do. -/
lemma climb {Q : ℝ → ℕ → ℕ → Prop} (hQ : ∀ w i j, Q w i j → ∀ a ∈ ({0, 1} : Set ℕ), ∀ b ∈ ({0, 1} : Set ℕ),
    Q (w / 2) (2 * i + a) (2 * j + b)) (k m : ℕ) : ∀ w : ℝ,
    (∀ i j, Q (w / 2 ^ m) i j → Settles d clus U B k (w / 2 ^ m) i j) →
      ∀ i j, Q w i j → Settles d clus U B (k + m) w i j := by
  induction m with
  | zero => intro w h i j hq; simpa using h i j (by simpa using hq)
  | succ m ih =>
    intro w h i j hq
    refine Or.inr fun a ha b hb => ih (w / 2) ?_ _ _ (hQ w i j hq a ha b hb)
    rwa [div_div, ← pow_succ']

end climb

lemma small_width {Θ η : ℝ} (hη : 0 < η) : ∃ m : ℕ, Θ / 2 ^ m ≤ η := by
  have h : Tendsto (fun m : ℕ => Θ / 2 ^ m) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_pow_atTop_atTop_of_one_lt (by norm_num))
  exact (h.eventually (gt_mem_nhds hη)).exists.imp fun _ h => h.le

/-- **Theorem 25**, on its bounds at large variances. With `a = 1 / θ`, `J(n, n, θ)` is
`c(a) - c(a + n) + n log n`, whose slope in `a` is `k(a) - k(a + n) ≥ 0`; and the log of
`ρ = a ^ a e ^ (-a) / Γ(a)` has the slope `k(a) > 0`. So both fall as the variance grows. -/
theorem recurrent_nested_tails (n : ℕ) {a : ℝ} (ha : 0 < a) :
    (∀ x, 0 < x → chi (gammaLaw (1 / a)) n x ≤ gammaC a - gammaC (a + n) + n * log n) ∧
    (0 < n → chi (gammaLaw (1 / a)) n n = gammaC a - gammaC (a + n) + n * log n) ∧
    HasDerivAt (fun a => gammaC a - gammaC (a + n) + n * log n) (gap a - gap (a + n)) a ∧ 0 ≤ gap a - gap (a + n) ∧
    HasDerivAt (fun a => log (a ^ a * exp (-a) / Gamma a)) (gap a) a ∧ 0 < gap a := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have han : 0 < a + n := by positivity
  have form : ∀ x, 0 < x → chi (gammaLaw (1 / a)) n x =
      gammaC a - gammaC (a + n) + ((a + n) * log ((a + n) / (a + x)) + n * log x) := fun x hx => by
    have g1 := Gamma_pos_of_pos ha
    have g2 := Gamma_pos_of_pos (show 0 < n + a by positivity)
    rw [chi, psi, mass_gamma (by positivity) n hx.le, one_div_one_div, log_mul (by positivity) (by positivity),
      log_mul (by positivity) (by positivity), log_div g2.ne' g1.ne', log_rpow ha, log_rpow (by positivity),
      log_div (by positivity) (by positivity), gammaC, gammaC, add_comm (n : ℝ) a]
    ring
  refine ⟨fun x hx => ?_, fun h => ?_, ?_, ?_, ?_, gap_pos ha⟩
  · rw [form x hx]
    rcases hn.eq_or_lt with h0 | h0
    · rw [← h0]
      have : log ((a + 0) / (a + x)) ≤ 0 := log_nonpos (by positivity) (by
        rw [div_le_one (by positivity)]; linarith)
      nlinarith
    · -- the log is below its tangent, twice
      have e : a / (a + n) * ((a + n) / (a + x)) + n / (a + n) * ((a + n) * x / (n * (a + x))) = 1 := by field_simp
      have p1 : 0 < (a + n) / (a + x) := by positivity
      have p2 : 0 < (a + n) * x / (n * (a + x)) := by positivity
      have h1 : a / (a + n) * log ((a + n) / (a + x)) + n / (a + n) * log ((a + n) * x / (n * (a + x))) ≤
          log (a / (a + n) * ((a + n) / (a + x)) + n / (a + n) * ((a + n) * x / (n * (a + x)))) :=
        strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 p1) (mem_Ioi.2 p2) (by positivity) (by positivity) (by field_simp)
      rw [e, log_one] at h1
      have e2 : log ((a + n) * x / (n * (a + x))) = log ((a + n) / (a + x)) + log x - log n := by
        rw [← log_mul (by positivity) hx.ne', ← log_div (by positivity) h0.ne']; congr 1; field_simp
      rw [e2] at h1
      have h2 : (a + n) * (a / (a + n) * log ((a + n) / (a + x)) + n / (a + n) *
          (log ((a + n) / (a + x)) + log x - log n)) =
          (a + n) * log ((a + n) / (a + x)) + n * log x - n * log n := by field_simp; ring
      have h3 := mul_le_mul_of_nonneg_left h1 han.le
      rw [h2, mul_zero] at h3
      linarith
  · rw [form n (by exact_mod_cast h), div_self han.ne', log_one, mul_zero, zero_add]
  · have h1 := (gammaC_hasDerivAt ha).sub (HasDerivAt.comp_add_const a (n : ℝ) (gammaC_hasDerivAt han))
    exact (h1.add_const _).congr_deriv (by ring)
  · rcases hn.eq_or_lt with h0 | h0
    · rw [← h0]; simp
    · exact sub_nonneg.2 (gap_strictAnti ha han (lt_add_of_pos_right a h0)).le
  · have h1 : HasDerivAt (fun a => gammaC a - a) (gap a) a :=
      ((gammaC_hasDerivAt ha).sub (hasDerivAt_id a)).congr_deriv (by ring)
    refine h1.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds ha] with b hb
    have := Gamma_pos_of_pos hb
    rw [log_div (by positivity) this.ne', log_mul (by positivity) (exp_pos _).ne', log_rpow hb, log_exp, gammaC]
    ring

/-- **Theorem 25** of recurrent_frailty.rst (the fit in hand). Let `φ₀`, `θc₀` and `θi₀` be a best answer, and
let no best answer have a variance of 0. Let `U` be the ceilings at held variances, each at most `ε / 2` above
the highest value there. Then (i) from some variance `Θ₀` on, in either, everything is below the fit; and (ii)
for every `Θ`, the splitting of `[0, Θ] × [0, Θ]` ends after a finite number of steps, with every cell shown to
be at most `ε` above the fit. -/
theorem recurrent_nested_cover [Nonempty F] (hw : Seen d) (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (he : Early d)
    {φ₀ : E} {θc₀ θi₀ : ℝ} (hb : NestedBest d clus φ₀ θc₀ θi₀)
    (h0 : ∀ φ θc θi, NestedBest d clus φ θc θi → 0 < θc ∧ 0 < θi) {ε : ℝ} (hε : 0 < ε) {U : ℝ → ℝ → ℝ}
    (hU : ∀ x y, 0 < x → 0 < y → held d clus x y ≤ U x y ∧ U x y ≤ held d clus x y + ε / 2) :
    (∃ Θ₀, 0 ≤ Θ₀ ∧ ∀ θc θi, 0 ≤ θc → 0 ≤ θi → Θ₀ ≤ θc ∨ Θ₀ ≤ θi → ∀ φ ∈ d.range,
      nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) < nestedLogLik d clus φ₀ (gammaLaw θc₀) (gammaLaw θi₀)) ∧
    ∀ Θ, 0 < Θ → (∃ k, Settles d clus U (nestedLogLik d clus φ₀ (gammaLaw θc₀) (gammaLaw θi₀) + ε) k Θ 0 0) ∧
      ∀ φ ∈ d.range, ∀ θc ∈ Icc 0 Θ, ∀ θi ∈ Icc 0 Θ, nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤
        nestedLogLik d clus φ₀ (gammaLaw θc₀) (gammaLaw θi₀) + ε := by
  refine ⟨nested_falls clus hw he (fun θ hθ => gammaLaw_isFrailty hθ) FrailtyEnd.gamma_flattens _, fun Θ hΘ => ?_⟩
  set V := nestedLogLik d clus φ₀ (gammaLaw θc₀) (gammaLaw θi₀) with hV
  have ends : ∃ k, Settles d clus U (V + ε) k Θ 0 0 := by
    obtain ⟨g, δ, hg, hδ, hside⟩ := nested_sides clus hw hn hf he hb h0
    have : Nonempty d.range := ⟨⟨φ₀, hb.1⟩⟩
    -- the ceilings are at most `ε / 2` above the fit, and below it next to a side
    have up : ∀ x y, 0 < x → 0 < y → U x y ≤ V + ε / 2 := fun x y hx hy => by
      have : held d clus x y ≤ V := ciSup_le fun φ => hb.2.2.2 φ φ.2 x y hx.le hy.le
      linarith [(hU x y hx hy).2]
    have low : ∀ x y, 0 < x → 0 < y → x ≤ δ ∨ y ≤ δ → U x y ≤ V - g + ε / 2 := fun x y hx hy h => by
      have : held d clus x y ≤ V - g := ciSup_le fun φ => hside φ φ.2 x y hx.le hy.le h
      linarith [(hU x y hx hy).2]
    set n : ℝ := (Fintype.card F : ℝ)
    set C : ℝ := (Fintype.card κ : ℝ)
    set N : ℝ := (Fintype.card γ : ℝ)
    have hC : 0 ≤ C := Nat.cast_nonneg _
    have hN : 0 ≤ N := Nat.cast_nonneg _
    have two : ∀ k : ℕ, (0 : ℝ) < 2 ^ k := fun k => by positivity
    -- the first width: the cell at the corner is done
    obtain ⟨η₁, hη₁, c1⟩ := cost_next (n := n) (C := C) (show 0 < g / 2 by positivity)
    obtain ⟨η₂, hη₂, c2⟩ := cost_next (n := n) (C := N) (show 0 < g / 2 by positivity)
    obtain ⟨m₁, hm₁⟩ := small_width (Θ := Θ) (show 0 < min δ (min η₁ η₂) by positivity)
    set w₁ := Θ / 2 ^ m₁ with hw₁
    have pw₁ : 0 < w₁ := div_pos hΘ (two _)
    -- the second: the cells at the sides are
    obtain ⟨η₃, hη₃, c3⟩ := cost_off (n := n) hC pw₁ (show 0 < g / 2 by positivity)
    obtain ⟨η₄, hη₄, c4⟩ := cost_off (n := n) hN pw₁ (show 0 < g / 2 by positivity)
    obtain ⟨m₂, hm₂⟩ := small_width (Θ := w₁) (show 0 < min (min δ (min η₁ η₂)) (min η₃ η₄) by positivity)
    set w₂ := w₁ / 2 ^ m₂ with hw₂
    have pw₂ : 0 < w₂ := div_pos pw₁ (two _)
    -- the third: all are
    obtain ⟨η₅, hη₅, c5⟩ := cost_off (n := n) hC pw₂ (show 0 < ε / 4 by positivity)
    obtain ⟨η₆, hη₆, c6⟩ := cost_off (n := n) hN pw₂ (show 0 < ε / 4 by positivity)
    obtain ⟨m₃, hm₃⟩ := small_width (Θ := w₂) (show 0 < min η₅ η₆ by positivity)
    set w₃ := w₂ / 2 ^ m₃ with hw₃
    have pw₃ : 0 < w₃ := div_pos pw₂ (two _)
    simp only [le_min_iff] at hm₁ hm₂ hm₃
    obtain ⟨a1, a2, a3⟩ := hm₁
    obtain ⟨⟨b1, b2, b3⟩, b4, b5⟩ := hm₂
    obtain ⟨e1, e2⟩ := hm₃
    have inh : ∀ (r w : ℝ) (i a : ℕ), 0 ≤ w → r ≤ i * w → r ≤ ((2 * i + a : ℕ) : ℝ) * (w / 2) := fun r w i a h0 h => by
      have : (0 : ℝ) ≤ a * (w / 2) := by positivity
      push_cast; linarith
    -- both off the sides
    have s3 : ∀ i j : ℕ, 0 < w₂ ∧ w₂ ≤ i * w₂ ∧ w₂ ≤ j * w₂ → Settles d clus U (V + ε) (0 + m₃) w₂ i j := by
      refine climb clus (Q := fun w i j => 0 < w ∧ w₂ ≤ i * w ∧ w₂ ≤ j * w)
        (fun w i j h a _ b _ => ⟨by linarith [h.1], inh _ _ _ _ h.1.le h.2.1, inh _ _ _ _ h.1.le h.2.2⟩) 0 m₃ w₂ ?_
      rintro i j ⟨-, h1, h2⟩ x - y - hx hy
      have := up x y hx hy
      have := c5 w₃ pw₃ e1 _ h1
      have := c6 w₃ pw₃ e2 _ h2
      linarith
    -- one of them off
    have s2 : ∀ i j : ℕ, 0 < w₁ ∧ (w₁ ≤ i * w₁ ∨ w₁ ≤ j * w₁) → Settles d clus U (V + ε) (0 + m₃ + m₂) w₁ i j := by
      refine climb clus (Q := fun w i j => 0 < w ∧ (w₁ ≤ i * w ∨ w₁ ≤ j * w))
        (fun w i j h a _ b _ => ⟨by linarith [h.1], h.2.imp (inh _ _ _ _ h.1.le) (inh _ _ _ _ h.1.le)⟩)
        (0 + m₃) m₂ w₁ ?_
      rintro i j ⟨-, h⟩
      rcases Nat.eq_zero_or_pos i with rfl | hi
      · have h1 : w₁ ≤ j * w₂ := h.resolve_left (by simpa using pw₁)
        refine settles_of_fine clus fun x hx y _ hx0 hy0 => ?_
        have hx1 : x = w₂ := by
          have : x = 0 ∨ x = w₂ := by simpa using hx
          exact this.resolve_left hx0.ne'
        have g1 := low x y hx0 hy0 (Or.inl (by rw [hx1]; exact b1))
        have g2 := c1 w₂ pw₂ b2
        have g3 := c4 w₂ pw₂ b5 _ h1
        simp only [Nat.cast_zero, zero_mul, zero_add]
        linarith
      rcases Nat.eq_zero_or_pos j with rfl | hj
      · have h1 : w₁ ≤ i * w₂ := h.resolve_right (by simpa using pw₁)
        refine settles_of_fine clus fun x _ y hy hx0 hy0 => ?_
        have hy1 : y = w₂ := by
          have : y = 0 ∨ y = w₂ := by simpa using hy
          exact this.resolve_left hy0.ne'
        have g1 := low x y hx0 hy0 (Or.inr (by rw [hy1]; exact b1))
        have g2 := c2 w₂ pw₂ b3
        have g3 := c3 w₂ pw₂ b4 _ h1
        simp only [Nat.cast_zero, zero_mul, zero_add]
        linarith
      · have hi' : (1 : ℝ) ≤ i := by exact_mod_cast hi
        have hj' : (1 : ℝ) ≤ j := by exact_mod_cast hj
        exact s3 i j ⟨pw₂, le_mul_of_one_le_left pw₂.le hi', le_mul_of_one_le_left pw₂.le hj'⟩
    refine ⟨0 + m₃ + m₂ + m₁, climb clus (Q := fun _ _ _ => True) (fun _ _ _ _ _ _ _ _ => trivial) _ m₁ Θ ?_ 0 0 trivial⟩
    rintro i j -
    rcases Nat.eq_zero_or_pos i with rfl | hi
    · rcases Nat.eq_zero_or_pos j with rfl | hj
      · refine settles_of_fine clus fun x hx y _ hx0 hy0 => ?_
        have hx1 : x = w₁ := by
          have : x = 0 ∨ x = w₁ := by simpa using hx
          exact this.resolve_left hx0.ne'
        have g1 := low x y hx0 hy0 (Or.inl (by rw [hx1]; exact a1))
        have g2 := c1 w₁ pw₁ a2
        have g3 := c2 w₁ pw₁ a3
        simp only [Nat.cast_zero, zero_mul, zero_add]
        linarith
      · have hj' : (1 : ℝ) ≤ j := by exact_mod_cast hj
        exact s2 0 j ⟨pw₁, Or.inr (le_mul_of_one_le_left pw₁.le hj')⟩
    · have hi' : (1 : ℝ) ≤ i := by exact_mod_cast hi
      exact s2 i j ⟨pw₁, Or.inl (le_mul_of_one_le_left pw₁.le hi')⟩
  refine ⟨ends, fun φ hφ θc hc θi hi => ?_⟩
  obtain ⟨k, hk⟩ := ends
  exact recurrent_nested_settled clus hw (fun φ hφ x y hx hy => (le_held clus hw he hφ hx.le hy.le).trans (hU x y hx hy).1)
    k Θ 0 0 hΘ hk φ hφ θc (by simpa using hc) θi (by simpa using hi)

end Surpyval.RecurrentFrailtyNestedCover

#print axioms Surpyval.RecurrentFrailtyNestedCover.recurrent_nested_cell
#print axioms Surpyval.RecurrentFrailtyNestedCover.recurrent_nested_settled
#print axioms Surpyval.RecurrentFrailtyNestedCover.recurrent_nested_tails
#print axioms Surpyval.RecurrentFrailtyNestedCover.recurrent_nested_cover
