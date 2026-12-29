import Mathlib

/-!
# Pooled probabilities

Theorems 11, 12 (its first half) and 13 of `recurrent_frailty.rst`: `pooled_rate` for probabilities.
Source `g` had `x g` events in `N g` trials; `μ` is the mean and `θ = 1 / (a + b)`.
-/

open Real Set Filter Topology

namespace Surpyval.RecurrentFrailtyPooled

variable {γ : Type*} [Fintype γ]

/-- What a source of `x` events in `N` trials adds to the beta-binomial log-likelihood, but for a
constant. -/
noncomputable def source (x N : ℕ) (μ θ : ℝ) : ℝ :=
  ∑ k ∈ Finset.range x, log (μ + k * θ) + ∑ k ∈ Finset.range (N - x), log (1 - μ + k * θ)
    - ∑ k ∈ Finset.range N, log (1 + k * θ)

/-- The log-likelihood of `pooled_rate` for probabilities, but for a constant. -/
noncomputable def lik (x N : γ → ℕ) (μ θ : ℝ) : ℝ := ∑ g, source (x g) (N g) μ θ

variable {μ θ : ℝ}

lemma source_swap {x N : ℕ} (h : x ≤ N) (μ θ : ℝ) : source (N - x) N (1 - μ) θ = source x N μ θ := by
  unfold source
  rw [Nat.sub_sub_self h, sub_sub_cancel, add_comm (∑ k ∈ Finset.range (N - x), _)]

lemma source_split {x N : ℕ} (h : x ≤ N) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) :
    source x N μ θ = ∑ k ∈ Finset.range x, log ((μ + k * θ) / (1 + k * θ)) +
      ∑ k ∈ Finset.range (N - x), log ((1 - μ + k * θ) / (1 + (x + k) * θ)) := by
  have hs : ∑ k ∈ Finset.range N, log (1 + k * θ) = ∑ k ∈ Finset.range x, log (1 + k * θ) +
      ∑ k ∈ Finset.range (N - x), log (1 + (x + k) * θ) := by
    conv_lhs => rw [← Nat.add_sub_cancel' h, Finset.sum_range_add]
    simp
  have h1 : ∀ k ∈ Finset.range x, log ((μ + k * θ) / (1 + k * θ)) =
      log (μ + k * θ) - log (1 + k * θ) := fun k _ => log_div (by positivity) (by positivity)
  have h2 : ∀ k ∈ Finset.range (N - x), log ((1 - μ + k * θ) / (1 + (x + k) * θ)) =
      log (1 - μ + k * θ) - log (1 + (x + k) * θ) := fun k _ =>
    log_div (by have := sub_pos.2 hμ1; positivity) (by positivity)
  rw [Finset.sum_congr rfl h1, Finset.sum_congr rfl h2, Finset.sum_sub_distrib,
    Finset.sum_sub_distrib, source, hs]
  ring

lemma terms_nonpos (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) (x k : ℕ) :
    log ((μ + k * θ) / (1 + k * θ)) ≤ 0 ∧ log ((1 - μ + k * θ) / (1 + (x + k) * θ)) ≤ 0 := by
  have h1 := sub_pos.2 hμ1
  constructor
  · refine log_nonpos (by positivity) ((div_le_one (by positivity)).2 (by linarith))
  · refine log_nonpos (by positivity) ((div_le_one (by positivity)).2 ?_)
    nlinarith [mul_nonneg (Nat.cast_nonneg x : (0 : ℝ) ≤ x) hθ]

lemma sum_le_first {n : ℕ} (hn : 0 < n) {f : ℕ → ℝ} (hf : ∀ k, f k ≤ 0) :
    ∑ k ∈ Finset.range n, f k ≤ f 0 := by
  have := Finset.sum_erase_add (Finset.range n) f (Finset.mem_range.2 hn)
  have h2 : ∑ k ∈ (Finset.range n).erase 0, f k ≤ 0 := Finset.sum_nonpos fun k _ => hf k
  linarith

lemma source_nonpos {x N : ℕ} (h : x ≤ N) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) :
    source x N μ θ ≤ 0 := by
  rw [source_split h hμ hμ1 hθ]
  exact add_nonpos (Finset.sum_nonpos fun k _ => (terms_nonpos hμ hμ1 hθ x k).1)
    (Finset.sum_nonpos fun k _ => (terms_nonpos hμ hμ1 hθ x k).2)

/-- A source with an event is at most `log μ`. -/
lemma source_le_log {x N : ℕ} (h : x ≤ N) (hx : 0 < x) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) :
    source x N μ θ ≤ log μ := by
  rw [source_split h hμ hμ1 hθ]
  have h1 := sum_le_first hx fun k => (terms_nonpos hμ hμ1 hθ x k).1
  have h2 := Finset.sum_nonpos fun k (_ : k ∈ Finset.range (N - x)) => (terms_nonpos hμ hμ1 hθ x k).2
  simp only [Nat.cast_zero, zero_mul, add_zero, div_one] at h1
  linarith

/-- A source with a trial without an event is at most `log (1 - μ)`. -/
lemma source_le_log' {x N : ℕ} (hx : x < N) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) :
    source x N μ θ ≤ log (1 - μ) := by
  rw [← source_swap hx.le]
  exact source_le_log (Nat.sub_le _ _) (Nat.sub_pos_of_lt hx) (sub_pos.2 hμ1) (by linarith) hθ

/-- A source with both is at most `- log (1 + θ)`. -/
lemma source_le_spread {x N : ℕ} (h0 : 0 < x) (hx : x < N) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) :
    source x N μ θ ≤ -log (1 + θ) := by
  rw [source_split hx.le hμ hμ1 hθ]
  have h1 := Finset.sum_nonpos fun k (_ : k ∈ Finset.range x) => (terms_nonpos hμ hμ1 hθ x k).1
  have h2 := sum_le_first (Nat.sub_pos_of_lt hx) fun k => (terms_nonpos hμ hμ1 hθ x k).2
  have hx1 : (1 : ℝ) ≤ x := by exact_mod_cast h0
  have h3 : log ((1 - μ + ((0 : ℕ) : ℝ) * θ) / (1 + (x + ((0 : ℕ) : ℝ)) * θ)) ≤ -log (1 + θ) := by
    rw [← log_inv]
    have hm := sub_pos.2 hμ1
    refine log_le_log (by positivity) ?_
    rw [div_le_iff₀ (by positivity), inv_mul_eq_div, le_div_iff₀ (by positivity)]
    simp only [Nat.cast_zero, zero_mul, add_zero]
    nlinarith [mul_nonneg (sub_nonneg.2 hx1) hθ]
  linarith

lemma source_continuousOn (x N : ℕ) :
    ContinuousOn (fun p : ℝ × ℝ => source x N p.1 p.2) (Ioo 0 1 ×ˢ Ici 0) := by
  have key : ∀ (n : ℕ) (f : ℝ × ℝ → ℝ), Continuous f → (∀ p ∈ Ioo (0 : ℝ) 1 ×ˢ Ici (0 : ℝ), 0 < f p) →
      ContinuousOn (fun p : ℝ × ℝ => ∑ k ∈ Finset.range n, log (f p + k * p.2)) (Ioo 0 1 ×ˢ Ici 0) := by
    intro n f hf hp
    refine continuousOn_finsetSum _ fun k _ => ContinuousOn.log (by fun_prop) fun p hpp => ?_
    have h1 := hp p hpp
    have h2 : 0 ≤ p.2 := hpp.2
    positivity
  exact ((key x _ continuous_fst fun p hp => hp.1.1).add
    (key (N - x) (fun p => 1 - p.1) (by fun_prop) fun p hp => sub_pos.2 hp.1.2)).sub
    (key N (fun _ => 1) (by fun_prop) fun _ _ => one_pos)

lemma lik_le_source (x N : γ → ℕ) (h : ∀ g, x g ≤ N g) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) (g : γ) :
    lik x N μ θ ≤ source (x g) (N g) μ θ := by
  classical
  have h1 := Finset.sum_erase_add Finset.univ (fun g => source (x g) (N g) μ θ) (Finset.mem_univ g)
  have h2 : ∑ g' ∈ Finset.univ.erase g, source (x g') (N g') μ θ ≤ 0 :=
    Finset.sum_nonpos fun g' _ => source_nonpos (h g') hμ hμ1 hθ
  unfold lik; linarith

lemma best_of_bounded {x N : γ → ℕ} (h : ∀ g, x g ≤ N g) (h1 : ∃ g, 0 < x g) (h0 : ∃ g, x g < N g)
    {K : Set ℝ} (hK : IsClosed K) {t₀ : ℝ} (hK0 : t₀ ∈ K) (hKp : K ⊆ Ici 0)
    (hb : ∀ M, ∃ Θ, ∀ m ∈ Ioo (0 : ℝ) 1, ∀ t ∈ K, M ≤ lik x N m t → t ≤ Θ) :
    ∃ m ∈ Ioo (0 : ℝ) 1, ∃ t ∈ K, ∀ m' ∈ Ioo (0 : ℝ) 1, ∀ t' ∈ K, lik x N m' t' ≤ lik x N m t := by
  obtain ⟨g₁, hg₁⟩ := h1
  obtain ⟨g₀, hg₀⟩ := h0
  obtain ⟨M, hMdef⟩ : ∃ M, M = lik x N (1 / 2) t₀ := ⟨_, rfl⟩
  obtain ⟨Θ, hΘ⟩ := hb M
  have hin : ∀ m ∈ Ioo (0 : ℝ) 1, ∀ t ∈ K, M ≤ lik x N m t →
      (m, t) ∈ Icc (exp M) (1 - exp M) ×ˢ (K ∩ Icc 0 Θ) := by
    intro m hm t ht hM
    have h2 := (hM.trans (lik_le_source x N h hm.1 hm.2 (hKp ht) g₁)).trans
      (source_le_log (h g₁) hg₁ hm.1 hm.2 (hKp ht))
    have h3 := (hM.trans (lik_le_source x N h hm.1 hm.2 (hKp ht) g₀)).trans
      (source_le_log' hg₀ hm.1 hm.2 (hKp ht))
    rw [le_log_iff_exp_le hm.1] at h2
    rw [le_log_iff_exp_le (sub_pos.2 hm.2)] at h3
    exact ⟨⟨h2, by linarith⟩, ht, hKp ht, hΘ m hm t ht hM⟩
  have hhalf : ((1 / 2 : ℝ), t₀) ∈ Icc (exp M) (1 - exp M) ×ˢ (K ∩ Icc 0 Θ) :=
    hin _ ⟨by norm_num, by norm_num⟩ _ hK0 hMdef.le
  have hsub : Icc (exp M) (1 - exp M) ×ˢ (K ∩ Icc 0 Θ) ⊆ Ioo (0 : ℝ) 1 ×ˢ Ici (0 : ℝ) := by
    rintro ⟨m, t⟩ ⟨⟨a, b⟩, -, c, -⟩
    exact ⟨⟨(exp_pos M).trans_le a, by linarith [exp_pos M]⟩, c⟩
  have hc : ContinuousOn (fun p : ℝ × ℝ => lik x N p.1 p.2) (Icc (exp M) (1 - exp M) ×ˢ (K ∩ Icc 0 Θ)) := by
    refine ContinuousOn.mono ?_ hsub
    unfold lik
    exact continuousOn_finsetSum _ fun g _ => source_continuousOn (x g) (N g)
  have hcomp : IsCompact (Icc (exp M) (1 - exp M) ×ˢ (K ∩ Icc 0 Θ)) :=
    isCompact_Icc.prod (isCompact_Icc.inter_left hK)
  obtain ⟨p, hmt, hmax⟩ := hcomp.exists_isMaxOn ⟨_, hhalf⟩ hc
  obtain ⟨m, t⟩ := p
  have hmax' : ∀ m' t', (m', t') ∈ Icc (exp M) (1 - exp M) ×ˢ (K ∩ Icc 0 Θ) →
      lik x N m' t' ≤ lik x N m t := fun m' t' h' => isMaxOn_iff.1 hmax (m', t') h'
  have hM : M ≤ lik x N m t := hMdef.trans_le (hmax' _ _ hhalf)
  refine ⟨m, (hsub hmt).1, t, hmt.2.1, fun m' hm' t' ht' => ?_⟩
  by_cases hh : M ≤ lik x N m' t'
  · exact hmax' _ _ (hin m' hm' t' ht' hh)
  · exact (not_le.1 hh).le.trans hM

/-- More spread is better for a source that had only events, and strictly so with two trials. -/
lemma source_all_mono {N : ℕ} (hμ : 0 < μ) (hμ1 : μ < 1) {t : ℝ} (hθ : 0 ≤ θ) (ht : θ < t) :
    source N N μ θ ≤ source N N μ t ∧ (2 ≤ N → source N N μ θ < source N N μ t) := by
  have ht0 : 0 ≤ t := by linarith
  rw [source_split le_rfl hμ hμ1 hθ, source_split le_rfl hμ hμ1 ht0]
  simp only [Nat.sub_self, Finset.range_zero, Finset.sum_empty, add_zero]
  have key : ∀ k : ℕ, (μ + k * t) / (1 + k * t) - (μ + k * θ) / (1 + k * θ) =
      k * ((1 - μ) * (t - θ)) / ((1 + k * t) * (1 + k * θ)) := fun k => by
    rw [div_sub_div _ _ (by positivity) (by positivity)]; ring_nf
  have hp : 0 < (1 - μ) * (t - θ) := mul_pos (sub_pos.2 hμ1) (sub_pos.2 ht)
  have hle : ∀ k ∈ Finset.range N, log ((μ + k * θ) / (1 + k * θ)) ≤ log ((μ + k * t) / (1 + k * t)) := by
    intro k _
    refine log_le_log (by positivity) (sub_nonneg.1 ?_)
    rw [key]; positivity
  refine ⟨Finset.sum_le_sum hle, fun hN => Finset.sum_lt_sum hle ⟨1, Finset.mem_range.2 hN, ?_⟩⟩
  refine log_lt_log (by positivity) (sub_pos.1 ?_)
  rw [key]; positivity

/-- **Theorem 11** of recurrent_frailty.rst. Let some trial be an event and some not. In `pooled_rate`
for probabilities there is a best answer if and only if some source had both, or every source had one
trial. -/
theorem recurrent_probabilities_iff {x N : γ → ℕ} (h : ∀ g, x g ≤ N g) (hN : ∀ g, 0 < N g)
    (h1 : ∃ g, 0 < x g) (h0 : ∃ g, x g < N g) :
    (∃ m ∈ Ioo (0 : ℝ) 1, ∃ t, 0 ≤ t ∧ ∀ m' ∈ Ioo (0 : ℝ) 1, ∀ t', 0 ≤ t' → lik x N m' t' ≤ lik x N m t) ↔
      (∃ g, 0 < x g ∧ x g < N g) ∨ ∀ g, N g = 1 := by
  constructor
  · rintro ⟨m, hm, t, ht, hb⟩
    by_contra hcon
    push Not at hcon
    obtain ⟨hno, g₂, hg₂⟩ := hcon
    have hall : ∀ g, x g = 0 ∨ x g = N g := fun g => by
      rcases Nat.eq_zero_or_pos (x g) with h' | h'
      · exact Or.inl h'
      · exact Or.inr (le_antisymm (h g) (hno g h'))
    have hs : ∀ g, source (x g) (N g) m t ≤ source (x g) (N g) m (t + 1) ∧
        (2 ≤ N g → source (x g) (N g) m t < source (x g) (N g) m (t + 1)) := by
      intro g
      rcases hall g with h' | h'
      · rw [← source_swap (h g), ← source_swap (h g) m (t + 1), h', Nat.sub_zero]
        exact source_all_mono (sub_pos.2 hm.2) (by linarith [hm.1]) ht (by linarith)
      · rw [h']; exact source_all_mono hm.1 hm.2 ht (by linarith)
    have hg₂' : 2 ≤ N g₂ := by have := hN g₂; omega
    exact absurd (hb m hm (t + 1) (by linarith)) (not_le.2
      (Finset.sum_lt_sum (fun g _ => (hs g).1) ⟨g₂, Finset.mem_univ _, (hs g₂).2 hg₂'⟩))
  · rintro (⟨g, hg0, hg1⟩ | hone)
    · obtain ⟨m, hm, t, ht, hb⟩ := best_of_bounded h h1 h0 isClosed_Ici self_mem_Ici subset_rfl
        (fun M => ⟨exp (-M) - 1, fun m hm t ht hM => by
          have ht : (0 : ℝ) ≤ t := ht
          have h2 := (hM.trans (lik_le_source x N h hm.1 hm.2 ht g)).trans
            (source_le_spread hg0 hg1 hm.1 hm.2 ht)
          have h3 : log (1 + t) ≤ -M := by linarith
          rw [log_le_iff_le_exp (by positivity)] at h3
          linarith⟩)
      exact ⟨m, hm, t, ht, fun m' hm' t' ht' => hb m' hm' t' ht'⟩
    · obtain ⟨m, hm, t, ht, hb⟩ := best_of_bounded (K := {0}) h h1 h0 isClosed_singleton rfl
        (by simp) (fun M => ⟨0, fun m _ t ht _ => le_of_eq ht⟩)
      have ht : t = 0 := ht
      subst ht
      refine ⟨m, hm, 0, le_rfl, fun m' hm' t' _ => ?_⟩
      have : lik x N m' t' = lik x N m' 0 := by
        unfold lik source
        refine Finset.sum_congr rfl fun g _ => ?_
        have hx : x g ≤ 1 := hone g ▸ h g
        rw [hone g]
        interval_cases x g <;> simp
      rw [this]; exact hb m' hm' 0 rfl

end Surpyval.RecurrentFrailtyPooled

#print axioms Surpyval.RecurrentFrailtyPooled.recurrent_probabilities_iff
