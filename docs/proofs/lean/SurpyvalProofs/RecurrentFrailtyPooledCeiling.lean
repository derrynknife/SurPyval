import SurpyvalProofs.RecurrentFrailtyPooled

/-!
# Pooled probabilities: one peak at a given spread, and a ceiling

Theorem 12 (its first half) and Theorem 13 of `recurrent_frailty.rst`.
-/

open Real Set Filter Topology
open Surpyval.RecurrentFrailtyPooled

namespace Surpyval.RecurrentFrailtyPooledCeiling

variable {γ : Type*} [Fintype γ] {μ θ : ℝ}

/-- The slope of a source's term in the mean. -/
noncomputable def slope₁ (x N : ℕ) (μ θ : ℝ) : ℝ :=
  ∑ k ∈ Finset.range x, (μ + k * θ)⁻¹ - ∑ k ∈ Finset.range (N - x), (1 - μ + k * θ)⁻¹

/-- Minus the second derivative of a source's term in the mean. -/
noncomputable def curve₁ (x N : ℕ) (μ θ : ℝ) : ℝ :=
  ∑ k ∈ Finset.range x, ((μ + k * θ) ^ 2)⁻¹ + ∑ k ∈ Finset.range (N - x), ((1 - μ + k * θ) ^ 2)⁻¹

/-- `L_μ`, the slope of the log-likelihood in the mean. -/
noncomputable def slope (x N : γ → ℕ) (μ θ : ℝ) : ℝ := ∑ g, slope₁ (x g) (N g) μ θ

/-- `- L_μμ`, minus the second derivative of the log-likelihood in the mean. -/
noncomputable def curve (x N : γ → ℕ) (μ θ : ℝ) : ℝ := ∑ g, curve₁ (x g) (N g) μ θ

lemma sum_deriv (n : ℕ) {f f' : ℕ → ℝ → ℝ} (h : ∀ k, HasDerivAt (f k) (f' k μ) μ) :
    HasDerivAt (fun m => ∑ k ∈ Finset.range n, f k m) (∑ k ∈ Finset.range n, f' k μ) μ :=
  HasDerivAt.fun_sum fun k _ => h k

lemma slope_is (x N : γ → ℕ) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) :
    HasDerivAt (fun m => lik x N m θ) (slope x N μ θ) μ := by
  have h1 := sub_pos.2 hμ1
  have a : ∀ k : ℕ, HasDerivAt (fun m => log (m + k * θ)) (μ + k * θ)⁻¹ μ := fun k => by
    have := ((hasDerivAt_id' μ).add_const (k * θ)).log (by positivity)
    simpa using this
  have b : ∀ k : ℕ, HasDerivAt (fun m => log (1 - m + k * θ)) (-(1 - μ + k * θ)⁻¹) μ := fun k => by
    have := (((hasDerivAt_id' μ).const_sub 1).add_const (k * θ)).log (by positivity)
    simpa [neg_div] using this
  have hg : ∀ g, HasDerivAt (fun m => source (x g) (N g) m θ) (slope₁ (x g) (N g) μ θ) μ := fun g => by
    have := ((sum_deriv (x g) (f' := fun k m => (m + k * θ)⁻¹) a).add (sum_deriv (N g - x g)
      (f' := fun k m => -(1 - m + k * θ)⁻¹) b)).sub_const (∑ k ∈ Finset.range (N g), log (1 + k * θ))
    rw [Finset.sum_neg_distrib, ← sub_eq_add_neg] at this
    exact this
  exact HasDerivAt.fun_sum fun g _ => hg g

lemma curve_is (x N : γ → ℕ) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ) :
    HasDerivAt (fun m => slope x N m θ) (-curve x N μ θ) μ := by
  have h1 := sub_pos.2 hμ1
  have a : ∀ k : ℕ, HasDerivAt (fun m => (m + k * θ)⁻¹) (-((μ + k * θ) ^ 2)⁻¹) μ := fun k => by
    have := ((hasDerivAt_id' μ).add_const (k * θ)).fun_inv (by positivity)
    simpa [neg_div] using this
  have b : ∀ k : ℕ, HasDerivAt (fun m => (1 - m + k * θ)⁻¹) ((1 - μ + k * θ) ^ 2)⁻¹ μ := fun k => by
    have := (((hasDerivAt_id' μ).const_sub 1).add_const (k * θ)).fun_inv (by positivity)
    simpa using this
  have hg : ∀ g, HasDerivAt (fun m => slope₁ (x g) (N g) m θ) (-curve₁ (x g) (N g) μ θ) μ := fun g => by
    have := (sum_deriv (x g) (f' := fun k m => -((m + k * θ) ^ 2)⁻¹) a).sub (sum_deriv (N g - x g)
      (f' := fun k m => ((1 - m + k * θ) ^ 2)⁻¹) b)
    rw [Finset.sum_neg_distrib, ← neg_add'] at this
    exact this
  have := HasDerivAt.fun_sum (u := Finset.univ) fun g _ => hg g
  rw [Finset.sum_neg_distrib] at this
  exact this

/-! ## What a step takes off -/

/-- `z - log (1 + z)` at `z = √y`. -/
noncomputable def loss (y : ℝ) : ℝ := √y - log (1 + √y)

lemma loss_zero : loss 0 = 0 := by simp [loss]

lemma loss_pos {y : ℝ} (hy : 0 < y) : 0 < loss y := by
  have h := sqrt_pos.2 hy
  have := log_lt_sub_one_of_pos (show 0 < 1 + √y by positivity) (by linarith)
  unfold loss; linarith

lemma loss_deriv {y : ℝ} (hy : 0 < y) : HasDerivAt loss (1 / (2 * (1 + √y))) y := by
  have h := sqrt_pos.2 hy
  have h1 := (hasDerivAt_sqrt hy.ne')
  have := h1.sub ((h1.const_add 1).log (by positivity))
  have e : 1 / (2 * (1 + √y)) = 1 / (2 * √y) - 1 / (2 * √y) / (1 + √y) := by field_simp; ring
  rw [e]; exact this

lemma loss_concave : ConcaveOn ℝ (Ici 0) loss := by
  refine AntitoneOn.concaveOn_of_deriv (convex_Ici 0) ?_ ?_ ?_
  · unfold loss
    exact continuous_sqrt.continuousOn.sub (ContinuousOn.log (by fun_prop) fun y _ => by positivity)
  · rw [interior_Ici]; exact fun y hy => (loss_deriv hy).differentiableAt.differentiableWithinAt
  · rw [interior_Ici]
    intro y hy y' hy' h
    rw [(loss_deriv hy).deriv, (loss_deriv hy').deriv]
    have := sqrt_le_sqrt h
    gcongr

lemma loss_add {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : loss (a + b) ≤ loss a + loss b := by
  rcases (add_nonneg ha hb).eq_or_lt with h | h
  · have ha0 : a = 0 := by linarith
    have hb0 : b = 0 := by linarith
    simp [ha0, hb0, loss_zero]
  · have key : ∀ c, 0 ≤ c → c ≤ a + b → c / (a + b) * loss (a + b) ≤ loss c := fun c hc hcab => by
      have := loss_concave.2 (self_mem_Ici : (0 : ℝ) ∈ Ici 0) (show a + b ∈ Ici (0 : ℝ) from h.le)
        (sub_nonneg.2 ((div_le_one h).2 hcab)) (show 0 ≤ c / (a + b) by positivity) (by ring)
      simpa [loss_zero, h.ne'] using this
    have h1 := key a ha (by linarith)
    have h2 := key b hb (by linarith)
    have h3 : a / (a + b) * loss (a + b) + b / (a + b) * loss (a + b) = loss (a + b) := by
      field_simp
    linarith

lemma loss_sum {ι : Type*} (s : Finset ι) {f : ι → ℝ} (hf : ∀ i, 0 ≤ f i) :
    loss (∑ i ∈ s, f i) ≤ ∑ i ∈ s, loss (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [loss_zero]
  | insert i s hi ih =>
    rw [Finset.sum_insert hi, Finset.sum_insert hi]
    exact (loss_add (hf i) (Finset.sum_nonneg fun j _ => hf j)).trans (by linarith)

/-- One term of the sum: a step of `z` standard units is at least the loss of `z ^ 2`. -/
lemma log_step {z : ℝ} (hz : -1 < z) : log (1 + z) ≤ z - loss (z ^ 2) := by
  unfold loss
  rw [sqrt_sq_eq_abs]
  rcases le_or_gt 0 z with h | h
  · rw [abs_of_nonneg h]; linarith
  · rw [abs_of_neg h]
    have h1 : |(-z)| < 1 := by rw [abs_of_pos (by linarith)]; linarith
    have hs := hasSum_log_sub_log_of_abs_lt_one h1
    have := hs.summable.sum_le_tsum {0} (fun k _ => by have : 0 ≤ -z := by linarith
                                                       positivity)
    rw [hs.tsum_eq] at this
    simp at this
    linarith

lemma log_term {t s : ℝ} (ht : 0 < t) (hts : 0 < t + s) :
    log (t + s) ≤ log t + s * t⁻¹ - loss (s ^ 2 * (t ^ 2)⁻¹) := by
  have h1 : t + s = t * (1 + s * t⁻¹) := by field_simp
  have h2 : 0 < 1 + s * t⁻¹ := by
    rw [h1] at hts; exact (mul_pos_iff_of_pos_left ht).1 hts
  have h3 := log_step (z := s * t⁻¹) (by linarith)
  rw [h1, log_mul ht.ne' h2.ne']
  have h4 : (s * t⁻¹) ^ 2 = s ^ 2 * (t ^ 2)⁻¹ := by rw [mul_pow, inv_pow]
  rw [h4] at h3
  linarith

lemma source_step (x N : ℕ) {m : ℝ} (hμ : 0 < μ) (hμ1 : μ < 1) (hm : 0 < m) (hm1 : m < 1)
    (hθ : 0 ≤ θ) : source x N m θ ≤ source x N μ θ + (m - μ) * slope₁ x N μ θ -
      loss ((m - μ) ^ 2 * curve₁ x N μ θ) := by
  have h1 := sub_pos.2 hμ1
  have h1' := sub_pos.2 hm1
  have a : ∑ k ∈ Finset.range x, log (m + k * θ) ≤ ∑ k ∈ Finset.range x, (log (μ + k * θ) +
      (m - μ) * (μ + k * θ)⁻¹ - loss ((m - μ) ^ 2 * ((μ + k * θ) ^ 2)⁻¹)) :=
    Finset.sum_le_sum fun k _ => by
      have := log_term (t := μ + k * θ) (s := m - μ) (by positivity)
        (by have : 0 < m + k * θ := by positivity
            linarith)
      rwa [show μ + k * θ + (m - μ) = m + k * θ by ring] at this
  have b : ∑ k ∈ Finset.range (N - x), log (1 - m + k * θ) ≤ ∑ k ∈ Finset.range (N - x),
      (log (1 - μ + k * θ) - (m - μ) * (1 - μ + k * θ)⁻¹ -
        loss ((m - μ) ^ 2 * ((1 - μ + k * θ) ^ 2)⁻¹)) :=
    Finset.sum_le_sum fun k _ => by
      have := log_term (t := 1 - μ + k * θ) (s := μ - m) (by positivity)
        (by have : 0 < 1 - m + k * θ := by positivity
            linarith)
      rw [show 1 - μ + k * θ + (μ - m) = 1 - m + k * θ by ring,
        show (μ - m) ^ 2 = (m - μ) ^ 2 by ring] at this
      linarith
  have c := loss_add (a := ∑ k ∈ Finset.range x, (m - μ) ^ 2 * ((μ + k * θ) ^ 2)⁻¹)
    (b := ∑ k ∈ Finset.range (N - x), (m - μ) ^ 2 * ((1 - μ + k * θ) ^ 2)⁻¹)
    (Finset.sum_nonneg fun k _ => by positivity) (Finset.sum_nonneg fun k _ => by positivity)
  have e := loss_sum (Finset.range x) (f := fun k => (m - μ) ^ 2 * ((μ + k * θ) ^ 2)⁻¹)
    fun k => by positivity
  have f := loss_sum (Finset.range (N - x)) (f := fun k => (m - μ) ^ 2 * ((1 - μ + k * θ) ^ 2)⁻¹)
    fun k => by positivity
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum] at a
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum] at b
  rw [← Finset.mul_sum, ← Finset.mul_sum, ← mul_add] at c
  rw [← Finset.mul_sum] at e f
  unfold source slope₁ curve₁
  rw [mul_sub]
  linarith

lemma curve₁_nonneg (x N : ℕ) (μ θ : ℝ) : 0 ≤ curve₁ x N μ θ :=
  add_nonneg (Finset.sum_nonneg fun k _ => by positivity) (Finset.sum_nonneg fun k _ => by positivity)

/-- From a mean `μ` to a mean `m` the likelihood rises by no more than the slope says, less the loss
that the second derivative at `μ` alone gives. -/
lemma lik_step (x N : γ → ℕ) {m : ℝ} (hμ : 0 < μ) (hμ1 : μ < 1) (hm : 0 < m) (hm1 : m < 1)
    (hθ : 0 ≤ θ) : lik x N m θ ≤ lik x N μ θ + (m - μ) * slope x N μ θ -
      loss ((m - μ) ^ 2 * curve x N μ θ) := by
  have h := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) =>
    source_step (x g) (N g) hμ hμ1 hm hm1 hθ
  have hl := loss_sum Finset.univ (f := fun g => (m - μ) ^ 2 * curve₁ (x g) (N g) μ θ)
    fun g => mul_nonneg (sq_nonneg _) (curve₁_nonneg _ _ _ _)
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum] at h
  rw [← Finset.mul_sum] at hl
  unfold lik slope curve
  linarith

lemma curve_pos {x N : γ → ℕ} (h1 : ∃ g, 0 < x g) (hμ : 0 < μ) (hθ : 0 ≤ θ) : 0 < curve x N μ θ := by
  obtain ⟨g, hg⟩ := h1
  refine Finset.sum_pos' (fun g _ => curve₁_nonneg _ _ _ _) ⟨g, Finset.mem_univ g, ?_⟩
  refine add_pos_of_pos_of_nonneg (Finset.sum_pos (fun k _ => by positivity) ⟨0, by simpa using hg⟩)
    (Finset.sum_nonneg fun k _ => by positivity)

/-- **Theorem 12, first half**, of recurrent_frailty.rst. Let some trial be an event and some not. At a
given `θ` there is one mean where the slope is 0, and the likelihood is lower at every other mean. -/
theorem recurrent_probabilities_one_peak {x N : γ → ℕ} (h : ∀ g, x g ≤ N g) (h1 : ∃ g, 0 < x g)
    (h0 : ∃ g, x g < N g) (hθ : 0 ≤ θ) :
    ∃ m ∈ Ioo (0 : ℝ) 1, slope x N m θ = 0 ∧
      ∀ m' ∈ Ioo (0 : ℝ) 1, m' ≠ m → lik x N m' θ < lik x N m θ ∧ slope x N m' θ ≠ 0 := by
  have low : ∀ m ∈ Ioo (0 : ℝ) 1, slope x N m θ = 0 → ∀ m' ∈ Ioo (0 : ℝ) 1, m' ≠ m →
      lik x N m' θ < lik x N m θ := by
    intro m hm hs m' hm' hne
    have := lik_step x N hm.1 hm.2 hm'.1 hm'.2 hθ
    have hp := loss_pos (mul_pos (pow_pos (abs_pos.2 (sub_ne_zero.2 hne)) 2)
      (curve_pos (N := N) h1 hm.1 hθ))
    rw [sq_abs] at hp
    rw [hs] at this
    linarith
  obtain ⟨m, hm, t, ht, hb⟩ := best_of_bounded (K := {θ}) h h1 h0 isClosed_singleton rfl
    (by simpa using hθ) (fun M => ⟨θ, fun m _ t ht _ => le_of_eq ht⟩)
  have ht : t = θ := ht
  subst ht
  have hs : slope x N m t = 0 := by
    refine IsLocalMax.hasDerivAt_eq_zero ?_ (slope_is x N hm.1 hm.2 hθ)
    filter_upwards [isOpen_Ioo.mem_nhds hm] with m' hm'
    exact hb m' hm' t rfl
  exact ⟨m, hm, hs, fun m' hm' hne => ⟨low m hm hs m' hm' hne, fun hs' =>
    lt_irrefl _ ((low m hm hs m' hm' hne).trans (low m' hm' hs' m hm hne.symm))⟩⟩

/-- **Theorem 13** of recurrent_frailty.rst. Let `μ` be any mean and `l ^ 2 = L_μ ^ 2 / (- L_μμ)`
there. Where `l < 1`, the likelihood at `θ` is nowhere above `L(μ, θ) - l - log (1 - l)`. -/
theorem recurrent_probabilities_ceiling (x N : γ → ℕ) (hμ : 0 < μ) (hμ1 : μ < 1) (hθ : 0 ≤ θ)
    {l : ℝ} (hl0 : 0 ≤ l) (hl : l < 1) (hls : l ^ 2 * curve x N μ θ = slope x N μ θ ^ 2) {m : ℝ}
    (hm : 0 < m) (hm1 : m < 1) : lik x N m θ ≤ lik x N μ θ - l - log (1 - l) := by
  have h := lik_step x N hμ hμ1 hm hm1 hθ
  have hc : 0 ≤ curve x N μ θ := Finset.sum_nonneg fun g _ => curve₁_nonneg _ _ _ _
  set u := √((m - μ) ^ 2 * curve x N μ θ) with hu
  have hu0 : 0 ≤ u := sqrt_nonneg _
  have hus : (m - μ) * slope x N μ θ ≤ l * u := by
    refine le_of_abs_le ((sq_le_sq₀ (abs_nonneg _) (by positivity)).1 ?_)
    rw [sq_abs, mul_pow, mul_pow, hu, sq_sqrt (by positivity), ← hls]
    exact le_of_eq (by ring)
  have hlo : loss ((m - μ) ^ 2 * curve x N μ θ) = u - log (1 + u) := rfl
  have h1l := sub_pos.2 hl
  have hlog : log (1 + u) + log (1 - l) ≤ (1 + u) * (1 - l) - 1 := by
    rw [← log_mul (by positivity) h1l.ne']; exact log_le_sub_one_of_pos (by positivity)
  rw [hlo] at h
  linarith

end Surpyval.RecurrentFrailtyPooledCeiling

#print axioms Surpyval.RecurrentFrailtyPooledCeiling.recurrent_probabilities_one_peak
#print axioms Surpyval.RecurrentFrailtyPooledCeiling.recurrent_probabilities_ceiling
