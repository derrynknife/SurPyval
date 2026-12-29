import Mathlib

/-!
# Growth models with covariates: items watched alike

Theorems 2 and 3 of `docs/proofs/growth_covariates.rst`. Every item is watched from `a` to `b`, with covariates that do not change, and events have known times or are counted over intervals. The rate is `e ^ (α + β ⬝ᵥ z) g_s(t)`, for any baseline `g`. Where the model without covariates has no best
fit to the events of all items together, the model with covariates has none (`growth_alike_none`). For a MusaOkumoto, `g_s(t) = 1 / (1 + s t)`, there is a condition on the failures that is enough (`growth_musa_none`), and one age for each failure is all that has to be looked at (`growth_musa_ages`).
-/

open Real Set Filter Topology Matrix MeasureTheory

namespace Surpyval.GrowthCovariatesAlike

/-! ## The model -/

/-- What is known of an event: its time, or the interval over which it was counted. -/
inductive Seen where
  | at (x : ℝ)
  | between (c d : ℝ)

/-- The rate at the time, or the rate summed over the interval. -/
noncomputable def Seen.mass (g : ℝ → ℝ) : Seen → ℝ
  | .at x => g x
  | .between c d => ∫ t in c..d, g t

variable {κ ε S : Type*} [Fintype κ] [Fintype ε] {p : ℕ}

/-- The events: how many of each kind, what is known of their time, and whose they are. `z` are the covariates of the items, watched from `a` to `b`. -/
structure AlikeData (κ ε : Type*) (p : ℕ) where
  a : ℝ
  b : ℝ
  z : κ → Fin p → ℝ
  n : ε → ℝ
  seen : ε → Seen
  item : ε → κ

/-- The log-likelihood with covariates (but for the constants of the counts). -/
noncomputable def alikeLik (g : S → ℝ → ℝ) (D : AlikeData κ ε p) (α : ℝ) (s : S) (β : Fin p → ℝ) : ℝ :=
  ∑ j, D.n j * (α + β ⬝ᵥ D.z (D.item j) + log ((D.seen j).mass (g s))) - ∑ i, exp (α + β ⬝ᵥ D.z i) * ∫ t in D.a..D.b, g s t

/-- The log-likelihood without covariates, of the events of all items together. -/
noncomputable def pooledLik (g : S → ℝ → ℝ) (D : AlikeData κ ε p) (α : ℝ) (s : S) : ℝ :=
  ∑ j, D.n j * (α + log ((D.seen j).mass (g s))) - Fintype.card κ * (exp α * ∫ t in D.a..D.b, g s t)

omit [Fintype κ] [Fintype ε] in
/-- The shapes that count: those of the model (`A`) at which no event is impossible. -/
def Possible (A : S → Prop) (g : S → ℝ → ℝ) (D : AlikeData κ ε p) (s : S) : Prop := A s ∧ ∀ j, 0 < (D.seen j).mass (g s)

def IsAlikeBest (A : S → Prop) (g : S → ℝ → ℝ) (D : AlikeData κ ε p) (α : ℝ) (s : S) (β : Fin p → ℝ) : Prop :=
  Possible A g D s ∧ ∀ α' s' β', Possible A g D s' → alikeLik g D α' s' β' ≤ alikeLik g D α s β

def IsPooledBest (A : S → Prop) (g : S → ℝ → ℝ) (D : AlikeData κ ε p) (α : ℝ) (s : S) : Prop :=
  Possible A g D s ∧ ∀ α' s', Possible A g D s' → pooledLik g D α' s' ≤ pooledLik g D α s

/-! ## Theorem 2 -/

/-- With `α` moved by a number that depends on `β` alone, the two log-likelihoods differ by one that does. -/
lemma alike_split [Nonempty κ] (g : S → ℝ → ℝ) (D : AlikeData κ ε p) (β : Fin p → ℝ) :
    ∃ c C : ℝ, ∀ α s, alikeLik g D (α + c) s β = pooledLik g D α s + C := by
  set W := ∑ i, exp (β ⬝ᵥ D.z i) with hW
  have hW0 : 0 < W := Finset.sum_pos (fun i _ => exp_pos _) Finset.univ_nonempty
  have hk : (0 : ℝ) < Fintype.card κ := Nat.cast_pos.2 Fintype.card_pos
  set c := log (Fintype.card κ / W) with hc
  refine ⟨c, ∑ j, D.n j * (c + β ⬝ᵥ D.z (D.item j)), fun α s => ?_⟩
  have h1 : ∑ i, exp (α + c + β ⬝ᵥ D.z i) * ∫ t in D.a..D.b, g s t = Fintype.card κ * (exp α * ∫ t in D.a..D.b, g s t) := by
    have e : ∀ i, exp (α + c + β ⬝ᵥ D.z i) = exp α * (Fintype.card κ / W) * exp (β ⬝ᵥ D.z i) := fun i => by rw [exp_add, exp_add, hc, exp_log (div_pos hk hW0)]
    simp only [e]
    rw [← Finset.sum_mul, ← Finset.mul_sum, ← hW]; field_simp
  unfold alikeLik pooledLik
  rw [h1]
  have h2 : ∑ j, D.n j * (α + c + β ⬝ᵥ D.z (D.item j) + log ((D.seen j).mass (g s))) = ∑ j, D.n j * (α + log ((D.seen j).mass (g s))) + ∑ j, D.n j * (c + β ⬝ᵥ D.z (D.item j)) := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun j _ => by ring
  rw [h2]; ring

/-- **Theorem 2** of growth_covariates.rst. Every item watched over the same stretch, covariates that do not change, events at known times or counted, and any baseline. If the model without covariates has no best fit to the events of all items together, the model with covariates has none. -/
theorem growth_alike_none [Nonempty κ] {A : S → Prop} {g : S → ℝ → ℝ} {D : AlikeData κ ε p} (h : ¬ ∃ α s, IsPooledBest A g D α s) : ¬ ∃ α s β, IsAlikeBest A g D α s β := by
  rintro ⟨α, s, β, hs, hbest⟩
  obtain ⟨c, C, hc⟩ := alike_split g D β
  refine h ⟨α - c, s, hs, fun α' s' hs' => ?_⟩
  have h1 := hbest (α' + c) s' β hs'
  have h2 := hc (α - c) s
  rw [sub_add_cancel] at h2
  rw [hc, h2] at h1; linarith

/-! ## Theorem 3 -/

/-- The rate of a MusaOkumoto, but for its scale. -/
noncomputable def musa (s t : ℝ) : ℝ := 1 / (1 + s * t)

section Musa

variable {a b s : ℝ} (ha : 0 ≤ a) (hab : a < b) (hs : 0 < s)
include ha hab hs

omit hab in
lemma one_st {t : ℝ} (ht : a ≤ t) : 0 < 1 + s * t := by have := mul_nonneg hs.le (ha.trans ht); linarith

omit hab in
lemma log_slope {t : ℝ} (ht : a ≤ t) : HasDerivAt (fun t => log (1 + s * t)) (s / (1 + s * t)) t := by
  have h := (((hasDerivAt_id t).const_mul s).const_add 1).log (one_st ha hs ht).ne'
  exact h.congr_deriv (by simp only [id, mul_one])

omit hab in
lemma slope_slope {t : ℝ} (ht : a ≤ t) : HasDerivAt (fun t => s / (1 + s * t)) (-(s ^ 2 / (1 + s * t) ^ 2)) t := by
  have h := (hasDerivAt_const t s).div (((hasDerivAt_id t).const_mul s).const_add 1) (one_st ha hs ht).ne'
  exact h.congr_deriv (by simp only [id, mul_one]; ring)

omit ha hs in
lemma cont_on {f : ℝ → ℝ} (hf : ∀ t, a ≤ t → ContinuousAt f t) : ContinuousOn f (uIcc a b) := by
  rw [uIcc_of_le hab.le]; exact fun t ht => (hf t ht.1).continuousWithinAt

omit hab in
lemma kernel_cont {t : ℝ} (ht : a ≤ t) : ContinuousAt (fun y => s ^ 2 / (1 + s * y) ^ 2) t := by
  have h : ContinuousAt (fun y => (1 + s * y) ^ 2) t := by fun_prop
  exact continuousAt_const.div h (pow_ne_zero 2 (one_st ha hs ht).ne')

omit ha hab hs in
lemma cont_max (t x : ℝ) : ContinuousAt (fun y : ℝ => max (y - t) 0) x := by fun_prop

omit ha hab hs in
lemma cont_sq (a x : ℝ) : ContinuousAt (fun y : ℝ => (y - a) ^ 2 / 2) x := by fun_prop

omit hab in
/-- `log (1 + s t)` is a constant and a mix of the functions `- max (y - t) 0`, with weights not below 0. -/
lemma log_mix {t : ℝ} (ht : t ∈ Icc a b) : log (1 + s * t) = log (1 + s * b) - (b - t) * (s / (1 + s * b)) - ∫ y in a..b, max (y - t) 0 * (s ^ 2 / (1 + s * y) ^ 2) := by
  have hc : ∀ x, a ≤ x → ContinuousAt (fun y => max (y - t) 0 * (s ^ 2 / (1 + s * y) ^ 2)) x := fun x hx => (cont_max t x).mul (kernel_cont ha hs hx)
  have hi : ∀ x y, a ≤ x → x ≤ y → IntervalIntegrable (fun y => max (y - t) 0 * (s ^ 2 / (1 + s * y) ^ 2)) volume x y := fun x y hx hxy =>
    ContinuousOn.intervalIntegrable (by rw [uIcc_of_le hxy]; exact fun z hz => (hc z (hx.trans hz.1)).continuousWithinAt)
  rw [← intervalIntegral.integral_add_adjacent_intervals (hi a t le_rfl ht.1) (hi t b ht.1 ht.2)]
  have h1 : ∫ y in a..t, max (y - t) 0 * (s ^ 2 / (1 + s * y) ^ 2) = 0 := by
    rw [intervalIntegral.integral_congr (g := fun _ => 0) fun y hy => ?_]
    · simp
    · rw [uIcc_of_le ht.1] at hy
      simp only; rw [max_eq_right (by linarith [hy.2]), zero_mul]
  have h2 : ∫ y in t..b, max (y - t) 0 * (s ^ 2 / (1 + s * y) ^ 2) = (-((b - t) * (s / (1 + s * b))) + log (1 + s * b)) - (-((t - t) * (s / (1 + s * t))) + log (1 + s * t)) := by
    refine intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun y => -((y - t) * (s / (1 + s * y))) + log (1 + s * y)) (fun y hy => ?_) (hi t b ht.1 ht.2)
    rw [uIcc_of_le ht.2] at hy
    have hy' := ht.1.trans hy.1
    refine ((((hasDerivAt_id y).sub_const t).mul (slope_slope ha hs hy')).neg.add (log_slope ha hs hy')).congr_deriv ?_
    rw [max_eq_left (by linarith [hy.1])]
    simp only [id]; ring
  rw [h1, h2]; ring

/-- The same, summed over all times from `a` to `b`. -/
lemma log_mix_all : ∫ t in a..b, log (1 + s * t) = (b - a) * log (1 + s * b) - (b - a) ^ 2 / 2 * (s / (1 + s * b)) - ∫ y in a..b, (y - a) ^ 2 / 2 * (s ^ 2 / (1 + s * y) ^ 2) := by
  have hlc : ContinuousOn (fun t => log (1 + s * t)) (uIcc a b) := cont_on hab fun t ht => (log_slope ha hs ht).continuousAt
  have hi : IntervalIntegrable (fun y => (y - a) ^ 2 / 2 * (s ^ 2 / (1 + s * y) ^ 2)) volume a b := ContinuousOn.intervalIntegrable (cont_on hab fun t ht => (cont_sq a t).mul (kernel_cont ha hs ht))
  have key : ∫ y in a..b, ((y - a) ^ 2 / 2 * (s ^ 2 / (1 + s * y) ^ 2) + log (1 + s * y)) = (-((b - a) ^ 2 / 2 * (s / (1 + s * b))) + (b - a) * log (1 + s * b)) - (-((a - a) ^ 2 / 2 * (s / (1 + s * a))) + (a - a) * log (1 + s * a)) := by
    refine intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun y => -((y - a) ^ 2 / 2 * (s / (1 + s * y))) + (y - a) * log (1 + s * y)) (fun y hy => ?_) (hi.add hlc.intervalIntegrable)
    rw [uIcc_of_le hab.le] at hy
    have h1 : HasDerivAt (fun y => (y - a) ^ 2 / 2) (y - a) y := by
      have := (((hasDerivAt_id y).sub_const a).pow 2).div_const 2
      exact this.congr_deriv (by simp only [id]; push_cast; ring)
    refine (((h1.mul (slope_slope ha hs hy.1)).neg).add (((hasDerivAt_id y).sub_const a).mul (log_slope ha hs hy.1))).congr_deriv ?_
    simp only [id]; ring
  rw [intervalIntegral.integral_add hi hlc.intervalIntegrable] at key
  rw [sub_self] at key; linarith

lemma musa_cont : ContinuousOn (musa s) (uIcc a b) := cont_on hab fun t ht => by
  have h : ContinuousAt (fun t => 1 + s * t) t := by fun_prop
  exact continuousAt_const.div h (one_st ha hs ht).ne'

lemma musa_pos : 0 < ∫ t in a..b, musa s t :=
  intervalIntegral.intervalIntegral_pos_of_pos_on (musa_cont ha hab hs).intervalIntegrable (fun _ ht => one_div_pos.2 (one_st ha hs ht.1.le)) hab

/-- Jensen's inequality for this one, strictly. -/
lemma jensen : -((b - a) * log ((∫ t in a..b, musa s t) / (b - a))) < ∫ t in a..b, log (1 + s * t) := by
  have hL : 0 < b - a := sub_pos.2 hab
  have hI := musa_pos ha hab hs
  set c := (∫ t in a..b, musa s t) / (b - a) with hc
  have hc0 : 0 < c := div_pos hI hL
  have hlc : ContinuousOn (fun t => -log (1 + s * t)) (Icc a b) := fun t ht => (log_slope ha hs ht.1).continuousAt.neg.continuousWithinAt
  have hmc : ContinuousOn (fun t => musa s t / c + (log c - 1)) (Icc a b) := by
    have := musa_cont ha hab hs
    rw [uIcc_of_le hab.le] at this
    exact (this.div_const c).add continuousOn_const
  have hle : ∀ t ∈ Icc a b, -log (1 + s * t) ≤ musa s t / c + (log c - 1) ∧ (musa s t ≠ c → -log (1 + s * t) < musa s t / c + (log c - 1)) := fun t ht => by
    have h0 : 0 < musa s t := one_div_pos.2 (one_st ha hs ht.1)
    have e : -log (1 + s * t) = log (musa s t / c) + log c := by rw [← log_mul (div_pos h0 hc0).ne' hc0.ne', div_mul_cancel₀ _ hc0.ne', musa, one_div, log_inv]
    rw [e]
    refine ⟨by linarith [log_le_sub_one_of_pos (div_pos h0 hc0)], fun hne => ?_⟩
    have := log_lt_sub_one_of_pos (div_pos h0 hc0) fun h => hne (by rwa [div_eq_one_iff_eq hc0.ne'] at h)
    linarith
  have hstrict : ∃ t ∈ Icc a b, -log (1 + s * t) < musa s t / c + (log c - 1) := by
    by_cases h : musa s a = c
    · refine ⟨b, ⟨hab.le, le_rfl⟩, (hle b ⟨hab.le, le_rfl⟩).2 fun h' => ?_⟩
      have : musa s b < musa s a := one_div_lt_one_div_of_lt (one_st ha hs le_rfl) (by have := mul_lt_mul_of_pos_left hab hs; linarith)
      rw [h, h'] at this; exact lt_irrefl _ this
    · exact ⟨a, ⟨le_rfl, hab.le⟩, (hle a ⟨le_rfl, hab.le⟩).2 h⟩
  have h1 := intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt hab hlc hmc (fun t ht => (hle t ⟨ht.1.le, ht.2⟩).1) hstrict
  rw [intervalIntegral.integral_neg, intervalIntegral.integral_add ((musa_cont ha hab hs).intervalIntegrable.div_const c) (by simp), intervalIntegral.integral_div, intervalIntegral.integral_const, smul_eq_mul] at h1
  have e : (∫ t in a..b, musa s t) / c = b - a := by rw [hc]; field_simp
  rw [e] at h1; linarith

/-- The heart of Theorem 3: failures that are no less late than times drawn evenly have a mean of `log (1 + s t)` at least theirs. -/
lemma late_enough {n x : ε → ℝ} (hx : ∀ j, x j ∈ Icc a b) (hN : 0 < ∑ j, n j) (h : ∀ y, a < y → y ≤ b → (∑ j, n j * max (y - x j) 0) / (∑ j, n j) ≤ (y - a) ^ 2 / (2 * (b - a))) :
    (∑ j, n j) * ((∫ t in a..b, log (1 + s * t)) / (b - a)) ≤ ∑ j, n j * log (1 + s * x j) := by
  have hL : 0 < b - a := sub_pos.2 hab
  set N := ∑ j, n j with hNdef
  set f' := s / (1 + s * b) with hf'
  have hf'0 : 0 < f' := div_pos hs (one_st ha hs hab.le)
  have hker : ∀ j, IntervalIntegrable (fun y => max (y - x j) 0 * (s ^ 2 / (1 + s * y) ^ 2)) volume a b := fun j => ContinuousOn.intervalIntegrable (cont_on hab fun t ht => (cont_max (x j) t).mul (kernel_cont ha hs ht))
  have h1 : ∑ j, n j * log (1 + s * x j) = N * log (1 + s * b) - f' * ∑ j, n j * (b - x j) - ∫ y in a..b, (∑ j, n j * max (y - x j) 0) * (s ^ 2 / (1 + s * y) ^ 2) := by
    have e : ∫ y in a..b, (∑ j, n j * max (y - x j) 0) * (s ^ 2 / (1 + s * y) ^ 2) = ∑ j, n j * ∫ y in a..b, max (y - x j) 0 * (s ^ 2 / (1 + s * y) ^ 2) := by
      simp only [Finset.sum_mul, mul_assoc]
      rw [intervalIntegral.integral_finsetSum fun j _ => (hker j).const_mul (n j)]
      exact Finset.sum_congr rfl fun j _ => intervalIntegral.integral_const_mul _ _
    rw [e, hNdef, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by rw [log_mix ha hs (hx j)]; ring
  have h2 : ∫ y in a..b, (∑ j, n j * max (y - x j) 0) * (s ^ 2 / (1 + s * y) ^ 2) ≤ N / (b - a) * ∫ y in a..b, (y - a) ^ 2 / 2 * (s ^ 2 / (1 + s * y) ^ 2) := by
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_mono_on hab.le ?_ ?_ fun y hy => ?_
    · refine ContinuousOn.intervalIntegrable (cont_on hab fun t ht => ContinuousAt.mul ?_ (kernel_cont ha hs ht))
      exact (continuous_finsetSum _ fun j _ => by fun_prop).continuousAt
    · exact (ContinuousOn.intervalIntegrable (cont_on hab fun t ht => (cont_sq a t).mul (kernel_cont ha hs ht))).const_mul _
    · have hk : 0 ≤ s ^ 2 / (1 + s * y) ^ 2 := by positivity
      rw [← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ hk
      rcases hy.1.eq_or_lt with h0 | h0
      · subst h0
        have : ∑ j, n j * max (a - x j) 0 = 0 := Finset.sum_eq_zero fun j _ => by rw [max_eq_right (by linarith [(hx j).1]), mul_zero]
        rw [this, sub_self]; simp
      · have := h y h0 hy.2
        rw [div_le_iff₀ hN] at this
        have e : N / (b - a) * ((y - a) ^ 2 / 2) = (y - a) ^ 2 / (2 * (b - a)) * N := by field_simp
        rw [e]; exact this
  have h3 : ∑ j, n j * (b - x j) ≤ N * ((b - a) / 2) := by
    have := h b hab le_rfl
    rw [div_le_iff₀ hN] at this
    have e1 : ∑ j, n j * max (b - x j) 0 = ∑ j, n j * (b - x j) := Finset.sum_congr rfl fun j _ => by rw [max_eq_left (by linarith [(hx j).2])]
    have e2 : (b - a) ^ 2 / (2 * (b - a)) * N = N * ((b - a) / 2) := by field_simp
    rw [e1, e2] at this; exact this
  rw [h1, log_mix_all ha hab hs]
  have h4 := mul_le_mul_of_nonneg_left h3 hf'0.le
  have e : N * (((b - a) * log (1 + s * b) - (b - a) ^ 2 / 2 * f' - ∫ y in a..b, (y - a) ^ 2 / 2 * (s ^ 2 / (1 + s * y) ^ 2)) / (b - a)) =
      N * log (1 + s * b) - f' * (N * ((b - a) / 2)) - N / (b - a) * ∫ y in a..b, (y - a) ^ 2 / 2 * (s ^ 2 / (1 + s * y) ^ 2) := by field_simp
  rw [e]; linarith

end Musa

/-- **Theorem 3** of growth_covariates.rst. A MusaOkumoto, every item watched from `a` to `b`, with failures at the times `x j`. If at every `y` after `a` the mean of `max (y - x j) 0` is at most `(y - a) ^ 2 / (2 (b - a))`, that of a time drawn evenly, there is no best fit, with covariates or without. -/
theorem growth_musa_none [Nonempty κ] {D : AlikeData κ ε p} (ha : 0 ≤ D.a) (hab : D.a < D.b) {x : ε → ℝ} (hseen : ∀ j, D.seen j = .at (x j)) (hx : ∀ j, x j ∈ Icc D.a D.b) (hn : ∀ j, 0 ≤ D.n j) (hN : 0 < ∑ j, D.n j)
    (h : ∀ y, D.a < y → y ≤ D.b → (∑ j, D.n j * max (y - x j) 0) / (∑ j, D.n j) ≤ (y - D.a) ^ 2 / (2 * (D.b - D.a))) :
    (¬ ∃ α s, IsPooledBest (fun s => 0 < s) musa D α s) ∧ ¬ ∃ α s β, IsAlikeBest (fun s => 0 < s) musa D α s β := by
  suffices h0 : ¬ ∃ α s, IsPooledBest (fun s => 0 < s) musa D α s from ⟨h0, growth_alike_none h0⟩
  rintro ⟨α, s, ⟨hs, -⟩, hbest⟩
  have hs : 0 < s := hs
  have hL : 0 < D.b - D.a := sub_pos.2 hab
  have hb0 : 0 < D.b := ha.trans_lt hab
  set N := ∑ j, D.n j with hNdef
  have hposs : ∀ s, 0 < s → Possible (fun s => 0 < s) musa D s := fun s hs => ⟨hs, fun j => by rw [hseen]; exact one_div_pos.2 (one_st ha hs (hx j).1)⟩
  have hmass : ∀ s, 0 < s → ∀ j, log ((D.seen j).mass (musa s)) = -log (1 + s * x j) := fun s _ j => by rw [hseen]; simp only [Seen.mass, musa, one_div, log_inv]
  -- the profile at `s` is below its limit
  have hP : -(∑ j, D.n j * log (1 + s * x j)) - N * log (∫ t in D.a..D.b, musa s t) < -(N * log (D.b - D.a)) := by
    have h1 := late_enough ha hab hs hx hN h
    have h2 := jensen ha hab hs
    rw [log_div (musa_pos ha hab hs).ne' hL.ne'] at h2
    have h3 : N * ((∫ t in D.a..D.b, log (1 + s * t)) / (D.b - D.a)) > N * -(log (∫ t in D.a..D.b, musa s t) - log (D.b - D.a)) :=
      mul_lt_mul_of_pos_left (by rw [lt_div_iff₀ hL]; linarith) hN
    linarith
  -- and near 0 as near to it as one likes
  set gap := -(N * log (D.b - D.a)) - (-(∑ j, D.n j * log (1 + s * x j)) - N * log (∫ t in D.a..D.b, musa s t)) with hgap
  have hgap0 : 0 < gap := by rw [hgap]; linarith
  set s' := gap / (2 * (N * D.b)) with hs'def
  have hs' : 0 < s' := by positivity
  have h4 : ∑ j, D.n j * log (1 + s' * x j) ≤ gap / 2 := by
    have : ∑ j, D.n j * log (1 + s' * x j) ≤ ∑ j, D.n j * (s' * D.b) := Finset.sum_le_sum fun j _ => by
      refine mul_le_mul_of_nonneg_left ?_ (hn j)
      have h5 := log_le_sub_one_of_pos (one_st ha hs' (hx j).1)
      have := mul_le_mul_of_nonneg_left (hx j).2 hs'.le
      linarith
    rw [← Finset.sum_mul] at this
    have e : N * (s' * D.b) = gap / 2 := by rw [hs'def]; field_simp
    rw [← hNdef, e] at this; exact this
  have hG := musa_pos ha hab hs
  have hG' := musa_pos ha hab hs'
  have h5 : log (∫ t in D.a..D.b, musa s' t) ≤ log (D.b - D.a) := by
    refine log_le_log hG' ?_
    have : ∫ t in D.a..D.b, musa s' t ≤ ∫ _ in D.a..D.b, (1 : ℝ) := intervalIntegral.integral_mono_on hab.le (musa_cont ha hab hs').intervalIntegrable (by simp) fun t ht => by
      unfold musa; rw [div_le_one (one_st ha hs' ht.1)]; have := mul_nonneg hs'.le (ha.trans ht.1); linarith
    simpa using this
  have h6 := mul_le_mul_of_nonneg_left h5 hN.le
  -- so the member at `s'` with the same number of events expected is better
  have h7 := hbest (α + log ((∫ t in D.a..D.b, musa s t) / ∫ t in D.a..D.b, musa s' t)) s' (hposs s' hs')
  have e1 : ∀ (c : ℝ) s, 0 < s → ∑ j, D.n j * (c + log ((D.seen j).mass (musa s))) = N * c - ∑ j, D.n j * log (1 + s * x j) := fun c s hs => by
    rw [hNdef, Finset.sum_mul, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun j _ => by rw [hmass s hs]; ring
  unfold pooledLik at h7
  rw [e1 _ s' hs', e1 _ s hs, exp_add, exp_log (div_pos hG hG'), log_div hG.ne' hG'.ne'] at h7
  have e2 : exp α * ((∫ t in D.a..D.b, musa s t) / ∫ t in D.a..D.b, musa s' t) * ∫ t in D.a..D.b, musa s' t = exp α * ∫ t in D.a..D.b, musa s t := by field_simp
  rw [e2] at h7
  linarith

/-! ### One age for each failure -/

/-- What Theorem 3 asks to be at most 0 at `y`, for `N` failures. -/
noncomputable def excess {N : ℕ} (a b : ℝ) (x : Fin N → ℝ) (y : ℝ) : ℝ := (∑ j, max (y - x j) 0) / N - (y - a) ^ 2 / (2 * (b - a))

/-- The next failure after the `i`-th, or the end. -/
noncomputable def nextAge {N : ℕ} (b : ℝ) (x : Fin N → ℝ) (i : Fin N) : ℝ := if h : (i : ℕ) + 1 < N then x ⟨i + 1, h⟩ else b

/-- The age that the code looks at for the `i`-th failure: where a line and a parabola have the same slope, or the nearest between that failure and the next. -/
noncomputable def lookAt {N : ℕ} (a b : ℝ) (x : Fin N → ℝ) (i : Fin N) : ℝ := max (x i) (min (a + (b - a) * (((i : ℕ) + 1 : ℝ) / N)) (nextAge b x i))

/-- What the page says below **Theorem 3** of growth_covariates.rst: with the failures in order, the condition holds at every `y` if it holds at one for each failure. -/
theorem growth_musa_ages {N : ℕ} {a b : ℝ} (hab : a < b) {x : Fin N → ℝ} (hmono : Monotone x) (hx : ∀ j, x j ∈ Icc a b) (h : ∀ i, excess a b x (lookAt a b x i) ≤ 0) : ∀ y, a < y → y ≤ b → excess a b x y ≤ 0 := by
  classical
  intro y hy hyb
  have hL : 0 < b - a := sub_pos.2 hab
  by_cases hex : ∃ i, x i ≤ y
  swap
  · -- before the first
    push Not at hex
    have : ∑ j, max (y - x j) 0 = 0 := Finset.sum_eq_zero fun j _ => max_eq_right (by linarith [hex j])
    unfold excess; rw [this, zero_div, zero_sub, neg_nonpos]; positivity
  -- the last failure up to `y`
  have hne : (Finset.univ.filter fun i => x i ≤ y).Nonempty := by obtain ⟨i, hi⟩ := hex; exact ⟨i, by simp [hi]⟩
  set i := (Finset.univ.filter fun i => x i ≤ y).max' hne with hi
  have hiy : x i ≤ y := (Finset.mem_filter.1 (Finset.max'_mem _ hne)).2
  have hlast : ∀ j, i < j → y < x j := fun j hj => by
    by_contra hn
    exact absurd (Finset.le_max' _ j (by simp [not_lt.1 hn])) (not_le.2 hj)
  have hN : (0 : ℝ) < N := Nat.cast_pos.2 (lt_of_le_of_lt (Nat.zero_le _) i.2)
  have hnext : y ≤ nextAge b x i ∧ x i ≤ nextAge b x i ∧ ∀ j, i < j → nextAge b x i ≤ x j := by
    unfold nextAge
    split_ifs with h1
    · refine ⟨(hlast _ (Fin.lt_def.2 (Nat.lt_succ_self _))).le, hmono (Fin.le_def.2 (Nat.le_succ _)), fun j hj => hmono (Fin.le_def.2 ?_)⟩
      exact Nat.succ_le_of_lt (Fin.lt_def.1 hj)
    · exact ⟨hyb, (hx i).2, fun j hj => absurd (Fin.lt_def.1 hj) (by have := j.2; omega)⟩
  -- between that failure and the next the excess is a line less a parabola
  set m := a + (b - a) * (((i : ℕ) + 1 : ℝ) / N) with hm
  have hform : ∀ w, x i ≤ w → w ≤ nextAge b x i → excess a b x w = ((((i : ℕ) + 1 : ℝ) * a - ∑ j with j ≤ i, x j) / N + (b - a) * (((i : ℕ) + 1 : ℝ) / N) ^ 2 / 2) - (w - m) ^ 2 / (2 * (b - a)) := fun w h1 h2 => by
    have e1 : ∑ j, max (w - x j) 0 = ((i : ℕ) + 1 : ℝ) * w - ∑ j with j ≤ i, x j := by
      have e2 : ∀ j, max (w - x j) 0 = if j ≤ i then w - x j else 0 := fun j => by
        split_ifs with hj
        · exact max_eq_left (by linarith [hmono hj])
        · exact max_eq_right (by linarith [hnext.2.2 j (not_le.1 hj)])
      simp only [e2]
      rw [← Finset.sum_filter, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
      congr 2
      have : (Finset.univ.filter fun j => j ≤ i) = Finset.Iic i := by ext j; simp
      rw [this, Fin.card_Iic]; push_cast; ring
    unfold excess
    rw [e1, hm]; field_simp; ring
  have hlook : x i ≤ lookAt a b x i ∧ lookAt a b x i ≤ nextAge b x i := ⟨le_max_left _ _, max_le hnext.2.1 (min_le_right _ _)⟩
  have h1 := h i
  rw [hform _ hlook.1 hlook.2] at h1
  rw [hform y hiy hnext.1]
  -- the age looked at is the nearest to the top
  have h2 : (lookAt a b x i - m) ^ 2 ≤ (y - m) ^ 2 := by
    rw [sq_le_sq]
    unfold lookAt
    rw [← hm]
    rcases le_total m (x i) with c1 | c1
    · rw [max_eq_left ((min_le_left _ _).trans c1), abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
    · rcases le_total m (nextAge b x i) with c2 | c2
      · rw [min_eq_left c2, max_eq_right c1, sub_self, abs_zero]; exact abs_nonneg _
      · rw [min_eq_right c2, max_eq_right hnext.2.1, abs_of_nonpos (by linarith), abs_of_nonpos (by linarith [hnext.1])]; linarith [hnext.1]
  have h3 := div_le_div_of_nonneg_right h2 (show 0 ≤ 2 * (b - a) by positivity)
  linarith

end Surpyval.GrowthCovariatesAlike

#print axioms Surpyval.GrowthCovariatesAlike.growth_alike_none
#print axioms Surpyval.GrowthCovariatesAlike.growth_musa_none
#print axioms Surpyval.GrowthCovariatesAlike.growth_musa_ages
