import SurpyvalProofs.Between

/-!
# There is no limit to the number of peaks

Theorem 8 of `docs/proofs/counting_peaks.rst` for the Weibull (`many_peaks`): for every `K` there are
data on which its likelihood has at least `K` peaks.

The data are units looked at once, at the age 1. Of `4 N` without a window `N` were found failed. And
for `i = 0, ..., K - 1` there are three that are in the data only because they failed after the age
`exp (-s)` and by `exp s`, with `s = t ^ (2 i)`: one was found failed, two were not. On the page these are
the fractions `p₀ = 1 / 4` and `p = 1 / 3`, and `c = d = 1`, so that `q₀ = 1 / 2`.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The units without a window -/

/-- What one found failed at 1 and three still running add, at the rate `lam`. -/
noncomputable def open4 (lam : ℝ) : ℝ := log (1 - exp (-lam)) - 3 * lam

/-- The rate at which a quarter failed by the age 1. -/
noncomputable def rate₀ : ℝ := log (4 / 3)

lemma rate₀_pos : 0 < rate₀ := log_pos (by norm_num)

lemma exp_rate₀ : exp (-rate₀) = 3 / 4 := by
  rw [rate₀, ← log_inv, exp_log (by norm_num)]; norm_num

lemma one_sub_exp_pos {x : ℝ} (hx : 0 < x) : 0 < 1 - exp (-x) := by
  have : exp (-x) < 1 := by rw [exp_lt_one_iff]; linarith
  linarith

lemma open4_risesFalls : RisesFalls open4 (Ioi 0) rate₀ := by
  have d1 : ∀ r : ℝ, 0 < r → HasDerivAt open4 (rateSlope 1 r - 3) r := by
    intro r hr
    have h1 := hasDeriv_logMass one_pos hr
    simp only [one_mul] at h1
    have h2 : HasDerivAt (fun r : ℝ => 3 * r) 3 r := by simpa using (hasDerivAt_id r).const_mul 3
    exact h1.sub h2
  refine StrictConcaveOn.risesFalls ?_ rate₀_pos ?_
  · refine strictConcaveOn_of_deriv2_neg' (convex_Ioi 0)
      (fun r hr => (d1 r hr).continuousAt.continuousWithinAt) ?_
    intro r hr
    have hr : 0 < r := hr
    have e : deriv open4 =ᶠ[𝓝 r] fun r => rateSlope 1 r - 3 := by
      filter_upwards [Ioi_mem_nhds hr] with x hx using (d1 x hx).deriv
    have h := ((hasDeriv_rateSlope one_pos hr).sub_const 3).deriv
    simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id]
    rw [e.deriv_eq, h]
    have hs : 0 < sinh (1 * r / 2) := sinh_pos_iff.mpr (by positivity)
    have : 0 < (1 / (2 * sinh (1 * r / 2))) ^ 2 := by positivity
    linarith
  · intro x hx
    have hx : 0 < x := hx
    have hy := one_sub_exp_pos hx
    have h1 := log_le_sub_one_of_pos (show 0 < (1 - exp (-x)) / (1 / 4) by positivity)
    have h2 := log_le_sub_one_of_pos (show 0 < exp (-x) / (3 / 4) by positivity)
    rw [log_div hy.ne' (by norm_num)] at h1
    rw [log_div (exp_ne_zero _) (by norm_num), log_exp] at h2
    have h3 : rate₀ = - log (3 / 4) := by rw [rate₀, ← log_inv]; norm_num
    unfold open4
    rw [exp_rate₀, h3, show (1 : ℝ) - 3 / 4 = 1 / 4 by norm_num]
    linarith

lemma open4_le_line {x : ℝ} (hx : 0 < x) : open4 x ≤ -3 * x := by
  have : log (1 - exp (-x)) ≤ 0 :=
    log_nonpos (one_sub_exp_pos hx).le (by linarith [exp_pos (-x)])
  unfold open4; linarith

lemma open4_le_log {x : ℝ} (hx : 0 < x) : open4 x ≤ log x := by
  have : log (1 - exp (-x)) ≤ log x :=
    log_le_log (one_sub_exp_pos hx) (by linarith [add_one_le_exp (-x)])
  unfold open4; linarith

lemma continuousOn_open4 : ContinuousOn open4 (Ioi 0) := by
  intro x hx
  have h : ContinuousAt (fun x : ℝ => 1 - exp (-x)) x := by fun_prop
  exact ((h.log (one_sub_exp_pos hx).ne').sub (by fun_prop)).continuousWithinAt

/-! ## The units in a window -/

/-- What one found failed at 1 and two that were not add, in a window from `exp (-s)` to `exp s`, with
`τ = beta * s`, at the rate `lam`. -/
noncomputable def shut3 (τ lam : ℝ) : ℝ :=
  (log (exp (-(exp (-τ) * lam)) - exp (-lam)) -
    log (exp (-(exp (-τ) * lam)) - exp (-(exp τ * lam)))) +
  2 * (log (exp (-lam) - exp (-(exp τ * lam))) -
    log (exp (-(exp (-τ) * lam)) - exp (-(exp τ * lam))))

lemma shut_left {τ lam : ℝ} (hτ : 0 < τ) (hl : 0 < lam) :
    exp (-lam) < exp (-(exp (-τ) * lam)) := by
  have h : exp (-τ) < 1 := by rw [exp_lt_one_iff]; linarith
  rw [exp_lt_exp]; nlinarith

lemma shut_right {τ lam : ℝ} (hτ : 0 < τ) (hl : 0 < lam) :
    exp (-(exp τ * lam)) < exp (-lam) := by
  have h : 1 < exp τ := by rw [one_lt_exp_iff]; exact hτ
  rw [exp_lt_exp]; nlinarith

lemma shut3_nonpos {τ lam : ℝ} (hτ : 0 < τ) (hl : 0 < lam) : shut3 τ lam ≤ 0 := by
  have h1 := shut_left hτ hl
  have h2 := shut_right hτ hl
  have h3 := log_le_log (sub_pos.mpr h1)
    (show exp (-(exp (-τ) * lam)) - exp (-lam) ≤ exp (-(exp (-τ) * lam)) - exp (-(exp τ * lam))
      by linarith)
  have h4 := log_le_log (sub_pos.mpr h2)
    (show exp (-lam) - exp (-(exp τ * lam)) ≤ exp (-(exp (-τ) * lam)) - exp (-(exp τ * lam))
      by linarith)
  unfold shut3; linarith

lemma continuousAt_shut3 {τ lam : ℝ} (hτ : 0 < τ) (hl : 0 < lam) :
    ContinuousAt (fun q : ℝ × ℝ => shut3 q.1 q.2) (τ, lam) := by
  have h1 := shut_left hτ hl
  have h2 := shut_right hτ hl
  have c1 : ContinuousAt (fun q : ℝ × ℝ => exp (-(exp (-q.1) * q.2)) - exp (-q.2)) (τ, lam) := by
    fun_prop
  have c2 : ContinuousAt
      (fun q : ℝ × ℝ => exp (-(exp (-q.1) * q.2)) - exp (-(exp q.1 * q.2))) (τ, lam) := by
    fun_prop
  have c3 : ContinuousAt (fun q : ℝ × ℝ => exp (-q.2) - exp (-(exp q.1 * q.2))) (τ, lam) := by
    fun_prop
  have l1 := c1.log (sub_pos.mpr h1).ne'
  have l2 := c2.log (sub_pos.mpr (h2.trans h1)).ne'
  have l3 := c3.log (sub_pos.mpr h2).ne'
  exact (l1.sub l2).add (continuousAt_const.mul (l3.sub l2))

/-- The chance to have failed by 1, given the window, at the rate `rate₀`. -/
noncomputable def share (τ : ℝ) : ℝ :=
  (exp (-(exp (-τ) * rate₀)) - exp (-rate₀)) /
    (exp (-(exp (-τ) * rate₀)) - exp (-(exp τ * rate₀)))

lemma share_mem {τ : ℝ} (hτ : 0 < τ) : 0 < share τ ∧ 0 < 1 - share τ := by
  have h1 := shut_left hτ rate₀_pos
  have h2 := shut_right hτ rate₀_pos
  refine ⟨div_pos (by linarith) (by linarith), ?_⟩
  rw [sub_pos, share, div_lt_one (by linarith)]; linarith

lemma shut3_eq {τ : ℝ} (hτ : 0 < τ) :
    shut3 τ rate₀ = log (share τ) + 2 * log (1 - share τ) := by
  have h1 := shut_left hτ rate₀_pos
  have h2 := shut_right hτ rate₀_pos
  have h3 : exp (-(exp (-τ) * rate₀)) - exp (-(exp τ * rate₀)) ≠ 0 := by linarith
  have e : 1 - share τ = (exp (-rate₀) - exp (-(exp τ * rate₀))) /
      (exp (-(exp (-τ) * rate₀)) - exp (-(exp τ * rate₀))) := by
    rw [share, eq_div_iff h3, sub_mul, div_mul_cancel₀ _ h3]; ring
  rw [e, share, log_div (by linarith) h3, log_div (by linarith) h3, shut3]

lemma continuousOn_share : ContinuousOn share (Ioi 0) := by
  intro τ hτ
  have h1 := shut_left hτ rate₀_pos
  have h2 := shut_right hτ rate₀_pos
  have h3 : exp (-(exp (-τ) * rate₀)) - exp (-(exp τ * rate₀)) ≠ 0 := by linarith
  have c1 : ContinuousAt (fun τ : ℝ => exp (-(exp (-τ) * rate₀)) - exp (-rate₀)) τ := by fun_prop
  have c2 : ContinuousAt (fun τ : ℝ => exp (-(exp (-τ) * rate₀)) - exp (-(exp τ * rate₀))) τ := by
    fun_prop
  exact (c1.div c2 h3).continuousWithinAt

/-- In a wide window the chance is that without one. -/
lemma share_atTop : Tendsto share atTop (𝓝 (1 / 4)) := by
  have h1 : Tendsto (fun τ : ℝ => exp (-(exp (-τ) * rate₀))) atTop (𝓝 1) := by
    have : Tendsto (fun τ : ℝ => -(exp (-τ) * rate₀)) atTop (𝓝 (-(0 * rate₀))) :=
      ((tendsto_exp_neg_atTop_nhds_zero).mul_const rate₀).neg
    simpa [Function.comp_def] using (continuous_exp.tendsto _).comp this
  have h2 : Tendsto (fun τ : ℝ => exp (-(exp τ * rate₀))) atTop (𝓝 0) :=
    tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_exp_atTop.atTop_mul_const rate₀_pos)
  have h := (h1.sub_const (exp (-rate₀))).div (h1.sub h2) (by norm_num)
  rw [exp_rate₀] at h
  norm_num at h
  exact h.congr fun τ => by simp [share, exp_rate₀]

/-- In a narrow window it is a half. -/
lemma share_zero : Tendsto share (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have hr := rate₀_pos
  have h1 : HasDerivAt (fun τ : ℝ => exp (-(exp (-τ) * rate₀))) (rate₀ * exp (-rate₀)) 0 := by
    have h := ((((hasDerivAt_id (0:ℝ)).neg.exp).mul_const rate₀).neg).exp
    refine (h.congr_deriv ?_)
    simp; ring
  have h2 : HasDerivAt (fun τ : ℝ => exp (-(exp τ * rate₀))) (-(rate₀ * exp (-rate₀))) 0 := by
    have h := (((hasDerivAt_id (0:ℝ)).exp.mul_const rate₀).neg).exp
    refine (h.congr_deriv ?_)
    simp; ring
  have t1 := (hasDerivAt_iff_tendsto_slope.mp h1).mono_left
    (nhdsWithin_mono (0:ℝ) (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => ne_of_gt hx))
  have t2 := (hasDerivAt_iff_tendsto_slope.mp h2).mono_left
    (nhdsWithin_mono (0:ℝ) (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => ne_of_gt hx))
  have hne : rate₀ * exp (-rate₀) - -(rate₀ * exp (-rate₀)) ≠ 0 := by
    have : 0 < rate₀ * exp (-rate₀) := by positivity
    linarith
  have h := t1.div (t1.sub t2) hne
  have e : rate₀ * exp (-rate₀) / (rate₀ * exp (-rate₀) - -(rate₀ * exp (-rate₀))) = 1 / 2 := by
    have : 0 < rate₀ * exp (-rate₀) := by positivity
    field_simp; ring
  rw [e] at h
  refine h.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with τ hτ
  have hτ : 0 < τ := hτ
  have h3 := shut_left hτ rate₀_pos
  have h4 := shut_right hτ rate₀_pos
  have h5 : exp (-(exp (-τ) * rate₀)) - exp (-(exp τ * rate₀)) ≠ 0 := by linarith
  simp only [Pi.div_apply, slope_def_field, neg_zero, exp_zero, one_mul, sub_zero,
    share]
  rw [← sub_div, div_div_div_cancel_right₀ hτ.ne']
  congr 1; ring

/-- Somewhere between it is a third. -/
lemma exists_third : ∃ τ, 0 < τ ∧ share τ = 1 / 3 := by
  obtain ⟨x, hx, hx0⟩ := ((share_zero.eventually_const_lt
    (show (1 / 3 : ℝ) < 1 / 2 by norm_num)).and self_mem_nhdsWithin).exists
  obtain ⟨y, hy, hy0⟩ := ((share_atTop.eventually_lt_const
    (show (1 / 4 : ℝ) < 1 / 3 by norm_num)).and (eventually_gt_atTop 0)).exists
  obtain ⟨τ, hτ, h⟩ := isPreconnected_Ioi.intermediate_value hy0 hx0 continuousOn_share
    ⟨hy.le, hx.le⟩
  exact ⟨τ, hτ, h⟩

noncomputable def low : ℝ := log (1 / 2) + 2 * log (1 - 1 / 2)
noncomputable def far : ℝ := log (1 / 4) + 2 * log (1 - 1 / 4)
noncomputable def top3 : ℝ := log (1 / 3) + 2 * log (1 - 1 / 3)

lemma tendsto_shut3 {f : Filter ℝ} {p : ℝ} (hf : ∀ᶠ τ in f, 0 < τ) (h : Tendsto share f (𝓝 p))
    (h0 : p ≠ 0) (h1 : 1 - p ≠ 0) :
    Tendsto (fun τ => shut3 τ rate₀) f (𝓝 (log p + 2 * log (1 - p))) := by
  refine ((h.log h0).add ((((tendsto_const_nhds (x := (1:ℝ))).sub h).log h1).const_mul 2)).congr' ?_
  filter_upwards [hf] with τ hτ using (shut3_eq hτ).symm

lemma shut3_zero : Tendsto (fun τ => shut3 τ rate₀) (𝓝[>] 0) (𝓝 low) :=
  tendsto_shut3 self_mem_nhdsWithin share_zero (by norm_num) (by norm_num)

lemma shut3_atTop : Tendsto (fun τ => shut3 τ rate₀) atTop (𝓝 far) :=
  tendsto_shut3 (eventually_gt_atTop 0) share_atTop (by norm_num) (by norm_num)

lemma low_lt : low < top3 := by
  have h : ∀ x y : ℝ, 0 < x → 0 < y → log x + 2 * log y = log (x * y ^ 2) := by
    intro x y hx hy
    rw [log_mul hx.ne' (by positivity), log_pow]; norm_num
  rw [low, top3, h _ _ (by norm_num) (by norm_num), h _ _ (by norm_num) (by norm_num)]
  exact log_lt_log (by norm_num) (by norm_num)

lemma far_lt : far < top3 := by
  have h : ∀ x y : ℝ, 0 < x → 0 < y → log x + 2 * log y = log (x * y ^ 2) := by
    intro x y hx hy
    rw [log_mul hx.ne' (by positivity), log_pow]; norm_num
  rw [far, top3, h _ _ (by norm_num) (by norm_num), h _ _ (by norm_num) (by norm_num)]
  exact log_lt_log (by norm_num) (by norm_num)

attribute [irreducible] low far top3

/-! ## The scales, far apart -/

lemma tendsto_zpow_pos {n : ℤ} (hn : 0 < n) :
    Tendsto (fun t : ℝ => t ^ n) (𝓝[>] 0) (𝓝[>] 0) := by
  obtain ⟨k, rfl⟩ := Int.eq_ofNat_of_zero_le hn.le
  have hk : k ≠ 0 := by rintro rfl; simp at hn
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · have h : Tendsto (fun t : ℝ => t ^ k) (𝓝 0) (𝓝 (0 ^ k)) := (continuous_pow k).tendsto 0
    rw [zero_pow hk] at h
    simpa using h.mono_left nhdsWithin_le_nhds
  · filter_upwards [self_mem_nhdsWithin] with t ht using mem_Ioi.mpr (zpow_pos (mem_Ioi.mp ht) _)

lemma tendsto_zpow_neg {n : ℤ} (hn : n < 0) :
    Tendsto (fun t : ℝ => t ^ n) (𝓝[>] 0) atTop := by
  have h := tendsto_inv_nhdsGT_zero.comp (tendsto_zpow_pos (n := -n) (by omega))
  refine h.congr fun t => ?_
  simp

/-- The sum over the `K` windows, on the line `lam = rate₀`. -/
noncomputable def onLine (K : ℕ) (t b : ℝ) : ℝ :=
  ∑ i ∈ Finset.range K, shut3 (b * t ^ (2 * i)) rate₀

/-- For a small `t` the sum at the shape `τ / t ^ (2 j)` is above that at `t / t ^ (2 j)` and that at
`1 / t ^ (2 j + 1)`. -/
lemma onLine_lt (K : ℕ) {τ : ℝ} (hτ : 0 < τ) (hs : share τ = 1 / 3) {j : ℕ} (hj : j < K) :
    ∀ᶠ t : ℝ in 𝓝[>] 0,
      onLine K t (t ^ (1 - 2 * (j:ℤ))) < onLine K t (τ * t ^ (-2 * (j:ℤ))) ∧
      onLine K t (t ^ (-1 - 2 * (j:ℤ))) < onLine K t (τ * t ^ (-2 * (j:ℤ))) := by
  have e : ∀ (n : ℤ) (i : ℕ) (t : ℝ), 0 < t → t ^ n * t ^ (2 * i) = t ^ (n + 2 * (i:ℤ)) := by
    intro n i t ht
    rw [zpow_add₀ ht.ne']; congr 1
  have small : ∀ (n : ℤ) (i : ℕ), 0 < n + 2 * (i:ℤ) →
      Tendsto (fun t : ℝ => shut3 (t ^ n * t ^ (2 * i)) rate₀) (𝓝[>] 0) (𝓝 low) := by
    intro n i h
    refine (shut3_zero.comp (tendsto_zpow_pos h)).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    simp only [Function.comp]; rw [e n i t ht]
  have large : ∀ (n : ℤ) (i : ℕ), n + 2 * (i:ℤ) < 0 →
      Tendsto (fun t : ℝ => shut3 (t ^ n * t ^ (2 * i)) rate₀) (𝓝[>] 0) (𝓝 far) := by
    intro n i h
    refine (shut3_atTop.comp (tendsto_zpow_neg h)).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    simp only [Function.comp]; rw [e n i t ht]
  -- the limits of the terms at the three shapes
  let L₀ : ℕ → ℝ := fun i => if i < j then far else low
  let L₁ : ℕ → ℝ := fun i => if i ≤ j then far else low
  let M : ℕ → ℝ := fun i => if i < j then far else if i = j then top3 else low
  have t₀ : Tendsto (fun t : ℝ => onLine K t (t ^ (1 - 2 * (j:ℤ)))) (𝓝[>] 0)
      (𝓝 (∑ i ∈ Finset.range K, L₀ i)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    by_cases h : i < j
    · simpa only [L₀, ite_eq_left h] using large _ i (by omega)
    · simpa only [L₀, ite_eq_right h] using small _ i (by omega)
  have t₁ : Tendsto (fun t : ℝ => onLine K t (t ^ (-1 - 2 * (j:ℤ)))) (𝓝[>] 0)
      (𝓝 (∑ i ∈ Finset.range K, L₁ i)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    by_cases h : i ≤ j
    · simpa only [L₁, ite_eq_left h] using large _ i (by omega)
    · simpa only [L₁, ite_eq_right h] using small _ i (by omega)
  have tM : Tendsto (fun t : ℝ => onLine K t (τ * t ^ (-2 * (j:ℤ)))) (𝓝[>] 0)
      (𝓝 (∑ i ∈ Finset.range K, M i)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    rcases lt_trichotomy i j with h | h | h
    · have h1 : Tendsto (fun t : ℝ => τ * t ^ (-2 * (j:ℤ) + 2 * (i:ℤ))) (𝓝[>] 0) atTop :=
        (tendsto_zpow_neg (by omega)).const_mul_atTop hτ
      simp only [M, ite_eq_left h]
      refine (shut3_atTop.comp h1).congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      simp only [Function.comp]; rw [mul_assoc, e _ i t ht]
    · subst h
      have hv : shut3 τ rate₀ = top3 := by rw [shut3_eq hτ, hs, top3]
      simp only [M, lt_irrefl, ite_true, ite_false]
      refine (tendsto_const_nhds (x := top3)).congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      rw [mul_assoc, e _ i t ht, show -2 * (i:ℤ) + 2 * (i:ℤ) = 0 by ring, zpow_zero, mul_one, hv]
    · have h1 : Tendsto (fun t : ℝ => τ * t ^ (-2 * (j:ℤ) + 2 * (i:ℤ))) (𝓝[>] 0) (𝓝[>] 0) := by
        have h2 := tendsto_nhdsWithin_iff.mp
          (tendsto_zpow_pos (n := -2 * (j:ℤ) + 2 * (i:ℤ)) (by omega))
        refine tendsto_nhdsWithin_iff.mpr ⟨by simpa using h2.1.const_mul τ, ?_⟩
        filter_upwards [h2.2] with t ht using mul_pos hτ ht
      simp only [M, ite_eq_right (not_lt.mpr h.le), ite_eq_right h.ne']
      refine (shut3_zero.comp h1).congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      simp only [Function.comp]; rw [mul_assoc, e _ i t ht]
  have s₀ : ∑ i ∈ Finset.range K, L₀ i < ∑ i ∈ Finset.range K, M i := by
    refine Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_range.mpr hj, ?_⟩
    · simp only [L₀, M]; split_ifs <;> first | exact le_rfl | exact low_lt.le
    · simp only [L₀, M, lt_irrefl, ite_true, ite_false]; exact low_lt
  have s₁ : ∑ i ∈ Finset.range K, L₁ i < ∑ i ∈ Finset.range K, M i := by
    refine Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_range.mpr hj, ?_⟩
    · simp only [L₁, M]; split_ifs <;> first | exact le_rfl | exact far_lt.le | omega
    · simp only [L₁, M, lt_irrefl, le_refl, ite_true, ite_false]; exact far_lt
  exact (t₀.eventually_lt tM s₀).and (t₁.eventually_lt tM s₁)

/-! ## Many units without a window -/

/-- With a large weight on `k`, which is highest at `x₀`, all of `N k + F` is below `N k(x₀) + v`, if
`F ≤ 0` and `F(x₀) < v`. -/
lemma large_weight {k F : ℝ → ℝ} {x₀ v : ℝ} (hk : RisesFalls k (Ioi 0) x₀)
    (hF : ∀ x, 0 < x → F x ≤ 0) (hc : ContinuousAt F x₀) (hv : F x₀ < v) :
    ∀ᶠ N : ℕ in atTop, ∀ x, 0 < x → N * k x + F x < N * k x₀ + v := by
  obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff.mp (hc.eventually_lt_const hv)
  have hx₀ : 0 < x₀ := hk.1
  obtain ⟨δ, hδ, hδ2⟩ := exists_between (lt_min hε hx₀)
  have hδε := lt_of_lt_of_le hδ2 (min_le_left _ _)
  have hδx := lt_of_lt_of_le hδ2 (min_le_right _ _)
  set m := max (k (x₀ - δ)) (k (x₀ + δ)) with hm
  have hmk : m < k x₀ :=
    max_lt (hk.lt (by simp only [mem_Ioi]; linarith) (by linarith))
      (hk.lt (by simp only [mem_Ioi]; linarith) (by linarith))
  have hN : ∀ᶠ N : ℕ in atTop, -v < N * (k x₀ - m) :=
    (tendsto_natCast_atTop_atTop.atTop_mul_const (sub_pos.mpr hmk)).eventually_gt_atTop _
  filter_upwards [hN] with N hN x hx
  have hN0 : (0:ℝ) ≤ N := Nat.cast_nonneg N
  by_cases hxd : |x - x₀| < δ
  · have h1 : F x < v := hball (by rw [Real.dist_eq]; linarith)
    have h2 := mul_le_mul_of_nonneg_left (hk.le (a' := x) hx) hN0
    linarith
  · have h1 : k x ≤ m := by
      rcases le_abs.mp (not_lt.mp hxd) with h | h
      · refine le_trans ?_ (le_max_right _ _)
        exact hk.2.2.antitoneOn ⟨by simp only [mem_Ioi]; linarith, by simp only [mem_Ici]; linarith⟩
          ⟨hx, by simp only [mem_Ici]; linarith⟩ (by linarith)
      · refine le_trans ?_ (le_max_left _ _)
        exact hk.2.1.monotoneOn ⟨hx, by simp only [mem_Iic]; linarith⟩
          ⟨by simp only [mem_Ioi]; linarith, by simp only [mem_Iic]; linarith⟩ (by linarith)
    have h2 := mul_le_mul_of_nonneg_left h1 hN0
    have h3 := hF x hx
    linarith

/-- A continuous function below `log x` and `-3 x`, times a number above 0, has a highest value. -/
lemma exists_best {f : ℝ → ℝ} {N : ℝ} (hN : 0 < N) (hc : ContinuousOn f (Ioi 0))
    (h : ∀ x, 0 < x → f x ≤ N * open4 x) : ∃ m, 0 < m ∧ ∀ x, 0 < x → f x ≤ f m := by
  have h1 : ∀ᶠ x : ℝ in 𝓝[>] 0, log x < f 1 / N :=
    tendsto_log_nhdsGT_zero.eventually_lt_atBot _
  obtain ⟨a, ha0, ha⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp h1
  have ha0 : 0 < a := ha0
  set b := max 1 (-(f 1 / N)) with hb
  have hlow : ∀ x, 0 < x → x < a → f x < f 1 := by
    intro x hx hxa
    have h2 : log x < f 1 / N := ha ⟨hx, hxa⟩
    have h3 := mul_le_mul_of_nonneg_left (open4_le_log hx) hN.le
    have h4 := mul_lt_mul_of_pos_left h2 hN
    rw [mul_div_cancel₀ _ hN.ne'] at h4
    linarith [h x hx]
  have hhigh : ∀ x, 0 < x → b < x → f x < f 1 := by
    intro x hx hxb
    have h2 : -(f 1 / N) < x := lt_of_le_of_lt (le_max_right _ _) hxb
    have h3 := mul_le_mul_of_nonneg_left (open4_le_line hx) hN.le
    have h4 := mul_lt_mul_of_pos_left (show -3 * x < f 1 / N by linarith) hN
    rw [mul_div_cancel₀ _ hN.ne'] at h4
    linarith [h x hx]
  have ha1 : a ≤ 1 := by
    by_contra hcon
    exact lt_irrefl _ (hlow 1 one_pos (not_le.mp hcon))
  obtain ⟨m, hm, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨1, ha1, le_max_left _ _⟩
    (hc.mono (fun x (hx : x ∈ Icc a b) => lt_of_lt_of_le ha0 hx.1))
  have h1m : f 1 ≤ f m := hmax ⟨ha1, le_max_left _ _⟩
  refine ⟨m, lt_of_lt_of_le ha0 hm.1, fun x hx => ?_⟩
  by_cases hxa : x < a
  · exact (hlow x hx hxa).le.trans h1m
  by_cases hxb : b < x
  · exact (hhigh x hx hxb).le.trans h1m
  exact hmax ⟨not_lt.mp hxa, not_lt.mp hxb⟩

/-! ## The data -/

/-- The two rows of a window from `exp (-s)` to `exp s`. -/
noncomputable def shutRows (s : ℝ) : List Row :=
  [⟨.failedBy 1, exp (-s), (exp s : ℝ), 1⟩, ⟨.running 1, exp (-s), (exp s : ℝ), 2⟩]

/-- The data: `N` found failed and `3 N` running at the age 1, and the rows of `K` windows. -/
noncomputable def data (N K : ℕ) (t : ℝ) : List Row :=
  [⟨.failedBy 1, 0, ⊤, (N : ℝ)⟩, ⟨.running 1, 0, ⊤, ((3 * N : ℕ) : ℝ)⟩] ++
    (List.range K).flatMap fun i => shutRows (t ^ (2 * i))

lemma mem_data {N K : ℕ} {t : ℝ} {row : Row} (h : row ∈ data N K t) :
    row = ⟨.failedBy 1, 0, ⊤, (N : ℝ)⟩ ∨ row = ⟨.running 1, 0, ⊤, ((3 * N : ℕ) : ℝ)⟩ ∨
      ∃ i : ℕ, row = ⟨.failedBy 1, exp (-(t ^ (2 * i))), (exp (t ^ (2 * i)) : ℝ), 1⟩ ∨
        row = ⟨.running 1, exp (-(t ^ (2 * i))), (exp (t ^ (2 * i)) : ℝ), 2⟩ := by
  simp only [data, shutRows, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
    List.mem_flatMap] at h
  rcases h with (h | h) | ⟨i, -, h⟩
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr ⟨i, h⟩)

lemma data_legal {N K : ℕ} {t : ℝ} (hN : 0 < N) (ht : 0 < t) : ∀ row ∈ data N K t, row.Legal := by
  intro row h
  have hN' : (0:ℝ) < N := Nat.cast_pos.mpr hN
  rcases mem_data h with rfl | rfl | ⟨i, rfl | rfl⟩
  · exact ⟨hN', le_rfl, one_pos, le_top⟩
  · exact ⟨by push_cast; positivity, le_rfl, zero_le_one, WithTop.coe_lt_top _⟩
  all_goals
    have hs : 0 < t ^ (2 * i) := by positivity
    have h1 : exp (-(t ^ (2 * i))) < 1 := by rw [exp_lt_one_iff]; linarith
    have h2 : 1 < exp (t ^ (2 * i)) := by rw [one_lt_exp_iff]; exact hs
  · exact ⟨one_pos, (exp_pos _).le, h1, WithTop.coe_le_coe.mpr h2.le⟩
  · exact ⟨two_pos, (exp_pos _).le, h1.le, WithTop.coe_lt_coe.mpr h2⟩

lemma data_whole {N K : ℕ} {t : ℝ} : ∀ row ∈ data N K t, ∃ n : ℕ, row.n = n := by
  intro row h
  rcases mem_data h with rfl | rfl | ⟨i, rfl | rfl⟩
  exacts [⟨N, rfl⟩, ⟨3 * N, rfl⟩, ⟨1, by norm_num⟩, ⟨2, by norm_num⟩]

lemma surv_one {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) : surv (scaleAt b lam) b 1 = exp (-lam) := by
  rw [surv_scaleAt hb hl zero_le_one, one_rpow, one_mul]

lemma surv_exp {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) (s : ℝ) :
    surv (scaleAt b lam) b (exp s) = exp (-(exp (b * s) * lam)) := by
  rw [surv_scaleAt hb hl (exp_pos _).le, ← exp_mul, mul_comm s b]

lemma logLik_shutRows {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) (s : ℝ) :
    logLik (shutRows s) (scaleAt b lam) b = shut3 (b * s) lam := by
  simp only [logLik, shutRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Row.logLik, Row.seenChance, Row.windowChance, between, surv_one hb hl, surv_exp hb hl, shut3,
    mul_neg]
  ring

lemma logLik_append (r₁ r₂ : List Row) (a b : ℝ) :
    logLik (r₁ ++ r₂) a b = logLik r₁ a b + logLik r₂ a b := by
  simp [logLik]

lemma logLik_windows {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) (s : ℕ → ℝ) (K : ℕ) :
    logLik ((List.range K).flatMap fun i => shutRows (s i)) (scaleAt b lam) b =
      ∑ i ∈ Finset.range K, shut3 (b * s i) lam := by
  induction K with
  | zero => simp [logLik]
  | succ K ih =>
    rw [List.range_succ, List.flatMap_append, logLik_append, ih, Finset.sum_range_succ]
    simp [logLik_shutRows hb hl]

/-- The log-likelihood of the data in the shape and the rate. -/
lemma rateLik_data {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) (N K : ℕ) (t : ℝ) :
    rateLik (data N K t) b lam =
      N * open4 lam + ∑ i ∈ Finset.range K, shut3 (b * t ^ (2 * i)) lam := by
  rw [rateLik, data, logLik_append, logLik_windows hb hl (fun i => t ^ (2 * i))]
  congr 1
  simp only [logLik, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.logLik,
    Row.seenChance, Row.windowChance, between, surv_one hb hl, surv_zero hb, log_one, log_exp,
    open4]
  push_cast; ring

/-! ## The theorem -/

/-- **Theorem 8, for the Weibull.** For every `K` there are data, legal rows with whole counts, of units
found failed and units still running, on which the likelihood of a Weibull has at least `K` peaks: `K`
different points, each with a neighbourhood in which every other point is lower. -/
theorem many_peaks (K : ℕ) : ∃ rows : List Row,
    (∀ row ∈ rows, row.Legal) ∧ (∀ row ∈ rows, ∃ n : ℕ, row.n = n) ∧
    (∀ row ∈ rows, ∃ x, row.seen = .failedBy x ∨ row.seen = .running x) ∧
    ∃ P : Finset (ℝ × ℝ), P.card = K ∧ ∀ p ∈ P, IsPeak rows p.1 p.2 := by
  obtain ⟨τ, hτ, hs⟩ := exists_third
  -- the scales
  have hev : ∀ᶠ t : ℝ in 𝓝[>] 0, ∀ j ∈ Finset.range K,
      onLine K t (t ^ (1 - 2 * (j:ℤ))) < onLine K t (τ * t ^ (-2 * (j:ℤ))) ∧
      onLine K t (t ^ (-1 - 2 * (j:ℤ))) < onLine K t (τ * t ^ (-2 * (j:ℤ))) :=
    (Finset.eventually_all _).mpr fun j hj => onLine_lt K hτ hs (Finset.mem_range.mp hj)
  have hsmall : ∀ᶠ t : ℝ in 𝓝[>] 0, t < τ ∧ t < 1 / τ ∧ t < 1 :=
    ((eventually_lt_nhds hτ).and ((eventually_lt_nhds (by positivity)).and
      (eventually_lt_nhds one_pos))).filter_mono nhdsWithin_le_nhds
  obtain ⟨t, ⟨hline, htτ, htτ', ht1⟩, ht⟩ := ((hev.and hsmall).and self_mem_nhdsWithin).exists
  have ht : 0 < t := ht
  -- the number of units without a window
  have hsum : ∀ b : ℝ, 0 < b → (∀ lam, 0 < lam →
      ∑ i ∈ Finset.range K, shut3 (b * t ^ (2 * i)) lam ≤ 0) ∧ ∀ lam, 0 < lam →
      ContinuousAt (fun lam => ∑ i ∈ Finset.range K, shut3 (b * t ^ (2 * i)) lam) lam := by
    refine fun b hb => ⟨fun lam hl => Finset.sum_nonpos fun i _ =>
      shut3_nonpos (by positivity) hl, fun lam hl => tendsto_finsetSum _ fun i _ => ?_⟩
    exact ContinuousAt.comp (f := fun lam : ℝ => (b * t ^ (2 * i), lam))
      (continuousAt_shut3 (by positivity) hl) (by fun_prop)
  have hN : ∀ᶠ N : ℕ in atTop, 0 < N ∧ ∀ j ∈ Finset.range K, ∀ b ∈ ({t ^ (1 - 2 * (j:ℤ)),
      t ^ (-1 - 2 * (j:ℤ))} : Finset ℝ), ∀ lam, 0 < lam →
      N * open4 lam + ∑ i ∈ Finset.range K, shut3 (b * t ^ (2 * i)) lam <
        N * open4 rate₀ + onLine K t (τ * t ^ (-2 * (j:ℤ))) := by
    refine (eventually_gt_atTop 0).and ((Finset.eventually_all _).mpr fun j hj =>
      (Finset.eventually_all _).mpr fun b hb => ?_)
    have hb' : 0 < b ∧ onLine K t b < onLine K t (τ * t ^ (-2 * (j:ℤ))) := by
      simp only [Finset.mem_insert, Finset.mem_singleton] at hb
      rcases hb with rfl | rfl
      · exact ⟨by positivity, (hline j hj).1⟩
      · exact ⟨by positivity, (hline j hj).2⟩
    exact large_weight open4_risesFalls (hsum b hb'.1).1 ((hsum b hb'.1).2 _ rate₀_pos) hb'.2
  obtain ⟨N, hN0, hN⟩ := hN.exists
  have hlegal := data_legal (K := K) hN0 ht
  have hcurved : ∃ row ∈ data N K t, row.Curved :=
    ⟨⟨.failedBy 1, 0, ⊤, (N : ℝ)⟩, by simp [data], WithTop.coe_lt_top _⟩
  -- every shape has a best scale
  have best : ∀ b, 0 < b → ∃ alpha, 0 < alpha ∧ ∀ a, 0 < a →
      logLik (data N K t) a b ≤ logLik (data N K t) alpha b := by
    intro b hb
    have hN' : (0:ℝ) < N := Nat.cast_pos.mpr hN0
    obtain ⟨m, hm, hmax⟩ := exists_best (f := rateLik (data N K t) b) hN' (by
      refine ContinuousOn.congr (f := fun lam => N * open4 lam +
        ∑ i ∈ Finset.range K, shut3 (b * t ^ (2 * i)) lam) ?_ fun lam hl => rateLik_data hb hl N K t
      exact (continuousOn_const.mul continuousOn_open4).add fun lam hl =>
        ((hsum b hb).2 lam hl).continuousWithinAt) (by
      intro lam hl
      rw [rateLik_data hb hl]; linarith [(hsum b hb).1 lam hl])
    refine ⟨scaleAt b m, scaleAt_pos hm, fun a ha => ?_⟩
    have h := hmax (a ^ (-b)) (rpow_pos_of_pos ha _)
    simpa only [rateLik, scaleAt_rate ha hb] using h
  -- a peak in each strip
  have hpeak : ∀ j : Fin K, ∃ p : ℝ × ℝ, IsPeak (data N K t) p.1 p.2 ∧
      t ^ (1 - 2 * ((j:ℕ):ℤ)) < p.2 ∧ p.2 < t ^ (-1 - 2 * ((j:ℕ):ℤ)) := by
    intro j
    have hj : (j:ℕ) ∈ Finset.range K := Finset.mem_range.mpr j.2
    have hz : 0 < t ^ (-2 * ((j:ℕ):ℤ)) := by positivity
    have hb : 0 < τ * t ^ (-2 * ((j:ℕ):ℤ)) := by positivity
    have e₀ : t ^ (1 - 2 * ((j:ℕ):ℤ)) = t * t ^ (-2 * ((j:ℕ):ℤ)) := by
      rw [show 1 - 2 * ((j:ℕ):ℤ) = 1 + -2 * ((j:ℕ):ℤ) by ring, zpow_add₀ ht.ne', zpow_one]
    have e₁ : t ^ (-1 - 2 * ((j:ℕ):ℤ)) = t⁻¹ * t ^ (-2 * ((j:ℕ):ℤ)) := by
      rw [show -1 - 2 * ((j:ℕ):ℤ) = -1 + -2 * ((j:ℕ):ℤ) by ring, zpow_add₀ ht.ne', zpow_neg_one]
    have hτt : τ < t⁻¹ := by
      rw [lt_inv_comm₀ hτ ht]; simpa using htτ'
    have hval : logLik (data N K t) (scaleAt (τ * t ^ (-2 * ((j:ℕ):ℤ))) rate₀)
        (τ * t ^ (-2 * ((j:ℕ):ℤ))) = N * open4 rate₀ + onLine K t (τ * t ^ (-2 * ((j:ℕ):ℤ))) :=
      rateLik_data hb rate₀_pos N K t
    have line : ∀ b ∈ ({t ^ (1 - 2 * ((j:ℕ):ℤ)), t ^ (-1 - 2 * ((j:ℕ):ℤ))} : Finset ℝ), 0 < b →
        ∀ a, 0 < a → logLik (data N K t) a b <
          logLik (data N K t) (scaleAt (τ * t ^ (-2 * ((j:ℕ):ℤ))) rate₀)
            (τ * t ^ (-2 * ((j:ℕ):ℤ))) := by
      intro b hbm hb a ha
      have h := hN j hj b hbm (a ^ (-b)) (rpow_pos_of_pos ha _)
      rw [← rateLik_data hb (rpow_pos_of_pos ha _), rateLik, scaleAt_rate ha hb] at h
      rw [hval]; exact h
    obtain ⟨a, b, hp, h₀, h₁⟩ := exists_peak_between hlegal hcurved best
      (e₀ := t ^ (1 - 2 * ((j:ℕ):ℤ))) (e₁ := t ^ (-1 - 2 * ((j:ℕ):ℤ)))
      (beta := τ * t ^ (-2 * ((j:ℕ):ℤ))) (by positivity)
      (by rw [e₀]; gcongr) (by rw [e₁]; gcongr) (scaleAt_pos rate₀_pos)
      (line _ (by simp) (by positivity)) (line _ (by simp) (by positivity))
    exact ⟨(a, b), hp, h₀, h₁⟩
  choose p hp h₀ h₁ using hpeak
  -- they are different
  have mono : StrictMono fun j => (p j).2 := by
    intro i j hij
    have hle : t ^ (-1 - 2 * ((i:ℕ):ℤ)) ≤ t ^ (1 - 2 * ((j:ℕ):ℤ)) :=
      zpow_le_zpow_right_of_le_one₀ ht ht1.le (by have : (i:ℕ) < j := hij; omega)
    exact (h₁ i).trans_le (hle.trans (h₀ j).le)
  refine ⟨data N K t, hlegal, data_whole, ?_, Finset.univ.image p, ?_, ?_⟩
  · intro row h
    rcases mem_data h with rfl | rfl | ⟨i, rfl | rfl⟩
    exacts [⟨1, Or.inl rfl⟩, ⟨1, Or.inr rfl⟩, ⟨1, Or.inl rfl⟩, ⟨1, Or.inr rfl⟩]
  · rw [Finset.card_image_of_injective _ fun i j h => mono.injective (congrArg Prod.snd h)]
    simp
  · intro q hq
    obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp hq
    exact hp j

end Surpyval

#print axioms Surpyval.many_peaks
