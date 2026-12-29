import Mathlib
import SurpyvalProofs.DirectMomentsCurve

/-!
# A Weibull from a mean and a variance, in five steps

`docs/proofs/direct_moments_and_spacings.rst`, Theorems 1 and 2. `step c` is one step of the page (and of
`_weibull_moments` in the package), `start c` where it starts.
-/

open Real Set Filter Topology

namespace Surpyval.DirectMomentsWeibull

open Surpyval.DirectMomentsCurve

/-- Where the steps start. -/
noncomputable def start (c : ℝ) : ℝ := max (√(6 * c) / π) (c / (2 * log 2))

/-- One step. -/
noncomputable def step (c t : ℝ) : ℝ := t + 2 * √(G t) * (√c - √(G t)) / deriv G t

/-- After `k` steps. -/
noncomputable def after (c : ℝ) (k : ℕ) : ℝ := (step c)^[k] (start c)

lemma deriv_G {t : ℝ} (ht : 0 ≤ t) : deriv G t = G1 t := (hasDerivAt_G (dom_of_nonneg ht)).deriv

lemma G_strictMono : StrictMonoOn G (Ici 0) := by
  refine strictMonoOn_of_deriv_pos (convex_Ici 0) continuousOn_G fun x hx => ?_
  rw [interior_Ici] at hx
  rw [deriv_G (le_of_lt hx)]
  exact G1_pos hx

lemma G_convex : ConvexOn ℝ (Ici 0) G := by
  refine convexOn_of_deriv2_nonneg (convex_Ici 0) continuousOn_G
    (fun x hx => (hasDerivAt_G (dom_of_nonneg (interior_subset hx))).differentiableAt.differentiableWithinAt) ?_ ?_
  · intro x hx
    have hx' := isOpen_dom.mem_nhds (dom_of_nonneg (interior_subset hx))
    exact ((hasDerivAt_G1 (dom_of_nonneg (interior_subset hx))).congr_of_eventuallyEq
      (by filter_upwards [hx'] with s hs using (hasDerivAt_G hs).deriv)).differentiableAt.differentiableWithinAt
  · intro x hx
    have hx' := dom_of_nonneg (interior_subset hx)
    rw [Function.iterate_succ, Function.iterate_one, Function.comp_apply,
      ((hasDerivAt_G1 hx').congr_of_eventuallyEq
        (by filter_upwards [isOpen_dom.mem_nhds hx'] with s hs using (hasDerivAt_G hs).deriv)).deriv]
    exact (A_pos (by norm_num) (by norm_num) hx').le

/-- The tangent at `t` is not above `G`. -/
lemma G_tangent {t s : ℝ} (ht : 0 ≤ t) (hts : t ≤ s) : G t + G1 t * (s - t) ≤ G s := by
  rcases hts.eq_or_lt with rfl | h
  · simp
  have := G_convex.le_slope_of_hasDerivAt (x := t) (y := s) ht (ht.trans hts) h
    (hasDerivAt_G (dom_of_nonneg ht))
  rw [slope_def_field, le_div_iff₀ (by linarith)] at this
  linarith

/-- The chord from 0 is not below it. -/
lemma G_chord {t s : ℝ} (ht : 0 ≤ t) (hts : t ≤ s) (hs : 0 < s) : G t ≤ t / s * G s := by
  have h := G_convex.2 (self_mem_Ici : (0 : ℝ) ∈ Ici 0) (hs.le : s ∈ Ici 0)
    (sub_nonneg.2 ((div_le_one hs).2 hts)) (by positivity : 0 ≤ t / s) (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add, G_zero] at h
  rwa [div_mul_cancel₀ _ hs.ne'] at h

/-- For its root it is the other way round: no point is below the chord from 0. -/
lemma H_chord {t s : ℝ} (ht : 0 ≤ t) (hts : t ≤ s) (hs : 0 < s) : t / s * H s ≤ H t := by
  have h := H_concave.concaveOn.2 (self_mem_Ici : (0 : ℝ) ∈ Ici 0) (hs.le : s ∈ Ici 0)
    (sub_nonneg.2 ((div_le_one hs).2 hts)) (by positivity : 0 ≤ t / s) (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add, H_zero] at h
  rwa [div_mul_cancel₀ _ hs.ne'] at h

lemma H_tangent {t s : ℝ} (ht : 0 < t) (hts : t ≤ s) : H s ≤ H t + G1 t / (2 * H t) * (s - t) := by
  rcases hts.eq_or_lt with rfl | h
  · simp
  have := H_concave.concaveOn.slope_le_of_hasDerivAt (x := t) (y := s) ht.le (ht.le.trans hts) h (hasDerivAt_H ht)
  rw [slope_def_field, div_le_iff₀ (by linarith)] at this
  linarith

/-- There is one root. -/
lemma one_root {c : ℝ} (hc : 0 < c) : ∃! t, 0 < t ∧ G t = c := by
  have hl : 0 < log 2 := log_pos one_lt_two
  -- from 1 on `G t ≥ t log 2`
  have big : c ≤ G (max 1 (c / log 2)) := by
    have h := G_chord zero_le_one (le_max_left 1 (c / log 2)) (by positivity)
    rw [G_one, one_div, ← div_eq_inv_mul, le_div_iff₀ (by positivity)] at h
    calc c = log 2 * (c / log 2) := by field_simp
      _ ≤ log 2 * max 1 (c / log 2) := by gcongr; exact le_max_right _ _
      _ ≤ _ := h
  obtain ⟨t, ht, e⟩ := intermediate_value_Icc (by positivity : (0 : ℝ) ≤ max 1 (c / log 2))
    (continuousOn_G.mono Icc_subset_Ici_self) ⟨by rw [G_zero]; exact hc.le, big⟩
  have ht0 : 0 < t := lt_of_le_of_ne ht.1 fun h => by rw [← h, G_zero] at e; exact hc.ne e
  exact ⟨t, ⟨ht0, e⟩, fun s hs => G_strictMono.injOn hs.1.le ht0.le (hs.2.trans e.symm)⟩

variable {c ts : ℝ}

/-- A step goes up, does not pass the root, and leaves at most `e / (2 - e)` of the way. -/
lemma step_spec (hts : 0 < ts) (hG : G ts = c) {t : ℝ} (ht : 0 < t) (hle : t ≤ ts) :
    t ≤ step c t ∧ step c t ≤ ts ∧
      1 - step c t / ts ≤ (1 - t / ts) ^ 2 / (2 - (1 - t / ts)) := by
  have h1 := G1_pos ht
  have hh := H_pos ht
  have hhs := H_pos hts
  have hsq := H_sq ht.le
  have hsqs := H_sq hts.le
  have hr : √c = H ts := by rw [← hG]; rfl
  have hm : H t ≤ H ts := sqrt_le_sqrt (G_strictMono.monotoneOn ht.le hts.le hle)
  have e : step c t = t + 2 * H t * (H ts - H t) / G1 t := by
    rw [step, hr, deriv_G ht.le]; rfl
  rw [e]
  refine ⟨?_, ?_, ?_⟩
  · have : 0 ≤ 2 * H t * (H ts - H t) / G1 t := by
      have := sub_nonneg.2 hm
      positivity
    linarith
  · have h := H_tangent ht hle
    have : 2 * H t * (H ts - H t) / G1 t ≤ ts - t := by
      rw [div_le_iff₀ h1]
      have h' : H ts - H t ≤ G1 t / (2 * H t) * (ts - t) := by linarith
      calc 2 * H t * (H ts - H t) ≤ 2 * H t * (G1 t / (2 * H t) * (ts - t)) := by gcongr
        _ = (ts - t) * G1 t := by field_simp
    linarith
  · -- what is left is at most `(1 - rho) / (1 + rho)` of the way
    have ht' := G_tangent ht.le hle
    have hc' := H_chord ht.le hle hts
    rw [← hsq, ← hsqs] at ht'
    have key : (ts - t) - 2 * H t * (H ts - H t) / G1 t ≤ (ts - t) * ((H ts - H t) / (H ts + H t)) := by
      have : 2 * H t / (H ts + H t) * (ts - t) ≤ 2 * H t * (H ts - H t) / G1 t := by
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) h1]
        have : G1 t * (ts - t) ≤ (H ts - H t) * (H ts + H t) := by nlinarith
        nlinarith
      have e2 : (ts - t) * ((H ts - H t) / (H ts + H t)) = (ts - t) - 2 * H t / (H ts + H t) * (ts - t) := by
        field_simp; ring
      linarith
    set r := t / ts with hrdef
    have hr0 : 0 < r := by positivity
    have hr1 : r ≤ 1 := (div_le_one hts).2 hle
    have share : (H ts - H t) / (H ts + H t) ≤ (1 - r) / (1 + r) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    have e3 : 1 - (t + 2 * H t * (H ts - H t) / G1 t) / ts = ((ts - t) - 2 * H t * (H ts - H t) / G1 t) / ts := by
      field_simp; ring
    have e4 : (1 - r) = (ts - t) / ts := by rw [hrdef]; field_simp
    rw [e3, show 2 - (1 - r) = 1 + r by ring, show (1 - r) ^ 2 / (1 + r) = (ts - t) / ts * ((1 - r) / (1 + r)) by
      rw [← e4]; ring, div_mul_eq_mul_div]
    gcongr
    exact key.trans (by have := sub_nonneg.2 hle; gcongr)

lemma start_pos (hc : 0 < c) : 0 < start c := lt_max_of_lt_left (by positivity)

lemma start_le (hts : 0 < ts) (hG : G ts = c) : start c ≤ ts := by
  have hl : 0 < log 2 := log_pos one_lt_two
  refine max_le ?_ ?_
  · have h := (G_between hts.le).2
    rw [hG] at h
    rw [div_le_iff₀ pi_pos]
    refine sqrt_le_iff.2 ⟨by positivity, ?_⟩
    nlinarith
  · have hm : ∀ x ∈ Ici (0 : ℝ), HasDerivAt (fun t => 2 * log 2 * t - G t) (2 * log 2 - G1 x) x := fun x hx =>
      (((hasDerivAt_id x).const_mul _).sub (hasDerivAt_G (dom_of_nonneg hx))).congr_deriv (by simp)
    have : MonotoneOn (fun t => 2 * log 2 * t - G t) (Ici 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x hx => (hm x hx).continuousAt.continuousWithinAt)
        (fun x hx => (hm x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
      rw [(hm x (interior_subset hx)).deriv]
      exact sub_nonneg.2 (G1_lt (interior_subset hx)).le
    have := this self_mem_Ici hts.le hts.le
    simp only [mul_zero, G_zero, sub_zero, hG] at this
    rw [div_le_iff₀ (by positivity)]
    linarith

lemma half_le_start (hts : 0 < ts) (hG : G ts = c) : ts / 2 ≤ start c := by
  have hl : 0 < log 2 := log_pos one_lt_two
  rcases le_total 1 ts with h | h
  · refine le_trans ?_ (le_max_right _ _)
    have := G_chord zero_le_one h hts
    rw [G_one, hG, one_div, ← div_eq_inv_mul, le_div_iff₀ hts] at this
    rw [div_le_div_iff₀ two_pos (by positivity)]
    linarith
  · refine le_trans ?_ (le_max_left _ _)
    have h1 := H_chord hts.le h one_pos
    rw [div_one, show H ts = √c by rw [← hG]; rfl, H, G_one] at h1
    have hc : 0 < c := hG ▸ G_pos hts
    have h2 : ts ^ 2 * log 2 ≤ c := by
      have := mul_self_le_mul_self (by positivity) h1
      rw [mul_self_sqrt hc.le] at this
      nlinarith [sq_sqrt hl.le]
    rw [div_le_div_iff₀ two_pos pi_pos]
    have h3 : ts * π ≤ √(6 * c) * 2 := by
      have : (ts * π / 2) ≤ √(6 * c) := by
        refine le_sqrt_of_sq_le ?_
        have hp : π ^ 2 ≤ 24 * log 2 := by nlinarith [pi_lt_d2, pi_pos, log_two_gt_d9]
        nlinarith [mul_le_mul_of_nonneg_left hp (sq_nonneg ts)]
      linarith
    exact h3

/-- **Theorem 1** of direct_moments_and_spacings.rst (five steps). For every `c > 0` the curve `G` has exactly one root of `G t = c` above 0.
The steps from `start c`, which is at least half of the root, never fall and never pass it; what is left of the way after a step,
as a part of the root, is at most `e² / (2 - e)`; and after 0 to 5 steps it is at most these numbers. -/
theorem weibull_moment_steps (hc : 0 < c) :
    ∃ ts, (0 < ts ∧ G ts = c ∧ ∀ s, 0 < s → G s = c → s = ts) ∧
      ts / 2 ≤ after c 0 ∧ (∀ k, after c k ≤ after c (k + 1)) ∧ (∀ k, after c k ≤ ts) ∧
      (∀ k, 1 - after c (k + 1) / ts ≤ (1 - after c k / ts) ^ 2 / (2 - (1 - after c k / ts))) ∧
      1 - after c 0 / ts ≤ 1 / 2 ∧ 1 - after c 1 / ts ≤ 1 / 6 ∧ 1 - after c 2 / ts ≤ 1 / 66 ∧
      1 - after c 3 / ts ≤ 1 / 8646 ∧ 1 - after c 4 / ts ≤ 1 / 149497986 ∧
      1 - after c 5 / ts ≤ 2.3e-17 := by
  obtain ⟨ts, ⟨hts, hG⟩, hu⟩ := one_root hc
  have hs : ∀ k, after c (k + 1) = step c (after c k) := fun k => Function.iterate_succ_apply' _ _ _
  have hin : ∀ k, 0 < after c k ∧ after c k ≤ ts := by
    intro k
    induction k with
    | zero => exact ⟨start_pos hc, start_le hts hG⟩
    | succ k ih =>
      rw [hs]
      have := step_spec hts hG ih.1 ih.2
      exact ⟨ih.1.trans_le this.1, this.2.1⟩
  have hstep := fun k => step_spec hts hG (hin k).1 (hin k).2
  -- `e² / (2 - e)` rises
  have num : ∀ k (n : ℝ), 1 ≤ n → 1 - after c k / ts ≤ 1 / n →
      1 - after c (k + 1) / ts ≤ 1 / (n * (2 * n - 1)) := by
    intro k n hn h
    have h0 : 0 ≤ 1 - after c k / ts := sub_nonneg.2 ((div_le_one hts).2 (hin k).2)
    rw [hs]
    refine (hstep k).2.2.trans ?_
    have hn1 : 1 / n ≤ 1 := (div_le_one (by linarith)).2 hn
    calc (1 - after c k / ts) ^ 2 / (2 - (1 - after c k / ts)) ≤ (1 / n) ^ 2 / (2 - 1 / n) := by
          gcongr
          linarith
      _ = _ := by
          have : 2 * n - 1 ≠ 0 := by linarith
          have : (2 - 1 / n) = (2 * n - 1) / n := by field_simp
          rw [this]
          field_simp
  have e0 : 1 - after c 0 / ts ≤ 1 / 2 := by
    have := half_le_start hts hG
    have : 1 / 2 ≤ after c 0 / ts := by rw [le_div_iff₀ hts]; simp only [after, Function.iterate_zero, id]; linarith
    linarith
  have e1 := num 0 2 (by norm_num) e0
  have e2 := num 1 _ (by norm_num) e1
  have e3 := num 2 _ (by norm_num) e2
  have e4 := num 3 _ (by norm_num) e3
  have e5 := num 4 _ (by norm_num) e4
  refine ⟨ts, ⟨hts, hG, fun s h1 h2 => hu s ⟨h1, h2⟩⟩, ?_, fun k => hs k ▸ (hstep k).1, fun k => (hin k).2,
    fun k => hs k ▸ (hstep k).2.2, e0, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [after] using half_le_start hts hG
  · norm_num at e1 ⊢; exact e1
  · norm_num at e2 ⊢; exact e2
  · norm_num at e3 ⊢; exact e3
  · norm_num at e4 ⊢; exact e4
  · refine e5.trans (by norm_num)

/-! ## What rounding does -/

/-- **Theorem 2** of direct_moments_and_spacings.rst, without a term of second order: if one number is `q ≥ 1` times another, the root for it is
between `√q` and `q` times the root for the other. -/
theorem weibull_moment_root_moves {t s : ℝ} (ht : 0 < t) (hts : t ≤ s) :
    √(G s / G t) ≤ s / t ∧ s / t ≤ G s / G t := by
  have hs : 0 < s := ht.trans_le hts
  have gt := G_pos ht
  constructor
  · have h := H_chord ht.le hts hs
    rw [sqrt_div (G_nonneg hs.le), div_le_div_iff₀ (sqrt_pos.2 gt) ht]
    rw [div_mul_eq_mul_div, div_le_iff₀ hs] at h
    change H s * t ≤ s * H t
    linarith
  · have h := G_chord ht.le hts hs
    rw [div_mul_eq_mul_div, le_div_iff₀ hs] at h
    rw [div_le_div_iff₀ ht gt]
    linarith

/-- **Theorem 2** of direct_moments_and_spacings.rst: the slope of the log of the root by the log of `c` is between 1/2 and 1. `root` is any function
that gives the roots. -/
theorem weibull_moment_root_slope {root : ℝ → ℝ} (hr : ∀ c, 0 < c → 0 < root c ∧ G (root c) = c) (hc : 0 < c) :
    ∃ q, HasDerivAt (fun l => log (root (exp l))) q (log c) ∧ 1 / 2 ≤ q ∧ q ≤ 1 := by
  obtain ⟨hp, he⟩ := hr c hc
  have h1 := G1_pos hp
  -- the root is continuous, being the inverse of a rising function
  have mono : StrictMonoOn root (Ioi 0) := by
    intro x hx y hy hxy
    by_contra h
    have := G_strictMono.monotoneOn (hr y hy).1.le (hr x hx).1.le (not_lt.1 h)
    rw [(hr y hy).2, (hr x hx).2] at this
    exact absurd hxy (not_lt.2 this)
  have cont : ContinuousAt root c := by
    refine mono.continuousAt_of_image_mem_nhds (Ioi_mem_nhds hc) ?_
    refine mem_of_superset (Ioi_mem_nhds hp) fun t ht => ⟨G t, G_pos ht, ?_⟩
    exact G_strictMono.injOn (hr _ (G_pos ht)).1.le (le_of_lt (mem_Ioi.1 ht)) (hr _ (G_pos ht)).2
  have hd : HasDerivAt root (G1 (root c))⁻¹ c :=
    HasDerivAt.of_local_left_inverse cont (hasDerivAt_G (dom_of_nonneg hp.le)) h1.ne'
      (by filter_upwards [Ioi_mem_nhds hc] with y hy using (hr y hy).2)
  have hd' : HasDerivAt (fun l => log (root (exp l))) ((G1 (root c))⁻¹ * c / root c) (log c) := by
    have := (HasDerivAt.comp (log c) (by rwa [exp_log hc]) (hasDerivAt_exp (log c))).log
      (by simpa [exp_log hc] using hp.ne')
    simpa [Function.comp_def, exp_log hc] using this
  refine ⟨_, hd', ?_, ?_⟩
  · -- `t H' ≤ H`
    have h := H_tangent (t := root c)
    have h0 : root c * G1 (root c) ≤ 2 * c := by
      have hc := H_concave.concaveOn
      have := hc.le_slope_of_hasDerivAt (x := 0) (y := root c) self_mem_Ici hp.le hp (hasDerivAt_H hp)
      rw [slope_def_field, H_zero, sub_zero, sub_zero, div_le_div_iff₀ (by have := H_pos hp; positivity) hp] at this
      have hs := H_sq hp.le
      rw [he] at hs
      nlinarith
    rw [div_le_div_iff₀ two_pos hp, one_mul, inv_mul_eq_div, div_mul_eq_mul_div, le_div_iff₀ h1]
    linarith
  · have := G_convex.slope_le_of_hasDerivAt (x := 0) (y := root c) self_mem_Ici hp.le hp
      (hasDerivAt_G (dom_of_nonneg hp.le))
    rw [slope_def_field, G_zero, sub_zero, sub_zero, he, div_le_iff₀ hp] at this
    rw [div_le_one hp, inv_mul_le_iff₀ h1]
    exact this

/-! ## What the moments of a sample can say -/

section Sample

variable {ι : Type*} (S : Finset ι) (n x : ι → ℝ)

/-- The number of units. -/
noncomputable def units : ℝ := ∑ i ∈ S, n i
/-- The mean of the ages, with their counts. -/
noncomputable def mean : ℝ := (∑ i ∈ S, n i * x i) / units S n
/-- Their variance, with their number below it. -/
noncomputable def var : ℝ := (∑ i ∈ S, n i * (x i - mean S n x) ^ 2) / units S n

/-- **Theorem 8** of direct_moments_and_spacings.rst. For two units or more with ages above 0, counts included: the variance over the squared mean
is below their number less 1. So a LogNormal with these two moments has a `sigma` below `√(log N)`, and a Weibull with
them a shape above `min 1 (log 2 / log N)`. -/
theorem sample_moments_bound (hn : ∀ i ∈ S, 1 ≤ n i) (hN : 2 ≤ units S n) (hx : ∀ i ∈ S, 0 < x i) :
    var S n x / mean S n x ^ 2 < units S n - 1 ∧
      (∀ sigma, 0 < sigma → sigma ^ 2 = log (1 + var S n x / mean S n x ^ 2) → sigma < √(log (units S n))) ∧
      (∀ beta, 0 < beta → G (1 / beta) = log (1 + var S n x / mean S n x ^ 2) →
        min 1 (log 2 / log (units S n)) < beta) := by
  set N := units S n with hNdef
  have hN0 : 0 < N := by linarith
  set R := ∑ i ∈ S, n i * x i with hR
  have hsum : ∑ i ∈ S, n i = N := rfl
  have hne : S.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    rw [h, Finset.sum_empty] at hsum
    linarith
  have hR0 : 0 < R := Finset.sum_pos (fun i hi => mul_pos (by linarith [hn i hi]) (hx i hi)) hne
  have hle : ∀ i ∈ S, x i ≤ R := fun i hi => by
    have h1 : n i * x i ≤ R := Finset.single_le_sum (f := fun i => n i * x i)
      (fun j hj => (mul_pos (by linarith [hn j hj]) (hx j hj)).le) hi
    nlinarith [hn i hi, hx i hi]
  obtain ⟨j, hj, hjR⟩ : ∃ j ∈ S, x j < R := by
    by_contra h
    push Not at h
    have : N * R ≤ R := by
      rw [← hsum, Finset.sum_mul]
      exact Finset.sum_le_sum fun i hi => by have := h i hi; have := hn i hi; gcongr
    nlinarith
  have hsq : ∑ i ∈ S, n i * x i ^ 2 < R ^ 2 := by
    rw [pow_two R, hR, Finset.sum_mul, ← hR]
    refine Finset.sum_lt_sum (fun i hi => ?_) ⟨j, hj, ?_⟩
    · have := hle i hi; have := hn i hi; have := hx i hi
      rw [pow_two, ← mul_assoc]; gcongr
    · have := hn j hj; have := hx j hj
      rw [pow_two, ← mul_assoc]; gcongr
  have hm : mean S n x = R / N := rfl
  have hv : var S n x = (∑ i ∈ S, n i * x i ^ 2) / N - (R / N) ^ 2 := by
    have : ∑ i ∈ S, n i * (x i - R / N) ^ 2 = ∑ i ∈ S, n i * x i ^ 2 - 2 * (R / N) * R + N * (R / N) ^ 2 := by
      rw [← hsum, hR, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [var, hm, ← hNdef, this]
    field_simp
    ring
  have hc : var S n x / mean S n x ^ 2 < N - 1 := by
    rw [hv, hm]
    have e : ((∑ i ∈ S, n i * x i ^ 2) / N - (R / N) ^ 2) / (R / N) ^ 2 = N * ((∑ i ∈ S, n i * x i ^ 2) / R ^ 2) - 1 := by
      field_simp
    rw [e]
    have : (∑ i ∈ S, n i * x i ^ 2) / R ^ 2 < 1 := (div_lt_one (by positivity)).2 hsq
    nlinarith
  have h0 : 0 ≤ var S n x / mean S n x ^ 2 := by
    have : 0 ≤ var S n x := div_nonneg
      (Finset.sum_nonneg fun i hi => by have := hn i hi; positivity) hN0.le
    positivity
  have hlog : log (1 + var S n x / mean S n x ^ 2) < log N := log_lt_log (by linarith) (by linarith)
  refine ⟨hc, fun sigma hs he => ?_, fun beta hb he => ?_⟩
  · exact lt_sqrt_of_sq_lt (he ▸ hlog)
  · rcases le_total 1 (1 / beta) with h | h
    · refine min_lt_of_right_lt ?_
      have hg := G_chord zero_le_one h (by positivity)
      rw [G_one, he] at hg
      have hlN : 0 < log N := log_pos (by linarith)
      rw [div_lt_iff₀ hlN]
      calc log 2 ≤ 1 / (1 / beta) * log (1 + var S n x / mean S n x ^ 2) := hg
        _ = beta * log (1 + var S n x / mean S n x ^ 2) := by rw [one_div_one_div]
        _ < beta * log N := by gcongr
    · have hb1 : 1 ≤ beta := by rwa [div_le_one hb] at h
      rcases hb1.eq_or_lt with h1 | h1
      · refine min_lt_of_right_lt ?_
        rw [← h1, one_div_one, G_one] at he
        rw [← h1, div_lt_one (log_pos (by linarith)), he]
        exact hlog
      · exact min_lt_of_left_lt h1

end Sample

end Surpyval.DirectMomentsWeibull

#print axioms Surpyval.DirectMomentsWeibull.weibull_moment_steps
#print axioms Surpyval.DirectMomentsWeibull.weibull_moment_root_moves
#print axioms Surpyval.DirectMomentsWeibull.weibull_moment_root_slope
#print axioms Surpyval.DirectMomentsWeibull.sample_moments_bound
