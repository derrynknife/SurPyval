import Mathlib

/-!
# How far off one look says a root is

For a rising function `F` whose curvature changes slowly: `|F''| ≤ k F'` near each point (`SlowBend`). With `q = k |F b| / F' b` at some `b`:

* if `q ≤ 1/2` there is a root, and it is at most `-log (1 - q) / k` away (`SlowBend.look`): Theorem 2 of `docs/proofs/weibull_direct_late.rst`;
* if `q ≤ 1/4` Newton's steps go to the root, and each new `q` is at most 0.73 times the square of the last (`SlowBend.step`, `SlowBend.steps`): Theorem 3.

`TiltedMean.lean` has the functions this is for: the mean of a variable under weights `exp (b X)`.
-/

open Real Set Filter Topology

namespace Surpyval

/-- `F` rises on `I` with the slope `F1`, that has the slope `F2`; and around each `b` of `I`, up to the distance `log 2 / k b`, all is still in `I`, the curvature is at most `k b` times the slope, and `k` is
not much larger than at `b`. -/
structure SlowBend (F F1 F2 k : ℝ → ℝ) (I : Set ℝ) : Prop where
  d0 : ∀ x ∈ I, HasDerivAt F (F1 x) x
  d1 : ∀ x ∈ I, HasDerivAt F1 (F2 x) x
  pos : ∀ x ∈ I, 0 < F1 x
  kpos : ∀ x ∈ I, 0 < k x
  near : ∀ b ∈ I, ∀ x, |x - b| ≤ log 2 / k b → x ∈ I ∧ |F2 x| ≤ k b * F1 x ∧ k x * (1 - k b * |x - b| / 6) ≤ k b

/-- `q` of the page. -/
noncomputable def lookSize (F F1 k : ℝ → ℝ) (b : ℝ) : ℝ := k b * |F b| / F1 b

section Look

variable {F F1 F2 k : ℝ → ℝ} {I : Set ℝ} (h : SlowBend F F1 F2 k I) {b : ℝ} (hb : b ∈ I)

include h hb

/-- (3) of the page: the slope changes slowly. -/
lemma SlowBend.slope_ratio {x : ℝ} (hx : |x - b| ≤ log 2 / k b) :
    F1 b * exp (-(k b * |x - b|)) ≤ F1 x ∧ F1 x ≤ F1 b * exp (k b * |x - b|) := by
  have inside : ∀ z ∈ Set.uIcc b x, |z - b| ≤ log 2 / k b := fun z hz => by
    refine le_trans ?_ hx
    rcases Set.mem_uIcc.mp hz with ⟨i1, i2⟩ | ⟨i1, i2⟩
    · rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
    · rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith
  have m := (convex_uIcc b x).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun x => log (F1 x)) (f' := fun x => F2 x / F1 x) (C := k b)
    (fun z hz => by
      have hz := (h.near b hb z (inside z hz)).1
      exact ((h.d1 z hz).log (h.pos z hz).ne').hasDerivWithinAt) (fun z hz => by
      obtain ⟨hzI, h2, -⟩ := h.near b hb z (inside z hz)
      rw [Real.norm_eq_abs, abs_div, abs_of_pos (h.pos z hzI), div_le_iff₀ (h.pos z hzI)]; exact h2) Set.left_mem_uIcc Set.right_mem_uIcc
  have p0 := h.pos b hb
  have p1 := h.pos x (h.near b hb x hx).1
  rw [Real.norm_eq_abs, Real.norm_eq_abs, ← log_div p1.ne' p0.ne', abs_le] at m
  constructor
  · have := (le_log_iff_exp_le (div_pos p1 p0)).mp m.1
    rw [le_div_iff₀ p0] at this; linarith
  · have := (log_le_iff_le_exp (div_pos p1 p0)).mp m.2
    rw [div_le_iff₀ p0] at this; linarith

omit h hb in
lemma neg_log_le {q : ℝ} (hq1 : q ≤ 1 / 2) : -log (1 - q) ≤ log 2 := by
  have : log (1 / 2) ≤ log (1 - q) := log_le_log (by norm_num) (by linarith)
  rw [one_div, log_inv] at this; linarith

/-- **Theorem 2, how far off.** If `q ≤ 1/2` there is a root at most `-log (1 - q) / k` away. -/
theorem SlowBend.look (hq : lookSize F F1 k b ≤ 1 / 2) :
    ∃ r ∈ I, F r = 0 ∧ |r - b| ≤ -log (1 - lookSize F F1 k b) / k b := by
  set q := lookSize F F1 k b with hqd
  have p0 := h.pos b hb
  have hk := h.kpos b hb
  have hq0 : 0 ≤ q := div_nonneg (mul_nonneg hk.le (abs_nonneg _)) p0.le
  have hq1 : 0 < 1 - q := by linarith
  set H := -log (1 - q) / k b with hH
  have hH0 : 0 ≤ H := div_nonneg (neg_nonneg.mpr (log_nonpos hq1.le (by linarith))) hk.le
  have hH1 : H ≤ log 2 / k b := div_le_div_of_nonneg_right (neg_log_le hq) hk.le
  have eH : exp (-(k b * H)) = 1 - q := by
    rw [hH, mul_div_cancel₀ _ hk.ne', neg_neg, exp_log hq1]
  have eF : |F b| = q * F1 b / k b := by rw [hqd]; unfold lookSize; field_simp
  -- what `F` changes by at least on the way
  have far : ∀ e : ℝ, (e = 1 ∨ e = -1) → F1 b * (q / k b) ≤ e * (F (b + e * H) - F b) := by
    intro e he
    have he2 : e * e = 1 := by rcases he with rfl | rfl <;> norm_num
    have habs : ∀ s, 0 ≤ s → |b + e * s - b| = s := fun s hs => by
      rw [add_sub_cancel_left, abs_mul, abs_of_nonneg hs]; rcases he with rfl | rfl <;> simp
    set φ : ℝ → ℝ := fun s => e * F (b + e * s) + F1 b * (exp (-(k b * s)) / k b) with hφ
    have dφ : ∀ s ∈ Set.Icc 0 H, HasDerivAt φ (F1 (b + e * s) - F1 b * exp (-(k b * s))) s := fun s hs => by
      have hsI := (h.near b hb (b + e * s) (by rw [habs s hs.1]; exact hs.2.trans hH1)).1
      have d1 : HasDerivAt (fun s => b + e * s) e s := by simpa using ((hasDerivAt_id s).const_mul e).const_add b
      have d2 : HasDerivAt (fun s => exp (-(k b * s))) (exp (-(k b * s)) * -(k b)) s := by
        simpa using (((hasDerivAt_id s).const_mul (k b)).neg).exp
      have d3 : HasDerivAt (fun s => F (b + e * s)) (F1 (b + e * s) * e) s := HasDerivAt.comp s (h.d0 _ hsI) d1
      refine ((d3.const_mul e).add ((d2.div_const (k b)).const_mul (F1 b))).congr_deriv ?_
      have e1 : e * (F1 (b + e * s) * e) = F1 (b + e * s) := by linear_combination F1 (b + e * s) * he2
      rw [e1]; field_simp; ring
    have mono : MonotoneOn φ (Set.Icc 0 H) := monotoneOn_of_deriv_nonneg (convex_Icc 0 H) (fun s hs => (dφ s hs).continuousAt.continuousWithinAt)
      (fun s hs => (dφ s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => by
        have hs := interior_subset hs
        rw [(dφ s hs).deriv]
        have := (h.slope_ratio hb (x := b + e * s) (by rw [habs s hs.1]; exact hs.2.trans hH1)).1
        rw [habs s hs.1] at this
        linarith
    have m := mono (left_mem_Icc.mpr hH0) (right_mem_Icc.mpr hH0) hH0
    simp only [hφ, mul_zero, add_zero, neg_zero, exp_zero, eH] at m
    have e2 : F1 b * (1 / k b) - F1 b * ((1 - q) / k b) = F1 b * (q / k b) := by field_simp; ring
    linarith
  have cts : ∀ x, |x - b| ≤ H → ContinuousAt F x := fun x hx => (h.d0 x (h.near b hb x (hx.trans hH1)).1).continuousAt
  have e3 : F1 b * (q / k b) = |F b| := by rw [eF]; ring
  rw [e3] at far
  rcases le_total (F b) 0 with hs | hs
  · have f1 := far 1 (Or.inl rfl)
    rw [abs_of_nonpos hs, one_mul, one_mul] at f1
    obtain ⟨r, hr, hr0⟩ := intermediate_value_Icc (show b ≤ b + H by linarith) (f := F)
      (fun x hx => (cts x (by rw [abs_of_nonneg (by linarith [hx.1])]; linarith [hx.2])).continuousWithinAt) (show (0:ℝ) ∈ Set.Icc _ _ from ⟨hs, by linarith⟩)
    have hrH : |r - b| ≤ H := by rw [abs_of_nonneg (by linarith [hr.1])]; linarith [hr.2]
    exact ⟨r, (h.near b hb r (hrH.trans hH1)).1, hr0, hrH⟩
  · have f1 := far (-1) (Or.inr rfl)
    rw [abs_of_nonneg hs] at f1
    have e4 : b + -1 * H = b - H := by ring
    rw [e4] at f1
    obtain ⟨r, hr, hr0⟩ := intermediate_value_Icc (show b - H ≤ b by linarith) (f := F)
      (fun x hx => (cts x (by rw [abs_of_nonpos (by linarith [hx.2])]; linarith [hx.1])).continuousWithinAt) (show (0:ℝ) ∈ Set.Icc _ _ from ⟨by linarith, hs⟩)
    have hrH : |r - b| ≤ H := by rw [abs_of_nonpos (by linarith [hr.2])]; linarith [hr.1]
    exact ⟨r, (h.near b hb r (hrH.trans hH1)).1, hr0, hrH⟩

omit h hb in
/-- `-log (1 - q) ≤ 1.39 q` up to one half. -/
lemma neg_log_bound {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1 / 2) : -log (1 - q) ≤ 1.39 * q := by
  have c := strictConcaveOn_log_Ioi.concaveOn.2 (show (1:ℝ) ∈ Set.Ioi 0 by norm_num) (show (1 / 2 : ℝ) ∈ Set.Ioi 0 by norm_num) (show 0 ≤ 1 - 2 * q by linarith)
    (show 0 ≤ 2 * q by linarith) (by ring)
  simp only [smul_eq_mul, log_one, mul_zero, zero_add] at c
  rw [show (1 - 2 * q) * 1 + 2 * q * (1 / 2) = 1 - q by ring, one_div, log_inv] at c
  nlinarith [log_two_lt_d9]

/-- In the page's plainer form. -/
theorem SlowBend.look' (hq : lookSize F F1 k b ≤ 1 / 2) : ∃ r ∈ I, F r = 0 ∧ |r - b| ≤ 1.39 * lookSize F F1 k b / k b := by
  obtain ⟨r, h1, h2, h3⟩ := h.look hb hq
  have hk := h.kpos b hb
  exact ⟨r, h1, h2, h3.trans (div_le_div_of_nonneg_right (neg_log_bound (div_nonneg (mul_nonneg hk.le (abs_nonneg _)) (h.pos b hb).le) hq) hk.le)⟩

omit h hb in
lemma step_number {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1 / 4) : exp q * (exp q - 1 - q) ≤ 0.73 * q ^ 2 * (1 - q / 6) := by
  have e1 : exp q ≤ 1 + q + q ^ 2 / 2 + q ^ 3 / 6 + q ^ 4 / 24 + q ^ 5 / 100 := by
    have := Real.exp_bound' h0 (by linarith) (n := 5) (by norm_num)
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial] at this
    norm_num at this
    linarith
  have e3 : exp q - 1 - q ≤ q ^ 2 * (1 / 2 + q / 6 + q ^ 2 / 24 + q ^ 3 / 100) := by linarith
  have up : exp q ≤ 1 + 1.13612 * q := by
    have c := convexOn_exp.2 (mem_univ (0:ℝ)) (mem_univ (1 / 4 : ℝ)) (show 0 ≤ 1 - 4 * q by linarith) (show 0 ≤ 4 * q by linarith) (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one] at c
    rw [show 4 * q * (1 / 4) = q by ring] at c
    have h5 : exp (1 / 4 : ℝ) ≤ 1.28403 := by dyadic_interval [prec := 60]
    have := mul_le_mul_of_nonneg_left h5 h0
    linarith
  have q2 : q ^ 2 ≤ q / 4 := by nlinarith
  have q3 : q ^ 3 ≤ q / 16 := by nlinarith
  have p3 : 0 ≤ q ^ 3 := by positivity
  have small : 1 / 2 + q / 6 + q ^ 2 / 24 + q ^ 3 / 100 ≤ 1 / 2 + 0.17771 * q := by linarith
  have e5 : exp q * (1 / 2 + q / 6 + q ^ 2 / 24 + q ^ 3 / 100) ≤ 0.73 * (1 - q / 6) := by
    have := mul_le_mul up small (by positivity) (by linarith)
    refine this.trans ?_
    nlinarith
  calc exp q * (exp q - 1 - q) ≤ exp q * (q ^ 2 * (1 / 2 + q / 6 + q ^ 2 / 24 + q ^ 3 / 100)) := mul_le_mul_of_nonneg_left e3 (exp_pos q).le
    _ = q ^ 2 * (exp q * (1 / 2 + q / 6 + q ^ 2 / 24 + q ^ 3 / 100)) := by ring
    _ ≤ q ^ 2 * (0.73 * (1 - q / 6)) := mul_le_mul_of_nonneg_left e5 (sq_nonneg q)
    _ = _ := by ring

/-- **Theorem 3, one step** of Newton's from `q ≤ 1/4`: the new `q` is at most `0.73 q ^ 2`. -/
theorem SlowBend.step (hq : lookSize F F1 k b ≤ 1 / 4) :
    b - F b / F1 b ∈ I ∧ lookSize F F1 k (b - F b / F1 b) ≤ 0.73 * lookSize F F1 k b ^ 2 := by
  set q := lookSize F F1 k b with hqd
  have p0 := h.pos b hb
  have hk := h.kpos b hb
  have hq0 : 0 ≤ q := div_nonneg (mul_nonneg hk.le (abs_nonneg _)) p0.le
  set c := b - F b / F1 b with hc
  have hcb : |c - b| = q / k b := by
    rw [hc, sub_sub_cancel_left, abs_neg, abs_div, abs_of_pos p0, hqd]; unfold lookSize; field_simp
  have hl2 : q ≤ log 2 := by linarith [log_two_gt_d9]
  have hcn : |c - b| ≤ log 2 / k b := by rw [hcb]; exact div_le_div_of_nonneg_right hl2 hk.le
  obtain ⟨hcI, -, hkc⟩ := h.near b hb c hcn
  refine ⟨hcI, ?_⟩
  have ekq : k b * |c - b| = q := by rw [hcb]; field_simp
  rw [ekq] at hkc
  have s1 := (h.slope_ratio hb hcn).1
  rw [ekq] at s1
  -- how far `F` is from its tangent
  have tan : |F c| ≤ F1 b / k b * (exp q - 1 - q) := by
    set e : ℝ := if 0 ≤ F b then -1 else 1 with he
    have he' : e = 1 ∨ e = -1 := by rw [he]; split_ifs <;> simp
    have he2 : e * e = 1 := by rcases he' with h | h <;> rw [h] <;> norm_num
    have ec : c = b + e * (q / k b) := by
      have : e * |F b| = -F b := by
        rw [he]; split_ifs with h0
        · rw [abs_of_nonneg h0]; ring
        · rw [abs_of_neg (not_le.mp h0)]; ring
      have e1 : q / k b = |F b| / F1 b := by rw [hqd]; unfold lookSize; field_simp
      rw [hc, e1, ← mul_div_assoc, this]; ring
    have habs : ∀ s, 0 ≤ s → |b + e * s - b| = s := fun s hs => by
      rw [add_sub_cancel_left, abs_mul, abs_of_nonneg hs]; rcases he' with h | h <;> rw [h] <;> simp
    have hQ : 0 ≤ q / k b := div_nonneg hq0 hk.le
    have hs2 : ∀ s ∈ Set.Icc 0 (q / k b), |b + e * s - b| ≤ log 2 / k b := fun s hs => by
      rw [habs s hs.1]; exact hs.2.trans (div_le_div_of_nonneg_right hl2 hk.le)
    -- both sides of the bound at once
    have both : ∀ g : ℝ, (g = 1 ∨ g = -1) → g * (F c - F b - F1 b * (e * (q / k b))) ≤ F1 b / k b * (exp q - 1 - q) := by
      intro g hg
      set φ : ℝ → ℝ := fun s => F1 b * (exp (k b * s) / k b - s) - g * (F (b + e * s) - F1 b * (e * s)) with hφ
      have dφ : ∀ s ∈ Set.Icc 0 (q / k b), HasDerivAt φ (F1 b * (exp (k b * s) - 1) - g * (e * (F1 (b + e * s) - F1 b))) s := fun s hs => by
        have hsI := (h.near b hb (b + e * s) (hs2 s hs)).1
        have d1 : HasDerivAt (fun s => b + e * s) e s := by simpa using ((hasDerivAt_id s).const_mul e).const_add b
        have d2 : HasDerivAt (fun s => exp (k b * s)) (exp (k b * s) * k b) s := by simpa using ((hasDerivAt_id s).const_mul (k b)).exp
        have d3 : HasDerivAt (fun s => F (b + e * s)) (F1 (b + e * s) * e) s := HasDerivAt.comp s (h.d0 _ hsI) d1
        have d4 : HasDerivAt (fun s => F1 b * (e * s)) (F1 b * e) s := by simpa using ((hasDerivAt_id s).const_mul e).const_mul (F1 b)
        refine ((((d2.div_const (k b)).sub (hasDerivAt_id s)).const_mul (F1 b)).sub ((d3.sub d4).const_mul g)).congr_deriv ?_
        field_simp
      have mono : MonotoneOn φ (Set.Icc 0 (q / k b)) := monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun s hs => (dφ s hs).continuousAt.continuousWithinAt)
        (fun s hs => (dφ s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => by
          have hs := interior_subset hs
          rw [(dφ s hs).deriv]
          obtain ⟨r1, r2⟩ := h.slope_ratio hb (x := b + e * s) (hs2 s hs)
          rw [habs s hs.1] at r1 r2
          have r3 : 2 ≤ exp (k b * s) + exp (-(k b * s)) := by linarith [add_one_le_exp (k b * s), add_one_le_exp (-(k b * s))]
          have r4 := mul_le_mul_of_nonneg_left r3 p0.le
          rcases hg with rfl | rfl <;> rcases he' with h' | h' <;> rw [h'] at r1 r2 ⊢ <;> linarith
      have m := mono (left_mem_Icc.mpr hQ) (right_mem_Icc.mpr hQ) hQ
      have e5 : k b * (q / k b) = q := by field_simp
      simp only [hφ, mul_zero, add_zero, exp_zero, sub_zero, e5] at m
      rw [← ec] at m
      have e6 : F1 b * (exp q / k b - q / k b) - F1 b * (1 / k b) = F1 b / k b * (exp q - 1 - q) := by field_simp; ring
      linarith
    have zero : F b + F1 b * (e * (q / k b)) = 0 := by
      have : e * (q / k b) = -(F b / F1 b) := by linarith
      rw [this]; field_simp; ring
    have b1 := both 1 (Or.inl rfl)
    have b2 := both (-1) (Or.inr rfl)
    rw [abs_le]; constructor <;> linarith
  have num := step_number hq0 hq
  have p1 := h.pos c hcI
  have kc := h.kpos c hcI
  unfold lookSize
  rw [div_le_iff₀ p1]
  have w : 0 < 1 - q / 6 := by linarith
  have E := exp_pos q
  have eE : exp (-q) * exp q = 1 := by rw [← exp_add]; simp
  have e0 : 0 ≤ exp q - 1 - q := by linarith [add_one_le_exp q]
  -- multiply all by `(1 - q / 6)`
  have g1 : k c * |F c| * (1 - q / 6) ≤ F1 b * (exp q - 1 - q) := by
    calc _ = k c * (1 - q / 6) * |F c| := by ring
      _ ≤ k b * (F1 b / k b * (exp q - 1 - q)) := mul_le_mul hkc tan (abs_nonneg _) hk.le
      _ = _ := by field_simp
  have g2 : F1 b * (exp q - 1 - q) ≤ 0.73 * q ^ 2 * F1 c * (1 - q / 6) := by
    have k1 : F1 b * (exp q - 1 - q) = F1 b * exp (-q) * (exp q * (exp q - 1 - q)) := by linear_combination -(F1 b * (exp q - 1 - q)) * eE
    rw [k1]
    have k2 := mul_le_mul s1 num (mul_nonneg E.le e0) p1.le
    refine k2.trans (le_of_eq ?_); ring
  exact le_of_mul_le_mul_right (g1.trans g2) w

/-- **Theorem 3.** From `q ≤ 1/4` Newton's steps stay in `I` and go to a root. The bounds of the first five `q` are the page's or a little wider: from the third on the page has `1.8e-6`, `2.4e-12` and `5e-24`. -/
theorem SlowBend.steps (hq : lookSize F F1 k b ≤ 1 / 4) (hk0 : ∃ K, 0 < K ∧ ∀ x ∈ I, K ≤ k x) (hroot : ∀ r ∈ I, ∀ r' ∈ I, F r = 0 → F r' = 0 → r = r') :
    ∃ r ∈ I, F r = 0 ∧ Tendsto (fun i => (fun b => b - F b / F1 b)^[i] b) atTop (𝓝 r) ∧
      (∀ i, |(fun b => b - F b / F1 b)^[i] b - r| ≤ 1.39 * lookSize F F1 k ((fun b => b - F b / F1 b)^[i] b) / k ((fun b => b - F b / F1 b)^[i] b)) ∧
      lookSize F F1 k ((fun b => b - F b / F1 b)^[1] b) ≤ 0.046 ∧ lookSize F F1 k ((fun b => b - F b / F1 b)^[2] b) ≤ 1.6e-3 ∧
      lookSize F F1 k ((fun b => b - F b / F1 b)^[3] b) ≤ 1.9e-6 ∧ lookSize F F1 k ((fun b => b - F b / F1 b)^[4] b) ≤ 2.7e-12 ∧
      lookSize F F1 k ((fun b => b - F b / F1 b)^[5] b) ≤ 5.4e-24 := by
  set T : ℝ → ℝ := fun b => b - F b / F1 b with hT
  have nn : ∀ x ∈ I, 0 ≤ lookSize F F1 k x := fun x hx => div_nonneg (mul_nonneg (h.kpos x hx).le (abs_nonneg _)) (h.pos x hx).le
  have all : ∀ i, T^[i] b ∈ I ∧ lookSize F F1 k (T^[i] b) ≤ 1 / 4 * (1 / 2) ^ i := fun i => by
    induction i with
    | zero => exact ⟨hb, by simpa using hq⟩
    | succ i ih =>
      have small : lookSize F F1 k (T^[i] b) ≤ 1 / 4 := ih.2.trans (mul_le_of_le_one_right (by norm_num) (pow_le_one₀ (by norm_num) (by norm_num)))
      obtain ⟨k1, k2⟩ := h.step ih.1 small
      rw [Function.iterate_succ_apply']
      refine ⟨k1, (show lookSize F F1 k (T (T^[i] b)) ≤ _ from k2).trans ?_⟩
      have n0 := nn _ ih.1
      have e := ih.2
      have p : (0:ℝ) < (1 / 2) ^ i := by positivity
      rw [pow_succ (1 / 2 : ℝ) i]
      have e2 := mul_le_mul_of_nonneg_right small n0
      rw [← sq] at e2
      linarith
  have next : ∀ i (c c' : ℝ), lookSize F F1 k (T^[i] b) ≤ c → 0.73 * c ^ 2 ≤ c' → lookSize F F1 k (T^[i + 1] b) ≤ c' := fun i c c' h1 h2 => by
    have small : lookSize F F1 k (T^[i] b) ≤ 1 / 4 := (all i).2.trans (mul_le_of_le_one_right (by norm_num) (pow_le_one₀ (by norm_num) (by norm_num)))
    rw [Function.iterate_succ_apply']
    have := pow_le_pow_left₀ (nn _ (all i).1) h1 2
    linarith [(h.step (all i).1 small).2]
  obtain ⟨r, hrI, hr0, -⟩ := h.look' hb (hq.trans (by norm_num))
  have dist : ∀ i, |T^[i] b - r| ≤ 1.39 * lookSize F F1 k (T^[i] b) / k (T^[i] b) := fun i => by
    have small : lookSize F F1 k (T^[i] b) ≤ 1 / 4 := (all i).2.trans (mul_le_of_le_one_right (by norm_num) (pow_le_one₀ (by norm_num) (by norm_num)))
    obtain ⟨r', hrI', hr0', hd⟩ := h.look' (all i).1 (small.trans (by norm_num))
    rw [hroot r hrI r' hrI' hr0 hr0', abs_sub_comm]; exact hd
  refine ⟨r, hrI, hr0, ?_, dist, ?_⟩
  · obtain ⟨K, hK, hKk⟩ := hk0
    rw [tendsto_iff_dist_tendsto_zero]
    refine squeeze_zero (fun _ => dist_nonneg) (fun i => ?_) (show Tendsto (fun i : ℕ => 1.39 * (1 / 4 * (1 / 2) ^ i) / K) atTop (𝓝 0) by
      have := ((tendsto_pow_atTop_nhds_zero_of_lt_one (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)).const_mul (1 / 4)).const_mul 1.39 |>.div_const K
      simpa using this)
    rw [Real.dist_eq]
    refine (dist i).trans ?_
    have a1 := mul_le_mul_of_nonneg_left (all i).2 (show (0:ℝ) ≤ 1.39 by norm_num)
    exact div_le_div₀ (by positivity) a1 hK (hKk _ (all i).1)
  · have s1 := next 0 (1 / 4) 0.046 hq (by norm_num)
    have s2 := next 1 0.046 1.6e-3 s1 (by norm_num)
    have s3 := next 2 1.6e-3 1.9e-6 s2 (by norm_num)
    have s4 := next 3 1.9e-6 2.7e-12 s3 (by norm_num)
    exact ⟨s1, s2, s3, s4, next 4 2.7e-12 5.4e-24 s4 (by norm_num)⟩

end Look

end Surpyval

#print axioms Surpyval.SlowBend.look
#print axioms Surpyval.SlowBend.step
#print axioms Surpyval.SlowBend.steps
