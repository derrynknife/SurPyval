import SurpyvalProofs.NormalHazard
import SurpyvalProofs.NormalRegression

/-!
# The number `K` of Theorem 16

The text after Theorem 16 of `docs/proofs/offsets_mixtures.rst`: the third derivative of a mixture's row along a direction, a bound on
it from bounds on the parts, and the bounds on the derivatives of the log chances of the three laws.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesThirdRow

set_option linter.unusedSectionVars false

/-! ## A row of a mixture -/

variable {κ : Type*} [Fintype κ]

/-- The parts' chances. -/
noncomputable def part (h : κ → ℝ → ℝ) (t : ℝ) (k : κ) : ℝ := exp (h k t) / ∑ j, exp (h j t)

/-- The mean over the parts. -/
noncomputable def mean (h : κ → ℝ → ℝ) (f : κ → ℝ → ℝ) (t : ℝ) : ℝ := ∑ k, part h t k * f k t

variable [Nonempty κ] {h h1 h2 h3 : κ → ℝ → ℝ} {t : ℝ}

lemma whole_pos (h : κ → ℝ → ℝ) (t : ℝ) : 0 < ∑ j, exp (h j t) := Finset.sum_pos (fun _ _ => exp_pos _) Finset.univ_nonempty

lemma part_pos (k : κ) : 0 < part h t k := div_pos (exp_pos _) (whole_pos h t)

lemma part_sum : ∑ k, part h t k = 1 := by
  unfold part; rw [← Finset.sum_div, div_self (whole_pos h t).ne']

lemma whole_slope (d1 : ∀ k, HasDerivAt (h k) (h1 k t) t) : HasDerivAt (fun t => ∑ j, exp (h j t)) ((∑ j, exp (h j t)) * mean h h1 t) t := by
  refine (HasDerivAt.fun_sum fun k _ => (d1 k).exp).congr_deriv ?_
  rw [mean, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  have := (whole_pos h t).ne'
  unfold part; field_simp

/-- The first derivative of `log ∑ exp h` is the mean of the parts' first ones. -/
theorem mix_first (d1 : ∀ k, HasDerivAt (h k) (h1 k t) t) : HasDerivAt (fun t => log (∑ j, exp (h j t))) (mean h h1 t) t := by
  refine ((whole_slope d1).log (whole_pos h t).ne').congr_deriv ?_
  exact mul_div_cancel_left₀ _ (whole_pos h t).ne'

lemma part_slope (d1 : ∀ k, HasDerivAt (h k) (h1 k t) t) (k : κ) : HasDerivAt (fun t => part h t k) (part h t k * (h1 k t - mean h h1 t)) t := by
  have h0 := (whole_pos h t).ne'
  refine ((d1 k).exp.div (whole_slope d1) h0).congr_deriv ?_
  unfold part; field_simp

lemma mean_slope (d1 : ∀ k, HasDerivAt (h k) (h1 k t) t) {f f' : κ → ℝ → ℝ} (df : ∀ k, HasDerivAt (f k) (f' k t) t) :
    HasDerivAt (mean h f) (mean h (fun k t => h1 k t * f k t) t - mean h h1 t * mean h f t + mean h f' t) t := by
  unfold mean at *
  refine (HasDerivAt.fun_sum fun k _ => (part_slope d1 k).mul (df k)).congr_deriv ?_
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun k _ => by unfold mean; ring

/-- The third derivative of a row along a direction, `E h''' + 3 cov(h', h'') + E (h' - E h')³`: the second derivative of the row's
slope `E h'`. -/
theorem mix_third (d1 : ∀ᶠ s in 𝓝 t, ∀ k, HasDerivAt (h k) (h1 k s) s) (d2 : ∀ᶠ s in 𝓝 t, ∀ k, HasDerivAt (h1 k) (h2 k s) s)
    (d3 : ∀ k, HasDerivAt (h2 k) (h3 k t) t) :
    (∀ᶠ s in 𝓝 t, HasDerivAt (mean h h1) (mean h (fun k t => h1 k t * h1 k t) s - mean h h1 s * mean h h1 s + mean h h2 s) s) ∧
    HasDerivAt (fun s => mean h (fun k t => h1 k t * h1 k t) s - mean h h1 s * mean h h1 s + mean h h2 s)
      (mean h h3 t + 3 * (mean h (fun k t => h1 k t * h2 k t) t - mean h h1 t * mean h h2 t) +
        ∑ k, part h t k * (h1 k t - mean h h1 t) ^ 3) t := by
  constructor
  · filter_upwards [d1, d2] with s a1 a2 using mean_slope a1 a2
  · have e1 := d1.self_of_nhds
    have e2 := d2.self_of_nhds
    have a1 := mean_slope e1 (f := fun k t => h1 k t * h1 k t) (f' := fun k t => h2 k t * h1 k t + h1 k t * h2 k t) fun k => (e2 k).mul (e2 k)
    have a2 := mean_slope e1 (f := h1) (f' := h2) e2
    have a3 := mean_slope e1 (f := h2) (f' := h3) d3
    refine ((a1.sub (a2.mul a2)).add a3).congr_deriv ?_
    -- the third power, written out in means
    have cube : ∑ k, part h t k * (h1 k t - mean h h1 t) ^ 3 = mean h (fun k t => h1 k t * (h1 k t * h1 k t)) t -
        3 * mean h h1 t * mean h (fun k t => h1 k t * h1 k t) t + 2 * mean h h1 t ^ 3 := by
      have e3 : ∀ k, part h t k * (h1 k t - mean h h1 t) ^ 3 = part h t k * (h1 k t * (h1 k t * h1 k t)) -
          3 * mean h h1 t * (part h t k * (h1 k t * h1 k t)) + 3 * mean h h1 t ^ 2 * (part h t k * h1 k t) - mean h h1 t ^ 3 * part h t k := fun k => by ring
      simp only [e3, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [part_sum]
      change mean h (fun k t => h1 k t * (h1 k t * h1 k t)) t - 3 * mean h h1 t * mean h (fun k t => h1 k t * h1 k t) t +
        3 * mean h h1 t ^ 2 * mean h h1 t - mean h h1 t ^ 3 * 1 = _
      ring
    have two : mean h (fun k t => h2 k t * h1 k t + h1 k t * h2 k t) t = 2 * mean h (fun k t => h1 k t * h2 k t) t := by
      unfold mean; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
    rw [cube, two]; ring

/-- The bound of the page: with `|h'| ≤ A`, `|h''| ≤ B`, `|h'''| ≤ C` part by part and `E` the mean with the weights `p`, the third
derivative is at most `E C + 3 (E A B + E A E B) + 8 E A³`. -/
theorem mix_third_le {p a b c A B C : κ → ℝ} (hp : ∀ k, 0 ≤ p k) (hp1 : ∑ k, p k = 1) (hA : ∀ k, |a k| ≤ A k) (hB : ∀ k, |b k| ≤ B k)
    (hC : ∀ k, |c k| ≤ C k) : |∑ k, p k * c k + 3 * (∑ k, p k * (a k * b k) - (∑ k, p k * a k) * ∑ k, p k * b k) +
      ∑ k, p k * (a k - ∑ j, p j * a j) ^ 3| ≤
        ∑ k, p k * C k + 3 * (∑ k, p k * (A k * B k) + (∑ k, p k * A k) * ∑ k, p k * B k) + 8 * ∑ k, p k * A k ^ 3 := by
  have hA0 : ∀ k, 0 ≤ A k := fun k => (abs_nonneg _).trans (hA k)
  have hB0 : ∀ k, 0 ≤ B k := fun k => (abs_nonneg _).trans (hB k)
  have abs_mean {f F : κ → ℝ} (h : ∀ k, |f k| ≤ F k) : |∑ k, p k * f k| ≤ ∑ k, p k * F k := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
    rw [abs_mul, abs_of_nonneg (hp k)]; exact mul_le_mul_of_nonneg_left (h k) (hp k)
  have m1 := abs_mean hA
  have m2 := abs_mean hB
  have m3 := abs_mean hC
  have m4 : |∑ k, p k * (a k * b k)| ≤ ∑ k, p k * (A k * B k) := abs_mean fun k => by
    rw [abs_mul]; exact mul_le_mul (hA k) (hB k) (abs_nonneg _) (hA0 k)
  set m := ∑ k, p k * a k with hm
  set mA := ∑ k, p k * A k with hmA
  have hmA0 : 0 ≤ mA := Finset.sum_nonneg fun k _ => mul_nonneg (hp k) (hA0 k)
  -- the mean of the cubes is at least the cube of the mean
  have jensen : mA ^ 3 ≤ ∑ k, p k * A k ^ 3 :=
    Real.pow_arith_mean_le_arith_mean_pow _ _ _ (fun k _ => hp k) hp1 (fun k _ => hA0 k) 3
  have m5 : |∑ k, p k * (a k - m) ^ 3| ≤ 8 * ∑ k, p k * A k ^ 3 := by
    refine (abs_mean (F := fun k => 4 * (A k ^ 3 + mA ^ 3)) fun k => ?_).trans ?_
    · rw [abs_pow]
      have h1 : |a k - m| ≤ A k + mA := (abs_sub _ _).trans (add_le_add (hA k) m1)
      refine (pow_le_pow_left₀ (abs_nonneg _) h1 3).trans ?_
      have : 0 ≤ (A k + mA) * (A k - mA) ^ 2 := mul_nonneg (add_nonneg (hA0 k) hmA0) (sq_nonneg _)
      nlinarith
    · have e : ∑ k, p k * (4 * (A k ^ 3 + mA ^ 3)) = 4 * ∑ k, p k * A k ^ 3 + 4 * mA ^ 3 := by
        have : ∀ k, p k * (4 * (A k ^ 3 + mA ^ 3)) = 4 * (p k * A k ^ 3) + 4 * mA ^ 3 * p k := fun k => by ring
        simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum, hp1, mul_one]
      rw [e]; linarith
  have m6 : |m * ∑ k, p k * b k| ≤ mA * ∑ k, p k * B k := by
    rw [abs_mul]; exact mul_le_mul m1 m2 (abs_nonneg _) hmA0
  obtain ⟨x1, y1⟩ := abs_le.mp m3
  obtain ⟨x2, y2⟩ := abs_le.mp m4
  obtain ⟨x3, y3⟩ := abs_le.mp m5
  obtain ⟨x4, y4⟩ := abs_le.mp m6
  rw [abs_le]; constructor <;> linarith

/-- On a way of the length `r` on which each `|h'|` is at most `A`, a part's chance is at most `e^(2 r A)` times that at the start. -/
theorem part_grows {A r : ℝ} (hr : 0 ≤ r) (d1 : ∀ s ∈ Icc 0 r, ∀ k, HasDerivAt (h k) (h1 k s) s) (hA : ∀ s ∈ Icc 0 r, ∀ k, |h1 k s| ≤ A) (k : κ) :
    part h r k ≤ exp (2 * r * A) * part h 0 k := by
  have m0 : (0 : ℝ) ∈ Icc 0 r := left_mem_Icc.mpr hr
  have mr : r ∈ Icc 0 r := right_mem_Icc.mpr hr
  have move (j : κ) : |h j r - h j 0| ≤ A * r := by
    have := (convex_Icc 0 r).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (fun s hs => (d1 s hs j).hasDerivWithinAt)
      (fun s hs => hA s hs j) m0 mr
    simpa [abs_of_nonneg hr] using this
  have low : exp (-(r * A)) * ∑ j, exp (h j 0) ≤ ∑ j, exp (h j r) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [← exp_add]; exact exp_le_exp.mpr (by have := (abs_le.mp (move j)).1; linarith)
  have high : exp (h k r) ≤ exp (r * A) * exp (h k 0) := by
    rw [← exp_add]; exact exp_le_exp.mpr (by have := (abs_le.mp (move k)).2; linarith)
  have p0 := whole_pos h 0
  have e : exp (2 * r * A) * part h 0 k = exp (r * A) * exp (h k 0) / (exp (-(r * A)) * ∑ j, exp (h j 0)) := by
    unfold part
    rw [exp_neg, show 2 * r * A = r * A + r * A by ring, exp_add]; field_simp
  rw [e]
  exact div_le_div₀ (by positivity) high (mul_pos (exp_pos _) p0) low

/-! ## The three laws -/

/-- **1.** The normal law, `log Φ(-y)` with `l = hazN y` (`z = -y`): its second derivative is `-l (l - y)`, between -1 and 0, and the
third is `Θ`, above 0 and below 5/3. (The page has the wider `|Θ| < 5/3`.) -/
theorem normal_third (y : ℝ) : -1 < -(hazN y * (hazN y - y)) ∧ -(hazN y * (hazN y - y)) < 0 ∧
    0 < hazN y * ((hazN y - y) ^ 2 + hazN y * (hazN y - y) - 1) ∧ hazN y * ((hazN y - y) ^ 2 + hazN y * (hazN y - y) - 1) < 5 / 3 := by
  obtain ⟨s0, s1⟩ := hazN_slope y
  have hH := hazN_pos y
  have ho : 0 < hazN y - y := sub_pos.mpr (lt_hazN y)
  refine ⟨by linarith, by linarith, hazN_bend y, ?_⟩
  -- at 0 the hazard is `√(2 / π)`, below 0.8
  have h0 : hazN 0 < 4 / 5 := by
    have e1 : allArea = 2 * area 0 := by have := area_neg 0; rw [neg_zero] at this; linarith
    have e2 : area 0 = √(2 * π) / 2 := by rw [allArea_eq] at e1; linarith
    have e3 : hazN 0 = 2 / √(2 * π) := by
      rw [hazN, tailN, e1, e2, bell]; norm_num; ring
    rw [e3, div_lt_iff₀ (by positivity)]
    have h1 : (5 / 2 : ℝ) < √(2 * π) := by
      rw [lt_sqrt (by norm_num)]; have := pi_gt_d2; norm_num at this ⊢; linarith
    linarith
  have key : hazN y * ((hazN y - y) ^ 2 + hazN y * (hazN y - y) - 1) < hazN y * (hazN y - y) ^ 2 := by nlinarith
  refine key.trans_le ?_
  rcases le_or_gt 0 y with hy | hy
  · -- the mean of what is left falls with `y`
    have hanti : AntitoneOn (fun y => hazN y - y) (Icc 0 y) :=
      antitoneOn_of_hasDerivWithinAt_nonpos (f' := fun y => hazN y * (hazN y - y) - 1) (convex_Icc 0 y)
        (fun x _ => ((hasDeriv_hazN x).sub (hasDerivAt_id x)).continuousAt.continuousWithinAt)
        (fun x _ => ((hasDeriv_hazN x).sub (hasDerivAt_id x)).hasDerivWithinAt) fun x _ => by linarith [(hazN_slope x).2]
    have h1 := hanti (left_mem_Icc.mpr hy) (right_mem_Icc.mpr hy) hy
    simp only [sub_zero] at h1
    nlinarith
  · -- `z = -y > 0`: three terms
    set z := -y with hz
    have hz0 : 0 < z := by rw [hz]; linarith
    have l1 : hazN y < 4 / 5 := (hazN_mono hy).trans h0
    -- `l ≤ 2 φ(z)`
    have l2 : hazN y ≤ 4 / 5 * exp (-z ^ 2 / 2) := by
      have a1 : area 0 ≤ tailN y := by
        have := area_neg y; rw [tailN, ← this]; exact area_strictMono.monotone (by linarith)
      have a2 : hazN 0 = 1 / area 0 := by
        have := area_neg 0; rw [neg_zero] at this
        rw [hazN, tailN, ← this, bell]; norm_num
      have a3 : hazN y ≤ bell y / area 0 := div_le_div_of_nonneg_left (bell_pos y).le (area_pos 0) a1
      have a4 : bell y / area 0 = hazN 0 * bell y := by rw [a2]; ring
      rw [a4] at a3
      have a5 : bell y = exp (-z ^ 2 / 2) := by rw [bell, hz, neg_sq]
      rw [a5] at a3
      exact a3.trans (mul_le_mul_of_nonneg_right h0.le (exp_pos _).le)
    set E := exp (-z ^ 2 / 2) with hE
    have hE0 : 0 < E := exp_pos _
    have hE1 : E ≤ 1 := exp_le_one_iff.mpr (by nlinarith [sq_nonneg z])
    have e27 : (2.7182818283 : ℝ) < exp 1 := exp_one_gt_d9
    -- `z² e^(-z²/2) ≤ 2 / e` and `z² e^(-2 z²) ≤ 1 / (2 e)`
    have x1 : z ^ 2 * E ≤ 2 / exp 1 := by
      have := add_one_le_exp (z ^ 2 / 2 - 1)
      rw [sub_add_cancel, exp_sub] at this
      have e1 : exp (z ^ 2 / 2) * E = 1 := by rw [hE, ← exp_add]; ring_nf; exact exp_zero
      have h5 := mul_le_mul_of_nonneg_right this hE0.le
      have h6 : exp (z ^ 2 / 2) / exp 1 * E = 1 / exp 1 := by rw [div_mul_eq_mul_div, e1]
      rw [h6, le_div_iff₀ (exp_pos _)] at h5
      rw [le_div_iff₀ (exp_pos _)]; linarith
    have x2 : (z * E ^ 2) ^ 2 ≤ 1 / (2 * exp 1) := by
      have := add_one_le_exp (2 * z ^ 2 - 1)
      rw [sub_add_cancel, exp_sub] at this
      have e1 : exp (2 * z ^ 2) * (E ^ 2) ^ 2 = 1 := by rw [hE, ← exp_natCast_mul, ← exp_natCast_mul, ← exp_add]; push_cast; ring_nf; exact exp_zero
      have h5 := mul_le_mul_of_nonneg_right this (sq_nonneg (E ^ 2))
      have h6 : exp (2 * z ^ 2) / exp 1 * (E ^ 2) ^ 2 = 1 / exp 1 := by rw [div_mul_eq_mul_div, e1]
      rw [h6, le_div_iff₀ (exp_pos _)] at h5
      rw [le_div_iff₀ (by positivity)]; linarith
    have x3 : z * E ^ 2 ≤ 43 / 100 := by
      have : 1 / (2 * exp 1) ≤ (43 / 100) ^ 2 := by rw [div_le_iff₀ (by positivity)]; nlinarith
      exact abs_le_of_sq_le_sq' (x2.trans this) (by norm_num) |>.2
    have x4 : z ^ 2 * E ≤ 74 / 100 := x1.trans (by rw [div_le_iff₀ (exp_pos _)]; nlinarith)
    have e : hazN y - y = hazN y + z := by rw [hz]; ring
    rw [e]
    set l := hazN y
    have t1 : l ^ 3 ≤ (4 / 5) ^ 3 := pow_le_pow_left₀ hH.le l1.le 3
    have t2 : z * l ^ 2 ≤ (4 / 5) ^ 2 * (z * E ^ 2) := by
      have := pow_le_pow_left₀ hH.le l2 2
      nlinarith
    have t3 : z ^ 2 * l ≤ 4 / 5 * (z ^ 2 * E) := by nlinarith [sq_nonneg z]
    have : l * (l + z) ^ 2 = l ^ 3 + 2 * (z * l ^ 2) + z ^ 2 * l := by ring
    rw [this]; norm_num at t1 t2 t3; linarith

/-- **2.** The logistic law, for `G` in `(0, 1)`: `G (1 - G) ≤ 1/4` and `|G (1 - G) (1 - 2 G)| ≤ √3 / 18`. -/
theorem logistic_third {G : ℝ} (h0 : 0 < G) (h1 : G < 1) : 0 < G * (1 - G) ∧ G * (1 - G) ≤ 1 / 4 ∧ |G * (1 - G) * (1 - 2 * G)| ≤ √3 / 18 := by
  refine ⟨mul_pos h0 (sub_pos.mpr h1), by nlinarith [sq_nonneg (1 - 2 * G)], ?_⟩
  have h3 : (√3) ^ 2 = 3 := sq_sqrt (by norm_num)
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  rw [div_pow, h3]
  -- with `v = (1 - 2 G)²`: `v (1 - v)² / 16 ≤ 1 / 108`
  set v := (1 - 2 * G) ^ 2 with hv
  have e : (G * (1 - G) * (1 - 2 * G)) ^ 2 = v * (1 - v) ^ 2 / 16 := by rw [hv]; ring
  have hv1 : v ≤ 1 := by rw [hv]; nlinarith
  have hv0 : 0 ≤ v := sq_nonneg _
  rw [e]
  have : 0 ≤ (1 - 3 * v) ^ 2 * (4 - 3 * v) := mul_nonneg (sq_nonneg _) (by linarith)
  nlinarith

/-- `η = t / (e^t - 1)` and `s = t + η - 1` of the page. -/
noncomputable def eta (t : ℝ) : ℝ := t / (exp t - 1)

noncomputable def ess (t : ℝ) : ℝ := t + eta t - 1

lemma gap_pos {t : ℝ} (ht : 0 < t) : 0 < exp t - 1 := by have := add_one_lt_exp ht.ne'; linarith

/-- **3.** The smallest extreme value law, a unit found failed: `log (1 - e^(-t))` with `t = e^z` has in `z` the derivatives `η`, `-η s` and
`η (s (s + η) - t)`. -/
theorem smallest_derivatives (z : ℝ) : HasDerivAt (fun z => log (1 - exp (-exp z))) (eta (exp z)) z ∧
    HasDerivAt (fun z => eta (exp z)) (-(eta (exp z) * ess (exp z))) z ∧
    HasDerivAt (fun z => -(eta (exp z) * ess (exp z))) (eta (exp z) * (ess (exp z) * (ess (exp z) + eta (exp z)) - exp z)) z := by
  have ht := exp_pos z
  have hg := gap_pos ht
  have he := hasDerivAt_exp z
  have h2 : HasDerivAt (fun z => eta (exp z)) (-(eta (exp z) * ess (exp z))) z := by
    refine (he.div ((he.exp).sub_const 1) hg.ne').congr_deriv ?_
    unfold ess eta; field_simp; ring
  refine ⟨?_, h2, ?_⟩
  · have h0 : 1 - exp (-exp z) ≠ 0 := by
      have : exp (-exp z) < 1 := exp_lt_one_iff.mpr (by linarith)
      linarith
    have h1 : HasDerivAt (fun z => exp (-exp z)) (exp (-exp z) * -exp z) z := he.neg.exp
    refine ((h1.const_sub 1).log h0).congr_deriv ?_
    unfold eta
    rw [exp_neg] at h0 ⊢
    have := exp_pos (exp z)
    field_simp
  · have h3 : HasDerivAt (fun z => ess (exp z)) (exp z + -(eta (exp z) * ess (exp z))) z := (he.add h2).sub_const 1
    exact (h2.mul h3).neg.congr_deriv (by ring)

/-- Their bounds: the second is between `-1/2` and 0, the third between `-0.4` and 1. -/
theorem smallest_third {t : ℝ} (ht : 0 < t) : 0 ≤ eta t * ess t ∧ eta t * ess t ≤ 1 / 2 ∧
    -(4 / 10) < eta t * (ess t * (ess t + eta t) - t) ∧ eta t * (ess t * (ess t + eta t) - t) < 1 := by
  have hg := gap_pos ht
  -- `e^t` from below
  have e5 : 1 + t + t ^ 2 / 2 + t ^ 3 / 6 + t ^ 4 / 24 + t ^ 5 / 120 ≤ exp t := by
    have := Real.sum_le_exp_of_nonneg ht.le 6
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at this
    push_cast at this; norm_num at this; linarith
  have hη : 0 < eta t := div_pos ht hg
  have hη2 : eta t * (exp t - 1) = t := by unfold eta; field_simp
  -- `s` is between `t / 2` and `t / 2 + t² / 12`
  have mono {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (h0 : f 0 = 0) (h : ∀ x, 0 ≤ x → 0 ≤ f' x) : ∀ x, 0 ≤ x → 0 ≤ f x := by
    intro x hx
    have := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ)) (fun y _ => (hf y).continuousAt.continuousWithinAt)
      (fun y _ => (hf y).hasDerivWithinAt) (fun y hy => h y (interior_subset hy)) (Set.mem_Ici.mpr le_rfl) (show x ∈ Ici 0 from hx) hx
    rwa [h0] at this
  have s1 : 0 ≤ 2 + t - (2 - t) * exp t := by
    refine mono (f := fun t => 2 + t - (2 - t) * exp t) (f' := fun t => 1 - (1 - t) * exp t) (fun x => ?_) (by simp) (fun x hx => ?_) t ht.le
    · have h1 := (hasDerivAt_id x).const_add 2
      have h2 := ((hasDerivAt_id x).const_sub 2).mul (hasDerivAt_exp x)
      exact (h1.sub h2).congr_deriv (by simp only [id]; ring)
    · have h1 := add_one_le_exp (-x)
      have h2 := mul_le_mul_of_nonneg_right h1 (exp_pos x).le
      rw [← exp_add, neg_add_cancel, exp_zero] at h2; linarith
  have s2 : 0 ≤ (1 - t / 2 + t ^ 2 / 12) * exp t - (1 + t / 2 + t ^ 2 / 12) := by
    have g2 : ∀ x : ℝ, 0 ≤ x → 0 ≤ (1 / 6 - x / 6 + x ^ 2 / 12) * exp x - 1 / 6 := by
      refine mono (f' := fun x => x ^ 2 / 12 * exp x) (fun x => ?_) (by simp) fun x _ => by positivity
      have h1 : HasDerivAt (fun x : ℝ => 1 / 6 - x / 6 + x ^ 2 / 12) (-(1 / 6) + 2 * x / 12) x := by
        have := (((hasDerivAt_id x).div_const 6).const_sub (1 / 6)).add ((hasDerivAt_pow 2 x).div_const 12)
        exact this.congr_deriv (by push_cast; ring)
      exact ((h1.mul (hasDerivAt_exp x)).sub_const _).congr_deriv (by ring)
    have g1 : ∀ x : ℝ, 0 ≤ x → 0 ≤ (1 / 2 - x / 3 + x ^ 2 / 12) * exp x - 1 / 2 - x / 6 := by
      refine mono (fun x => ?_) (by simp) g2
      have h1 : HasDerivAt (fun x : ℝ => 1 / 2 - x / 3 + x ^ 2 / 12) (-(1 / 3) + 2 * x / 12) x := by
        have := (((hasDerivAt_id x).div_const 3).const_sub (1 / 2)).add ((hasDerivAt_pow 2 x).div_const 12)
        exact this.congr_deriv (by push_cast; ring)
      exact (((h1.mul (hasDerivAt_exp x)).sub_const _).sub ((hasDerivAt_id x).div_const 6)).congr_deriv (by ring)
    refine mono (f := fun t => (1 - t / 2 + t ^ 2 / 12) * exp t - (1 + t / 2 + t ^ 2 / 12)) (fun x => ?_) (by simp) g1 t ht.le
    have h1 : HasDerivAt (fun x : ℝ => 1 - x / 2 + x ^ 2 / 12) (-(1 / 2) + 2 * x / 12) x := by
      have := (((hasDerivAt_id x).div_const 2).const_sub 1).add ((hasDerivAt_pow 2 x).div_const 12)
      exact this.congr_deriv (by push_cast; ring)
    have h2 : HasDerivAt (fun x : ℝ => 1 + x / 2 + x ^ 2 / 12) (1 / 2 + 2 * x / 12) x := by
      have := (((hasDerivAt_id x).div_const 2).const_add 1).add ((hasDerivAt_pow 2 x).div_const 12)
      exact this.congr_deriv (by push_cast; ring)
    exact ((h1.mul (hasDerivAt_exp x)).sub h2).congr_deriv (by ring)
  have hs1 : t / 2 ≤ ess t := by
    unfold ess
    have : 1 - t / 2 ≤ eta t := by unfold eta; rw [le_div_iff₀ hg]; nlinarith
    linarith
  have hs2 : ess t ≤ t / 2 + t ^ 2 / 12 := by
    unfold ess
    have : eta t ≤ 1 - t / 2 + t ^ 2 / 12 := by unfold eta; rw [div_le_iff₀ hg]; nlinarith
    linarith
  have hs0 : 0 < ess t := by linarith
  have p2 := pow_pos ht 2; have p3 := pow_pos ht 3; have p4 := pow_pos ht 4; have p5 := pow_pos ht 5; have p6 := pow_pos ht 6
  have hsum : ess t + eta t = 1 - t + 2 * ess t := by unfold ess; ring
  refine ⟨(mul_pos hη hs0).le, ?_, ?_, ?_⟩
  · -- `t s ≤ (e^t - 1) / 2`
    have h1 : t * ess t ≤ (exp t - 1) / 2 := by
      have h2 : t * ess t ≤ t * (t / 2 + t ^ 2 / 12) := mul_le_mul_of_nonneg_left hs2 ht.le
      have h3 : t * (t / 2 + t ^ 2 / 12) ≤ (t + t ^ 2 / 2 + t ^ 3 / 6 + t ^ 4 / 24) / 2 := by
        have : 0 ≤ t * (t ^ 3 - 12 * t + 24) := by
          refine mul_nonneg ht.le ?_
          nlinarith [mul_nonneg ht.le (sq_nonneg (t - 2)), sq_nonneg (t - 2)]
        nlinarith
      linarith
    have : eta t * ess t = t * ess t / (exp t - 1) := by unfold eta; ring
    rw [this, div_le_iff₀ hg]; linarith
  · -- `s + η ≥ 1`, so it is at least `-η t / 2`
    have h1 : t / 2 * 1 ≤ ess t * (ess t + eta t) := mul_le_mul hs1 (by rw [hsum]; linarith) zero_le_one hs0.le
    have h2 : eta t * (-(t / 2)) ≤ eta t * (ess t * (ess t + eta t) - t) := mul_le_mul_of_nonneg_left (by linarith) hη.le
    have h3 : eta t * t < 8 / 10 := by
      have : eta t * t = t ^ 2 / (exp t - 1) := by unfold eta; ring
      rw [this, div_lt_iff₀ hg]
      nlinarith [mul_nonneg ht.le (sq_nonneg (t - 9 / 4)), mul_pos ht p2]
    linarith
  · -- `η ≤ 2 / (2 + t)`
    have q : 0 < t + 2 := by linarith
    have h1 : eta t ≤ 2 / (2 + t) := by
      unfold eta; rw [div_le_div_iff₀ hg (by linarith)]; nlinarith
    have h2 : ess t ≤ t * (t + 1) / (t + 2) := by
      have : t * (t + 1) / (t + 2) = t + 2 / (2 + t) - 1 := by field_simp; ring
      rw [this]; unfold ess; linarith
    have h3 : ess t + eta t ≤ (t ^ 2 + t + 2) / (t + 2) := by
      have : (t ^ 2 + t + 2) / (t + 2) = t + 2 * (2 / (2 + t)) - 1 := by field_simp; ring
      rw [this]; unfold ess; linarith
    have h4 : ess t * (ess t + eta t) - t ≤ t * (t ^ 3 + t ^ 2 - t - 2) / (t + 2) ^ 2 := by
      have h5 := mul_le_mul h2 h3 (by linarith) (by positivity)
      have : t * (t ^ 3 + t ^ 2 - t - 2) / (t + 2) ^ 2 = t * (t + 1) / (t + 2) * ((t ^ 2 + t + 2) / (t + 2)) - t := by field_simp; ring
      rw [this]; linarith
    have h6 := mul_le_mul_of_nonneg_left h4 hη.le
    refine h6.trans_lt ?_
    have : eta t * (t * (t ^ 3 + t ^ 2 - t - 2) / (t + 2) ^ 2) = t ^ 2 * (t ^ 3 + t ^ 2 - t - 2) / ((exp t - 1) * (t + 2) ^ 2) := by unfold eta; field_simp
    rw [this, div_lt_one (by positivity)]
    have h7 : (t + t ^ 2 / 2 + t ^ 3 / 6 + t ^ 4 / 24 + t ^ 5 / 120) * (t + 2) ^ 2 ≤ (exp t - 1) * (t + 2) ^ 2 :=
      mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _)
    refine lt_of_lt_of_le ?_ h7
    -- the page's polynomial, times `t`
    have e : (t + t ^ 2 / 2 + t ^ 3 / 6 + t ^ 4 / 24 + t ^ 5 / 120) * (t + 2) ^ 2 - t ^ 2 * (t ^ 3 + t ^ 2 - t - 2) =
        t * (4 + 8 * t + 14 / 3 * t ^ 2 + 1 / 3 * t ^ 3 - 19 / 30 * t ^ 4 + 3 / 40 * t ^ 5 + 1 / 120 * t ^ 6) := by ring
    have h8 : 0 < 4 + 8 * t + 14 / 3 * t ^ 2 + 1 / 3 * t ^ 3 - 19 / 30 * t ^ 4 + 3 / 40 * t ^ 5 + 1 / 120 * t ^ 6 := by
      have a1 : 0 ≤ 3 / 40 * (t ^ 3 * (t - 2108 / 1000) ^ 2) := by positivity
      have a2 : 0 ≤ 1 / 120 * (t ^ 2 * (t ^ 2 - 2097 / 100) ^ 2) := by positivity
      nlinarith
    have := mul_pos ht h8
    linarith

end Surpyval.OffsetsMixturesThirdRow

#print axioms Surpyval.OffsetsMixturesThirdRow.mix_third
#print axioms Surpyval.OffsetsMixturesThirdRow.mix_third_le
#print axioms Surpyval.OffsetsMixturesThirdRow.part_grows
#print axioms Surpyval.OffsetsMixturesThirdRow.normal_third
#print axioms Surpyval.OffsetsMixturesThirdRow.logistic_third
#print axioms Surpyval.OffsetsMixturesThirdRow.smallest_derivatives
#print axioms Surpyval.OffsetsMixturesThirdRow.smallest_third
