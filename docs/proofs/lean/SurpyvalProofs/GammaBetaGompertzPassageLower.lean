import SurpyvalProofs.GammaBetaGompertzPassageEnds

/-!
# The two inequalities at the lower end

`docs/proofs/gamma_beta_gompertz.rst`, the proof of Theorem 13: (D1) and (D2), first for a range with a finite end, then for one without. The lower end moves down from the upper one.
-/

open Real Set Filter Topology

namespace Surpyval.GammaBetaGompertzPassageLower

open GammaBetaGompertzPassage GammaBetaGompertzPassageEnds

/-- The page's `T(ξ) = 2 (1 + ξ - √(ξ² + 2 ξ))`, the smaller root. -/
noncomputable def root (y : ℝ) : ℝ := 2 * (1 + y - √(y ^ 2 + 2 * y))

lemma root_slope {y : ℝ} (hy : 0 < y) : HasDerivAt root (2 * (1 - (1 + y) / √(y ^ 2 + 2 * y))) y := by
  have q : 0 < y ^ 2 + 2 * y := by positivity
  have h1 : HasDerivAt (fun y : ℝ => y ^ 2 + 2 * y) (2 * y + 2) y := (((hasDerivAt_id y).pow 2).add ((hasDerivAt_id y).const_mul 2)).congr_deriv (by simp only [id]; push_cast; ring)
  refine ((((hasDerivAt_id y).const_add 1).sub (h1.sqrt q.ne')).const_mul 2).congr_deriv ?_
  have := sqrt_pos.2 q
  field_simp; ring

/-- `T` is above 0, falls, and `1 ≤ (1/2 + ξ) T - ξ T'`: the page's `ω ≤ 0`. -/
lemma root_facts {y : ℝ} (hy : 0 < y) : 0 < root y ∧ 2 * (1 - (1 + y) / √(y ^ 2 + 2 * y)) < 0 ∧ 1 ≤ (1 / 2 + y) * root y - y * (2 * (1 - (1 + y) / √(y ^ 2 + 2 * y))) := by
  have q : 0 < y ^ 2 + 2 * y := by positivity
  set s := √(y ^ 2 + 2 * y) with hs
  have s0 : 0 < s := sqrt_pos.2 q
  have s2 : s ^ 2 = y ^ 2 + 2 * y := sq_sqrt q.le
  have s1 : s < 1 + y := by nlinarith
  have s3 : 2 * y ^ 2 + 3 * y ≤ (1 + 2 * y) * s := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, s2]; nlinarith
  refine ⟨by unfold root; rw [← hs]; linarith, ?_, ?_⟩
  · have : 1 < (1 + y) / s := by rw [lt_div_iff₀ s0]; linarith
    linarith
  · unfold root; rw [← hs]
    have e : (1 / 2 + y) * (2 * (1 + y - s)) - y * (2 * (1 - (1 + y) / s)) - 1 = (y * ((1 + 2 * y) * s - (2 * y ^ 2 + 3 * y))) / s := by
      field_simp
      linear_combination (-(1 + 2 * y)) * s2
    have : 0 ≤ (y * ((1 + 2 * y) * s - (2 * y ^ 2 + 3 * y))) / s := div_nonneg (mul_nonneg hy.le (by linarith)) s0.le
    linarith

/-- Up to that root `1 - 2 (1 + ξ) y + y² ≥ 0`. -/
lemma root_quadratic {y z : ℝ} (hy : 0 < y) (hz : z ≤ root y / 2) : 0 ≤ 1 - 2 * (1 + y) * z + z ^ 2 := by
  have q : 0 < y ^ 2 + 2 * y := by positivity
  set s := √(y ^ 2 + 2 * y) with hs
  have s0 : 0 < s := sqrt_pos.2 q
  have s2 : s ^ 2 = y ^ 2 + 2 * y := sq_sqrt q.le
  unfold root at hz; rw [← hs] at hz
  have h1 : s ≤ 1 + y - z := by linarith
  nlinarith [mul_self_le_mul_self s0.le h1]

section

variable {v h : ℝ} (hv : 0 < v) (hh : 0 < h) {a b : ℝ} (ha : 0 < a) (hab : a < b)

include hv hh ha hab

/-- **(D1)** of the proof of Theorem 13 in gamma_beta_gompertz.rst: `(m - a) (1 / ρ - 1 / 2 a) ≤ 1`, with `f` at `a`. -/
theorem end_down_one : ((pasUp v h b - pasUp v h a) - a * (pas v h b - pas v h a)) * (pasDens v h a - (pas v h b - pas v h a) / (2 * a)) ≤ (pas v h b - pas v h a) ^ 2 := by
  have p : ∀ t ∈ Icc (-b) (-a), 0 < -t := fun t ht => by linarith [ht.2]
  have flip : ∀ {G G' : ℝ → ℝ} {t : ℝ}, HasDerivAt G (G' (-t)) (-t) → HasDerivAt (fun t => G (-t)) (-G' (-t)) t := fun {G G' t} hG => (hG.comp t (hasDerivAt_neg t)).congr_deriv (by ring)
  have res := outrun (s := -b) (z := -a) (F := fun t => pas v h b - pas v h (-t)) (I := fun t => (pasUp v h b - pasUp v h (-t)) - (-t) * (pas v h b - pas v h (-t))) (g := fun t => pasDens v h (-t) - (pas v h b - pas v h (-t)) / (2 * -t)) (F' := fun t => pasDens v h (-t)) (I' := fun t => pas v h b - pas v h (-t))
    (g' := fun t => -(pasDens v h (-t) * (h ^ 2 / (2 * (-t) ^ 2) - v ^ 2 / 2 - 3 / (2 * -t))) - (pasDens v h (-t) / (2 * -t) + (pas v h b - pas v h (-t)) / (2 * (-t) ^ 2))) (by linarith) (fun t ht => ?_) (fun t ht => ?_) (fun t ht => ?_) (by simp) (by simp) (fun t ht => ?_) (fun t ht => ?_) ?_ (fun t ht hg => ?_)
  · simpa only [neg_neg] using res
  · exact ((flip (slope_age hv hh (p t ht)).1).const_sub _).congr_deriv (by ring)
  · obtain ⟨d1, d2, -⟩ := slope_age hv hh (p t ht)
    refine (((flip (G' := fun x => x * pasDens v h x) d2).const_sub (pasUp v h b)).sub ((hasDerivAt_neg t).mul ((flip d1).const_sub (pas v h b)))).congr_deriv ?_
    ring
  · have t0 := p t ht
    have t1 : 2 * -t ≠ 0 := by linarith
    refine ((flip (G' := fun x => pasDens v h x * (h ^ 2 / (2 * x ^ 2) - v ^ 2 / 2 - 3 / (2 * x))) (slope_dens t0)).sub (((flip (slope_age hv hh t0).1).const_sub (pas v h b)).div ((hasDerivAt_neg t).const_mul 2) t1)).congr_deriv ?_
    have : t ≠ 0 := by linarith
    field_simp; ring
  · exact sub_pos.2 (pas_lt hv hh (by linarith [ht.2]) (by linarith [ht.1]))
  · rcases eq_or_lt_of_le ht.1 with h' | h'
    · rw [← h', neg_neg, sub_self]
    · exact (sub_pos.2 (pas_lt hv hh (by linarith [ht.2]) (by linarith))).le
  · simpa using pasDens_pos hh (ha.trans hab)
  · obtain ⟨x, rfl⟩ : ∃ x, t = -x := ⟨-t, by ring⟩
    simp only [neg_neg] at *
    have x0 : 0 < x := by linarith [ht.2]
    have xb : x < b := by linarith [ht.1]
    have hF := sub_pos.2 (pas_lt hv hh x0 xb)
    have hf := pasDens_pos (v := v) hh x0
    set F := pas v h b - pas v h x with hFd
    set f := pasDens v h x with hfd
    -- the quadratic, with `D = 1 / x + d`
    have q : 0 ≤ f ^ 2 - F * f * (1 / x + (v ^ 2 / 2 - h ^ 2 / (2 * x ^ 2))) + F ^ 2 / (4 * x ^ 2) := by
      rcases le_or_gt (v ^ 2 / 2 - h ^ 2 / (2 * x ^ 2)) 0 with hd | hd
      · exact quadratic hf hF x0 fun h => absurd h (by linarith)
      · -- `ξ` on the way up from `x`
        set ξ : ℝ → ℝ := fun z => v ^ 2 * z / 2 - h ^ 2 / (2 * z) with hξ
        have rise : ∀ z, x ≤ z → ξ x ≤ ξ z := fun z hz => by
          have h1 : h ^ 2 / (2 * z) ≤ h ^ 2 / (2 * x) := div_le_div_of_nonneg_left (sq_nonneg h) (by linarith) (by linarith)
          have h2 := mul_le_mul_of_nonneg_left hz (sq_nonneg v)
          simp only [hξ]; linarith
        have ex : ξ x = x * (v ^ 2 / 2 - h ^ 2 / (2 * x ^ 2)) := by simp only [hξ]; field_simp
        have xx : 0 < ξ x := by rw [ex]; exact mul_pos x0 hd
        have dX : ∀ z ∈ Icc x b, HasDerivAt (fun z => -(z * pasDens v h z * root (ξ z))) (pasDens v h z * ((1 / 2 + ξ z) * root (ξ z) - (v ^ 2 * z / 2 + h ^ 2 / (2 * z)) * (2 * (1 - (1 + ξ z) / √(ξ z ^ 2 + 2 * ξ z))))) z := fun z hz => by
          have z0 : 0 < z := x0.trans_le hz.1
          have hz' := xx.trans_le (rise z hz.1)
          have d1 : HasDerivAt ξ (v ^ 2 / 2 + h ^ 2 / (2 * z ^ 2)) z := by
            refine ((((hasDerivAt_id z).const_mul (v ^ 2)).div_const 2).sub ((hasDerivAt_const z (h ^ 2)).div ((hasDerivAt_id z).const_mul 2) (by simp only [id]; positivity))).congr_deriv ?_
            simp only [id]; field_simp; ring
          refine ((slope_first z0).mul ((root_slope hz').comp z d1)).neg.congr_deriv ?_
          have e : ξ z = v ^ 2 * z / 2 - h ^ 2 / (2 * z) := rfl
          simp only [Function.comp]
          generalize root (ξ z) = R
          generalize (1 + ξ z) / √(ξ z ^ 2 + 2 * ξ z) = W
          rw [e]; field_simp; ring
        have c := carried hv hh x0 xb.le (c := 1) dX fun z hz => by
          have z0 : 0 < z := x0.trans_le hz.1
          have hz' := xx.trans_le (rise z hz.1)
          obtain ⟨r1, r2, r3⟩ := root_facts hz'
          rw [one_mul]
          refine le_mul_of_one_le_right (pasDens_pos hh z0).le ?_
          have big : ξ z ≤ v ^ 2 * z / 2 + h ^ 2 / (2 * z) := by
            have : 0 ≤ h ^ 2 / (2 * z) := by positivity
            simp only [hξ]; linarith
          have := mul_le_mul_of_nonpos_right big r2.le
          linarith
        have r1 := (root_facts (xx.trans_le (rise b xb.le))).1
        have b0 : 0 < b := ha.trans hab
        have fb := mul_pos (mul_pos b0 (pasDens_pos (v := v) hh b0)) r1
        rw [one_mul, ← hFd, ← hfd] at c
        have c1 : F ≤ x * f * root (ξ x) := by linarith
        have h1 : F / (2 * (x * f)) ≤ root (ξ x) / 2 := by rw [div_le_div_iff₀ (by positivity) two_pos]; linarith
        have h2 := root_quadratic xx h1
        have h3 := mul_nonneg h2 (sq_nonneg f)
        rw [ex] at h3
        refine h3.trans (le_of_eq ?_)
        field_simp; ring
    have e : 2 * F * f * (f - F / (2 * x)) - F ^ 2 * (-(f * (h ^ 2 / (2 * x ^ 2) - v ^ 2 / 2 - 3 / (2 * x))) - (f / (2 * x) + F / (2 * x ^ 2))) - F * (f - F / (2 * x)) ^ 2 = F * (f ^ 2 - F * f * (1 / x + (v ^ 2 / 2 - h ^ 2 / (2 * x ^ 2))) + F ^ 2 / (4 * x ^ 2)) := by field_simp; ring
    have := mul_nonneg hF.le q
    linarith

/-- **(D2)** of the proof of Theorem 13 in gamma_beta_gompertz.rst: `(1 / a - κ) (a² / ρ + a / 2) ≤ 1`, with `f` at `a`. -/
theorem end_down_two : ((pas v h b - pas v h a) / a - (pasDown v h b - pasDown v h a)) * (a ^ 2 * pasDens v h a + a * (pas v h b - pas v h a) / 2) ≤ (pas v h b - pas v h a) ^ 2 := by
  have p : ∀ t ∈ Icc (-b) (-a), 0 < -t := fun t ht => by linarith [ht.2]
  have flip : ∀ {G G' : ℝ → ℝ} {t : ℝ}, HasDerivAt G (G' (-t)) (-t) → HasDerivAt (fun t => G (-t)) (-G' (-t)) t := fun {G G' t} hG => (hG.comp t (hasDerivAt_neg t)).congr_deriv (by ring)
  have res := outrun (s := -b) (z := -a) (F := fun t => pas v h b - pas v h (-t)) (I := fun t => (pas v h b - pas v h (-t)) / (-t) - (pasDown v h b - pasDown v h (-t))) (g := fun t => (-t) ^ 2 * pasDens v h (-t) + (-t) * (pas v h b - pas v h (-t)) / 2) (F' := fun t => pasDens v h (-t)) (I' := fun t => (pas v h b - pas v h (-t)) / (-t) ^ 2)
    (g' := fun t => -(pasDens v h (-t) * (h ^ 2 / 2 - v ^ 2 * (-t) ^ 2 / 2 + (-t) / 2)) + (-(pas v h b - pas v h (-t)) + (-t) * pasDens v h (-t)) / 2) (by linarith) (fun t ht => ?_) (fun t ht => ?_) (fun t ht => ?_) (by simp) (by simp) (fun t ht => ?_) (fun t ht => ?_) ?_ (fun t ht hg => ?_)
  · simpa only [neg_neg] using res
  · exact ((flip (slope_age hv hh (p t ht)).1).const_sub _).congr_deriv (by ring)
  · have t0 := p t ht
    have t1 : -t ≠ 0 := t0.ne'
    have : t ≠ 0 := by linarith
    obtain ⟨d1, -, d3, -⟩ := slope_age hv hh t0
    refine (((((flip d1).const_sub (pas v h b))).div (hasDerivAt_neg t) t1).sub ((flip (G' := fun x => pasDens v h x / x) d3).const_sub (pasDown v h b))).congr_deriv ?_
    field_simp; ring
  · have t0 := p t ht
    refine ((flip (G := fun x => x ^ 2 * pasDens v h x) (G' := fun x => pasDens v h x * (h ^ 2 / 2 - v ^ 2 * x ^ 2 / 2 + x / 2)) (slope_second t0)).add (((hasDerivAt_neg t).mul ((flip (slope_age hv hh t0).1).const_sub (pas v h b))).div_const 2)).congr_deriv ?_
    ring
  · exact sub_pos.2 (pas_lt hv hh (by linarith [ht.2]) (by linarith [ht.1]))
  · have t0 := p t ht
    rcases eq_or_lt_of_le ht.1 with h' | h'
    · rw [← h', neg_neg, sub_self, zero_div]
    · exact (div_pos (sub_pos.2 (pas_lt hv hh t0 (by linarith))) (pow_pos t0 2)).le
  · have := pasDens_pos (v := v) hh (ha.trans hab)
    have := ha.trans hab
    simp only [neg_neg, sub_self, mul_zero, zero_div, add_zero]; positivity
  · obtain ⟨x, rfl⟩ : ∃ x, t = -x := ⟨-t, by ring⟩
    simp only [neg_neg] at *
    have x0 : 0 < x := by linarith [ht.2]
    have xb : x < b := by linarith [ht.1]
    have hF := sub_pos.2 (pas_lt hv hh x0 xb)
    have hf := pasDens_pos (v := v) hh x0
    set F := pas v h b - pas v h x with hFd
    set f := pasDens v h x with hfd
    have q := quadratic (D := v ^ 2 / 2 - h ^ 2 / (2 * x ^ 2)) hf hF x0 fun hD => by
      have c := carried hv hh x0 xb.le (c := 1 / 2 + v ^ 2 * x / 2 - h ^ 2 / (2 * x)) (X := fun x => -(x * pasDens v h x)) (fun z hz => (slope_first (x0.trans_le hz.1)).neg) fun z hz => by
        have z0 : 0 < z := x0.trans_le hz.1
        rw [← mul_neg, mul_comm]; refine mul_le_mul_of_nonneg_left ?_ (pasDens_pos hh z0).le
        have h1 : h ^ 2 / (2 * z) ≤ h ^ 2 / (2 * x) := div_le_div_of_nonneg_left (sq_nonneg h) (by linarith) (by linarith [hz.1])
        have h2 := mul_le_mul_of_nonneg_left hz.1 (sq_nonneg v)
        linarith
      have b0 : 0 < b := ha.trans hab
      have fb := mul_pos b0 (pasDens_pos (v := v) hh b0)
      have e : (1 / 2 + v ^ 2 * x / 2 - h ^ 2 / (2 * x)) * F = x * (F * (v ^ 2 / 2 - h ^ 2 / (2 * x ^ 2))) + F / 2 := by field_simp; ring
      rw [← hFd, e, ← hfd] at c
      have : x * (F * (v ^ 2 / 2 - h ^ 2 / (2 * x ^ 2))) ≤ x * f := by linarith
      exact le_of_mul_le_mul_left this x0
    have e : 2 * F * f * (x ^ 2 * f + x * F / 2) - F ^ 2 * (-(f * (h ^ 2 / 2 - v ^ 2 * x ^ 2 / 2 + x / 2)) + (-F + x * f) / 2) - F / x ^ 2 * (x ^ 2 * f + x * F / 2) ^ 2 = x ^ 2 * F * (f ^ 2 - F * f * (v ^ 2 / 2 - h ^ 2 / (2 * x ^ 2)) + F ^ 2 / (4 * x ^ 2)) := by field_simp; ring
    have := mul_nonneg (mul_pos (pow_pos x0 2) hF).le q
    linarith

end

/-- (D1) and (D2) for a range without an end. -/
theorem end_down_open {v h : ℝ} (hv : 0 < v) (hh : 0 < h) {a : ℝ} (ha : 0 < a) :
    ((h / v - pasUp v h a) - a * (1 - pas v h a)) * (pasDens v h a - (1 - pas v h a) / (2 * a)) ≤ (1 - pas v h a) ^ 2 ∧
      ((1 - pas v h a) / a - ((1 + v * h) / h ^ 2 - pasDown v h a)) * (a ^ 2 * pasDens v h a + a * (1 - pas v h a) / 2) ≤ (1 - pas v h a) ^ 2 := by
  obtain ⟨t0, t1, t2, -⟩ := at_infinity hv hh
  have F := t0.sub_const (pas v h a)
  constructor
  · refine le_of_tendsto_of_tendsto (((t1.sub_const (pasUp v h a)).sub (F.const_mul a)).mul ((F.div_const (2 * a)).const_sub (pasDens v h a))) (F.pow 2) ?_
    filter_upwards [eventually_gt_atTop a] with b hb using end_down_one hv hh ha hb
  · refine le_of_tendsto_of_tendsto (((F.div_const a).sub (t2.sub_const (pasDown v h a))).mul (((F.const_mul a).div_const 2).const_add (a ^ 2 * pasDens v h a))) (F.pow 2) ?_
    filter_upwards [eventually_gt_atTop a] with b hb using end_down_two hv hh ha hb

end Surpyval.GammaBetaGompertzPassageLower
