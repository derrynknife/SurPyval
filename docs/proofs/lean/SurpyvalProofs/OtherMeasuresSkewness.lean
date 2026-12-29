import Mathlib

/-!
# A bent scale makes a law more skewed

Lemma B of other_measures.rst (van Zwet): if `k` is increasing and convex and not a straight line, `k X` is more skewed than `X`. The proof here is
shorter than the page's, and needs no distribution functions. With equal means and variances `k x - x` changes its sign at two places `c1 < c2`, and
`k³ - x³` less a mix of `k² - x²` and `k - x` is the integral of `3 (t - c1) (t - c2)` from `x` to `k`, which is never below 0.
-/

open MeasureTheory Set Real

namespace Surpyval.OtherMeasuresSkewness

variable {P : Measure ℝ} {I : Set ℝ} {k : ℝ → ℝ}

/-- A function that is never below 0 and has the mean 0 is 0. -/
lemma zero_of_mean {f : ℝ → ℝ} (hf : Integrable f P) (h0 : ∀ᵐ x ∂P, 0 ≤ f x) (h : ∫ x, f x ∂P = 0) : ∀ᵐ x ∂P, f x = 0 :=
  (integral_eq_zero_iff_of_nonneg_ae h0 hf).1 h

/-- What is known of the two moments. -/
structure Matched (P : Measure ℝ) (k : ℝ → ℝ) : Prop where
  x1 : Integrable (fun x => x) P
  x2 : Integrable (fun x => x ^ 2) P
  x3 : Integrable (fun x => x ^ 3) P
  k1 : Integrable k P
  k2 : Integrable (fun x => k x ^ 2) P
  k3 : Integrable (fun x => k x ^ 3) P
  mean : ∫ x, k x ∂P = ∫ x, x ∂P
  square : ∫ x, k x ^ 2 ∂P = ∫ x, x ^ 2 ∂P

lemma Matched.d1 (h : Matched P k) : Integrable (fun x => k x - x) P := h.k1.sub h.x1
lemma Matched.d2 (h : Matched P k) : Integrable (fun x => k x ^ 2 - x ^ 2) P := h.k2.sub h.x2
lemma Matched.d3 (h : Matched P k) : Integrable (fun x => k x ^ 3 - x ^ 3) P := h.k3.sub h.x3

/-- One change of sign cannot be: a mix of the two equations. -/
lemma Matched.not_one (h : Matched P k) (hne : ¬∀ᵐ x ∂P, k x = x) (hno : ∀ c, ∀ᵐ x ∂P, x ≠ c) (c s : ℝ)
    (h0 : ∀ᵐ x ∂P, x ≠ c → 0 ≤ s * ((k x - x) * (k x + x - 2 * c)) ∧ (k x ≠ x → s * ((k x - x) * (k x + x - 2 * c)) ≠ 0)) : False := by
  have hi : Integrable (fun x => s * ((k x - x) * (k x + x - 2 * c))) P := by
    have := ((h.d2.sub (h.d1.const_mul (2 * c))).const_mul s)
    refine this.congr (ae_of_all _ fun x => ?_)
    change s * ((k x ^ 2 - x ^ 2) - 2 * c * (k x - x)) = _; ring
  have hv : ∫ x, s * ((k x - x) * (k x + x - 2 * c)) ∂P = 0 := by
    have e : ∀ x, s * ((k x - x) * (k x + x - 2 * c)) = s * ((k x ^ 2 - x ^ 2) - 2 * c * (k x - x)) := fun x => by ring
    simp only [e]
    rw [integral_const_mul, integral_sub h.d2 (h.d1.const_mul _), integral_const_mul, integral_sub h.k2 h.x2,
      integral_sub h.k1 h.x1, h.mean, h.square]
    ring
  have hz := zero_of_mean hi (by filter_upwards [h0, hno c] with x hx hc using (hx hc).1) hv
  apply hne
  filter_upwards [h0, hno c, hz] with x hx hc h1
  by_contra hk
  exact (hx hc).2 hk h1

/-- **The third moments**, for equal means and equal squares. -/
lemma Matched.third_lt [IsProbabilityMeasure P] (h : Matched P k) (hI : ∀ᵐ x ∂P, x ∈ I) (hk : ConvexOn ℝ I k) (hm : MonotoneOn k I)
    (hne : ¬∀ᵐ x ∂P, k x = x) (hno : ∀ c, ∀ᵐ x ∂P, x ≠ c) : ∫ x, x ^ 3 ∂P < ∫ x, k x ^ 3 ∂P := by
  set N := {x ∈ I | k x < x} with hN
  have hconv : Convex ℝ N := by
    have h1 : ConvexOn ℝ I fun x => k x - x := hk.sub (concaveOn_id hk.1)
    have := h1.convex_lt 0
    convert this using 1
    ext x; simp only [hN, mem_ofPred_eq, sub_neg]
  have ord := hconv.ordConnected
  have out : ∀ x ∈ I, x ∉ N → x ≤ k x := fun x hx hn => not_lt.1 fun hlt => hn ⟨hx, hlt⟩
  -- it is below somewhere
  obtain ⟨n0, hn0⟩ : N.Nonempty := by
    by_contra hemp
    rw [not_nonempty_iff_eq_empty] at hemp
    have h0 : ∀ᵐ x ∂P, 0 ≤ k x - x := by
      filter_upwards [hI] with x hx
      exact sub_nonneg.2 (out x hx (by rw [hemp]; exact notMem_empty x))
    have := zero_of_mean h.d1 h0 (by rw [integral_sub h.k1 h.x1, h.mean, sub_self])
    exact hne (by filter_upwards [this] with x hx; exact sub_eq_zero.1 hx)
  by_cases hA : ∃ a ∈ I, a ∉ N ∧ a < n0
  · obtain ⟨a, haI, haN, ha⟩ := hA
    have lowb : ∀ m ∈ N, a < m := fun m hmN => by
      by_contra hle
      exact haN (ord.out hmN hn0 ⟨not_lt.1 hle, ha.le⟩)
    have hbelow : BddBelow N := ⟨a, fun m hmN => (lowb m hmN).le⟩
    set c1 := sInf N with hc1
    have ac1 : a ≤ c1 := le_csInf ⟨n0, hn0⟩ fun m hmN => (lowb m hmN).le
    have left_out : ∀ x, x < c1 → x ∉ N := fun x hx hxN => absurd (csInf_le hbelow hxN) (not_le.2 hx)
    -- to the left of `c1` the values are at most `c1`
    have left_le : ∀ x ∈ I, x < c1 → k x ≤ c1 := fun x hx hxc => by
      refine le_of_forall_gt_imp_ge_of_dense fun y hy => ?_
      obtain ⟨m, hmN, hmy⟩ := exists_lt_of_csInf_lt ⟨n0, hn0⟩ hy
      exact ((hm hx hmN.1 (hxc.le.trans (csInf_le hbelow hmN))).trans hmN.2.le).trans hmy.le
    -- and to the right at least `c1`
    have right_ge : ∀ x ∈ I, c1 ≤ x → c1 ≤ k x := fun x hx hxc => by
      refine le_of_forall_lt_imp_le_of_dense fun y hy => ?_
      rcases le_or_gt y a with h1 | h1
      · exact (h1.trans (out a haI haN)).trans (hm haI hx (ac1.trans hxc))
      · have hyI : y ∈ I := hk.1.ordConnected.out haI hn0.1 ⟨h1.le, (hy.trans_le (csInf_le hbelow hn0)).le⟩
        exact (out y hyI (left_out y hy)).trans (hm hyI hx (hy.le.trans hxc))
    by_cases hB : ∃ b ∈ I, b ∉ N ∧ n0 < b
    · obtain ⟨b, hbI, hbN, hb⟩ := hB
      have upb : ∀ m ∈ N, m < b := fun m hmN => by
        by_contra hle
        exact hbN (ord.out hn0 hmN ⟨hb.le, not_lt.1 hle⟩)
      have habove : BddAbove N := ⟨b, fun m hmN => (upb m hmN).le⟩
      set c2 := sSup N with hc2
      have right_out : ∀ x, c2 < x → x ∉ N := fun x hx hxN => absurd (le_csSup habove hxN) (not_le.2 hx)
      have within : ∀ x, c1 < x → x < c2 → x ∈ N := fun x h1 h2 => by
        obtain ⟨m, hmN, h3⟩ := exists_lt_of_csInf_lt ⟨n0, hn0⟩ h1
        obtain ⟨m', hmN', h4⟩ := exists_lt_of_lt_csSup ⟨n0, hn0⟩ h2
        exact ord.out hmN hmN' ⟨h3.le, h4.le⟩
      have c12 : c1 ≤ c2 := (csInf_le hbelow hn0).trans (le_csSup habove hn0)
      -- the integral of `3 (t - c1) (t - c2)`
      let Q : ℝ → ℝ := fun x => (k x - x) * (k x ^ 2 + k x * x + x ^ 2 - 3 / 2 * (c1 + c2) * (k x + x) + 3 * c1 * c2)
      have hQ : ∀ x ∈ I, x ≠ c1 → x ≠ c2 → 0 ≤ Q x ∧ (k x ≠ x → Q x ≠ 0) := fun x hx h1 h2 => by
        have key : ∀ q : ℝ, Q x = (k x - x) * q → ((0 < q ∧ x ≤ k x) ∨ (q < 0 ∧ k x < x)) → 0 ≤ Q x ∧ (k x ≠ x → Q x ≠ 0) := by
          rintro q e (⟨hq, hkx⟩ | ⟨hq, hkx⟩)
          · rw [e]; exact ⟨mul_nonneg (sub_nonneg.2 hkx) hq.le, fun hne' => mul_ne_zero (sub_ne_zero.2 hne') hq.ne'⟩
          · rw [e]; exact ⟨(mul_pos_of_neg_of_neg (sub_neg.2 hkx) hq).le, fun hne' => mul_ne_zero (sub_ne_zero.2 hne') hq.ne⟩
        refine key _ rfl ?_
        rcases lt_or_gt_of_ne h1 with h1 | h1
        · -- both to the left
          left
          have e1 := left_le x hx h1
          refine ⟨?_, out x hx (left_out x h1)⟩
          have u : 0 < c1 - x := sub_pos.2 h1
          have w : 0 ≤ c1 - k x := sub_nonneg.2 e1
          have d : 0 ≤ c2 - c1 := sub_nonneg.2 c12
          have : k x ^ 2 + k x * x + x ^ 2 - 3 / 2 * (c1 + c2) * (k x + x) + 3 * c1 * c2 =
              (c1 - x) ^ 2 + (c1 - x) * (c1 - k x) + (c1 - k x) ^ 2 + 3 / 2 * (c2 - c1) * ((c1 - x) + (c1 - k x)) := by ring
          rw [this]; positivity
        · rcases lt_or_gt_of_ne h2 with h2 | h2
          · -- both between
            right
            have hxN := within x h1 h2
            refine ⟨?_, hxN.2⟩
            have e1 := right_ge x hx h1.le
            have u : 0 < x - c1 := sub_pos.2 h1
            have w : 0 ≤ k x - c1 := sub_nonneg.2 e1
            have u' : 0 < c2 - x := sub_pos.2 h2
            have w' : 0 < c2 - k x := by linarith [hxN.2]
            have : k x ^ 2 + k x * x + x ^ 2 - 3 / 2 * (c1 + c2) * (k x + x) + 3 * c1 * c2 =
                -((x - c1) * (c2 - x) + (k x - c1) * (c2 - k x) + 1 / 2 * ((x - c1) * (c2 - k x) + (k x - c1) * (c2 - x))) := by ring
            rw [this, neg_lt_zero]
            have := mul_pos u u'; have := mul_nonneg w w'.le; have := mul_pos u w'; have := mul_nonneg w u'.le
            positivity
          · -- both to the right
            left
            have e1 := out x hx (right_out x h2)
            refine ⟨?_, e1⟩
            have u : 0 < x - c2 := sub_pos.2 h2
            have w : 0 < k x - c2 := by linarith
            have d : 0 ≤ c2 - c1 := sub_nonneg.2 c12
            have : k x ^ 2 + k x * x + x ^ 2 - 3 / 2 * (c1 + c2) * (k x + x) + 3 * c1 * c2 =
                (x - c2) ^ 2 + (x - c2) * (k x - c2) + (k x - c2) ^ 2 + 3 / 2 * (c2 - c1) * ((x - c2) + (k x - c2)) := by ring
            rw [this]; positivity
      have e : ∀ x, Q x = (k x ^ 3 - x ^ 3) - (3 / 2 * (c1 + c2) * (k x ^ 2 - x ^ 2) - 3 * c1 * c2 * (k x - x)) := fun x => by
        simp only [Q]; ring
      have i2 : Integrable (fun x => 3 / 2 * (c1 + c2) * (k x ^ 2 - x ^ 2) - 3 * c1 * c2 * (k x - x)) P :=
        (h.d2.const_mul _).sub (h.d1.const_mul _)
      have hi : Integrable Q P := (h.d3.sub i2).congr (ae_of_all _ fun x => by simp only [Pi.sub_apply, e])
      have hv : ∫ x, Q x ∂P = ∫ x, k x ^ 3 ∂P - ∫ x, x ^ 3 ∂P := by
        simp only [e]
        rw [integral_sub h.d3 i2, integral_sub h.k3 h.x3, integral_sub (h.d2.const_mul _) (h.d1.const_mul _),
          integral_const_mul, integral_const_mul, integral_sub h.k2 h.x2, integral_sub h.k1 h.x1, h.mean, h.square]
        ring
      have h0 : ∀ᵐ x ∂P, 0 ≤ Q x := by
        filter_upwards [hI, hno c1, hno c2] with x hx h1 h2 using (hQ x hx h1 h2).1
      have : 0 < ∫ x, Q x ∂P := by
        refine lt_of_le_of_ne (integral_nonneg_of_ae h0) fun hz => ?_
        have := zero_of_mean hi h0 hz.symm
        apply hne
        filter_upwards [hI, hno c1, hno c2, this] with x hx h1 h2 h3
        by_contra hkx
        exact (hQ x hx h1 h2).2 hkx h3
      linarith
    · -- below from `c1` on
      exfalso
      push Not at hB
      refine h.not_one hne hno c1 (-1) ?_
      filter_upwards [hI] with x hx hxc
      rcases lt_or_gt_of_ne hxc with h1 | h1
      · have e1 := left_le x hx h1
        have e2 := out x hx (left_out x h1)
        constructor
        · nlinarith [mul_nonneg (sub_nonneg.2 e2) (by linarith : 0 ≤ 2 * c1 - (k x + x))]
        · intro hkx
          have : k x + x - 2 * c1 ≠ 0 := by linarith
          exact mul_ne_zero (by norm_num) (mul_ne_zero (sub_ne_zero.2 hkx) this)
      · have hxN : x ∈ N := by
          rcases le_or_gt x n0 with h2 | h2
          · obtain ⟨m, hmN, h3⟩ := exists_lt_of_csInf_lt ⟨n0, hn0⟩ h1
            exact ord.out hmN hn0 ⟨h3.le, h2⟩
          · by_contra hn; exact absurd (hB x hx hn) (not_le.2 h2)
        have e1 := right_ge x hx h1.le
        have e2 := hxN.2
        constructor
        · nlinarith [mul_pos (sub_pos.2 e2) (by linarith : 0 < k x + x - 2 * c1)]
        · intro hkx
          have : k x + x - 2 * c1 ≠ 0 := by linarith
          exact mul_ne_zero (by norm_num) (mul_ne_zero (sub_ne_zero.2 hkx) this)
  · -- below up to `c2`
    exfalso
    push Not at hA
    by_cases hB : ∃ b ∈ I, b ∉ N ∧ n0 < b
    · obtain ⟨b, hbI, hbN, hb⟩ := hB
      have upb : ∀ m ∈ N, m < b := fun m hmN => by
        by_contra hle
        exact hbN (ord.out hn0 hmN ⟨hb.le, not_lt.1 hle⟩)
      have habove : BddAbove N := ⟨b, fun m hmN => (upb m hmN).le⟩
      set c2 := sSup N with hc2
      refine h.not_one hne hno c2 1 ?_
      filter_upwards [hI] with x hx hxc
      rcases lt_or_gt_of_ne hxc with h1 | h1
      · have hxN : x ∈ N := by
          rcases le_or_gt n0 x with h2 | h2
          · obtain ⟨m, hmN, h3⟩ := exists_lt_of_lt_csSup ⟨n0, hn0⟩ h1
            exact ord.out hn0 hmN ⟨h2, h3.le⟩
          · by_contra hn; exact absurd (hA x hx hn) (not_le.2 h2)
        have e2 := hxN.2
        constructor
        · nlinarith [mul_pos (sub_pos.2 e2) (by linarith : 0 < 2 * c2 - (k x + x))]
        · intro hkx
          have : k x + x - 2 * c2 ≠ 0 := by linarith
          exact mul_ne_zero (by norm_num) (mul_ne_zero (sub_ne_zero.2 hkx) this)
      · have e2 := out x hx fun hxN => absurd (le_csSup habove hxN) (not_le.2 h1)
        constructor
        · nlinarith [mul_nonneg (sub_nonneg.2 e2) (by linarith : 0 ≤ k x + x - 2 * c2)]
        · intro hkx
          have : k x + x - 2 * c2 ≠ 0 := by linarith
          exact mul_ne_zero (by norm_num) (mul_ne_zero (sub_ne_zero.2 hkx) this)
    · push Not at hB
      have all : ∀ x ∈ I, x ∈ N := fun x hx => by
        by_contra hn
        rcases lt_trichotomy x n0 with h1 | h1 | h1
        · exact absurd (hA x hx hn) (not_le.2 h1)
        · exact hn (h1 ▸ hn0)
        · exact absurd (hB x hx hn) (not_le.2 h1)
      have h0 : ∀ᵐ x ∂P, 0 ≤ x - k x := by filter_upwards [hI] with x hx using (sub_pos.2 (all x hx).2).le
      have := zero_of_mean (h.x1.sub h.k1) h0 (by simp only [Pi.sub_apply]; rw [integral_sub h.x1 h.k1, h.mean, sub_self])
      exact hne (by filter_upwards [this] with x hx; exact (sub_eq_zero.1 hx).symm)

/-! ## The skewness -/

/-- The mean, the variance and the skewness of `f` of the age. -/
noncomputable def meanOf (P : Measure ℝ) (f : ℝ → ℝ) : ℝ := ∫ x, f x ∂P
noncomputable def varOf (P : Measure ℝ) (f : ℝ → ℝ) : ℝ := ∫ x, (f x - meanOf P f) ^ 2 ∂P
noncomputable def skewOf (P : Measure ℝ) (f : ℝ → ℝ) : ℝ := (∫ x, (f x - meanOf P f) ^ 3 ∂P) / √(varOf P f) ^ 3

/-- Three moments are there. -/
structure Has3 (P : Measure ℝ) (f : ℝ → ℝ) : Prop where
  i1 : Integrable f P
  i2 : Integrable (fun x => f x ^ 2) P
  i3 : Integrable (fun x => f x ^ 3) P

section Prob

variable [IsProbabilityMeasure P] {f : ℝ → ℝ}

lemma Has3.affine (h : Has3 P f) (a b : ℝ) : Has3 P fun x => a + b * f x := by
  refine ⟨(integrable_const a).add (h.i1.const_mul b), ?_, ?_⟩
  · refine ((integrable_const (a ^ 2)).add ((h.i1.const_mul (2 * a * b)).add (h.i2.const_mul (b ^ 2)))).congr (ae_of_all _ fun x => ?_)
    simp only [Pi.add_apply]; ring
  · refine ((integrable_const (a ^ 3)).add ((h.i1.const_mul (3 * a ^ 2 * b)).add ((h.i2.const_mul (3 * a * b ^ 2)).add (h.i3.const_mul (b ^ 3))))).congr
      (ae_of_all _ fun x => ?_)
    simp only [Pi.add_apply]; ring

lemma meanOf_affine (h : Has3 P f) (a b : ℝ) : meanOf P (fun x => a + b * f x) = a + b * meanOf P f := by
  simp only [meanOf]
  rw [integral_add (integrable_const a) (h.i1.const_mul b), integral_const_mul, integral_const, probReal_univ, one_smul]

lemma varOf_affine (h : Has3 P f) (a b : ℝ) : varOf P (fun x => a + b * f x) = b ^ 2 * varOf P f := by
  simp only [varOf, meanOf_affine h]
  rw [← integral_const_mul]
  exact integral_congr_ae (ae_of_all _ fun x => by ring)

/-- A shift and a stretch leave the skewness as it is. -/
lemma skewOf_affine (h : Has3 P f) (a : ℝ) {b : ℝ} (hb : 0 < b) : skewOf P (fun x => a + b * f x) = skewOf P f := by
  have e : ∫ x, (a + b * f x - meanOf P fun x => a + b * f x) ^ 3 ∂P = b ^ 3 * ∫ x, (f x - meanOf P f) ^ 3 ∂P := by
    rw [meanOf_affine h, ← integral_const_mul]
    exact integral_congr_ae (ae_of_all _ fun x => by ring)
  rw [skewOf, e, varOf_affine h, sqrt_mul (sq_nonneg b), sqrt_sq hb.le, mul_pow, skewOf, mul_div_mul_left _ _ (by positivity)]

lemma varOf_eq (h : Has3 P f) : varOf P f = ∫ x, f x ^ 2 ∂P - meanOf P f ^ 2 := by
  have e : ∀ x, (f x - meanOf P f) ^ 2 = f x ^ 2 - (2 * meanOf P f * f x - meanOf P f ^ 2) := fun x => by ring
  simp only [varOf, e]
  have j1 : Integrable (fun x => 2 * meanOf P f * f x - meanOf P f ^ 2) P := (h.i1.const_mul _).sub (integrable_const _)
  rw [integral_sub h.i2 j1, integral_sub (h.i1.const_mul _) (integrable_const _), integral_const_mul,
    integral_const, probReal_univ, one_smul]
  simp only [meanOf]; ring

lemma third_eq (h : Has3 P f) : ∫ x, (f x - meanOf P f) ^ 3 ∂P = ∫ x, f x ^ 3 ∂P - 3 * meanOf P f * ∫ x, f x ^ 2 ∂P + 2 * meanOf P f ^ 3 := by
  have e : ∀ x, (f x - meanOf P f) ^ 3 = f x ^ 3 - (3 * meanOf P f * f x ^ 2 - (3 * meanOf P f ^ 2 * f x - meanOf P f ^ 3)) := fun x => by ring
  simp only [e]
  have j1 : Integrable (fun x => 3 * meanOf P f ^ 2 * f x - meanOf P f ^ 3) P := (h.i1.const_mul _).sub (integrable_const _)
  have j2 : Integrable (fun x => 3 * meanOf P f * f x ^ 2 - (3 * meanOf P f ^ 2 * f x - meanOf P f ^ 3)) P := (h.i2.const_mul _).sub j1
  rw [integral_sub h.i3 j2, integral_sub (h.i2.const_mul _) j1, integral_sub (h.i1.const_mul _) (integrable_const _),
    integral_const_mul, integral_const_mul, integral_const, probReal_univ, one_smul]
  simp only [meanOf]; ring

end Prob

/-- **Lemma B** of other_measures.rst (van Zwet). A law on an interval `I` that has no single value of a chance above 0, and no stretch of `I` of the chance 0 (as one with a density above 0
on `I` and none outside), and a finite third moment. An increasing convex `k` that is not a straight line on `I`, with a finite third moment too: `k X` is more skewed than `X`. -/
theorem skewness_rises [IsProbabilityMeasure P] (hIo : IsOpen I) (hI : ∀ᵐ x ∂P, x ∈ I) (hno : ∀ c, P {c} = 0) (hall : ∀ a ∈ I, ∀ b ∈ I, a < b → P (Ioo a b) ≠ 0)
    (hk : ConvexOn ℝ I k) (hm : MonotoneOn k I) (hline : ¬∃ a b, ∀ x ∈ I, k x = a + b * x) (hx : Has3 P fun x => x) (hkx : Has3 P k) :
    skewOf P (fun x => x) < skewOf P k := by
  have hno' : ∀ c, ∀ᵐ x ∂P, x ≠ c := fun c => by
    rw [ae_iff]; simpa using hno c
  -- where two continuous functions agree but for a chance of 0, they agree
  have dense : ∀ a b, (∀ᵐ x ∂P, k x = a + b * x) → ∀ x ∈ I, k x = a + b * x := by
    intro a b hae x hxI
    by_contra hne
    have hc : ContinuousAt (fun x => k x - (a + b * x)) x :=
      ((hk.continuousOn hIo).continuousAt (hIo.mem_nhds hxI)).sub (by fun_prop)
    have hnear := (hc.eventually_ne (sub_ne_zero.2 hne)).and (hIo.mem_nhds hxI)
    obtain ⟨e, he, hball⟩ := Metric.eventually_nhds_iff_ball.1 hnear
    have b1 : x - e / 2 ∈ Metric.ball x e := by rw [Metric.mem_ball, Real.dist_eq]; rw [show x - e / 2 - x = -(e / 2) by ring, abs_neg, abs_of_pos] <;> linarith
    have b2 : x + e / 2 ∈ Metric.ball x e := by rw [Metric.mem_ball, Real.dist_eq]; rw [show x + e / 2 - x = e / 2 by ring, abs_of_pos] <;> linarith
    refine hall _ (hball _ b1).2 _ (hball _ b2).2 (by linarith) ?_
    refine measure_mono_null (fun y hy => ?_) (ae_iff.1 hae)
    have : y ∈ Metric.ball x e := by
      rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith [hy.1, hy.2]
    exact fun heq => (hball y this).1 (sub_eq_zero.2 heq)
  -- the variances are above 0
  have pos : ∀ {f : ℝ → ℝ}, Has3 P f → (¬∀ᵐ x ∂P, f x = meanOf P f) → 0 < varOf P f := fun {f} hf hn => by
    refine lt_of_le_of_ne (integral_nonneg fun x => sq_nonneg _) fun h0 => hn ?_
    have i : Integrable (fun x => (f x - meanOf P f) ^ 2) P := by
      refine (hf.i2.sub ((hf.i1.const_mul (2 * meanOf P f)).sub (integrable_const (meanOf P f ^ 2)))).congr (ae_of_all _ fun x => ?_)
      simp only [Pi.sub_apply]; ring
    filter_upwards [zero_of_mean i (ae_of_all _ fun x => sq_nonneg _) h0.symm] with x hx
    exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 hx)
  have vx : 0 < varOf P fun x => x := pos hx fun hc => by
    have := (hc.and (hno' (meanOf P fun x => x))).exists
    obtain ⟨x, h1, h2⟩ := this
    exact h2 h1
  have vk : 0 < varOf P k := pos hkx fun hc => hline ⟨meanOf P k, 0, dense _ _ (by filter_upwards [hc] with x hx; rw [hx]; ring)⟩
  -- on the scale on which both have the mean 0 of the age and its variance
  set b := √(varOf P fun x => x) / √(varOf P k) with hb
  have hb0 : 0 < b := div_pos (sqrt_pos.2 vx) (sqrt_pos.2 vk)
  set a := (meanOf P fun x => x) - b * meanOf P k with ha
  have hK := hkx.affine a b
  have m1 : meanOf P (fun x => a + b * k x) = meanOf P fun x => x := by rw [meanOf_affine hkx, ha]; ring
  have v1 : varOf P (fun x => a + b * k x) = varOf P fun x => x := by
    rw [varOf_affine hkx, hb, div_pow, sq_sqrt vx.le, sq_sqrt vk.le]; field_simp
  have match' : Matched P fun x => a + b * k x := by
    refine ⟨hx.i1, hx.i2, hx.i3, hK.i1, hK.i2, hK.i3, m1, ?_⟩
    have e1 := varOf_eq hK
    have e2 := varOf_eq hx
    rw [v1, m1] at e1
    linarith
  have hc' : ConvexOn ℝ I fun x => a + b * k x := by
    have := (hk.smul hb0.le).add_const a
    refine this.congr fun x _ => ?_
    simp only [Pi.add_apply, smul_eq_mul]; ring
  have hm' : MonotoneOn (fun x => a + b * k x) I := fun x hx y hy hxy => by
    have := mul_le_mul_of_nonneg_left (hm hx hy hxy) hb0.le
    simp only; linarith
  have lt := match'.third_lt hI hc' hm' (fun hae => hline ⟨-a / b, 1 / b, dense _ _ (by
    filter_upwards [hae] with x hx; field_simp; linarith)⟩) hno'
  rw [← skewOf_affine hkx a hb0]
  unfold skewOf
  rw [v1, div_lt_div_iff_of_pos_right (by positivity), third_eq hx, third_eq hK, m1, match'.square]
  linarith

end Surpyval.OtherMeasuresSkewness

#print axioms Surpyval.OtherMeasuresSkewness.skewness_rises
