import SurpyvalProofs.RingPage

/-!
# The bounds on an arc

**Lemma 2** (`ring_shape_bounds`) and **Lemma 3** (`eta_bounds`, `eta_small`) of `docs/proofs/turning_count.rst`: bounds of the derivatives of the shape `b = log (1 + e ^ v)` in `v`, and of those of `η` in the log of its argument, at complex places.
-/

open Set Filter Topology Complex
open scoped Real

namespace Surpyval.RingTurns

/-! ## Lemma 2 -/

/-- The first four derivatives of the shape. -/
noncomputable def shape1 (v : ℂ) : ℂ := exp v / (1 + exp v)
noncomputable def shape2 (v : ℂ) : ℂ := shape1 v * (1 - shape1 v)
noncomputable def shape3 (v : ℂ) : ℂ := shape2 v * (1 - 2 * shape1 v)
noncomputable def shape4 (v : ℂ) : ℂ := shape2 v * (1 - 6 * (shape1 v * (1 - shape1 v)))

/-- `ς(x) = e ^ x / (1 + e ^ x)`. -/
noncomputable def halfWay (x : ℝ) : ℝ := Real.exp x / (1 + Real.exp x)

/-- `ϰ` of the page: `cos (y₁ / 2)` with `|y| ≤ y₁ < π`, or `tanh (x₀ / 2)` with `x ≥ x₀ > 0`. -/
def Kappa (v : ℂ) (ϰ : ℝ) : Prop := (∃ y₁ < π, |v.im| ≤ y₁ ∧ ϰ = Real.cos (y₁ / 2)) ∨ ∃ x₀ > 0, x₀ ≤ v.re ∧ ϰ = Real.tanh (x₀ / 2)

lemma tanh_half (x : ℝ) : Real.tanh (x / 2) = (Real.exp x - 1) / (Real.exp x + 1) := by
  have e : Real.exp x = Real.exp (x / 2) * Real.exp (x / 2) := by rw [← Real.exp_add]; congr 1; ring
  have i : Real.exp (x / 2) * Real.exp (-(x / 2)) = 1 := by rw [← Real.exp_add]; simp
  have p := Real.exp_pos (x / 2)
  have q := Real.exp_pos (-(x / 2))
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, div_div_div_cancel_right₀ two_ne_zero, div_eq_div_iff (by positivity) (by positivity), e]
  linear_combination (-2 * Real.exp (x / 2)) * i

/-- `|1 + e ^ v| ≥ ϰ (1 + e ^ x)`, and `0 < ϰ ≤ 1`. -/
lemma kappa_below {v : ℂ} {ϰ : ℝ} (h : Kappa v ϰ) : 0 < ϰ ∧ ϰ ≤ 1 ∧ ϰ * (1 + Real.exp v.re) ≤ ‖1 + exp v‖ := by
  have ex := Real.exp_pos v.re
  rcases h with ⟨y₁, lt, hy, rfl⟩ | ⟨x₀, x0, hx, rfl⟩
  · have y0 := (abs_nonneg _).trans hy
    have c0 : 0 < Real.cos (y₁ / 2) := Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], by linarith⟩
    refine ⟨c0, Real.cos_le_one _, ?_⟩
    have mono : Real.cos (y₁ / 2) ≤ Real.cos (v.im / 2) := by
      rw [← Real.cos_abs (v.im / 2), abs_div, abs_two]
      exact Real.cos_le_cos_of_nonneg_of_le_pi (by positivity) (by linarith [Real.pi_pos]) (by linarith)
    have cy : Real.cos v.im = 2 * Real.cos (v.im / 2) ^ 2 - 1 := by rw [← Real.cos_two_mul]; congr 1; ring
    have sq : ‖1 + exp v‖ ^ 2 = 1 + 2 * Real.exp v.re * Real.cos v.im + Real.exp v.re ^ 2 := by
      rw [Complex.sq_norm, normSq_apply, add_re, add_im, one_re, one_im, exp_re, exp_im]
      nlinarith [Real.sin_sq_add_cos_sq v.im]
    refine abs_le_of_sq_le_sq' ?_ (norm_nonneg _) |>.2
    rw [sq, cy]
    have : Real.cos (y₁ / 2) ^ 2 ≤ Real.cos (v.im / 2) ^ 2 := pow_le_pow_left₀ c0.le mono 2
    have one : Real.cos (v.im / 2) ^ 2 ≤ 1 := Real.cos_sq_le_one _
    nlinarith [mul_le_mul_of_nonneg_right this (sq_nonneg (1 + Real.exp v.re)), mul_nonneg (sub_nonneg.mpr one) (sq_nonneg (1 - Real.exp v.re))]
  · have e0 : 1 < Real.exp x₀ := Real.one_lt_exp_iff.mpr x0
    have e1 : Real.exp x₀ ≤ Real.exp v.re := Real.exp_le_exp.mpr hx
    rw [tanh_half]
    refine ⟨div_pos (by linarith) (by linarith), (div_le_one (by linarith)).mpr (by linarith), ?_⟩
    have a : Real.exp v.re - 1 ≤ ‖1 + exp v‖ := by
      have := norm_sub_norm_le (exp v) (-1); rw [norm_exp, norm_neg, norm_one, sub_neg_eq_add, add_comm (exp v)] at this; exact this
    refine le_trans ?_ a
    rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]; nlinarith

/-- **Lemma 2.** The derivatives of the shape are the four functions, also where the shape is continued past the height `π`, and they are bounded so. -/
theorem ring_shape_bounds {v : ℂ} {ϰ : ℝ} (h : Kappa v ϰ) :
    ((|v.im| < π → HasDerivAt shapeAt (shape1 v) v) ∧ (0 < v.re → HasDerivAt shapeRight (shape1 v) v) ∧ HasDerivAt shape1 (shape2 v) v ∧ HasDerivAt shape2 (shape3 v) v ∧ HasDerivAt shape3 (shape4 v) v) ∧
    ‖shape1 v‖ ≤ halfWay v.re / ϰ ∧ ‖shape2 v‖ ≤ halfWay v.re * (1 - halfWay v.re) / ϰ ^ 2 ∧ ‖shape3 v‖ ≤ halfWay v.re * (1 - halfWay v.re) / ϰ ^ 2 / ϰ ∧ ‖shape4 v‖ ≤ 2 * (halfWay v.re * (1 - halfWay v.re) / ϰ ^ 2) / ϰ ^ 2 := by
  obtain ⟨k0, k1, low⟩ := kappa_below h
  have ex := Real.exp_pos v.re
  have N0 : 0 < ϰ * (1 + Real.exp v.re) := by positivity
  have ne : 1 + exp v ≠ 0 := norm_pos_iff.mp (N0.trans_le low)
  have d1 : HasDerivAt shape1 (shape2 v) v :=
    ((hasDerivAt_exp v).div ((hasDerivAt_exp v).const_add 1) ne).congr_deriv (by unfold shape2 shape1; field_simp)
  have d2 : HasDerivAt shape2 (shape3 v) v := (d1.mul (d1.const_sub 1)).congr_deriv (by unfold shape3 shape2; ring)
  have d3 : HasDerivAt shape3 (shape4 v) v := (d2.mul ((d1.const_mul 2).const_sub 1)).congr_deriv (by unfold shape4 shape3 shape2; ring)
  have b1 : ‖shape1 v‖ ≤ halfWay v.re / ϰ := by
    unfold shape1 halfWay
    rw [norm_div, norm_exp, div_div, mul_comm (1 + Real.exp v.re)]
    exact div_le_div_of_nonneg_left ex.le N0 low
  have e2 : shape2 v = exp v / (1 + exp v) ^ 2 := by unfold shape2 shape1; field_simp; ring
  have r2 : halfWay v.re * (1 - halfWay v.re) / ϰ ^ 2 = Real.exp v.re / (ϰ * (1 + Real.exp v.re)) ^ 2 := by unfold halfWay; field_simp; ring
  have b2 : ‖shape2 v‖ ≤ halfWay v.re * (1 - halfWay v.re) / ϰ ^ 2 := by
    rw [e2, r2, norm_div, norm_exp, norm_pow]
    exact div_le_div_of_nonneg_left ex.le (pow_pos N0 2) (pow_le_pow_left₀ N0.le low 2)
  have β0 := (norm_nonneg _).trans b2
  have t : ‖1 - 2 * shape1 v‖ ≤ 1 / ϰ := by
    have : 1 - 2 * shape1 v = (1 - exp v) / (1 + exp v) := by unfold shape1; field_simp; ring
    rw [this, norm_div, div_le_div_iff₀ (N0.trans_le low) k0, one_mul]
    have : ‖1 - exp v‖ ≤ 1 + Real.exp v.re := (norm_sub_le _ _).trans (by rw [norm_one, norm_exp])
    calc _ ≤ (1 + Real.exp v.re) * ϰ := mul_le_mul_of_nonneg_right this k0.le
      _ ≤ _ := by rw [mul_comm]; exact low
  refine ⟨⟨fun hv => ?_, fun hv => ?_, d1, d2, d3⟩, b1, b2, ?_, ?_⟩
  · exact ((hasDerivAt_exp v).const_add 1).clog (one_add_exp_slit hv)
  · have a : ‖exp (-v)‖ < 1 := by rw [norm_exp, neg_re]; exact Real.exp_lt_one_iff.mpr (by linarith)
    have slit : 1 + exp (-v) ∈ slitPlane := by
      refine Or.inl ?_
      have := (abs_le.mp (abs_re_le_norm (exp (-v)))).1
      rw [add_re, one_re]; linarith
    have s0 := slitPlane_ne_zero slit
    refine ((hasDerivAt_id v).add ((((hasDerivAt_neg v).cexp).const_add 1).clog slit)).congr_deriv ?_
    have e : exp (-v) * exp v = 1 := by rw [← Complex.exp_add]; simp
    unfold shape1
    field_simp
    linear_combination (-1 : ℂ) * e
  · unfold shape3
    rw [norm_mul, div_eq_mul_one_div _ ϰ]
    exact mul_le_mul b2 t (norm_nonneg _) β0
  · unfold shape4
    have e : 1 - 6 * (shape1 v * (1 - shape1 v)) = (3 * (1 - 2 * shape1 v) ^ 2 - 1) / 2 := by ring
    have o : 1 ≤ 1 / ϰ ^ 2 := (one_le_div (by positivity)).mpr (pow_le_one₀ k0.le k1)
    have : ‖1 - 6 * (shape1 v * (1 - shape1 v))‖ ≤ 2 / ϰ ^ 2 := by
      rw [e, norm_div, Complex.norm_two, div_le_iff₀ two_pos]
      calc ‖3 * (1 - 2 * shape1 v) ^ 2 - 1‖ ≤ 3 * ‖1 - 2 * shape1 v‖ ^ 2 + 1 := (norm_sub_le _ _).trans (by rw [norm_mul, norm_pow, norm_one]; norm_num)
        _ ≤ 3 * (1 / ϰ) ^ 2 + 1 := by have := pow_le_pow_left₀ (norm_nonneg _) t 2; linarith
        _ = 3 * (1 / ϰ ^ 2) + 1 := by rw [div_pow, one_pow]
        _ ≤ 4 * (1 / ϰ ^ 2) := by linarith
        _ = 2 / ϰ ^ 2 * 2 := by ring
    rw [norm_mul]
    calc _ ≤ halfWay v.re * (1 - halfWay v.re) / ϰ ^ 2 * (2 / ϰ ^ 2) := mul_le_mul b2 this (norm_nonneg _) β0
      _ = _ := by ring

/-! ## Lemma 3 -/

/-- `D = w d / dw`. -/
noncomputable def turnD (f : ℂ → ℂ) (w : ℂ) : ℂ := w * deriv f w

/-- `q = 1 - w - η(w)`. -/
noncomputable def cQ (w : ℂ) : ℂ := 1 - w - cEta w

/-- `a_n = (2 π (n + 1)) ^ 2`. -/
noncomputable def poleSq (n : ℕ) : ℝ := (2 * π * (n + 1)) ^ 2

lemma poleSq_big (n : ℕ) : 39 < poleSq n := by
  have p : 3.14 < π := Real.pi_gt_d2
  have n0 : (0:ℝ) ≤ n := n.cast_nonneg
  unfold poleSq
  nlinarith [mul_nonneg (by linarith : 0 ≤ π) n0]

/-- **The series**: `η(w) = 1 - w / 2 + ∑ 2 w ^ 2 / (w ^ 2 + (2 π n) ^ 2)`. -/
lemma eta_series {w : ℂ} (hw : exp w ≠ 1) : HasSum (fun n : ℕ => 2 * w ^ 2 / (w ^ 2 + poleSq n)) (cEta w - 1 + w / 2) := by
  have w0 : w ≠ 0 := fun h => hw (by rw [h, Complex.exp_zero])
  have T0 := two_pi_I_ne_zero
  have hx : w / (2 * π * I) ∈ integerComplement := by
    rintro ⟨n, hn⟩
    exact hw (exp_eq_one_iff.mpr ⟨n, by rw [hn]; field_simp⟩)
  have s := ((summable_cotTerm hx).hasSum.mul_left (w / (2 * π * I)))
  rw [show (∑' n, cotTerm (w / (2 * π * I)) n) = _ from (cot_series_rep' hx).symm] at s
  have π0 : (π : ℂ) ≠ 0 := ofReal_ne_zero.mpr Real.pi_ne_zero
  have E : exp (2 * I * (π * (w / (2 * π * I)))) = exp w := by congr 1; field_simp
  have g : exp w - 1 ≠ 0 := sub_ne_zero.mpr hw
  have g' : 1 - exp w ≠ 0 := sub_ne_zero.mpr hw.symm
  have total : w / (2 * π * I) * (π * cot (π * (w / (2 * π * I))) - 1 / (w / (2 * π * I))) = cEta w - 1 + w / 2 := by
    rw [cot_eq_exp_ratio, E]
    unfold cEta
    have : I * I = -1 := I_mul_I
    field_simp
    ring_nf
    simp only [I_sq]
    ring
  rw [total] at s
  have terms : (fun n : ℕ => 2 * w ^ 2 / (w ^ 2 + poleSq n)) = fun n => w / (2 * π * I) * cotTerm (w / (2 * π * I)) n := funext fun n => ?_
  · rw [terms]; exact s
  rw [cotTerm_identity hx n]
  have h1 := integerComplement_add_ne_zero hx ((n : ℤ) + 1)
  have h2 := integerComplement_add_ne_zero hx (-((n : ℤ) + 1))
  push_cast at h1 h2
  have e : (w / (2 * π * I) + (n + 1)) * (w / (2 * π * I) - (n + 1)) = -((w ^ 2 + poleSq n) / (2 * π) ^ 2) := by
    unfold poleSq; push_cast; field_simp; ring_nf; simp only [I_sq]; ring
  have ne : (w / (2 * π * I) + (n + 1)) * (w / (2 * π * I) - (n + 1)) ≠ 0 := mul_ne_zero h1 (by rw [sub_eq_add_neg]; exact h2)
  have ne' : w ^ 2 + (poleSq n : ℂ) ≠ 0 := fun h => ne (by rw [e, h]; simp)
  rw [e]
  field_simp
  simp only [I_sq]

/-- `|w ^ 2 + a| ≥ cos Y (|w| ^ 2 + a)` for `|arg w| ≤ Y`. -/
lemma pole_far {w : ℂ} {c a : ℝ} (w0 : w ≠ 0) (re : ‖w‖ * c ≤ w.re) (ha : 0 ≤ a) : c * (‖w‖ ^ 2 + a) ≤ ‖w ^ 2 + a‖ := by
  have r0 := norm_pos_iff.mpr w0
  have e : ((w ^ 2 + a) * (starRingEnd ℂ) w).re = w.re * (‖w‖ ^ 2 + a) := by
    have : (w ^ 2 + a) * (starRingEnd ℂ) w = w * ((‖w‖ ^ 2 : ℝ) : ℂ) + a * (starRingEnd ℂ) w := by
      rw [Complex.sq_norm, ← mul_conj]; ring
    rw [this, add_re, mul_comm w, re_ofReal_mul, re_ofReal_mul, conj_re]; ring
  have := (abs_le.mp (abs_re_le_norm ((w ^ 2 + a) * (starRingEnd ℂ) w))).2
  rw [e, norm_mul, norm_conj] at this
  have pos : 0 ≤ ‖w‖ ^ 2 + a := by positivity
  have k : ‖w‖ * c * (‖w‖ ^ 2 + a) ≤ ‖w ^ 2 + a‖ * ‖w‖ := (mul_le_mul_of_nonneg_right re pos).trans this
  refine le_of_mul_le_mul_right ?_ r0
  linarith

lemma cEta_deriv {w : ℂ} (hw : exp w ≠ 1) : HasDerivAt cEta ((1 - w - cEta w) / (exp w - 1)) w := by
  have g : exp w - 1 ≠ 0 := sub_ne_zero.mpr hw
  refine ((hasDerivAt_id w).div ((hasDerivAt_exp w).sub_const 1) g).congr_deriv ?_
  unfold cEta; simp only [id]; field_simp; ring

/-- **Lemma 3, the first part**: `D η = η q` and `D q = - w - D η` (away from the poles), and the two bounds for `|arg w| ≤ Y < π / 2`, `t = |w| cos Y`. -/
theorem eta_bounds {w : ℂ} (w0 : w ≠ 0) :
    (exp w ≠ 1 → turnD cEta w = cEta w * cQ w ∧ turnD cQ w = -w - turnD cEta w) ∧
    ∀ Y, |w.arg| ≤ Y → Y < π / 2 → exp w ≠ 1 ∧ ‖cEta w‖ ≤ ‖w‖ * Real.cos Y / ((Real.exp (‖w‖ * Real.cos Y) - 1) * Real.cos Y) ∧ ‖cQ w‖ ≤ ‖w‖ / Real.cos Y := by
  refine ⟨fun hw => ?_, fun Y hY lt => ?_⟩
  · have d := cEta_deriv hw
    have d' : HasDerivAt cQ (0 - 1 - (1 - w - cEta w) / (exp w - 1)) w := ((hasDerivAt_const w (1:ℂ)).sub (hasDerivAt_id w)).sub d
    unfold turnD
    rw [d.deriv, d'.deriv]
    refine ⟨?_, by ring⟩
    unfold cQ
    nth_rw 2 [cEta]
    ring
  · have r0 := norm_pos_iff.mpr w0
    have Y0 := (abs_nonneg _).trans hY
    have c0 : 0 < Real.cos Y := Real.cos_pos_of_mem_Ioo ⟨by linarith, lt⟩
    have re : ‖w‖ * Real.cos Y ≤ w.re := by
      rw [← norm_mul_cos_arg w]
      refine mul_le_mul_of_nonneg_left ?_ r0.le
      rw [← Real.cos_abs w.arg]
      exact Real.cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith [Real.pi_pos]) hY
    have t0 : 0 < ‖w‖ * Real.cos Y := mul_pos r0 c0
    have g0 : 0 < Real.exp (‖w‖ * Real.cos Y) - 1 := by linarith [Real.add_one_le_exp (‖w‖ * Real.cos Y)]
    have far : Real.exp (‖w‖ * Real.cos Y) - 1 ≤ ‖exp w - 1‖ := by
      have := norm_sub_norm_le (exp w) 1
      rw [norm_exp, norm_one] at this
      linarith [Real.exp_le_exp.mpr re]
    have hw : exp w ≠ 1 := fun h => by rw [h, sub_self, norm_zero] at far; linarith
    refine ⟨hw, ?_, ?_⟩
    · unfold cEta
      rw [norm_div, mul_div_mul_right _ _ c0.ne']
      exact div_le_div_of_nonneg_left r0.le g0 far
    · -- term by term, against the series at `|w|`
      have s := eta_series hw
      have hr : exp ((‖w‖ : ℝ) : ℂ) ≠ 1 := fun h => by
        rw [← ofReal_exp, ← ofReal_one, ofReal_inj, Real.exp_eq_one_iff] at h; exact r0.ne' h
      have sr : HasSum (fun n : ℕ => 2 * ‖w‖ ^ 2 / (‖w‖ ^ 2 + poleSq n)) (etaOf ‖w‖ - 1 + ‖w‖ / 2) := by
        have := eta_series hr
        rw [cEta_real] at this
        exact_mod_cast this
      have le : ∀ n : ℕ, ‖2 * w ^ 2 / (w ^ 2 + poleSq n)‖ ≤ 1 / Real.cos Y * (2 * ‖w‖ ^ 2 / (‖w‖ ^ 2 + poleSq n)) := fun n => by
        have a0 : 0 < poleSq n := by linarith [poleSq_big n]
        have p0 : 0 < ‖w‖ ^ 2 + poleSq n := by positivity
        rw [norm_div, norm_mul, norm_pow, Complex.norm_two, div_mul_div_comm, one_mul]
        exact div_le_div_of_nonneg_left (by positivity) (mul_pos c0 p0) (pole_far w0 re a0.le)
      have b := tsum_of_norm_bounded (sr.mul_left (1 / Real.cos Y)) le
      rw [s.tsum_eq] at b
      have η1 : etaOf ‖w‖ ≤ 1 := by
        unfold etaOf
        have := Real.add_one_le_exp ‖w‖
        exact (div_le_one (by linarith)).mpr (by linarith)
      have e : cQ w = -(cEta w - 1 + w / 2) - w / 2 := by unfold cQ; ring
      have half : ‖w / 2‖ = ‖w‖ / 2 := by rw [norm_div, Complex.norm_two]
      have one : 1 ≤ 1 / Real.cos Y := (one_le_div c0).mpr (Real.cos_le_one Y)
      rw [e]
      calc _ ≤ ‖cEta w - 1 + w / 2‖ + ‖w‖ / 2 := (norm_sub_le _ _).trans (by rw [norm_neg, half])
        _ ≤ 1 / Real.cos Y * (‖w‖ / 2) + 1 / Real.cos Y * (‖w‖ / 2) := by
            refine add_le_add (b.trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity))) ?_
            nlinarith
        _ = _ := by ring

end Surpyval.RingTurns

#print axioms Surpyval.RingTurns.ring_shape_bounds
#print axioms Surpyval.RingTurns.eta_bounds
