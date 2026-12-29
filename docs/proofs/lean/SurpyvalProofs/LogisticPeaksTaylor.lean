import SurpyvalProofs.LogisticPeaksCeiling

/-!
# A ceiling on a box, by the second derivatives

Theorem 4 (b) of `docs/proofs/logistic_peaks.rst`, for a log-likelihood written out. `valB` and `slopeA` are its slopes, `valBB`, `slopeAB` and `slopeAA` the second ones (`hasDeriv_valB`, `hasDeriv_valBB`).
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksTaylor

open LogisticPeaksRows LogisticPeaksOneShape LogisticPeaksCurves LogisticPeaksCeiling

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι]

/-- `ℓ_b`. -/
noncomputable def valB (W : WholeForm ι) (b a : ℝ) : ℝ :=
  W.N / b + ∑ i, W.m i * (W.d i * gapSlope (b * W.d i)) - ∑ i, W.w i * (W.e i * gapSlope (b * W.e i)) - W.V1 + ∑ y ∈ W.A, W.c y * (y * sig (a - b * y))

/-- `1 / (4 sinh²(t / 2))`, which is `-L''(t)`. -/
noncomputable def bend (t : ℝ) : ℝ := 1 / (4 * sinh (t / 2) ^ 2)

/-- `ℓ_bb`. -/
noncomputable def valBB (W : WholeForm ι) (b a : ℝ) : ℝ :=
  -(W.N / b ^ 2) - ∑ i, W.m i * (W.d i ^ 2 * bend (b * W.d i)) + ∑ i, W.w i * (W.e i ^ 2 * bend (b * W.e i)) - ∑ y ∈ W.A, W.c y * (y ^ 2 * bell (a - b * y))

/-- The chain rule, with the functions named. -/
lemma chain (φ u : ℝ → ℝ) {m v t : ℝ} (h : HasDerivAt φ m (u t)) (hu : HasDerivAt u v t) : HasDerivAt (fun t => φ (u t)) (m * v) t := h.comp t hu

/-- Along a line, `ℓ` has the slope `ℓ_b x + ℓ_a z`. -/
lemma hasDeriv_line {W : WholeForm ι} (hF : W.Fair) {b0 a0 x z t : ℝ} (hb : 0 < b0 + t * x) :
    HasDerivAt (fun t => W.val (b0 + t * x) (a0 + t * z)) (valB W (b0 + t * x) (a0 + t * z) * x + slopeA W (b0 + t * x) (a0 + t * z) * z) t := by
  have lb : HasDerivAt (fun t => b0 + t * x) x t := by simpa using ((hasDerivAt_id t).mul_const x).const_add b0
  have la : HasDerivAt (fun t => a0 + t * z) z t := by simpa using ((hasDerivAt_id t).mul_const z).const_add a0
  have h1 := (lb.log hb.ne').const_mul W.N
  have h2 : ∀ (u v : ι → ℝ), (∀ i, 0 < v i) → HasDerivAt (fun t => ∑ i, u i * logGap ((b0 + t * x) * v i)) (∑ i, u i * (gapSlope ((b0 + t * x) * v i) * (x * v i))) t := fun u v hv =>
    HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (chain logGap (fun t => (b0 + t * x) * v i) (hasDeriv_logGap (mul_pos hb (hv i))) (lb.mul_const (v i))).const_mul (u i)
  have h3 := HasDerivAt.fun_sum (u := W.A) fun y _ => (chain soft (fun t => a0 + t * z - (b0 + t * x) * y) (hasDeriv_soft' (a0 + t * z - (b0 + t * x) * y)) (la.sub (lb.mul_const y))).const_mul (W.c y)
  refine (((((h1.add (h2 W.m W.d hF.d)).sub (h2 W.w W.e hF.e)).add (la.const_mul W.V)).sub (lb.mul_const W.V1)).sub h3).congr_deriv ?_
  rw [slope_sig]
  unfold valB
  have e1 : ∀ u v : ι → ℝ, ∑ i, u i * (gapSlope ((b0 + t * x) * v i) * (x * v i)) = (∑ i, u i * (v i * gapSlope ((b0 + t * x) * v i))) * x := fun u v => by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by ring
  have e2 : ∑ y ∈ W.A, W.c y * (sig (a0 + t * z - (b0 + t * x) * y) * (z - x * y)) = (∑ y ∈ W.A, W.c y * sig (a0 + t * z - (b0 + t * x) * y)) * z - (∑ y ∈ W.A, W.c y * (y * sig (a0 + t * z - (b0 + t * x) * y))) * x := by
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun y _ => by ring
  rw [e1, e1, e2]; ring

/-- And that slope has the slope `ℓ_bb x² + 2 ℓ_ab x z + ℓ_aa z²`. -/
lemma hasDeriv_line2 {W : WholeForm ι} (hF : W.Fair) {b0 a0 x z t : ℝ} (hb : 0 < b0 + t * x) :
    HasDerivAt (fun t => valB W (b0 + t * x) (a0 + t * z) * x + slopeA W (b0 + t * x) (a0 + t * z) * z)
      (valBB W (b0 + t * x) (a0 + t * z) * x ^ 2 + 2 * slopeAB W (b0 + t * x) (a0 + t * z) * (x * z) + slopeAA W (b0 + t * x) (a0 + t * z) * z ^ 2) t := by
  have lb : HasDerivAt (fun t => b0 + t * x) x t := by simpa using ((hasDerivAt_id t).mul_const x).const_add b0
  have la : HasDerivAt (fun t => a0 + t * z) z t := by simpa using ((hasDerivAt_id t).mul_const z).const_add a0
  have h1 : HasDerivAt (fun t => W.N / (b0 + t * x)) (-(W.N * x) / (b0 + t * x) ^ 2) t := ((hasDerivAt_const t W.N).div lb hb.ne').congr_deriv (by ring)
  have h2 : ∀ (u v : ι → ℝ), (∀ i, 0 < v i) → HasDerivAt (fun t => ∑ i, u i * (v i * gapSlope ((b0 + t * x) * v i))) (∑ i, u i * (v i * (-bend ((b0 + t * x) * v i) * (x * v i)))) t := fun u v hv =>
    HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ((chain gapSlope (fun t => (b0 + t * x) * v i) (hasDeriv_gapSlope (mul_pos hb (hv i))) (lb.mul_const (v i))).const_mul (v i)).const_mul (u i)
  have hs : ∀ y, HasDerivAt (fun t => sig (a0 + t * z - (b0 + t * x) * y)) (bell (a0 + t * z - (b0 + t * x) * y) * (z - x * y)) t := fun y => chain sig (fun t => a0 + t * z - (b0 + t * x) * y) (hasDeriv_sig (a0 + t * z - (b0 + t * x) * y)) (la.sub (lb.mul_const y))
  have h3 := HasDerivAt.fun_sum (u := W.A) fun y _ => ((hs y).const_mul y).const_mul (W.c y)
  have h4 := HasDerivAt.fun_sum (u := W.A) fun y _ => (hs y).const_mul (W.c y)
  have e0 : (fun t => valB W (b0 + t * x) (a0 + t * z) * x + slopeA W (b0 + t * x) (a0 + t * z) * z) = fun t =>
      (W.N / (b0 + t * x) + ∑ i, W.m i * (W.d i * gapSlope ((b0 + t * x) * W.d i)) - ∑ i, W.w i * (W.e i * gapSlope ((b0 + t * x) * W.e i)) - W.V1 + ∑ y ∈ W.A, W.c y * (y * sig (a0 + t * z - (b0 + t * x) * y))) * x +
        (W.V - ∑ y ∈ W.A, W.c y * sig (a0 + t * z - (b0 + t * x) * y)) * z := by funext t; rw [slope_sig]; rfl
  rw [e0]
  refine ((((((h1.add (h2 W.m W.d hF.d)).sub (h2 W.w W.e hF.e)).sub_const W.V1).add h3).mul_const x).add ((h4.const_sub W.V).mul_const z)).congr_deriv ?_
  unfold valBB slopeAA slopeAB
  have e1 : ∀ u v : ι → ℝ, ∑ i, u i * (v i * (-bend ((b0 + t * x) * v i) * (x * v i))) = -(∑ i, u i * (v i ^ 2 * bend ((b0 + t * x) * v i))) * x := fun u v => by rw [← Finset.sum_neg_distrib, Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by ring
  have e2 : ∑ y ∈ W.A, W.c y * (y * (bell (a0 + t * z - (b0 + t * x) * y) * (z - x * y))) = (∑ y ∈ W.A, W.c y * y * bell (a0 + t * z - (b0 + t * x) * y)) * z - (∑ y ∈ W.A, W.c y * (y ^ 2 * bell (a0 + t * z - (b0 + t * x) * y))) * x := by
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun y _ => by ring
  have e3 : ∑ y ∈ W.A, W.c y * (bell (a0 + t * z - (b0 + t * x) * y) * (z - x * y)) = (∑ y ∈ W.A, W.c y * bell (a0 + t * z - (b0 + t * x) * y)) * z - (∑ y ∈ W.A, W.c y * y * bell (a0 + t * z - (b0 + t * x) * y)) * x := by
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun y _ => by ring
  rw [e1, e1, e2, e3]
  have := hb.ne'
  field_simp
  ring

/-- **Taylor's formula to the second term**, as a bound. -/
lemma taylor_le {φ φ' φ'' : ℝ → ℝ} {M : ℝ} (h1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt φ (φ' t) t) (h2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt φ' (φ'' t) t) (hM : ∀ t ∈ Icc (0 : ℝ) 1, φ'' t ≤ M) : φ 1 ≤ φ 0 + φ' 0 + M / 2 := by
  have hs : ∀ t ∈ Icc (0 : ℝ) 1, φ' t ≤ φ' 0 + M * t := by
    have ha : AntitoneOn (fun t => φ' t - M * t) (Icc 0 1) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => ((h2 t ht).continuousAt.sub (by fun_prop)).continuousWithinAt) (fun t ht => ?_) fun t ht => ?_
      · exact ((h2 t (interior_subset ht)).sub ((hasDerivAt_id t).const_mul M)).differentiableAt.differentiableWithinAt
      · have := (h2 t (interior_subset ht)).sub ((hasDerivAt_id t).const_mul M)
        have e : deriv (fun t => φ' t - M * t) t = φ'' t - M * 1 := this.deriv
        rw [e]; linarith [hM t (interior_subset ht)]
    intro t ht
    have := ha (left_mem_Icc.mpr zero_le_one) ht ht.1
    simp only [mul_zero, sub_zero] at this
    linarith
  have ha : AntitoneOn (fun t => φ t - φ' 0 * t - M / 2 * t ^ 2) (Icc 0 1) := by
    have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => φ t - φ' 0 * t - M / 2 * t ^ 2) (φ' t - φ' 0 - M * t) t := fun t ht => by
      refine (((h1 t ht).sub ((hasDerivAt_id t).const_mul (φ' 0))).sub ((hasDerivAt_pow 2 t).const_mul (M / 2))).congr_deriv ?_
      norm_num; ring
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => (hd t ht).continuousAt.continuousWithinAt) (fun t ht => (hd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [(hd t (interior_subset ht)).deriv]; linarith [hs t (interior_subset ht)]
  have := ha (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  norm_num at this
  linarith

/-- `S (1 - S)` falls with the size of `t`, so its lowest and highest values on a stretch are at known points. -/
lemma bell_anti {t u : ℝ} (h : |t| ≤ |u|) : bell u ≤ bell t := by
  have e : ∀ t, bell t = 1 / (2 + 2 * cosh t) := fun t => by
    unfold bell; rw [sig, cosh_eq, exp_neg]; have := exp_pos t; field_simp; ring
  rw [e, e]
  have := cosh_le_cosh.mpr h
  have := cosh_pos t
  exact one_div_le_one_div_of_le (by positivity) (by linarith)

lemma bend_anti {s t : ℝ} (hs : 0 < s) (h : s ≤ t) : bend t ≤ bend s := by
  unfold bend
  have h1 : 0 < sinh (s / 2) := sinh_pos_iff.mpr (by linarith)
  have h2 : sinh (s / 2) ≤ sinh (t / 2) := sinh_le_sinh.mpr (by linarith)
  exact one_div_le_one_div_of_le (by positivity) (by gcongr)

lemma bend_nonneg (t : ℝ) : 0 ≤ bend t := by unfold bend; positivity

/-- The numbers `p`, `q`, `r` and `ω` of the page, for `P⁻` and `P⁺` below and above `S (1 - S)`. -/
noncomputable def boxP (W : WholeForm ι) (Pm Pp : ℝ → ℝ) (b0 h : ℝ) : ℝ :=
  ∑ y ∈ W.A, y ^ 2 * (down W y * Pp y - up W y * Pm y) - W.N / (b0 + h) ^ 2 + ∑ i, W.w i * (W.e i ^ 2 * bend ((b0 - h) * W.e i)) - ∑ i, W.m i * (W.d i ^ 2 * bend ((b0 + h) * W.d i))
noncomputable def boxR (W : WholeForm ι) (Pm Pp : ℝ → ℝ) : ℝ := ∑ y ∈ W.A, (down W y * Pp y - up W y * Pm y)
noncomputable def boxQ (W : WholeForm ι) (Pm Pp : ℝ → ℝ) : ℝ := ∑ y ∈ W.A, W.c y * y * ((Pp y + Pm y) / 2)
noncomputable def boxO (W : WholeForm ι) (Pm Pp : ℝ → ℝ) : ℝ := ∑ y ∈ W.A, |W.c y * y| * ((Pp y - Pm y) / 2)

/-- `x' J x` with the `J` of the page. -/
noncomputable def boxJ (W : WholeForm ι) (Pm Pp : ℝ → ℝ) (b0 h k x z : ℝ) : ℝ :=
  (boxP W Pm Pp b0 h + boxO W Pm Pp * k / h) * x ^ 2 + 2 * boxQ W Pm Pp * (x * z) + (boxR W Pm Pp + boxO W Pm Pp * h / k) * z ^ 2

/-- The second derivatives in the box: `ℓ_bb ≤ p`, `ℓ_aa ≤ r`, `|ℓ_ab - q| ≤ ω`. -/
lemma second_le {W : WholeForm ι} (hF : W.Fair) {b0 a0 h k b a : ℝ} (hh : h < b0) (hb : |b - b0| ≤ h) (ha : |a - a0| ≤ k) {Pm Pp : ℝ → ℝ}
    (hP : ∀ y ∈ W.A, ∀ t, |t - (a0 - b0 * y)| ≤ k + h * |y| → Pm y ≤ bell t ∧ bell t ≤ Pp y) :
    valBB W b a ≤ boxP W Pm Pp b0 h ∧ slopeAA W b a ≤ boxR W Pm Pp ∧ |slopeAB W b a - boxQ W Pm Pp| ≤ boxO W Pm Pp := by
  have hh0 : 0 ≤ h := (abs_nonneg _).trans hb
  have hb' := abs_le.mp hb
  have hb1 : 0 < b := by linarith
  have hP' : ∀ y ∈ W.A, Pm y ≤ bell (a - b * y) ∧ bell (a - b * y) ≤ Pp y := fun y hy => hP y hy _ (by
    have e : a - b * y - (a0 - b0 * y) = (a - a0) - (b - b0) * y := by ring
    rw [e]
    refine (abs_sub _ _).trans ?_
    rw [abs_mul]
    have := mul_le_mul_of_nonneg_right hb (abs_nonneg y)
    linarith)
  have hc : ∀ y ∈ W.A, -(W.c y * bell (a - b * y)) ≤ down W y * Pp y - up W y * Pm y := fun y hy => by
    have h1 := mul_le_mul_of_nonneg_left (hP' y hy).1 (up_nonneg W y)
    have h2 := mul_le_mul_of_nonneg_left (hP' y hy).2 (down_nonneg W y)
    rw [up_sub_down W y]; linarith
  refine ⟨?_, ?_, ?_⟩
  · unfold valBB boxP
    have i1 : W.N / (b0 + h) ^ 2 ≤ W.N / b ^ 2 := div_le_div_of_nonneg_left hF.N (by positivity) (by gcongr; linarith)
    have i2 : ∑ i, W.m i * (W.d i ^ 2 * bend ((b0 + h) * W.d i)) ≤ ∑ i, W.m i * (W.d i ^ 2 * bend (b * W.d i)) := Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (bend_anti (mul_pos hb1 (hF.d i)) (mul_le_mul_of_nonneg_right (by linarith) (hF.d i).le)) (sq_nonneg _)) (hF.m i)
    have i3 : ∑ i, W.w i * (W.e i ^ 2 * bend (b * W.e i)) ≤ ∑ i, W.w i * (W.e i ^ 2 * bend ((b0 - h) * W.e i)) := Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (bend_anti (mul_pos (by linarith) (hF.e i)) (mul_le_mul_of_nonneg_right (by linarith) (hF.e i).le)) (sq_nonneg _)) (hF.w i)
    have i4 : -∑ y ∈ W.A, W.c y * (y ^ 2 * bell (a - b * y)) ≤ ∑ y ∈ W.A, y ^ 2 * (down W y * Pp y - up W y * Pm y) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_le_sum fun y hy => ?_
      have := mul_le_mul_of_nonneg_left (hc y hy) (sq_nonneg y)
      linarith
    linarith
  · unfold slopeAA boxR
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_le_sum hc
  · unfold slopeAB boxQ boxO
    rw [← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun y hy => ?_)
    rw [← mul_sub, abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    have := hP' y hy
    rw [abs_le]; constructor <;> linarith

/-- **Theorem 4 (b)** of logistic_peaks.rst. Let `P⁻` and `P⁺` be at each age the lowest and the highest value of `S(t) (1 - S(t))` for `|t - (a0 - b0 y)| ≤ k + h |y|` (or a number below and one above). For a member `x` away from the middle, in the box, the log-likelihood is at most
`ℓ(b0, a0) + ∇ℓ · x + x' J x / 2`, and so at most the highest value of this on the box. -/
theorem logisticPeaks_taylor {W : WholeForm ι} (hF : W.Fair) {b0 a0 h k x z : ℝ} (hh : 0 < h) (hhb : h < b0) (hk : 0 < k) (hx : |x| ≤ h) (hz : |z| ≤ k) {Pm Pp : ℝ → ℝ}
    (hP : ∀ y ∈ W.A, ∀ t, |t - (a0 - b0 * y)| ≤ k + h * |y| → Pm y ≤ bell t ∧ bell t ≤ Pp y) :
    W.val (b0 + x) (a0 + z) ≤ W.val b0 a0 + (valB W b0 a0 * x + slopeA W b0 a0 * z) + boxJ W Pm Pp b0 h k x z / 2 := by
  have scale : ∀ t ∈ Icc (0 : ℝ) 1, ∀ u v : ℝ, |u| ≤ v → |t * u| ≤ v := fun t ht u v h => by
    rw [abs_mul, abs_of_nonneg ht.1]
    nlinarith [abs_nonneg u, ht.2]
  have hpos : ∀ t ∈ Icc (0 : ℝ) 1, 0 < b0 + t * x := fun t ht => by have := abs_le.mp (scale t ht x h hx); linarith
  have key := taylor_le (φ := fun t => W.val (b0 + t * x) (a0 + t * z)) (M := boxJ W Pm Pp b0 h k x z) (fun t ht => hasDeriv_line hF (hpos t ht)) (fun t ht => hasDeriv_line2 hF (hpos t ht)) fun t ht => by
    obtain ⟨h1, h2, h3⟩ := second_le hF (b := b0 + t * x) (a := a0 + t * z) hhb (by simpa using scale t ht x h hx) (by simpa using scale t ht z k hz) hP
    have hω : 0 ≤ boxO W Pm Pp := (abs_nonneg _).trans h3
    set p := boxP W Pm Pp b0 h; set q := boxQ W Pm Pp; set r := boxR W Pm Pp; set ω := boxO W Pm Pp
    have i1 := mul_le_mul_of_nonneg_right h1 (sq_nonneg x)
    have i2 := mul_le_mul_of_nonneg_right h2 (sq_nonneg z)
    have i3 : (slopeAB W (b0 + t * x) (a0 + t * z) - q) * (x * z) ≤ ω * |x * z| := (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_right h3 (abs_nonneg _))
    -- `2 |x z| ≤ x² k / h + z² h / k`
    have i4 : 2 * |x * z| ≤ x ^ 2 * k / h + z ^ 2 * h / k := by
      have e : x ^ 2 * k / h + z ^ 2 * h / k - 2 * |x * z| = (|x| * k - |z| * h) ^ 2 / (h * k) := by
        rw [abs_mul, ← sq_abs x, ← sq_abs z]; field_simp; ring
      have : 0 ≤ (|x| * k - |z| * h) ^ 2 / (h * k) := by positivity
      linarith
    have i5 := mul_le_mul_of_nonneg_left i4 hω
    unfold boxJ
    have e : (p + ω * k / h) * x ^ 2 + 2 * q * (x * z) + (r + ω * h / k) * z ^ 2 = p * x ^ 2 + 2 * q * (x * z) + r * z ^ 2 + ω * (x ^ 2 * k / h + z ^ 2 * h / k) := by ring
    rw [e]
    linarith
  simpa using key

end Surpyval.LogisticPeaksTaylor

#print axioms Surpyval.LogisticPeaksTaylor.logisticPeaks_taylor
