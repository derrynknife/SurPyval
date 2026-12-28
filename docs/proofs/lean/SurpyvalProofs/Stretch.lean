import SurpyvalProofs.LogRate

/-!
# How the log of the chance of a stretch bends

In the log `s` of the rate, `log (1 - exp (-w))` with `w = d * exp s` has the second derivative
`hump w - w / 2` (`hasDeriv_massLog`). `hump` rises strictly from 0 (`hump_lt`, `hump_pos`): this is
Lemma 1 of `docs/proofs/ph_one_curve.rst`, whose `G` is `w / 2 - hump w`.
-/

open Real Set Filter Topology

namespace Surpyval

/-- `(w / 2) coth (w / 2)` -/
noncomputable def cothPart (w : ℝ) : ℝ := w / 2 * cosh (w / 2) / sinh (w / 2)

/-- `((w / 2) / sinh (w / 2)) ^ 2` -/
noncomputable def cschPart (w : ℝ) : ℝ := (w / (2 * sinh (w / 2))) ^ 2

noncomputable def hump (w : ℝ) : ℝ := cothPart w - cschPart w

lemma sinh_half_pos {w : ℝ} (hw : 0 < w) : 0 < sinh (w / 2) := sinh_pos_iff.mpr (by linarith)

lemma sinh_lt_mul_cosh {u : ℝ} (hu : 0 < u) : u < sinh u * cosh u := by
  have h1 : u < sinh u := self_lt_sinh_iff.mpr hu
  nlinarith [one_le_cosh u]

lemma sinh_lt_u_cosh {u : ℝ} (hu : 0 < u) : sinh u < u * cosh u := by
  have mono : StrictMonoOn (fun u : ℝ => u * cosh u - sinh u) (Ici 0) := by
    have d : ∀ u : ℝ, HasDerivAt (fun u : ℝ => u * cosh u - sinh u)
        (1 * cosh u + u * sinh u - cosh u) u := fun u =>
      ((hasDerivAt_id u).mul (hasDerivAt_cosh u)).sub (hasDerivAt_sinh u)
    refine strictMonoOn_of_deriv_pos (convex_Ici 0)
      (fun u _ => (d u).continuousAt.continuousWithinAt) fun u hu => ?_
    rw [interior_Ici] at hu
    rw [(d u).deriv]
    have := mul_pos (show 0 < u from hu) (sinh_pos_iff.mpr hu)
    linarith
  have h := mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hu.le) hu
  simp only [zero_mul, sinh_zero, sub_zero] at h
  linarith

lemma cothPart_lt {v w : ℝ} (hv : 0 < v) (h : v < w) : cothPart v < cothPart w := by
  have mono : StrictMonoOn (fun u : ℝ => u * cosh u / sinh u) (Ioi 0) := by
    have d : ∀ u : ℝ, 0 < u → HasDerivAt (fun u : ℝ => u * cosh u / sinh u)
        (((1 * cosh u + u * sinh u) * sinh u - u * cosh u * cosh u) / sinh u ^ 2) u := fun u hu =>
      ((hasDerivAt_id u).mul (hasDerivAt_cosh u)).div (hasDerivAt_sinh u)
        (sinh_pos_iff.mpr hu).ne'
    refine strictMonoOn_of_deriv_pos (convex_Ioi 0)
      (fun u hu => (d u hu).continuousAt.continuousWithinAt) fun u hu => ?_
    rw [interior_Ioi] at hu
    rw [(d u hu).deriv]
    have hs := sinh_pos_iff.mpr hu
    refine div_pos ?_ (by positivity)
    have h1 := sinh_lt_mul_cosh hu
    have h2 := cosh_sq u
    have e : (1 * cosh u + u * sinh u) * sinh u - u * cosh u * cosh u = sinh u * cosh u - u := by
      linear_combination (-u) * h2
    rw [e]; linarith
  exact mono (a := v / 2) (b := w / 2) (mem_Ioi.mpr (by linarith)) (mem_Ioi.mpr (by linarith))
    (by linarith)

lemma cschPart_lt {v w : ℝ} (hv : 0 < v) (h : v < w) : cschPart w < cschPart v := by
  have h1 := sinh_slope_strict (x := v / 2) (y := w / 2) (by linarith) (by linarith)
  have s1 := sinh_half_pos hv
  have s2 := sinh_half_pos (hv.trans h)
  have hw := hv.trans h
  unfold cschPart
  gcongr ?_ ^ 2
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  linarith

/-- It rises. -/
lemma hump_lt {v w : ℝ} (hv : 0 < v) (h : v < w) : hump v < hump w := by
  have h1 := cothPart_lt hv h
  have h2 := cschPart_lt hv h
  unfold hump; linarith

lemma one_lt_cothPart {w : ℝ} (hw : 0 < w) : 1 < cothPart w := by
  have hs := sinh_half_pos hw
  have h := sinh_lt_u_cosh (show 0 < w / 2 by linarith)
  unfold cothPart
  rw [lt_div_iff₀ hs]; linarith

lemma cschPart_lt_one {w : ℝ} (hw : 0 < w) : cschPart w < 1 := by
  have hs := sinh_half_pos hw
  have h : w / 2 < sinh (w / 2) := self_lt_sinh_iff.mpr (by linarith)
  unfold cschPart
  rw [sq_lt_one_iff₀ (by positivity), div_lt_one (by positivity)]; linarith

lemma hump_pos {w : ℝ} (hw : 0 < w) : 0 < hump w := by
  have h1 := one_lt_cothPart hw
  have h2 := cschPart_lt_one hw
  unfold hump; linarith

/-- For a small `w` it is small. -/
lemma hump_le_sq {w : ℝ} (hw : 0 < w) (hw1 : w ≤ 1) : hump w ≤ w ^ 2 := by
  set u := w / 2 with hu
  have hu0 : 0 < u := by linarith
  have hs : 0 < sinh u := sinh_pos_iff.mpr hu0
  have hc := one_le_cosh u
  have h1 : u < sinh u := self_lt_sinh_iff.mpr hu0
  have h2 : cosh u ≤ 1 + u ^ 2 := by
    refine (cosh_le_exp_half_sq u).trans ?_
    have h3 := abs_exp_sub_one_sub_id_le (x := u ^ 2 / 2) (by
      rw [abs_of_nonneg (by positivity)]; nlinarith)
    have h4 := (abs_le.mp h3).2
    nlinarith [sq_nonneg u, show u ^ 2 ≤ 1 by nlinarith]
  -- the first part
  have h5 : cothPart w ≤ cosh u := by
    unfold cothPart
    rw [← hu, div_le_iff₀ hs]; nlinarith
  -- the second part is at least `1 / cosh ^ 2`, that is `1 - tanh ^ 2`
  have h6 : 1 - u ^ 2 ≤ cschPart w := by
    have h7 : sinh u ≤ u * cosh u := (sinh_lt_u_cosh hu0).le
    have e : cschPart w = u ^ 2 / sinh u ^ 2 := by
      unfold cschPart
      rw [← hu, ← div_pow]; congr 1; rw [hu]; field_simp
    rw [e, le_div_iff₀ (by positivity)]
    have h8 : sinh u ^ 2 ≤ u ^ 2 * cosh u ^ 2 := by
      rw [← mul_pow]; exact pow_le_pow_left₀ hs.le h7 2
    have h9 := cosh_sq u
    nlinarith
  have h10 : u ^ 2 = w ^ 2 / 4 := by rw [hu]; ring
  unfold hump
  nlinarith [sq_nonneg w]

/-! ## The derivatives -/

/-- The slope of `log (1 - exp (-(d * exp s)))` in `s`. -/
noncomputable def massLogSlope (d s : ℝ) : ℝ := cothPart (d * exp s) - d * exp s / 2

lemma rateSlope_eq {d r : ℝ} (hd : 0 < d) (hr : 0 < r) :
    rateSlope d r * r = cothPart (d * r) - d * r / 2 := by
  have hw : 0 < d * r := mul_pos hd hr
  have hs := sinh_half_pos hw
  have hp := exp_sub_one_pos hd hr
  have e1 : exp (d * r) = exp (d * r / 2) * exp (d * r / 2) := by rw [← exp_add]; ring_nf
  have e2 : exp (d * r / 2) * exp (-(d * r / 2)) = 1 := by rw [← exp_add]; simp
  have e3 : exp (d * r) - 1 = 2 * sinh (d * r / 2) * exp (d * r / 2) := by
    rw [sinh_eq, e1]; linear_combination e2
  have e4 : cosh (d * r / 2) - sinh (d * r / 2) = exp (-(d * r / 2)) := by
    rw [cosh_eq, sinh_eq]; ring
  have e5 : cothPart (d * r) - d * r / 2 =
      d * r / 2 * (cosh (d * r / 2) - sinh (d * r / 2)) / sinh (d * r / 2) := by
    unfold cothPart; field_simp
  rw [e5, e4, rateSlope, e3, exp_neg]
  field_simp

lemma hasDeriv_massLog {d : ℝ} (hd : 0 < d) (s : ℝ) :
    HasDerivAt (fun s => logMass (d : ℝ) (exp s)) (massLogSlope d s) s ∧
      HasDerivAt (massLogSlope d) (hump (d * exp s) - d * exp s / 2) s := by
  have hr := exp_pos s
  have h := hasDeriv_mass (WithTop.coe_pos.mpr hd) hr
  have h1 : HasDerivAt (fun s => logMass (d : ℝ) (exp s)) (rateSlope d (exp s) * exp s) s :=
    h.1.comp s (hasDerivAt_exp s)
  have h2 : HasDerivAt (fun s => rateSlope d (exp s) * exp s)
      (-(d / (2 * sinh (d * exp s / 2))) ^ 2 * exp s * exp s + rateSlope d (exp s) * exp s) s :=
    (h.2.comp s (hasDerivAt_exp s)).mul (hasDerivAt_exp s)
  have e : (fun s => rateSlope d (exp s) * exp s) = massLogSlope d :=
    funext fun s => rateSlope_eq hd (exp_pos s)
  rw [e, rateSlope_eq hd hr] at h2
  rw [rateSlope_eq hd hr] at h1
  refine ⟨h1, h2.congr_deriv ?_⟩
  unfold hump cschPart; ring

end Surpyval

#print axioms Surpyval.hasDeriv_massLog
#print axioms Surpyval.hump_le_sq
