import SurpyvalProofs.Ceiling
import SurpyvalProofs.Stretch

/-!
# The parts of a strip's ceiling

What Theorems 10a and 10b of `docs/proofs/counting_peaks.rst` need that is not about data, in the forms in which
SurPyval uses it:

* on the line (10a): `below_parabola` and `side_ceiling`, the rise on one side of the middle, for a second derivative of
  either sign;
* in the rate (10b): `gain_any`, for every distance `f > 0`, and `gain_falling`, where the slope is not above 0;
* the functions of one hazard: `etaOf` and `chiOf` (`η` and `χ` of the page). `η` and `1 - z - η` fall (`etaOf_anti`,
  `restOf_anti`), `χ` rises (`chiOf_mono`), and `χ(z) / z ^ 2` falls from 1/12 (`chiSq_anti`, `chiSq_le`).
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## On the line -/

/-- Where the second derivative is at most `K` the function is below the parabola with `K` that touches it at `m`. -/
theorem below_parabola {G G' G'' : ℝ → ℝ} {I : Set ℝ} (hI : Convex ℝ I) {m b K : ℝ} (hm : m ∈ I) (hb : b ∈ I)
    (h1 : ∀ x ∈ I, HasDerivAt G (G' x) x) (h2 : ∀ x ∈ I, HasDerivAt G' (G'' x) x)
    (hK : ∀ x ∈ I, G'' x ≤ K) : G b ≤ G m + G' m * (b - m) + K * (b - m) ^ 2 / 2 := by
  set F : ℝ → ℝ := fun x => G x - K * (x - m) ^ 2 / 2 with hF
  have dF : ∀ x ∈ I, HasDerivAt F (G' x - K * (x - m)) x := by
    intro x hx
    have h3 : HasDerivAt (fun x : ℝ => K * (x - m) ^ 2 / 2) (K * (x - m)) x := by
      have h4 := ((((hasDerivAt_id x).sub_const m).pow 2).const_mul K).div_const 2
      exact h4.congr_deriv (by simp only [id]; ring)
    exact (h1 x hx).sub h3
  have dF' : ∀ x ∈ I, HasDerivAt (fun x => G' x - K * (x - m)) (G'' x - K) x := by
    intro x hx
    have h4 := ((hasDerivAt_id x).sub_const m).const_mul K
    exact ((h2 x hx).sub h4).congr_deriv (by ring)
  have hc : ConcaveOn ℝ I F := by
    apply concaveOn_of_hasDerivWithinAt2_nonpos hI
      (f' := fun x => G' x - K * (x - m)) (f'' := fun x => G'' x - K)
    · exact fun x hx => (dF x hx).continuousAt.continuousWithinAt
    · exact fun x hx => (dF x (interior_subset hx)).hasDerivWithinAt
    · exact fun x hx => (dF' x (interior_subset hx)).hasDerivWithinAt
    · exact fun x hx => by linarith [hK x (interior_subset hx)]
  have dm := dF m hm
  rw [sub_self, mul_zero, sub_zero] at dm
  have tangent : F b ≤ F m + G' m * (b - m) := by
    rcases lt_trichotomy b m with hlt | rfl | hgt
    · have h5 := hc.le_slope_of_hasDerivAt hb hm hlt dm
      rw [slope_def_field, le_div_iff₀ (by linarith)] at h5
      linarith
    · simp
    · have h5 := hc.slope_le_of_hasDerivAt hm hb hgt dm
      rw [slope_def_field, div_le_iff₀ (by linarith)] at h5
      linarith
  have e1 : F b = G b - K * (b - m) ^ 2 / 2 := rfl
  have e2 : F m = G m := by simp [hF]
  rw [e1, e2] at tangent
  linarith

/-- The most that `a * t + M * t ^ 2 / 2` is for `t` from 0 to `T`, for a slope `a` that is at least 0. -/
noncomputable def sideRise (a M T : ℝ) : ℝ :=
  if M < 0 ∧ a ≤ -M * T then a ^ 2 / (2 * -M) else T * (a + M * T / 2)

/-- **The rise on one side** (Theorem 10a). -/
theorem side_ceiling {a M T s t : ℝ} (ha : 0 ≤ a) (hs : s ≤ a) (ht : 0 ≤ t) (hT : t ≤ T) :
    s * t + M * t ^ 2 / 2 ≤ sideRise a M T ∧ 0 ≤ sideRise a M T := by
  have h1 : s * t ≤ a * t := mul_le_mul_of_nonneg_right hs ht
  have hT0 : 0 ≤ T := ht.trans hT
  unfold sideRise
  split_ifs with h
  · have hM : 0 < -M := by linarith [h.1]
    refine ⟨?_, by positivity⟩
    rw [le_div_iff₀ (by positivity)]
    nlinarith [sq_nonneg (-M * t - a)]
  · have key : ∀ u, 0 ≤ u → u ≤ T → a * u + M * u ^ 2 / 2 ≤ T * (a + M * T / 2) := by
      intro u hu huT
      by_cases hM : M < 0
      · have h2 : -M * T < a := not_le.mp fun h3 => h ⟨hM, h3⟩
        nlinarith [mul_nonneg (sub_nonneg.mpr huT) (show 0 ≤ a + M * T by linarith),
          mul_nonneg (sub_nonneg.mpr huT) (mul_nonneg (show 0 ≤ -M by linarith) (sub_nonneg.mpr huT))]
      · have hM := not_lt.mp hM
        have h3 : u ^ 2 ≤ T ^ 2 := pow_le_pow_left₀ hu huT 2
        nlinarith [mul_le_mul_of_nonneg_left huT ha, mul_le_mul_of_nonneg_left h3 hM]
    refine ⟨by linarith [key t ht hT], ?_⟩
    simpa using key 0 le_rfl hT0

/-! ## In the rate -/

/-- **What a better rate adds** (Theorem 10b), for every `f > 0`. `g` is concave in the rate, counted from that of the line. If
its slope at 1 is at most `s` in size, and it bends by at least `μ` within `f` of 1, with `s ≤ f * μ`, it is nowhere more than
`s ^ 2 / (2 μ)` above its value at 1. -/
theorem gain_any {g g' g'' : ℝ → ℝ} {f s μ : ℝ} (hμ : 0 < μ) (hc : ConcaveOn ℝ (Ioi 0) g)
    (h1 : ∀ x, 0 < x → HasDerivAt g (g' x) x) (h2 : ∀ x, 0 < x → HasDerivAt g' (g'' x) x)
    (hb : ∀ x, 0 < x → |x - 1| ≤ f → g'' x ≤ -μ) (hs : |g' 1| ≤ s) (hsf : s ≤ f * μ) {x : ℝ}
    (hx : 0 < x) : g x ≤ g 1 + s ^ 2 / (2 * μ) := by
  have hs0 : 0 ≤ s := (abs_nonneg _).trans hs
  have hf : 0 ≤ f := by
    by_contra hcon
    nlinarith [mul_neg_of_neg_of_pos (not_le.mp hcon) hμ]
  obtain ⟨hs1, hs2⟩ := abs_le.mp hs
  set I : Set ℝ := Ioi 0 ∩ Icc (1 - f) (1 + f) with hI
  have hconv : Convex ℝ I := (convex_Ioi 0).inter (convex_Icc _ _)
  have one : (1:ℝ) ∈ I := ⟨mem_Ioi.mpr one_pos, by linarith, by linarith⟩
  have hb' : ∀ y ∈ I, g'' y ≤ -μ := fun y hy =>
    hb y hy.1 (abs_le.mpr ⟨by linarith [hy.2.1], by linarith [hy.2.2]⟩)
  have near : ∀ y ∈ I, g y ≤ g 1 + s ^ 2 / (2 * μ) := by
    intro y hy
    have h3 := below_parabola hconv one hy (fun t ht => h1 t ht.1) (fun t ht => h2 t ht.1) hb'
    have h6 : g' 1 * (y - 1) - μ * (y - 1) ^ 2 / 2 ≤ g' 1 ^ 2 / (2 * μ) := by
      rw [le_div_iff₀ (by positivity)]
      nlinarith [sq_nonneg (μ * (y - 1) - g' 1)]
    have h7 : g' 1 ^ 2 / (2 * μ) ≤ s ^ 2 / (2 * μ) := by
      gcongr ?_ / _
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hs 2
    linarith
  -- the slope falls at a rate of at least `μ`
  have anti : AntitoneOn (fun x => g' x + μ * x) I := by
    have d : ∀ x ∈ I, HasDerivAt (fun x => g' x + μ * x) (g'' x + μ) x := by
      intro x hx
      exact ((h2 x hx.1).add ((hasDerivAt_id x).const_mul μ)).congr_deriv (by ring)
    refine antitoneOn_of_deriv_nonpos hconv
      (fun x hx => (d x hx).continuousAt.continuousWithinAt)
      (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt)
      fun x hx => ?_
    rw [(d x (interior_subset hx)).deriv]; linarith [hb' x (interior_subset hx)]
  by_cases c1 : x < 1 - f
  · -- further down it rises towards `1 - f`
    have hy : (1 - f) ∈ I := ⟨mem_Ioi.mpr (by linarith), le_rfl, by linarith⟩
    have h3 : g' 1 + μ * 1 ≤ g' (1 - f) + μ * (1 - f) := anti hy one (by linarith)
    have h4 := hc.le_slope_of_hasDerivAt (mem_Ioi.mpr hx) hy.1 c1 (h1 _ hy.1)
    rw [slope_def_field, le_div_iff₀ (by linarith)] at h4
    have h5 : 0 ≤ g' (1 - f) := by nlinarith
    have h6 := mul_nonneg h5 (show 0 ≤ 1 - f - x by linarith)
    linarith [near _ hy]
  by_cases c2 : 1 + f < x
  · have hy : (1 + f) ∈ I := ⟨mem_Ioi.mpr (by linarith), by linarith, le_rfl⟩
    have h3 : g' (1 + f) + μ * (1 + f) ≤ g' 1 + μ * 1 := anti one hy (by linarith)
    have h4 := hc.slope_le_of_hasDerivAt hy.1 (mem_Ioi.mpr hx) c2 (h1 _ hy.1)
    rw [slope_def_field, div_le_iff₀ (by linarith)] at h4
    have h5 : g' (1 + f) ≤ 0 := by nlinarith
    have h6 := mul_nonpos_of_nonpos_of_nonneg h5 (show 0 ≤ x - (1 + f) by linarith)
    linarith [near _ hy]
  exact near x ⟨mem_Ioi.mpr hx, not_lt.mp c1, not_lt.mp c2⟩

/-- Where the slope at 1 is not above 0 only a lower rate can add, and at most what the slope is below 0. -/
theorem gain_falling {g : ℝ → ℝ} {c d : ℝ} (hc : ConcaveOn ℝ (Ioi 0) g) (h1 : HasDerivAt g c 1) (h0 : c ≤ 0)
    (hd : -d ≤ c) {x : ℝ} (hx : 0 < x) : g x ≤ g 1 + d := by
  have hd0 : 0 ≤ d := by linarith
  rcases lt_trichotomy x 1 with h | rfl | h
  · have h4 := hc.le_slope_of_hasDerivAt (mem_Ioi.mpr hx) (mem_Ioi.mpr one_pos) h h1
    rw [slope_def_field, le_div_iff₀ (by linarith)] at h4
    nlinarith
  · linarith
  · have h4 := hc.slope_le_of_hasDerivAt (mem_Ioi.mpr one_pos) (mem_Ioi.mpr hx) h h1
    rw [slope_def_field, div_le_iff₀ (by linarith)] at h4
    nlinarith

/-! ## The functions of a hazard -/

/-- `z / (exp z - 1)`: the slope of `log (1 - exp (-z))` in `log z` -/
noncomputable def etaOf (z : ℝ) : ℝ := z / (exp z - 1)

/-- `1 - ((z / 2) / sinh (z / 2)) ^ 2` -/
noncomputable def chiOf (z : ℝ) : ℝ := 1 - (z / 2 / sinh (z / 2)) ^ 2

lemma chiOf_eq (z : ℝ) : chiOf z = 1 - cschPart z := by
  unfold chiOf cschPart
  rw [div_div]

lemma expm1_pos {z : ℝ} (hz : 0 < z) : 0 < exp z - 1 := by linarith [add_one_lt_exp hz.ne']

lemma etaOf_pos {z : ℝ} (hz : 0 < z) : 0 < etaOf z := div_pos hz (expm1_pos hz)

lemma etaOf_lt_one {z : ℝ} (hz : 0 < z) : etaOf z < 1 := by
  unfold etaOf
  rw [div_lt_one (expm1_pos hz)]; linarith [add_one_lt_exp hz.ne']

lemma hasDeriv_etaOf {z : ℝ} (hz : 0 < z) :
    HasDerivAt etaOf (etaOf z * (1 - z - etaOf z) / z) z := by
  have h := (hasDerivAt_id z).div ((hasDerivAt_exp z).sub_const 1) (expm1_pos hz).ne'
  refine h.congr_deriv ?_
  have := (expm1_pos hz).ne'
  unfold etaOf
  simp only [id]
  field_simp
  ring

/-- `log (1 - exp (-z))` -/
lemma hasDeriv_logFail {z : ℝ} (hz : 0 < z) :
    HasDerivAt (fun z => log (1 - exp (-z))) (etaOf z / z) z := by
  have h0 : 0 < 1 - exp (-z) := by
    have : exp (-z) < 1 := by rw [exp_lt_one_iff]; linarith
    linarith
  have h1 : HasDerivAt (fun z => 1 - exp (-z)) (exp (-z)) z := by
    simpa using ((hasDerivAt_neg z).exp).const_sub 1
  refine (h1.log h0.ne').congr_deriv ?_
  have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  have := (expm1_pos hz).ne'
  unfold etaOf
  rw [div_div, div_eq_div_iff h0.ne' (by positivity)]
  linear_combination z * e

lemma chiOf_mono {v w : ℝ} (hv : 0 < v) (h : v ≤ w) : chiOf v ≤ chiOf w := by
  rw [chiOf_eq, chiOf_eq]
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · linarith [cschPart_lt hv h]

lemma chiOf_nonneg {v : ℝ} (hv : 0 < v) : 0 ≤ chiOf v := by
  rw [chiOf_eq]; linarith [cschPart_lt_one hv]

/-- `1 - z - η` is at most 0 and falls: `z + η` is `u coth u + u` at `u = z / 2`. -/
lemma restOf_eq {z : ℝ} (hz : 0 < z) : 1 - z - etaOf z = 1 - z / 2 - cothPart z := by
  have h := rateSlope_eq one_pos hz
  rw [one_mul] at h
  have e : rateSlope 1 z * z = etaOf z := by unfold rateSlope etaOf; rw [one_mul]; ring
  linarith

lemma restOf_anti {v w : ℝ} (hv : 0 < v) (h : v ≤ w) : 1 - w - etaOf w ≤ 1 - v - etaOf v := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · rw [restOf_eq hv, restOf_eq (hv.trans h)]; linarith [cothPart_lt hv h]

lemma restOf_neg {z : ℝ} (hz : 0 < z) : 1 - z - etaOf z < 0 := by
  rw [restOf_eq hz]; linarith [one_lt_cothPart hz]

lemma etaOf_anti {v w : ℝ} (hv : 0 < v) (h : v ≤ w) : etaOf w ≤ etaOf v := by
  have : AntitoneOn etaOf (Ioi 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ioi 0)
      (fun x hx => (hasDeriv_etaOf hx).continuousAt.continuousWithinAt)
      (fun x hx => (hasDeriv_etaOf (interior_subset hx)).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    have hx : 0 < x := interior_subset hx
    rw [(hasDeriv_etaOf hx).deriv]
    exact div_nonpos_of_nonpos_of_nonneg
      (mul_nonpos_of_nonneg_of_nonpos (etaOf_pos hx).le (restOf_neg hx).le) hx.le
  exact this hv (hv.trans_le h) h

/-- `sinh u ^ 3 > u ^ 3 cosh u` -/
lemma cosh_lt_cube {u : ℝ} (hu : 0 < u) : u ^ 3 * cosh u < sinh u ^ 3 := by
  -- `sinh u / cosh u ^ (1/3) - u` rises from 0
  set T : ℝ → ℝ := fun x => sinh x * cosh x ^ (-(1 / 3) : ℝ) - x with hT
  have d : ∀ x, HasDerivAt T (cosh x * cosh x ^ (-(1 / 3) : ℝ) +
      sinh x * (sinh x * (-(1 / 3)) * cosh x ^ (-(1 / 3) - 1 : ℝ)) - 1) x := fun x =>
    ((hasDerivAt_sinh x).mul ((hasDerivAt_cosh x).rpow_const (Or.inl (cosh_pos x).ne'))).sub (hasDerivAt_id x)
  have mono : StrictMonoOn T (Ici 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt) ?_
    intro x hx
    rw [interior_Ici] at hx
    rw [(d x).deriv]
    set w := cosh x ^ (1 / 3 : ℝ) with hw
    have hc := cosh_pos x
    have hw0 : 0 < w := rpow_pos_of_pos hc _
    have hw3 : w ^ 3 = cosh x := by
      rw [hw, ← rpow_natCast, ← rpow_mul hc.le]; norm_num
    have h1 : 1 < cosh x := one_lt_cosh.mpr (ne_of_gt hx)
    have hw1 : 1 < w := by
      by_contra hcon
      have := pow_le_one₀ (n := 3) hw0.le (not_lt.mp hcon)
      rw [hw3] at this; linarith
    have e1 : cosh x ^ (-(1 / 3) : ℝ) = w⁻¹ := by rw [rpow_neg hc.le]
    have e2 : cosh x ^ (-(1 / 3) - 1 : ℝ) = (w ^ 4)⁻¹ := by
      rw [show (-(1 / 3) - 1 : ℝ) = -(1 / 3 * 4) by norm_num, rpow_neg hc.le, rpow_mul hc.le, ← hw]
      norm_cast
    have e3 : sinh x ^ 2 = w ^ 6 - 1 := by
      have := cosh_sq x
      rw [show w ^ 6 = (w ^ 3) ^ 2 by ring, hw3]; linarith
    rw [e1, e2, ← hw3]
    have e4 : w ^ 3 * w⁻¹ + sinh x * (sinh x * (-(1 / 3)) * (w ^ 4)⁻¹) - 1 =
        (w ^ 2 - 1) ^ 2 * (2 * w ^ 2 + 1) / (3 * w ^ 4) := by
      field_simp
      linear_combination (-1) * e3
    rw [e4]
    have : 0 < w ^ 2 - 1 := by nlinarith
    positivity
  have h := mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hu.le) hu
  simp only [hT, sinh_zero, zero_mul, sub_zero] at h
  have hc := cosh_pos u
  rw [rpow_neg hc.le] at h
  have hw0 : 0 < cosh u ^ (1 / 3 : ℝ) := rpow_pos_of_pos hc _
  have hw3 : (cosh u ^ (1 / 3 : ℝ)) ^ 3 = cosh u := by
    rw [← rpow_natCast, ← rpow_mul hc.le]; norm_num
  have h2 : u * cosh u ^ (1 / 3 : ℝ) < sinh u := by
    rw [← div_eq_mul_inv] at h
    rw [← lt_div_iff₀ hw0]; linarith
  have h3 := pow_lt_pow_left₀ h2 (by positivity) (n := 3) (by norm_num)
  rwa [mul_pow, hw3] at h3

lemma chiSq_eq {z : ℝ} (hz : 0 < z) :
    chiOf z / z ^ 2 = (1 / (z / 2) ^ 2 - 1 / sinh (z / 2) ^ 2) / 4 := by
  have := (sinh_half_pos hz).ne'
  unfold chiOf
  field_simp
  ring

/-- `χ(z) / z ^ 2` falls. -/
lemma chiSq_anti {v w : ℝ} (hv : 0 < v) (h : v ≤ w) : chiOf w / w ^ 2 ≤ chiOf v / v ^ 2 := by
  have d : ∀ u : ℝ, 0 < u → HasDerivAt (fun u : ℝ => (1 / u ^ 2 - 1 / sinh u ^ 2) / 4)
      ((-(2 / u ^ 3) + 2 * cosh u / sinh u ^ 3) / 4) u := by
    intro u hu
    have hs : 0 < sinh u := sinh_pos_iff.mpr hu
    have h1 := ((hasDerivAt_id u).pow 2).inv (by simpa using hu.ne')
    have h2 := ((hasDerivAt_sinh u).pow 2).inv (by simpa using hs.ne')
    have h3 := (h1.sub h2).div_const 4
    refine (h3.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
    · simp only [id, Pi.pow_apply]
      field_simp
      ring
    · simp only [one_div, Pi.sub_apply, Pi.pow_apply, Pi.inv_apply, id]
  have anti : AntitoneOn (fun u : ℝ => (1 / u ^ 2 - 1 / sinh u ^ 2) / 4) (Ioi 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ioi 0)
      (fun x hx => (d x hx).continuousAt.continuousWithinAt)
      (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) ?_
    intro u hu
    have hu : 0 < u := interior_subset hu
    have hs : 0 < sinh u := sinh_pos_iff.mpr hu
    rw [(d u hu).deriv]
    have h1 : 2 * cosh u / sinh u ^ 3 ≤ 2 / u ^ 3 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      linarith [cosh_lt_cube hu]
    linarith
  rw [chiSq_eq hv, chiSq_eq (hv.trans_le h)]
  exact anti (mem_Ioi.mpr (by linarith)) (mem_Ioi.mpr (by linarith [hv.trans_le h])) (by linarith)

/-- A function that is 0 at 0 and does not fall after it is at least 0. -/
lemma nonneg_of_deriv {F F' : ℝ → ℝ} (h0 : F 0 = 0) (d : ∀ x, HasDerivAt F (F' x) x)
    (hF : ∀ x, 0 < x → 0 ≤ F' x) : ∀ x, 0 ≤ x → 0 ≤ F x := by
  have : MonotoneOn F (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt)
      (fun x _ => (d x).differentiableAt.differentiableWithinAt) ?_
    intro x hx; rw [interior_Ici] at hx; rw [(d x).deriv]; exact hF x hx
  intro x hx
  rw [← h0]; exact this (mem_Ici.mpr le_rfl) (mem_Ici.mpr hx) hx

/-- `χ(z)` is at most `z ^ 2 / 12`. -/
lemma chiOf_le {z : ℝ} (hz : 0 < z) : chiOf z ≤ z ^ 2 / 12 := by
  -- three times the derivative of `6 u ^ 2 - (3 - u ^ 2) (cosh (2 u) - 1)`, in `w = 2 u = z`
  have k2 := nonneg_of_deriv (F := fun w => 5 / 2 - 5 / 2 * cosh w + w * sinh w + w ^ 2 / 4 * cosh w)
    (F' := fun w => 3 / 2 * (w * cosh w - sinh w) + w ^ 2 / 4 * sinh w) (by simp) (fun w => by
      have h1 := (hasDerivAt_cosh w).const_mul (5 / 2)
      have h2 := (hasDerivAt_id w).mul (hasDerivAt_sinh w)
      have h3 := (((hasDerivAt_id w).pow 2).div_const 4).mul (hasDerivAt_cosh w)
      exact (((h1.const_sub (5 / 2)).add h2).add h3).congr_deriv (by simp only [id, Pi.pow_apply]; ring)) (fun w hw => by
      have := sinh_lt_u_cosh hw
      have := sinh_pos_iff.mpr hw
      have : 0 ≤ w * cosh w - sinh w := by linarith
      positivity)
  have k1 := nonneg_of_deriv (F := fun w => 3 * w + w / 2 * (cosh w - 1) - (3 - w ^ 2 / 4) * sinh w)
    (F' := fun w => 5 / 2 - 5 / 2 * cosh w + w * sinh w + w ^ 2 / 4 * cosh w) (by simp) (fun w => by
      have h1 := (hasDerivAt_id w).const_mul 3
      have h2 := ((hasDerivAt_id w).div_const 2).mul ((hasDerivAt_cosh w).sub_const 1)
      have h3 := ((((hasDerivAt_id w).pow 2).div_const 4).const_sub 3).mul (hasDerivAt_sinh w)
      exact ((h1.add h2).sub h3).congr_deriv (by simp only [id, Pi.pow_apply]; ring)) (fun w hw => k2 w hw.le)
  have k0 := nonneg_of_deriv (F := fun w => 3 * w ^ 2 / 2 - (3 - w ^ 2 / 4) * (cosh w - 1))
    (F' := fun w => 3 * w + w / 2 * (cosh w - 1) - (3 - w ^ 2 / 4) * sinh w) (by simp) (fun w => by
      have h1 := (((hasDerivAt_id w).pow 2).const_mul 3).div_const 2
      have h3 := ((((hasDerivAt_id w).pow 2).div_const 4).const_sub 3).mul ((hasDerivAt_cosh w).sub_const 1)
      exact (h1.sub h3).congr_deriv (by simp only [id, Pi.pow_apply]; ring)) (fun w hw => k1 w hw.le) z hz.le
  have hs := sinh_half_pos hz
  have e : cosh z - 1 = 2 * sinh (z / 2) ^ 2 := by
    have h1 := cosh_two_mul (z / 2)
    have h2 := cosh_sq (z / 2)
    rw [show 2 * (z / 2) = z by ring] at h1
    linarith
  simp only [e] at k0
  have e2 : chiOf z = (sinh (z / 2) ^ 2 - z ^ 2 / 4) / sinh (z / 2) ^ 2 := by
    unfold chiOf; field_simp; ring
  rw [e2, div_le_iff₀ (by positivity)]
  nlinarith

end Surpyval

#print axioms Surpyval.side_ceiling
#print axioms Surpyval.gain_any
#print axioms Surpyval.gain_falling
#print axioms Surpyval.chiSq_anti
#print axioms Surpyval.chiOf_le
