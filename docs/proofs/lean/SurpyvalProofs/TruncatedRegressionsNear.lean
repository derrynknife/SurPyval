import SurpyvalProofs.TruncatedRegressionsNormalRows
import SurpyvalProofs.TruncatedRegressionsWindow

/-!
# Next to the fit: the ellipsoid, formula (1), and the logistic and the smallest value's law

Lemmas 14 and 15 of `docs/proofs/truncated_regressions.rst`. A matrix is spoken of by its quadratic form: the second slope of a function along a direction. *Above* means that the form is no lower in any direction.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.TruncatedRegressions

open WeibullRegressions (q eps qBend eps_pos eps_lt_one eps_gt qBend_pos hasDeriv_q hasDeriv_eps)

/-! ## The ellipsoid -/

section ellipsoid
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {n : ℕ}

/-- The ellipsoid of all `θ̂ + S w`, `|w| ≤ R`. -/
def ellipsoid (fit : E) (S : EuclideanSpace ℝ (Fin n) →L[ℝ] E) (R : ℝ) : Set E := {θ | ∃ w, ‖w‖ ≤ R ∧ θ = fit + S w}

/-- It is convex and compact. -/
lemma ellipsoid_convex_compact (fit : E) (S : EuclideanSpace ℝ (Fin n) →L[ℝ] E) (R : ℝ) : Convex ℝ (ellipsoid fit S R) ∧ IsCompact (ellipsoid fit S R) := by
  have e : ellipsoid fit S R = (fun w => fit + S w) '' Metric.closedBall 0 R := by
    ext θ; constructor
    · rintro ⟨w, h, rfl⟩; exact ⟨w, by simpa using h, rfl⟩
    · rintro ⟨w, h, rfl⟩; exact ⟨w, by simpa using h, rfl⟩
  constructor
  · rintro _ ⟨u, hu, rfl⟩ _ ⟨v, hv, rfl⟩ a b ha hb hab
    refine ⟨a • u + b • v, ?_, ?_⟩
    · calc _ ≤ ‖a • u‖ + ‖b • v‖ := norm_add_le _ _
        _ = a * ‖u‖ + b * ‖v‖ := by rw [norm_smul, norm_smul, Real.norm_of_nonneg ha, Real.norm_of_nonneg hb]
        _ ≤ a * R + b * R := add_le_add (mul_le_mul_of_nonneg_left hu ha) (mul_le_mul_of_nonneg_left hv hb)
        _ = R := by rw [← add_mul, hab, one_mul]
    · obtain rfl : a = 1 - b := by linarith
      rw [map_add, map_smul, map_smul]; module
  · rw [e]; exact (isCompact_closedBall 0 R).image (by fun_prop)

/-- A linear function moves by at most `R |S'c|` on it. (`‖c ∘ S‖` is the length of `S'c`.) -/
theorem ellipsoid_moves {fit θ : E} {S : EuclideanSpace ℝ (Fin n) →L[ℝ] E} {R : ℝ} (h : θ ∈ ellipsoid fit S R) (c : E →L[ℝ] ℝ) : |c θ - c fit| ≤ R * ‖c.comp S‖ := by
  obtain ⟨w, hw, rfl⟩ := h
  rw [map_add, add_sub_cancel_left]
  have := (c.comp S).le_opNorm w
  rw [Real.norm_eq_abs] at this
  exact this.trans (by rw [mul_comm]; exact mul_le_mul_of_nonneg_right hw (norm_nonneg _))

/-- `R |S'(c₁ + v c₂)|` is convex in `v`: so on a stretch it is no larger than at one of its ends. -/
theorem ellipsoid_ends (S : EuclideanSpace ℝ (Fin n) →L[ℝ] E) {R : ℝ} (hR : 0 ≤ R) (c1 c2 : E →L[ℝ] ℝ) {x y v : ℝ} (h1 : x ≤ v) (h2 : v ≤ y) :
    R * ‖(c1 + v • c2).comp S‖ ≤ max (R * ‖(c1 + x • c2).comp S‖) (R * ‖(c1 + y • c2).comp S‖) := by
  have cv : ConvexOn ℝ univ fun v : ℝ => R * ‖(c1 + v • c2).comp S‖ := by
    refine ⟨convex_univ, fun a _ b _ s t hs ht hst => ?_⟩
    have e : (c1 + (s • a + t • b) • c2).comp S = s • (c1 + a • c2).comp S + t • (c1 + b • c2).comp S := by
      refine ContinuousLinearMap.ext fun w => ?_
      simp only [ContinuousLinearMap.comp_apply, _root_.add_apply, _root_.smul_apply, smul_eq_mul]
      linear_combination -(c1 (S w)) * hst
    show R * ‖(c1 + (s • a + t • b) • c2).comp S‖ ≤ s • (R * ‖(c1 + a • c2).comp S‖) + t • (R * ‖(c1 + b • c2).comp S‖)
    rw [e]
    have := norm_add_le (s • (c1 + a • c2).comp S) (t • (c1 + b • c2).comp S)
    rw [norm_smul, norm_smul, Real.norm_of_nonneg hs, Real.norm_of_nonneg ht] at this
    have := mul_le_mul_of_nonneg_left this hR
    simp only [smul_eq_mul]; linarith
  exact cv.le_max_of_mem_Icc (mem_univ x) (mem_univ y) ⟨h1, h2⟩

end ellipsoid

/-- **Formula (1)** of truncated_regressions.rst, along any direction, on which `t0` and `e` have the numbers `a` and `u`: with `t = t0 + δ e`, `|δ| ≤ Δ` and `0 < ε < 1`. -/
theorem square_between {a u δ Δ ε : ℝ} (hδ : |δ| ≤ Δ) (h0 : 0 < ε) (h1 : ε < 1) :
    (1 - ε) * a ^ 2 - (1 / ε - 1) * Δ ^ 2 * u ^ 2 ≤ (a + δ * u) ^ 2 ∧ (a + δ * u) ^ 2 ≤ (1 + ε) * a ^ 2 + (1 + 1 / ε) * Δ ^ 2 * u ^ 2 := by
  have d2 : (δ * u) ^ 2 ≤ Δ ^ 2 * u ^ 2 := by
    rw [mul_pow]; exact mul_le_mul_of_nonneg_right (by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hδ 2) (sq_nonneg _)
  have i1 : 1 < 1 / ε := by rw [lt_div_iff₀ h0]; linarith
  constructor
  · have e : (a + δ * u) ^ 2 - ((1 - ε) * a ^ 2 - (1 / ε - 1) * (δ * u) ^ 2) = (ε * a + δ * u) ^ 2 / ε := by field_simp; ring
    have := div_nonneg (sq_nonneg (ε * a + δ * u)) h0.le
    have := mul_le_mul_of_nonneg_left d2 (sub_pos.2 i1).le
    linarith
  · have e : (1 + ε) * a ^ 2 + (1 + 1 / ε) * (δ * u) ^ 2 - (a + δ * u) ^ 2 = (ε * a - δ * u) ^ 2 / ε := by field_simp; ring
    have := div_nonneg (sq_nonneg (ε * a - δ * u)) h0.le
    have := mul_le_mul_of_nonneg_left d2 (show 0 ≤ 1 + 1 / ε by linarith)
    linarith

/-! ## Lemma 14: the logistic law -/

/-- `π(z) = e^z / (1 + e^z)²`. -/
noncomputable def piOf (z : ℝ) : ℝ := exp z / (1 + exp z) ^ 2

lemma piOf_eq (z : ℝ) : piOf z = 1 / (2 + exp |z| + exp (-|z|)) := by
  have k : ∀ z : ℝ, exp z / (1 + exp z) ^ 2 = 1 / (2 + exp z + exp (-z)) := fun z => by
    have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
    have := exp_pos z; have := exp_pos (-z)
    rw [div_eq_div_iff (by positivity) (by positivity)]; linear_combination e
  rw [piOf, k]
  rcases abs_cases z with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
  rw [neg_neg]; ring

/-- `π` falls with `|z|`. -/
lemma piOf_falls {y z : ℝ} (h : |y| ≤ |z|) : piOf z ≤ piOf y := by
  rw [piOf_eq, piOf_eq]
  have p := exp_pos |y|; have p' := exp_pos (-|y|); have p'' := exp_pos |z|; have p3 := exp_pos (-|z|)
  refine one_div_le_one_div_of_le (by positivity) ?_
  have := cosh_le_cosh.2 (show |(|y|)| ≤ |(|z|)| by simpa using h)
  rw [cosh_eq, cosh_eq] at this; linarith

/-- **Lemma 14** of truncated_regressions.rst, the terms `w ζ(z)`. Along a line on which `z` has the slope `c`, `ζ(z)` has the second slope `π(z) c²`. If `z` is within `ρ` of `ẑ`, `π(z)` is between `π` at `|ẑ| + ρ` and at `max(|ẑ| - ρ, 0)`. -/
theorem zeta_bend (z0 c t : ℝ) :
    HasDerivAt (fun t => zeta (z0 + t * c)) (logisF (z0 + t * c) * c) t ∧ HasDerivAt (fun t => logisF (z0 + t * c) * c) (piOf (z0 + t * c) * c ^ 2) t ∧
      ∀ {z zh ρ : ℝ}, |z - zh| ≤ ρ → piOf (|zh| + ρ) ≤ piOf z ∧ piOf z ≤ piOf (max (|zh| - ρ) 0) := by
  have l : HasDerivAt (fun t : ℝ => z0 + t * c) c t := by simpa using ((hasDerivAt_id t).mul_const c).const_add z0
  obtain ⟨d1, d2, -⟩ := zeta_slopes (z0 + t * c)
  have e : logisDens (z0 + t * c) = piOf (z0 + t * c) := by
    have : logisDens (z0 + t * c) = logisF (z0 + t * c) * (1 - logisF (z0 + t * c)) := rfl
    rw [this, logisF_eq, piOf]; have := exp_pos (z0 + t * c); field_simp; ring
  refine ⟨HasDerivAt.comp (h₂ := zeta) t d1 l, ((HasDerivAt.comp (h₂ := logisF) t d2 l).mul_const c).congr_deriv (by rw [e]; ring), fun {z zh ρ} h => ⟨piOf_falls ?_, piOf_falls ?_⟩⟩
  · have := abs_sub_abs_le_abs_sub z zh
    rw [abs_of_nonneg (add_nonneg (abs_nonneg zh) ((abs_nonneg _).trans h))]; linarith
  · have := abs_sub_abs_le_abs_sub zh z
    rw [abs_sub_comm] at this
    rw [abs_of_nonneg (le_max_right _ _)]; exact max_le (by linarith) (abs_nonneg _)

/-- `log b` has the second slope `-1/b²` times the square of the slope of `b`. -/
theorem log_bend {b β : ℝ} (hb : 0 < b) : HasDerivAt (fun t : ℝ => log (b + t * β)) (β / b) 0 ∧ HasDerivAt (fun t : ℝ => β / (b + t * β)) (-(1 / b ^ 2) * β ^ 2) 0 := by
  have l : HasDerivAt (fun t : ℝ => b + t * β) β 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const β).const_add b
  have n0 : b + 0 * β ≠ 0 := by simpa using hb.ne'
  constructor
  · simpa using l.log n0
  · refine ((hasDerivAt_const (0 : ℝ) β).div l n0).congr_deriv ?_
    simp only [zero_mul, add_zero, zero_sub]; ring

/-- Lazarević's inequality: `y³ cosh y ≤ sinh³ y` for `y ≥ 0`. -/
lemma lazarevic {y : ℝ} (hy : 0 ≤ y) : y ^ 3 * cosh y ≤ sinh y ^ 3 := by
  -- `sinh y / (cosh y)^(1/3) - y` rises from 0
  have c0 : ∀ y, 0 < cosh y := cosh_pos
  let k : ℝ → ℝ := fun y => cosh y ^ (-(1 / 3 : ℝ))
  have dk : ∀ y, HasDerivAt k (sinh y * (-(1 / 3 : ℝ)) * cosh y ^ (-(1 / 3 : ℝ) - 1)) y := fun y => (hasDerivAt_cosh y).rpow_const (Or.inl (c0 y).ne')
  have d : ∀ y, HasDerivAt (fun y => sinh y * k y - y) (cosh y * k y + sinh y * (sinh y * (-(1 / 3 : ℝ)) * cosh y ^ (-(1 / 3 : ℝ) - 1)) - 1) y := fun y =>
    ((hasDerivAt_sinh y).mul (dk y)).sub (hasDerivAt_id y)
  have nn : ∀ y, 0 ≤ cosh y * k y + sinh y * (sinh y * (-(1 / 3 : ℝ)) * cosh y ^ (-(1 / 3 : ℝ) - 1)) - 1 := fun y => by
    -- with `u = k(y)`, `u³ cosh y = 1`; the slope is `(2/3) c u + (1/3) u / c - 1`
    set c := cosh y
    set u := k y with hu
    have cp : 0 < c := c0 y
    have up : 0 < u := rpow_pos_of_pos cp _
    have e1 : c ^ (-(1 / 3 : ℝ) - 1) = u / c := by rw [rpow_sub cp, rpow_one]
    have e3 : u ^ 3 * c = 1 := by
      have : u ^ 3 = c ^ (-1 : ℝ) := by rw [hu]; show (c ^ (-(1 / 3 : ℝ))) ^ 3 = _; rw [← rpow_natCast, ← rpow_mul cp.le]; norm_num
      rw [this, rpow_neg_one, inv_mul_cancel₀ cp.ne']
    have s2 : sinh y ^ 2 = c ^ 2 - 1 := by have := cosh_sq y; linarith
    rw [e1]
    have e4 : c * u + sinh y * (sinh y * (-(1 / 3 : ℝ)) * (u / c)) - 1 = 2 / 3 * (c * u) + 1 / 3 * (u / c) - 1 := by
      field_simp; ring_nf; rw [s2]; ring
    rw [e4]
    -- `s = c u`: `u / c = 1 / s²`, and `2 s³ + 1 ≥ 3 s²`
    set s := c * u
    have sp : 0 < s := mul_pos cp up
    have e5 : u / c = 1 / s ^ 2 := by
      rw [div_eq_div_iff cp.ne' (by positivity)]
      have : u * s ^ 2 = u ^ 3 * c * c := by simp only [s]; ring
      rw [this, e3]
    rw [e5]
    have e6 : 2 / 3 * s + 1 / 3 * (1 / s ^ 2) - 1 = (s - 1) ^ 2 * (2 * s + 1) / (3 * s ^ 2) := by field_simp; ring
    rw [e6]; positivity
  have m := monotone_of_hasDerivAt_nonneg d nn hy
  simp only [sinh_zero, zero_mul, sub_zero] at m
  have le : y ≤ sinh y * k y := by linarith
  have k3 : k y ^ 3 * cosh y = 1 := by
    have : k y ^ 3 = cosh y ^ (-1 : ℝ) := by show (cosh y ^ (-(1 / 3 : ℝ))) ^ 3 = _; rw [← rpow_natCast, ← rpow_mul (c0 y).le]; norm_num
    rw [this, rpow_neg_one, inv_mul_cancel₀ (c0 y).ne']
  calc y ^ 3 * cosh y ≤ (sinh y * k y) ^ 3 * cosh y := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hy le 3) (c0 y).le
    _ = sinh y ^ 3 * (k y ^ 3 * cosh y) := by ring
    _ = _ := by rw [k3, mul_one]

/-- The variance on a stretch of the length `w = B - A`: `1/b² - w² / (4 sinh²(b w / 2))` for `b > 0`. -/
lemma varIn_eq {A B b : ℝ} (hAB : A < B) (hb : 0 < b) : varIn A B b = 1 / b ^ 2 - (B - A) ^ 2 / (4 * sinh (b * (B - A) / 2) ^ 2) := by
  have w0 := sub_pos.2 hAB
  have gp : ∀ x : ℝ, 0 < x → 0 < exp (x * B) - exp (x * A) := fun x hx => sub_pos.2 (exp_lt_exp.2 (by nlinarith))
  -- `J` in plain form near `b`, and its slopes
  have e1 : ∀ x : ℝ, 0 < x → meanIn A B x = (B * exp (x * B) - A * exp (x * A)) / (exp (x * B) - exp (x * A)) - x⁻¹ := fun x hx => by
    refine (J_slopes hAB x).1.unique ?_
    have d : HasDerivAt (fun x : ℝ => log (exp (x * B) - exp (x * A)) - log x) ((B * exp (x * B) - A * exp (x * A)) / (exp (x * B) - exp (x * A)) - x⁻¹) x := by
      have a := ((((hasDerivAt_id x).mul_const B).exp.sub ((hasDerivAt_id x).mul_const A).exp).log (gp x hx).ne').sub (hasDerivAt_log hx.ne')
      refine a.congr_deriv ?_
      simp only [id, one_mul, Pi.sub_apply]; ring
    refine d.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hx] with y hy
    rw [J, whole_eq hAB hy.ne', log_div (gp y hy).ne' hy.ne']
  have d2 : HasDerivAt (fun x : ℝ => (B * exp (x * B) - A * exp (x * A)) / (exp (x * B) - exp (x * A)) - x⁻¹)
      (1 / b ^ 2 - (B - A) ^ 2 * (exp (b * B) * exp (b * A)) / (exp (b * B) - exp (b * A)) ^ 2) b := by
    have hB : HasDerivAt (fun x : ℝ => exp (x * B)) (exp (b * B) * B) b := by simpa using ((hasDerivAt_id b).mul_const B).exp
    have hA : HasDerivAt (fun x : ℝ => exp (x * A)) (exp (b * A) * A) b := by simpa using ((hasDerivAt_id b).mul_const A).exp
    have a := (((hB.const_mul B).sub (hA.const_mul A)).div (hB.sub hA) (gp b hb).ne').sub (hasDerivAt_inv hb.ne')
    refine a.congr_deriv ?_
    have := (gp b hb).ne'
    simp only [Pi.sub_apply]; field_simp; ring
  have u := (J_slopes hAB b).2.1.unique (d2.congr_of_eventuallyEq ((lt_mem_nhds hb).mono fun x hx => e1 x hx))
  rw [u]
  congr 1
  -- `e^(b B) - e^(b A) = 2 sinh(b w / 2) e^(b (A + B) / 2)`
  have s0 : sinh (b * (B - A) / 2) ≠ 0 := (sinh_pos_iff.2 (by positivity)).ne'
  have e2 : (exp (b * B) - exp (b * A)) ^ 2 = 4 * sinh (b * (B - A) / 2) ^ 2 * (exp (b * B) * exp (b * A)) := by
    have x1 : exp (b * B) = exp (b * (B - A) / 2) ^ 2 * exp (b * A) := by rw [sq, ← exp_add, ← exp_add]; ring_nf
    have x2 : exp (b * (B - A) / 2) * exp (-(b * (B - A) / 2)) = 1 := by rw [← exp_add]; simp
    rw [x1, sinh_eq]
    set p := exp (b * (B - A) / 2); set p' := exp (-(b * (B - A) / 2)); set a := exp (b * A)
    linear_combination a ^ 2 * (p ^ 2 * 2 - p * p' - 1) * x2
  rw [e2]; have := exp_pos (b * B); have := exp_pos (b * A); field_simp

/-- **Lemma 14**, its last part: `J''`, the variance of `v`, falls as `b > 0` grows. -/
theorem varIn_falls {A B : ℝ} (hAB : A < B) : AntitoneOn (varIn A B) (Ioi 0) := by
  have w0 := sub_pos.2 hAB
  set w := B - A with hw
  have d : ∀ b ∈ Ioi (0 : ℝ), HasDerivAt (varIn A B) (-2 / b ^ 3 + w ^ 3 * cosh (b * w / 2) / (4 * sinh (b * w / 2) ^ 3)) b := fun b hb => by
    have hb : 0 < b := hb
    have s0 : 0 < sinh (b * w / 2) := sinh_pos_iff.2 (by positivity)
    have ds : HasDerivAt (fun b : ℝ => sinh (b * w / 2)) (cosh (b * w / 2) * (w / 2)) b := by
      have := (((hasDerivAt_id b).mul_const w).div_const 2).sinh
      simpa using this
    have a := ((hasDerivAt_const b (1 : ℝ)).div ((hasDerivAt_id b).pow 2) (by simp only [Pi.pow_apply, id]; positivity)).sub
      ((hasDerivAt_const b (w ^ 2)).div ((ds.pow 2).const_mul 4) (by simp only [Pi.pow_apply]; positivity))
    have b1 : HasDerivAt (fun b : ℝ => 1 / b ^ 2 - w ^ 2 / (4 * sinh (b * w / 2) ^ 2)) (-2 / b ^ 3 + w ^ 3 * cosh (b * w / 2) / (4 * sinh (b * w / 2) ^ 3)) b := by
      refine a.congr_deriv ?_
      simp only [Pi.pow_apply, id]; push_cast; field_simp; ring
    refine b1.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hb] with x hx using varIn_eq hAB hx
  refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun b hb => (d b hb).continuousAt.continuousWithinAt) (fun b hb => (d b (interior_subset hb)).differentiableAt.differentiableWithinAt) fun b hb => ?_
  have hb := interior_subset hb
  rw [(d b hb).deriv]
  have hb : 0 < b := hb
  have s0 : 0 < sinh (b * w / 2) := sinh_pos_iff.2 (by positivity)
  have L := lazarevic (show 0 ≤ b * w / 2 by positivity)
  have : w ^ 3 * cosh (b * w / 2) / (4 * sinh (b * w / 2) ^ 3) ≤ 2 / b ^ 3 := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have e : (b * w / 2) ^ 3 = b ^ 3 * w ^ 3 / 8 := by ring
    rw [e] at L; linarith
  have e2 : -2 / b ^ 3 = -(2 / b ^ 3) := by ring
  rw [e2]; linarith

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.ellipsoid_moves
#print axioms Surpyval.TruncatedRegressions.ellipsoid_ends
#print axioms Surpyval.TruncatedRegressions.square_between
#print axioms Surpyval.TruncatedRegressions.zeta_bend
#print axioms Surpyval.TruncatedRegressions.log_bend
#print axioms Surpyval.TruncatedRegressions.varIn_falls
