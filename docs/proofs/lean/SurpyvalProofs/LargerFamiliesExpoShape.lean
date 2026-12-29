import SurpyvalProofs.LargerFamiliesRows
import SurpyvalProofs.LargerFamiliesExpoWeibull

/-!
Theorem 8 of larger_families.rst: the ExpoWeibull, with the package's `alpha`, `beta` and `mu`. With `z = u / μ + log μ` and
`u = ρ y - a` its log-likelihood is `N (μ log μ - μ)` plus a jointly concave function of `(μ, ρ, a)`, for every kind of row.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesExpoWeibull

namespace Surpyval.LargerFamiliesExpoShape

/-- The package's density of an `ExpoWeibull`, of the log of the age `y` (that of the age `x` is this over `x`), with
`v = (x / alpha) ^ beta`. -/
noncomputable def expow (alpha beta mu y : ℝ) : ℝ :=
  mu * beta * (1 - exp (-(exp y / alpha) ^ beta)) ^ (mu - 1) * ((exp y / alpha) ^ beta * exp (-(exp y / alpha) ^ beta))

/-- `l = log (1 - e^{-v})`, `v = e^z`. -/
noncomputable def ell (z : ℝ) : ℝ := log (1 - exp (-exp z))

lemma one_sub_pos (z : ℝ) : 0 < 1 - exp (-exp z) := by
  have := exp_lt_one_iff.2 (neg_neg_iff_pos.2 (exp_pos z)); linarith

lemma hasDeriv_ell (z : ℝ) : HasDerivAt ell (kap (exp z)) z := by
  have h := (((hasDerivAt_exp z).neg.exp).const_sub 1).log (one_sub_pos z).ne'
  refine h.congr_deriv ?_
  have h1 := one_sub_pos z
  have h2 := exp_gap (exp_pos z)
  have h3 : exp (-exp z) * exp (exp z) = 1 := by rw [← exp_add]; simp
  show -(exp (-exp z) * -exp z) / (1 - exp (-exp z)) = kap (exp z)
  rw [kap, div_eq_div_iff h1.ne' h2.ne']
  linear_combination exp z * h3

lemma hasDeriv_kap (z : ℝ) : HasDerivAt (fun z => kap (exp z)) (-(kap (exp z) * cee (exp z))) z := by
  have h2 := exp_gap (exp_pos z)
  have h := (hasDerivAt_exp z).div (((hasDerivAt_exp z).exp).sub_const 1) h2.ne'
  refine h.congr_deriv ?_
  rw [cee, kap]; field_simp; ring

/-- The part that is jointly concave in the shape `μ` and `u`. -/
noncomputable def epsi (p : ℝ × ℝ) : ℝ :=
  (p.1 - 1) * ell (p.2 / p.1 + log p.1) + (p.2 / p.1 + log p.1) - exp (p.2 / p.1 + log p.1) - (p.1 * log p.1 - p.1)

/-- Along a line in `(μ, u)` that is not of one shape. -/
lemma epsi_line (α β : ℝ) : ConcaveOn ℝ (Ioi 0) fun m => epsi (m, α + β * m) := by
  -- the place `z` and its first two derivatives
  let Z := fun m : ℝ => (α + β * m) / m + log m
  let Z' := fun m : ℝ => -α / m ^ 2 + 1 / m
  have hZ : ∀ m, 0 < m → HasDerivAt Z (Z' m) m := by
    intro m hm
    have h := ((((hasDerivAt_id m).const_mul β).const_add α).div (hasDerivAt_id m) hm.ne').add (hasDerivAt_log hm.ne')
    refine h.congr_deriv ?_
    simp only [id, Z']; field_simp; ring
  have hZ' : ∀ m, 0 < m → HasDerivAt Z' (-2 * Z' m / m + 1 / m ^ 2) m := by
    intro m hm
    have h := ((hasDerivAt_const m (-α)).div (hasDerivAt_pow 2 m) (by positivity)).add
      ((hasDerivAt_const m (1 : ℝ)).div (hasDerivAt_id m) hm.ne')
    refine h.congr_deriv ?_
    simp only [id, Z']; push_cast; field_simp; ring
  let D := fun m : ℝ => ell (Z m) + rise m (exp (Z m)) * Z' m - log m
  have h1 : ∀ m, 0 < m → HasDerivAt (fun m => epsi (m, α + β * m)) (D m) m := by
    intro m hm
    have hz := hZ m hm
    have hl := (hasDeriv_ell (Z m)).comp m hz
    have h := (((((hasDerivAt_id m).sub_const 1).mul hl).add hz).sub hz.exp).sub
      (((hasDerivAt_id m).mul (hasDerivAt_log hm.ne')).sub (hasDerivAt_id m))
    refine h.congr_deriv ?_
    simp only [id, D, rise, Function.comp]; field_simp; ring
  let D' := fun m : ℝ => 2 * kap (exp (Z m)) * Z' m - bend m (exp (Z m)) * Z' m ^ 2 +
    rise m (exp (Z m)) * (-2 * Z' m / m + 1 / m ^ 2) - 1 / m
  have h2 : ∀ m, 0 < m → HasDerivAt D (D' m) m := by
    intro m hm
    have hz := hZ m hm
    have hl := (hasDeriv_ell (Z m)).comp m hz
    have hk := (hasDeriv_kap (Z m)).comp m hz
    have hr : HasDerivAt (fun m => rise m (exp (Z m))) (kap (exp (Z m)) - bend m (exp (Z m)) * Z' m) m := by
      have h := ((((hasDerivAt_id m).sub_const 1).mul hk).add_const 1).sub hz.exp
      refine h.congr_deriv ?_
      simp only [id, bend, Function.comp]; ring
    have h := (hl.add (hr.mul (hZ' m hm))).sub (hasDerivAt_log hm.ne')
    refine h.congr_deriv ?_
    simp only [D']; ring
  have hD' : ∀ m, 0 < m → D' m ≤ 0 := by
    intro m hm
    set v := exp (Z m) with hv
    have hvp : 0 < v := exp_pos _
    have hB : 0 < bend m v := lt_of_lt_of_le (expoweibull_bend_ge hvp hm).2 (expoweibull_bend_ge hvp hm).1
    have hcore := expoweibull_core hvp hm
    have hc : m * kap v - rise m v = cee v := by rw [rise, cee]; ring
    -- `B m² D' = -(B m Z' - c)² + c² - B (m - f')`
    have e : bend m v * m ^ 2 * D' m = -(bend m v * m * Z' m - cee v) ^ 2 + (cee v ^ 2 - bend m v * (m - rise m v)) := by
      rw [← hc]; simp only [D', ← hv]; field_simp; ring
    have hle : bend m v * m ^ 2 * D' m ≤ 0 := by rw [e]; nlinarith [sq_nonneg (bend m v * m * Z' m - cee v)]
    by_contra! hpos
    exact absurd (mul_pos (mul_pos hB (pow_pos hm 2)) hpos) (not_lt.2 hle)
  refine concaveOn_of_deriv2_nonpos' (convex_Ioi 0) (fun m hm => (h1 m hm).differentiableAt.differentiableWithinAt)
    (fun m hm => ?_) fun m hm => ?_
  · have : deriv (fun m => epsi (m, α + β * m)) =ᶠ[nhds m] D :=
      Filter.eventually_of_mem (Ioi_mem_nhds (show 0 < m from hm)) fun t ht => (h1 t ht).deriv
    exact ((h2 m hm).congr_of_eventuallyEq this).differentiableAt.differentiableWithinAt
  · have : deriv (fun m => epsi (m, α + β * m)) =ᶠ[nhds m] D :=
      Filter.eventually_of_mem (Ioi_mem_nhds (show 0 < m from hm)) fun t ht => (h1 t ht).deriv
    simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id]
    rw [((h2 m hm).congr_of_eventuallyEq this).deriv]
    exact hD' m hm

/-- And at one shape. -/
lemma epsi_shape {m : ℝ} (hm : 0 < m) : ConcaveOn ℝ univ fun u => epsi (m, u) := by
  let Z := fun u : ℝ => u / m + log m
  have hZ : ∀ u, HasDerivAt Z (1 / m) u := fun u =>
    ((hasDerivAt_id u).div_const m).add_const (log m)
  have h1 : ∀ u, HasDerivAt (fun u => epsi (m, u)) (rise m (exp (Z u)) / m) u := by
    intro u
    have h := (((((hasDeriv_ell (Z u)).comp u (hZ u)).const_mul (m - 1)).add (hZ u)).sub (hZ u).exp).sub_const
      (m * log m - m)
    refine h.congr_deriv ?_
    simp only [rise]; ring
  have h2 : ∀ u, HasDerivAt (fun u => rise m (exp (Z u)) / m) (-(bend m (exp (Z u))) / m ^ 2) u := by
    intro u
    have h := ((((hasDeriv_kap (Z u)).comp u (hZ u)).const_mul (m - 1)).add_const 1 |>.sub (hZ u).exp).div_const m
    refine h.congr_deriv ?_
    simp only [bend]; field_simp; ring
  have e : deriv (fun u => epsi (m, u)) = fun u => rise m (exp (Z u)) / m := funext fun u => (h1 u).deriv
  refine concaveOn_univ_of_deriv2_nonpos (fun u => (h1 u).differentiableAt) (by
    rw [e]; exact fun u => (h2 u).differentiableAt) fun u => ?_
  simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id]
  rw [e, (h2 u).deriv]
  have hB := expoweibull_bend_ge (exp_pos (Z u)) hm
  exact div_nonpos_of_nonpos_of_nonneg (by linarith [hB.1, hB.2]) (by positivity)

lemma epsi_concave : ConcaveOn ℝ (Ioi 0 ×ˢ univ) epsi := by
  refine ⟨(convex_Ioi 0).prod convex_univ, ?_⟩
  rintro ⟨m, u⟩ ⟨hm, -⟩ ⟨n, w⟩ ⟨hn, -⟩ a b ha hb hab
  rcases eq_or_ne m n with rfl | hne
  · have := (epsi_shape hm).2 (mem_univ u) (mem_univ w) ha hb hab
    simpa only [Prod.smul_mk, Prod.mk_add_mk, ← add_smul, hab, one_smul] using this
  · have hd : m - n ≠ 0 := sub_ne_zero.2 hne
    set β := (u - w) / (m - n) with hβ
    have hu : u - w = β * (m - n) := by rw [hβ, div_mul_cancel₀ _ hd]
    have h := (epsi_line (u - β * m) β).2 hm hn ha hb hab
    simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk] at h ⊢
    have e1 : u - β * m + β * m = u := by ring
    have e2 : u - β * m + β * n = w := by linarith
    have e3 : u - β * m + β * (a * m + b * n) = a * u + b * w := by
      obtain rfl : a = 1 - b := by linarith
      linear_combination b * hu
    rwa [e1, e2, e3] at h

/-- The chance up to `u`. -/
noncomputable def upTo (m u : ℝ) : ℝ := (1 - exp (-exp (u / m + log m))) ^ m

lemma exp_epsi (m u : ℝ) : exp (epsi (m, u)) =
    exp (-(m * log m - m)) * ((1 - exp (-exp (u / m + log m))) ^ (m - 1) *
      (exp (u / m + log m) * exp (-exp (u / m + log m)))) := by
  rw [rpow_def_of_pos (one_sub_pos _), ← exp_add, ← exp_add, ← exp_add]
  congr 1; simp only [epsi, ell]; ring

lemma hasDeriv_upTo {m : ℝ} (hm : 0 < m) (u : ℝ) : HasDerivAt (upTo m) (exp (m * log m - m) * exp (epsi (m, u))) u := by
  have hZ : HasDerivAt (fun u : ℝ => u / m + log m) (1 / m) u :=
    ((hasDerivAt_id u).div_const m).add_const (log m)
  have h := ((hZ.exp.neg.exp).const_sub 1).rpow_const (p := m) (Or.inl (one_sub_pos (u / m + log m)).ne')
  refine h.congr_deriv ?_
  rw [exp_epsi, ← mul_assoc (exp (m * log m - m)), ← exp_add]
  simp only [add_neg_cancel, exp_zero, one_mul]
  show -(exp (-exp (u / m + log m)) * -(exp (u / m + log m) * (1 / m))) * m *
    (1 - exp (-exp (u / m + log m))) ^ (m - 1) = _
  field_simp

lemma upTo_strictMono {m : ℝ} (hm : 0 < m) : StrictMono (upTo m) :=
  strictMono_of_deriv_pos fun u => by rw [(hasDeriv_upTo hm u).deriv]; positivity

lemma upTo_image {m : ℝ} (hm : 0 < m) : upTo m '' univ = Ioo 0 1 := by
  ext x; constructor
  · rintro ⟨u, -, rfl⟩
    have h := one_sub_pos (u / m + log m)
    exact ⟨rpow_pos_of_pos h _, rpow_lt_one h.le (by linarith [exp_pos (-exp (u / m + log m))]) hm⟩
  · rintro ⟨h0, h1⟩
    have hx1 : x ^ (1 / m) < 1 := rpow_lt_one h0.le h1 (by positivity)
    have hx0 : 0 < x ^ (1 / m) := rpow_pos_of_pos h0 _
    have hlog : 0 < -log (1 - x ^ (1 / m)) := by
      have := log_neg (show 0 < 1 - x ^ (1 / m) by linarith) (by linarith); linarith
    refine ⟨m * (log (-log (1 - x ^ (1 / m))) - log m), mem_univ _, ?_⟩
    rw [upTo, mul_div_cancel_left₀ _ hm.ne', sub_add_cancel, exp_log hlog, neg_neg, exp_log (by linarith), sub_sub_cancel,
      ← rpow_mul h0.le, one_div_mul_cancel hm.ne', rpow_one]

lemma epsi_integrable {m : ℝ} (hm : 0 < m) : Integrable fun u => exp (epsi (m, u)) := by
  have h := (integrableOn_image_iff_integrableOn_abs_deriv_smul MeasurableSet.univ
    (fun u _ => (hasDeriv_upTo hm u).hasDerivWithinAt) (upTo_strictMono hm).injective.injOn fun _ => (1 : ℝ)).1
    (by rw [upTo_image hm]; exact integrableOn_const (by simp))
  rw [integrableOn_univ] at h
  refine (h.const_mul (exp (-(m * log m - m)))).congr (.of_forall fun u => ?_)
  simp only [smul_eq_mul, mul_one]
  rw [abs_of_pos (by positivity), ← mul_assoc, ← exp_add]; simp

lemma epsi_integral {m : ℝ} (hm : 0 < m) : ∫ u, exp (m * log m - m + epsi (m, u)) = 1 := by
  have h := integral_image_eq_integral_abs_deriv_smul MeasurableSet.univ
    (fun u _ => (hasDeriv_upTo hm u).hasDerivWithinAt) (upTo_strictMono hm).injective.injOn fun _ => (1 : ℝ)
  rw [upTo_image hm, setIntegral_univ] at h
  simp only [setIntegral_const, smul_eq_mul, mul_one] at h
  have h1 : volume.real (Ioo (0 : ℝ) 1) = 1 := by simp [Measure.real]
  rw [h1] at h
  rw [h]
  refine integral_congr_ae (.of_forall fun u => ?_)
  simp only [exp_add]; rw [abs_of_pos (by positivity)]

lemma epsi_bounded {m : ℝ} (hm : 0 < m) (u : ℝ) : exp (epsi (m, u)) ≤ exp (-(m * log m - m)) := by
  rw [exp_epsi]
  refine mul_le_of_le_one_right (exp_pos _).le ?_
  set v := exp (u / m + log m)
  have hv : 0 < v := exp_pos _
  have h0 : 0 < 1 - exp (-v) := one_sub_pos _
  -- `v e^{-v} ≤ 1 - e^{-v} ≤ 1`
  have h1 : v * exp (-v) ≤ 1 - exp (-v) := by
    have a := add_one_le_exp v
    have b : exp v * exp (-v) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (-v)]
  have h2 : 0 < v * exp (-v) := mul_pos hv (exp_pos _)
  have h3 : 1 - exp (-v) ≤ 1 := by linarith [exp_pos (-v)]
  calc (1 - exp (-v)) ^ (m - 1) * (v * exp (-v)) ≤ (1 - exp (-v)) ^ (m - 1) * (1 - exp (-v)) :=
        mul_le_mul_of_nonneg_left h1 (rpow_nonneg h0.le _)
    _ = (1 - exp (-v)) ^ m := by rw [← rpow_add_one h0.ne']; congr 1; ring
    _ ≤ 1 := rpow_le_one h0.le h3 hm.le

/-- The ExpoWeibulls as a family of one shape, `μ`. -/
noncomputable def efamily : Family where
  C := fun m => m * log m - m
  psi := epsi
  concave := epsi_concave
  integrable := fun _ hm => epsi_integrable hm
  bounded := fun m hm => ⟨exp (-(m * log m - m)), by rintro _ ⟨u, rfl⟩; exact epsi_bounded hm u⟩

/-- With `beta = ρ / μ` and `alpha = exp ((a - μ log μ) / ρ)` the package's density is that of the member `(μ, ρ, a)`. Every
`alpha > 0`, `beta > 0` is of this form: `ρ = μ beta`, `a = ρ log alpha + μ log μ`. -/
theorem expow_eq_placed {m r : ℝ} (hm : 0 < m) (hr : 0 < r) (a : ℝ) :
    expow (exp ((a - m * log m) / r)) (r / m) m = placed (efamily.dens m) r a := by
  ext y
  have hv : (exp y / exp ((a - m * log m) / r)) ^ (r / m) = exp ((r * y - a) / m + log m) := by
    rw [← exp_sub, ← exp_mul]; congr 1; field_simp; ring
  simp only [expow, hv, placed, Family.dens]
  rw [exp_add (efamily.C m)]
  show _ = r * (exp (m * log m - m) * exp (epsi (m, r * y - a)))
  have hE : exp (m * log m - m) * exp (-(m * log m - m)) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
  have hb : m * (r / m) = r := mul_div_cancel₀ _ hm.ne'
  rw [exp_epsi, ← mul_assoc (exp (m * log m - m)), hE, hb]
  ring

/-- **Theorem 8** of larger_families.rst. For failures, running units, units found failed and intervals, with any weights: the
log-likelihood of the `ExpoWeibull` is, with `v = e^z`, `z = u / μ + log μ` and `u = ρ y - a`, `N (μ log μ - μ)` plus a jointly
concave function of `(μ, ρ, a)`. -/
theorem expow_jointly_concave {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ Params fun p =>
      logLik rows (expow (exp ((p.2.2 - p.1 * log p.1) / p.2.1)) (p.2.1 / p.1) p.1) -
        total rows * (p.1 * log p.1 - p.1) :=
  (families_jointly_concave efamily h).congr fun p hp => by
    rw [expow_eq_placed hp.1 hp.2]; rfl

/-- The density of the page has the integral 1. -/
theorem expow_integral (m : ℝ) (hm : 0 < m) : ∫ u, efamily.dens m u = 1 := epsi_integral hm

end Surpyval.LargerFamiliesExpoShape

#print axioms Surpyval.LargerFamiliesExpoShape.expow_eq_placed
#print axioms Surpyval.LargerFamiliesExpoShape.expow_jointly_concave
#print axioms Surpyval.LargerFamiliesExpoShape.expow_integral
