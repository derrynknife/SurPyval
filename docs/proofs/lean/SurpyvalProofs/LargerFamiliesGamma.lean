import SurpyvalProofs.LargerFamiliesRows

/-!
Theorem 4 of larger_families.rst: the GeneralizedGamma, with the package's `mu`, `sigma` and `Q > 0`. With `k = 1 / Q²` and
`u = ρ y - a` its log-likelihood is `N c(k)` plus a jointly concave function of `(k, ρ, a)`, for every kind of row.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows

namespace Surpyval.LargerFamiliesGamma

/-- The package's density of a `GeneralizedGamma` with `Q ≠ 0`, of the log of the age `y` (that of the age `x` is this over `x`):
`w = (y - mu) / sigma` and `q = Q⁻²`. -/
noncomputable def ggamma (mu sigma Q y : ℝ) : ℝ :=
  |Q| * (1 / Q ^ 2) ^ (1 / Q ^ 2) / (sigma * Gamma (1 / Q ^ 2)) *
    exp (1 / Q ^ 2 * (Q * ((y - mu) / sigma) - exp (Q * ((y - mu) / sigma))))

/-- The member with `-Q` is the one with `Q` of the ages reversed. -/
theorem ggamma_reversed (mu sigma Q y : ℝ) : ggamma mu sigma (-Q) y = ggamma (-mu) sigma Q (-y) := by
  have e : -Q * ((y - mu) / sigma) = Q * ((-y - -mu) / sigma) := by ring
  simp only [ggamma, abs_neg, neg_sq, e]

/-- `c(k)`. -/
noncomputable def gc (k : ℝ) : ℝ := k * log k - k - log (Gamma (k + 1))

/-- The part that is jointly concave in the shape and `u`. -/
noncomputable def gpsi (p : ℝ × ℝ) : ℝ := p.2 - p.1 * (exp (p.2 / p.1) - 1)

lemma gpsi_concave : ConcaveOn ℝ (Ioi 0 ×ˢ univ) gpsi := by
  have h1 : ConvexOn ℝ univ fun x : ℝ => exp x - 1 := by
    refine (convexOn_exp.add (convexOn_const (-1) convex_univ)).congr fun x _ => ?_
    simp only [Pi.add_apply]; ring
  have h2 := (convex_perspective h1).neg
  have h3 : ConcaveOn ℝ (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) fun p : ℝ × ℝ => p.2 :=
    (LinearMap.snd ℝ ℝ ℝ).concaveOn ((convex_Ioi 0).prod convex_univ)
  exact (h3.add h2).congr fun p _ => by simp only [gpsi, Pi.add_apply, Pi.neg_apply]; ring

lemma gpsi_nonpos {k : ℝ} (hk : 0 < k) (u : ℝ) : gpsi (k, u) ≤ 0 := by
  have h := mul_le_mul_of_nonneg_left (add_one_le_exp (u / k)) hk.le
  have e : k * (u / k + 1) = u + k := by field_simp
  simp only [gpsi]; nlinarith

/-- The density of `u` under the map to `x = k e^{u / k}`, that of a Gamma variable. -/
lemma dens_as_gamma {k : ℝ} (hk : 0 < k) (u : ℝ) :
    exp (gpsi (k, u)) = exp k / k ^ k * (|exp (u / k)| • (exp (-(k * exp (u / k))) * (k * exp (u / k)) ^ (k - 1))) * k := by
  have h1 : (k * exp (u / k)) ^ (k - 1) = k ^ (k - 1) * exp (u - u / k) := by
    rw [mul_rpow hk.le (exp_pos _).le, ← exp_mul]; congr 2; field_simp
  have h2 : k ^ (k - 1) * k = k ^ k := by rw [← rpow_add_one hk.ne']; congr 1; ring
  have hkk : k ^ k ≠ 0 := (rpow_pos_of_pos hk _).ne'
  rw [h1, abs_of_pos (exp_pos _), smul_eq_mul]
  have h3 : exp (gpsi (k, u)) = exp k * (exp (u / k) * (exp (-(k * exp (u / k))) * exp (u - u / k))) := by
    rw [← exp_add, ← exp_add, ← exp_add]; congr 1; simp only [gpsi]; ring
  rw [h3]
  field_simp
  linear_combination (-1 : ℝ) * h2

lemma gamma_image {k : ℝ} (hk : 0 < k) : (fun u => k * exp (u / k)) '' univ = Ioi 0 := by
  ext x; constructor
  · rintro ⟨u, -, rfl⟩; exact mul_pos hk (exp_pos _)
  · intro hx
    have hx : 0 < x := hx
    refine ⟨k * log (x / k), mem_univ _, ?_⟩
    simp only
    rw [mul_div_cancel_left₀ _ hk.ne', exp_log (div_pos hx hk), mul_div_cancel₀ _ hk.ne']

lemma gamma_deriv {k : ℝ} (hk : 0 < k) (u : ℝ) : HasDerivAt (fun u => k * exp (u / k)) (exp (u / k)) u := by
  have h := (((hasDerivAt_id u).div_const k).exp).const_mul k
  refine h.congr_deriv ?_
  show k * (exp (u / k) * (1 / k)) = exp (u / k)
  field_simp

lemma gamma_inj {k : ℝ} (hk : 0 < k) : InjOn (fun u => k * exp (u / k)) univ := by
  intro u _ v _ h
  have := exp_injective (mul_left_cancel₀ hk.ne' h)
  exact (div_left_inj₀ hk.ne').1 this

lemma gpsi_integrable {k : ℝ} (hk : 0 < k) : Integrable fun u => exp (gpsi (k, u)) := by
  have h := (integrableOn_image_iff_integrableOn_abs_deriv_smul MeasurableSet.univ
    (fun u _ => (gamma_deriv hk u).hasDerivWithinAt) (gamma_inj hk) fun x => exp (-x) * x ^ (k - 1)).1
    (by rw [gamma_image hk]; exact GammaIntegral_convergent hk)
  rw [integrableOn_univ] at h
  simp_rw [dens_as_gamma hk]
  exact (h.const_mul _).mul_const _

lemma gpsi_integral {k : ℝ} (hk : 0 < k) : ∫ u, exp (gpsi (k, u)) = exp k / k ^ k * Gamma (k + 1) := by
  have h := integral_image_eq_integral_abs_deriv_smul MeasurableSet.univ
    (fun u _ => (gamma_deriv hk u).hasDerivWithinAt) (gamma_inj hk) fun x => exp (-x) * x ^ (k - 1)
  rw [gamma_image hk, ← Gamma_eq_integral hk, setIntegral_univ] at h
  simp_rw [dens_as_gamma hk]
  rw [integral_mul_const, integral_const_mul, ← h, Gamma_add_one hk.ne']
  ring

/-- The GeneralizedGammas with `Q > 0` as a family of one shape, `k = 1 / Q²`. -/
noncomputable def gfamily : Family where
  C := gc
  psi := gpsi
  concave := gpsi_concave
  integrable := fun _ hk => gpsi_integrable hk
  bounded := fun k hk => ⟨1, by rintro _ ⟨u, rfl⟩; exact exp_le_one_iff.2 (gpsi_nonpos hk u)⟩

lemma exp_gc {k : ℝ} (hk : 0 < k) : exp (gc k) = k ^ k * exp (-k) / Gamma (k + 1) := by
  rw [gc, exp_sub, exp_log (Gamma_pos_of_pos (by linarith)), rpow_def_of_pos hk, ← exp_add]
  congr 2; ring

lemma gfamily_integral (k : ℝ) (hk : 0 < k) : ∫ u, gfamily.dens k u = 1 := by
  have hG : Gamma (k + 1) ≠ 0 := (Gamma_pos_of_pos (by linarith)).ne'
  have hkk : k ^ k ≠ 0 := (rpow_pos_of_pos hk _).ne'
  simp only [Family.dens, exp_add]
  rw [integral_const_mul]
  show exp (gc k) * ∫ u, exp (gpsi (k, u)) = 1
  rw [gpsi_integral hk, exp_gc hk, exp_neg]
  have := (exp_pos k).ne'
  field_simp

/-- With `mu = a / ρ`, `sigma = √k / ρ` and `Q = 1 / √k`, the package's density is that of the member `(k, ρ, a)`. Every
`mu`, `sigma > 0` and `Q > 0` is of this form: `k = 1 / Q²`, `ρ = 1 / (sigma Q)`, `a = mu ρ`. -/
theorem ggamma_eq_placed {k r : ℝ} (hk : 0 < k) (hr : 0 < r) (a : ℝ) :
    ggamma (a / r) (√k / r) (1 / √k) = placed (gfamily.dens k) r a := by
  have hs : 0 < √k := sqrt_pos.2 hk
  have h2 : √k ^ 2 = k := sq_sqrt hk.le
  have hq : 1 / (1 / √k) ^ 2 = k := by rw [one_div_pow, one_div_one_div, h2]
  have hG : Gamma k ≠ 0 := (Gamma_pos_of_pos hk).ne'
  ext y
  have hw : 1 / √k * ((y - a / r) / (√k / r)) = (r * y - a) / k := by
    field_simp; rw [h2]; ring
  simp only [ggamma, hq, hw, placed, Family.dens, exp_add]
  show _ = r * (exp (gc k) * exp (gpsi (k, r * y - a)))
  rw [exp_gc hk, Gamma_add_one hk.ne', abs_of_pos (by positivity)]
  have h3 : exp (gpsi (k, r * y - a)) = exp (k * ((r * y - a) / k - exp ((r * y - a) / k))) * exp k := by
    rw [← exp_add]; congr 1; simp only [gpsi]; field_simp; ring
  have h4 : exp (-k) * exp k = 1 := by rw [← exp_add]; simp
  rw [h3]
  have h5 : 1 / √k / (√k / r) = r / k := by field_simp; rw [h2]
  calc 1 / √k * k ^ k / (√k / r * Gamma k) * exp (k * ((r * y - a) / k - exp ((r * y - a) / k)))
      = (1 / √k / (√k / r)) * (k ^ k / Gamma k) * exp (k * ((r * y - a) / k - exp ((r * y - a) / k))) := by
        field_simp
    _ = r * (k ^ k * (exp (-k) * exp k) / (k * Gamma k) * exp (k * ((r * y - a) / k - exp ((r * y - a) / k)))) := by
        rw [h5, h4]; field_simp
    _ = _ := by ring

/-- **Theorem 4** of larger_families.rst, first half. For failures, running units, units found failed and intervals, with any
weights: the log-likelihood of the `GeneralizedGamma` with `Q > 0` is, in `k = 1 / Q²` and `u = ρ y - a`, `N c(k)` plus a
jointly concave function of `(k, ρ, a)`. For `Q < 0` it is that of the ages reversed (`ggamma_reversed`). -/
theorem ggamma_jointly_concave {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ Params fun p => logLik rows (ggamma (p.2.2 / p.2.1) (√p.1 / p.2.1) (1 / √p.1)) -
      total rows * (p.1 * log p.1 - p.1 - log (Gamma (p.1 + 1))) :=
  (families_jointly_concave gfamily h).congr fun p hp => by
    rw [ggamma_eq_placed hp.1 hp.2]; rfl

/-- **Theorem 4** of larger_families.rst, second half: `c` is convex. -/
theorem ggamma_constant_convex : ConvexOn ℝ (Ioi 0) fun k : ℝ => k * log k - k - log (Gamma (k + 1)) :=
  families_constant_convex gfamily gfamily_integral

end Surpyval.LargerFamiliesGamma

#print axioms Surpyval.LargerFamiliesGamma.ggamma_reversed
#print axioms Surpyval.LargerFamiliesGamma.ggamma_eq_placed
#print axioms Surpyval.LargerFamiliesGamma.ggamma_jointly_concave
#print axioms Surpyval.LargerFamiliesGamma.ggamma_constant_convex
