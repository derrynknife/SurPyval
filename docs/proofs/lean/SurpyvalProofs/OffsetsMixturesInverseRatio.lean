import SurpyvalProofs.FirstPageMembers
import SurpyvalProofs.GeneralLeindler
import SurpyvalProofs.OffsetsMixturesHeld
import SurpyvalProofs.OffsetsMixturesInverse

/-!
# An InverseGaussian with a known hazard ratio of 1 or more (the remark after Theorem 1 of offsets_mixtures.rst)

The page takes the chance to be running at `t` as that of a path below a line, and uses the theorem of Prékopa for the path at
finitely many times and then the limit. Here one number is enough: by the principle of reflection, which is an identity between the two
formulas and is checked as one, that chance is the integral over `u > 0` of `bell (u + q - p) (1 - e^(-2 p u))`, and this is log-concave in
`(p, q, u)` together, as `log (1 - e^(-x))` is concave in `log x` and rises.
-/

open Set Filter Topology MeasureTheory Real

namespace Surpyval.OffsetsMixturesInverseRatio

open OffsetsMixturesInverse OffsetsMixturesHeld

/-- What is under the integral. -/
noncomputable def under (θ : ℝ × ℝ) (u : ℝ) : ℝ :=
  if 0 < θ.1 ∧ 0 < u then bell (u + θ.2 - θ.1) * (1 - exp (-(2 * θ.1 * u))) else 0

lemma under_nonneg (θ : ℝ × ℝ) (u : ℝ) : 0 ≤ under θ u := by
  unfold under
  split_ifs with h
  · have : exp (-(2 * θ.1 * u)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_pos h.1 h.2; linarith)
    exact mul_nonneg (bell_pos _).le (by linarith)
  · exact le_rfl

lemma under_is {θ : ℝ × ℝ} (hθ : 0 < θ.1) : under θ = (Ioi (0 : ℝ)).indicator fun u =>
    bell (u + (θ.2 - θ.1)) - exp (2 * θ.1 * θ.2) * bell (u + (θ.2 + θ.1)) := by
  funext u
  by_cases hu : 0 < u
  · rw [indicator_of_mem (mem_Ioi.mpr hu)]
    simp only [under, hθ, hu, and_self, ite_true, bell]
    rw [mul_sub, mul_one, ← exp_add, ← exp_add, add_sub_assoc]
    congr 2; ring
  · rw [indicator_of_notMem (by simpa using hu)]
    simp [under, hu]

lemma shifted (c : ℝ) : IntegrableOn (fun u => bell (u + c)) (Ioi 0) ∧ ∫ u in Ioi (0 : ℝ), bell (u + c) = tailN c := by
  refine ⟨(integrable_bell.comp_add_right c).integrableOn, ?_⟩
  have h1 : ∫ u in Ioi (0 : ℝ), bell (u + c) = ∫ u in Ioi c, bell u := by
    have := (measurePreserving_add_right volume c).setIntegral_preimage_emb (measurableEmbedding_addRight c) bell (Ioi c)
    rw [← this]
    congr 2; ext u; simp
  have h2 := intervalIntegral.integral_Iic_add_Ioi (b := c) integrable_bell.integrableOn integrable_bell.integrableOn
  rw [h1, tailN, allArea, area]; linarith

/-- The chance to be running, times the whole area. -/
lemma under_integral {θ : ℝ × ℝ} (hθ : 0 < θ.1) : Integrable (under θ) ∧
    ∫ u, under θ u = tailN (θ.2 - θ.1) - exp (2 * θ.1 * θ.2) * tailN (θ.2 + θ.1) := by
  obtain ⟨a1, a2⟩ := shifted (θ.2 - θ.1)
  obtain ⟨b1, b2⟩ := shifted (θ.2 + θ.1)
  rw [under_is hθ]
  refine ⟨(integrable_indicator_iff measurableSet_Ioi).mpr (a1.sub (b1.const_mul _)), ?_⟩
  rw [integral_indicator measurableSet_Ioi, integral_sub a1 (b1.const_mul _), integral_const_mul, a2, b2]

lemma under_integral_pos {θ : ℝ × ℝ} (hθ : 0 < θ.1) : 0 < ∫ u, under θ u := by
  have h := under_integral hθ
  rw [integral_pos_iff_support_of_nonneg (under_nonneg θ) h.1]
  refine lt_of_lt_of_le (b := volume (Ioo (0 : ℝ) 1)) (by simp) (measure_mono fun u hu => ?_)
  have hu0 : 0 < u := hu.1
  have : exp (-(2 * θ.1 * u)) < 1 := exp_lt_one_iff.mpr (by have := mul_pos hθ hu0; linarith)
  have h1 := mul_pos (bell_pos (u + θ.2 - θ.1)) (sub_pos.mpr this)
  simp only [Function.mem_support, under, hθ, hu0, and_self, ite_true]
  exact h1.ne'

/-- The normal factor. -/
lemma bell_between {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (x y : ℝ) :
    bell x ^ a * bell y ^ b ≤ bell (a * x + b * y) := by
  unfold bell
  rw [← exp_mul, ← exp_mul, ← exp_add]
  refine exp_le_exp.mpr ?_
  have hb' : b = 1 - a := by linarith
  subst hb'
  nlinarith [mul_nonneg (mul_pos ha hb).le (sq_nonneg (x - y))]

/-- The other factor: `log (1 - e^(-x))` is concave in `log x`. -/
lemma gone_between {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) {x y z : ℝ} (hx : 0 < x) (hy : 0 < y)
    (hz : x ^ a * y ^ b ≤ z) : (1 - exp (-x)) ^ a * (1 - exp (-y)) ^ b ≤ 1 - exp (-z) := by
  have one {x : ℝ} (hx : 0 < x) : 0 < 1 - exp (-x) := sub_pos.mpr (exp_lt_one_iff.mpr (by linarith))
  have hw := mul_pos (rpow_pos_of_pos hx a) (rpow_pos_of_pos hy b)
  have h := (law_logConcave FirstPageMembers.smallest).log_below_concave.2 (mem_univ (log x)) (mem_univ (log y)) ha.le hb.le hab
  simp only [smul_eq_mul, FirstPageMembers.smallest, exp_log hx, exp_log hy] at h
  have e : exp (a * log x + b * log y) = x ^ a * y ^ b := by
    rw [exp_add, rpow_def_of_pos hx, rpow_def_of_pos hy, mul_comm a, mul_comm b]
  rw [e] at h
  have h2 : (1 - exp (-x)) ^ a * (1 - exp (-y)) ^ b ≤ 1 - exp (-(x ^ a * y ^ b)) := by
    rw [rpow_def_of_pos (one hx), rpow_def_of_pos (one hy), ← exp_add, ← le_log_iff_exp_le (one hw)]
    linarith
  refine h2.trans ?_
  have := exp_le_exp.mpr (neg_le_neg hz)
  linarith

lemma under_between {θ η : ℝ × ℝ} (hθ : 0 < θ.1) (hη : 0 < η.1) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (u v : ℝ) :
    under θ u ^ a * under η v ^ b ≤ under (a • θ + b • η) (a * u + b * v) := by
  by_cases hu : 0 < u
  · by_cases hv : 0 < v
    · have h1 : 0 < (a • θ + b • η).1 := by simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; positivity
      have h2 : 0 < a * u + b * v := by positivity
      simp only [under, hθ, hη, hu, hv, h1, h2, and_self, ite_true]
      have g {p u : ℝ} (hp : 0 < p) (hu : 0 < u) : 0 ≤ 1 - exp (-(2 * p * u)) := by
        have : exp (-(2 * p * u)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_pos hp hu; linarith)
        linarith
      rw [mul_rpow (bell_pos _).le (g hθ hu), mul_rpow (bell_pos _).le (g hη hv), mul_mul_mul_comm]
      have k1 := bell_between ha hb hab (u + θ.2 - θ.1) (v + η.2 - η.1)
      have e1 : a * (u + θ.2 - θ.1) + b * (v + η.2 - η.1) = a * u + b * v + (a • θ + b • η).2 - (a • θ + b • η).1 := by
        simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring
      rw [e1] at k1
      refine mul_le_mul k1 (gone_between ha hb hab (by positivity) (by positivity) ?_)
        (mul_nonneg (rpow_nonneg (g hθ hu) _) (rpow_nonneg (g hη hv) _)) (bell_pos _).le
      have m1 := geom_mean_le_arith_mean2_weighted ha.le hb.le hθ.le hη.le hab
      have m2 := geom_mean_le_arith_mean2_weighted ha.le hb.le hu.le hv.le hab
      have m3 := mul_le_mul m1 m2 (by positivity) (by positivity)
      have t2 : (2 : ℝ) ^ a * 2 ^ b = 2 := by rw [← rpow_add two_pos, hab, rpow_one]
      rw [mul_rpow (by positivity) hu.le, mul_rpow (by positivity) hv.le, mul_rpow two_pos.le hθ.le, mul_rpow two_pos.le hη.le]
      calc (2 : ℝ) ^ a * θ.1 ^ a * u ^ a * (2 ^ b * η.1 ^ b * v ^ b) = (2 ^ a * 2 ^ b) * (θ.1 ^ a * η.1 ^ b * (u ^ a * v ^ b)) := by ring
        _ ≤ 2 * ((a * θ.1 + b * η.1) * (a * u + b * v)) := by rw [t2]; linarith
        _ = _ := by simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; ring
    · have : under η v = 0 := by simp [under, hv]
      rw [this, zero_rpow hb.ne', mul_zero]; exact under_nonneg _ _
  · have : under θ u = 0 := by simp [under, hu]
    rw [this, zero_rpow ha.ne', zero_mul]; exact under_nonneg _ _

/-- The log of the chance to be running is concave. -/
theorem running_concave : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1} fun θ =>
    log (tailN (θ.2 - θ.1) - exp (2 * θ.1 * θ.2) * tailN (θ.2 + θ.1)) := by
  have mp := volume_preserving_funUnique (Fin 1) ℝ
  have hc : Convex ℝ {θ : ℝ × ℝ | 0 < θ.1} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)
  have key := GeneralLeindler.integral_logConcave (n := 1) (φ := fun θ x => under θ (x 0)) hc (fun θ x => under_nonneg _ _)
    (fun θ hθ => ?_) (fun θ hθ => ?_) (fun θ hθ => ?_) fun θ hθ η hη a b ha hb hab x y => ?_
  · refine key.congr fun θ hθ => ?_
    simp only
    rw [← (under_integral hθ).2, ← mp.integral_comp (MeasurableEquiv.measurableEmbedding _)]
    rfl
  · have : Measurable (under θ) := by
      rw [under_is hθ]
      refine Measurable.indicator ?_ measurableSet_Ioi
      have hb (c : ℝ) : Continuous fun u => bell (u + c) := continuous_bell.comp (continuous_id.add continuous_const)
      exact ((hb _).sub (continuous_const.mul (hb _))).measurable
    exact this.comp (measurable_pi_apply 0)
  · exact mp.integrable_comp_of_integrable (under_integral hθ).1
  · have := mp.integral_comp (MeasurableEquiv.measurableEmbedding _) (under θ)
    have h2 := under_integral_pos hθ
    rw [← this] at h2; exact h2
  · simpa using under_between hθ hη ha hb hab (x 0) (y 0)

/-- The chance that a unit of an InverseGaussian runs at `t` (`InverseGaussian.sf`). -/
noncomputable def igR (mu lam t : ℝ) : ℝ :=
  (tailN (√(lam / t) * (t / mu - 1)) - exp (2 * lam / mu) * tailN (√(lam / t) * (t / mu + 1))) / allArea

/-- What a unit adds to the log-likelihood with the hazard ratio `r`: a failure at `t` has the density `r f S^(r - 1)`, a unit running at `t`
the chance `S^r`. -/
noncomputable def igRow (r n mu lam : ℝ) (failed : Bool) (t : ℝ) : ℝ :=
  if failed then n * log (r * igf mu lam t * igR mu lam t ^ (r - 1)) else n * log (igR mu lam t ^ r)

lemma line_of {p q t : ℝ} (hp : 0 < p) (hq : 0 < q) (ht : 0 < t) :
    √(p ^ 2 / t) * (t / (p / q) - 1) = q * √t - p / √t ∧ √(p ^ 2 / t) * (t / (p / q) + 1) = q * √t + p / √t ∧
      2 * p ^ 2 / (p / q) = 2 * (p / √t) * (q * √t) := by
  have hs := sqrt_pos.mpr ht
  have h2 : √t * √t = t := mul_self_sqrt ht.le
  rw [sqrt_div (sq_nonneg p), sqrt_sq hp.le]
  refine ⟨?_, ?_, ?_⟩
  · field_simp; nlinarith
  · field_simp; nlinarith
  · field_simp

lemma allArea_pos : 0 < allArea := (tailN_pos 0).trans_le (by unfold tailN; have := area_pos 0; linarith)

lemma sum_of_concave {ι E : Type*} [AddCommGroup E] [Module ℝ E] {D : Set E} (hD : Convex ℝ D) {f : ι → E → ℝ} (s : Finset ι)
    (h : ∀ i, ConcaveOn ℝ D (f i)) : ConcaveOn ℝ D fun x => ∑ i ∈ s, f i x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using concaveOn_const (0 : ℝ) hD
  | insert i s hi ih => exact ((h i).add ih).congr fun x _ => by simp [Finset.sum_insert hi]

/-- The chance to be running is above 0 and its log concave in `p = √λ` and `q = √λ / μ`. -/
theorem inverse_running_concave {t : ℝ} (ht : 0 < t) : (∀ p q, 0 < p → 0 < q → 0 < igR (p / q) (p ^ 2) t) ∧
    ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} fun θ => log (igR (θ.1 / θ.2) (θ.1 ^ 2) t) := by
  have hs := sqrt_pos.mpr ht
  have hD : Convex ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} := (convex_Ioi (0 : ℝ)).prod (convex_Ioi (0 : ℝ))
  let z : ℝ × ℝ →ₗ[ℝ] ℝ × ℝ := ((1 / √t) • LinearMap.fst ℝ ℝ ℝ).prod (√t • LinearMap.snd ℝ ℝ ℝ)
  have hz (θ : ℝ × ℝ) : z θ = (θ.1 / √t, θ.2 * √t) := by ext <;> simp [z] <;> ring
  have e {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : igR (p / q) (p ^ 2) t =
      (tailN ((z (p, q)).2 - (z (p, q)).1) - exp (2 * (z (p, q)).1 * (z (p, q)).2) * tailN ((z (p, q)).2 + (z (p, q)).1)) / allArea := by
    obtain ⟨h1, h2, h3⟩ := line_of hp hq ht
    rw [igR, h1, h2, h3, hz]
  have pos {p q : ℝ} (hp : 0 < p) : 0 < tailN ((z (p, q)).2 - (z (p, q)).1) - exp (2 * (z (p, q)).1 * (z (p, q)).2) * tailN ((z (p, q)).2 + (z (p, q)).1) := by
    have h : 0 < (z (p, q)).1 := by rw [hz]; positivity
    rw [← (under_integral h).2]; exact under_integral_pos h
  refine ⟨fun p q hp hq => by rw [e hp hq]; exact div_pos (pos hp) allArea_pos, ?_⟩
  refine (((running_concave.comp_linearMap z).subset (fun θ hθ => ?_) hD).add_const (-log allArea)).congr fun θ hθ => ?_
  · have h1 : 0 < θ.1 := hθ.1
    change 0 < (z θ).1
    rw [hz]; positivity
  · have h1 : 0 < θ.1 := hθ.1
    have h2 : 0 < θ.2 := hθ.2
    have h3 := pos (q := θ.2) h1
    simp only [Function.comp, Pi.add_apply]
    rw [e h1 h2, log_div h3.ne' allArea_pos.ne']; rfl

/-- The remark after **Theorem 1** of offsets_mixtures.rst: with a known hazard ratio of 1 or more the log-likelihood of an InverseGaussian on
failures and running units is concave in `p = √λ` and `q = √λ / μ`. -/
theorem inverse_ratio_concave {ι : Type*} [Fintype ι] {r : ℝ} (hr : 1 ≤ r) {n x : ι → ℝ} (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i)
    (failed : ι → Bool) :
    ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} fun θ => ∑ i, igRow r (n i) (θ.1 / θ.2) (θ.1 ^ 2) (failed i) (x i) := by
  have hD : Convex ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} := (convex_Ioi (0 : ℝ)).prod (convex_Ioi (0 : ℝ))
  have hr0 : 0 < r := by linarith
  refine sum_of_concave hD Finset.univ fun i => ?_
  have ht := hx i
  have hs := sqrt_pos.mpr ht
  obtain ⟨pos, conc⟩ := inverse_running_concave ht
  cases hf : failed i with
  | false =>
    refine (conc.smul (mul_pos (hn i) hr0).le).congr fun θ hθ => ?_
    simp only [igRow, smul_eq_mul, Bool.false_eq_true, ite_false]
    rw [log_rpow (pos _ _ hθ.1 hθ.2)]; ring
  | true =>
    have h1 : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} fun θ => log θ.1 :=
      (strictConcaveOn_log_Ioi.concaveOn.comp_linearMap (LinearMap.fst ℝ ℝ ℝ)).subset (fun θ hθ => hθ.1) hD
    let c : ℝ × ℝ →ₗ[ℝ] ℝ := (1 / √(x i)) • LinearMap.fst ℝ ℝ ℝ - √(x i) • LinearMap.snd ℝ ℝ ℝ
    have hc (θ : ℝ × ℝ) : c θ = θ.1 / √(x i) - θ.2 * √(x i) := by simp [c]; ring
    have h2 : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} fun θ => -((1 / 2 : ℝ) • (c θ) ^ 2) :=
      ((((even_two.convexOn_pow (𝕜 := ℝ)).smul (by norm_num : (0 : ℝ) ≤ 1 / 2)).comp_linearMap c).subset (subset_univ _) hD).neg
    refine ((((h1.add h2).add (conc.smul (sub_nonneg.mpr hr))).add_const (log r - 1 / 2 * log (2 * π * x i ^ 3))).smul (hn i).le).congr
      fun θ hθ => ?_
    have t1 : 0 < θ.1 := hθ.1
    have t2 : 0 < θ.2 := hθ.2
    have hR := pos _ _ t1 t2
    have hf : igf (θ.1 / θ.2) (θ.1 ^ 2) (x i) = θ.1 * (√(2 * π * x i ^ 3))⁻¹ * exp (-(1 / 2 * (θ.1 / √(x i) - θ.2 * √(x i)) ^ 2)) := by
      rw [igf, sqrt_div (sq_nonneg _), sqrt_sq t1.le, div_eq_mul_inv]
      congr 2
      have h2 : √(x i) ^ 2 = x i := sq_sqrt ht.le
      have h3 : (θ.1 / √(x i) - θ.2 * √(x i)) ^ 2 = (θ.1 - θ.2 * x i) ^ 2 / x i := by
        rw [eq_div_iff ht.ne', ← sq_sqrt ht.le, ← mul_pow, sqrt_sq hs.le]; congr 1; field_simp; try ring
      rw [h3]; field_simp; ring
    have hq : 0 < √(2 * π * x i ^ 3) := sqrt_pos.mpr (by positivity)
    simp only [igRow, smul_eq_mul, ite_true, Pi.add_apply, hc]
    rw [log_mul (by rw [hf]; positivity) (rpow_pos_of_pos hR _).ne', log_rpow hR, hf, log_mul hr0.ne' (by positivity),
      log_mul (by positivity) (exp_pos _).ne', log_exp, log_mul t1.ne' (inv_pos.mpr hq).ne', log_inv, log_sqrt (by positivity)]
    ring

end Surpyval.OffsetsMixturesInverseRatio

#print axioms Surpyval.OffsetsMixturesInverseRatio.running_concave
#print axioms Surpyval.OffsetsMixturesInverseRatio.inverse_running_concave
#print axioms Surpyval.OffsetsMixturesInverseRatio.inverse_ratio_concave
