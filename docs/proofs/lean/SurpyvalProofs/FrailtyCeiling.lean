import SurpyvalProofs.FrailtyGamma
import SurpyvalProofs.FrailtyInvGauss

/-!
# Shared frailty: a ceiling over every variance

Theorems 9 and 9a of `docs/proofs/frailty.rst` and their Corollary. In the inverse variance
`ν = 1 / θ` the log-likelihood is a concave function of `ν` alone plus one that is convex in `ν` at all
parameters (`ν` enters it by `exp (-ν q)`). So the values at two variances and one tangent bound it at
every variance between.

What a group adds is taken in the most general form: the mean over the frailty `u` of any likelihood
`L u` of the group given `u` that is above 0 and bounded (`Likely`). That is `u ^ D exp (-u H)` for
failures and running units, and a product with factors `exp (-u H_L) - exp (-u H_R)` where units were
inspected.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyGamma Surpyval.FrailtyInvGauss

namespace Surpyval.FrailtyCeiling

/-! ## Convexity -/

/-- **Hölder's inequality**, in the form of the page: a mean of `exp (-ν q)` is log-convex in `ν`. -/
theorem convexOn_log_integral {X : Type*} [MeasurableSpace X] {m : Measure X} {G q : X → ℝ} {S : Set ℝ}
    (hS : Convex ℝ S) (hG : 0 ≤ᵐ[m] G)
    (hi : ∀ ν ∈ S, Integrable (fun x => G x * exp (-(ν * q x))) m)
    (hp : ∀ ν ∈ S, 0 < ∫ x, G x * exp (-(ν * q x)) ∂m) :
    ConvexOn ℝ S (fun ν => log (∫ x, G x * exp (-(ν * q x)) ∂m)) := by
  refine ⟨hS, fun ν₁ h₁ ν₂ h₂ a b ha hb hab => ?_⟩
  set I₁ := ∫ x, G x * exp (-(ν₁ * q x)) ∂m
  set I₂ := ∫ x, G x * exp (-(ν₂ * q x)) ∂m
  have p₁ : 0 < I₁ := hp ν₁ h₁
  have p₂ : 0 < I₂ := hp ν₂ h₂
  have h := hS h₁ h₂ ha hb hab
  simp only [smul_eq_mul] at h ⊢
  have key : (∫ x, G x * exp (-((a * ν₁ + b * ν₂) * q x)) ∂m) ≤ I₁ ^ a * I₂ ^ b := by
    have i : Integrable (fun x => I₁ ^ a * I₂ ^ b * (a * (G x * exp (-(ν₁ * q x)) / I₁) +
        b * (G x * exp (-(ν₂ * q x)) / I₂))) m :=
      ((((hi ν₁ h₁).div_const _).const_mul a).add (((hi ν₂ h₂).div_const _).const_mul b)).const_mul _
    refine (integral_mono_ae (hi _ h) i ?_).trans_eq ?_
    · filter_upwards [hG] with x hx
      have hx : 0 ≤ G x := hx
      have am := geom_mean_le_arith_mean2_weighted ha hb
        (show 0 ≤ G x * exp (-(ν₁ * q x)) / I₁ by positivity)
        (show 0 ≤ G x * exp (-(ν₂ * q x)) / I₂ by positivity) hab
      refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left am (by positivity))
      rw [div_rpow (by positivity) p₁.le, div_rpow (by positivity) p₂.le,
        mul_rpow hx (exp_pos _).le, mul_rpow hx (exp_pos _).le, ← exp_mul, ← exp_mul]
      have e1 : G x ^ a * G x ^ b = G x := by
        rcases hx.eq_or_lt with h0 | h0
        · rw [← h0]
          rcases ha.eq_or_lt with rfl | ha
          · rw [show b = 1 by linarith]; simp
          · rw [zero_rpow ha.ne', zero_mul]
        · rw [← rpow_add h0, hab, rpow_one]
      have e2 : exp (-((a * ν₁ + b * ν₂) * q x)) = exp (-(ν₁ * q x) * a) * exp (-(ν₂ * q x) * b) := by
        rw [← exp_add]; ring_nf
      have := rpow_pos_of_pos p₁ a
      have := rpow_pos_of_pos p₂ b
      nth_rewrite 1 [← e1]
      rw [e2]
      field_simp
    · rw [integral_const_mul, integral_add (((hi ν₁ h₁).div_const _).const_mul a)
        (((hi ν₂ h₂).div_const _).const_mul b), integral_const_mul, integral_const_mul,
        integral_div, integral_div, div_self p₁.ne', div_self p₂.ne', mul_one, mul_one, hab, mul_one]
  refine (log_le_log (hp _ h) key).trans_eq ?_
  rw [log_mul (rpow_pos_of_pos p₁ a).ne' (rpow_pos_of_pos p₂ b).ne', log_rpow p₁, log_rpow p₂]

/-- The largest of convex functions is convex, where they have a common bound. -/
theorem convexOn_sup {Φ : Type*} [Nonempty Φ] {p : Φ → ℝ → ℝ} {S : Set ℝ} (hS : Convex ℝ S)
    (h : ∀ φ, ConvexOn ℝ S (p φ)) (hb : ∀ ν ∈ S, BddAbove (range fun φ => p φ ν)) :
    ConvexOn ℝ S (fun ν => ⨆ φ, p φ ν) := by
  refine ⟨hS, fun x hx y hy a b ha hb' hab => ciSup_le fun φ => ((h φ).2 hx hy ha hb' hab).trans ?_⟩
  simp only [smul_eq_mul]
  have := le_ciSup (hb x hx) φ
  have := le_ciSup (hb y hy) φ
  gcongr

lemma convexOn_sum_add {β E : Type*} [AddCommGroup E] [Module ℝ E] (s : Finset β) {f : β → E → ℝ}
    {S : Set E} (hS : Convex ℝ S) (c : ℝ) (h : ∀ g ∈ s, ConvexOn ℝ S (f g)) :
    ConvexOn ℝ S fun ν => c + ∑ g ∈ s, f g ν := by
  refine ⟨hS, fun x hx y hy a b ha hb hab => ?_⟩
  have := Finset.sum_le_sum fun g hg => (h g hg).2 hx hy ha hb hab
  rw [Finset.sum_add_distrib, ← Finset.smul_sum, ← Finset.smul_sum] at this
  simp only [smul_eq_mul] at this ⊢
  have e : a * c + b * c = c := by rw [← add_mul, hab, one_mul]
  linarith

/-- A concave function lies below its tangents. -/
lemma le_tangent {C : ℝ → ℝ} {S : Set ℝ} (hC : ConcaveOn ℝ S C) {ν₀ c : ℝ} (h₀ : ν₀ ∈ S)
    (hd : HasDerivAt C c ν₀) {ν : ℝ} (hν : ν ∈ S) : C ν ≤ C ν₀ + c * (ν - ν₀) := by
  rcases lt_trichotomy ν₀ ν with h | rfl | h
  · have := hC.slope_le_of_hasDerivAt h₀ hν h hd
    rw [slope_def_field, div_le_iff₀ (by linarith)] at this
    linarith
  · simp
  · have := hC.le_slope_of_hasDerivAt hν h₀ h hd
    rw [slope_def_field, le_div_iff₀ (by linarith)] at this
    linarith

/-- **The Corollary** of `frailty.rst`, for any concave `C` and convex `p`: between `ν₁` and `ν₂` their
sum is at most the higher of the two values of the line through the bounds plus the tangent. -/
theorem frailty_corollary {C p : ℝ → ℝ} {S : Set ℝ} (hC : ConcaveOn ℝ S C) {ν₀ ν₁ ν₂ c P₁ P₂ : ℝ}
    (hp : ConvexOn ℝ (Icc ν₁ ν₂) p) (h₀ : ν₀ ∈ S) (hS : Icc ν₁ ν₂ ⊆ S) (hd : HasDerivAt C c ν₀)
    (h₁ : p ν₁ ≤ P₁) (h₂ : p ν₂ ≤ P₂) {ν : ℝ} (hν : ν ∈ Icc ν₁ ν₂) :
    C ν + p ν ≤ max (P₁ + C ν₀ + c * (ν₁ - ν₀)) (P₂ + C ν₀ + c * (ν₂ - ν₀)) := by
  have hle : ν₁ ≤ ν₂ := hν.1.trans hν.2
  obtain ⟨a, b, ha, hb, hab, rfl⟩ := (Convex.mem_Icc hle).mp hν
  have t := le_tangent hC h₀ hd (hS hν)
  have q := hp.2 ⟨le_rfl, hle⟩ ⟨hle, le_rfl⟩ ha hb hab
  simp only [smul_eq_mul] at q
  have m1 := le_max_left (P₁ + C ν₀ + c * (ν₁ - ν₀)) (P₂ + C ν₀ + c * (ν₂ - ν₀))
  have m2 := le_max_right (P₁ + C ν₀ + c * (ν₁ - ν₀)) (P₂ + C ν₀ + c * (ν₂ - ν₀))
  set m := max (P₁ + C ν₀ + c * (ν₁ - ν₀)) (P₂ + C ν₀ + c * (ν₂ - ν₀))
  have n1 := mul_le_mul_of_nonneg_left m1 ha
  have n2 := mul_le_mul_of_nonneg_left m2 hb
  have n3 := mul_le_mul_of_nonneg_left h₁ ha
  have n4 := mul_le_mul_of_nonneg_left h₂ hb
  have e : a * m + b * m = m := by rw [← add_mul, hab, one_mul]
  have e1 : a * (C ν₀ - c * ν₀) + b * (C ν₀ - c * ν₀) = C ν₀ - c * ν₀ := by rw [← add_mul, hab, one_mul]
  nlinarith

/-! ## The three laws over the log of the frailty -/

/-- A likelihood of a group given its frailty: above 0 and bounded. -/
structure Likely (L : ℝ → ℝ) : Prop where
  meas : Measurable L
  pos : ∀ u, 0 < u → 0 < L u
  bdd : ∃ B, ∀ u, 0 < u → L u ≤ B

lemma likely_exact (D : ℕ) {H : ℝ} (hH : 0 < H) : Likely fun u => u ^ D * exp (-(u * H)) :=
  ⟨by fun_prop, fun u hu => by positivity, _, fun _ hu => pow_mul_exp_le D hu.le hH⟩

lemma Likely.integrable {L : ℝ → ℝ} (hL : Likely L) {μ : Measure ℝ} (hμ : IsFrailty μ) :
    Integrable L μ := by
  have := hμ.prob
  obtain ⟨B, hB⟩ := hL.bdd
  refine Integrable.of_bound hL.meas.aestronglyMeasurable B ?_
  filter_upwards [hμ.pos] with u hu
  rw [Real.norm_of_nonneg (hL.pos u hu).le]; exact hB u hu

/-- The integral over the log `w` of the frailty: `∫ L (exp w) exp (r w - ν q w) dw`. -/
noncomputable def inner (r q : ℝ → ℝ) (L : ℝ → ℝ) (ν : ℝ) : ℝ :=
  ∫ w, L (exp w) * exp (r w) * exp (-(ν * q w))

/-- What the three laws have in common: at `θ = 1 / ν` a mean over the law is `exp (A ν)` times an
integral over `w` in which `ν` enters by `exp (-ν q w)`. -/
structure Mixes (law : ℝ → Measure ℝ) (A : ℝ → ℝ) (r q : ℝ → ℝ) : Prop where
  frailty : ∀ θ, 0 ≤ θ → IsFrailty (law θ)
  mean : ∀ ν, 0 < ν → ∀ L : ℝ → ℝ, ∫ u, L u ∂(law (1 / ν)) = exp (A ν) * inner r q L ν
  integrable : ∀ ν, 0 < ν → ∀ L : ℝ → ℝ, Integrable L (law (1 / ν)) →
    Integrable fun w => L (exp w) * exp (r w) * exp (-(ν * q w))

section
variable {law : ℝ → Measure ℝ} {A : ℝ → ℝ} {r q : ℝ → ℝ}

lemma Mixes.inner_pos (h : Mixes law A r q) {L : ℝ → ℝ} (hL : Likely L) {ν : ℝ} (hν : 0 < ν) :
    0 < inner r q L ν := by
  have hF := h.frailty (1 / ν) (by positivity)
  have := hF.integral_pos (hL.integrable hF) hL.pos
  rw [h.mean ν hν] at this
  exact (mul_pos_iff_of_pos_left (exp_pos _)).mp this

/-- The split: `A` depends on `ν` alone. -/
lemma Mixes.log_mean (h : Mixes law A r q) {L : ℝ → ℝ} (hL : Likely L) {ν : ℝ} (hν : 0 < ν) :
    log (∫ u, L u ∂(law (1 / ν))) = A ν + log (inner r q L ν) := by
  rw [h.mean ν hν, log_mul (exp_pos _).ne' (h.inner_pos hL hν).ne', log_exp]

/-- The rest is convex in `ν`. -/
lemma Mixes.convexOn (h : Mixes law A r q) {L : ℝ → ℝ} (hL : Likely L) :
    ConvexOn ℝ (Ioi 0) fun ν => log (inner r q L ν) :=
  convexOn_log_integral (convex_Ioi 0) (ae_of_all _ fun w => by
      have := hL.pos _ (exp_pos w); simp only [Pi.zero_apply]; positivity)
    (fun ν hν => h.integrable ν hν L (hL.integrable (h.frailty _ (by
      have : (0 : ℝ) < ν := hν
      positivity)))) fun ν hν => h.inner_pos hL hν

end

/-- The lognormal: `A = log (ν / 2 π) / 2`, `r = 0`, `q = w² / 2`. -/
theorem lognormal_mixes :
    Mixes lognormalLaw (fun ν => 1 / 2 * log ν - 1 / 2 * log (2 * π)) (fun _ => 0) fun w => w ^ 2 / 2 := by
  have pdf (ν : ℝ) (hν : 0 < ν) (w : ℝ) : gaussianPDFReal 0 (1 / ν).toNNReal w =
      exp (1 / 2 * log ν - 1 / 2 * log (2 * π)) * (exp 0 * exp (-(ν * (w ^ 2 / 2)))) := by
    have h2 : (0 : ℝ) < 2 * π := by positivity
    rw [gaussianPDFReal, Real.coe_toNNReal _ (by positivity), exp_zero, one_mul]
    congr 1
    · rw [← mul_sub, ← log_div hν.ne' h2.ne', mul_comm (1 / 2 : ℝ), ← rpow_def_of_pos (by positivity),
        ← sqrt_eq_rpow, ← sqrt_inv]
      congr 1; field_simp
    · congr 1; field_simp; ring
  have hv (ν : ℝ) (hν : 0 < ν) : (1 / ν).toNNReal ≠ 0 := by simpa using hν
  refine ⟨fun θ _ => lognormalLaw_isFrailty θ, fun ν hν L => ?_, fun ν hν L hL => ?_⟩
  · rw [lognormalLaw, isOpenEmbedding_exp.measurableEmbedding.integral_map,
      integral_gaussianReal_eq_integral_smul (hv ν hν), inner, ← integral_const_mul]
    refine integral_congr_ae (ae_of_all _ fun w => ?_)
    simp only [smul_eq_mul]; rw [pdf ν hν w]; ring
  · rw [lognormalLaw, isOpenEmbedding_exp.measurableEmbedding.integrable_map_iff, gaussianReal_of_var_ne_zero _ (hv ν hν),
      integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _)
        (ae_of_all _ fun _ => gaussianPDF_lt_top)] at hL
    refine (hL.const_mul (exp (1 / 2 * log ν - 1 / 2 * log (2 * π)))⁻¹).congr (ae_of_all _ fun w => ?_)
    simp only [smul_eq_mul, Function.comp, toReal_gaussianPDF]; rw [pdf ν hν w]
    field_simp

/-- A law with a density on the half line, over the log of the frailty. -/
lemma of_density {f : ℝ → ℝ} (hf : Measurable f) (h0 : ∀ u, 0 ≤ f u) (hn : ∀ u < 0, f u = 0)
    {a : ℝ} {g : ℝ → ℝ} (he : ∀ w, exp w * f (exp w) = exp a * g w) (L : ℝ → ℝ) :
    ∫ u, L u ∂(volume.withDensity fun u => ENNReal.ofReal (f u)) = exp a * ∫ w, L (exp w) * g w ∧
    (Integrable L (volume.withDensity fun u => ENNReal.ofReal (f u)) →
      Integrable fun w => L (exp w) * g w) := by
  have h1 : ∀ᵐ u : ℝ, u ∉ Ioi (0 : ℝ) → f u * L u = 0 := by
    have h0 : ∀ᵐ u : ℝ, u ≠ 0 := by simp [ae_iff]
    filter_upwards [h0] with u hu hn'
    rw [hn u (lt_of_le_of_ne (not_lt.mp hn') hu), zero_mul]
  constructor
  · rw [integral_withDensity_eq_integral_toReal_smul hf.ennreal_ofReal (by simp),
      ← integral_const_mul]
    simp only [ENNReal.toReal_ofReal (h0 _), smul_eq_mul]
    rw [← setIntegral_eq_integral_of_ae_compl_eq_zero h1, ← integral_comp_exp]
    refine integral_congr_ae (ae_of_all _ fun w => ?_)
    simp only [smul_eq_mul]; rw [← mul_assoc, he]; ring
  · intro hL
    rw [integrable_withDensity_iff_integrable_smul' hf.ennreal_ofReal (by simp)] at hL
    simp only [ENNReal.toReal_ofReal (h0 _), smul_eq_mul] at hL
    have h2 := (integrable_comp_exp fun u => f u * L u).mpr hL.integrableOn
    refine (h2.const_mul (exp a)⁻¹).congr (ae_of_all _ fun w => ?_)
    simp only [smul_eq_mul]; rw [← mul_assoc (exp w), he]
    field_simp

/-- The gamma: `A = ν log ν - log Γ(ν)`, `r = 0`, `q = exp w - w`. -/
theorem gamma_mixes :
    Mixes gammaLaw (fun ν => ν * log ν - log (Gamma ν)) (fun _ => 0) fun w => exp w - w := by
  have key (ν : ℝ) (hν : 0 < ν) (L : ℝ → ℝ) := of_density (f := gammaPDFReal ν ν)
    (a := ν * log ν - log (Gamma ν)) (g := fun w => exp 0 * exp (-(ν * (exp w - w))))
    (measurable_gammaPDFReal ν ν) (gammaPDFReal_nonneg hν hν)
    (fun u hu => by rw [gammaPDFReal, ite_eq_right (not_le.mpr hu)]) (fun w => by
      have hg := Gamma_pos_of_pos hν
      rw [gammaPDFReal, ite_eq_left (exp_pos w).le, exp_sub, exp_log hg, mul_comm ν (log ν),
        ← rpow_def_of_pos hν, ← exp_mul, exp_zero, one_mul]
      have : exp (-(ν * (exp w - w))) = exp w * exp (w * (ν - 1)) * exp (-(ν * exp w)) := by
        rw [← exp_add, ← exp_add]; ring_nf
      rw [this]; ring) L
  have e (ν : ℝ) (hν : 0 < ν) : gammaLaw (1 / ν) =
      volume.withDensity fun u => ENNReal.ofReal (gammaPDFReal ν ν u) := by
    rw [gammaLaw, ite_eq_right (by positivity), one_div_one_div]; rfl
  refine ⟨fun θ hθ => gammaLaw_isFrailty hθ, fun ν hν L => ?_, fun ν hν L hL => ?_⟩
  · rw [e ν hν, (key ν hν L).1, inner]; simp only [mul_assoc]
  · rw [e ν hν] at hL
    simpa only [mul_assoc] using (key ν hν L).2 hL

/-- The inverse Gaussian: `A = log (ν / 2 π) / 2`, `r = -w / 2`, `q = cosh w - 1`. -/
theorem invGauss_mixes :
    Mixes invGaussLaw (fun ν => 1 / 2 * log ν - 1 / 2 * log (2 * π)) (fun w => -w / 2)
      fun w => cosh w - 1 := by
  have key (ν : ℝ) (hν : 0 < ν) (L : ℝ → ℝ) := of_density (f := invGaussDensity ν)
    (a := 1 / 2 * log ν - 1 / 2 * log (2 * π)) (g := fun w => exp (-w / 2) * exp (-(ν * (cosh w - 1))))
    (measurable_density ν) (density_nonneg hν)
    (fun u hu => by rw [invGaussDensity, ite_eq_right (not_lt.mpr hu.le)]) (fun w => by
      have h2 : (0 : ℝ) < 2 * π := by positivity
      rw [invGaussDensity, ite_eq_left (exp_pos w), ← mul_sub, ← log_div hν.ne' h2.ne',
        mul_comm (1 / 2 : ℝ), ← rpow_def_of_pos (by positivity), ← sqrt_eq_rpow, ← exp_mul]
      have e1 : ν * (exp w - 1) ^ 2 / (2 * exp w) = ν * (cosh w - 1) := by
        rw [cosh_eq, exp_neg]; field_simp; ring
      have e2 : exp w * exp (w * (-(3 / 2))) = exp (-w / 2) := by rw [← exp_add]; ring_nf
      rw [e1, ← e2]; ring) L
  have e (ν : ℝ) (hν : 0 < ν) : invGaussLaw (1 / ν) =
      volume.withDensity fun u => ENNReal.ofReal (invGaussDensity ν u) := by
    rw [invGaussLaw, ite_eq_right (by positivity), one_div_one_div]
  refine ⟨fun θ hθ => invGaussLaw_isFrailty hθ, fun ν hν L => ?_, fun ν hν L hL => ?_⟩
  · rw [e ν hν, (key ν hν L).1, inner]; simp only [mul_assoc]
  · rw [e ν hν] at hL
    simpa only [mul_assoc] using (key ν hν L).2 hL

/-! ## `A` is concave -/

lemma concaveOn_half_log (c : ℝ) : ConcaveOn ℝ (Ioi 0) fun ν => 1 / 2 * log ν - c := by
  have := (strictConcaveOn_log_Ioi.concaveOn.smul (by norm_num : (0 : ℝ) ≤ 1 / 2)).add_const (-c)
  exact this.congr fun ν _ => by simp [sub_eq_add_neg]

/-- `ν log ν - log Γ(ν)` is concave: it is minus the log of a mean of `exp (-ν q)`. -/
lemma concaveOn_gamma : ConcaveOn ℝ (Ioi 0) fun ν => ν * log ν - log (Gamma ν) := by
  have one : Likely fun _ => 1 := ⟨measurable_const, fun _ _ => one_pos, 1, fun _ _ => le_rfl⟩
  refine ((gamma_mixes.convexOn one).neg).congr fun ν hν => ?_
  have hν : 0 < ν := hν
  have h := gamma_mixes.log_mean one hν
  have := (gammaLaw_isFrailty (θ := 1 / ν) (by positivity)).prob
  simp only [integral_const, probReal_univ, smul_eq_mul, mul_one, log_one] at h
  simp only [Pi.neg_apply]; linarith

/-! ## Theorem 9a, for any baseline and any kind of row -/

section
variable {Φ γ : Type*} [Fintype γ] {law : ℝ → Measure ℝ} {A : ℝ → ℝ} {r q : ℝ → ℝ}

/-- The log-likelihood of any model with a shared frailty: `h φ` is what does not depend on the
frailty, `L φ g u` the likelihood of the group `g` given its frailty `u`. -/
noncomputable def anyLik (h : Φ → ℝ) (L : Φ → γ → ℝ → ℝ) (μ : Measure ℝ) (φ : Φ) : ℝ :=
  h φ + ∑ g, log (∫ u, L φ g u ∂μ)

/-- What of it depends on both, at the inverse variance `ν`: the braces of `P(ν)`. -/
noncomputable def braces (r q : ℝ → ℝ) (h : Φ → ℝ) (L : Φ → γ → ℝ → ℝ) (φ : Φ) (ν : ℝ) : ℝ :=
  h φ + ∑ g, log (inner r q (L φ g) ν)

lemma braces_convex (hM : Mixes law A r q) {h : Φ → ℝ} {L : Φ → γ → ℝ → ℝ}
    (hL : ∀ φ g, Likely (L φ g)) (φ : Φ) : ConvexOn ℝ (Ioi 0) (braces r q h L φ) := by
  exact convexOn_sum_add _ (convex_Ioi 0) _ fun g _ => hM.convexOn (hL φ g)

lemma anyLik_split (hM : Mixes law A r q) {h : Φ → ℝ} {L : Φ → γ → ℝ → ℝ}
    (hL : ∀ φ g, Likely (L φ g)) (φ : Φ) {ν : ℝ} (hν : 0 < ν) :
    anyLik h L (law (1 / ν)) φ = Fintype.card γ * A ν + braces r q h L φ ν := by
  unfold anyLik braces
  simp only [hM.log_mean (hL φ _) hν, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul]
  ring

/-- **Theorem 9a** of `frailty.rst`, units inspected among them, for each of the three laws
(`gamma_mixes`, `lognormal_mixes`, `invGauss_mixes`). For any baseline, any parameters `Φ` and any
likelihood of a group given its frailty: the log-likelihood at `θ = 1 / ν` is `C(ν) = G A(ν)`, concave,
plus the braces, convex in `ν` at each `φ`; so their largest value `P(ν)` is convex wherever it is
finite, and the best log-likelihood at `1 / ν` is `C(ν) + P(ν)`. -/
theorem frailty_split [Nonempty Φ] (hM : Mixes law A r q) (hA : ConcaveOn ℝ (Ioi 0) A) {h : Φ → ℝ}
    {L : Φ → γ → ℝ → ℝ} (hL : ∀ φ g, Likely (L φ g)) :
    ConcaveOn ℝ (Ioi 0) (fun ν => Fintype.card γ * A ν) ∧
    (∀ S ⊆ Ioi (0 : ℝ), Convex ℝ S → (∀ ν ∈ S, BddAbove (range fun φ => braces r q h L φ ν)) →
      ConvexOn ℝ S fun ν => ⨆ φ, braces r q h L φ ν) ∧
    ∀ ν, 0 < ν → BddAbove (range fun φ => braces r q h L φ ν) →
      ⨆ φ, anyLik h L (law (1 / ν)) φ = Fintype.card γ * A ν + ⨆ φ, braces r q h L φ ν := by
  refine ⟨?_, fun S hS hc hb => ?_, fun ν hν hb => ?_⟩
  · simpa [smul_eq_mul] using hA.smul (Nat.cast_nonneg (Fintype.card γ) : (0 : ℝ) ≤ _)
  · exact convexOn_sup hc (fun φ => (braces_convex hM hL φ).subset hS hc) hb
  · have := (OrderIso.addLeft (Fintype.card γ * A ν)).map_ciSup hb
    simp only [OrderIso.addLeft_apply] at this
    rw [this]
    congr 1; ext φ; exact anyLik_split hM hL φ hν

/-- **The Corollary** of Theorem 9 of `frailty.rst`, for any baseline and any kind of row: with
ceilings `P₁`, `P₂` on the braces at `ν₁` and `ν₂`, at every `ν` between and every `φ` the
log-likelihood is at most the higher of the two numbers. -/
theorem frailty_ceiling (hM : Mixes law A r q) (hA : ConcaveOn ℝ (Ioi 0) A) {h : Φ → ℝ}
    {L : Φ → γ → ℝ → ℝ} (hL : ∀ φ g, Likely (L φ g)) {ν₀ ν₁ ν₂ a P₁ P₂ : ℝ} (h₀ : 0 < ν₀)
    (h₁ : 0 < ν₁) (hd : HasDerivAt A a ν₀) (b₁ : ∀ φ, braces r q h L φ ν₁ ≤ P₁)
    (b₂ : ∀ φ, braces r q h L φ ν₂ ≤ P₂) {ν : ℝ} (hν : ν ∈ Icc ν₁ ν₂) (φ : Φ) :
    anyLik h L (law (1 / ν)) φ ≤
      max (P₁ + Fintype.card γ * A ν₀ + Fintype.card γ * a * (ν₁ - ν₀))
        (P₂ + Fintype.card γ * A ν₀ + Fintype.card γ * a * (ν₂ - ν₀)) := by
  have hS : Icc ν₁ ν₂ ⊆ Ioi 0 := fun x hx => h₁.trans_le hx.1
  rw [anyLik_split hM hL φ (hS hν)]
  refine frailty_corollary (C := fun ν => Fintype.card γ * A ν) (S := Ioi 0) ?_
    ((braces_convex hM hL φ).subset hS (convex_Icc _ _)) h₀ hS (hd.const_mul _) (b₁ φ) (b₂ φ) hν
  simpa [smul_eq_mul] using hA.smul (Nat.cast_nonneg (Fintype.card γ) : (0 : ℝ) ≤ _)

end

#print axioms frailty_split
#print axioms frailty_ceiling
#print axioms gamma_mixes
#print axioms lognormal_mixes
#print axioms invGauss_mixes
#print axioms concaveOn_gamma

end Surpyval.FrailtyCeiling
