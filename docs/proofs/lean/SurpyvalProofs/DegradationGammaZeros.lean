import SurpyvalProofs.DegradationGammaPlain
import SurpyvalProofs.DegradationCovers

/-!
# The gamma process with increments of 0 and without stress

Theorem 7 of `degradation_joint.rst`: with the log of the integral that an increment of 0 gives put aside, what is left is
convex in `(alpha, beta)`; so a triangle has a floor that its corners give, and a box one that its boundary gives.
-/

open Filter Topology Set Matrix Real MeasureTheory ProbabilityTheory

namespace Surpyval.DegradationGammaZeros

open Surpyval.DegradationGammaShape Surpyval.DegradationGammaChance Surpyval.DegradationWiener Surpyval.DegradationGamma
open Surpyval.DegradationGammaPlain

/-- The log of an integral of exponentials of functions that are linear in the parameters is convex. -/
theorem log_integral_convex {X V : Type*} [MeasurableSpace X] {μ : Measure X} [AddCommGroup V] [Module ℝ V] {D : Set V}
    (hD : Convex ℝ D) {l : V → X → ℝ}
    (hl : ∀ x w (α β : ℝ), α + β = 1 → ∀ u, l (α • x + β • w) u = α * l x u + β * l w u)
    (hi : ∀ x ∈ D, Integrable (fun u => exp (l x u)) μ) (hp : ∀ x ∈ D, 0 < ∫ u, exp (l x u) ∂μ) :
    ConvexOn ℝ D fun x => log (∫ u, exp (l x u) ∂μ) := by
  refine ⟨hD, fun x hx w hw α β hα hβ hαβ => ?_⟩
  set X := ∫ u, exp (l x u) ∂μ with hX
  set W := ∫ u, exp (l w u) ∂μ with hW
  have pX : 0 < X := hp x hx
  have pW : 0 < W := hp w hw
  have hm := hD hx hw hα hβ hαβ
  simp only [smul_eq_mul]
  rw [← log_rpow pX, ← log_rpow pW, ← log_mul (rpow_pos_of_pos pX _).ne' (rpow_pos_of_pos pW _).ne']
  refine log_le_log (hp _ hm) ?_
  have each : ∀ u, exp (l (α • x + β • w) u) ≤ X ^ α * W ^ β * (α * (exp (l x u) / X) + β * (exp (l w u) / W)) := by
    intro u
    have h2 := geom_mean_le_arith_mean2_weighted hα hβ (div_pos (exp_pos (l x u)) pX).le (div_pos (exp_pos (l w u)) pW).le
      hαβ
    rw [div_rpow (exp_pos _).le pX.le, div_rpow (exp_pos _).le pW.le, ← Real.exp_mul, ← Real.exp_mul] at h2
    have hXa := rpow_pos_of_pos pX α
    have hWb := rpow_pos_of_pos pW β
    calc exp (l (α • x + β • w) u) = exp (l x u * α) * exp (l w u * β) := by rw [hl x w α β hαβ, ← Real.exp_add]; ring_nf
      _ = X ^ α * W ^ β * (exp (l x u * α) / X ^ α * (exp (l w u * β) / W ^ β)) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by positivity)
  have i1 := ((hi x hx).div_const X).const_mul α
  have i2 := ((hi w hw).div_const W).const_mul β
  refine (integral_mono (hi _ hm) ((i1.add i2).const_mul _) each).trans (le_of_eq ?_)
  have e : ∫ u, (α * (exp (l x u) / X) + β * (exp (l w u) / W)) ∂μ = 1 := by
    rw [integral_add i1 i2, integral_const_mul, integral_const_mul, integral_div, integral_div, ← hX, ← hW,
      div_self pX.ne', div_self pW.ne', mul_one, mul_one, hαβ]
  show ∫ u, X ^ α * W ^ β * (α * (exp (l x u) / X) + β * (exp (l w u) / W)) ∂μ = _
  rw [integral_const_mul, e, mul_one]

/-- The parameters `(alpha, beta)`, both above 0. -/
def Quarter : Set (ℝ × ℝ) := {p | 0 < p.1 ∧ 0 < p.2}

lemma quarter_convex : Convex ℝ Quarter := (convex_Ioi (0 : ℝ)).prod (convex_Ioi (0 : ℝ))

/-- `(alpha t - 1) log u - beta u`. -/
noncomputable def inExp (t : ℝ) (p : ℝ × ℝ) (u : ℝ) : ℝ := (p.1 * t - 1) * log u - p.2 * u

/-- `J`, the log of the integral of `exp ((alpha t - 1) log u - beta u)` from 0 to `d`. -/
noncomputable def jPart (d t : ℝ) (p : ℝ × ℝ) : ℝ := log (∫ u in Ioc 0 d, exp (inExp t p u))

/-- The same over all `u > 0`. -/
noncomputable def fullPart (t : ℝ) (p : ℝ × ℝ) : ℝ := log (∫ u in Ioi 0, exp (inExp t p u))

lemma inExp_eq {t : ℝ} {p : ℝ × ℝ} {u : ℝ} (hu : 0 < u) : exp (inExp t p u) = u ^ (p.1 * t - 1) * exp (-(p.2 * u)) := by
  unfold inExp
  rw [rpow_def_of_pos hu, ← Real.exp_add]; ring_nf

lemma inExp_total {t : ℝ} (ht : 0 < t) {p : ℝ × ℝ} (hp : p ∈ Quarter) :
    ∫ u in Ioi 0, exp (inExp t p u) = (1 / p.2) ^ (p.1 * t) * Gamma (p.1 * t) := by
  rw [← integral_rpow_mul_exp_neg_mul_Ioi (mul_pos hp.1 ht) hp.2]
  exact setIntegral_congr_fun measurableSet_Ioi fun u hu => inExp_eq hu

lemma inExp_integrable {t : ℝ} (ht : 0 < t) {p : ℝ × ℝ} (hp : p ∈ Quarter) :
    IntegrableOn (fun u => exp (inExp t p u)) (Ioi 0) := by
  by_contra hn
  have h := inExp_total ht hp
  rw [integral_undef hn] at h
  have := mul_pos (rpow_pos_of_pos (one_div_pos.2 hp.2) (p.1 * t)) (Gamma_pos_of_pos (mul_pos hp.1 ht))
  linarith

lemma inExp_linear (t : ℝ) (x w : ℝ × ℝ) (α β : ℝ) (h : α + β = 1) (u : ℝ) :
    inExp t (α • x + β • w) u = α * inExp t x u + β * inExp t w u := by
  simp only [inExp, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  linear_combination (log u) * h

lemma inExp_part_pos {t : ℝ} (ht : 0 < t) {p : ℝ × ℝ} (hp : p ∈ Quarter) {S : Set ℝ} (_ : MeasurableSet S)
    (h0 : S ⊆ Ioi 0) (hv : volume S ≠ 0) : 0 < ∫ u in S, exp (inExp t p u) := by
  rw [setIntegral_pos_iff_support_of_nonneg_ae]
  · have : Function.support (fun u => exp (inExp t p u)) ∩ S = S := inter_eq_right.2 fun u _ => (exp_pos _).ne'
    rw [this]; exact pos_iff_ne_zero.2 hv
  · exact Eventually.of_forall fun u => (exp_pos _).le
  · exact (inExp_integrable ht hp).mono_set h0

/-- **Theorem 7 (each `J` is convex)** of degradation_joint.rst. -/
theorem gamma_zero_part_convex {d t : ℝ} (hd : 0 < d) (ht : 0 < t) : ConvexOn ℝ Quarter (jPart d t) :=
  log_integral_convex quarter_convex (inExp_linear t)
    (fun _ hp => (inExp_integrable ht hp).mono_set Ioc_subset_Ioi_self)
    fun _ hp => inExp_part_pos ht hp measurableSet_Ioc Ioc_subset_Ioi_self (by simp [hd])

lemma fullPart_convex {t : ℝ} (ht : 0 < t) : ConvexOn ℝ Quarter (fullPart t) :=
  log_integral_convex quarter_convex (inExp_linear t) (fun _ hp => inExp_integrable ht hp)
    fun _ hp => inExp_part_pos ht hp measurableSet_Ioi subset_rfl (by simp)

lemma fullPart_eq {t : ℝ} (ht : 0 < t) {p : ℝ × ℝ} (hp : p ∈ Quarter) :
    fullPart t p = logG (p.1 * t) - p.1 * t * log p.2 := by
  unfold fullPart logG
  rw [inExp_total ht hp, log_mul (rpow_pos_of_pos (one_div_pos.2 hp.2) _).ne' (Gamma_pos_of_pos (mul_pos hp.1 ht)).ne',
    log_rpow (one_div_pos.2 hp.2), one_div, log_inv]
  ring

variable {ι : Type*} [Fintype ι] {y t : ι → ℝ} {z : ι → Fin 0 → ℝ} {d : ℝ}

/-- `N`, the negative log-likelihood in `(alpha, beta)`, -/
noncomputable def gammaN (y t : ι → ℝ) (z : ι → Fin 0 → ℝ) (d : ℝ) (p : ℝ × ℝ) : ℝ := -gammaLogLik y t z d p.1 p.2 0

/-- its part from the increments above 0, -/
noncomputable def gammaNA (y t : ι → ℝ) (p : ℝ × ℝ) : ℝ := -∑ j ∈ above y, log (gammaPDFReal (p.1 * t j) p.2 (y j))

/-- and `C`, that is `N` plus the sum of the `J j`. -/
noncomputable def gammaC (y t : ι → ℝ) (z : ι → Fin 0 → ℝ) (d : ℝ) (p : ℝ × ℝ) : ℝ :=
  gammaN y t z d p + ∑ j ∈ zeros y, jPart d (t j) p

lemma gammaNA_eq (ht : ∀ j, 0 < t j) {p : ℝ × ℝ} (hp : p ∈ Quarter) :
    gammaNA y t p = ∑ j ∈ above y, (fullPart (t j) p + (p.2 * y j - (p.1 * t j - 1) * log (y j))) := by
  unfold gammaNA
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hk := mul_pos hp.1 (ht j)
  rw [log_gammaPDF hk hp.2 (mem_above.1 hj), fullPart_eq (ht j) hp]
  unfold rho
  rw [exp_log hk]; ring

omit [Fintype ι] in
lemma zero_part (ht : ∀ j, 0 < t j) (hd : 0 < d) {p : ℝ × ℝ} (hp : p ∈ Quarter) (j : ι) :
    -log (cdf (gammaMeasure (p.1 * t j) p.2) d) = fullPart (t j) p - jPart d (t j) p := by
  have hk := mul_pos hp.1 (ht j)
  have hJ := inExp_part_pos (ht j) hp (S := Ioc 0 d) measurableSet_Ioc Ioc_subset_Ioi_self (by simp [hd])
  have hG := Gamma_pos_of_pos hk
  have h1 : cdf (gammaMeasure (p.1 * t j) p.2) d
      = p.2 ^ (p.1 * t j) / Gamma (p.1 * t j) * ∫ u in Ioc 0 d, exp (inExp (t j) p u) := by
    rw [cdf_gammaMeasure_eq_integral hk hp.2, ← integral_const_mul]
    rw [← integral_indicator measurableSet_Iic, ← integral_indicator measurableSet_Ioc]
    refine integral_congr_ae ?_
    have : ∀ᵐ u : ℝ, u ≠ 0 := by simp [ae_iff]
    filter_upwards [this] with u hu
    by_cases h : u ≤ d
    · by_cases h0 : 0 < u
      · rw [indicator_of_mem (mem_Iic.2 h), indicator_of_mem (mem_Ioc.2 ⟨h0, h⟩), inExp_eq h0]
        unfold gammaPDFReal
        rw [ite_eq_left h0.le]; ring
      · rw [indicator_of_mem (mem_Iic.2 h), indicator_of_notMem (fun h' : u ∈ Ioc 0 d => h0 h'.1)]
        unfold gammaPDFReal
        rw [ite_eq_right (not_le.2 (lt_of_le_of_ne (not_lt.1 h0) hu))]
    · rw [indicator_of_notMem h, indicator_of_notMem (fun h' : u ∈ Ioc 0 d => h h'.2)]
  rw [h1, fullPart_eq (ht j) hp, log_mul (div_pos (rpow_pos_of_pos hp.2 _) hG).ne' hJ.ne',
    log_div (rpow_pos_of_pos hp.2 _).ne' hG.ne', log_rpow hp.2]
  unfold jPart logG
  ring

lemma gammaN_eq (ht : ∀ j, 0 < t j) (hd : 0 < d) {p : ℝ × ℝ} (hp : p ∈ Quarter) :
    gammaN y t z d p = gammaNA y t p + ∑ j ∈ zeros y, (fullPart (t j) p - jPart d (t j) p) := by
  unfold gammaN gammaNA gammaLogLik
  simp only [shape_plain]
  rw [neg_add]
  congr 1
  rw [← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun j _ => zero_part ht hd hp j

omit [Fintype ι] in
lemma sum_convex {F : Finset ι} {f : ι → ℝ × ℝ → ℝ} (h : ∀ j ∈ F, ConvexOn ℝ Quarter (f j)) :
    ConvexOn ℝ Quarter fun p => ∑ j ∈ F, f j p := by
  refine ⟨quarter_convex, fun x hx w hw α β hα hβ hαβ => ?_⟩
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun j hj => (h j hj).2 hx hw hα hβ hαβ

lemma gammaNA_convex (ht : ∀ j, 0 < t j) : ConvexOn ℝ Quarter (gammaNA y t) := by
  have h : ConvexOn ℝ Quarter fun p => ∑ j ∈ above y, (fullPart (t j) p + (p.2 * y j - (p.1 * t j - 1) * log (y j))) := by
    refine sum_convex fun j _ => (fullPart_convex (ht j)).add ⟨quarter_convex, fun x _ w _ α β _ _ hαβ => le_of_eq ?_⟩
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
    linear_combination -(log (y j)) * hαβ
  exact h.congr fun p hp => (gammaNA_eq ht hp).symm

/-- **Theorem 7 (`C` is convex)** of degradation_joint.rst. -/
theorem gamma_rest_convex (ht : ∀ j, 0 < t j) (hd : 0 < d) : ConvexOn ℝ Quarter (gammaC y t z d) := by
  have h := (gammaNA_convex (y := y) ht).add (sum_convex (F := zeros y) fun j _ => fullPart_convex (ht j))
  refine h.congr fun p hp => ?_
  simp only [Pi.add_apply, gammaC]
  rw [gammaN_eq ht hd hp, add_assoc, ← Finset.sum_add_distrib]
  congr 1
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **Theorem 7 (a triangle)** of degradation_joint.rst. On a triangle with the corners `v i` (any number of them) `N` is at
least the least over the corners of `C c + C'(c) (v i - c) - sum J j (v i)`, for any `c`. -/
theorem gamma_zeros_triangle (ht : ∀ j, 0 < t j) (hd : 0 < d) {κ : Type*} {v : κ → ℝ × ℝ} (hv : ∀ i, v i ∈ Quarter)
    {c : ℝ × ℝ} (hc : c ∈ Quarter) {C' : ℝ × ℝ →L[ℝ] ℝ} (hC : HasFDerivAt (gammaC y t z d) C' c) {p : ℝ × ℝ}
    (hp : p ∈ convexHull ℝ (range v)) :
    ∃ i, gammaC y t z d c + C' (v i - c) - ∑ j ∈ zeros y, jPart d (t j) (v i) ≤ gammaN y t z d p := by
  have hF : ConcaveOn ℝ Quarter fun x => gammaC y t z d c + C' (x - c) - ∑ j ∈ zeros y, jPart d (t j) x := by
    have h1 := sum_convex (F := zeros y) fun j _ => gamma_zero_part_convex hd (ht j)
    refine ⟨quarter_convex, fun x hx w hw α β hα hβ hαβ => ?_⟩
    have h2 := h1.2 hx hw hα hβ hαβ
    simp only [smul_eq_mul] at h2 ⊢
    have e : α • x + β • w - c = α • (x - c) + β • (w - c) := by
      rw [smul_sub, smul_sub, sub_add_sub_comm, ← add_smul, hαβ, one_smul]
    rw [e, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
    have hβ' : β = 1 - α := by linarith
    subst hβ'
    linarith
  have hsub : range v ⊆ Quarter := by rintro _ ⟨i, rfl⟩; exact hv i
  obtain ⟨_, ⟨i, rfl⟩, hi⟩ := hF.exists_le_of_mem_convexHull hsub hp
  refine ⟨i, hi.trans ?_⟩
  have hpQ : p ∈ Quarter := convexHull_min hsub quarter_convex hp
  have := Surpyval.DegradationCovers.tangent_below (gamma_rest_convex (y := y) (z := z) ht hd) hc hpQ hC
  have e : gammaC y t z d p = gammaN y t z d p + ∑ j ∈ zeros y, jPart d (t j) p := rfl
  linarith

/-- **Theorem 7 (outside a box)** of degradation_joint.rst. Where the part of `N` from the increments above 0 alone is at least
`L` on the boundary of a box `K` (any set) that holds a point at which it is below `L`, `N ≥ L` outside the box. -/
theorem gamma_zeros_outside (ht : ∀ j, 0 < t j) (hd : 0 < d) {K : Set (ℝ × ℝ)} {L : ℝ} {p₀ : ℝ × ℝ} (h0 : p₀ ∈ K)
    (hq₀ : p₀ ∈ Quarter) (hlow : gammaNA y t p₀ < L) (hb : ∀ w ∈ frontier K, w ∈ Quarter → L ≤ gammaNA y t w)
    {p : ℝ × ℝ} (hp : p ∈ Quarter) (hpK : p ∉ K) : L ≤ gammaN y t z d p := by
  have hN : gammaNA y t p ≤ gammaN y t z d p := by
    rw [gammaN_eq ht hd hp]
    have : 0 ≤ ∑ j ∈ zeros y, (fullPart (t j) p - jPart d (t j) p) := Finset.sum_nonneg fun j _ => by
      rw [← zero_part ht hd hp]
      have := log_nonpos (cdf_nonneg _ d) (cdf_le_one (gammaMeasure (p.1 * t j) p.2) d)
      linarith
    linarith
  refine le_trans ?_ hN
  by_contra hcon
  obtain ⟨w, hw, θ, hθ, he⟩ := Surpyval.DegradationCovers.meets_boundary h0 hpK
  have hwQ : w ∈ Quarter := he ▸ quarter_convex hq₀ hp (sub_nonneg.2 hθ.2) hθ.1 (by ring)
  have h1 := (gammaNA_convex (y := y) ht).2 hq₀ hp (sub_nonneg.2 hθ.2) hθ.1 (by ring)
  rw [← he] at h1
  simp only [smul_eq_mul] at h1
  have h2 := hb w hw hwQ
  have h3 := not_le.1 hcon
  rcases hθ.1.eq_or_lt with h | h
  · rw [← h] at h1; linarith
  · have := mul_lt_mul_of_pos_left h3 h
    have := mul_le_mul_of_nonneg_left hlow.le (sub_nonneg.2 hθ.2)
    linarith

end Surpyval.DegradationGammaZeros

#print axioms Surpyval.DegradationGammaZeros.gamma_zero_part_convex
#print axioms Surpyval.DegradationGammaZeros.gamma_rest_convex
#print axioms Surpyval.DegradationGammaZeros.gamma_zeros_triangle
#print axioms Surpyval.DegradationGammaZeros.gamma_zeros_outside
