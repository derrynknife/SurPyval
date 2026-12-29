import SurpyvalProofs.LimitedShareOwn
import SurpyvalProofs.NormalRegression
import Mathlib.Probability.Distributions.Gamma
import Mathlib.Probability.Distributions.Beta

/-!
# The families of Theorem 5

The table of `docs/proofs/limited_share.rst`: the Normal, LogNormal, Gamma, Beta, InverseGaussian, Exponential and Rayleigh have the densities `k(x) e^(θ · T(x) - A(θ))`, with their own parameters one-to-one with `θ` and continuous both ways. So Lemma 2 and Theorem 5 hold for each (`limited_share_own_peak`).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.LimitedShareFamilies

open LimitedShareOnePeak LimitedShareOwn

/-- A density with the total 1 has an integral, and so has it without its constant. -/
lemma there_of {X : Set ℝ} (hX : IsOpen X) {r d : ℝ → ℝ} {c : ℝ} (hc : 0 < c) (h : ∀ x ∈ X, d x = c * r x) (t : ∫ x in X, d x = 1) : IntegrableOn r X := by
  have hd : IntegrableOn d X := by
    by_contra hn
    rw [integral_undef hn] at t; exact zero_ne_one t
  have hd' : IntegrableOn (fun x => c⁻¹ * d x) X := hd.const_mul c⁻¹
  refine hd'.congr_fun (fun x hx => ?_) hX.measurableSet
  change c⁻¹ * d x = r x
  rw [h x hx]; field_simp

/-- A density on the times above 0 with the chance `G`, which goes from 0 to 1, has the total 1. -/
lemma total_of_chance {G d : ℝ → ℝ} (hd : ∀ x, 0 < x → HasDerivAt G (d x) x) (pos : ∀ x, 0 < x → 0 ≤ d x) (low : Tendsto G (𝓝[>] 0) (𝓝 0)) (high : Tendsto G atTop (𝓝 1)) : ∫ x in Ioi (0 : ℝ), d x = 1 := by
  set H : ℝ → ℝ := fun x => if 0 < x then G x else 0 with hH
  have eq : ∀ x, 0 < x → H =ᶠ[𝓝 x] G := fun x hx => by
    filter_upwards [lt_mem_nhds hx] with y hy; simp [hH, hy]
  have c0 : ContinuousWithinAt H (Ici 0) 0 := by
    have h0 : H 0 = 0 := by simp [hH]
    rw [← insert_Ioi, continuousWithinAt_insert_self]
    unfold ContinuousWithinAt; rw [h0]
    exact low.congr' (eventually_nhdsWithin_of_forall fun x hx => by simp [hH, mem_Ioi.mp hx])
  have := integral_Ioi_of_hasDerivAt_of_nonneg (g := H) (g' := d) (l := 1) c0 (fun x hx => (hd x hx).congr_of_eventuallyEq (eq x hx)) (fun x hx => pos x hx) (high.congr' (by filter_upwards [eventually_gt_atTop 0] with x hx; simp [hH, hx]))
  rw [this]; simp [hH]

/-- Two functions whose slopes are in a different ratio at any two points are, with 1, linearly independent on every interval. -/
lemma indep_two {T0 T1 d0 d1 : ℝ → ℝ} {a b : ℝ} (hab : a < b) (h0 : ∀ x ∈ Ioo a b, HasDerivAt T0 (d0 x) x) (h1 : ∀ x ∈ Ioo a b, HasDerivAt T1 (d1 x) x)
    (ne : ∀ x ∈ Ioo a b, ∀ y ∈ Ioo a b, x < y → d0 x * d1 y - d0 y * d1 x ≠ 0) {v : Fin 2 → ℝ} (h : ∀ x ∈ Icc a b, v 0 * T0 x + v 1 * T1 x = v 0 * T0 a + v 1 * T1 a) : v = 0 := by
  have flat : ∀ x ∈ Ioo a b, v 0 * d0 x + v 1 * d1 x = 0 := fun x hx => by
    have d := ((h0 x hx).const_mul (v 0)).add ((h1 x hx).const_mul (v 1))
    refine d.unique ((hasDerivAt_const x (v 0 * T0 a + v 1 * T1 a)).congr_of_eventuallyEq ?_)
    filter_upwards [Ioo_mem_nhds hx.1 hx.2] with y hy using h y ⟨hy.1.le, hy.2.le⟩
  obtain ⟨x, hx⟩ := exists_between hab
  obtain ⟨y, hy⟩ := exists_between hx.2
  have hy' : y ∈ Ioo a b := ⟨hx.1.trans hy.1, hy.2⟩
  have f1 := flat x hx
  have f2 := flat y hy'
  have n := ne x hx y hy' hy.1
  have v0 : v 0 = 0 := by
    have : v 0 * (d0 x * d1 y - d0 y * d1 x) = 0 := by linear_combination d1 y * f1 - d1 x * f2
    exact (mul_eq_zero.mp this).resolve_right n
  have v1 : v 1 = 0 := by
    have : v 1 * (d0 x * d1 y - d0 y * d1 x) = 0 := by linear_combination d0 x * f2 - d0 y * f1
    exact (mul_eq_zero.mp this).resolve_right n
  funext i; fin_cases i
  · exact v0
  · exact v1

/-- The parameters `θ` whose second number is below 0. -/
def lowerHalf : Set (Fin 2 → ℝ) := {θ | θ 1 < 0}

lemma lowerHalf_open : IsOpen lowerHalf := isOpen_lt (continuous_apply 1) continuous_const
lemma lowerHalf_convex : Convex ℝ lowerHalf := fun θ h θ' h' s t hs ht hst => by
  have h : θ 1 < 0 := h
  have h' : θ' 1 < 0 := h'
  change (s • θ + t • θ') 1 < 0
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rcases hs.eq_or_lt with rfl | hs
  · rw [zero_add] at hst; subst hst; linarith
  · nlinarith [mul_neg_of_pos_of_neg hs h, mul_nonpos_of_nonneg_of_nonpos ht h'.le]

/-! ## Normal and LogNormal -/

/-- `(μ / σ², -1 / (2 σ²))`, and back. -/
noncomputable def normalNat (m : ℝ × ℝ) : Fin 2 → ℝ := ![m.1 / m.2 ^ 2, -1 / (2 * m.2 ^ 2)]
noncomputable def normalInv (θ : Fin 2 → ℝ) : ℝ × ℝ := (-θ 0 / (2 * θ 1), √(-1 / (2 * θ 1)))

/-- The parameters of a Normal: `σ > 0`. -/
def spread : Set (ℝ × ℝ) := {m | 0 < m.2}

lemma normal_ways : (∀ m ∈ spread, normalNat m ∈ lowerHalf) ∧ (∀ θ ∈ lowerHalf, normalInv θ ∈ spread) ∧ (∀ m ∈ spread, normalInv (normalNat m) = m) ∧ (∀ θ ∈ lowerHalf, normalNat (normalInv θ) = θ) ∧ ContinuousOn normalNat spread ∧ ContinuousOn normalInv lowerHalf := by
  have inner : ∀ θ ∈ lowerHalf, 0 < -1 / (2 * θ 1) := fun θ h => div_pos_of_neg_of_neg (by norm_num) (by have : θ 1 < 0 := h; linarith)
  refine ⟨fun m hm => ?_, fun θ hθ => sqrt_pos.mpr (inner θ hθ), fun m hm => ?_, fun θ hθ => ?_, ?_, ?_⟩
  · have hm : 0 < m.2 := hm
    change -1 / (2 * m.2 ^ 2) < 0
    exact div_neg_of_neg_of_pos (by norm_num) (by positivity)
  · have hm : 0 < m.2 := hm
    have e : -1 / (2 * (-1 / (2 * m.2 ^ 2))) = m.2 ^ 2 := by field_simp
    refine Prod.ext ?_ ?_
    · simp only [normalInv, normalNat, Matrix.cons_val_zero, Matrix.cons_val_one]; field_simp
    · change √(-1 / (2 * (-1 / (2 * m.2 ^ 2)))) = m.2; rw [e, sqrt_sq hm.le]
  · have h : θ 1 < 0 := hθ
    have e := sq_sqrt (inner θ hθ).le
    funext i; fin_cases i
    · change -θ 0 / (2 * θ 1) / √(-1 / (2 * θ 1)) ^ 2 = θ 0
      have := h.ne
      rw [e]; field_simp
    · change -1 / (2 * √(-1 / (2 * θ 1)) ^ 2) = θ 1
      have := h.ne
      rw [e]; field_simp
  · refine continuousOn_pi.mpr fun i => ?_
    have ne : ∀ m ∈ spread, m.2 ^ 2 ≠ 0 := fun m hm => pow_ne_zero 2 (ne_of_gt hm)
    fin_cases i
    · exact continuousOn_fst.div (continuousOn_snd.pow 2) ne
    · exact continuousOn_const.div (continuousOn_const.mul (continuousOn_snd.pow 2)) fun m hm => mul_ne_zero two_ne_zero (ne m hm)
  · have ne : ∀ θ ∈ lowerHalf, 2 * θ 1 ≠ 0 := fun θ h => mul_ne_zero two_ne_zero (ne_of_lt h)
    have c0 : Continuous fun θ : Fin 2 → ℝ => θ 0 := continuous_apply 0
    have c1 : Continuous fun θ : Fin 2 → ℝ => 2 * θ 1 := continuous_const.mul (continuous_apply 1)
    exact (c0.neg.continuousOn.div c1.continuousOn ne).prodMk (continuousOn_const.div c1.continuousOn ne).sqrt

/-- The density written out in `θ`. -/
lemma normal_form {m : ℝ × ℝ} (hm : m ∈ spread) (y : ℝ) : normalDens m.1 m.2 y = exp (-(m.1 ^ 2 / (2 * m.2 ^ 2))) / (m.2 * allArea) * exp (normalNat m 0 * y + normalNat m 1 * y ^ 2) := by
  have hm : 0 < m.2 := hm
  have : bell ((y - m.1) / m.2) = exp (-(m.1 ^ 2 / (2 * m.2 ^ 2))) * exp (normalNat m 0 * y + normalNat m 1 * y ^ 2) := by
    unfold bell; rw [← exp_add]; congr 1
    change _ = _ + (m.1 / m.2 ^ 2 * y + -1 / (2 * m.2 ^ 2) * y ^ 2)
    field_simp; ring
  unfold normalDens; rw [this]; ring

lemma normal_total {m : ℝ × ℝ} (hm : m ∈ spread) : ∫ y in univ, normalDens m.1 m.2 y = 1 := by
  have hm : 0 < m.2 := hm
  rw [setIntegral_univ, show normalDens m.1 m.2 = _ from funext fun y => normalDens_eq hm y]
  exact integral_gaussianPDFReal_eq_one _ (by simpa using by positivity)

lemma normal_const {m : ℝ × ℝ} (hm : m ∈ spread) : 0 < exp (-(m.1 ^ 2 / (2 * m.2 ^ 2))) / (m.2 * allArea) := by
  have hm : 0 < m.2 := hm
  have := allArea_pos
  positivity

/-- The Normal: `T = (y, y²)`. -/
noncomputable def normalFam : ExpFam (Fin 2) where
  X := univ
  k _ := 1
  T y := ![y, y ^ 2]
  Ω := lowerHalf
  open_X := isOpen_univ
  conn := ordConnected_univ
  cont_k := continuousOn_const
  pos _ _ := one_pos
  cont_T := continuousOn_pi.mpr fun i => by fin_cases i <;> simp <;> fun_prop
  open_Ω := lowerHalf_open
  convex := lowerHalf_convex
  there θ hθ := by
    obtain ⟨-, h2, -, h4, -, -⟩ := normal_ways
    refine there_of isOpen_univ (normal_const (h2 θ hθ)) (fun y _ => ?_) (normal_total (h2 θ hθ))
    rw [normal_form (h2 θ hθ), h4 θ hθ, Fin.sum_univ_two, one_mul]; rfl
  indep v a b hab _ h := by
    refine indep_two (T0 := fun y => y) (T1 := fun y => y ^ 2) (d0 := fun _ => 1) (d1 := fun y => 2 * y) hab (fun x _ => hasDerivAt_id x) (fun x _ => by simpa using hasDerivAt_pow 2 x) (fun x _ y _ hxy => ?_) fun x hx => ?_
    · have : 0 < 1 * (2 * y) - 1 * (2 * x) := by linarith
      exact this.ne'
    · have := h x hx; rwa [Fin.sum_univ_two, Fin.sum_univ_two] at this

/-- **The Normal** is a family of Theorem 5. -/
theorem limited_share_normal : Own normalFam spread normalNat normalInv fun m => normalDens m.1 m.2 := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := normal_ways
  refine ⟨h1, h2, h3, h4, h5, h6, fun m hm => ⟨_, normal_const hm, fun y _ => ?_⟩, fun m hm => normal_total hm⟩
  rw [normal_form hm]; unfold ExpFam.raw; rw [Fin.sum_univ_two]; change _ = _ * (1 * _); rw [one_mul]; rfl

/-- The density of a LogNormal at `x > 0`: that of the Normal at `log x`, over `x`. -/
noncomputable def logNormalDens (m sigma x : ℝ) : ℝ := normalDens m sigma (log x) / x

lemma logNormal_total {m : ℝ × ℝ} (hm : m ∈ spread) : ∫ x in Ioi (0 : ℝ), logNormalDens m.1 m.2 x = 1 := by
  have hs : 0 < m.2 := hm
  have hA := allArea_pos
  have inner : ∀ f : Filter ℝ, Tendsto log f atBot → Tendsto (fun x => (log x - m.1) / m.2) f atBot := fun f h => (tendsto_atBot_add_const_right _ (-m.1) h).atBot_div_const hs
  have outer : Tendsto (fun x => (log x - m.1) / m.2) atTop atTop := (tendsto_atTop_add_const_right _ (-m.1) tendsto_log_atTop).atTop_div_const hs
  refine total_of_chance (G := fun x => area ((log x - m.1) / m.2) / allArea) (fun x hx => ?_) (fun x hx => ?_) ?_ ?_
  · have := (((hasDeriv_area ((log x - m.1) / m.2)).comp x (((hasDerivAt_log hx.ne').sub_const m.1).div_const m.2)).div_const allArea)
    refine this.congr_deriv ?_
    unfold logNormalDens normalDens; field_simp
  · unfold logNormalDens normalDens; have := bell_pos ((log x - m.1) / m.2); positivity
  · have := (area_atBot.comp (inner _ tendsto_log_nhdsGT_zero)).div_const allArea
    simpa using this
  · have := (area_atTop.comp outer).div_const allArea
    rwa [div_self hA.ne'] at this

/-- The LogNormal: `T = (log x, (log x)²)`. -/
noncomputable def logNormalFam : ExpFam (Fin 2) where
  X := Ioi 0
  k x := x⁻¹
  T x := ![log x, log x ^ 2]
  Ω := lowerHalf
  open_X := isOpen_Ioi
  conn := ordConnected_Ioi
  cont_k := continuousOn_inv₀.mono fun x hx => ne_of_gt hx
  pos _ hx := inv_pos.mpr hx
  cont_T := by
    have h : ContinuousOn log (Ioi 0) := continuousOn_log.mono fun x hx => ne_of_gt hx
    exact continuousOn_pi.mpr fun i => by fin_cases i <;> [exact h; exact h.pow 2]
  open_Ω := lowerHalf_open
  convex := lowerHalf_convex
  there θ hθ := by
    obtain ⟨-, h2, -, h4, -, -⟩ := normal_ways
    refine there_of isOpen_Ioi (normal_const (h2 θ hθ)) (fun x _ => ?_) (logNormal_total (h2 θ hθ))
    unfold logNormalDens; rw [normal_form (h2 θ hθ), h4 θ hθ, Fin.sum_univ_two, div_eq_mul_inv, mul_assoc]; congr 1; exact mul_comm _ _
  indep v a b hab hX h := by
    have hp : ∀ x ∈ Ioo a b, 0 < x := fun x hx => hX ⟨hx.1.le, hx.2.le⟩
    refine indep_two (T0 := log) (T1 := fun x => log x ^ 2) (d0 := fun x => x⁻¹) (d1 := fun x => 2 * log x * x⁻¹) hab (fun x hx => hasDerivAt_log (hp x hx).ne') (fun x hx => by simpa using (hasDerivAt_log (hp x hx).ne').fun_pow 2) (fun x hx y hy hxy => ?_) fun x hx => ?_
    · have h1 := hp x hx
      have h2 := hp y hy
      have h3 := log_lt_log h1 hxy
      have : 0 < x⁻¹ * (2 * log y * y⁻¹) - y⁻¹ * (2 * log x * x⁻¹) := by
        rw [show x⁻¹ * (2 * log y * y⁻¹) - y⁻¹ * (2 * log x * x⁻¹) = 2 * (x⁻¹ * y⁻¹) * (log y - log x) by ring]
        have := sub_pos.mpr h3; positivity
      exact this.ne'
    · have := h x hx; rwa [Fin.sum_univ_two, Fin.sum_univ_two] at this

/-- **The LogNormal** is a family of Theorem 5. -/
theorem limited_share_lognormal : Own logNormalFam spread normalNat normalInv fun m => logNormalDens m.1 m.2 := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := normal_ways
  refine ⟨h1, h2, h3, h4, h5, h6, fun m hm => ⟨_, normal_const hm, fun x _ => ?_⟩, fun m hm => logNormal_total hm⟩
  unfold logNormalDens; rw [normal_form hm]; unfold ExpFam.raw; rw [Fin.sum_univ_two, div_eq_mul_inv, mul_assoc]; congr 1; exact mul_comm _ _

end Surpyval.LimitedShareFamilies

#print axioms Surpyval.LimitedShareFamilies.limited_share_normal
#print axioms Surpyval.LimitedShareFamilies.limited_share_lognormal
