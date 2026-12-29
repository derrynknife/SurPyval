import SurpyvalProofs.LimitedShareFamilies

/-!
# The other families of Theorem 5

The Gamma, Beta, InverseGaussian, Exponential and Rayleigh, as `LimitedShareFamilies.lean` has the Normal and the LogNormal.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.LimitedShareFamiliesMore

open LimitedShareOnePeak LimitedShareOwn LimitedShareFamilies

/-! ## One parameter: Exponential and Rayleigh -/

/-- The parameters `θ` of one number, below 0. -/
def belowZero : Set (Fin 1 → ℝ) := {θ | θ 0 < 0}

lemma belowZero_open : IsOpen belowZero := isOpen_lt (continuous_apply 0) continuous_const
lemma belowZero_convex : Convex ℝ belowZero := fun θ h θ' h' s t hs ht hst => by
  have h : θ 0 < 0 := h
  have h' : θ' 0 < 0 := h'
  change (s • θ + t • θ') 0 < 0
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rcases hs.eq_or_lt with rfl | hs
  · rw [zero_add] at hst; subst hst; linarith
  · nlinarith [mul_neg_of_pos_of_neg hs h, mul_nonpos_of_nonneg_of_nonpos ht h'.le]

/-- A law with the cumulative hazard `r(m) g(x)`, `g` rising from 0 without end: its density has the total 1. -/
lemma pace_total {g g' : ℝ → ℝ} (hg : ∀ x, 0 < x → HasDerivAt g (g' x) x) (pos : ∀ x, 0 < x → 0 < g' x) (low : Tendsto g (𝓝[>] 0) (𝓝 0)) (high : Tendsto g atTop atTop) {r : ℝ} (hr : 0 < r) : ∫ x in Ioi (0 : ℝ), r * g' x * exp (-(r * g x)) = 1 := by
  refine total_of_chance (G := fun x => 1 - exp (-(r * g x))) (fun x hx => ?_) (fun x hx => ?_) ?_ ?_
  · refine ((((hg x hx).const_mul r).fun_neg.exp).const_sub 1).congr_deriv ?_; ring
  · have := pos x hx; positivity
  · have := ((low.const_mul r).neg.rexp).const_sub 1
    simpa using this
  · have := (tendsto_exp_neg_atTop_nhds_zero.comp (high.const_mul_atTop hr)).const_sub 1
    simpa using this

/-- The Exponential: `T = x`. -/
noncomputable def expFam : ExpFam (Fin 1) where
  X := Ioi 0
  k _ := 1
  T x := ![x]
  Ω := belowZero
  open_X := isOpen_Ioi
  conn := ordConnected_Ioi
  cont_k := continuousOn_const
  pos _ _ := one_pos
  cont_T := continuousOn_pi.mpr fun i => by fin_cases i; exact continuousOn_id
  open_Ω := belowZero_open
  convex := belowZero_convex
  there θ hθ := by
    have h : θ 0 < 0 := hθ
    refine there_of isOpen_Ioi (c := -θ 0) (by linarith) (fun x _ => ?_) (pace_total (g := fun x => x) (g' := fun _ => 1) (fun x _ => hasDerivAt_id x) (fun _ _ => one_pos) (tendsto_id.mono_left nhdsWithin_le_nhds) tendsto_id (r := -θ 0) (by linarith))
    rw [Fin.sum_univ_one]; change -θ 0 * 1 * exp (-(-θ 0 * x)) = -θ 0 * (1 * exp (θ 0 * x)); rw [neg_mul (θ 0) x, neg_neg]; ring
  indep v a b hab _ h := by
    have := h b (right_mem_Icc.mpr hab.le)
    rw [Fin.sum_univ_one, Fin.sum_univ_one] at this
    have this : v 0 * b = v 0 * a := this
    funext i; fin_cases i
    have : v 0 * (b - a) = 0 := by linarith
    exact (mul_eq_zero.mp this).resolve_right (by linarith)

/-- The density of an Exponential with the failure rate `lam`. -/
noncomputable def expDens (lam x : ℝ) : ℝ := lam * exp (-(lam * x))

/-- **The Exponential** is a family of Theorem 5. -/
theorem limited_share_exponential : Own expFam (Ioi 0) (fun lam => ![-lam]) (fun θ => -θ 0) expDens where
  onto lam h := show -lam < 0 from neg_neg_of_pos (show 0 < lam from h)
  fro θ h := show 0 < -θ 0 from neg_pos.mpr (show θ 0 < 0 from h)
  left lam _ := neg_neg lam
  right θ _ := by funext i; fin_cases i; exact neg_neg (θ 0)
  cont_to := continuousOn_pi.mpr fun i => by fin_cases i; exact continuousOn_neg
  cont_fro := (continuous_apply 0).neg.continuousOn
  form lam h := ⟨lam, h, fun x _ => by
    unfold expDens ExpFam.raw; rw [Fin.sum_univ_one]; change _ = lam * (1 * exp (-lam * x)); rw [one_mul, neg_mul]⟩
  total lam h := by
    have := pace_total (g := fun x => x) (g' := fun _ => 1) (fun x _ => hasDerivAt_id x) (fun _ _ => one_pos) (tendsto_id.mono_left nhdsWithin_le_nhds) tendsto_id (r := lam) h
    simp only [mul_one] at this; exact this

lemma rayleigh_total {r : ℝ} (hr : 0 < r) : ∫ x in Ioi (0 : ℝ), r * (2 * x) * exp (-(r * x ^ 2)) = 1 := by
  refine pace_total (g := fun x => x ^ 2) (g' := fun x => 2 * x) (fun x _ => by simpa using hasDerivAt_pow 2 x) (fun x hx => by linarith) ?_ (tendsto_pow_atTop two_ne_zero) hr
  have : Tendsto (fun x : ℝ => x ^ 2) (𝓝 0) (𝓝 (0 ^ 2)) := (continuous_pow 2).tendsto 0
  rw [zero_pow two_ne_zero] at this
  exact this.mono_left nhdsWithin_le_nhds

/-- The Rayleigh: `T = x²`. -/
noncomputable def rayleighFam : ExpFam (Fin 1) where
  X := Ioi 0
  k x := x
  T x := ![x ^ 2]
  Ω := belowZero
  open_X := isOpen_Ioi
  conn := ordConnected_Ioi
  cont_k := continuousOn_id
  pos _ h := h
  cont_T := continuousOn_pi.mpr fun i => by fin_cases i; exact continuousOn_pow 2
  open_Ω := belowZero_open
  convex := belowZero_convex
  there θ hθ := by
    have h : θ 0 < 0 := hθ
    refine there_of isOpen_Ioi (c := -θ 0 * 2) (by linarith) (fun x _ => ?_) (rayleigh_total (r := -θ 0) (by linarith))
    rw [Fin.sum_univ_one]; change -θ 0 * (2 * x) * exp (-(-θ 0 * x ^ 2)) = -θ 0 * 2 * (x * exp (θ 0 * x ^ 2)); rw [neg_mul (θ 0) (x ^ 2), neg_neg]; ring
  indep v a b hab hX h := by
    have ha : 0 < a := hX (left_mem_Icc.mpr hab.le)
    have := h b (right_mem_Icc.mpr hab.le)
    rw [Fin.sum_univ_one, Fin.sum_univ_one] at this
    have this : v 0 * b ^ 2 = v 0 * a ^ 2 := this
    funext i; fin_cases i
    have h1 : v 0 * (b ^ 2 - a ^ 2) = 0 := by linarith
    exact (mul_eq_zero.mp h1).resolve_right (by nlinarith)

/-- The density of a Rayleigh with the scale `sigma`. -/
noncomputable def rayleighDens (sigma x : ℝ) : ℝ := x / sigma ^ 2 * exp (-(x ^ 2 / (2 * sigma ^ 2)))

/-- **The Rayleigh** is a family of Theorem 5. -/
theorem limited_share_rayleigh : Own rayleighFam (Ioi 0) (fun sigma => ![-1 / (2 * sigma ^ 2)]) (fun θ => √(-1 / (2 * θ 0))) rayleighDens := by
  have inner : ∀ θ ∈ belowZero, 0 < -1 / (2 * θ 0) := fun θ h => div_pos_of_neg_of_neg (by norm_num) (by have : θ 0 < 0 := h; linarith)
  refine ⟨fun s h => ?_, fun θ h => sqrt_pos.mpr (inner θ h), fun s h => ?_, fun θ hθ => ?_, ?_, ?_, fun s h => ?_, fun s h => ?_⟩
  · have h : 0 < s := h
    change -1 / (2 * s ^ 2) < 0; exact div_neg_of_neg_of_pos (by norm_num) (by positivity)
  · have h : 0 < s := h
    change √(-1 / (2 * (-1 / (2 * s ^ 2)))) = s
    rw [show -1 / (2 * (-1 / (2 * s ^ 2))) = s ^ 2 by field_simp, sqrt_sq h.le]
  · have h : θ 0 ≠ 0 := ne_of_lt hθ
    funext i; fin_cases i
    change -1 / (2 * √(-1 / (2 * θ 0)) ^ 2) = θ 0
    rw [sq_sqrt (inner θ hθ).le]; field_simp
  · refine continuousOn_pi.mpr fun i => ?_
    fin_cases i
    exact continuousOn_const.div (continuousOn_const.mul (continuousOn_pow 2)) fun s h => mul_ne_zero two_ne_zero (pow_ne_zero 2 (ne_of_gt h))
  · have c : Continuous fun θ : Fin 1 → ℝ => 2 * θ 0 := continuous_const.mul (continuous_apply 0)
    exact (continuousOn_const.div c.continuousOn fun θ h => mul_ne_zero two_ne_zero (ne_of_lt h)).sqrt
  · have h : 0 < s := h
    refine ⟨1 / s ^ 2, by positivity, fun x _ => ?_⟩
    unfold rayleighDens ExpFam.raw; rw [Fin.sum_univ_one]
    change _ = 1 / s ^ 2 * (x * exp (-1 / (2 * s ^ 2) * x ^ 2))
    rw [show -1 / (2 * s ^ 2) * x ^ 2 = -(x ^ 2 / (2 * s ^ 2)) by ring]; ring
  · have h : 0 < s := h
    rw [← rayleigh_total (r := 1 / (2 * s ^ 2)) (by positivity)]
    refine setIntegral_congr_fun measurableSet_Ioi fun x _ => ?_
    unfold rayleighDens
    rw [show x ^ 2 / (2 * s ^ 2) = 1 / (2 * s ^ 2) * x ^ 2 by ring]
    field_simp

/-! ## Gamma and Beta -/

lemma gamma_total {a r : ℝ} (ha : 0 < a) (hr : 0 < r) : ∫ x in Ioi (0 : ℝ), gammaPDFReal a r x = 1 := by
  have e : ∀ x ∈ Ioi (0 : ℝ), gammaPDFReal a r x = r ^ a / Gamma a * (x ^ (a - 1) * exp (-(r * x))) := fun x hx => by
    have hx : 0 ≤ x := le_of_lt hx
    simp only [gammaPDFReal, hx, ite_true]; ring
  rw [setIntegral_congr_fun measurableSet_Ioi e, integral_const_mul, integral_rpow_mul_exp_neg_mul_Ioi ha hr, div_rpow zero_le_one hr.le, one_rpow]
  have := Gamma_pos_of_pos ha
  have := rpow_pos_of_pos hr a
  field_simp

/-- `θ = (α, -β)`, with `α > 0` and `β > 0`. -/
def gammaRange : Set (Fin 2 → ℝ) := {θ | 0 < θ 0 ∧ θ 1 < 0}

/-- Two numbers above 0. -/
def quarter : Set (ℝ × ℝ) := {m | 0 < m.1 ∧ 0 < m.2}

lemma mix_pos {s t x y : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) (hst : s + t = 1) (hx : 0 < x) (hy : 0 < y) : 0 < s * x + t * y := by
  rcases hs.eq_or_lt with rfl | hs
  · rw [zero_add] at hst; subst hst; linarith
  · nlinarith [mul_pos hs hx, mul_nonneg ht hy.le]

lemma gamma_form {θ : Fin 2 → ℝ} {x : ℝ} (hx : 0 < x) : gammaPDFReal (θ 0) (-θ 1) x = (-θ 1) ^ θ 0 / Gamma (θ 0) * (x⁻¹ * exp (θ 0 * log x + θ 1 * x)) := by
  simp only [gammaPDFReal, hx.le, ite_true]
  rw [rpow_sub_one hx.ne', rpow_def_of_pos hx, exp_add, neg_mul, neg_neg, mul_comm (log x)]; ring

/-- The Gamma: `T = (log x, x)`. -/
noncomputable def gammaFam : ExpFam (Fin 2) where
  X := Ioi 0
  k x := x⁻¹
  T x := ![log x, x]
  Ω := gammaRange
  open_X := isOpen_Ioi
  conn := ordConnected_Ioi
  cont_k := continuousOn_inv₀.mono fun x hx => ne_of_gt hx
  pos _ hx := inv_pos.mpr hx
  cont_T := continuousOn_pi.mpr fun i => by
    fin_cases i <;> [exact continuousOn_log.mono fun x hx => ne_of_gt hx; exact continuousOn_id]
  open_Ω := (isOpen_lt (continuous_const (y := (0 : ℝ))) (continuous_apply 0)).inter (isOpen_lt (continuous_apply 1) (continuous_const (y := (0 : ℝ))))
  convex θ h θ' h' s t hs ht hst := by
    refine ⟨mix_pos hs ht hst h.1 h'.1, ?_⟩
    have := mix_pos hs ht hst (neg_pos.mpr h.2) (neg_pos.mpr h'.2)
    change s * θ 1 + t * θ' 1 < 0; linarith
  there θ hθ := by
    have h1 : 0 < θ 0 := hθ.1
    have h2 : 0 < -θ 1 := neg_pos.mpr hθ.2
    refine there_of isOpen_Ioi (c := (-θ 1) ^ θ 0 / Gamma (θ 0)) (div_pos (rpow_pos_of_pos h2 _) (Gamma_pos_of_pos h1)) (fun x hx => ?_) (gamma_total h1 h2)
    rw [gamma_form hx, Fin.sum_univ_two]; rfl
  indep v a b hab hX h := by
    have hp : ∀ x ∈ Ioo a b, 0 < x := fun x hx => hX ⟨hx.1.le, hx.2.le⟩
    refine indep_two (T0 := log) (T1 := fun x => x) (d0 := fun x => x⁻¹) (d1 := fun _ => 1) hab (fun x hx => hasDerivAt_log (hp x hx).ne') (fun x _ => hasDerivAt_id x) (fun x hx y hy hxy => ?_) fun x hx => ?_
    · have := (inv_lt_inv₀ (hp y hy) (hp x hx)).mpr hxy
      have : 0 < x⁻¹ * 1 - y⁻¹ * 1 := by linarith
      exact this.ne'
    · have := h x hx; rwa [Fin.sum_univ_two, Fin.sum_univ_two] at this

/-- **The Gamma** is a family of Theorem 5. (`gammaPDFReal α β` is Mathlib's density `β^α / Γ(α) x^(α - 1) e^(-β x)`.) -/
theorem limited_share_gamma : Own gammaFam quarter (fun m => ![m.1, -m.2]) (fun θ => (θ 0, -θ 1)) fun m => gammaPDFReal m.1 m.2 where
  onto m h := ⟨h.1, neg_neg_of_pos h.2⟩
  fro θ h := ⟨h.1, neg_pos.mpr h.2⟩
  left m _ := Prod.ext rfl (neg_neg m.2)
  right θ _ := by funext i; fin_cases i <;> [rfl; exact neg_neg (θ 1)]
  cont_to := continuousOn_pi.mpr fun i => by fin_cases i <;> [exact continuousOn_fst; exact continuousOn_snd.neg]
  cont_fro := ((continuous_apply 0).prodMk (continuous_apply 1).neg).continuousOn
  form m h := ⟨m.2 ^ m.1 / Gamma m.1, div_pos (rpow_pos_of_pos h.2 _) (Gamma_pos_of_pos h.1), fun x hx => by
    have := gamma_form (θ := ![m.1, -m.2]) (x := x) hx
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, neg_neg] at this
    rw [this]; unfold ExpFam.raw; rw [Fin.sum_univ_two]; rfl⟩
  total m h := gamma_total h.1 h.2

lemma beta_total {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : ∫ x in Ioo (0 : ℝ) 1, betaPDFReal a b x = 1 := by
  have h := lintegral_betaPDF_eq_one ha hb
  have e : ∫ x, betaPDFReal a b x = 1 := by
    rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ fun x => ?_) (measurable_betaPDFReal a b).aestronglyMeasurable]
    · unfold betaPDF at h; rw [h]; rfl
    · by_cases hx : 0 < x ∧ x < 1
      · exact (betaPDFReal_pos hx.1 hx.2 ha hb).le
      · simp only [betaPDFReal, hx, ite_false]; exact le_rfl
  refine Eq.trans ?_ e
  refine setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => ?_
  have hx : ¬(0 < x ∧ x < 1) := hx
  simp only [betaPDFReal, hx, ite_false]

lemma beta_form {a b x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) : betaPDFReal a b x = 1 / beta a b * ((x * (1 - x))⁻¹ * exp (a * log x + b * log (1 - x))) := by
  have h1 : 0 < x := hx.1
  have h2 : 0 < 1 - x := sub_pos.mpr hx.2
  have hx : 0 < x ∧ x < 1 := hx
  simp only [betaPDFReal, hx, and_self, ite_true]
  rw [rpow_sub_one h1.ne', rpow_sub_one h2.ne', rpow_def_of_pos h1, rpow_def_of_pos h2, exp_add, mul_comm a, mul_comm b, mul_inv]; ring

/-- Two numbers above 0, as `θ`. -/
def betaRange : Set (Fin 2 → ℝ) := {θ | 0 < θ 0 ∧ 0 < θ 1}

/-- The Beta: `T = (log x, log (1 - x))`. -/
noncomputable def betaFam : ExpFam (Fin 2) where
  X := Ioo 0 1
  k x := (x * (1 - x))⁻¹
  T x := ![log x, log (1 - x)]
  Ω := betaRange
  open_X := isOpen_Ioo
  conn := ordConnected_Ioo
  cont_k := (continuousOn_id.mul (continuousOn_const.sub continuousOn_id)).inv₀ fun x hx => mul_ne_zero (ne_of_gt hx.1) (sub_ne_zero.mpr (ne_of_gt hx.2))
  pos x hx := inv_pos.mpr (mul_pos hx.1 (sub_pos.mpr hx.2))
  cont_T := continuousOn_pi.mpr fun i => by
    fin_cases i
    · exact continuousOn_log.mono fun x hx => ne_of_gt hx.1
    · exact (continuousOn_const.sub continuousOn_id).log fun x hx => sub_ne_zero.mpr (ne_of_gt hx.2)
  open_Ω := (isOpen_lt (continuous_const (y := (0 : ℝ))) (continuous_apply 0)).inter (isOpen_lt (continuous_const (y := (0 : ℝ))) (continuous_apply 1))
  convex θ h θ' h' s t hs ht hst := ⟨mix_pos hs ht hst h.1 h'.1, mix_pos hs ht hst h.2 h'.2⟩
  there θ hθ := by
    refine there_of isOpen_Ioo (c := 1 / beta (θ 0) (θ 1)) (one_div_pos.mpr (beta_pos hθ.1 hθ.2)) (fun x hx => ?_) (beta_total hθ.1 hθ.2)
    rw [beta_form hx, Fin.sum_univ_two]; rfl
  indep v a b hab hX h := by
    have hp : ∀ x ∈ Ioo a b, 0 < x ∧ x < 1 := fun x hx => hX ⟨hx.1.le, hx.2.le⟩
    refine indep_two (T0 := log) (T1 := fun x => log (1 - x)) (d0 := fun x => x⁻¹) (d1 := fun x => -(1 - x)⁻¹) hab (fun x hx => hasDerivAt_log (hp x hx).1.ne') (fun x hx => ?_) (fun x hx y hy hxy => ?_) fun x hx => ?_
    · have h2 : 1 - x ≠ 0 := sub_ne_zero.mpr (ne_of_gt (hp x hx).2)
      refine (((hasDerivAt_id x).const_sub 1).log h2).congr_deriv ?_
      simp only [id]; rw [neg_div, one_div]
    · obtain ⟨x0, x1⟩ := hp x hx
      obtain ⟨y0, y1⟩ := hp y hy
      have x1 := sub_pos.mpr x1
      have y1 := sub_pos.mpr y1
      have e : x⁻¹ * -(1 - y)⁻¹ - y⁻¹ * -(1 - x)⁻¹ = (x - y) / (x * y * (1 - x) * (1 - y)) := by field_simp; ring
      rw [e]; exact (div_neg_of_neg_of_pos (by linarith) (by positivity)).ne
    · have := h x hx; rwa [Fin.sum_univ_two, Fin.sum_univ_two] at this

/-- **The Beta** is a family of Theorem 5. (`betaPDFReal α β` is Mathlib's density `x^(α - 1) (1 - x)^(β - 1) / B(α, β)`.) -/
theorem limited_share_beta : Own betaFam quarter (fun m => ![m.1, m.2]) (fun θ => (θ 0, θ 1)) fun m => betaPDFReal m.1 m.2 where
  onto m h := h
  fro θ h := h
  left m _ := rfl
  right θ _ := by funext i; fin_cases i <;> rfl
  cont_to := continuousOn_pi.mpr fun i => by fin_cases i <;> [exact continuousOn_fst; exact continuousOn_snd]
  cont_fro := ((continuous_apply 0).prodMk (continuous_apply 1)).continuousOn
  form m h := ⟨1 / beta m.1 m.2, one_div_pos.mpr (beta_pos h.1 h.2), fun x hx => by
    rw [beta_form hx]; unfold ExpFam.raw; rw [Fin.sum_univ_two]; rfl⟩
  total m h := beta_total h.1 h.2

/-! ## InverseGaussian -/

/-- The density of an InverseGaussian with the mean `mu` and the shape `lam`. -/
noncomputable def invGaussDens (mu lam x : ℝ) : ℝ := √(lam / (2 * π * x ^ 3)) * exp (-(lam * (x - mu) ^ 2 / (2 * mu ^ 2 * x)))

lemma invGauss_form {mu lam x : ℝ} (hm : 0 < mu) (hl : 0 < lam) (hx : 0 < x) : invGaussDens mu lam x = √(lam / (2 * π)) * exp (lam / mu) * ((√(x ^ 3))⁻¹ * exp (-lam / (2 * mu ^ 2) * x + -lam / 2 * x⁻¹)) := by
  unfold invGaussDens
  have e1 : √(lam / (2 * π * x ^ 3)) = √(lam / (2 * π)) * (√(x ^ 3))⁻¹ := by
    rw [← div_div, sqrt_div (by positivity), div_eq_mul_inv]
  have e2 : exp (-(lam * (x - mu) ^ 2 / (2 * mu ^ 2 * x))) = exp (lam / mu) * exp (-lam / (2 * mu ^ 2) * x + -lam / 2 * x⁻¹) := by
    rw [← exp_add]; congr 1; field_simp; ring
  rw [e1, e2]; ring

/-- The two places in the chance `Φ(u) + e^(2 λ / μ) Φ(v)` of a failure by `x`. -/
noncomputable def upPlace (mu lam x : ℝ) : ℝ := √lam * (√x / mu - (√x)⁻¹)
noncomputable def downPlace (mu lam x : ℝ) : ℝ := -(√lam * (√x / mu + (√x)⁻¹))

lemma invGauss_total {mu lam : ℝ} (hm : 0 < mu) (hl : 0 < lam) : ∫ x in Ioi (0 : ℝ), invGaussDens mu lam x = 1 := by
  have hs := sqrt_pos.mpr hl
  have hA := allArea_pos
  have low : Tendsto (fun x : ℝ => √x) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, eventually_nhdsWithin_of_forall fun x hx => sqrt_pos.mpr hx⟩
    have := (continuous_sqrt.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    rwa [sqrt_zero] at this
  have lowInv : Tendsto (fun x : ℝ => (√x)⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero.comp low
  have lowDiv : Tendsto (fun x : ℝ => √x / mu) (𝓝[>] 0) (𝓝 0) := by simpa using (low.mono_right nhdsWithin_le_nhds).div_const mu
  have highDiv : Tendsto (fun x : ℝ => √x / mu) atTop atTop := tendsto_sqrt_atTop.atTop_div_const hm
  have highInv : Tendsto (fun x : ℝ => (√x)⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero.comp tendsto_sqrt_atTop
  refine total_of_chance (G := fun x => (area (upPlace mu lam x) + exp (2 * lam / mu) * area (downPlace mu lam x)) / allArea) (fun x hx => ?_) (fun x hx => by unfold invGaussDens; positivity) ?_ ?_
  · have q := sqrt_pos.mpr hx
    have q2 := sq_sqrt hx.le
    have ds := hasDerivAt_sqrt hx.ne'
    have dv := ds.fun_inv q.ne'
    have du := (((ds.div_const mu).fun_sub dv).const_mul (√lam))
    have dw := (((ds.div_const mu).fun_add dv).const_mul (√lam)).fun_neg
    have h := ((((hasDeriv_area _).comp x du).add (((hasDeriv_area _).comp x dw).const_mul (exp (2 * lam / mu)))).div_const allArea)
    refine h.congr_deriv ?_
    have l2 := sq_sqrt hl.le
    have b1 : bell (√lam * (√x / mu - (√x)⁻¹)) = exp (lam / mu) * exp (-lam / (2 * mu ^ 2) * x + -lam / 2 * x⁻¹) := by
      unfold bell; rw [← exp_add]; congr 1
      rw [mul_pow, l2]; field_simp; rw [q2]; ring
    have b2 : exp (2 * lam / mu) * bell (-(√lam * (√x / mu + (√x)⁻¹))) = exp (lam / mu) * exp (-lam / (2 * mu ^ 2) * x + -lam / 2 * x⁻¹) := by
      unfold bell; rw [← exp_add, ← exp_add]; congr 1
      rw [neg_sq, mul_pow, l2]; field_simp; rw [q2]; ring
    have r3 : √(x ^ 3) = √x ^ 3 := by rw [← sqrt_sq (by positivity : 0 ≤ √x ^ 3)]; congr 1; rw [← pow_mul, mul_comm 3 2, pow_mul, q2]
    have r2 : √(lam / (2 * π)) = √lam / allArea := by rw [allArea_eq, sqrt_div hl.le]
    rw [invGauss_form hm hl hx, r3, r2, ← mul_assoc (exp (2 * lam / mu)), b2, b1]
    field_simp; ring
  · have t1 : Tendsto (fun x => upPlace mu lam x) (𝓝[>] 0) atBot := by
      have := (lowDiv.add_atBot (tendsto_neg_atTop_atBot.comp lowInv)).const_mul_atBot hs
      exact this.congr fun x => by simp only [upPlace, Function.comp]; ring
    have t2 : Tendsto (fun x => downPlace mu lam x) (𝓝[>] 0) atBot := tendsto_neg_atTop_atBot.comp ((lowDiv.add_atTop lowInv).const_mul_atTop hs)
    have := ((area_atBot.comp t1).add ((area_atBot.comp t2).const_mul (exp (2 * lam / mu)))).div_const allArea
    simpa using this
  · have t1 : Tendsto (fun x => upPlace mu lam x) atTop atTop := by
      have := (highDiv.atTop_add (highInv.neg)).const_mul_atTop hs
      exact this.congr fun x => by simp only [upPlace]; ring
    have t2 : Tendsto (fun x => downPlace mu lam x) atTop atBot := tendsto_neg_atTop_atBot.comp ((highDiv.atTop_add highInv).const_mul_atTop hs)
    have := ((area_atTop.comp t1).add ((area_atBot.comp t2).const_mul (exp (2 * lam / mu)))).div_const allArea
    rw [mul_zero, add_zero, div_self hA.ne'] at this
    exact this

/-- Two numbers below 0. -/
def bothBelow : Set (Fin 2 → ℝ) := {θ | θ 0 < 0 ∧ θ 1 < 0}

/-- `(-λ / (2 μ²), -λ / 2)`, and back. -/
noncomputable def invGaussNat (m : ℝ × ℝ) : Fin 2 → ℝ := ![-m.2 / (2 * m.1 ^ 2), -m.2 / 2]
noncomputable def invGaussInv (θ : Fin 2 → ℝ) : ℝ × ℝ := (√(θ 1 / θ 0), -2 * θ 1)

lemma invGauss_ways : (∀ m ∈ quarter, invGaussNat m ∈ bothBelow) ∧ (∀ θ ∈ bothBelow, invGaussInv θ ∈ quarter) ∧ (∀ m ∈ quarter, invGaussInv (invGaussNat m) = m) ∧ (∀ θ ∈ bothBelow, invGaussNat (invGaussInv θ) = θ) ∧ ContinuousOn invGaussNat quarter ∧ ContinuousOn invGaussInv bothBelow := by
  refine ⟨fun m hm => ?_, fun θ hθ => ⟨sqrt_pos.mpr (div_pos_of_neg_of_neg hθ.2 hθ.1), ?_⟩, fun m hm => ?_, fun θ hθ => ?_, ?_, ?_⟩
  · obtain ⟨h1, h2⟩ : 0 < m.1 ∧ 0 < m.2 := hm
    exact ⟨div_neg_of_neg_of_pos (by linarith) (by positivity), div_neg_of_neg_of_pos (by linarith) two_pos⟩
  · have : θ 1 < 0 := hθ.2
    change 0 < -2 * θ 1; linarith
  · obtain ⟨h1, h2⟩ : 0 < m.1 ∧ 0 < m.2 := hm
    refine Prod.ext ?_ ?_
    · change √(-m.2 / 2 / (-m.2 / (2 * m.1 ^ 2))) = m.1
      rw [show -m.2 / 2 / (-m.2 / (2 * m.1 ^ 2)) = m.1 ^ 2 by field_simp, sqrt_sq h1.le]
    · change -2 * (-m.2 / 2) = m.2; ring
  · have h0 : θ 0 ≠ 0 := ne_of_lt hθ.1
    have h1 : θ 1 ≠ 0 := ne_of_lt hθ.2
    funext i; fin_cases i
    · change -(-2 * θ 1) / (2 * √(θ 1 / θ 0) ^ 2) = θ 0
      rw [sq_sqrt (div_pos_of_neg_of_neg hθ.2 hθ.1).le]; field_simp
    · change -(-2 * θ 1) / 2 = θ 1; ring
  · refine continuousOn_pi.mpr fun i => ?_
    fin_cases i
    · exact continuousOn_snd.neg.div (continuousOn_const.mul (continuousOn_fst.pow 2)) fun m hm => mul_ne_zero two_ne_zero (pow_ne_zero 2 (ne_of_gt hm.1))
    · exact (continuous_snd.neg.div_const 2).continuousOn
  · have d : ContinuousOn (fun θ : Fin 2 → ℝ => θ 1 / θ 0) bothBelow := (continuous_apply 1).continuousOn.div (continuous_apply 0).continuousOn fun θ hθ => ne_of_lt hθ.1
    exact d.sqrt.prodMk (continuous_const.mul (continuous_apply 1)).continuousOn

/-- The InverseGaussian: `T = (x, 1 / x)`. -/
noncomputable def invGaussFam : ExpFam (Fin 2) where
  X := Ioi 0
  k x := (√(x ^ 3))⁻¹
  T x := ![x, x⁻¹]
  Ω := bothBelow
  open_X := isOpen_Ioi
  conn := ordConnected_Ioi
  cont_k := (continuousOn_pow 3).sqrt.inv₀ fun x hx => ne_of_gt (sqrt_pos.mpr (pow_pos hx 3))
  pos _ hx := inv_pos.mpr (sqrt_pos.mpr (pow_pos hx 3))
  cont_T := continuousOn_pi.mpr fun i => by
    fin_cases i <;> [exact continuousOn_id; exact continuousOn_inv₀.mono fun x hx => ne_of_gt hx]
  open_Ω := (isOpen_lt (continuous_apply 0) (continuous_const (y := (0 : ℝ)))).inter (isOpen_lt (continuous_apply 1) (continuous_const (y := (0 : ℝ))))
  convex θ h θ' h' s t hs ht hst := by
    have h1 := mix_pos hs ht hst (neg_pos.mpr h.1) (neg_pos.mpr h'.1)
    have h2 := mix_pos hs ht hst (neg_pos.mpr h.2) (neg_pos.mpr h'.2)
    refine ⟨?_, ?_⟩
    · change s * θ 0 + t * θ' 0 < 0; linarith
    · change s * θ 1 + t * θ' 1 < 0; linarith
  there θ hθ := by
    obtain ⟨-, h2, -, h4, -, -⟩ := invGauss_ways
    obtain ⟨m, hm, e⟩ : ∃ m ∈ quarter, invGaussNat m = θ := ⟨_, h2 θ hθ, h4 θ hθ⟩
    subst e
    refine there_of isOpen_Ioi (c := √(m.2 / (2 * π)) * exp (m.2 / m.1)) (by have : 0 < m.2 := hm.2; positivity) (fun x hx => ?_) (invGauss_total hm.1 hm.2)
    rw [invGauss_form hm.1 hm.2 hx, Fin.sum_univ_two]; rfl
  indep v a b hab hX h := by
    have hp : ∀ x ∈ Ioo a b, 0 < x := fun x hx => hX ⟨hx.1.le, hx.2.le⟩
    refine indep_two (T0 := fun x => x) (T1 := fun x => x⁻¹) (d0 := fun _ => 1) (d1 := fun x => -(x ^ 2)⁻¹) hab (fun x _ => hasDerivAt_id x) (fun x hx => hasDerivAt_inv (hp x hx).ne') (fun x hx y hy hxy => ?_) fun x hx => ?_
    · have h1 := hp x hx
      have := (inv_lt_inv₀ (pow_pos (hp y hy) 2) (pow_pos h1 2)).mpr (by nlinarith)
      have : 0 < 1 * -(y ^ 2)⁻¹ - 1 * -(x ^ 2)⁻¹ := by linarith
      exact this.ne'
    · have := h x hx; rwa [Fin.sum_univ_two, Fin.sum_univ_two] at this

/-- **The InverseGaussian** is a family of Theorem 5. -/
theorem limited_share_inverse_gaussian : Own invGaussFam quarter invGaussNat invGaussInv fun m => invGaussDens m.1 m.2 := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := invGauss_ways
  refine ⟨h1, h2, h3, h4, h5, h6, fun m hm => ⟨√(m.2 / (2 * π)) * exp (m.2 / m.1), by have : 0 < m.2 := hm.2; positivity, fun x hx => ?_⟩, fun m hm => invGauss_total hm.1 hm.2⟩
  rw [invGauss_form hm.1 hm.2 hx]; unfold ExpFam.raw; rw [Fin.sum_univ_two]; rfl

end Surpyval.LimitedShareFamiliesMore

#print axioms Surpyval.LimitedShareFamiliesMore.limited_share_exponential
#print axioms Surpyval.LimitedShareFamiliesMore.limited_share_rayleigh
#print axioms Surpyval.LimitedShareFamiliesMore.limited_share_gamma
#print axioms Surpyval.LimitedShareFamiliesMore.limited_share_beta
#print axioms Surpyval.LimitedShareFamiliesMore.limited_share_inverse_gaussian
