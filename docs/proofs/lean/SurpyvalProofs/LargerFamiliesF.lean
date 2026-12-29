import SurpyvalProofs.LargerFamiliesTypes
import SurpyvalProofs.LargerFamiliesCells

/-!
**Theorem 13** of larger_families.rst, the GeneralizedF with `p = s₁ / (s₁ + s₂)` held: its log-likelihood is `N C(s)` plus a jointly concave function; as
`s = s₁ + s₂` falls to 0 it tends to that of the laws with two exponential tails; and how the best of these moves with `p`.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws

namespace Surpyval.LargerFamiliesF

/-! ## The density -/

/-- The log density of `z = log (G₁ / G₂)`, but for a constant. -/
noncomputable def fz (a b z : ℝ) : ℝ := a * z - (a + b) * log (1 + exp z)

/-- The package's density of a `GeneralizedF` of the log of the age: with `δ = √(Q² + 2 P)`, `e^z` has an F distribution on `2 s₁` and `2 s₂` degrees of
freedom, `z = δ (y - mu) / sigma`, so `z + log (s₁ / s₂)` is `log (G₁ / G₂)`. -/
noncomputable def genF (mu sigma Q P y : ℝ) : ℝ :=
  let d := √(Q ^ 2 + 2 * P)
  let s₁ := 2 / (d * (d + Q))
  let s₂ := 2 / (d * (d - Q))
  d / sigma * (exp (fz s₁ s₂ (d * ((y - mu) / sigma) + log (s₁ / s₂))) / ProbabilityTheory.beta s₁ s₂)

lemma one_add_pos (z : ℝ) : 0 < 1 + exp z := by have := exp_pos z; linarith

lemma beta_pos {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : 0 < ProbabilityTheory.beta a b := by
  rw [ProbabilityTheory.beta]
  exact div_pos (mul_pos (Gamma_pos_of_pos ha) (Gamma_pos_of_pos hb)) (Gamma_pos_of_pos (by linarith))

/-- The share `x = e^z / (1 + e^z)`. -/
noncomputable def share (z : ℝ) : ℝ := exp z / (1 + exp z)

lemma share_mem (z : ℝ) : 0 < share z ∧ share z < 1 ∧ 1 - share z = 1 / (1 + exp z) := by
  have h := one_add_pos z
  refine ⟨div_pos (exp_pos z) h, by rw [share, div_lt_one h]; linarith, by rw [share]; field_simp; ring⟩

lemma hasDeriv_share (z : ℝ) : HasDerivAt share (share z * (1 - share z)) z := by
  have h := one_add_pos z
  refine ((hasDerivAt_exp z).div ((hasDerivAt_exp z).const_add 1) h.ne').congr_deriv ?_
  rw [(share_mem z).2.2, share]; field_simp; ring

lemma share_image : share '' univ = Ioo 0 1 := by
  ext x; constructor
  · rintro ⟨z, -, rfl⟩; exact ⟨(share_mem z).1, (share_mem z).2.1⟩
  · rintro ⟨h0, h1⟩
    have h2 : 0 < 1 - x := by linarith
    refine ⟨log (x / (1 - x)), mem_univ _, ?_⟩
    rw [share, exp_log (div_pos h0 h2)]; field_simp; ring

lemma share_mono : StrictMono share := strictMono_of_deriv_pos fun z => by
  obtain ⟨h0, h1, -⟩ := share_mem z
  rw [(hasDeriv_share z).deriv]; exact mul_pos h0 (by linarith)

lemma share_pow {a b : ℝ} (z : ℝ) : |share z * (1 - share z)| • (share z ^ (a - 1) * (1 - share z) ^ (b - 1)) = exp (fz a b z) := by
  obtain ⟨h0, h1, h2⟩ := share_mem z
  have h3 : 0 < 1 - share z := by linarith
  have e1 : log (share z) = z - log (1 + exp z) := by rw [share, log_div (exp_pos z).ne' (one_add_pos z).ne', log_exp]
  have e2 : log (1 - share z) = -log (1 + exp z) := by rw [h2, log_div one_ne_zero (one_add_pos z).ne', log_one, zero_sub]
  rw [abs_of_pos (mul_pos h0 h3), smul_eq_mul, rpow_sub_one h0.ne', rpow_sub_one h3.ne', rpow_def_of_pos h0, rpow_def_of_pos h3]
  have : share z * (1 - share z) * (exp (log (share z) * a) / share z * (exp (log (1 - share z) * b) / (1 - share z))) =
      exp (log (share z) * a) * exp (log (1 - share z) * b) := by field_simp
  rw [this, ← exp_add, e1, e2, fz]; congr 1; ring

/-- The Beta integral on the log odds. -/
lemma fz_integral {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : Integrable (fun z => exp (fz a b z)) ∧ ∫ z, exp (fz a b z) = ProbabilityTheory.beta a b := by
  have hB := beta_pos ha hb
  set f : ℝ → ℝ := fun x => x ^ (a - 1) * (1 - x) ^ (b - 1) with hf
  have nn : ∀ x ∈ Ioo (0 : ℝ) 1, 0 ≤ f x := fun x hx => mul_nonneg (rpow_nonneg hx.1.le _) (rpow_nonneg (by linarith [hx.2]) _)
  have meas : Measurable f := by simp only [hf]; fun_prop
  -- the integral on (0, 1)
  have h1 : ∫⁻ x in Ioo (0 : ℝ) 1, ENNReal.ofReal (f x) = ENNReal.ofReal (ProbabilityTheory.beta a b) := by
    have h := ProbabilityTheory.lintegral_betaPDF_eq_one ha hb
    have e : ∀ x, ProbabilityTheory.betaPDF a b x = indicator (Ioo (0 : ℝ) 1) (fun x => ENNReal.ofReal (1 / ProbabilityTheory.beta a b) * ENNReal.ofReal (f x)) x := by
      intro x
      rw [ProbabilityTheory.betaPDF, ProbabilityTheory.betaPDFReal]
      by_cases hx : 0 < x ∧ x < 1
      · rw [ite_eq_left hx, indicator_of_mem (show x ∈ Ioo (0 : ℝ) 1 from hx), ← ENNReal.ofReal_mul (by positivity)]
        congr 1; simp only [hf]; ring
      · rw [ite_eq_right hx, indicator_of_notMem (show x ∉ Ioo (0 : ℝ) 1 from hx), ENNReal.ofReal_zero]
    simp_rw [e] at h
    rw [lintegral_indicator measurableSet_Ioo, lintegral_const_mul _ (by fun_prop)] at h
    have h2 := congrArg (ENNReal.ofReal (ProbabilityTheory.beta a b) * ·) h
    simp only [mul_one, ← mul_assoc] at h2
    rwa [← ENNReal.ofReal_mul hB.le, mul_one_div_cancel hB.ne', ENNReal.ofReal_one, one_mul] at h2
  have hae : 0 ≤ᵐ[volume.restrict (Ioo (0 : ℝ) 1)] f := (ae_restrict_iff' measurableSet_Ioo).2 (.of_forall nn)
  have hi : IntegrableOn f (Ioo 0 1) := by
    refine ⟨meas.aestronglyMeasurable, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal hae, h1]; exact ENNReal.ofReal_lt_top
  have hv : ∫ x in Ioo (0 : ℝ) 1, f x = ProbabilityTheory.beta a b := by
    rw [integral_eq_lintegral_of_nonneg_ae hae meas.aestronglyMeasurable, h1, ENNReal.toReal_ofReal hB.le]
  have hd : ∀ z ∈ (univ : Set ℝ), HasDerivWithinAt share (share z * (1 - share z)) univ z := fun z _ => (hasDeriv_share z).hasDerivWithinAt
  have hinj : InjOn share univ := share_mono.injective.injOn
  constructor
  · have := (integrableOn_image_iff_integrableOn_abs_deriv_smul MeasurableSet.univ hd hinj f).1 (by rw [share_image]; exact hi)
    rw [integrableOn_univ] at this
    exact this.congr (.of_forall fun z => share_pow z)
  · have := integral_image_eq_integral_abs_deriv_smul MeasurableSet.univ hd hinj f
    rw [share_image, hv, setIntegral_univ] at this
    rw [this]
    exact integral_congr_ae (.of_forall fun z => (share_pow z).symm)

/-! ## With `p` held -/

/-- The part that is jointly concave in `s` and `u = s z`. -/
noncomputable def fpsi (p : ℝ) (q : ℝ × ℝ) : ℝ := p * q.2 - q.1 * log (1 + exp (q.2 / q.1))

/-- `C(s) = -log B(s₁, s₂) - log s`. -/
noncomputable def fC (p s : ℝ) : ℝ := -log (ProbabilityTheory.beta (p * s) ((1 - p) * s)) - log s

lemma soft_convex : ConvexOn ℝ univ fun x : ℝ => log (1 + exp x) := by
  have d1 : ∀ x : ℝ, HasDerivAt (fun x => log (1 + exp x)) (share x) x := fun x => ((hasDerivAt_exp x).const_add 1).log (one_add_pos x).ne'
  have hm : MonotoneOn (deriv fun x : ℝ => log (1 + exp x)) (interior univ) := by
    rw [show (deriv fun x : ℝ => log (1 + exp x)) = share from funext fun x => (d1 x).deriv]; exact share_mono.monotone.monotoneOn _
  exact hm.convexOn_of_deriv convex_univ (fun x _ => (d1 x).continuousAt.continuousWithinAt) fun x _ => (d1 x).differentiableAt.differentiableWithinAt

lemma fpsi_concave (p : ℝ) : ConcaveOn ℝ (Ioi 0 ×ˢ univ) (fpsi p) := by
  have h2 : ConcaveOn ℝ (Ioi (0 : ℝ) ×ˢ (univ : Set ℝ)) fun q : ℝ × ℝ => p * q.2 :=
    (p • LinearMap.snd ℝ ℝ ℝ).concaveOn ((convex_Ioi 0).prod convex_univ)
  exact (h2.sub (convex_perspective soft_convex)).congr fun q _ => rfl

lemma fpsi_eq {p s : ℝ} (hs : 0 < s) (u : ℝ) : fpsi p (s, u) = fz (p * s) ((1 - p) * s) (u / s) := by
  simp only [fpsi, fz]; field_simp; ring

/-- `s log (1 + e^{u / s})` is between `max(u, 0)` and that and `s log 2`. -/
lemma soft_near {s : ℝ} (hs : 0 < s) (u : ℝ) : max u 0 ≤ s * log (1 + exp (u / s)) ∧ s * log (1 + exp (u / s)) ≤ max u 0 + s * log 2 := by
  have h := one_add_pos (u / s)
  have e : max u 0 = s * max (u / s) 0 := by
    rw [mul_max_of_nonneg _ _ hs.le, mul_zero, mul_div_cancel₀ _ hs.ne']
  rw [e, ← mul_add]
  refine ⟨mul_le_mul_of_nonneg_left ?_ hs.le, mul_le_mul_of_nonneg_left ?_ hs.le⟩
  · refine max_le ?_ (log_nonneg (by have := exp_pos (u / s); linarith))
    rw [le_log_iff_exp_le h]; linarith
  · rw [log_le_iff_le_exp h, exp_add, exp_log two_pos]
    have h1 : exp (u / s) ≤ exp (max (u / s) 0) := exp_le_exp.2 (le_max_left _ _)
    have h2 : 1 ≤ exp (max (u / s) 0) := one_le_exp (le_max_right _ _)
    linarith

lemma fpsi_nonpos {p s : ℝ} (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) (u : ℝ) : fpsi p (s, u) ≤ 0 := by
  have := (soft_near hs u).1
  simp only [fpsi]
  rcases le_total u 0 with h | h
  · rw [max_eq_right h] at this; nlinarith
  · rw [max_eq_left h] at this; nlinarith

lemma fpsi_integral {p s : ℝ} (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) : Integrable (fun u => exp (fpsi p (s, u))) ∧
    ∫ u, exp (fpsi p (s, u)) = s * ProbabilityTheory.beta (p * s) ((1 - p) * s) := by
  obtain ⟨h1, h2⟩ := fz_integral (mul_pos hp hs) (mul_pos (sub_pos.2 hp1) hs)
  have e : (fun u => exp (fpsi p (s, u))) = fun u => (fun z => exp (fz (p * s) ((1 - p) * s) z)) (u / s) := by
    ext u; rw [fpsi_eq hs]
  rw [e]
  refine ⟨h1.comp_div hs.ne', ?_⟩
  rw [Measure.integral_comp_div (fun z => exp (fz (p * s) ((1 - p) * s) z)), h2, abs_of_pos hs, smul_eq_mul]

/-- The GeneralizedFs with `p` held, as a family of one shape, `s`. -/
noncomputable def ffamily (p : ℝ) (hp : 0 < p) (hp1 : p < 1) : Family where
  C := fC p
  psi := fpsi p
  concave := fpsi_concave p
  integrable := fun _ hs => (fpsi_integral hp hp1 hs).1
  bounded := fun s hs => ⟨1, by rintro _ ⟨u, rfl⟩; exact exp_le_one_iff.2 (fpsi_nonpos hp hp1 hs u)⟩

lemma exp_fC {p s : ℝ} (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) : exp (fC p s) = 1 / (s * ProbabilityTheory.beta (p * s) ((1 - p) * s)) := by
  have hB := beta_pos (mul_pos hp hs) (mul_pos (sub_pos.2 hp1) hs)
  rw [fC, exp_sub, exp_neg, exp_log hB, exp_log hs]; field_simp

lemma ffamily_integral {p : ℝ} (hp : 0 < p) (hp1 : p < 1) (s : ℝ) (hs : 0 < s) : ∫ u, (ffamily p hp hp1).dens s u = 1 := by
  have hB := beta_pos (mul_pos hp hs) (mul_pos (sub_pos.2 hp1) hs)
  simp only [Family.dens, exp_add]
  rw [integral_const_mul]
  show exp (fC p s) * ∫ u, exp (fpsi p (s, u)) = 1
  rw [(fpsi_integral hp hp1 hs).2, exp_fC hp hp1 hs]
  exact one_div_mul_cancel (mul_pos hs hB).ne'

/-- The package's densities are these: `s₁ = p s`, `s₂ = (1 - p) s`, and `ρ = s δ / sigma`. -/
theorem genF_eq_placed {mu sigma Q P : ℝ} (hs : 0 < sigma) (hP : 0 < P) : ∃ p, ∃ hp : 0 < p, ∃ hp1 : p < 1, ∃ s > 0, ∃ r > 0, ∃ a,
    genF mu sigma Q P = placed ((ffamily p hp hp1).dens s) r a := by
  set d := √(Q ^ 2 + 2 * P) with hd
  have hd2 : d ^ 2 = Q ^ 2 + 2 * P := sq_sqrt (by positivity)
  have hd0 : 0 < d := sqrt_pos.2 (by positivity)
  have hq := abs_lt_of_sq_lt_sq (show Q ^ 2 < d ^ 2 by linarith) hd0.le
  obtain ⟨q1, q2⟩ := abs_lt.1 hq
  have g1 : 0 < d + Q := by linarith
  have g2 : 0 < d - Q := by linarith
  set s₁ := 2 / (d * (d + Q)) with h1
  set s₂ := 2 / (d * (d - Q)) with h2
  have p1 : 0 < s₁ := by positivity
  have p2 : 0 < s₂ := by positivity
  have p3 : 0 < s₁ + s₂ := by linarith
  have e1 : s₁ / (s₁ + s₂) * (s₁ + s₂) = s₁ := by field_simp
  have e2 : (1 - s₁ / (s₁ + s₂)) * (s₁ + s₂) = s₂ := by field_simp; ring
  refine ⟨s₁ / (s₁ + s₂), by positivity, by rw [div_lt_one p3]; linarith, s₁ + s₂, p3, (s₁ + s₂) * (d / sigma), by positivity,
    (s₁ + s₂) * (d / sigma * mu - log (s₁ / s₂)), ?_⟩
  ext y
  simp only [genF, placed, Family.dens, exp_add]
  show _ = _ * (exp (fC _ _) * exp (fpsi _ _))
  rw [exp_fC (by positivity) (by rw [div_lt_one p3]; linarith) p3, fpsi_eq p3, e1, e2]
  have e3 : ((s₁ + s₂) * (d / sigma) * y - (s₁ + s₂) * (d / sigma * mu - log (s₁ / s₂))) / (s₁ + s₂) = d * ((y - mu) / sigma) + log (s₁ / s₂) := by
    field_simp; ring
  rw [e3, ← hd, ← h1, ← h2]
  have hB := (beta_pos p1 p2).ne'
  generalize exp (fz s₁ s₂ (d * ((y - mu) / sigma) + log (s₁ / s₂))) = X
  field_simp

/-- And each of these is one of the package's. -/
theorem placed_eq_genF {p s r : ℝ} (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) (hr : 0 < r) (a : ℝ) : ∃ mu sigma Q P, 0 < sigma ∧ 0 < P ∧
    placed ((ffamily p hp hp1).dens s) r a = genF mu sigma Q P := by
  have p1 : 0 < p * s := mul_pos hp hs
  have p2 : 0 < (1 - p) * s := mul_pos (sub_pos.2 hp1) hs
  set s₁ := p * s with h1
  set s₂ := (1 - p) * s with h2
  have hsum : s₁ + s₂ = s := by rw [h1, h2]; ring
  set d := √(1 / s₁ + 1 / s₂) with hd
  have hd2 : d ^ 2 = 1 / s₁ + 1 / s₂ := sq_sqrt (by positivity)
  have hd0 : 0 < d := sqrt_pos.2 (by positivity)
  set Q := (1 / s₁ - 1 / s₂) / d with hQ
  have hQd : d * Q = 1 / s₁ - 1 / s₂ := by rw [hQ]; field_simp
  have f1 : d * (d + Q) = 2 / s₁ := by have : d * (d + Q) = d ^ 2 + d * Q := by ring
                                       rw [this, hd2, hQd]; ring
  have f2 : d * (d - Q) = 2 / s₂ := by have : d * (d - Q) = d ^ 2 - d * Q := by ring
                                       rw [this, hd2, hQd]; ring
  have hP : 0 < (d ^ 2 - Q ^ 2) / 2 := by
    have : 0 < d * (d + Q) * (d * (d - Q)) := by rw [f1, f2]; positivity
    have e : d * (d + Q) * (d * (d - Q)) = d ^ 2 * (d ^ 2 - Q ^ 2) := by ring
    rw [e] at this
    have := pos_of_mul_pos_right this (by positivity)
    linarith
  refine ⟨(a / s + log (s₁ / s₂)) * (s / r), d * s / r, Q, (d ^ 2 - Q ^ 2) / 2, by positivity, hP, ?_⟩
  have e0 : √(Q ^ 2 + 2 * ((d ^ 2 - Q ^ 2) / 2)) = d := by
    have : Q ^ 2 + 2 * ((d ^ 2 - Q ^ 2) / 2) = d ^ 2 := by ring
    rw [this, sqrt_sq hd0.le]
  ext y
  simp only [genF, e0, placed, Family.dens, exp_add]
  show _ * (exp (fC _ _) * exp (fpsi _ _)) = _
  rw [exp_fC hp hp1 hs, fpsi_eq hs, f1, f2]
  have g1 : 2 / (2 / s₁) = s₁ := by field_simp
  have g2 : 2 / (2 / s₂) = s₂ := by field_simp
  rw [g1, g2, ← h1, ← h2]
  have e3 : d * ((y - (a / s + log (s₁ / s₂)) * (s / r)) / (d * s / r)) + log (s₁ / s₂) = (r * y - a) / s := by field_simp; ring
  rw [e3]
  have hB := (beta_pos p1 p2).ne'
  field_simp

/-- **Theorem 13** of larger_families.rst, first claim. With `p = s₁ / (s₁ + s₂)` held the log-likelihood of the GeneralizedF, in `u = s z = ρ y - a`, is
`N C(s)` plus a jointly concave function of `(s, ρ, a)`, and `C(s) = -log B(s₁, s₂) - log s` is convex. -/
theorem genF_jointly_concave {p : ℝ} (hp : 0 < p) (hp1 : p < 1) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    (ConcaveOn ℝ Params fun q => logLik rows (placed ((ffamily p hp hp1).dens q.1) q.2.1 q.2.2) - total rows * fC p q.1) ∧ ConvexOn ℝ (Ioi 0) (fC p) :=
  ⟨families_jointly_concave (ffamily p hp hp1) h, families_constant_convex (ffamily p hp hp1) (ffamily_integral hp hp1)⟩

/-! ## The laws with two tails -/

/-- The density of `y = m - X₁ / r₁ + X₂ / r₂` with exponential variables `X₁` and `X₂`. -/
noncomputable def twoTails (r₁ r₂ m y : ℝ) : ℝ := r₁ * r₂ / (r₁ + r₂) * exp (if y ≤ m then r₁ * (y - m) else -(r₂ * (y - m)))

/-- With `r₁ = ρ p` and `r₂ = ρ (1 - p)`. -/
lemma twoTails_placed {p r : ℝ} (hr : 0 < r) (a y : ℝ) : twoTails (r * p) (r * (1 - p)) (a / r) y =
    placed (fun u => p * (1 - p) * exp (p * u - max u 0)) r a y := by
  have h : y ≤ a / r ↔ r * y - a ≤ 0 := by rw [le_div_iff₀ hr]; constructor <;> intro h <;> linarith
  have e : r * p * (r * (1 - p)) / (r * p + r * (1 - p)) = r * (p * (1 - p)) := by
    have : r * p + r * (1 - p) = r := by ring
    rw [this]; field_simp
  rw [twoTails, placed, e, mul_assoc r]
  congr 3
  split_ifs with h1
  · rw [max_eq_right (h.1 h1)]; field_simp; ring
  · rw [max_eq_left (le_of_lt (not_le.1 (mt h.2 h1)))]; field_simp; ring

lemma twoTails_pos {r₁ r₂ : ℝ} (h1 : 0 < r₁) (h2 : 0 < r₂) (m y : ℝ) : 0 < twoTails r₁ r₂ m y := by unfold twoTails; positivity

/-- `s B(s₁, s₂)` tends to `1 / (p (1 - p))`. -/
lemma fC_tendsto {p : ℝ} (hp : 0 < p) (hp1 : p < 1) : Tendsto (fun s => exp (fC p s)) (𝓝[>] 0) (𝓝 (p * (1 - p))) := by
  have hq : 0 < 1 - p := by linarith
  have G : ∀ c : ℝ, Tendsto (fun s : ℝ => Gamma (c * s + 1)) (𝓝[>] 0) (𝓝 1) := fun c => by
    have hG : ContinuousAt Gamma 1 := (differentiableAt_Gamma fun m => by
      have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
      intro h; linarith).continuousAt
    have h4 : Tendsto (fun s : ℝ => c * s + 1) (𝓝[>] 0) (𝓝 1) := by
      have : Continuous fun s : ℝ => c * s + 1 := by fun_prop
      simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    have := hG.tendsto.comp h4
    rwa [Gamma_one] at this
  have lim := ((G 1).const_mul (p * (1 - p))).div ((G p).mul (G (1 - p))) (by norm_num)
  simp only [mul_one, div_one] at lim
  refine lim.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with s hs
  have hs : 0 < s := hs
  have a1 := Gamma_add_one (mul_pos hp hs).ne'
  have a2 := Gamma_add_one (mul_pos hq hs).ne'
  have a3 := Gamma_add_one hs.ne'
  rw [exp_fC hp hp1 hs, ProbabilityTheory.beta]
  have e : p * s + (1 - p) * s = s := by ring
  have b1 := (Gamma_pos_of_pos (mul_pos hp hs)).ne'
  have b2 := (Gamma_pos_of_pos (mul_pos hq hs)).ne'
  have b3 := (Gamma_pos_of_pos hs).ne'
  rw [e]
  simp only [Pi.div_apply, one_mul]
  rw [a1, a2, a3]
  field_simp

/-- At every age the members' densities tend to that of the law with two tails, the corner included. -/
theorem genF_to_twoTails {p : ℝ} (hp : 0 < p) (hp1 : p < 1) (r a y : ℝ) :
    Tendsto (fun s => placed ((ffamily p hp hp1).dens s) r a y) (𝓝[>] 0) (𝓝 (placed (fun u => p * (1 - p) * exp (p * u - max u 0)) r a y)) := by
  refine Tendsto.const_mul r ?_
  set u := r * y - a
  have h1 : Tendsto (fun s : ℝ => s * log (1 + exp (u / s))) (𝓝[>] 0) (𝓝 (max u 0)) := by
    have h2 : Tendsto (fun s : ℝ => max u 0 + s * log 2) (𝓝[>] 0) (𝓝 (max u 0)) := by
      have : Continuous fun s : ℝ => max u 0 + s * log 2 := by fun_prop
      simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h2 ?_ ?_ <;> filter_upwards [self_mem_nhdsWithin] with s hs
    · exact (soft_near hs u).1
    · exact (soft_near hs u).2
  have h3 := (fC_tendsto hp hp1).mul ((continuous_exp.tendsto _).comp (h1.const_sub (p * u)))
  refine h3.congr fun s => ?_
  simp only [Function.comp, Family.dens, exp_add]; rfl

/-- The law with two tails is a law. -/
lemma twoTails_density {r₁ r₂ : ℝ} (h1 : 0 < r₁) (h2 : 0 < r₂) (m : ℝ) : IsDensity (twoTails r₁ r₂ m) := by
  set c := r₁ * r₂ / (r₁ + r₂) with hc
  have e1 : ∀ y ∈ Iic m, twoTails r₁ r₂ m y = c * exp (-(r₁ * m)) * exp (r₁ * y) := fun y hy => by
    rw [twoTails, ite_eq_left (mem_Iic.1 hy), mul_assoc, ← exp_add]; congr 2; ring
  have e2 : ∀ y ∈ Ioi m, twoTails r₁ r₂ m y = c * exp (r₂ * m) * exp (-r₂ * y) := fun y hy => by
    rw [twoTails, ite_eq_right (not_le.2 hy), mul_assoc, ← exp_add]; congr 2; ring
  have i1 : IntegrableOn (twoTails r₁ r₂ m) (Iic m) :=
    IntegrableOn.congr_fun ((integrableOn_exp_mul_Iic h1 m).const_mul (c * exp (-(r₁ * m)))) (fun y hy => (e1 y hy).symm) measurableSet_Iic
  have i2 : IntegrableOn (twoTails r₁ r₂ m) (Ioi m) :=
    IntegrableOn.congr_fun ((integrableOn_exp_mul_Ioi (neg_neg_of_pos h2) m).const_mul (c * exp (r₂ * m))) (fun y hy => (e2 y hy).symm) measurableSet_Ioi
  have hi : Integrable (twoTails r₁ r₂ m) := by
    rw [← integrableOn_univ, ← Iic_union_Ioi (a := m)]; exact i1.union i2
  refine ⟨fun y => (twoTails_pos h1 h2 m y).le, hi, ?_⟩
  rw [← intervalIntegral.integral_Iic_add_Ioi i1 i2, setIntegral_congr_fun measurableSet_Iic e1, setIntegral_congr_fun measurableSet_Ioi e2,
    integral_const_mul, integral_const_mul, integral_exp_mul_Iic h1, integral_exp_mul_Ioi (neg_neg_of_pos h2)]
  have a1 : exp (-(r₁ * m)) * exp (r₁ * m) = 1 := by rw [← exp_add]; simp
  have a2 : exp (r₂ * m) * exp (-r₂ * m) = 1 := by rw [← exp_add]; simp
  have : c * exp (-(r₁ * m)) * (exp (r₁ * m) / r₁) + c * exp (r₂ * m) * (-exp (-r₂ * m) / -r₂) =
      c * (exp (-(r₁ * m)) * exp (r₁ * m) / r₁ + exp (r₂ * m) * exp (-r₂ * m) / r₂) := by rw [neg_div_neg_eq]; ring
  rw [this, a1, a2, hc]
  have : r₁ + r₂ ≠ 0 := by positivity
  field_simp
  ring

variable {rows : List Row}

lemma twoTails_possible (h : ∀ row ∈ rows, row.Legal) {r₁ r₂ : ℝ} (h1 : 0 < r₁) (h2 : 0 < r₂) (m : ℝ) : PossibleD rows (twoTails r₁ r₂ m) := fun row hr =>
  lik_pos (twoTails_pos h1 h2 m) (twoTails_density h1 h2 m).integrable (h row hr)

/-- **Theorem 13**, second claim: as `s` falls to 0 with `p`, the spread and the place held, the log-likelihood tends to that of a law with two tails. -/
theorem genF_logLik_tendsto (h : ∀ row ∈ rows, row.Legal) {p : ℝ} (hp : 0 < p) (hp1 : p < 1) {r : ℝ} (hr : 0 < r) (a : ℝ) :
    Tendsto (fun s => logLik rows (placed ((ffamily p hp hp1).dens s) r a)) (𝓝[>] 0) (𝓝 (logLik rows (twoTails (r * p) (r * (1 - p)) (a / r)))) := by
  have hq : 0 < 1 - p := by linarith
  have r1 := mul_pos hr hp
  have r2 := mul_pos hr hq
  refine tendsto_of_seq_tendsto fun s hs => ?_
  -- all of the sequence above 0
  have hpos := hs.eventually self_mem_nhdsWithin
  set s' : ℕ → ℝ := fun n => if 0 < s n then s n else 1
  have hs' : ∀ n, 0 < s' n := fun n => by simp only [s']; split_ifs with h; exacts [h, one_pos]
  have same : s' =ᶠ[atTop] s := hpos.mono fun n hn => ite_eq_left hn
  have dens : ∀ n, IsDensity (placed ((ffamily p hp hp1).dens (s' n)) r a) := fun n => by
    have i := (fpsi_integral hp hp1 (hs' n)).1.const_mul (exp (fC p (s' n)))
    have i' : Integrable ((ffamily p hp hp1).dens (s' n)) := i.congr (.of_forall fun u => by
      show _ = exp (fC p (s' n) + fpsi p (s' n, u)); rw [exp_add])
    exact ⟨fun y => mul_nonneg hr.le (exp_pos _).le, placed_integrable i' hr a, placed_one (ffamily_integral hp hp1 _ (hs' n)) hr a⟩
  have := logLik_tendsto dens (twoTails_density r1 r2 (a / r)) (fun y => by
    rw [twoTails_placed hr]
    exact (genF_to_twoTails hp hp1 r a y).comp (hs.congr' same.symm)) (twoTails_possible h r1 r2 _)
  exact this.congr' (same.mono fun n hn => by simp only [hn, Function.comp])

/-- So what bounds the members with `p` at every small shape bounds the laws with two tails at `p`: Lemma 3 down to `s = 0` does. -/
theorem twoTails_le (h : ∀ row ∈ rows, row.Legal) {p : ℝ} (hp : 0 < p) (hp1 : p < 1) {B s₀ : ℝ} (hs : 0 < s₀)
    (hB : ∀ s, 0 < s → s < s₀ → ∀ r, 0 < r → ∀ a, logLik rows (placed ((ffamily p hp hp1).dens s) r a) ≤ B) {r₁ r₂ : ℝ} (h1 : 0 < r₁) (h2 : 0 < r₂)
    (hpr : p = r₁ / (r₁ + r₂)) (m : ℝ) : logLik rows (twoTails r₁ r₂ m) ≤ B := by
  have hr : 0 < r₁ + r₂ := by linarith
  have lim := genF_logLik_tendsto h hp hp1 hr ((r₁ + r₂) * m)
  have e1 : (r₁ + r₂) * p = r₁ := by rw [hpr]; field_simp
  have e2 : (r₁ + r₂) * (1 - p) = r₂ := by rw [mul_sub, e1]; ring
  have e3 : (r₁ + r₂) * m / (r₁ + r₂) = m := by field_simp
  rw [e1, e2, e3] at lim
  refine le_of_tendsto lim ?_
  filter_upwards [Ioo_mem_nhdsGT hs] with s hs
  exact hB s hs.1 hs.2 _ hr _

/-! ## How the best law with two tails moves with `p` -/

/-- A density that is everywhere at least `c` times another has a log-likelihood that is lower by `N log (1 / c)` at most. -/
lemma logLik_scaled (h : ∀ row ∈ rows, row.Legal) {f g : ℝ → ℝ} (hf : ∀ y, 0 < f y) (hfi : Integrable f) (hgi : Integrable g) {c : ℝ} (hc : 0 < c)
    (hfg : ∀ y, c * f y ≤ g y) : logLik rows f + total rows * log c ≤ logLik rows g := by
  rw [logLik, logLik, total, ← List.sum_map_mul_right, ← List.sum_map_add]
  refine List.sum_le_sum fun row hr => ?_
  have hl := lik_pos hf hfi (h row hr)
  have ranges : ∀ S : Set ℝ, c * ∫ y in S, f y ≤ ∫ y in S, g y := fun S => by
    rw [← integral_const_mul]
    exact setIntegral_mono (hfi.const_mul c).integrableOn hgi.integrableOn hfg
  have h1 : c * row.known.lik f ≤ row.known.lik g := by
    cases row.known with
    | failedAt y => exact hfg y
    | running y => exact ranges _
    | failedBy y => exact ranges _
    | failedBetween l r => exact ranges _
  have h2 := log_le_log (mul_pos hc hl) h1
  rw [log_mul hc.ne' hl.ne'] at h2
  have := mul_le_mul_of_nonneg_left h2 (h row hr).1.le
  linarith

/-- `T(p)`, the best log-likelihood of the laws with two tails and `r₁ / (r₁ + r₂) = p`. -/
noncomputable def bestTails (rows : List Row) (p : ℝ) : ℝ := sSup {x | ∃ r > 0, ∃ m, x = logLik rows (twoTails (r * p) (r * (1 - p)) m)}

/-- A law with the share `p'` has one with the share `p < p'` that is lower by no more than `N log (p' / p)`: keep the tail to the right, and take a slower
one to the left. -/
lemma share_down (h : ∀ row ∈ rows, row.Legal) {p p' r : ℝ} (hp : 0 < p) (hpp : p ≤ p') (hp1 : p' < 1) (hr : 0 < r) (m : ℝ) :
    ∃ r' > 0, logLik rows (twoTails (r * p') (r * (1 - p')) m) + total rows * log (p / p') ≤ logLik rows (twoTails (r' * p) (r' * (1 - p)) m) := by
  have hp' : 0 < p' := hp.trans_le hpp
  have q' : 0 < 1 - p' := by linarith
  have q : 0 < 1 - p := by linarith
  have hr' : 0 < r * (1 - p') / (1 - p) := by positivity
  refine ⟨_, hr', logLik_scaled h (twoTails_pos (by positivity) (by positivity) m) (twoTails_density (by positivity) (by positivity) m).integrable
    (twoTails_density (by positivity) (by positivity) m).integrable (div_pos hp hp') fun y => ?_⟩
  have e1 : r * (1 - p') / (1 - p) * (1 - p) = r * (1 - p') := by field_simp
  have c1 : r * p' * (r * (1 - p')) / (r * p' + r * (1 - p')) = r * (1 - p') * p' := by
    have : r * p' + r * (1 - p') = r := by ring
    rw [this]; field_simp
  have c2 : r * (1 - p') / (1 - p) * p * (r * (1 - p') / (1 - p) * (1 - p)) / (r * (1 - p') / (1 - p) * p + r * (1 - p') / (1 - p) * (1 - p)) =
      r * (1 - p') * p := by
    have : r * (1 - p') / (1 - p) * p + r * (1 - p') / (1 - p) * (1 - p) = r * (1 - p') / (1 - p) := by ring
    rw [this]; field_simp
  rw [twoTails, twoTails, c1, c2, e1]
  have e2 : p / p' * (r * (1 - p') * p' * exp (if y ≤ m then r * p' * (y - m) else -(r * (1 - p') * (y - m)))) =
      r * (1 - p') * p * exp (if y ≤ m then r * p' * (y - m) else -(r * (1 - p') * (y - m))) := by field_simp
  rw [e2]
  refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (by positivity)
  split_ifs with hy
  · -- the slower tail
    refine mul_le_mul_of_nonpos_right ?_ (by linarith)
    rw [div_mul_eq_mul_div, div_le_iff₀ q]
    nlinarith [mul_nonneg hr.le (sub_nonneg.2 hpp)]
  · exact le_rfl

lemma share_up (h : ∀ row ∈ rows, row.Legal) {p p' r : ℝ} (hp : 0 < p) (hpp : p ≤ p') (hp1 : p' < 1) (hr : 0 < r) (m : ℝ) :
    ∃ r' > 0, logLik rows (twoTails (r * p) (r * (1 - p)) m) + total rows * log ((1 - p') / (1 - p)) ≤
      logLik rows (twoTails (r' * p') (r' * (1 - p')) m) := by
  have hp' : 0 < p' := hp.trans_le hpp
  have q' : 0 < 1 - p' := by linarith
  have q : 0 < 1 - p := by linarith
  have hr' : 0 < r * p / p' := by positivity
  refine ⟨_, hr', logLik_scaled h (twoTails_pos (by positivity) (by positivity) m) (twoTails_density (by positivity) (by positivity) m).integrable
    (twoTails_density (by positivity) (by positivity) m).integrable (div_pos q' q) fun y => ?_⟩
  have e1 : r * p / p' * p' = r * p := by field_simp
  have c1 : r * p * (r * (1 - p)) / (r * p + r * (1 - p)) = r * p * (1 - p) := by
    have : r * p + r * (1 - p) = r := by ring
    rw [this]; field_simp
  have c2 : r * p / p' * p' * (r * p / p' * (1 - p')) / (r * p / p' * p' + r * p / p' * (1 - p')) = r * p * (1 - p') := by
    have : r * p / p' * p' + r * p / p' * (1 - p') = r * p / p' := by ring
    rw [this]; field_simp
  rw [twoTails, twoTails, c1, c2, e1]
  have e2 : (1 - p') / (1 - p) * (r * p * (1 - p) * exp (if y ≤ m then r * p * (y - m) else -(r * (1 - p) * (y - m)))) =
      r * p * (1 - p') * exp (if y ≤ m then r * p * (y - m) else -(r * (1 - p) * (y - m))) := by field_simp
  rw [e2]
  refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (by positivity)
  split_ifs with hy
  · exact le_rfl
  · refine neg_le_neg (mul_le_mul_of_nonneg_right ?_ (by linarith))
    rw [div_mul_eq_mul_div, div_le_iff₀ hp']
    nlinarith [mul_nonneg hr.le (sub_nonneg.2 hpp)]

/-- **Theorem 13**, third claim. For `p ≤ p'`: `T - N log p` does not rise, and `T - N log (1 - p)` does not fall. (`T` is a number at each `p`.) -/
theorem twoTails_best_moves (h : ∀ row ∈ rows, row.Legal)
    (hb : ∀ p, 0 < p → p < 1 → BddAbove {x | ∃ r > 0, ∃ m, x = logLik rows (twoTails (r * p) (r * (1 - p)) m)}) {p p' : ℝ} (hp : 0 < p) (hpp : p ≤ p')
    (hp1 : p' < 1) : bestTails rows p' - total rows * log p' ≤ bestTails rows p - total rows * log p ∧
      bestTails rows p - total rows * log (1 - p) ≤ bestTails rows p' - total rows * log (1 - p') := by
  have hp' : 0 < p' := hp.trans_le hpp
  have q' : 0 < 1 - p' := by linarith
  have q : 0 < 1 - p := by linarith
  constructor
  · have : bestTails rows p' ≤ bestTails rows p - total rows * log (p / p') := by
      refine csSup_le ⟨_, 1, one_pos, 0, rfl⟩ ?_
      rintro _ ⟨r, hr, m, rfl⟩
      obtain ⟨r', hr', hle⟩ := share_down h hp hpp hp1 hr m
      have := le_csSup (hb p hp (by linarith)) ⟨r', hr', m, rfl⟩
      rw [bestTails]; linarith
    rw [log_div hp.ne' hp'.ne'] at this; linarith
  · have : bestTails rows p ≤ bestTails rows p' - total rows * log ((1 - p') / (1 - p)) := by
      refine csSup_le ⟨_, 1, one_pos, 0, rfl⟩ ?_
      rintro _ ⟨r, hr, m, rfl⟩
      obtain ⟨r', hr', hle⟩ := share_up h hp hpp hp1 hr m
      have := le_csSup (hb p' hp' hp1) ⟨r', hr', m, rfl⟩
      rw [bestTails]; linarith
    rw [log_div q'.ne' q.ne'] at this; linarith

end Surpyval.LargerFamiliesF

#print axioms Surpyval.LargerFamiliesF.genF_eq_placed
#print axioms Surpyval.LargerFamiliesF.placed_eq_genF
#print axioms Surpyval.LargerFamiliesF.genF_jointly_concave
#print axioms Surpyval.LargerFamiliesF.genF_logLik_tendsto
#print axioms Surpyval.LargerFamiliesF.twoTails_best_moves
