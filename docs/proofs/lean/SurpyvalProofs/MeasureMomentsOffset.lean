import SurpyvalProofs.MeasureOffsetMomentsEntry

/-!
# Fitting the moments with an offset: one Weibull, or none

Theorem 5 of `docs/proofs/other_measures.rst` for the Weibull, the Exponential and the Rayleigh (`how="MOM"` with an offset). The data are failures at known ages alone, without windows: `CountedAges`,
ages `x i` with the counts `n i`, and their mean, variance and skewness `D.mean`, `D.var` and `D.skew`, as the package works them out.

The laws are `offsetLaw γ α β` (`MeasureOffsetMomentsLaw.lean`: that with the density of a Weibull at `x - γ`), and `exponentialAt γ lam` and `rayleighAt γ σ`, by their densities. Their mean, variance
and skewness are integrals over the law (`meanOf`, `varOf`, `skewOf`), and `HasNumbers μ m v g` says that they are `m`, `v` and `g`.

* `weibull_three_moments`: for any mean, any variance above 0 and any skewness `g` there is exactly one Weibull with an offset that has them if `g > g_0`, and none otherwise. `g_0` is `logSkew`, the
  skewness of the log of a unit Exponential, and that log is a Gumbel of smallest values (`log_is_gumbel`). Its number is in `MeasureMomentsOffsetGumbel.lean`.
* `one_shape_of_skew`: the skewness `g` alone gives the shape; `startAt m v β` is the offset then, a formula of the mean, the variance and the shape.
* `weibull_of_ages` and `weibull_before_first`: the same for the ages of a sample, and that a member that starts before the first failure has their moments just if there is a solution and its offset is
  below the first age. `same_by_powers`: the three equations are those of the sums of the ages, their squares and their cubes.
* `exponential_two_moments`, `rayleigh_two_moments`, `exponential_before_first`, `rayleigh_before_first`: the mean and the variance have exactly one solution with an offset.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureMomentsOffset

open MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsCurves MeasureOffsetMomentsLimits MeasureOffsetMomentsRange MeasureOffsetMomentsEntry

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The law and its numbers -/

/-- The law has the mean `m`, the variance `v` and the skewness `g`. -/
def HasNumbers (μ : Measure ℝ) (m v g : ℝ) : Prop := meanOf μ = m ∧ varOf μ = v ∧ skewOf μ = g

/-- The skewness of the log of a unit Exponential: `g_0` of the page. -/
noncomputable def logSkew : ℝ := skewOf (expo.map log)

/-- The offset of the page: `m - √v / √(variance over squared mean of the unit Weibull with the shape β)`. -/
noncomputable def startAt (m v β : ℝ) : ℝ := m - √v / √(varOf (offsetLaw 0 1 β) / meanOf (offsetLaw 0 1 β) ^ 2)

section Law

variable {γ α β m v g : ℝ}

/-- Without a window the law given the window is the law. -/
lemma law_of_all (hα : 0 < α) (hβ : 0 < β) : lawGiven γ α β ⊥ ⊤ = offsetLaw γ α β := by
  have s : Sees γ ⊥ ⊤ := ⟨WithTop.coe_lt_top γ, 0, WithBot.bot_lt_coe 0, le_top⟩
  have e : span ⊥ ⊤ = univ := eq_univ_of_forall fun x => ⟨WithBot.bot_lt_coe x, le_top⟩
  have t : ∫ x in span ⊥ ⊤, offsetDens γ α β x = 1 := by
    rw [chance_of_window hα hβ s]; change exp (-0) * 1 = 1; simp
  have o : offsetLaw γ α β univ = 1 := by
    rw [← e, law_of_set hα hβ (span_meas ⊥ ⊤) (dens_integrable hα hβ s), t, ENNReal.ofReal_one]
  have : IsProbabilityMeasure (offsetLaw γ α β) := ⟨o⟩
  rw [lawGiven, e, cond_univ]

/-- **The law by an Exponential**: `γ + α S ^ (1 / β)`. -/
theorem law_by_power (hα : 0 < α) (hβ : 0 < β) : offsetLaw γ α β = expo.map fun s => γ + α * power (1 / β) s := by
  rw [← law_of_all hα hβ, after_law hα hβ bot_le ⟨0, WithBot.bot_lt_coe 0, le_top⟩]

lemma law_total (hα : 0 < α) (hβ : 0 < β) : IsProbabilityMeasure (offsetLaw γ α β) := by
  rw [law_by_power hα hβ]
  exact map_probability (((power_curve (one_div_pos.mpr hβ)).meas.const_mul α).const_add γ)

/-- The third moment is finite, and with it the first two. -/
lemma cube_finite (hα : 0 < α) (hβ : 0 < β) : Integrable (fun x : ℝ => x ^ 3) (offsetLaw γ α β) := by
  rw [← law_of_all hα hβ]; exact moment_finite hα hβ ⟨WithTop.coe_lt_top γ, 0, WithBot.bot_lt_coe 0, le_top⟩ 3

/-- The mean is `γ + α M_1`, the variance `α ^ 2 (M_2 - M_1 ^ 2)`, and the skewness that of `S ^ (1 / β)`. -/
lemma numbers_eq (hα : 0 < α) (hβ : 0 < β) : meanOf (offsetLaw γ α β) = γ + α * mom (power (1 / β)) 1 ∧
    varOf (offsetLaw γ α β) = α ^ 2 * (mom (power (1 / β)) 2 - mom (power (1 / β)) 1 ^ 2) ∧ skewOf (offsetLaw γ α β) = K (1 / β) := by
  rw [law_by_power hα hβ]
  exact line_numbers (power_curve (one_div_pos.mpr hβ)) (power_pow (one_div_pos.mpr hβ) 3) γ hα

lemma deviation_pos (hβ : 0 < β) : 0 < √(mom (power (1 / β)) 2 - mom (power (1 / β)) 1 ^ 2) :=
  sqrt_pos.mpr (rising_var (power_curve (one_div_pos.mpr hβ)).rising (power_pow (one_div_pos.mpr hβ) 2))

/-- Every Weibull has a variance above 0. -/
lemma spread_out (hα : 0 < α) (hβ : 0 < β) : 0 < varOf (offsetLaw γ α β) := by
  rw [(numbers_eq hα hβ).2.1]; exact mul_pos (by positivity) (sqrt_pos.mp (deviation_pos hβ))

/-- The formula for the offset, by `W`. -/
lemma startAt_eq (hβ : 0 < β) : startAt m v β = m - √v / W (1 / β) := by
  obtain ⟨e1, e2, -⟩ := numbers_eq (γ := 0) one_pos hβ
  have M := (power_curve (one_div_pos.mpr hβ)).mean_pos (power_pow (one_div_pos.mpr hβ) 2)
  rw [startAt, e1, e2, zero_add, one_mul, one_pow, one_mul, sqrt_div' _ (sq_nonneg _), sqrt_sq M.le]; rfl

/-- **The mean and the variance**, for a shape that is held: one scale and one offset. -/
theorem two_numbers_iff (hv : 0 < v) (hα : 0 < α) (hβ : 0 < β) : (meanOf (offsetLaw γ α β) = m ∧ varOf (offsetLaw γ α β) = v) ↔
    α * √(mom (power (1 / β)) 2 - mom (power (1 / β)) 1 ^ 2) = √v ∧ γ = m - √v / W (1 / β) := by
  obtain ⟨e1, e2, -⟩ := numbers_eq (γ := γ) hα hβ
  have M := (power_curve (one_div_pos.mpr hβ)).mean_pos (power_pow (one_div_pos.mpr hβ) 2)
  have S := deviation_pos hβ
  have V := sqrt_pos.mp S
  rw [e1, e2, W, spread]
  generalize power (1 / β) = R at M V S ⊢
  have k : α ^ 2 * (mom R 2 - mom R 1 ^ 2) = v ↔ α * √(mom R 2 - mom R 1 ^ 2) = √v := by
    constructor
    · intro h; rw [← h, sqrt_mul (by positivity), sqrt_sq hα.le]
    · intro h
      have := congrArg (fun x => x ^ 2) h
      simpa only [mul_pow, sq_sqrt V.le, sq_sqrt hv.le] using this
  rw [k]
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨h2, ?_⟩
    rw [← h2, ← h1]; field_simp; ring
  · rintro ⟨h2, h1⟩
    refine ⟨?_, h2⟩
    rw [h1, ← h2]; field_simp; ring

/-- **The three numbers**: the skewness gives the shape, the variance then the scale and the mean the offset. -/
theorem three_numbers_iff (hv : 0 < v) (hα : 0 < α) (hβ : 0 < β) : HasNumbers (offsetLaw γ α β) m v g ↔
    skewOf (offsetLaw 0 1 β) = g ∧ α * √(mom (power (1 / β)) 2 - mom (power (1 / β)) 1 ^ 2) = √v ∧ γ = startAt m v β := by
  rw [HasNumbers, ← and_assoc, two_numbers_iff hv hα hβ, startAt_eq hβ, (numbers_eq hα hβ).2.2, (numbers_eq one_pos hβ).2.2]
  tauto

/-! ## The shape by the skewness -/

/-- **`log S` is a Gumbel of smallest values**: its distribution function is `1 - exp (-exp x)`. -/
theorem log_is_gumbel (x : ℝ) : cdf (expo.map log) x = 1 - exp (-exp x) := by
  have := map_probability measurable_log
  rw [cdf_eq_real, map_measureReal_apply measurable_log measurableSet_Iic, ← expo_upto (exp_pos x).le]
  refine measureReal_congr ?_
  filter_upwards [expo_after] with s hs
  exact log_le_iff_le_exp hs

lemma log_cube : Integrable (fun s => log s ^ 3) expo := by
  refine (log_bound_pow le_rfl).mono' (measurable_log.pow_const 3).aestronglyMeasurable ?_
  filter_upwards [expo_after] with s hs
  rw [norm_pow, Real.norm_eq_abs]
  exact pow_le_pow_left₀ (abs_nonneg _) ((le_mul_of_one_le_right (abs_nonneg _) (by linarith)).trans (log_growth hs)) 3

lemma logSkew_eq : logSkew = skewP log := skew_of_map measurable_log log_cube

/-- **The skewness strictly falls as the shape rises**, and is above `g_0`. -/
theorem skew_by_shape : (∀ β β' : ℝ, 0 < β → β < β' → skewOf (offsetLaw 0 1 β') < skewOf (offsetLaw 0 1 β)) ∧ ∀ β : ℝ, 0 < β → logSkew < skewOf (offsetLaw 0 1 β) := by
  refine ⟨fun β β' h h' => ?_, fun β h => ?_⟩
  · rw [(numbers_eq one_pos h).2.2, (numbers_eq one_pos (h.trans h')).2.2]
    exact K_mono (one_div_pos.mpr (h.trans h')) (one_div_pos.mpr h) (one_div_lt_one_div_of_lt h h')
  · rw [(numbers_eq one_pos h).2.2, logSkew_eq]; exact gumbel_end.2 _ (one_div_pos.mpr h)

/-- **The skewness goes to `g_0` as the shape rises without limit, and has no upper limit as it falls to 0.** -/
theorem skew_ends : Tendsto (fun β => skewOf (offsetLaw 0 1 β)) atTop (𝓝 logSkew) ∧ Tendsto (fun β => skewOf (offsetLaw 0 1 β)) (𝓝[>] 0) atTop := by
  constructor
  · have t : Tendsto (fun β : ℝ => 1 / β) atTop (𝓝[>] 0) := by simpa using tendsto_inv_atTop_nhdsGT_zero (𝕜 := ℝ)
    rw [logSkew_eq]
    refine (gumbel_end.1.comp t).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with β hβ using (numbers_eq one_pos hβ).2.2.symm
  · refine tendsto_atTop.mpr fun c => ?_
    obtain ⟨t, h1, h2⟩ := K_reaches one_pos (le_max_left (K 1) c)
    have t0 : 0 < t := by linarith
    filter_upwards [Ioo_mem_nhdsGT (one_div_pos.mpr t0)] with β hβ
    rw [(numbers_eq one_pos hβ.1).2.2]
    have := K_mono t0 (one_div_pos.mpr hβ.1) ((lt_one_div t0 hβ.1).mpr hβ.2)
    exact (le_max_right (K 1) c).trans (h2 ▸ this.le)

/-- **Each skewness above `g_0` is that of one shape**, and no other is. -/
theorem one_shape_of_skew : ((∃ β, 0 < β ∧ skewOf (offsetLaw 0 1 β) = g) ↔ logSkew < g) ∧ (logSkew < g → ∃! β, 0 < β ∧ skewOf (offsetLaw 0 1 β) = g) := by
  have ex : logSkew < g → ∃ β, 0 < β ∧ skewOf (offsetLaw 0 1 β) = g := fun h => by
    rw [logSkew_eq] at h
    obtain ⟨t, t1, t0⟩ := ((gumbel_end.1.eventually (gt_mem_nhds h)).and self_mem_nhdsWithin).exists
    have t0 : 0 < t := t0
    obtain ⟨t', h1, h2⟩ := K_reaches t0 (show K t ≤ g from t1.le)
    have t0' := t0.trans_le h1
    exact ⟨1 / t', one_div_pos.mpr t0', by rw [(numbers_eq one_pos (one_div_pos.mpr t0')).2.2, one_div_one_div, h2]⟩
  refine ⟨⟨fun ⟨β, h, e⟩ => e ▸ skew_by_shape.2 β h, ex⟩, fun h => ?_⟩
  obtain ⟨β, h1, h2⟩ := ex h
  refine ⟨β, ⟨h1, h2⟩, fun β' ⟨h1', h2'⟩ => ?_⟩
  rcases lt_trichotomy β' β with q | q | q
  · exact absurd (h2.trans h2'.symm) (skew_by_shape.1 _ _ h1' q).ne
  · exact q
  · exact absurd (h2'.trans h2.symm) (skew_by_shape.1 _ _ h1 q).ne

/-- **Theorem 5 for the Weibull**, for any mean, any variance above 0 and any skewness: there is a Weibull with an offset that has the three just if the skewness is above `g_0`, and then exactly one. Its
shape is the one with this skewness, and its offset `startAt m v β`. -/
theorem weibull_three_moments (hv : 0 < v) : ((∃ γ α β, 0 < α ∧ 0 < β ∧ HasNumbers (offsetLaw γ α β) m v g) ↔ logSkew < g) ∧
    (logSkew < g → ∃! p : ℝ × ℝ × ℝ, 0 < p.2.1 ∧ 0 < p.2.2 ∧ HasNumbers (offsetLaw p.1 p.2.1 p.2.2) m v g) ∧
    ∀ γ α β, 0 < α → 0 < β → HasNumbers (offsetLaw γ α β) m v g → skewOf (offsetLaw 0 1 β) = g ∧ γ = startAt m v β := by
  have s0 := sqrt_pos.mpr hv
  have ex : ∀ β, 0 < β → skewOf (offsetLaw 0 1 β) = g → ∃ α, 0 < α ∧ HasNumbers (offsetLaw (startAt m v β) α β) m v g := fun β hβ e => by
    have S := deviation_pos hβ
    exact ⟨√v / _, div_pos s0 S, (three_numbers_iff hv (div_pos s0 S) hβ).mpr ⟨e, div_mul_cancel₀ _ S.ne', rfl⟩⟩
  refine ⟨⟨fun ⟨γ, α, β, hα, hβ, h⟩ => ?_, fun h => ?_⟩, fun h => ?_, fun γ α β hα hβ h => ?_⟩
  · exact one_shape_of_skew.1.mp ⟨β, hβ, ((three_numbers_iff hv hα hβ).mp h).1⟩
  · obtain ⟨β, hβ, e⟩ := one_shape_of_skew.1.mpr h
    obtain ⟨α, hα, q⟩ := ex β hβ e
    exact ⟨_, α, β, hα, hβ, q⟩
  · obtain ⟨β, ⟨hβ, e⟩, only⟩ := one_shape_of_skew.2 h
    obtain ⟨α, hα, q⟩ := ex β hβ e
    refine ⟨(startAt m v β, α, β), ⟨hα, hβ, q⟩, ?_⟩
    rintro ⟨γ', α', β'⟩ ⟨hα', hβ', q'⟩
    obtain ⟨k1, k2, k3⟩ := (three_numbers_iff hv hα' hβ').mp q'
    obtain ⟨-, j2, -⟩ := (three_numbers_iff hv hα hβ).mp q
    obtain rfl := only β' ⟨hβ', k1⟩
    have := mul_right_cancel₀ (deviation_pos hβ).ne' (k2.trans j2.symm)
    simp only at k3 this
    rw [k3, this]
  · obtain ⟨k1, -, k3⟩ := (three_numbers_iff hv hα hβ).mp h
    exact ⟨k1, k3⟩

end Law

/-! ## The Exponential and the Rayleigh -/

/-- The Exponential with an offset, by its density `lam exp (-lam (x - γ))` after `γ`. -/
noncomputable def exponentialAt (γ lam : ℝ) : Measure ℝ := volume.withDensity fun x => ENNReal.ofReal (if x ≤ γ then 0 else lam * exp (-(lam * (x - γ))))

/-- The Rayleigh with an offset, by its density `(x - γ) / σ ^ 2 * exp (-(x - γ) ^ 2 / (2 σ ^ 2))` after `γ`. -/
noncomputable def rayleighAt (γ σ : ℝ) : Measure ℝ := volume.withDensity fun x => ENNReal.ofReal (if x ≤ γ then 0 else (x - γ) / σ ^ 2 * exp (-((x - γ) ^ 2 / (2 * σ ^ 2))))

section OneNumber

variable {γ m v : ℝ}

/-- It is a Weibull with the shape 1. -/
lemma exponential_is (lam : ℝ) : exponentialAt γ lam = offsetLaw γ (1 / lam) 1 := by
  refine congrArg volume.withDensity (funext fun x => ?_)
  rw [offsetDens]
  split_ifs with q
  · rfl
  · rw [dens, sub_self, rpow_zero, rpow_one, mul_one, one_div_one_div, div_div_eq_mul_div, div_one, mul_comm lam (x - γ)]

/-- It is a Weibull with the shape 2. -/
lemma rayleigh_is (σ : ℝ) : rayleighAt γ σ = offsetLaw γ (√2 * σ) 2 := by
  refine congrArg volume.withDensity (funext fun x => ?_)
  rw [offsetDens]
  split_ifs with q
  · rfl
  · have r : √2 ^ 2 = 2 := sq_sqrt (by norm_num)
    have r0 : 0 < √2 := by positivity
    have e1 : (x - γ) ^ 2 / (2 * σ ^ 2) = ((x - γ) / (√2 * σ)) ^ (2 : ℝ) := by rw [rpow_two, div_pow, mul_pow, r]
    have e2 : (x - γ) / σ ^ 2 = 2 / (√2 * σ) * ((x - γ) / (√2 * σ)) ^ ((2 : ℝ) - 1) := by
      rw [show (2 : ℝ) - 1 = 1 by norm_num, rpow_one, div_mul_div_comm, show √2 * σ * (√2 * σ) = √2 ^ 2 * σ ^ 2 by ring, r, mul_div_mul_left _ _ two_ne_zero]
    rw [dens, e1, e2]

lemma half_power : mom (power (1 / 2)) 1 = √π / 2 ∧ mom (power (1 / 2)) 2 = 1 := by
  have h : (0 : ℝ) < 1 / 2 := by norm_num
  constructor
  · rw [power_gamma h, show (1 : ℝ) + ((1 : ℕ) : ℝ) * (1 / 2) = 1 / 2 + 1 by norm_num, Gamma_add_one (by norm_num), Gamma_one_half_eq]; ring
  · rw [power_gamma h, show (1 : ℝ) + ((2 : ℕ) : ℝ) * (1 / 2) = 2 by norm_num, Gamma_two]

lemma W_half : W (1 / 2) = √((4 - π) / π) := by
  obtain ⟨e1, e2⟩ := half_power
  have p := pi_pos
  rw [W, spread, e1, e2, div_pow, sq_sqrt p.le, show (1 : ℝ) - π / 2 ^ 2 = (4 - π) / 4 by ring, sqrt_div' _ p.le, sqrt_div' _ (by norm_num),
    show √(4 : ℝ) = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, sqrt_sq (by norm_num)]]
  have := (sqrt_pos.mpr p).ne'
  field_simp

/-- **Theorem 5 for the Exponential**: for any mean and any variance above 0 the offset is `m - √v` and the rate `1 / √v`, so there is exactly one. -/
theorem exponential_two_moments (hv : 0 < v) : (∀ γ lam, 0 < lam → (meanOf (exponentialAt γ lam) = m ∧ varOf (exponentialAt γ lam) = v ↔ γ = m - √v ∧ lam = 1 / √v)) ∧
    ∃! p : ℝ × ℝ, 0 < p.2 ∧ meanOf (exponentialAt p.1 p.2) = m ∧ varOf (exponentialAt p.1 p.2) = v := by
  have s0 := sqrt_pos.mpr hv
  have all : ∀ γ lam, 0 < lam → (meanOf (exponentialAt γ lam) = m ∧ varOf (exponentialAt γ lam) = v ↔ γ = m - √v ∧ lam = 1 / √v) := fun γ lam h => by
    have d : √(mom (power 1) 2 - mom (power 1) 1 ^ 2) = 1 := by
      have a := power_gamma one_pos 1
      have b := power_gamma one_pos 2
      norm_num at a b
      rw [a, b]; norm_num
    rw [exponential_is lam, two_numbers_iff hv (one_div_pos.mpr h) one_pos, one_div_one, d, W_one, div_one, mul_one, and_comm]
    refine and_congr_right fun _ => ?_
    constructor <;> intro q
    · rw [← q, one_div_one_div]
    · rw [q, one_div_one_div]
  refine ⟨all, (m - √v, 1 / √v), ⟨one_div_pos.mpr s0, (all _ _ (one_div_pos.mpr s0)).mpr ⟨rfl, rfl⟩⟩, ?_⟩
  rintro ⟨γ, lam⟩ ⟨h, q⟩
  obtain ⟨a, b⟩ := (all γ lam h).mp q
  exact Prod.ext a b

/-- **Theorem 5 for the Rayleigh**: for any mean and any variance above 0 the offset is `m - √(v π / (4 - π))` and the scale `√(2 v / (4 - π))`, so there is exactly one. -/
theorem rayleigh_two_moments (hv : 0 < v) : (∀ γ σ, 0 < σ → (meanOf (rayleighAt γ σ) = m ∧ varOf (rayleighAt γ σ) = v ↔ γ = m - √(v * π / (4 - π)) ∧ σ = √(2 * v / (4 - π)))) ∧
    ∃! p : ℝ × ℝ, 0 < p.2 ∧ meanOf (rayleighAt p.1 p.2) = m ∧ varOf (rayleighAt p.1 p.2) = v := by
  have p0 := pi_pos
  have p4 : 0 < 4 - π := by linarith [pi_lt_four]
  have s0 : 0 < √(2 * v / (4 - π)) := sqrt_pos.mpr (by positivity)
  have all : ∀ γ σ, 0 < σ → (meanOf (rayleighAt γ σ) = m ∧ varOf (rayleighAt γ σ) = v ↔ γ = m - √(v * π / (4 - π)) ∧ σ = √(2 * v / (4 - π))) := fun γ σ h => by
    have r0 : 0 < √2 * σ := by positivity
    have e : √v / √((4 - π) / π) = √(v * π / (4 - π)) := by rw [← sqrt_div' _ (by positivity), div_div_eq_mul_div]
    have d : √2 * σ * √(mom (power (1 / 2)) 2 - mom (power (1 / 2)) 1 ^ 2) = √((4 - π) / 2) * σ := by
      rw [half_power.1, half_power.2, div_pow, sq_sqrt p0.le, mul_right_comm, ← sqrt_mul (by norm_num)]; congr 2; ring
    have q0 : 0 < √((4 - π) / 2) := sqrt_pos.mpr (by positivity)
    rw [rayleigh_is σ, two_numbers_iff hv r0 two_pos, W_half, e, d, and_comm]
    refine and_congr_right fun _ => ?_
    have z : √(2 * v / (4 - π)) = √v / √((4 - π) / 2) := by rw [← sqrt_div' _ (by positivity)]; congr 1; field_simp
    rw [z, eq_div_iff q0.ne', mul_comm]
  refine ⟨all, (m - √(v * π / (4 - π)), √(2 * v / (4 - π))), ⟨s0, (all _ _ s0).mpr ⟨rfl, rfl⟩⟩, ?_⟩
  rintro ⟨γ, σ⟩ ⟨h, q⟩
  obtain ⟨a, b⟩ := (all γ σ h).mp q
  exact Prod.ext a b

end OneNumber

/-! ## The ages of a sample -/

/-- Failures at the ages `x i`, `n i` of them, without windows. An age can be any number. -/
structure CountedAges (ι : Type*) where
  x : ι → ℝ
  n : ι → ℝ
  count : ∀ i, 0 < n i

section Sample

variable {ι : Type*} [Fintype ι]

/-- The mean of the ages. -/
noncomputable def CountedAges.mean (D : CountedAges ι) : ℝ := (∑ i, D.n i * D.x i) / ∑ i, D.n i

/-- Their variance: the mean of the squares of the distances to the mean. -/
noncomputable def CountedAges.var (D : CountedAges ι) : ℝ := (∑ i, D.n i * (D.x i - D.mean) ^ 2) / ∑ i, D.n i

/-- Their skewness: the mean of the cubes of the distances to the mean, over the cube of the standard deviation. -/
noncomputable def CountedAges.skew (D : CountedAges ι) : ℝ := ((∑ i, D.n i * (D.x i - D.mean) ^ 3) / ∑ i, D.n i) / √D.var ^ 3

/-- The ages are not all the same. -/
def CountedAges.NotOne (D : CountedAges ι) : Prop := ∃ i j, D.x i ≠ D.x j

/-- The first failure. -/
noncomputable def CountedAges.first [Nonempty ι] (D : CountedAges ι) : ℝ := Finset.univ.inf' Finset.univ_nonempty D.x

/-- The mean, the variance and the skewness of the law are those of the ages. -/
def CountedAges.SameThree (D : CountedAges ι) (μ : Measure ℝ) : Prop := HasNumbers μ D.mean D.var D.skew

variable (D : CountedAges ι)

lemma below_first [Nonempty ι] (c : ℝ) : c < D.first ↔ ∀ i, c < D.x i := by simp [CountedAges.first, Finset.lt_inf'_iff]

lemma ages_number [Nonempty ι] : 0 < ∑ i, D.n i := Finset.sum_pos (fun i _ => D.count i) Finset.univ_nonempty

/-- The variance is above 0 just if the ages are not all the same. -/
lemma ages_var_pos : 0 < D.var ↔ D.NotOne := by
  constructor
  · intro h
    by_contra q
    have q : ∀ i j, D.x i = D.x j := by simpa [CountedAges.NotOne] using q
    rcases isEmpty_or_nonempty ι with e | ⟨⟨k⟩⟩
    · simp [CountedAges.var] at h
    · have : Nonempty ι := ⟨k⟩
      have m : D.mean = D.x k := by
        rw [CountedAges.mean, div_eq_iff (ages_number D).ne', Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by rw [q i k]; ring
      have : D.var = 0 := by
        rw [CountedAges.var, m, Finset.sum_eq_zero (fun i _ => by rw [q i k]; ring), zero_div]
      exact h.ne' this
  · rintro ⟨i, j, h⟩
    have : Nonempty ι := ⟨i⟩
    refine div_pos ?_ (ages_number D)
    obtain ⟨k, hk⟩ : ∃ k, D.x k ≠ D.mean := by
      by_contra q
      push Not at q
      exact h ((q i).trans (q j).symm)
    exact Finset.sum_pos' (fun i _ => mul_nonneg (D.count i).le (sq_nonneg _)) ⟨k, Finset.mem_univ k, mul_pos (D.count k) (by have := sub_ne_zero.mpr hk; positivity)⟩

/-- **The equations are those of the sums of the ages, their squares and their cubes**: a law with a finite third moment has the mean, the variance and the skewness of the ages just if the means of `x`,
`x ^ 2` and `x ^ 3` are the same. -/
theorem same_by_powers (h : D.NotOne) {μ : Measure ℝ} [IsProbabilityMeasure μ] (i3 : Integrable (fun x : ℝ => x ^ 3) μ) :
    D.SameThree μ ↔ ∀ k : ℕ, 1 ≤ k → k ≤ 3 → ∫ x, x ^ k ∂μ = (∑ i, D.n i * D.x i ^ k) / ∑ i, D.n i := by
  have hv := (ages_var_pos D).mpr h
  have : Nonempty ι := ⟨h.choose⟩
  have N := (ages_number D).ne'
  set T : ℕ → ℝ := fun k => ∑ i, D.n i * D.x i ^ k with hT
  have e1 : D.mean = T 1 / ∑ i, D.n i := by simp [CountedAges.mean, hT]
  have s2 : ∑ i, D.n i * (D.x i - D.mean) ^ 2 = T 2 - 2 * D.mean * T 1 + D.mean ^ 2 * ∑ i, D.n i := by
    simp only [hT, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have s3 : ∑ i, D.n i * (D.x i - D.mean) ^ 3 = T 3 - 3 * D.mean * T 2 + 3 * D.mean ^ 2 * T 1 - D.mean ^ 3 * ∑ i, D.n i := by
    simp only [hT, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have t1 : T 1 = D.mean * ∑ i, D.n i := by rw [e1]; field_simp
  have e2 : D.var = T 2 / (∑ i, D.n i) - D.mean ^ 2 := by rw [CountedAges.var, s2, t1]; field_simp; ring
  have e3 : D.skew = skewBy D.mean (T 2 / ∑ i, D.n i) (T 3 / ∑ i, D.n i) := by
    rw [CountedAges.skew, skewBy, ← e2, s3, t1]; congr 1; field_simp; ring
  have k := three_iff i3 (M₁ := D.mean) (M₂ := T 2 / ∑ i, D.n i) (M₃ := T 3 / ∑ i, D.n i) (e2 ▸ hv)
  rw [CountedAges.SameThree, HasNumbers, e3, show (varOf μ = D.var) = (varOf μ = T 2 / (∑ i, D.n i) - D.mean ^ 2) by rw [← e2], k, e1]
  constructor
  · rintro ⟨h1, h2, h3⟩ k k1 k3
    interval_cases k
    exacts [h1, h2, h3]
  · intro q; exact ⟨q 1 le_rfl (by norm_num), q 2 (by norm_num) (by norm_num), q 3 (by norm_num) le_rfl⟩

/-- **Theorem 5 for the Weibull and the ages of a sample.** If they are not all the same there is exactly one Weibull with an offset with their mean, variance and skewness if the skewness is above `g_0`, and
none otherwise. -/
theorem weibull_of_ages (h : D.NotOne) : (logSkew < D.skew → ∃! p : ℝ × ℝ × ℝ, 0 < p.2.1 ∧ 0 < p.2.2 ∧ D.SameThree (offsetLaw p.1 p.2.1 p.2.2)) ∧
    (D.skew ≤ logSkew → ¬∃ γ α β, 0 < α ∧ 0 < β ∧ D.SameThree (offsetLaw γ α β)) := by
  obtain ⟨a, b, -⟩ := weibull_three_moments (m := D.mean) (g := D.skew) ((ages_var_pos D).mpr h)
  exact ⟨b, fun q k => absurd (a.mp k) (not_lt.mpr q)⟩

/-- If they are all the same none has their moments, with any offset. -/
theorem none_of_one_age (h : ¬D.NotOne) {γ α β : ℝ} (hα : 0 < α) (hβ : 0 < β) : ¬D.SameThree (offsetLaw γ α β) := fun q =>
  h ((ages_var_pos D).mp (q.2.1 ▸ spread_out hα hβ))

/-- **The second paragraph of Theorem 5**: a Weibull that starts before the first failure has the moments of the ages just if there is a solution and its offset, a formula of `m`, `v` and the shape that
`g` gives, is below the first age. And it is then the only one. -/
theorem weibull_before_first [Nonempty ι] (h : D.NotOne) :
    ((∃ γ α β, 0 < α ∧ 0 < β ∧ γ < D.first ∧ D.SameThree (offsetLaw γ α β)) ↔ ∃ β, 0 < β ∧ skewOf (offsetLaw 0 1 β) = D.skew ∧ startAt D.mean D.var β < D.first) ∧
      ((∃ γ α β, 0 < α ∧ 0 < β ∧ γ < D.first ∧ D.SameThree (offsetLaw γ α β)) → ∃! p : ℝ × ℝ × ℝ, 0 < p.2.1 ∧ 0 < p.2.2 ∧ D.SameThree (offsetLaw p.1 p.2.1 p.2.2)) := by
  have hv := (ages_var_pos D).mpr h
  obtain ⟨a, b, c⟩ := weibull_three_moments (m := D.mean) (g := D.skew) hv
  refine ⟨⟨fun ⟨γ, α, β, hα, hβ, l, q⟩ => ?_, fun ⟨β, hβ, e, l⟩ => ?_⟩, fun ⟨γ, α, β, hα, hβ, _, q⟩ => b (a.mp ⟨γ, α, β, hα, hβ, q⟩)⟩
  · obtain ⟨k1, k2⟩ := c γ α β hα hβ q
    exact ⟨β, hβ, k1, k2 ▸ l⟩
  · obtain ⟨γ, α, β', hα, hβ', q⟩ := a.mpr (one_shape_of_skew.1.mp ⟨β, hβ, e⟩)
    obtain ⟨k1, k2⟩ := c γ α β' hα hβ' q
    have : β' = β := (one_shape_of_skew.2 (one_shape_of_skew.1.mp ⟨β, hβ, e⟩)).unique ⟨hβ', k1⟩ ⟨hβ, e⟩
    subst this
    exact ⟨γ, α, β', hα, hβ', k2 ▸ l, q⟩

/-- **The Exponential and the ages**: exactly one has their mean and variance, and it starts before the first failure just if `m - √v` is below the first age. -/
theorem exponential_before_first [Nonempty ι] (h : D.NotOne) :
    (∃! p : ℝ × ℝ, 0 < p.2 ∧ meanOf (exponentialAt p.1 p.2) = D.mean ∧ varOf (exponentialAt p.1 p.2) = D.var) ∧
      ((∃ γ lam, 0 < lam ∧ γ < D.first ∧ meanOf (exponentialAt γ lam) = D.mean ∧ varOf (exponentialAt γ lam) = D.var) ↔ D.mean - √D.var < D.first) := by
  have hv := (ages_var_pos D).mpr h
  obtain ⟨a, b⟩ := exponential_two_moments (m := D.mean) hv
  refine ⟨b, fun ⟨γ, lam, h0, l, q⟩ => ?_, fun l => ?_⟩
  · exact ((a γ lam h0).mp q).1 ▸ l
  · have s0 := one_div_pos.mpr (sqrt_pos.mpr hv)
    exact ⟨_, _, s0, l, (a _ _ s0).mpr ⟨rfl, rfl⟩⟩

/-- **The Rayleigh and the ages**, with `m - √(v π / (4 - π))`. -/
theorem rayleigh_before_first [Nonempty ι] (h : D.NotOne) :
    (∃! p : ℝ × ℝ, 0 < p.2 ∧ meanOf (rayleighAt p.1 p.2) = D.mean ∧ varOf (rayleighAt p.1 p.2) = D.var) ∧
      ((∃ γ σ, 0 < σ ∧ γ < D.first ∧ meanOf (rayleighAt γ σ) = D.mean ∧ varOf (rayleighAt γ σ) = D.var) ↔ D.mean - √(D.var * π / (4 - π)) < D.first) := by
  have hv := (ages_var_pos D).mpr h
  obtain ⟨a, b⟩ := rayleigh_two_moments (m := D.mean) hv
  refine ⟨b, fun ⟨γ, σ, h0, l, q⟩ => ?_, fun l => ?_⟩
  · exact ((a γ σ h0).mp q).1 ▸ l
  · have p4 : 0 < 4 - π := by linarith [pi_lt_four]
    have s0 : 0 < √(2 * D.var / (4 - π)) := sqrt_pos.mpr (by positivity)
    exact ⟨_, _, s0, l, (a _ _ s0).mpr ⟨rfl, rfl⟩⟩

end Sample

end Surpyval.MeasureMomentsOffset

#print axioms Surpyval.MeasureMomentsOffset.weibull_three_moments
#print axioms Surpyval.MeasureMomentsOffset.weibull_of_ages
#print axioms Surpyval.MeasureMomentsOffset.weibull_before_first
#print axioms Surpyval.MeasureMomentsOffset.same_by_powers
#print axioms Surpyval.MeasureMomentsOffset.skew_ends
#print axioms Surpyval.MeasureMomentsOffset.exponential_before_first
#print axioms Surpyval.MeasureMomentsOffset.rayleigh_before_first
