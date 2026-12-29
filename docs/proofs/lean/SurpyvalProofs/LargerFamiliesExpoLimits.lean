import SurpyvalProofs.LargerFamiliesGammaLimits

/-!
The limit laws of the ExpoWeibull, of larger_families.rst: the power law that stops at an age, as `μ` falls to 0, and the Frechet law,
`F = exp (-e^{-w})` with `w = ρ y - a`, as `μ` runs off. And Theorem 1 for that family.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesGamma
open Surpyval.LargerFamiliesDensity Surpyval.LargerFamiliesBounded Surpyval.LargerFamiliesLimits Surpyval.LargerFamiliesTypes
open Surpyval.LargerFamiliesGammaLimits Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesExpoWeibull

namespace Surpyval.LargerFamiliesExpoLimits

/-! ## Placed twice, and members of the family -/

lemma placed_placed (d : ℝ → ℝ) (r a r' a' : ℝ) : placed (placed d r a) r' a' = placed d (r * r') (a + r * a') := by
  ext y; simp only [placed]
  rw [show r * (r' * y - a') - a = r * r' * y - (a + r * a') by ring]; ring

/-- Every member is the density of its shape, placed; and every such one is a member. -/
lemma mem_ew {m r : ℝ} (hm : 0 < m) (hr : 0 < r) (a : ℝ) : placed (efamily.dens m) r a ∈ EW :=
  ⟨_, _, m, exp_pos _, div_pos hr hm, hm, (expow_eq_placed hm hr a).symm⟩

lemma of_mem_ew {g : ℝ → ℝ} (hg : g ∈ EW) : ∃ m r a, 0 < m ∧ 0 < r ∧ g = placed (efamily.dens m) r a := by
  obtain ⟨al, be, m, ha, hb, hm, rfl⟩ := hg
  exact ⟨m, m * be, _, hm, mul_pos hm hb, expow_member ha hb hm⟩

lemma ew_peak {g : ℝ → ℝ} (hg : g ∈ EW) : ∃ t, Peaked g t := by
  obtain ⟨ψ, law, -⟩ := Surpyval.LargerFamiliesOneSided.ew_logConcave g hg
  exact exists_peak law (ew_laws.integrable g hg) (ew_laws.one g hg)

lemma ew_density {g : ℝ → ℝ} (hg : g ∈ EW) : IsDensity g :=
  ⟨fun y => (ew_laws.pos g hg y).le, ew_laws.integrable g hg, ew_laws.one g hg⟩

/-- Where the densities of the shapes `ms n`, each on a scale and from a place of its own, tend to `d'`, members with those shapes tend to
`d'` placed. -/
lemma to_limit {ms rs as Rs As : ℕ → ℝ} (hm : ∀ n, 0 < ms n) (hr : ∀ n, 0 < rs n) (hR : ∀ n, 0 < Rs n) {d' : ℝ → ℝ} {Z : Set ℝ}
    (hd' : IsDensity d') (hZ : Z.Countable) (h : TendsOff (fun n => placed (efamily.dens (ms n)) (Rs n) (As n)) d' Z)
    {μ : ProbabilityMeasure ℝ} (hd : ∀ n, IsDensity (placed (efamily.dens (ms n)) (rs n) (as n)))
    (hP : Tendsto (fun n => lawD (hd n)) atTop (𝓝 μ)) (hμ : ∀ y, (μ : Measure ℝ) ≠ Measure.dirac y) :
    ∃ r a, 0 < r ∧ (μ : Measure ℝ) = lawOf (placed d' r a) := by
  choose u hu using fun n => ew_peak (mem_ew (hm n) (hR n) (As n))
  have hr' : ∀ n, 0 < rs n / Rs n := fun n => div_pos (hr n) (hR n)
  refine families_types hu hd' hZ h hr' (as := fun n => (as n - As n) / Rs n) ?_ hμ
  refine hP.congr fun n => Subtype.ext (congrArg lawOf ?_)
  rw [placed_placed]
  have := (hR n).ne'
  congr 1 <;> field_simp; ring

/-! ## The shape converges -/

lemma ell_continuous : Continuous ell := continuous_iff_continuousAt.2 fun z => (hasDeriv_ell z).continuousAt

lemma dens_tendsto {ms us : ℕ → ℝ} {m u : ℝ} (hm0 : 0 < m) (hm : Tendsto ms atTop (𝓝 m)) (hu : Tendsto us atTop (𝓝 u)) :
    Tendsto (fun n => efamily.dens (ms n) (us n)) atTop (𝓝 (efamily.dens m u)) := by
  have hl := hm.log hm0.ne'
  have hz : Tendsto (fun n => us n / ms n + log (ms n)) atTop (𝓝 (u / m + log m)) := (hu.div hm hm0.ne').add hl
  have h1 := (ell_continuous.tendsto _).comp hz
  have h2 := (continuous_exp.tendsto _).comp hz
  have hc := (hm.mul hl).sub hm
  exact (continuous_exp.tendsto _).comp (hc.add (((((hm.sub_const 1).mul h1).add hz).sub h2).sub hc))

/-! ## The shape falls to 0 -/

/-- The density on the scale of the power law: `v = e^{u / m}`. -/
lemma small_dens {m : ℝ} (hm : 0 < m) (u : ℝ) : placed (efamily.dens m) 1 (m * log m) u =
    exp u * ((1 - exp (-exp (u / m))) / exp (u / m)) ^ (m - 1) * exp (-exp (u / m)) := by
  have hz : (1 * u - m * log m) / m + log m = u / m := by field_simp; ring
  show 1 * exp (m * log m - m + epsi (m, 1 * u - m * log m)) = _
  have hv : 0 < exp (u / m) := exp_pos _
  have h1 := one_sub_pos (u / m)
  rw [rpow_def_of_pos (div_pos h1 hv), log_div h1.ne' hv.ne', log_exp, ← exp_add, ← exp_add, one_mul]
  congr 1
  simp only [epsi, hz, ell]; field_simp; ring

/-- `(1 - e^{-v}) / v` tends to 1 as `v` falls to 0. -/
lemma ratio_tendsto : Tendsto (fun v : ℝ => (1 - exp (-v)) / v) (𝓝[>] 0) (𝓝 1) := by
  have h : HasDerivAt (fun v : ℝ => 1 - exp (-v)) 1 0 := by
    have := ((hasDerivAt_neg (0 : ℝ)).exp).const_sub 1
    simpa using this
  have sub : Ioi (0 : ℝ) ⊆ {0}ᶜ := fun v hv => by
    have hv : 0 < v := hv
    simp only [mem_compl_iff, mem_singleton_iff]; exact hv.ne'
  have h2 := (hasDerivAt_iff_tendsto_slope.1 h).mono_left (nhdsWithin_mono (0 : ℝ) sub)
  refine h2.congr fun v => ?_
  rw [slope_def_field]; simp

lemma small_tendsto {ms us : ℕ → ℝ} (hm : ∀ n, 0 < ms n) (hm0 : Tendsto ms atTop (𝓝 0)) {u : ℝ} (hu : Tendsto us atTop (𝓝 u))
    (hr : Tendsto (fun n => us n / ms n) atTop atBot) : Tendsto (fun n => placed (efamily.dens (ms n)) 1 (ms n * log (ms n)) (us n)) atTop (𝓝 (exp u)) := by
  have hv0 : Tendsto (fun n => exp (us n / ms n)) atTop (𝓝 0) := tendsto_exp_atBot.comp hr
  have hv : Tendsto (fun n => exp (us n / ms n)) atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨hv0, .of_forall fun n => exp_pos _⟩
  have h1 := (ratio_tendsto.comp hv).rpow (hm0.sub_const 1) (Or.inl one_ne_zero)
  have h2 := (continuous_exp.tendsto _).comp hv0.neg
  have h3 := (((continuous_exp.tendsto _).comp hu).mul h1).mul h2
  rw [one_rpow, neg_zero, exp_zero, mul_one, mul_one] at h3
  refine h3.congr fun n => ?_
  rw [small_dens (hm n)]; rfl

lemma ew_to_power {ms us : ℕ → ℝ} (hm : ∀ n, 0 < ms n) (hm0 : Tendsto ms atTop (𝓝 0)) {u : ℝ} (hu : Tendsto us atTop (𝓝 u)) (h0 : u ≠ 0) :
    Tendsto (fun n => placed (efamily.dens (ms n)) 1 (ms n * log (ms n)) (us n)) atTop (𝓝 (powerD u)) := by
  have hinv : Tendsto (fun n => (ms n)⁻¹) atTop atTop := tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨hm0, .of_forall hm⟩)
  rcases lt_or_gt_of_ne h0 with h | h
  · rw [powerD, ite_eq_left h.le]
    exact small_tendsto hm hm0 hu (by simp_rw [div_eq_mul_inv]; exact hu.neg_mul_atTop h hinv)
  · rw [powerD, ite_eq_right (not_le.2 h)]
    have hz : Tendsto (fun n => us n / ms n) atTop atTop := by simp_rw [div_eq_mul_inv]; exact hu.pos_mul_atTop h hinv
    have hv := tendsto_exp_atTop.comp hz
    have h2 : Tendsto (fun n => (1 - exp (-1))⁻¹ * (exp (us n / ms n) * exp (-exp (us n / ms n)))) atTop (𝓝 0) := by
      have := ((tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp hv).const_mul (1 - exp (-1 : ℝ))⁻¹
      simpa using this
    have he : exp (-1 : ℝ) < 1 := exp_lt_one_iff.2 (by norm_num)
    refine squeeze_zero' (.of_forall fun n => mul_nonneg zero_le_one (exp_pos _).le) ?_ h2
    filter_upwards [hz.eventually_ge_atTop 0] with n hn
    have hv1 : 1 ≤ exp (us n / ms n) := one_le_exp hn
    set v := exp (us n / ms n) with hvd
    have hv0 : 0 < v := by linarith
    have hw : 0 < 1 - exp (-v) := one_sub_pos _
    have hw1 : 1 - exp (-1) ≤ 1 - exp (-v) := by have := exp_le_exp.2 (neg_le_neg hv1); linarith
    -- `e^u v^{1 - m} = v`
    have e : exp (us n) * ((1 - exp (-v)) / v) ^ (ms n - 1) = v * (1 - exp (-v)) ^ (ms n - 1) := by
      have e1 : exp (us n) = v ^ ms n := by rw [hvd, ← exp_mul, div_mul_cancel₀ _ (hm n).ne']
      rw [div_rpow hw.le hv0.le, e1, rpow_sub hv0, rpow_one]
      have := (rpow_pos_of_pos hv0 (ms n)).ne'
      field_simp
    rw [small_dens (hm n), ← hvd, e]
    have b : (1 - exp (-v)) ^ (ms n - 1) ≤ (1 - exp (-1))⁻¹ := by
      calc (1 - exp (-v)) ^ (ms n - 1) ≤ (1 - exp (-v)) ^ (-1 : ℝ) :=
            rpow_le_rpow_of_exponent_ge hw (by linarith [exp_pos (-v)]) (by linarith [hm n])
        _ = (1 - exp (-v))⁻¹ := rpow_neg_one _
        _ ≤ _ := inv_anti₀ (by linarith) hw1
    have hp : 0 ≤ v * exp (-v) := by positivity
    calc v * (1 - exp (-v)) ^ (ms n - 1) * exp (-v) = (1 - exp (-v)) ^ (ms n - 1) * (v * exp (-v)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right b hp

/-! ## The shape runs off -/

/-- The density of `w` under the Frechet law, `F = exp (-e^{-w})`. -/
noncomputable def frechetD (w : ℝ) : ℝ := exp (-w - exp (-w))

lemma frechetD_density : IsDensity frechetD := by
  have e : ∀ u, gfamily.dens 1 u = exp (u - exp u) := fun u => by
    show exp (gc 1 + gpsi (1, u)) = _
    have : Gamma ((1 : ℝ) + 1) = 1 := by rw [Gamma_add_one one_ne_zero, Gamma_one, one_mul]
    simp only [gc, gpsi, this, log_one, div_one]; congr 1; ring
  have h : IsDensity (gfamily.dens 1) := ⟨fun u => (exp_pos _).le, by
    have := (family_law gfamily gfamily_integral one_pos one_pos 0).2.1
    refine this.congr (.of_forall fun y => ?_); simp [placed], gfamily_integral 1 one_pos⟩
  have := density_reversed h
  have e2 : (fun y => gfamily.dens 1 (-y)) = frechetD := by ext y; rw [e, frechetD]
  rwa [e2] at this

/-- The density on the scale of the Frechet law: `λ = log m`, `w = λ (z - log λ)` and `s = λ (e^{w / λ} - 1)`, `:eq: eww` of the page. -/
lemma large_dens {m : ℝ} (hm : 1 < m) (w : ℝ) : placed (efamily.dens m) (m / log m) (m * (log m - log (log m))) w =
    exp ((m - 1) * log (1 - exp (-(log m * (exp (w / log m) - 1))) / m) - log m * (exp (w / log m) - 1) + w / log m) := by
  have hl : 0 < log m := log_pos hm
  have hm0 : 0 < m := by linarith
  set L := log m with hL
  have hz : (m / L * w - m * (L - log L)) / m + L = w / L + log L := by field_simp; ring
  have hv : exp (w / L + log L) = L * exp (w / L) := by rw [exp_add, exp_log hl]; ring
  have he : exp (-(L * exp (w / L))) = exp (-(L * (exp (w / L) - 1))) / m := by
    rw [show -(L * exp (w / L)) = -(L * (exp (w / L) - 1)) - L by ring, exp_sub, hL, exp_log hm0]
  show m / L * exp (m * log m - m + epsi (m, m / L * w - m * (L - log L))) = _
  have hr : m / L = exp (L - log L) := by rw [exp_sub, exp_log hl, hL, exp_log hm0]
  nth_rewrite 1 [hr]
  rw [← exp_add]
  congr 1
  simp only [epsi, ← hL, hz, ell, hv, he]; ring

lemma ew_to_frechet {ms ws : ℕ → ℝ} (hm : ∀ n, 1 < ms n) (hmt : Tendsto ms atTop atTop) {w : ℝ} (hw : Tendsto ws atTop (𝓝 w)) :
    Tendsto (fun n => placed (efamily.dens (ms n)) (ms n / log (ms n)) (ms n * (log (ms n) - log (log (ms n)))) (ws n)) atTop (𝓝 (frechetD w)) := by
  have hL : Tendsto (fun n => log (ms n)) atTop atTop := tendsto_log_atTop.comp hmt
  have hL0 : ∀ n, 0 < log (ms n) := fun n => log_pos (hm n)
  have ht : Tendsto (fun n => ws n / log (ms n)) atTop (𝓝 0) := hw.div_atTop hL
  -- `s` tends to `w`
  have hs : Tendsto (fun n => log (ms n) * (exp (ws n / log (ms n)) - 1)) atTop (𝓝 w) := by
    have hd : Tendsto (fun n => log (ms n) * (exp (ws n / log (ms n)) - 1 - ws n / log (ms n))) atTop (𝓝 0) := by
      have hb : Tendsto (fun n => |ws n| * |ws n / log (ms n)|) atTop (𝓝 0) := by simpa using hw.abs.mul ht.abs
      refine squeeze_zero_norm' ?_ hb
      filter_upwards [ht.abs.eventually_lt_const (show |(0 : ℝ)| < 1 by simp)] with n hn
      have h1 := abs_exp_sub_one_sub_id_le hn.le
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (hL0 n)]
      refine (mul_le_mul_of_nonneg_left h1 (hL0 n).le).trans (le_of_eq ?_)
      rw [← sq_abs, abs_div, abs_of_pos (hL0 n)]
      have := (hL0 n).ne'; field_simp
    have := hd.add hw
    rw [zero_add] at this
    refine this.congr fun n => ?_
    have := (hL0 n).ne'; field_simp; ring
  have hx : Tendsto (fun n => exp (-(log (ms n) * (exp (ws n / log (ms n)) - 1)))) atTop (𝓝 (exp (-w))) :=
    (continuous_exp.tendsto _).comp hs.neg
  have hinv : Tendsto (fun n => (ms n)⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero.comp hmt
  -- the power tends to an exponential
  have hpow : Tendsto (fun n => (ms n - 1) * log (1 - exp (-(log (ms n) * (exp (ws n / log (ms n)) - 1))) / ms n)) atTop (𝓝 (-exp (-w))) := by
    set xs := fun n => exp (-(log (ms n) * (exp (ws n / log (ms n)) - 1)))
    have hq : Tendsto (fun n => xs n / ms n) atTop (𝓝 0) := by simp_rw [div_eq_mul_inv]; simpa using hx.mul hinv
    have h1 : Tendsto (fun n => (ms n - 1) * (xs n / ms n)) atTop (𝓝 (exp (-w))) := by
      have : Tendsto (fun n => xs n * (1 - (ms n)⁻¹)) atTop (𝓝 (exp (-w) * (1 - 0))) := hx.mul (hinv.const_sub 1)
      rw [sub_zero, mul_one] at this
      refine this.congr fun n => ?_
      have : ms n ≠ 0 := by linarith [hm n]
      field_simp
    have h2 : Tendsto (fun n => -((ms n - 1) * (xs n / ms n)) / (1 - xs n / ms n)) atTop (𝓝 (-exp (-w))) := by
      have h3 := h1.neg.div (hq.const_sub 1) (by norm_num)
      rw [sub_zero, div_one] at h3
      exact h3
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' h2 h1.neg ?_ ?_
    · filter_upwards [hq.eventually_lt_const one_pos] with n hn
      have hp : 0 < 1 - xs n / ms n := by linarith
      have hl := one_sub_inv_le_log_of_pos hp
      have e : 1 - (1 - xs n / ms n)⁻¹ = -(xs n / ms n) / (1 - xs n / ms n) := by field_simp; ring
      rw [e] at hl
      have := mul_le_mul_of_nonneg_left hl (show 0 ≤ ms n - 1 by linarith [hm n])
      calc _ = (ms n - 1) * (-(xs n / ms n) / (1 - xs n / ms n)) := by ring
        _ ≤ _ := this
    · filter_upwards [hq.eventually_lt_const one_pos] with n hn
      have hp : 0 < 1 - xs n / ms n := by linarith
      have hl := log_le_sub_one_of_pos hp
      have := mul_le_mul_of_nonneg_left hl (show 0 ≤ ms n - 1 by linarith [hm n])
      calc _ ≤ _ := this
        _ = _ := by ring
  have h := (continuous_exp.tendsto _).comp ((hpow.sub hs).add ht)
  have e : exp (-exp (-w) - w + 0) = frechetD w := by rw [frechetD]; congr 1; ring
  rw [e] at h
  exact h.congr fun n => (large_dens (hm n) (ws n)).symm

/-! ## The limit laws, and Theorem 1 -/

/-- The Frechet law with `w = r y - a`, on the log of the age: its density. -/
noncomputable def frechetLaw (r a : ℝ) : ℝ → ℝ := placed frechetD r a

lemma frechetLaw_density {r : ℝ} (hr : 0 < r) (a : ℝ) : IsDensity (frechetLaw r a) := density_placed frechetD_density hr a

lemma frechetLaw_side (r a y : ℝ) : SideAt (frechetLaw r a) y := by
  have : Continuous (frechetLaw r a) := by unfold frechetLaw placed frechetD; fun_prop
  exact sideAt_of_continuousAt this.continuousAt

/-- The limit laws of the ExpoWeibull, of larger_families.rst: each is a power law that stops at an age or a Frechet law. -/
theorem ew_limit_laws {μ : ProbabilityMeasure ℝ} (h : IsLimitLaw ew_laws μ) :
    ∃ r, 0 < r ∧ ((∃ m, (μ : Measure ℝ) = lawOf (powerLaw m r)) ∨ ∃ a, (μ : Measure ℝ) = lawOf (frechetLaw r a)) := by
  obtain ⟨⟨s, hs⟩, hmem, hdir⟩ := h
  choose ms rs as hm hr hsg using fun n => of_mem_ew (s n).2
  have hd : ∀ n, IsDensity (placed (efamily.dens (ms n)) (rs n) (as n)) := fun n => ew_density (mem_ew (hm n) (hr n) (as n))
  have hP : Tendsto (fun n => lawD (hd n)) atTop (𝓝 μ) := hs.congr fun n => Subtype.ext (congrArg lawOf (hsg n))
  by_cases hsmall : ∀ e > 0, ∃ᶠ n in atTop, ms n < e
  · -- some fall to 0
    obtain ⟨φ, hφ, hφ2⟩ := extraction_forall_of_frequently fun k : ℕ => hsmall (1 / ((k : ℝ) + 1)) (by positivity)
    have h0 : Tendsto (fun n => ms (φ n)) atTop (𝓝 0) :=
      squeeze_zero (fun n => (hm _).le) (fun n => (hφ2 n).le) tendsto_one_div_add_atTop_nhds_zero_nat
    obtain ⟨r, a, hr0, e⟩ := to_limit (fun n => hm (φ n)) (fun n => hr (φ n)) (fun _ => one_pos) powerD_density (countable_singleton (0 : ℝ))
      (fun x hx xs hxs => ew_to_power (fun n => hm (φ n)) h0 hxs hx) (fun n => hd (φ n)) (hP.comp hφ.tendsto_atTop) hdir
    refine ⟨r, hr0, Or.inl ⟨a / r, ?_⟩⟩
    rw [e, powerLaw_placed _ hr0, mul_div_cancel₀ _ hr0.ne']
  push Not at hsmall
  obtain ⟨e0, he0, hlow⟩ := hsmall
  have hlow : ∀ᶠ n in atTop, e0 ≤ ms n := by simpa [Filter.Frequently] using hlow
  by_cases hb : ∃ R : ℝ, ∃ᶠ n in atTop, ms n ≤ R
  · -- some converge to a shape: a member
    exfalso
    obtain ⟨R, hR⟩ := hb
    obtain ⟨φ, hφ, hφ2⟩ := extraction_of_frequently_atTop (hR.and_eventually hlow)
    obtain ⟨m, hmI, χ, hχ, hmt⟩ := isCompact_Icc.tendsto_subseq fun n => (⟨(hφ2 n).2, (hφ2 n).1⟩ : ms (φ n) ∈ Icc e0 R)
    have hm0 : 0 < m := he0.trans_le hmI.1
    have base : IsDensity (efamily.dens m) := by
      have := ew_density (mem_ew hm0 one_pos 0)
      have e : placed (efamily.dens m) 1 0 = efamily.dens m := by ext y; simp [placed]
      rwa [e] at this
    obtain ⟨r, a, hr0, e⟩ := to_limit (fun n => hm (φ (χ n))) (fun n => hr (φ (χ n))) (fun _ => one_pos) (As := fun _ => 0) base countable_empty
      (fun x _ xs hxs => by
        have := dens_tendsto hm0 hmt hxs
        refine this.congr fun n => ?_
        simp [placed]) (fun n => hd (φ (χ n))) (hP.comp (hφ.tendsto_atTop.comp hχ.tendsto_atTop)) hdir
    exact hmem _ (mem_ew hm0 hr0 a) e
  · -- they run off
    push Not at hb
    have far : Tendsto ms atTop atTop := tendsto_atTop.2 fun R => by
      have : ∀ᶠ n in atTop, ¬ms n ≤ R := by simpa [Filter.Frequently] using hb R
      exact this.mono fun n hn => (not_le.1 hn).le
    obtain ⟨n0, hn0⟩ := (far.eventually_gt_atTop 1).exists_forall_of_atTop
    have sh := tendsto_add_atTop_nat n0
    have h1 : ∀ n, 1 < ms (n + n0) := fun n => hn0 _ (Nat.le_add_left _ _)
    obtain ⟨r, a, hr0, e⟩ := to_limit (fun n => hm (n + n0)) (fun n => hr (n + n0)) (fun n => div_pos (hm (n + n0)) (log_pos (h1 n))) frechetD_density
      countable_empty (fun x _ xs hxs => ew_to_frechet h1 (far.comp sh) hxs) (fun n => hd (n + n0)) (hP.comp sh) hdir
    exact ⟨r, hr0, Or.inr ⟨a, e⟩⟩

/-- `ExpoWeibull`s whose densities tend at every age to that of the power law, the age at which it stops included. -/
lemma ew_power_near (m : ℝ) {r : ℝ} (hr : 0 < r) : ∃ s : ℕ → ℝ → ℝ, (∀ n, s n ∈ EW) ∧
    ∀ y, Tendsto (fun n => s n y) atTop (𝓝 (powerLaw m r y)) := by
  let ks : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hk : ∀ n, 0 < ks n := fun n => by positivity
  have hk0 : Tendsto ks atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have hs0 : Tendsto (fun n => √(ks n)) atTop (𝓝 0) := by simpa using hk0.sqrt
  refine ⟨fun n => placed (placed (efamily.dens (ks n)) 1 (ks n * log (ks n))) r (r * m + √(ks n)), fun n => ?_, fun y => ?_⟩
  · show placed (placed _ _ _) _ _ ∈ EW
    rw [placed_placed]; exact mem_ew (hk n) (by linarith) _
  · have hu : Tendsto (fun n => r * y - (r * m + √(ks n))) atTop (𝓝 (r * y - r * m)) := by
      simpa using (hs0.const_add (r * m)).const_sub (r * y)
    rw [powerLaw_placed m hr]
    refine Tendsto.const_mul r ?_
    rcases eq_or_ne (r * y - r * m) 0 with h0 | h0
    · rw [h0, powerD, ite_eq_left le_rfl]
      rw [h0] at hu
      refine small_tendsto hk hk0 hu ?_
      have hsw : Tendsto (fun n => √(ks n)) atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨hs0, .of_forall fun n => sqrt_pos.2 (hk n)⟩
      refine (tendsto_neg_atTop_atBot.comp (tendsto_inv_nhdsGT_zero.comp hsw)).congr fun n => ?_
      have h1 := sqrt_pos.2 (hk n)
      have h2 := mul_self_sqrt (hk n).le
      simp only [Function.comp]
      rw [show r * y - (r * m + √(ks n)) = -√(ks n) by linarith]
      nth_rewrite 3 [← h2]
      field_simp
    · exact ew_to_power hk hk0 hu h0

/-- And to that of a Frechet law. -/
lemma ew_frechet_near {r : ℝ} (hr : 0 < r) (a : ℝ) : ∃ s : ℕ → ℝ → ℝ, (∀ n, s n ∈ EW) ∧
    ∀ y, Tendsto (fun n => s n y) atTop (𝓝 (frechetLaw r a y)) := by
  let ks : ℕ → ℝ := fun n => (n : ℝ) + 2
  have hk : ∀ n, 1 < ks n := fun n => by have : (0 : ℝ) ≤ n := Nat.cast_nonneg n; show 1 < (n : ℝ) + 2; linarith
  have hkt : Tendsto ks atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  refine ⟨fun n => placed (placed (efamily.dens (ks n)) (ks n / log (ks n)) (ks n * (log (ks n) - log (log (ks n))))) r a, fun n => ?_, fun y => ?_⟩
  · show placed (placed _ _ _) _ _ ∈ EW
    have h1 := hk n
    rw [placed_placed]; exact mem_ew (by linarith) (mul_pos (div_pos (by linarith) (log_pos h1)) hr) _
  · exact (ew_to_frechet hk hkt tendsto_const_nhds).const_mul r

/-- **Theorem 1** of larger_families.rst for the `ExpoWeibull`, whole. Let no age explain every row, and let some row be a failure at a known age or
an interval. There is a best answer if and only if some member is at least as likely as every power law that stops at an age and
every Frechet law, among those under which the data are possible. -/
theorem ew_best_iff {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range)
    (hnear : ∃ row ∈ rows, Near row.known) :
    (∃ g, IsBest EW rows g) ↔ ∃ g ∈ EW, ∀ r, 0 < r → ∀ a, (PossibleD rows (powerLaw a r) → logLik rows (powerLaw a r) ≤ logLik rows g) ∧
      (PossibleD rows (frechetLaw r a) → logLik rows (frechetLaw r a) ≤ logLik rows g) := by
  constructor
  · rintro ⟨g, hg, hb⟩
    refine ⟨g, hg, fun r hr a => ⟨fun hp => ?_, fun hp => ?_⟩⟩
    · obtain ⟨s, hs, hlim⟩ := ew_power_near a hr
      exact le_of_tendsto' (logLik_tendsto (fun n => ew_density (hs n)) (powerLaw_density a hr) hlim hp) fun n => hb _ (hs n)
    · obtain ⟨s, hs, hlim⟩ := ew_frechet_near hr a
      exact le_of_tendsto' (logLik_tendsto (fun n => ew_density (hs n)) (frechetLaw_density hr a) hlim hp) fun n => hb _ (hs n)
  · rintro ⟨g, hg, hle⟩
    obtain ⟨μ, hμ, hpos, hall⟩ := exists_limit Surpyval.LargerFamiliesOneSided.ew_logConcave ew_laws ⟨g, hg⟩ h hno hnear
    rcases hμ with ⟨f, hf, e⟩ | hlim
    · obtain ⟨ψ, law, -⟩ := Surpyval.LargerFamiliesOneSided.ew_logConcave f hf
      have hcont : Continuous f := continuous_iff_continuousAt.2 fun z => (law.slope z).continuousAt
      refine ⟨f, hf, fun k hk => (hall k hk).trans (le_of_eq ?_)⟩
      rw [e, limLogLik_member (ew_laws.pos f hf) (ew_laws.integrable f hf) hcont]
    · obtain ⟨r, hr, ⟨a, e⟩ | ⟨a, e⟩⟩ := ew_limit_laws hlim
      · refine ⟨g, hg, fun k hk => (hall k hk).trans ?_⟩
        rw [e, limLogLik_density (powerLaw_density a hr) (powerLaw_side a hr)]
        refine (hle r hr a).1 fun row hr' => ?_
        have := hpos row hr'
        rwa [e, limLik_density (powerLaw_density a hr) (powerLaw_side a hr)] at this
      · refine ⟨g, hg, fun k hk => (hall k hk).trans ?_⟩
        rw [e, limLogLik_density (frechetLaw_density hr a) (frechetLaw_side r a)]
        refine (hle r hr a).2 fun row hr' => ?_
        have := hpos row hr'
        rwa [e, limLik_density (frechetLaw_density hr a) (frechetLaw_side r a)] at this

end Surpyval.LargerFamiliesExpoLimits

#print axioms Surpyval.LargerFamiliesExpoLimits.ew_limit_laws
#print axioms Surpyval.LargerFamiliesExpoLimits.ew_best_iff
