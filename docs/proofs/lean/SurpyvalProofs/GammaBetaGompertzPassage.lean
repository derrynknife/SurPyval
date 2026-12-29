import SurpyvalProofs.DirectSpacingsFit

/-!
# The InverseGaussian: its chance and four of its moments, written out

For `docs/proofs/gamma_beta_gompertz.rst`, Theorems 13 and 14. The age is the time at which a path with the drift `v` first passes the level `h`, `v, h > 0`: an InverseGaussian of the mean `μ = h / v` and `λ = h²`. With `f` its density, the integrals of `f`, `x f`, `f / x`, `x² f` and `f / x²` up to an
age are written out in the normal law (`pas`, `pasUp`, `pasDown`, `pasUp2`, `pasDown2`), with their slopes in the age (`slope_age`) and in `v` and `h` (`Flows`), so that nothing has to be differentiated under an integral.
-/

open Real Set Filter Topology

namespace Surpyval.GammaBetaGompertzPassage

open DirectSpacingsLaw DirectSpacingsFit

/-- The page's `α = (h - v x) / √x` and `β = (h + v x) / √x`. -/
noncomputable def lo (v h x : ℝ) : ℝ := (h - v * x) / √x
noncomputable def hi (v h x : ℝ) : ℝ := (h + v * x) / √x

/-- `Φ(-α)`, and `e^{2 v h} Φ(-β)`. -/
noncomputable def direct (v h x : ℝ) : ℝ := normal.S (lo v h x)
noncomputable def turned (v h x : ℝ) : ℝ := exp (2 * v * h) * normal.S (hi v h x)

/-- The density at the age `x`. -/
noncomputable def pasDens (v h x : ℝ) : ℝ := h / (x * √x) * normal.phi (lo v h x)

/-- The chance to have passed by `x`: `Φ(-α) + e^{2 v h} Φ(-β)`. -/
noncomputable def pas (v h x : ℝ) : ℝ := direct v h x + turned v h x
/-- The integral of `x f` up to `x`. -/
noncomputable def pasUp (v h x : ℝ) : ℝ := h / v * (direct v h x - turned v h x)
/-- That of `f / x`. -/
noncomputable def pasDown (v h x : ℝ) : ℝ := (2 * (x * pasDens v h x) + pas v h x + v ^ 2 * pasUp v h x) / h ^ 2
/-- That of `x² f`. -/
noncomputable def pasUp2 (v h x : ℝ) : ℝ := (pasUp v h x + h ^ 2 * pas v h x - 2 * (x ^ 2 * pasDens v h x)) / v ^ 2
/-- That of `f / x²`. -/
noncomputable def pasDown2 (v h x : ℝ) : ℝ := (2 * pasDens v h x + 3 * pasDown v h x + v ^ 2 * pas v h x) / h ^ 2

lemma phi_form (w : ℝ) : normal.phi w = exp (-(1 / 2) * w ^ 2) / √(2 * π) := by
  have hp : 0 < √(2 * π) := by positivity
  simp only [Law.phi, normal, exp_sub, exp_log hp]

variable {v h x : ℝ}

lemma reflect (hx : 0 < x) : exp (2 * v * h) * normal.phi (hi v h x) = normal.phi (lo v h x) := by
  rw [phi_form, phi_form, ← mul_div_assoc, ← exp_add]
  congr 2
  unfold hi lo
  rw [div_pow, div_pow, sq_sqrt hx.le]
  field_simp; ring

lemma pasDens_pos (hh : 0 < h) (hx : 0 < x) : 0 < pasDens v h x := by
  have := normal.phi_pos (lo v h x)
  have := sqrt_pos.2 hx
  unfold pasDens; positivity

/-! ## In the age -/

lemma hasDerivAt_S (w : ℝ) : HasDerivAt normal.S (-normal.phi w) w := normal.hasDerivAt_S w

lemma slope_lo (hx : 0 < x) : HasDerivAt (lo v h) (-((h + v * x) / (2 * (x * √x)))) x := by
  have s := sqrt_pos.2 hx
  have q := sq_sqrt hx.le
  have h1 := (((hasDerivAt_id x).const_mul v).const_sub h).div (hasDerivAt_sqrt hx.ne') s.ne'
  refine h1.congr_deriv ?_
  simp only [id]; rw [q]; field_simp; rw [q]; ring

lemma slope_hi (hx : 0 < x) : HasDerivAt (hi v h) (-((h - v * x) / (2 * (x * √x)))) x := by
  have s := sqrt_pos.2 hx
  have q := sq_sqrt hx.le
  have h1 := (((hasDerivAt_id x).const_mul v).const_add h).div (hasDerivAt_sqrt hx.ne') s.ne'
  refine h1.congr_deriv ?_
  simp only [id]; rw [q]; field_simp; rw [q]; ring

lemma slope_direct (hx : 0 < x) : HasDerivAt (direct v h) (normal.phi (lo v h x) * ((h + v * x) / (2 * (x * √x)))) x :=
  ((hasDerivAt_S _).comp x (slope_lo hx)).congr_deriv (by ring)

lemma slope_turned (hx : 0 < x) : HasDerivAt (turned v h) (normal.phi (lo v h x) * ((h - v * x) / (2 * (x * √x)))) x := by
  refine (((hasDerivAt_S _).comp x (slope_hi hx)).const_mul (exp (2 * v * h))).congr_deriv ?_
  rw [← reflect hx]; ring

/-- The slope of the density: `f' / f = h² / 2 x² - v² / 2 - 3 / 2 x`. -/
lemma slope_dens (hx : 0 < x) : HasDerivAt (pasDens v h) (pasDens v h x * (h ^ 2 / (2 * x ^ 2) - v ^ 2 / 2 - 3 / (2 * x))) x := by
  have s := sqrt_pos.2 hx
  have q := sq_sqrt hx.le
  have h1 : HasDerivAt (fun x => normal.phi (lo v h x)) (normal.phi (lo v h x) * -(lo v h x) * -((h + v * x) / (2 * (x * √x)))) x := (normal.hasDerivAt_phi _).comp x (slope_lo hx)
  have h2 : HasDerivAt (fun x => h / (x * √x)) (-(3 / (2 * x)) * (h / (x * √x))) x := by
    have h3 : HasDerivAt (fun x => x * √x) (1 * √x + x * (1 / (2 * √x))) x := (hasDerivAt_id x).mul (hasDerivAt_sqrt hx.ne')
    refine ((hasDerivAt_const x h).div h3 (mul_pos hx s).ne').congr_deriv ?_
    field_simp; rw [q]; ring
  refine (h2.mul h1).congr_deriv ?_
  unfold pasDens lo
  field_simp; rw [q]; ring

/-- What each of the five gains with the age. -/
theorem slope_age (hv : 0 < v) (hh : 0 < h) (hx : 0 < x) : HasDerivAt (pas v h) (pasDens v h x) x ∧ HasDerivAt (pasUp v h) (x * pasDens v h x) x ∧ HasDerivAt (pasDown v h) (pasDens v h x / x) x ∧ HasDerivAt (pasUp2 v h) (x ^ 2 * pasDens v h x) x ∧ HasDerivAt (pasDown2 v h) (pasDens v h x / x ^ 2) x := by
  have s := sqrt_pos.2 hx
  have a1 : HasDerivAt (pas v h) (pasDens v h x) x := ((slope_direct hx).add (slope_turned hx)).congr_deriv (by unfold pasDens; field_simp; ring)
  have a2 : HasDerivAt (pasUp v h) (x * pasDens v h x) x := (((slope_direct hx).sub (slope_turned hx)).const_mul (h / v)).congr_deriv (by unfold pasDens; field_simp; ring)
  have d := slope_dens (v := v) (h := h) hx
  have d1 := (hasDerivAt_id x).mul d
  have d2 := ((hasDerivAt_id x).pow 2).mul d
  have a3 : HasDerivAt (pasDown v h) (pasDens v h x / x) x := (((d1.const_mul 2).add a1).add (a2.const_mul (v ^ 2))).div_const (h ^ 2) |>.congr_deriv (by simp only [id]; field_simp; ring)
  have a4 : HasDerivAt (pasUp2 v h) (x ^ 2 * pasDens v h x) x := ((a2.add (a1.const_mul (h ^ 2))).sub (d2.const_mul 2)).div_const (v ^ 2) |>.congr_deriv (by simp only [id, Pi.pow_apply]; push_cast; field_simp; ring)
  have a5 : HasDerivAt (pasDown2 v h) (pasDens v h x / x ^ 2) x := (((d.const_mul 2).add (a3.const_mul 3)).add (a1.const_mul (v ^ 2))).div_const (h ^ 2) |>.congr_deriv (by field_simp; ring)
  exact ⟨a1, a2, a3, a4, a5⟩

/-! ## At the two ends -/

lemma phi_far {u : ℝ → ℝ} {l : Filter ℝ} (hu : Tendsto (fun x => (u x) ^ 2) l atTop) (n : ℕ) : Tendsto (fun x => ((u x) ^ 2) ^ n * normal.phi (u x)) l (𝓝 0) := by
  have h1 := (tendsto_pow_mul_exp_neg_atTop_nhds_zero n).comp (hu.atTop_div_const (two_pos (α := ℝ)))
  have h2 := h1.const_mul (2 ^ n / √(2 * π))
  rw [mul_zero] at h2
  refine h2.congr fun x => ?_
  simp only [Function.comp, phi_form, div_pow]
  rw [show -(u x ^ 2 / 2) = -(1 / 2) * u x ^ 2 by ring]; field_simp

lemma lim_to {l : Filter ℝ} {g : ℝ → ℝ} {a b : ℝ} (h : Tendsto g l (𝓝 b)) (e : b = a) : Tendsto g l (𝓝 a) := e ▸ h

lemma tendsto_S_top : Tendsto normal.S atTop (𝓝 0) := by
  have : normal.S = fun w => normal.mirror.F (-w) := funext normal.S_eq
  rw [this]; exact normal.mirror.tendsto_F.comp tendsto_neg_atTop_atBot

lemma tendsto_S_bot : Tendsto normal.S atBot (𝓝 1) := by
  have e : normal.S = fun w => 1 - normal.F w := funext fun w => by linarith [normal.F_add_S w]
  rw [e]; simpa using normal.tendsto_F.const_sub 1

/-- Five functions of the age that all go to 0. -/
def Vanish (l : Filter ℝ) (v h : ℝ) : Prop := Tendsto (pasDens v h) l (𝓝 0) ∧ Tendsto (fun x => x * pasDens v h x) l (𝓝 0) ∧ Tendsto (fun x => x ^ 2 * pasDens v h x) l (𝓝 0)

lemma lo_zero (hh : 0 < h) : Tendsto (lo v h) (𝓝[>] 0) atTop ∧ Tendsto (hi v h) (𝓝[>] 0) atTop := by
  have s : Tendsto (fun x : ℝ => (√x)⁻¹) (𝓝[>] 0) atTop := by
    refine tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
    · have := (continuous_sqrt.tendsto (0 : ℝ)).mono_left (nhdsWithin_le_nhds (s := Ioi 0)); simpa using this
    · filter_upwards [self_mem_nhdsWithin] with x hx using sqrt_pos.2 hx
  have c : ∀ w : ℝ, Tendsto (fun x : ℝ => h + w * x) (𝓝[>] 0) (𝓝 h) := fun w => by
    have : Continuous fun x : ℝ => h + w * x := by fun_prop
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  constructor
  · refine ((c (-v)).pos_mul_atTop hh s).congr fun x => ?_
    unfold lo; rw [div_eq_mul_inv]; ring
  · refine ((c v).pos_mul_atTop hh s).congr fun x => ?_
    unfold hi; rw [div_eq_mul_inv]

lemma lo_infinity (hv : 0 < v) (hh : 0 < h) : Tendsto (lo v h) atTop atBot ∧ Tendsto (hi v h) atTop atTop := by
  have s : Tendsto (fun x : ℝ => √x) atTop atTop := tendsto_sqrt_atTop
  constructor
  · -- `h / √x - v √x`
    have h1 : Tendsto (fun x : ℝ => h * (√x)⁻¹ + -(v * √x)) atTop atBot := (by simpa using (tendsto_inv_atTop_zero.comp s).const_mul h : Tendsto (fun x : ℝ => h * (√x)⁻¹) atTop (𝓝 0)).add_atBot (tendsto_neg_atTop_atBot.comp (s.const_mul_atTop hv))
    refine h1.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with x hx
    have hs := sqrt_pos.2 hx
    unfold lo; field_simp; rw [sq_sqrt hx.le]; ring
  · refine tendsto_atTop_mono' _ ?_ (s.const_mul_atTop hv)
    filter_upwards [eventually_gt_atTop 0] with x hx
    have hs := sqrt_pos.2 hx
    unfold hi; rw [le_div_iff₀ hs, mul_assoc, mul_self_sqrt hx.le]; linarith

lemma vanish_zero (hh : 0 < h) : Vanish (𝓝[>] 0) v h := by
  have u : Tendsto (fun x => (lo v h x) ^ 2) (𝓝[>] 0) atTop := (tendsto_pow_atTop two_ne_zero).comp (lo_zero hh).1
  -- `1 / x` is at most `(2 / h)² α²` next to 0
  have big : ∀ᶠ x in 𝓝[>] (0 : ℝ), 0 < x ∧ x < 1 ∧ 1 / x ≤ 4 / h ^ 2 * (lo v h x) ^ 2 := by
    have near : ∀ᶠ x in 𝓝[>] (0 : ℝ), h / 2 < h - v * x := by
      have : Continuous fun x : ℝ => h - v * x := by fun_prop
      have t : Tendsto (fun x : ℝ => h - v * x) (𝓝[>] 0) (𝓝 h) := by simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
      exact t.eventually (lt_mem_nhds (by linarith))
    filter_upwards [near, Ioo_mem_nhdsGT (one_pos (α := ℝ))] with x h1 h2
    refine ⟨h2.1, h2.2, ?_⟩
    unfold lo
    rw [div_pow, sq_sqrt h2.1.le, ← mul_div_assoc, div_le_div_iff_of_pos_right h2.1]
    have : (h / 2) ^ 2 ≤ (h - v * x) ^ 2 := pow_le_pow_left₀ (by linarith) h1.le 2
    rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]; nlinarith
  have f0 : Tendsto (pasDens v h) (𝓝[>] 0) (𝓝 0) := by
    have h1 := (phi_far u 2).const_mul (h * (4 / h ^ 2) ^ 2)
    rw [mul_zero] at h1
    refine squeeze_zero' ?_ ?_ h1
    · filter_upwards [big] with x hx using (pasDens_pos hh hx.1).le
    · filter_upwards [big] with x hx
      obtain ⟨x0, x1, hx2⟩ := hx
      have s := sqrt_pos.2 x0
      have hp := normal.phi_pos (lo v h x)
      have e1 : 1 / (x * √x) ≤ (1 / x) ^ 2 := by
        rw [one_div_pow]; refine one_div_le_one_div_of_le (by positivity) ?_
        have : x ≤ √x := by rw [le_sqrt' x0]; nlinarith
        nlinarith
      have e2 : (1 / x) ^ 2 ≤ (4 / h ^ 2 * (lo v h x) ^ 2) ^ 2 := pow_le_pow_left₀ (by positivity) hx2 2
      calc pasDens v h x = h * (1 / (x * √x)) * normal.phi (lo v h x) := by unfold pasDens; ring
        _ ≤ h * (4 / h ^ 2 * (lo v h x) ^ 2) ^ 2 * normal.phi (lo v h x) := by gcongr; exact e1.trans e2
        _ = _ := by ring
  have small : ∀ n : ℕ, Tendsto (fun x : ℝ => x ^ (n + 1)) (𝓝[>] 0) (𝓝 0) := fun n => by
    have : Continuous fun x : ℝ => x ^ (n + 1) := by fun_prop
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  refine ⟨f0, ?_, ?_⟩
  · simpa using (small 0).mul f0
  · simpa using (small 1).mul f0

lemma vanish_infinity (hv : 0 < v) (hh : 0 < h) : Vanish atTop v h := by
  have u : Tendsto (fun x => (lo v h x) ^ 2) atTop atTop := by
    have := (tendsto_pow_atTop (α := ℝ) two_ne_zero).comp (tendsto_neg_atBot_atTop.comp (lo_infinity hv hh).1)
    exact this.congr fun x => by simp [Function.comp]
  -- `x` is at most `(2 / v)² α²` far out
  have big : ∀ᶠ x in atTop, 1 < x ∧ x ≤ 4 / v ^ 2 * (lo v h x) ^ 2 := by
    filter_upwards [eventually_gt_atTop (max 1 (2 * h / v))] with x hx
    have x1 := (le_max_left _ _).trans_lt hx
    have x0 : 0 < x := by linarith
    have x2 := (le_max_right _ _).trans_lt hx
    refine ⟨x1, ?_⟩
    rw [div_lt_iff₀ hv] at x2
    unfold lo
    rw [div_pow, sq_sqrt x0.le, ← mul_div_assoc, le_div_iff₀ x0, div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    have : (v * x / 2) ^ 2 ≤ (v * x - h) ^ 2 := pow_le_pow_left₀ (by positivity) (by linarith) 2
    nlinarith
  have f2 : Tendsto (fun x => x ^ 2 * pasDens v h x) atTop (𝓝 0) := by
    have h1 := (phi_far u 2).const_mul (h * (4 / v ^ 2) ^ 2)
    rw [mul_zero] at h1
    refine squeeze_zero' ?_ ?_ h1
    · filter_upwards [big] with x hx
      have := pasDens_pos (v := v) hh (by linarith [hx.1] : 0 < x); positivity
    · filter_upwards [big] with x hx
      obtain ⟨x1, hx2⟩ := hx
      have x0 : 0 < x := by linarith
      have s : 1 ≤ √x := by rw [one_le_sqrt]; exact x1.le
      have hp := normal.phi_pos (lo v h x)
      have e1 : 1 / (x * √x) ≤ 1 := by rw [div_le_one (by positivity)]; nlinarith
      have e2 : x ^ 2 ≤ (4 / v ^ 2 * (lo v h x) ^ 2) ^ 2 := pow_le_pow_left₀ x0.le hx2 2
      calc x ^ 2 * pasDens v h x = h * (x ^ 2 * (1 / (x * √x))) * normal.phi (lo v h x) := by unfold pasDens; ring
        _ ≤ h * ((4 / v ^ 2 * (lo v h x) ^ 2) ^ 2 * 1) * normal.phi (lo v h x) := by gcongr
        _ = _ := by ring
  have out : ∀ᶠ x in atTop, 0 ≤ pasDens v h x ∧ pasDens v h x ≤ x ^ 2 * pasDens v h x ∧ x * pasDens v h x ≤ x ^ 2 * pasDens v h x ∧ 0 ≤ x * pasDens v h x := by
    filter_upwards [eventually_gt_atTop 1] with x hx
    have p := (pasDens_pos (v := v) hh (by linarith : 0 < x)).le
    exact ⟨p, le_mul_of_one_le_left p (by nlinarith), mul_le_mul_of_nonneg_right (by nlinarith) p, by positivity⟩
  exact ⟨squeeze_zero' (out.mono fun x hx => hx.1) (out.mono fun x hx => hx.2.1) f2, squeeze_zero' (out.mono fun x hx => hx.2.2.2) (out.mono fun x hx => hx.2.2.1) f2, f2⟩

/-- At the age 0 all five are 0. -/
theorem at_zero (hh : 0 < h) : Tendsto (pas v h) (𝓝[>] 0) (𝓝 0) ∧ Tendsto (pasUp v h) (𝓝[>] 0) (𝓝 0) ∧ Tendsto (pasDown v h) (𝓝[>] 0) (𝓝 0) ∧ Tendsto (pasUp2 v h) (𝓝[>] 0) (𝓝 0) ∧ Tendsto (pasDown2 v h) (𝓝[>] 0) (𝓝 0) := by
  obtain ⟨f0, f1, f2⟩ := vanish_zero (v := v) hh
  have p : Tendsto (direct v h) (𝓝[>] 0) (𝓝 0) := tendsto_S_top.comp (lo_zero hh).1
  have q : Tendsto (turned v h) (𝓝[>] 0) (𝓝 0) := lim_to ((tendsto_S_top.comp (lo_zero (v := v) hh).2).const_mul (exp (2 * v * h))) (by ring)
  have a1 : Tendsto (pas v h) (𝓝[>] 0) (𝓝 0) := lim_to (p.add q) (by ring)
  have a2 : Tendsto (pasUp v h) (𝓝[>] 0) (𝓝 0) := lim_to ((p.sub q).const_mul (h / v)) (by ring)
  have a3 : Tendsto (pasDown v h) (𝓝[>] 0) (𝓝 0) := lim_to ((((f1.const_mul 2).add a1).add (a2.const_mul (v ^ 2))).div_const (h ^ 2)) (by ring)
  have a4 : Tendsto (pasUp2 v h) (𝓝[>] 0) (𝓝 0) := lim_to (((a2.add (a1.const_mul (h ^ 2))).sub (f2.const_mul 2)).div_const (v ^ 2)) (by ring)
  have a5 : Tendsto (pasDown2 v h) (𝓝[>] 0) (𝓝 0) := lim_to ((((f0.const_mul 2).add (a3.const_mul 3)).add (a1.const_mul (v ^ 2))).div_const (h ^ 2)) (by ring)
  exact ⟨a1, a2, a3, a4, a5⟩

/-- Over all ages: the chance 1, the mean `h / v`, and the others. -/
theorem at_infinity (hv : 0 < v) (hh : 0 < h) : Tendsto (pas v h) atTop (𝓝 1) ∧ Tendsto (pasUp v h) atTop (𝓝 (h / v)) ∧ Tendsto (pasDown v h) atTop (𝓝 ((1 + v * h) / h ^ 2)) ∧ Tendsto (pasUp2 v h) atTop (𝓝 ((h / v + h ^ 2) / v ^ 2)) ∧
    Tendsto (pasDown2 v h) atTop (𝓝 ((3 * ((1 + v * h) / h ^ 2) + v ^ 2) / h ^ 2)) := by
  obtain ⟨f0, f1, f2⟩ := vanish_infinity hv hh
  have p : Tendsto (direct v h) atTop (𝓝 1) := tendsto_S_bot.comp (lo_infinity hv hh).1
  have q : Tendsto (turned v h) atTop (𝓝 0) := lim_to ((tendsto_S_top.comp (lo_infinity hv hh).2).const_mul (exp (2 * v * h))) (by ring)
  have a1 : Tendsto (pas v h) atTop (𝓝 1) := lim_to (p.add q) (by ring)
  have a2 : Tendsto (pasUp v h) atTop (𝓝 (h / v)) := lim_to ((p.sub q).const_mul (h / v)) (by ring)
  have a3 : Tendsto (pasDown v h) atTop (𝓝 ((1 + v * h) / h ^ 2)) := lim_to ((((f1.const_mul 2).add a1).add (a2.const_mul (v ^ 2))).div_const (h ^ 2)) (by field_simp; ring)
  have a4 : Tendsto (pasUp2 v h) atTop (𝓝 ((h / v + h ^ 2) / v ^ 2)) := lim_to (((a2.add (a1.const_mul (h ^ 2))).sub (f2.const_mul 2)).div_const (v ^ 2)) (by ring)
  have a5 : Tendsto (pasDown2 v h) atTop (𝓝 ((3 * ((1 + v * h) / h ^ 2) + v ^ 2) / h ^ 2)) := lim_to ((((f0.const_mul 2).add (a3.const_mul 3)).add (a1.const_mul (v ^ 2))).div_const (h ^ 2)) (by ring)
  exact ⟨a1, a2, a3, a4, a5⟩

/-! ## In `v` and `h` -/

/-- How a chance `F`, with the integrals `M` of `x f`, `K` of `f / x`, `M2` of `x² f` and `K2` of `f / x²`, moves with `v` and `h`: as `∂ log f / ∂v = h - v x` and `∂ log f / ∂h = v - h / x + 1 / h`. -/
def Flows (F M K M2 K2 : ℝ → ℝ → ℝ) : Prop := ∀ (p q : ℝ → ℝ) (a b t : ℝ), HasDerivAt p a t → HasDerivAt q b t → 0 < p t → 0 < q t →
  HasDerivAt (fun t => F (p t) (q t)) (a * (q t * F (p t) (q t) - p t * M (p t) (q t)) + b * (p t * F (p t) (q t) + F (p t) (q t) / q t - q t * K (p t) (q t))) t ∧
  HasDerivAt (fun t => M (p t) (q t)) (a * (q t * M (p t) (q t) - p t * M2 (p t) (q t)) + b * (p t * M (p t) (q t) + M (p t) (q t) / q t - q t * F (p t) (q t))) t ∧
  HasDerivAt (fun t => K (p t) (q t)) (a * (q t * K (p t) (q t) - p t * F (p t) (q t)) + b * (p t * K (p t) (q t) + K (p t) (q t) / q t - q t * K2 (p t) (q t))) t

lemma Flows.sub {F M K M2 K2 F' M' K' M2' K2' : ℝ → ℝ → ℝ} (h1 : Flows F M K M2 K2) (h2 : Flows F' M' K' M2' K2') :
    Flows (fun v h => F v h - F' v h) (fun v h => M v h - M' v h) (fun v h => K v h - K' v h) (fun v h => M2 v h - M2' v h) (fun v h => K2 v h - K2' v h) := by
  intro p q a b t hp hq h0 h0'
  obtain ⟨a1, a2, a3⟩ := h1 p q a b t hp hq h0 h0'
  obtain ⟨b1, b2, b3⟩ := h2 p q a b t hp hq h0 h0'
  exact ⟨(a1.sub b1).congr_deriv (by ring), (a2.sub b2).congr_deriv (by ring), (a3.sub b3).congr_deriv (by ring)⟩

/-- At the age 0. -/
lemma flows_zero : Flows (fun _ _ => 0) (fun _ _ => 0) (fun _ _ => 0) (fun _ _ => 0) (fun _ _ => 0) := by
  intro p q a b t _ _ _ _
  exact ⟨(hasDerivAt_const t (0 : ℝ)).congr_deriv (by ring), (hasDerivAt_const t (0 : ℝ)).congr_deriv (by ring), (hasDerivAt_const t (0 : ℝ)).congr_deriv (by ring)⟩

/-- Over all ages. -/
lemma flows_infinity : Flows (fun _ _ => 1) (fun v h => h / v) (fun v h => (1 + v * h) / h ^ 2) (fun v h => (h / v + h ^ 2) / v ^ 2) (fun v h => (3 * ((1 + v * h) / h ^ 2) + v ^ 2) / h ^ 2) := by
  intro p q a b t hp hq h0 h0'
  have p0 := h0.ne'
  have q0 := h0'.ne'
  refine ⟨(hasDerivAt_const t (1 : ℝ)).congr_deriv ?_, (hq.div hp p0).congr_deriv ?_, (((hp.mul hq).const_add 1).div (hq.pow 2) (pow_ne_zero 2 q0)).congr_deriv ?_⟩
  · field_simp; ring
  · field_simp; ring
  · simp only [Pi.pow_apply, Pi.mul_apply]; push_cast; field_simp; ring

/-- Up to an age `x`. -/
theorem flows_age (hx : 0 < x) : Flows (fun v h => pas v h x) (fun v h => pasUp v h x) (fun v h => pasDown v h x) (fun v h => pasUp2 v h x) (fun v h => pasDown2 v h x) := by
  intro p q a b t hp hq h0 h0'
  have p0 := h0.ne'
  have q0 := h0'.ne'
  obtain ⟨y, y0, rfl⟩ : ∃ y : ℝ, 0 < y ∧ x = y ^ 2 := ⟨√x, sqrt_pos.2 hx, (sq_sqrt hx.le).symm⟩
  have e : √(y ^ 2) = y := sqrt_sq y0.le
  set E := normal.phi (lo (p t) (q t) (y ^ 2)) with hE
  have dlo : HasDerivAt (fun t => lo (p t) (q t) (y ^ 2)) ((b - a * y ^ 2) / √(y ^ 2)) t := (hq.sub (hp.mul_const (y ^ 2))).div_const _
  have dhi : HasDerivAt (fun t => hi (p t) (q t) (y ^ 2)) ((b + a * y ^ 2) / √(y ^ 2)) t := (hq.add (hp.mul_const (y ^ 2))).div_const _
  have dd : HasDerivAt (fun t => direct (p t) (q t) (y ^ 2)) (-(E * ((b - a * y ^ 2) / √(y ^ 2)))) t := ((hasDerivAt_S _).comp t dlo).congr_deriv (by ring)
  have dt : HasDerivAt (fun t => turned (p t) (q t) (y ^ 2)) (2 * (a * q t + p t * b) * turned (p t) (q t) (y ^ 2) - E * ((b + a * y ^ 2) / √(y ^ 2))) t := by
    have h1 : HasDerivAt (fun t => exp (2 * p t * q t)) (exp (2 * p t * q t) * (2 * a * q t + 2 * p t * b)) t := ((hp.const_mul 2).mul hq).exp
    refine (h1.mul ((hasDerivAt_S _).comp t dhi)).congr_deriv ?_
    rw [hE, ← reflect hx]; unfold turned; simp only [Function.comp]; ring
  have de : HasDerivAt (fun t => normal.phi (lo (p t) (q t) (y ^ 2))) (E * -(lo (p t) (q t) (y ^ 2)) * ((b - a * y ^ 2) / √(y ^ 2))) t := (normal.hasDerivAt_phi _).comp t dlo
  have dn : HasDerivAt (fun t => pasDens (p t) (q t) (y ^ 2)) (pasDens (p t) (q t) (y ^ 2) * (a * (q t - p t * y ^ 2) + b * (p t - q t / y ^ 2 + 1 / q t))) t := by
    refine ((hq.div_const (y ^ 2 * √(y ^ 2))).mul de).congr_deriv ?_
    change b / (y ^ 2 * √(y ^ 2)) * E + q t / (y ^ 2 * √(y ^ 2)) * (E * -((q t - p t * y ^ 2) / √(y ^ 2)) * ((b - a * y ^ 2) / √(y ^ 2))) = q t / (y ^ 2 * √(y ^ 2)) * E * (a * (q t - p t * y ^ 2) + b * (p t - q t / y ^ 2 + 1 / q t))
    rw [e]; field_simp; ring
  set P := direct (p t) (q t) (y ^ 2) with hP
  set Q := turned (p t) (q t) (y ^ 2) with hQ
  have ed : pasDens (p t) (q t) (y ^ 2) = q t / (y ^ 2 * √(y ^ 2)) * E := rfl
  have a1 : HasDerivAt (fun t => pas (p t) (q t) (y ^ 2)) (2 * (a * q t + p t * b) * Q - 2 * E * (b / √(y ^ 2))) t := (dd.add dt).congr_deriv (by rw [e]; field_simp; ring)
  have a2 : HasDerivAt (fun t => pasUp (p t) (q t) (y ^ 2)) ((b * p t - q t * a) / p t ^ 2 * (P - Q) + q t / p t * (2 * E * (a * √(y ^ 2)) - 2 * (a * q t + p t * b) * Q)) t := by
    refine ((hq.div hp p0).mul (dd.sub dt)).congr_deriv ?_
    simp only [Pi.sub_apply, Pi.div_apply, ← hP, ← hQ, e]; field_simp; ring
  refine ⟨a1.congr_deriv ?_, a2.congr_deriv ?_, ?_⟩
  · simp only [pas, pasUp, pasDown, ed, ← hP, ← hQ, e]; field_simp; ring
  · simp only [pas, pasUp, pasUp2, ed, ← hP, ← hQ, e]; field_simp; ring
  · refine (((((dn.const_mul (y ^ 2)).const_mul 2).add a1).add ((hp.pow 2).mul a2)).div (hq.pow 2) (pow_ne_zero 2 q0)).congr_deriv ?_
    simp only [pas, pasUp, pasDown, pasDown2, ed, ← hP, ← hQ, Pi.pow_apply, Pi.add_apply, Pi.mul_apply, e]; push_cast; field_simp; ring

end Surpyval.GammaBetaGompertzPassage

#print axioms Surpyval.GammaBetaGompertzPassage.slope_age
#print axioms Surpyval.GammaBetaGompertzPassage.flows_age
