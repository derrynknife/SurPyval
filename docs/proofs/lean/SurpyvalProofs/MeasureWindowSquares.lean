import Mathlib

/-!
# When there is a best answer by least squares for units seen through windows

Theorem 35, part 1, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for the two-parameter Weibull, with the chance of failure
`F x = 1 - exp (-(x / α) ^ β)`. A plotted point `i` has an age `x i`, a weight `w i` above 0, a plotted chance `p i` from 0 to 1, and a window `(a i, b i]` with
`0 ≤ a i < x i < b i`. Here `a i = 0` is a window without a start (on the page's log scale its start is at minus infinity), and `b i = ⊤`, infinity, one without an end.
The points are numbered by any finite set. The law's chance at `i` is given the window, `(F (x i) - F (a i)) / (F (b i) - F (a i))` with `F ⊤ = 1` (`given`).
The measure is `S (α, β) = Σ w i (given i - p i) ^ 2` (`squares`), to be made small.

* `IsLimitLaw` lists the limit laws of the page, on the scale of the ages: the steps; the even hazard on the log scale, `1 - (a / x) ^ l` over `1 - (a / b) ^ l`, with
  `0 ≤ l ≤ ∞`; and the power law.
* `closure_members`: the list is exactly right. The laws that Weibulls come as near to as one likes, at the points, are the Weibulls themselves and these, and no others.
* `window_least_iff_no_worse` (Theorem 35, part 1): there is a best answer if and only if some Weibull is no worse than every limit law.
* `lowest_exists`: of the Weibulls and the limit laws together one is always the lowest.
* `none_of_limit`: a limit law that is better than every Weibull leaves no best answer.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowSquares

set_option linter.unusedSectionVars false

/-- The chance `1 - exp (-t)` of a failure while the cumulative hazard grows by `t`. -/
noncomputable def gone (t : ℝ) : ℝ := 1 - exp (-t)

/-- A Weibull's chance of failure by the age `x`, with the scale `α` and the shape `β`. -/
noncomputable def weibull (α β x : ℝ) : ℝ := 1 - exp (-(x / α) ^ β)

/-- The same by the end `b` of a window. A window without an end has `b = ⊤` (infinity), by which every unit fails. -/
noncomputable def weibullBy (α β : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (b : ℝ) => weibull α β b

/-- The chance of failure by the age `x` given the window `(a, b]`: `(F x - F a) / (F b - F a)`. -/
noncomputable def given (α β a x : ℝ) (b : WithTop ℝ) : ℝ := (weibull α β x - weibull α β a) / (weibullBy α β b - weibull α β a)

section One

variable {α β a x : ℝ} {b : WithTop ℝ}

lemma weibullBy_top : weibullBy α β ⊤ = 1 := rfl
lemma weibullBy_coe (b : ℝ) : weibullBy α β b = weibull α β b := rfl

lemma gone_pos {t : ℝ} (h : 0 < t) : 0 < gone t := by
  rw [gone, sub_pos]; exact exp_lt_one_iff.mpr (neg_lt_zero.mpr h)

lemma gone_nonneg {t : ℝ} (h : 0 ≤ t) : 0 ≤ gone t := by
  rw [gone, sub_nonneg]; exact exp_le_one_iff.mpr (neg_nonpos.mpr h)

lemma gone_lt_one (t : ℝ) : gone t < 1 := by rw [gone]; linarith [exp_pos (-t)]

lemma gone_mono {s t : ℝ} (h : s ≤ t) : gone s ≤ gone t := by
  rw [gone, gone]; linarith [exp_le_exp.mpr (neg_le_neg h)]

lemma gone_le (t : ℝ) : gone t ≤ t := by rw [gone]; linarith [add_one_le_exp (-t)]

/-- `1 - exp (-t) ≥ t / (1 + t)`. -/
lemma le_gone {t : ℝ} (h : 0 ≤ t) : t / (1 + t) ≤ gone t := by
  have k : exp (-t) ≤ 1 / (1 + t) := by
    rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by linarith) (by linarith [add_one_le_exp t])
  have : t / (1 + t) = 1 - 1 / (1 + t) := by field_simp; ring
  rw [gone]; linarith

/-- `gone` is concave, and 0 at 0. -/
lemma concave_gone {D E : ℝ} (h0 : 0 ≤ D) (h : D ≤ E) (hE : 0 < E) : D / E * gone E ≤ gone D := by
  have k := convexOn_exp.2 (mem_univ (-E)) (mem_univ 0) (div_nonneg h0 hE.le) (sub_nonneg.mpr ((div_le_one hE).mpr h)) (add_sub_cancel _ _)
  have e : (D / E) • -E + (1 - D / E) • (0 : ℝ) = -D := by simp only [smul_eq_mul]; field_simp; ring
  rw [e, smul_eq_mul, smul_eq_mul, exp_zero, mul_one] at k
  rw [gone, gone]; linarith

lemma gone_continuous : Continuous gone := by unfold gone; fun_prop

lemma gone_zero : gone 0 = 0 := by simp [gone]

/-- The cumulative hazard between two ages. -/
lemma hazard_eq (hα : 0 < α) (ha : 0 ≤ a) (hx : 0 ≤ x) : (x / α) ^ β - (a / α) ^ β = α ^ (-β) * (x ^ β - a ^ β) := by
  rw [div_rpow hx hα.le, div_rpow ha hα.le, rpow_neg hα.le]
  have := (rpow_pos_of_pos hα β).ne'
  field_simp

lemma hazard_pos (hα : 0 < α) (hβ : 0 < β) (ha : 0 ≤ a) (hx : a < x) : 0 < (x / α) ^ β - (a / α) ^ β :=
  sub_pos.mpr (rpow_lt_rpow (div_nonneg ha hα.le) ((div_lt_div_iff_of_pos_right hα).mpr hx) hβ)

lemma given_top : given α β a x ⊤ = gone ((x / α) ^ β - (a / α) ^ β) := by
  have e : exp (-((x / α) ^ β - (a / α) ^ β)) = exp (-(x / α) ^ β) / exp (-(a / α) ^ β) := by rw [← exp_sub]; congr 1; ring
  have h := (exp_pos (-(a / α) ^ β)).ne'
  rw [given, weibullBy_top, weibull, weibull, gone, e]
  field_simp
  ring

lemma given_coe (b : ℝ) : given α β a x b = gone ((x / α) ^ β - (a / α) ^ β) / gone ((b / α) ^ β - (a / α) ^ β) := by
  have e : ∀ x, gone ((x / α) ^ β - (a / α) ^ β) = (weibull α β x - weibull α β a) / exp (-(a / α) ^ β) := fun x => by
    have k : exp (-((x / α) ^ β - (a / α) ^ β)) = exp (-(x / α) ^ β) / exp (-(a / α) ^ β) := by rw [← exp_sub]; congr 1; ring
    have h := (exp_pos (-(a / α) ^ β)).ne'
    rw [weibull, weibull, gone, k]
    field_simp
    ring
  rw [e, e, given, weibullBy_coe]
  exact (div_div_div_cancel_right₀ (exp_pos _).ne' _ _).symm

/-- The chance given the window is that without its end, or more. -/
lemma gone_le_given (hα : 0 < α) (hβ : 0 < β) (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) : gone ((x / α) ^ β - (a / α) ^ β) ≤ given α β a x b := by
  have d := hazard_pos hα hβ ha hx
  induction b using WithTop.recTopCoe with
  | top => rw [given_top]
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    rw [given_coe]
    exact le_div_self (gone_nonneg d.le) (gone_pos (hazard_pos hα hβ ha (hx.trans hb))) (gone_lt_one _).le

lemma given_mem (hα : 0 < α) (hβ : 0 < β) (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) : given α β a x b ∈ Ioo (0 : ℝ) 1 := by
  refine ⟨(gone_pos (hazard_pos hα hβ ha hx)).trans_le (gone_le_given hα hβ ha hx hb), ?_⟩
  induction b using WithTop.recTopCoe with
  | top => rw [given_top]; exact gone_lt_one _
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    rw [given_coe, div_lt_one (gone_pos (hazard_pos hα hβ ha (hx.trans hb))), gone, gone]
    have := rpow_lt_rpow (div_nonneg (ha.trans hx.le) hα.le) ((div_lt_div_iff_of_pos_right hα).mpr hb) hβ
    have := exp_lt_exp.mpr (neg_lt_neg (sub_lt_sub_right this ((a / α) ^ β)))
    linarith

end One

/-! ## The limit laws -/

/-- A step at the age `t`: the chance 0 before it, `q` at it, and 1 after it. -/
noncomputable def step (t q x : ℝ) : ℝ := if x < t then 0 else if x = t then q else 1

/-- The even hazard on the log scale, `H = l log x` with `0 < l < ∞`: the chance `(1 - (a / x) ^ l) / (1 - (a / b) ^ l)`, and `1 - (a / x) ^ l` without an end.
(For a point without a start, `a = 0`, it is 1: `evenHazard_start`.) -/
noncomputable def evenHazard (l a x : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1 - (a / x) ^ l
  | (b : ℝ) => (1 - (a / x) ^ l) / (1 - (a / b) ^ l)

lemma evenHazard_start {l : ℝ} (hl : 0 < l) (x : ℝ) (b : WithTop ℝ) : evenHazard l 0 x b = 1 := by
  induction b using WithTop.recTopCoe with
  | top => simp [evenHazard, zero_rpow hl.ne']
  | coe b => simp [evenHazard, zero_rpow hl.ne']

/-- The even hazard with `l = 0`: the chance `log (x / a) / log (b / a)`, and 0 without an end. For a point without a start (`a = 0`) it is 1 if it has an end, and `q`
if it has none: the page's `1 - exp (-h)`, one number for all of them. -/
noncomputable def evenZero (q a x : ℝ) : WithTop ℝ → ℝ
  | ⊤ => if a = 0 then q else 0
  | (b : ℝ) => if a = 0 then 1 else log (x / a) / log (b / a)

/-- The power law: the chance `(x ^ β - a ^ β) / (b ^ β - a ^ β)`, and 0 without an end. -/
noncomputable def powerLaw (β a x : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (b : ℝ) => (x ^ β - a ^ β) / (b ^ β - a ^ β)

/-! ## What one chance tends to -/

section Tends

variable {Ω : Type*} {l : Filter Ω} {α β : Ω → ℝ} {a x : ℝ} {b : WithTop ℝ}

lemma gone_div_tends : Tendsto (fun t => gone t / t) (𝓝[≠] 0) (𝓝 1) := by
  have d : HasDerivAt gone 1 0 := by
    have := ((hasDerivAt_id (0 : ℝ)).neg.exp).const_sub 1
    refine this.congr_deriv ?_
    simp
  have := d.tendsto_slope_zero
  refine this.congr fun t => ?_
  simp [gone_zero, div_eq_inv_mul]

/-- Of small hazards the chances are as the hazards. -/
lemma ratio_tends {D E : Ω → ℝ} {r : ℝ} (hD : Tendsto D l (𝓝 0)) (hE : Tendsto E l (𝓝 0)) (D0 : ∀ᶠ ω in l, D ω ≠ 0) (E0 : ∀ᶠ ω in l, E ω ≠ 0)
    (h : Tendsto (fun ω => D ω / E ω) l (𝓝 r)) : Tendsto (fun ω => gone (D ω) / gone (E ω)) l (𝓝 r) := by
  have t1 := gone_div_tends.comp (tendsto_nhdsWithin_iff.mpr ⟨hD, D0⟩)
  have t2 := gone_div_tends.comp (tendsto_nhdsWithin_iff.mpr ⟨hE, E0⟩)
  have t := (t1.mul h).div t2 one_ne_zero
  simp only [one_mul, div_one] at t
  refine t.congr' ?_
  filter_upwards [D0, E0] with ω h1 h2
  simp only [Function.comp, Pi.div_apply]
  have : gone (E ω) ≠ 0 := by
    intro h
    rw [gone, sub_eq_zero, eq_comm, exp_eq_one_iff] at h
    exact h2 (neg_eq_zero.mp h)
  field_simp

lemma gone_top : Tendsto gone atTop (𝓝 1) := by
  have := (tendsto_exp_neg_atTop_nhds_zero).const_sub 1
  rwa [sub_zero] at this

variable (hp : ∀ᶠ ω in l, 0 < α ω ∧ 0 < β ω) (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b)
include hp ha hx hb

/-- Where the hazard goes to infinity the chance goes to 1. -/
lemma tends_one (h : Tendsto (fun ω => (x / α ω) ^ β ω - (a / α ω) ^ β ω) l atTop) : Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 1) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (gone_top.comp h) tendsto_const_nhds ?_ ?_
  · filter_upwards [hp] with ω h; exact gone_le_given h.1 h.2 ha hx hb
  · filter_upwards [hp] with ω h; exact (given_mem h.1 h.2 ha hx hb).2.le

/-- Members with limits above 0 for both parameters tend to a member. -/
lemma tends_member {α₀ β₀ : ℝ} (h1 : Tendsto α l (𝓝 α₀)) (h2 : Tendsto β l (𝓝 β₀)) (hα : 0 < α₀) (hβ : 0 < β₀) :
    Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 (given α₀ β₀ a x b)) := by
  have t : ∀ y : ℝ, Tendsto (fun ω => (y / α ω) ^ β ω) l (𝓝 ((y / α₀) ^ β₀)) := fun y => (tendsto_const_nhds.div h1 hα.ne').rpow h2 (Or.inr hβ)
  induction b using WithTop.recTopCoe with
  | top => simp only [given_top]; exact (gone_continuous.tendsto _).comp ((t x).sub (t a))
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    simp only [given_coe]
    exact ((gone_continuous.tendsto _).comp ((t x).sub (t a))).div ((gone_continuous.tendsto _).comp ((t b).sub (t a))) (gone_pos (hazard_pos hα hβ ha
      (hx.trans hb))).ne'

/-- A shape with a limit above 0 and a scale that goes to infinity: the power law. -/
lemma tends_power {β₀ : ℝ} (h1 : Tendsto α l atTop) (h2 : Tendsto β l (𝓝 β₀)) (hβ : 0 < β₀) :
    Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 (powerLaw β₀ a x b)) := by
  have t : ∀ y : ℝ, Tendsto (fun ω => (y / α ω) ^ β ω) l (𝓝 0) := fun y => by
    have := (h1.const_div_atTop y).rpow h2 (Or.inr hβ)
    rwa [zero_rpow hβ.ne'] at this
  have d : ∀ y : ℝ, Tendsto (fun ω => (y / α ω) ^ β ω - (a / α ω) ^ β ω) l (𝓝 0) := fun y => by
    have := (t y).sub (t a); rwa [sub_zero] at this
  induction b using WithTop.recTopCoe with
  | top =>
    simp only [given_top, powerLaw]
    have := (gone_continuous.tendsto 0).comp (d x)
    rwa [gone_zero] at this
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    simp only [given_coe, powerLaw]
    refine ratio_tends (d x) (d b) ?_ ?_ ?_
    · filter_upwards [hp] with ω h; exact (hazard_pos h.1 h.2 ha hx).ne'
    · filter_upwards [hp] with ω h; exact (hazard_pos h.1 h.2 ha (hx.trans hb)).ne'
    · have s : ∀ y : ℝ, Tendsto (fun ω => y ^ β ω) l (𝓝 (y ^ β₀)) := fun y => tendsto_const_nhds.rpow h2 (Or.inr hβ)
      have hne : b ^ β₀ - a ^ β₀ ≠ 0 := (sub_pos.mpr (rpow_lt_rpow ha (hx.trans hb) hβ)).ne'
      refine (((s x).sub (s a)).div ((s b).sub (s a)) hne).congr' ?_
      filter_upwards [hp] with ω h
      rw [Pi.div_apply, hazard_eq h.1 ha (ha.trans hx.le), hazard_eq h.1 ha (ha.trans (hx.trans hb).le)]
      exact (mul_div_mul_left _ _ (rpow_pos_of_pos h.1 _).ne').symm

/-- A shape with a limit above 0 and a scale that goes to 0: every unit fails at once. -/
lemma tends_at_once {β₀ : ℝ} (h1 : Tendsto α l (𝓝 0)) (h2 : Tendsto β l (𝓝 β₀)) (hβ : 0 < β₀) : Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 1) := by
  refine tends_one hp ha hx hb ?_
  have s : ∀ y : ℝ, Tendsto (fun ω => y ^ β ω) l (𝓝 (y ^ β₀)) := fun y => tendsto_const_nhds.rpow h2 (Or.inr hβ)
  have c : Tendsto (fun ω => α ω ^ (-β ω)) l atTop := by
    have k : Tendsto (fun ω => -log (α ω) * β ω) l atTop := by
      refine Tendsto.atTop_mul_pos hβ (tendsto_neg_atBot_atTop.comp ?_) h2
      exact tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨h1, hp.mono fun ω h => h.1⟩)
    refine (tendsto_exp_atTop.comp k).congr' ?_
    filter_upwards [hp] with ω h
    rw [rpow_def_of_pos h.1, Function.comp]; congr 1; ring
  have hne : 0 < x ^ β₀ - a ^ β₀ := sub_pos.mpr (rpow_lt_rpow ha hx hβ)
  refine (c.atTop_mul_pos hne ((s x).sub (s a))).congr' ?_
  filter_upwards [hp] with ω h
  exact (hazard_eq h.1 ha (ha.trans hx.le)).symm

/-- The chance given the window is at least the share of the hazard: `gone` is concave. -/
lemma share_le_given : ∀ᶠ ω in l, ∀ c : ℝ, b = c → (x ^ β ω - a ^ β ω) / (c ^ β ω - a ^ β ω) ≤ given (α ω) (β ω) a x b := by
  filter_upwards [hp] with ω h c hc
  subst hc
  have hb := WithTop.coe_lt_coe.mp hb
  have hE := hazard_pos h.1 h.2 ha (hx.trans hb)
  have hD := hazard_pos h.1 h.2 ha hx
  rw [given_coe]
  have e : (x ^ β ω - a ^ β ω) / (c ^ β ω - a ^ β ω) = ((x / α ω) ^ β ω - (a / α ω) ^ β ω) / ((c / α ω) ^ β ω - (a / α ω) ^ β ω) := by
    rw [hazard_eq h.1 ha (ha.trans hx.le), hazard_eq h.1 ha (ha.trans (hx.trans hb).le)]
    exact (mul_div_mul_left _ _ (rpow_pos_of_pos h.1 _).ne').symm
  rw [e, le_div_iff₀ (gone_pos hE)]
  refine concave_gone hD.le ?_ hE
  exact sub_le_sub_right (rpow_le_rpow (div_nonneg (ha.trans hx.le) h.1.le) ((div_le_div_iff_of_pos_right h.1).mpr hb.le) h.2.le) _

omit hp ha hx hb in
lemma hazard_split {α β a x : ℝ} (hx : 0 < x) (hα : 0 < α) (ha : 0 ≤ a) : (x / α) ^ β - (a / α) ^ β = (x / α) ^ β * (1 - (a / x) ^ β) := by
  rw [mul_sub, mul_one, ← mul_rpow (div_nonneg hx.le hα.le) (div_nonneg ha hx.le)]
  congr 2
  have := hx.ne'
  field_simp

omit hp hb in
lemma rest_tends (h0 : Tendsto β l atTop) : Tendsto (fun ω => 1 - (a / x) ^ β ω) l (𝓝 1) := by
  have hx0 : 0 < x := ha.trans_lt hx
  have := ((tendsto_rpow_atTop_of_base_lt_one (a / x) (by linarith [div_nonneg ha hx0.le]) ((div_lt_one hx0).mpr hx)).comp h0).const_sub 1
  rwa [sub_zero] at this

omit hp ha hx hb in
lemma slope_tends (h0 : Tendsto β l (𝓝 0)) (hp : ∀ᶠ ω in l, 0 < β ω) {u v : ℝ} (hu : 0 < u) (hv : 0 < v) :
    Tendsto (fun ω => (v ^ β ω - u ^ β ω) / β ω) l (𝓝 (log (v / u))) := by
  have one : ∀ {y : ℝ}, 0 < y → Tendsto (fun ω => (y ^ β ω - 1) / β ω) l (𝓝 (log y)) := fun {y} hy => by
    have d := (hasStrictDerivAt_const_rpow hy 0).hasDerivAt.tendsto_slope_zero
    rw [rpow_zero, one_mul] at d
    refine (d.comp (tendsto_nhdsWithin_iff.mpr ⟨h0, hp.mono fun ω h => h.ne'⟩)).congr fun ω => ?_
    simp [div_eq_inv_mul]
  rw [log_div hv.ne' hu.ne']
  refine ((one hv).sub (one hu)).congr fun ω => ?_
  ring

/-- A shape that goes to 0, with `β α ^ (-β)` going to infinity: every unit fails at once. -/
lemma tends_even_top (h0 : Tendsto β l (𝓝 0)) (h1 : Tendsto (fun ω => β ω * α ω ^ (-β ω)) l atTop) : Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 1) := by
  refine tends_one hp ha hx hb ?_
  have hx0 : 0 < x := ha.trans_lt hx
  have pb : ∀ᶠ ω in l, 0 < β ω := hp.mono fun ω h => h.2
  rcases ha.eq_or_lt with rfl | ha'
  · have t : Tendsto (fun ω => β ω * α ω ^ (-β ω) * (x ^ β ω * (β ω)⁻¹)) l atTop := by
      refine h1.atTop_mul_atTop₀ ?_
      refine Tendsto.pos_mul_atTop one_pos ?_ (tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨h0, pb⟩))
      have := (tendsto_const_nhds (x := x)).rpow h0 (Or.inl hx0.ne')
      rwa [rpow_zero] at this
    refine t.congr' ?_
    filter_upwards [hp] with ω h
    rw [hazard_eq h.1 le_rfl hx0.le, zero_rpow h.2.ne']
    have := h.2.ne'
    field_simp
    ring
  · refine (h1.atTop_mul_pos (log_pos ((one_lt_div ha').mpr hx)) (slope_tends h0 pb ha' hx0)).congr' ?_
    filter_upwards [hp] with ω h
    rw [hazard_eq h.1 ha hx0.le]
    have := h.2.ne'
    field_simp

/-- A shape that goes to 0, with `β α ^ (-β)` going to `l₀` above 0: the even hazard. -/
lemma tends_even {l₀ : ℝ} (hl : 0 < l₀) (h0 : Tendsto β l (𝓝 0)) (h1 : Tendsto (fun ω => β ω * α ω ^ (-β ω)) l (𝓝 l₀)) :
    Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 (evenHazard l₀ a x b)) := by
  have hx0 : 0 < x := ha.trans_lt hx
  have pb : ∀ᶠ ω in l, 0 < β ω := hp.mono fun ω h => h.2
  rcases ha.eq_or_lt with rfl | ha'
  · rw [evenHazard_start hl]
    refine tends_one hp le_rfl hx hb ?_
    have t : Tendsto (fun ω => β ω * α ω ^ (-β ω) * (x ^ β ω * (β ω)⁻¹)) l atTop := by
      refine h1.pos_mul_atTop hl ?_
      refine Tendsto.pos_mul_atTop one_pos ?_ (tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨h0, pb⟩))
      have := (tendsto_const_nhds (x := x)).rpow h0 (Or.inl hx0.ne')
      rwa [rpow_zero] at this
    refine t.congr' ?_
    filter_upwards [hp] with ω h
    rw [hazard_eq h.1 le_rfl hx0.le, zero_rpow h.2.ne']
    have := h.2.ne'
    field_simp
    ring
  · have t : ∀ {y : ℝ}, 0 < y → Tendsto (fun ω => (y / α ω) ^ β ω - (a / α ω) ^ β ω) l (𝓝 (l₀ * log (y / a))) := fun {y} hy => by
      refine (h1.mul (slope_tends h0 pb ha' hy)).congr' ?_
      filter_upwards [hp] with ω h
      rw [hazard_eq h.1 ha hy.le]
      have := h.2.ne'
      field_simp
    have e : ∀ {y : ℝ}, 0 < y → gone (l₀ * log (y / a)) = 1 - (a / y) ^ l₀ := fun {y} hy => by
      rw [gone, rpow_def_of_pos (div_pos ha' hy), ← inv_div a y, log_inv]; congr 2; ring
    induction b using WithTop.recTopCoe with
    | top =>
      simp only [given_top, evenHazard]
      rw [← e hx0]; exact (gone_continuous.tendsto _).comp (t hx0)
    | coe b =>
      have hb := WithTop.coe_lt_coe.mp hb
      simp only [given_coe, evenHazard]
      rw [← e hx0, ← e (hx0.trans hb)]
      exact ((gone_continuous.tendsto _).comp (t hx0)).div ((gone_continuous.tendsto _).comp (t (hx0.trans hb)))
        (gone_pos (mul_pos hl (log_pos ((one_lt_div ha').mpr (hx.trans hb))))).ne'

/-- A shape that goes to 0, with `β α ^ (-β)` going to 0. The points without a start and an end have the chance to which `1 - exp (-α ^ (-β))` tends. -/
lemma tends_evenZero {q : ℝ} (h0 : Tendsto β l (𝓝 0)) (h1 : Tendsto (fun ω => β ω * α ω ^ (-β ω)) l (𝓝 0))
    (h2 : (∃ η, q = gone η ∧ Tendsto (fun ω => α ω ^ (-β ω)) l (𝓝 η)) ∨ (q = 1 ∧ Tendsto (fun ω => α ω ^ (-β ω)) l atTop)) :
    Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 (evenZero q a x b)) := by
  have hx0 : 0 < x := ha.trans_lt hx
  have pb : ∀ᶠ ω in l, 0 < β ω := hp.mono fun ω h => h.2
  have px : ∀ {y : ℝ}, 0 < y → Tendsto (fun ω => y ^ β ω) l (𝓝 1) := fun {y} hy => by
    have := (tendsto_const_nhds (x := y)).rpow h0 (Or.inl hy.ne')
    rwa [rpow_zero] at this
  rcases ha.eq_or_lt with rfl | ha'
  · induction b using WithTop.recTopCoe with
    | top =>
      have e : ∀ᶠ ω in l, gone (α ω ^ (-β ω) * x ^ β ω) = given (α ω) (β ω) 0 x ⊤ := by
        filter_upwards [hp] with ω h
        rw [given_top, hazard_eq h.1 le_rfl hx0.le, zero_rpow h.2.ne', sub_zero]
      refine Tendsto.congr' e ?_
      simp only [evenZero, ite_true]
      rcases h2 with ⟨η, rfl, h2⟩ | ⟨rfl, h2⟩
      · have := h2.mul (px hx0)
        rw [mul_one] at this
        exact (gone_continuous.tendsto _).comp this
      · exact gone_top.comp (h2.atTop_mul_pos one_pos (px hx0))
    | coe b =>
      have hb' := WithTop.coe_lt_coe.mp hb
      simp only [evenZero, ite_true]
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (g := fun ω => (x ^ β ω - 0 ^ β ω) / (b ^ β ω - 0 ^ β ω)) ?_ tendsto_const_nhds ?_ ?_
      · have := (px hx0).div (px (hx0.trans hb')) one_ne_zero
        rw [div_one] at this
        refine this.congr' ?_
        filter_upwards [hp] with ω h
        simp [zero_rpow h.2.ne']
      · filter_upwards [share_le_given hp le_rfl hx hb] with ω h; exact h b rfl
      · filter_upwards [hp] with ω h; exact (given_mem h.1 h.2 le_rfl hx hb).2.le
  · have t : ∀ {y : ℝ}, 0 < y → Tendsto (fun ω => (y / α ω) ^ β ω - (a / α ω) ^ β ω) l (𝓝 0) := fun {y} hy => by
      have := h1.mul (slope_tends h0 pb ha' hy)
      rw [zero_mul] at this
      refine this.congr' ?_
      filter_upwards [hp] with ω h
      rw [hazard_eq h.1 ha hy.le]
      have := h.2.ne'
      field_simp
    induction b using WithTop.recTopCoe with
    | top =>
      simp only [given_top, evenZero, ite_eq_right ha'.ne']
      have := (gone_continuous.tendsto 0).comp (t hx0)
      rwa [gone_zero] at this
    | coe b =>
      have hb' := WithTop.coe_lt_coe.mp hb
      have hb0 := hx0.trans hb'
      simp only [given_coe, evenZero, ite_eq_right ha'.ne']
      refine ratio_tends (t hx0) (t hb0) ?_ ?_ ?_
      · filter_upwards [hp] with ω h; exact (hazard_pos h.1 h.2 ha hx).ne'
      · filter_upwards [hp] with ω h; exact (hazard_pos h.1 h.2 ha (hx.trans hb')).ne'
      · refine ((slope_tends h0 pb ha' hx0).div (slope_tends h0 pb ha' hb0) (log_pos ((one_lt_div ha').mpr (hx.trans hb'))).ne').congr' ?_
        filter_upwards [hp] with ω h
        rw [Pi.div_apply, hazard_eq h.1 ha hx0.le, hazard_eq h.1 ha hb0.le, div_div_div_cancel_right₀ h.2.ne']
        exact (mul_div_mul_left _ _ (rpow_pos_of_pos h.1 _).ne').symm

omit hb in
/-- A shape that goes to infinity, and a scale that stays below the age: the hazard goes to infinity. -/
lemma hazard_up {r : ℝ} (h0 : Tendsto β l atTop) (hr : 1 < r) (h1 : ∀ᶠ ω in l, r ≤ x / α ω) : Tendsto (fun ω => (x / α ω) ^ β ω - (a / α ω) ^ β ω) l atTop := by
  have hx0 : 0 < x := ha.trans_lt hx
  have t1 : Tendsto (fun ω => (x / α ω) ^ β ω) l atTop := by
    refine tendsto_atTop_mono' l ?_ ((tendsto_rpow_atTop_of_base_gt_one _ hr).comp h0)
    filter_upwards [hp, h1] with ω h h'
    exact rpow_le_rpow (by linarith) h' h.2.le
  refine (t1.atTop_mul_pos one_pos (rest_tends ha hx h0)).congr' ?_
  filter_upwards [hp] with ω h using (hazard_split hx0 h.1 ha).symm

lemma tends_above {r : ℝ} (h0 : Tendsto β l atTop) (hr : 1 < r) (h1 : ∀ᶠ ω in l, r ≤ x / α ω) : Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 1) :=
  tends_one hp ha hx hb (hazard_up hp ha hx h0 hr h1)

/-- A shape that goes to infinity, and a scale that goes to the age: the chance `q` to which that of failing by the age goes. -/
lemma tends_at {q : ℝ} (h0 : Tendsto β l atTop) (h1 : Tendsto α l (𝓝 x))
    (h2 : (∃ η, q = gone η ∧ Tendsto (fun ω => (x / α ω) ^ β ω) l (𝓝 η)) ∨ (q = 1 ∧ Tendsto (fun ω => (x / α ω) ^ β ω) l atTop)) :
    Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 q) := by
  have hx0 : 0 < x := ha.trans_lt hx
  have t : Tendsto (fun ω => gone ((x / α ω) ^ β ω - (a / α ω) ^ β ω)) l (𝓝 q) := by
    have e : ∀ᶠ ω in l, gone ((x / α ω) ^ β ω * (1 - (a / x) ^ β ω)) = gone ((x / α ω) ^ β ω - (a / α ω) ^ β ω) := by
      filter_upwards [hp] with ω h using by rw [hazard_split hx0 h.1 ha]
    refine Tendsto.congr' e ?_
    rcases h2 with ⟨η, rfl, h2⟩ | ⟨rfl, h2⟩
    · have := h2.mul (rest_tends ha hx h0)
      rw [mul_one] at this
      exact (gone_continuous.tendsto _).comp this
    · exact gone_top.comp (h2.atTop_mul_pos one_pos (rest_tends ha hx h0))
  induction b using WithTop.recTopCoe with
  | top => simpa only [given_top] using t
  | coe b =>
    have hb' := WithTop.coe_lt_coe.mp hb
    simp only [given_coe]
    have far : ∀ᶠ ω in l, (1 + b / x) / 2 ≤ b / α ω :=
      ((tendsto_const_nhds (x := b)).div h1 hx0.ne').eventually (le_mem_nhds (by linarith [(one_lt_div hx0).mpr hb']))
    have := t.div (gone_top.comp (hazard_up hp ha (hx.trans hb') h0 (by linarith [(one_lt_div hx0).mpr hb']) far)) one_ne_zero
    rwa [div_one] at this

/-- A shape that goes to infinity, and a scale that stays above the age: the chance goes to 0. -/
lemma tends_below {r : ℝ} (h0 : Tendsto β l atTop) (r0 : 0 < r) (hr : r < 1) (h1 : ∀ᶠ ω in l, x / α ω ≤ r) :
    Tendsto (fun ω => given (α ω) (β ω) a x b) l (𝓝 0) := by
  have hx0 : 0 < x := ha.trans_lt hx
  have t1 : Tendsto (fun ω => (x / α ω) ^ β ω) l (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ((tendsto_rpow_atTop_of_base_lt_one r (by linarith) hr).comp h0) ?_ ?_
    · filter_upwards [hp] with ω h; exact rpow_nonneg (div_nonneg hx0.le h.1.le) _
    · filter_upwards [hp, h1] with ω h h'
      exact rpow_le_rpow (div_nonneg hx0.le h.1.le) h' h.2.le
  have dle : ∀ᶠ ω in l, (x / α ω) ^ β ω - (a / α ω) ^ β ω ≤ (x / α ω) ^ β ω := by
    filter_upwards [hp] with ω h; linarith [rpow_nonneg (div_nonneg ha h.1.le) (β ω)]
  have low : ∀ᶠ ω in l, 0 ≤ given (α ω) (β ω) a x b := by filter_upwards [hp] with ω h; exact (given_mem h.1 h.2 ha hx hb).1.le
  induction b using WithTop.recTopCoe with
  | top =>
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds t1 low ?_
    filter_upwards [dle] with ω h
    rw [given_top]; exact (gone_le _).trans h
  | coe b =>
    have hb' := WithTop.coe_lt_coe.mp hb
    have hb0 := hx0.trans hb'
    have t2 : Tendsto (fun ω => ((x / b) ^ β ω - (a / b) ^ β ω) / (1 - (a / b) ^ β ω)) l (𝓝 0) := by
      have pw : ∀ y, 0 ≤ y → y < b → Tendsto (fun ω => (y / b) ^ β ω) l (𝓝 0) := fun y hy hyb =>
        (tendsto_rpow_atTop_of_base_lt_one (y / b) (by linarith [div_nonneg hy hb0.le]) ((div_lt_one hb0).mpr hyb)).comp h0
      have pa := pw a ha (hx.trans hb')
      have := ((pw x hx0.le hb').sub pa).div (pa.const_sub 1) (by norm_num)
      rwa [sub_zero, sub_zero, div_one] at this
    have t := t2.add t1
    rw [add_zero] at t
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds t low ?_
    filter_upwards [hp, dle] with ω h hd
    have hE := hazard_pos h.1 h.2 ha (hx.trans hb')
    have hD := hazard_pos h.1 h.2 ha hx
    rw [given_coe]
    have e : ((x / b) ^ β ω - (a / b) ^ β ω) / (1 - (a / b) ^ β ω) = ((x / α ω) ^ β ω - (a / α ω) ^ β ω) / ((b / α ω) ^ β ω - (a / α ω) ^ β ω) := by
      rw [hazard_eq h.1 ha hx0.le, hazard_eq h.1 ha hb0.le, mul_div_mul_left _ _ (rpow_pos_of_pos h.1 _).ne', div_rpow hx0.le hb0.le, div_rpow ha hb0.le]
      have := (rpow_pos_of_pos hb0 (β ω)).ne'
      rw [← sub_div, one_sub_div this, div_div_div_cancel_right₀ this]
    rw [e]
    set D := (x / α ω) ^ β ω - (a / α ω) ^ β ω
    set E := (b / α ω) ^ β ω - (a / α ω) ^ β ω
    have k : gone D / gone E ≤ D / (E / (1 + E)) := div_le_div₀ hD.le (gone_le D) (div_pos hE (by linarith)) (le_gone hE.le)
    have k2 : D / (E / (1 + E)) = D / E + D := by field_simp
    linarith

end Tends

/-! ## The points -/

variable {ι : Type*} [Fintype ι]

/-- What the plotted points are: the age `x i`, inside its window `(a i, b i]` and before the end of it, the plotted chance `p i`, and the weight `w i`. A point without
a start has `a i = 0`, and one without an end `b i = ⊤`. Nothing is asked of their order, and points can share an age. -/
structure Points (w p a x : ι → ℝ) (b : ι → WithTop ℝ) : Prop where
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1
  start : ∀ i, 0 ≤ a i
  after : ∀ i, a i < x i
  before : ∀ i, (x i : WithTop ℝ) < b i

/-- The sum of the squares of the distances of the chances `F i` from the plotted ones. -/
noncomputable def off (w p F : ι → ℝ) : ℝ := ∑ i, w i * (F i - p i) ^ 2

/-- The Weibull's chances at the points, each given its window. -/
noncomputable def chances (a x : ι → ℝ) (b : ι → WithTop ℝ) (α β : ℝ) : ι → ℝ := fun i => given α β (a i) (x i) (b i)

/-- The measure `S (α, β)`, to be made small. -/
noncomputable def squares (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (α β : ℝ) : ℝ := ∑ i, w i * (given α β (a i) (x i) (b i) - p i) ^ 2

/-- A best answer: no Weibull has a smaller sum of squares. -/
def IsLeast (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (α β : ℝ) : Prop := 0 < α ∧ 0 < β ∧ ∀ α' β', 0 < α' → 0 < β' → squares w p a x b α β ≤ squares w p a x b α' β'

/-- **The limit laws of Theorem 35, part 1**, by their chances at the points.

* `zero` and `one`: 0 at every age, and 1 at every age (the step at an age after all of them, or before; the even hazard with an infinite `l`);
* `step`: 0 before an age `t`, one number `q` from 0 to 1 at it, and 1 after it;
* `even`: the even hazard on the log scale with `0 < l < ∞`;
* `evenZero`: the same with `l = 0`, and one number `q = 1 - exp (-h)`, `0 ≤ h ≤ ∞`, for all points with neither a start nor an end;
* `power`: the power law with `0 < β < ∞`. -/
inductive IsLimitLaw (a x : ι → ℝ) (b : ι → WithTop ℝ) : (ι → ℝ) → Prop
  | zero : IsLimitLaw a x b fun _ => 0
  | one : IsLimitLaw a x b fun _ => 1
  | step {t q : ℝ} (ht : 0 < t) (hq : q ∈ Icc (0 : ℝ) 1) : IsLimitLaw a x b fun i => step t q (x i)
  | even {l : ℝ} (hl : 0 < l) : IsLimitLaw a x b fun i => evenHazard l (a i) (x i) (b i)
  | evenZero {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1) : IsLimitLaw a x b fun i => evenZero q (a i) (x i) (b i)
  | power {β : ℝ} (hβ : 0 < β) : IsLimitLaw a x b fun i => powerLaw β (a i) (x i) (b i)

/-- The Weibulls, by their chances at the points. -/
def members (a x : ι → ℝ) (b : ι → WithTop ℝ) : Set (ι → ℝ) := {F | ∃ α β, 0 < α ∧ 0 < β ∧ F = chances a x b α β}

variable {w p a x : ι → ℝ} {b : ι → WithTop ℝ}

lemma off_continuous : Continuous (off w p) := by unfold off; fun_prop

/-! ## The limits of Weibulls are the limit laws -/

/-- On an ultrafilter a number above 0 goes to 0, to a number above 0, or to infinity. -/
lemma ends {Ω : Type*} (U : Ultrafilter Ω) {f : Ω → ℝ} (h : ∀ᶠ ω in U, 0 < f ω) :
    Tendsto f U (𝓝 0) ∨ (∃ r, 0 < r ∧ Tendsto f U (𝓝 r)) ∨ Tendsto f U atTop := by
  by_cases hM : ∃ M, ∀ᶠ ω in U, f ω ≤ M
  · obtain ⟨M, hM⟩ := hM
    obtain ⟨r, hr, k⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := M)).ultrafilter_le_nhds (U.map f) (by
      rw [le_principal_iff]
      change ∀ᶠ ω in U, f ω ∈ Icc 0 M
      filter_upwards [h, hM] with ω h1 h2 using ⟨h1.le, h2⟩)
    rcases hr.1.eq_or_lt with rfl | h0
    · exact Or.inl k
    · exact Or.inr (Or.inl ⟨r, h0, k⟩)
  · push Not at hM
    refine Or.inr (Or.inr (tendsto_atTop.mpr fun M => ?_))
    filter_upwards [hM M] with ω h using h.le

/-- What a family of Weibulls tends to is a Weibull or a limit law. -/
lemma limit_is (hs : Points w p a x b) (U : Ultrafilter (ℝ × ℝ)) (hU : ∀ᶠ θ : ℝ × ℝ in U, 0 < θ.1 ∧ 0 < θ.2) :
    ∃ L, (L ∈ members a x b ∨ IsLimitLaw a x b L) ∧ Tendsto (fun θ : ℝ × ℝ => chances a x b θ.1 θ.2) U (𝓝 L) := by
  have h0 := hs.start
  have h1 := hs.after
  have h2 := hs.before
  have px : ∀ i, 0 < x i := fun i => (h0 i).trans_lt (h1 i)
  rcases ends U (hU.mono fun θ h => h.2) with hβ | ⟨β₀, pβ, hβ⟩ | hβ
  · -- the shape goes to 0
    have pc : ∀ᶠ θ : ℝ × ℝ in U, 0 < θ.1 ^ (-θ.2) := hU.mono fun θ h => rpow_pos_of_pos h.1 _
    rcases ends U ((hU.and pc).mono fun θ h => mul_pos h.1.2 h.2) with hl | ⟨l₀, pl, hl⟩ | hl
    · rcases ends U pc with hc | ⟨η, pη, hc⟩ | hc
      · exact ⟨_, Or.inr (.evenZero (q := 0) (by norm_num)), tendsto_pi_nhds.mpr fun i => tends_evenZero hU (h0 i) (h1 i) (h2 i) hβ hl (Or.inl ⟨0, gone_zero.symm, hc⟩)⟩
      · exact ⟨_, Or.inr (.evenZero (q := gone η) ⟨gone_nonneg pη.le, (gone_lt_one η).le⟩),
          tendsto_pi_nhds.mpr fun i => tends_evenZero hU (h0 i) (h1 i) (h2 i) hβ hl (Or.inl ⟨η, rfl, hc⟩)⟩
      · exact ⟨_, Or.inr (.evenZero (q := 1) (by norm_num)), tendsto_pi_nhds.mpr fun i => tends_evenZero hU (h0 i) (h1 i) (h2 i) hβ hl (Or.inr ⟨rfl, hc⟩)⟩
    · exact ⟨_, Or.inr (.even pl), tendsto_pi_nhds.mpr fun i => tends_even hU (h0 i) (h1 i) (h2 i) pl hβ hl⟩
    · exact ⟨_, Or.inr .one, tendsto_pi_nhds.mpr fun i => tends_even_top hU (h0 i) (h1 i) (h2 i) hβ hl⟩
  · -- the shape goes to a number above 0
    rcases ends U (hU.mono fun θ h => h.1) with hα | ⟨α₀, pα, hα⟩ | hα
    · exact ⟨_, Or.inr .one, tendsto_pi_nhds.mpr fun i => tends_at_once hU (h0 i) (h1 i) (h2 i) hα hβ pβ⟩
    · exact ⟨_, Or.inl ⟨α₀, β₀, pα, pβ, rfl⟩, tendsto_pi_nhds.mpr fun i => tends_member hU (h0 i) (h1 i) (h2 i) hα hβ pα pβ⟩
    · exact ⟨_, Or.inr (.power pβ), tendsto_pi_nhds.mpr fun i => tends_power hU (h0 i) (h1 i) (h2 i) hα hβ pβ⟩
  · -- the shape goes to infinity
    rcases ends U (hU.mono fun θ h => h.1) with hα | ⟨t, pt, hα⟩ | hα
    · refine ⟨_, Or.inr .one, tendsto_pi_nhds.mpr fun i => tends_above hU (h0 i) (h1 i) (h2 i) hβ one_lt_two ?_⟩
      filter_upwards [hU, hα.eventually (gt_mem_nhds (half_pos (px i)))] with θ h h'
      rw [le_div_iff₀ h.1]; linarith
    · have ratio : ∀ i, Tendsto (fun θ : ℝ × ℝ => x i / θ.1) U (𝓝 (x i / t)) := fun i => tendsto_const_nhds.div hα pt.ne'
      have all : ∀ q : ℝ, ((∃ η, q = gone η ∧ Tendsto (fun θ : ℝ × ℝ => (t / θ.1) ^ θ.2) U (𝓝 η)) ∨ (q = 1 ∧ Tendsto (fun θ : ℝ × ℝ => (t / θ.1) ^ θ.2) U atTop)) →
          Tendsto (fun θ : ℝ × ℝ => chances a x b θ.1 θ.2) U (𝓝 fun i => step t q (x i)) := fun q hq => tendsto_pi_nhds.mpr fun i => by
        rcases lt_trichotomy (x i) t with h | h | h
        · rw [step, ite_eq_left h]
          have k := (div_lt_one pt).mpr h
          have k0 := div_pos (px i) pt
          exact tends_below hU (h0 i) (h1 i) (h2 i) hβ (r := (1 + x i / t) / 2) (by linarith) (by linarith) ((ratio i).eventually (ge_mem_nhds (by linarith)))
        · rw [step, ite_eq_right h.not_lt, ite_eq_left h]
          subst h
          exact tends_at hU (h0 i) (h1 i) (h2 i) hβ hα hq
        · rw [step, ite_eq_right h.not_gt, ite_eq_right h.ne']
          have k := (one_lt_div pt).mpr h
          exact tends_above hU (h0 i) (h1 i) (h2 i) hβ (r := (1 + x i / t) / 2) (by linarith) ((ratio i).eventually (le_mem_nhds (by linarith)))
      rcases ends U (hU.mono fun θ h => rpow_pos_of_pos (div_pos pt h.1) θ.2) with hc | ⟨η, pη, hc⟩ | hc
      · exact ⟨_, Or.inr (.step pt (by norm_num)), all 0 (Or.inl ⟨0, gone_zero.symm, hc⟩)⟩
      · exact ⟨_, Or.inr (.step pt ⟨gone_nonneg pη.le, (gone_lt_one η).le⟩), all (gone η) (Or.inl ⟨η, rfl, hc⟩)⟩
      · exact ⟨_, Or.inr (.step pt (by norm_num)), all 1 (Or.inr ⟨rfl, hc⟩)⟩
    · refine ⟨_, Or.inr .zero, tendsto_pi_nhds.mpr fun i => tends_below hU (h0 i) (h1 i) (h2 i) hβ (r := 1 / 2) (by norm_num) (by norm_num) ?_⟩
      filter_upwards [hU, hα.eventually_ge_atTop (2 * x i)] with θ h h'
      rw [div_le_iff₀ h.1]; linarith

/-- Laws that depend on a number `q`, and are limits of Weibulls for each `q` inside (0, 1), are so for `q = 0` and `q = 1` too. -/
lemma reached_ends {g : ℝ → ι → ℝ} (hg : Continuous g) (h : ∀ q ∈ Ioo (0 : ℝ) 1, g q ∈ closure (members a x b)) :
    ∀ q ∈ Icc (0 : ℝ) 1, g q ∈ closure (members a x b) := by
  have k := closure_minimal (t := {q | g q ∈ closure (members a x b)}) h (isClosed_closure.preimage hg)
  rwa [closure_Ioo zero_ne_one] at k

/-- Each number inside (0, 1) is some `1 - exp (-η)`. -/
lemma some_gone {q : ℝ} (hq : q ∈ Ioo (0 : ℝ) 1) : ∃ η, 0 < η ∧ q = gone η :=
  ⟨-log (1 - q), neg_pos.mpr (log_neg (by linarith [hq.2]) (by linarith [hq.1])), by rw [gone, neg_neg, exp_log (by linarith [hq.2])]; ring⟩

lemma reached (hs : Points w p a x b) {L : ι → ℝ} (hL : IsLimitLaw a x b L) : L ∈ closure (members a x b) := by
  have h0 := hs.start
  have h1 := hs.after
  have h2 := hs.before
  have px : ∀ i, 0 < x i := fun i => (h0 i).trans_lt (h1 i)
  have go : ∀ {l : Filter ℝ} [l.NeBot] {α β : ℝ → ℝ} {L : ι → ℝ}, (∀ᶠ ω in l, 0 < α ω ∧ 0 < β ω) →
      (∀ i, Tendsto (fun ω => given (α ω) (β ω) (a i) (x i) (b i)) l (𝓝 (L i))) → L ∈ closure (members a x b) := fun {l _ α β L} hp h =>
    mem_closure_of_tendsto (tendsto_pi_nhds.mpr h) (hp.mono fun ω hω => ⟨α ω, β ω, hω.1, hω.2, rfl⟩)
  have small : ∀ᶠ ω : ℝ in 𝓝[>] 0, 0 < ω := self_mem_nhdsWithin
  have t0 : Tendsto (fun ω : ℝ => ω) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have root : ∀ {c ω : ℝ}, 0 < c → 0 < ω → (c ^ (-1 / ω)) ^ (-ω) = c := fun {c ω} hc hω => by
    rw [← rpow_mul hc.le]; have := hω.ne'; rw [show -1 / ω * -ω = 1 by field_simp, rpow_one]
  cases hL with
  | zero =>
    have hp : ∀ᶠ ω : ℝ in atTop, 0 < ω ∧ 0 < ω := (eventually_gt_atTop 0).mono fun ω h => ⟨h, h⟩
    refine go hp fun i => tends_below hp (h0 i) (h1 i) (h2 i) tendsto_id (r := 1 / 2) (by norm_num) (by norm_num) ?_
    filter_upwards [hp, eventually_ge_atTop (2 * x i)] with ω h h'
    rw [div_le_iff₀ h.1]; linarith
  | one =>
    have hp : ∀ᶠ ω : ℝ in 𝓝[>] 0, 0 < ω ∧ (0 : ℝ) < 1 := small.mono fun ω h => ⟨h, one_pos⟩
    exact go (β := fun _ => 1) hp fun i => tends_at_once hp (h0 i) (h1 i) (h2 i) t0 tendsto_const_nhds one_pos
  | @step t q ht hq =>
    refine reached_ends (g := fun q i => step t q (x i)) (continuous_pi fun i => by unfold step; split_ifs <;> fun_prop) (fun q hq => ?_) q hq
    obtain ⟨η, pη, rfl⟩ := some_gone hq
    have hp : ∀ᶠ ω : ℝ in atTop, 0 < t * η ^ (-1 / ω) ∧ 0 < ω := (eventually_gt_atTop 0).mono fun ω h => ⟨mul_pos ht (rpow_pos_of_pos pη _), h⟩
    have tα : Tendsto (fun ω : ℝ => t * η ^ (-1 / ω)) atTop (𝓝 t) := by
      have := ((tendsto_const_nhds (x := η)).rpow (tendsto_id.const_div_atTop (-1 : ℝ)) (Or.inl pη.ne')).const_mul t
      rwa [rpow_zero, mul_one] at this
    have const : ∀ᶠ ω : ℝ in atTop, (t / (t * η ^ (-1 / ω))) ^ ω = η := by
      filter_upwards [hp] with ω h
      have e : t / (t * η ^ (-1 / ω)) = (η ^ (-1 / ω))⁻¹ := by have := ht.ne'; have := (rpow_pos_of_pos pη (-1 / ω)).ne'; field_simp
      rw [e, inv_rpow (rpow_nonneg pη.le _), ← rpow_neg (rpow_nonneg pη.le _), root pη h.2]
    have ratio : ∀ i, Tendsto (fun ω : ℝ => x i / (t * η ^ (-1 / ω))) atTop (𝓝 (x i / t)) := fun i => tendsto_const_nhds.div tα ht.ne'
    refine go hp fun i => ?_
    rcases lt_trichotomy (x i) t with h | h | h
    · rw [step, ite_eq_left h]
      have k := (div_lt_one ht).mpr h
      have k0 := div_pos (px i) ht
      exact tends_below hp (h0 i) (h1 i) (h2 i) tendsto_id (r := (1 + x i / t) / 2) (by linarith) (by linarith) ((ratio i).eventually (ge_mem_nhds (by linarith)))
    · rw [step, ite_eq_right h.not_lt, ite_eq_left h]
      subst h
      exact tends_at hp (h0 i) (h1 i) (h2 i) tendsto_id tα (Or.inl ⟨η, rfl, tendsto_const_nhds.congr' (const.mono fun _ h => h.symm)⟩)
    · rw [step, ite_eq_right h.not_gt, ite_eq_right h.ne']
      have k := (one_lt_div ht).mpr h
      exact tends_above hp (h0 i) (h1 i) (h2 i) tendsto_id (r := (1 + x i / t) / 2) (by linarith) ((ratio i).eventually (le_mem_nhds (by linarith)))
  | @even l₀ hl =>
    have hp : ∀ᶠ ω : ℝ in 𝓝[>] 0, 0 < (l₀ / ω) ^ (-1 / ω) ∧ 0 < ω := small.mono fun ω h => ⟨rpow_pos_of_pos (div_pos hl h) _, h⟩
    refine go hp fun i => tends_even hp (h0 i) (h1 i) (h2 i) hl t0 (tendsto_const_nhds.congr' ?_)
    filter_upwards [small] with ω h
    rw [root (div_pos hl h) h]; have := h.ne'; field_simp
  | @evenZero q hq =>
    refine reached_ends (g := fun q i => evenZero q (a i) (x i) (b i)) (continuous_pi fun i => ?_) (fun q hq => ?_) q hq
    · generalize b i = c
      induction c using WithTop.recTopCoe with
      | top => simp only [evenZero]; split_ifs <;> fun_prop
      | coe c => simp only [evenZero]; fun_prop
    · obtain ⟨η, pη, rfl⟩ := some_gone hq
      have hp : ∀ᶠ ω : ℝ in 𝓝[>] 0, 0 < η ^ (-1 / ω) ∧ 0 < ω := small.mono fun ω h => ⟨rpow_pos_of_pos pη _, h⟩
      refine go hp fun i => tends_evenZero hp (h0 i) (h1 i) (h2 i) t0 ?_ (Or.inl ⟨η, rfl, tendsto_const_nhds.congr' ?_⟩)
      · have := t0.mul_const η
        rw [zero_mul] at this
        refine this.congr' ?_
        filter_upwards [small] with ω h; rw [root pη h]
      · filter_upwards [small] with ω h; rw [root pη h]
  | @power β hβ =>
    have hp : ∀ᶠ ω : ℝ in atTop, 0 < ω ∧ 0 < β := (eventually_gt_atTop 0).mono fun ω h => ⟨h, hβ⟩
    exact go (β := fun _ => β) hp fun i => tends_power hp (h0 i) (h1 i) (h2 i) tendsto_id tendsto_const_nhds hβ

/-- **What the limits are.** The laws that Weibulls come as near to as one likes, by their chances at the points, are the Weibulls and the limit laws, all of these and
no others. -/
theorem closure_members (hs : Points w p a x b) : closure (members a x b) = members a x b ∪ {L | IsLimitLaw a x b L} := by
  refine Subset.antisymm (fun v hv => ?_) (union_subset subset_closure fun L hL => reached hs hL)
  have e : members a x b = (fun θ : ℝ × ℝ => chances a x b θ.1 θ.2) '' {θ | 0 < θ.1 ∧ 0 < θ.2} := by
    ext F
    constructor
    · rintro ⟨α, β, h1, h2, rfl⟩; exact ⟨(α, β), ⟨h1, h2⟩, rfl⟩
    · rintro ⟨θ, h, rfl⟩; exact ⟨θ.1, θ.2, h.1, h.2, rfl⟩
  rw [e, mem_closure_iff_clusterPt, ← map_principal] at hv
  obtain ⟨U, hU, t⟩ := mapClusterPt_iff_ultrafilter.mp hv
  obtain ⟨L, hL, t'⟩ := limit_is hs U (le_principal_iff.mp hU)
  rw [tendsto_nhds_unique t t']
  exact hL

lemma closure_compact (hs : Points w p a x b) : IsCompact (closure (members a x b)) := by
  refine isCompact_Icc.of_isClosed_subset isClosed_closure (closure_minimal (s := members a x b) (t := Icc (0 : ι → ℝ) 1) ?_ isClosed_Icc)
  rintro _ ⟨α, β, h1, h2, rfl⟩
  have k := fun i => given_mem h1 h2 (hs.start i) (hs.after i) (hs.before i)
  exact ⟨fun i => (k i).1.le, fun i => (k i).2.le⟩

/-- Of the Weibulls and the limit laws together one is always the lowest. -/
theorem lowest_exists (hs : Points w p a x b) :
    ∃ L, (L ∈ members a x b ∨ IsLimitLaw a x b L) ∧ ∀ L', (L' ∈ members a x b ∨ IsLimitLaw a x b L') → off w p L ≤ off w p L' := by
  obtain ⟨v, hv, hmin⟩ := (closure_compact hs).exists_isMinOn ⟨_, subset_closure ⟨1, 1, one_pos, one_pos, rfl⟩⟩ (off_continuous (w := w) (p := p)).continuousOn
  rw [closure_members hs] at hv hmin
  exact ⟨v, hv, fun L' h => hmin h⟩

/-- **Theorem 35, part 1, for the Weibull.** There is a best answer if and only if some Weibull is no worse than every limit law. -/
theorem window_least_iff_no_worse (hs : Points w p a x b) :
    (∃ α β, IsLeast w p a x b α β) ↔ ∃ α β, 0 < α ∧ 0 < β ∧ ∀ L, IsLimitLaw a x b L → squares w p a x b α β ≤ off w p L := by
  constructor
  · rintro ⟨α, β, h1, h2, h⟩
    refine ⟨α, β, h1, h2, fun L hL => ?_⟩
    have cl : IsClosed {F | squares w p a x b α β ≤ off w p F} := isClosed_le continuous_const off_continuous
    exact closure_minimal (s := members a x b) (by rintro _ ⟨α', β', h1', h2', rfl⟩; exact h α' β' h1' h2') cl (reached hs hL)
  · rintro ⟨α, β, h1, h2, h⟩
    obtain ⟨L, hL, low⟩ := lowest_exists (w := w) (p := p) hs
    have low' : ∀ α' β', 0 < α' → 0 < β' → off w p L ≤ squares w p a x b α' β' := fun α' β' h1' h2' => low _ (Or.inl ⟨α', β', h1', h2', rfl⟩)
    rcases hL with ⟨α₀, β₀, h1', h2', rfl⟩ | hL
    · exact ⟨α₀, β₀, h1', h2', low'⟩
    · exact ⟨α, β, h1, h2, fun α' β' h1' h2' => (h L hL).trans (low' α' β' h1' h2')⟩

/-- One limit law that is better than every Weibull leaves no best answer. -/
theorem none_of_limit (hs : Points w p a x b) {L : ι → ℝ} (hL : IsLimitLaw a x b L) (h : ∀ α β, 0 < α → 0 < β → off w p L < squares w p a x b α β) :
    ¬∃ α β, IsLeast w p a x b α β := by
  rw [window_least_iff_no_worse hs]
  rintro ⟨α, β, h1, h2, k⟩
  exact absurd (k L hL) (not_le.mpr (h α β h1 h2))

end Surpyval.MeasureWindowSquares

#print axioms Surpyval.MeasureWindowSquares.closure_members
#print axioms Surpyval.MeasureWindowSquares.lowest_exists
#print axioms Surpyval.MeasureWindowSquares.window_least_iff_no_worse
#print axioms Surpyval.MeasureWindowSquares.none_of_limit
