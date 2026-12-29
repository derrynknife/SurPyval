import SurpyvalProofs.TiltedMean

/-!
# One best answer for a hazard that grows as `exp (b t)`, for any time under watch

For the laws of `docs/proofs/weibull_direct_late.rst` whose hazard is `m exp (b t)` on some scale `t`: a Gumbel on the age, a Weibull on its log, a Gompertz. `μ` is the time under watch, each moment with the number of units under watch then, `r` the number of
failures and `g` their mean `t`. The log-likelihood is `score μ r g b m = r log m + r b g - m ∫ exp (b t)`, for the shapes `b` of an open interval `I`: all numbers for a Gompertz, those above 0 for a Gumbel.

* `score_best_iff`: `(b, m)` is the best answer exactly if the mean of `t` under the weights `exp (b t)` is `g`, and `m` is `r` over the integral. `score_best_strict`: every other one is lower.
* `score_top_iff`: the same of a *top*, a point with no higher one near it. So there is one peak at most, and it is the best answer.
* `score_lost`: what the likelihood can be above that of a shape that is off, from one look at it.

`LateMeasureSteps.lean` has the looks, the steps and the search.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.LateMeasure

/-- What is asked of the time under watch: the integrals are finite for the shapes of `I`, and it is not all at one moment. -/
structure Watched (μ : Measure ℝ) (I : Set ℝ) : Prop where
  isOpen : IsOpen I
  conv : Convex ℝ I
  int : ∀ b ∈ I, b ∈ interior (integrableExpSet (fun x : ℝ => x) μ)
  ne : μ ≠ 0
  var : ∀ c, ¬(fun x : ℝ => x) =ᵐ[μ] fun _ => c

/-- `F(b)`: the mean of `t` under the weights `exp (b t)`, less that of the failures. -/
noncomputable def off (μ : Measure ℝ) (g b : ℝ) : ℝ := tiltMean μ (fun x => x) b - g

/-- `∫ exp (b t)`. -/
noncomputable def whole (μ : Measure ℝ) (b : ℝ) : ℝ := tiltInt μ (fun x => x) 0 b

/-- The log-likelihood. -/
noncomputable def score (μ : Measure ℝ) (r g b m : ℝ) : ℝ := r * log m + r * (b * g) - m * whole μ b

/-- That of the shape `b` with its best `m`. -/
noncomputable def best (μ : Measure ℝ) (r g b : ℝ) : ℝ := r * log r - r + r * (b * g - log (whole μ b))

section

variable {μ : Measure ℝ} {I : Set ℝ} (H : Watched μ I) {r : ℝ} (hr : 0 < r) (g : ℝ)

include H

lemma whole_pos {b : ℝ} (hb : b ∈ I) : 0 < whole μ b := tiltInt_pos (H.int b hb) H.ne

lemma off_deriv {b : ℝ} (hb : b ∈ I) : HasDerivAt (off μ g) (tiltVar μ (fun x => x) b) b := (hasDeriv_tiltMean (H.int b hb) (whole_pos H hb)).sub_const g

lemma off_mono : StrictMonoOn (off μ g) I := by
  refine strictMonoOn_of_deriv_pos H.conv (fun b hb => (off_deriv H g hb).continuousAt.continuousWithinAt) fun b hb => ?_
  have hb := interior_subset hb
  rw [(off_deriv H g hb).deriv]
  exact tiltVar_pos (H.int b hb) (whole_pos H hb) H.var

lemma whole_deriv {b : ℝ} (hb : b ∈ I) : HasDerivAt (whole μ) (whole μ b * (off μ g b + g)) b := by
  refine (hasDeriv_tiltInt (H.int b hb) 0).congr_deriv ?_
  have := (whole_pos H hb).ne'
  unfold off tiltMean whole at *
  field_simp
  ring

lemma best_deriv {b : ℝ} (hb : b ∈ I) : HasDerivAt (best μ r g) (-(r * off μ g b)) b := by
  have p := (whole_pos H hb).ne'
  refine ((((hasDerivAt_id b).mul_const g).sub ((whole_deriv H g hb).log p)).const_mul r).const_add (r * log r - r) |>.congr_deriv ?_
  rw [mul_div_cancel_left₀ _ p]; ring

include hr

/-- At a given shape: `score` is highest at `m = r / whole`, and only there. -/
lemma score_le {b m : ℝ} (hb : b ∈ I) (hm : 0 < m) : score μ r g b m ≤ best μ r g b ∧ (score μ r g b m = best μ r g b → m = r / whole μ b) := by
  have p := whole_pos H hb
  set y := m * whole μ b with hy
  have y0 : 0 < y := mul_pos hm p
  have e : score μ r g b m = r * log y - y + r * (b * g - log (whole μ b)) := by unfold score; rw [hy, log_mul hm.ne' p.ne']; ring
  have e1 : r * log y = r * log r + r * log (y / r) := by rw [log_div y0.ne' hr.ne']; ring
  have e2 : r * (y / r - 1) = y - r := by field_simp
  rw [e]; unfold best
  refine ⟨?_, fun heq => ?_⟩
  · have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos y0 hr)) hr.le
    linarith
  · have : y = r := by
      by_contra hne
      have k := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos y0 hr) (by rw [Ne, div_eq_one_iff_eq hr.ne']; exact hne)) hr
      linarith
    rw [eq_div_iff p.ne']; exact this

omit hr in
lemma score_eq (hr : 0 < r) {b : ℝ} (hb : b ∈ I) : score μ r g b (r / whole μ b) = best μ r g b := by
  have p := whole_pos H hb
  unfold score best
  rw [div_mul_cancel₀ _ p.ne', log_div hr.ne' p.ne']; ring

/-- The likelihood of the best `m` is below each of its tangents. -/
lemma best_tangent {b c : ℝ} (hb : b ∈ I) (hc : c ∈ I) : best μ r g c ≤ best μ r g b - r * off μ g b * (c - b) := by
  have mono := (off_mono H g).monotoneOn
  set φ : ℝ → ℝ := fun x => best μ r g x + r * off μ g b * (x - b) with hφ
  have dφ : ∀ x ∈ I, HasDerivAt φ (r * (off μ g b - off μ g x)) x := fun x hx => by
    refine ((best_deriv H g hx).add (((hasDerivAt_id x).sub_const b).const_mul (r * off μ g b))).congr_deriv ?_
    ring
  have key : φ c ≤ φ b := by
    rcases le_total c b with hle | hle
    · have sub : Set.Icc c b ⊆ I := H.conv.ordConnected.out hc hb
      refine monotoneOn_of_deriv_nonneg (convex_Icc c b) (fun x hx => (dφ x (sub hx)).continuousAt.continuousWithinAt)
        (fun x hx => (dφ x (sub (interior_subset hx))).differentiableAt.differentiableWithinAt) (fun x hx => ?_) ⟨le_rfl, hle⟩ ⟨hle, le_rfl⟩ hle
      have hx := interior_subset hx
      rw [(dφ x (sub hx)).deriv]
      exact mul_nonneg hr.le (sub_nonneg.mpr (mono (sub hx) hb hx.2))
    · have sub : Set.Icc b c ⊆ I := H.conv.ordConnected.out hb hc
      refine antitoneOn_of_deriv_nonpos (convex_Icc b c) (fun x hx => (dφ x (sub hx)).continuousAt.continuousWithinAt)
        (fun x hx => (dφ x (sub (interior_subset hx))).differentiableAt.differentiableWithinAt) (fun x hx => ?_) ⟨le_rfl, hle⟩ ⟨hle, le_rfl⟩ hle
      have hx := interior_subset hx
      rw [(dφ x (sub hx)).deriv]
      exact mul_nonpos_of_nonneg_of_nonpos hr.le (sub_nonpos.mpr (mono hb (sub hx) hx.1))
  simp only [hφ, sub_self, mul_zero, add_zero] at key
  linarith

/-- Where the equations hold every other point is lower. -/
theorem score_best_strict {b : ℝ} (hb : b ∈ I) (h0 : off μ g b = 0) {b' m' : ℝ} (hb' : b' ∈ I) (hm' : 0 < m') (hne : ¬(b' = b ∧ m' = r / whole μ b)) :
    score μ r g b' m' < score μ r g b (r / whole μ b) := by
  rw [score_eq H g hr hb]
  obtain ⟨k1, k2⟩ := score_le H hr g hb' hm'
  by_cases e : b' = b
  · subst e
    exact lt_of_le_of_ne k1 fun h => hne ⟨rfl, k2 h⟩
  · refine k1.trans_lt ?_
    -- beyond the middle of the two it falls
    set c := (b + b') / 2 with hcd
    have hc : c ∈ I := by
      have := H.conv hb hb' (show (0:ℝ) ≤ 1 / 2 by norm_num) (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
      rwa [smul_eq_mul, smul_eq_mul, show 1 / 2 * b + 1 / 2 * b' = c by rw [hcd]; ring] at this
    have t1 := best_tangent H hr g hc hb'
    have t2 := best_tangent H hr g hb hc
    rw [h0, mul_zero, zero_mul, sub_zero] at t2
    have : 0 < off μ g c * (b' - c) := by
      rcases lt_or_gt_of_ne e with h | h
      · have := off_mono H g hc hb (show c < b by rw [hcd]; linarith)
        rw [h0] at this
        exact mul_pos_of_neg_of_neg this (by rw [hcd]; linarith)
      · have := off_mono H g hb hc (show b < c by rw [hcd]; linarith)
        rw [h0] at this
        exact mul_pos this (by rw [hcd]; linarith)
    have := mul_pos hr this
    linarith

/-- **A top is where the equations hold.** -/
theorem score_top_iff (b m : ℝ) : (b ∈ I ∧ 0 < m ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (b, m), score μ r g p.1 p.2 ≤ score μ r g b m) ↔ b ∈ I ∧ off μ g b = 0 ∧ m = r / whole μ b := by
  constructor
  · rintro ⟨hb, hm, top⟩
    have p := whole_pos H hb
    have l1 : IsLocalMax (fun m => score μ r g b m) m := by
      have c : Tendsto (fun m : ℝ => (b, m)) (𝓝 m) (𝓝 (b, m)) := (Continuous.prodMk_right b).tendsto m
      exact c.eventually top
    have l2 : IsLocalMax (fun b => score μ r g b m) b := by
      have c : Tendsto (fun b : ℝ => (b, m)) (𝓝 b) (𝓝 (b, m)) := (Continuous.prodMk_left m).tendsto b
      exact c.eventually top
    have d1 : HasDerivAt (fun m => score μ r g b m) (r * m⁻¹ - whole μ b) m := by
      refine ((((hasDerivAt_log hm.ne').const_mul r).add_const (r * (b * g))).sub ((hasDerivAt_id m).mul_const (whole μ b))).congr_deriv ?_
      ring
    have d2 : HasDerivAt (fun b => score μ r g b m) (r * g - m * (whole μ b * (off μ g b + g))) b := by
      refine ((((hasDerivAt_id b).mul_const g).const_mul r).const_add (r * log m) |>.sub ((whole_deriv H g hb).const_mul m)).congr_deriv ?_
      ring
    have e1 := l1.hasDerivAt_eq_zero d1
    have e2 := l2.hasDerivAt_eq_zero d2
    have em : m * whole μ b = r := by field_simp at e1; linarith
    refine ⟨hb, ?_, by rw [eq_div_iff p.ne']; exact em⟩
    have : r * off μ g b = 0 := by rw [← em] at e2 ⊢; linarith
    exact (mul_eq_zero.mp this).resolve_left hr.ne'
  · rintro ⟨hb, h0, rfl⟩
    refine ⟨hb, div_pos hr (whole_pos H hb), ?_⟩
    have c1 : ∀ᶠ p : ℝ × ℝ in 𝓝 (b, r / whole μ b), p.1 ∈ I := continuousAt_fst.eventually (H.isOpen.mem_nhds hb)
    have c2 : ∀ᶠ p : ℝ × ℝ in 𝓝 (b, r / whole μ b), 0 < p.2 := continuousAt_snd.eventually (lt_mem_nhds (div_pos hr (whole_pos H hb)))
    filter_upwards [c1, c2] with p h1 h2
    by_cases e : p.1 = b ∧ p.2 = r / whole μ b
    · rw [e.1, e.2]
    · exact (score_best_strict H hr g hb h0 h1 h2 e).le

/-- **The best answer.** -/
theorem score_best_iff (b m : ℝ) : (b ∈ I ∧ 0 < m ∧ ∀ b' ∈ I, ∀ m', 0 < m' → score μ r g b' m' ≤ score μ r g b m) ↔ b ∈ I ∧ off μ g b = 0 ∧ m = r / whole μ b := by
  constructor
  · rintro ⟨hb, hm, hbest⟩
    refine (score_top_iff H hr g b m).mp ⟨hb, hm, ?_⟩
    filter_upwards [continuousAt_fst.eventually (H.isOpen.mem_nhds hb), continuousAt_snd.eventually (lt_mem_nhds hm)] with p h1 h2
    exact hbest p.1 h1 p.2 h2
  · rintro ⟨hb, h0, rfl⟩
    refine ⟨hb, div_pos hr (whole_pos H hb), fun b' hb' m' hm' => ?_⟩
    by_cases e : b' = b ∧ m' = r / whole μ b
    · rw [e.1, e.2]
    · exact (score_best_strict H hr g hb h0 hb' hm' e).le

/-- **The likelihood that is lost**, if the root `c` of the equation is among the shapes: at most `r |F b| |c - b|`. -/
theorem score_lost_root {b c : ℝ} (hb : b ∈ I) (hc : c ∈ I) (h0 : off μ g c = 0) {b' m' : ℝ} (hb' : b' ∈ I) (hm' : 0 < m') :
    score μ r g b' m' ≤ score μ r g b (r / whole μ b) + r * |off μ g b| * |c - b| := by
  rw [score_eq H g hr hb]
  have t1 := best_tangent H hr g hc hb'
  rw [h0, mul_zero, zero_mul, sub_zero] at t1
  have t2 := best_tangent H hr g hb hc
  have : -(off μ g b * (c - b)) ≤ |off μ g b| * |c - b| := by rw [← abs_mul]; exact neg_le_abs _
  have := mul_le_mul_of_nonneg_left this hr.le
  linarith [(score_le H hr g hb' hm').1]

/-- And for the shapes above 0 if the root is 0 or below, where there is no best answer. -/
theorem score_lost_below (hI : I = Set.Ioi 0) {b c : ℝ} (hb : b ∈ I) (hc : c ≤ 0) (h0 : 0 ≤ off μ g b) {b' m' : ℝ} (hb' : b' ∈ I) (hm' : 0 < m') :
    score μ r g b' m' ≤ score μ r g b (r / whole μ b) + r * |off μ g b| * |c - b| := by
  rw [score_eq H g hr hb]
  have t1 := best_tangent H hr g hb hb'
  have hb0 : 0 < b := by rw [hI] at hb; exact hb
  have hb0' : 0 < b' := by rw [hI] at hb'; exact hb'
  have : -(off μ g b * (b' - b)) ≤ |off μ g b| * |c - b| := by
    rw [abs_of_nonneg h0, abs_of_nonpos (by linarith)]
    have := mul_le_mul_of_nonneg_left (show -(b' - b) ≤ -(c - b) by linarith) h0
    linarith
  have := mul_le_mul_of_nonneg_left this hr.le
  linarith [(score_le H hr g hb' hm').1]

end

end Surpyval.LateMeasure

#print axioms Surpyval.LateMeasure.score_best_strict
#print axioms Surpyval.LateMeasure.score_top_iff
#print axioms Surpyval.LateMeasure.score_best_iff
#print axioms Surpyval.LateMeasure.score_lost_root
#print axioms Surpyval.LateMeasure.score_lost_below
