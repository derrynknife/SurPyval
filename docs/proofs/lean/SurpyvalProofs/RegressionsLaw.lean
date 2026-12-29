import SurpyvalProofs.LogisticSolved
import SurpyvalProofs.NormalHazard
import SurpyvalProofs.NoWindows

/-!
# A law with a strictly log-concave density

`Law` is what `docs/proofs/regressions.rst` (and the page "Proofs That a Fit Has a Solution") uses of the law of `W`: a density `exp h` above 0 everywhere, with `h` smooth and strictly concave, whose area `F` goes from 0 to 1. The laws of the page are
`minLaw` (Weibull, Gumbel), `normalLaw` (LogNormal, Normal), `logisticLaw` (LogLogistic, Logistic) and `maxLaw` (GumbelLEV).

Lemma 1 of that page is `Law.logRange_strict` with `Law.strictConcave_logF` and `Law.strictConcave_logS`, and Lemma 2 is `Law.far_out`, `Law.F_far` and `Law.S_far`.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsLaw

/-- A law on the line with a density `exp h`, `h` strictly concave: its slope `h'` falls. `F` is the chance to be at most `w`. -/
structure Law where
  h : ℝ → ℝ
  h' : ℝ → ℝ
  F : ℝ → ℝ
  slope_h : ∀ w, HasDerivAt h (h' w) w
  falls : StrictAnti h'
  smooth : Continuous h'
  slope_F : ∀ w, HasDerivAt F (exp (h w)) w
  bot : Tendsto F atBot (𝓝 0)
  top : Tendsto F atTop (𝓝 1)

namespace Law

variable (L : Law)

/-! ## First facts -/

/-- The density. -/
noncomputable def f (w : ℝ) : ℝ := exp (L.h w)

lemma f_pos (w : ℝ) : 0 < L.f w := exp_pos _

lemma slope_f (w : ℝ) : HasDerivAt L.f (L.h' w * L.f w) w := by
  refine (L.slope_h w).exp.congr_deriv ?_
  rw [f, mul_comm]

lemma F_strictMono : StrictMono L.F := strictMono_of_deriv_pos fun w => by rw [(L.slope_F w).deriv]; exact exp_pos _

lemma F_pos (w : ℝ) : 0 < L.F w := by
  have h1 : 0 ≤ L.F (w - 1) := le_of_tendsto L.bot (by filter_upwards [eventually_le_atBot (w - 1)] with y hy using L.F_strictMono.monotone hy)
  exact h1.trans_lt (L.F_strictMono (by linarith))

lemma F_lt_one (w : ℝ) : L.F w < 1 := by
  have h1 : L.F (w + 1) ≤ 1 := ge_of_tendsto L.top (by filter_upwards [eventually_ge_atTop (w + 1)] with y hy using L.F_strictMono.monotone hy)
  exact (L.F_strictMono (by linarith)).trans_le h1

lemma continuous_F : Continuous L.F := continuous_iff_continuousAt.2 fun w => (L.slope_F w).continuousAt
lemma continuous_h : Continuous L.h := continuous_iff_continuousAt.2 fun w => (L.slope_h w).continuousAt
lemma continuous_f : Continuous L.f := L.continuous_h.rexp

lemma strictConcave_h : StrictConcaveOn ℝ univ L.h :=
  StrictAntiOn.strictConcaveOn_of_deriv convex_univ L.continuous_h.continuousOn (by
    have : deriv L.h = L.h' := funext fun w => (L.slope_h w).deriv
    rw [this]; exact L.falls.strictAntiOn _)

/-- `h` is below its tangents. -/
lemma h_tangent (w v : ℝ) : L.h v ≤ L.h w + L.h' w * (v - w) := by
  rcases lt_trichotomy v w with hv | rfl | hv
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope L.h L.h' hv L.continuous_h.continuousOn fun x _ => L.slope_h x
    have : L.h' w ≤ L.h' c := (L.falls hc.2).le
    rw [e, le_div_iff₀ (by linarith)] at this; linarith
  · simp
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope L.h L.h' hv L.continuous_h.continuousOn fun x _ => L.slope_h x
    have : L.h' c ≤ L.h' w := (L.falls hc.1).le
    rw [e, div_le_iff₀ (by linarith)] at this; linarith

/-! ## Lemma 2: far out -/

/-- The density falls somewhere, and rises somewhere: its area is finite. -/
lemma falls_somewhere : ∃ w, L.h' w < 0 := by
  by_contra hc
  push Not at hc
  have mono : Monotone L.h := monotone_of_deriv_nonneg (fun w => (L.slope_h w).differentiableAt) fun w => by rw [(L.slope_h w).deriv]; exact hc w
  have grow : ∀ w, 0 < w → L.F 0 + exp (L.h 0) * w ≤ L.F w := fun w hw => by
    obtain ⟨c, hc', e⟩ := exists_hasDerivAt_eq_slope L.F (fun w => exp (L.h w)) hw L.continuous_F.continuousOn fun x _ => L.slope_F x
    have : exp (L.h 0) ≤ exp (L.h c) := exp_le_exp.2 (mono hc'.1.le)
    rw [e, le_div_iff₀ (by linarith)] at this; linarith
  have p := exp_pos (L.h 0)
  have := grow (1 / exp (L.h 0)) (by positivity)
  rw [mul_one_div_cancel p.ne'] at this
  linarith [L.F_pos 0, L.F_lt_one (1 / exp (L.h 0))]

lemma rises_somewhere : ∃ w, 0 < L.h' w := by
  by_contra hc
  push Not at hc
  have anti : Antitone L.h := antitone_of_deriv_nonpos (fun w => (L.slope_h w).differentiableAt) fun w => by rw [(L.slope_h w).deriv]; exact hc w
  have grow : ∀ w, w < 0 → L.F w ≤ L.F 0 + exp (L.h 0) * w := fun w hw => by
    obtain ⟨c, hc', e⟩ := exists_hasDerivAt_eq_slope L.F (fun w => exp (L.h w)) hw L.continuous_F.continuousOn fun x _ => L.slope_F x
    have : exp (L.h 0) ≤ exp (L.h c) := exp_le_exp.2 (anti hc'.2.le)
    rw [e, le_div_iff₀ (by linarith)] at this; linarith
  have p := exp_pos (L.h 0)
  have := grow (-(1 / exp (L.h 0))) (by linarith [one_div_pos.2 p])
  rw [mul_neg, mul_one_div_cancel p.ne'] at this
  linarith [L.F_pos (-(1 / exp (L.h 0))), L.F_lt_one 0]

/-- **Lemma 2** of the page "Proofs That a Fit Has a Solution": the log of the density is below a constant less a multiple of `|w|`. -/
theorem far_out : ∃ A B : ℝ, 0 < B ∧ ∀ w, L.h w ≤ A - B * |w| := by
  obtain ⟨u, hu⟩ := L.falls_somewhere
  obtain ⟨v, hv⟩ := L.rises_somewhere
  set B := min (-L.h' u) (L.h' v) with hB
  have B0 : 0 < B := lt_min (by linarith) hv
  -- both tangents
  refine ⟨max (L.h u - L.h' u * u) (L.h v - L.h' v * v), B, B0, fun w => ?_⟩
  rcases le_total 0 w with hw | hw
  · have h1 := L.h_tangent u w
    have h2 : B ≤ -L.h' u := min_le_left _ _
    have h3 := le_max_left (L.h u - L.h' u * u) (L.h v - L.h' v * v)
    rw [abs_of_nonneg hw]; nlinarith
  · have h1 := L.h_tangent v w
    have h2 : B ≤ L.h' v := min_le_right _ _
    have h3 := le_max_right (L.h u - L.h' u * u) (L.h v - L.h' v * v)
    rw [abs_of_nonpos hw]; nlinarith

/-- **Lemma 2**: so is the log of the chance of a place beyond `w`, on either side. -/
theorem F_far : ∃ A B : ℝ, 0 < B ∧ (∀ w, L.h w ≤ A - B * |w|) ∧ (∀ w, log (L.F w) ≤ A - B * max (-w) 0) ∧ ∀ w, log (1 - L.F w) ≤ A - B * max w 0 := by
  obtain ⟨A, B, B0, hAB⟩ := L.far_out
  have low : ∀ w, L.F w ≤ exp A / B * exp (B * w) := fun w => by
    have d : ∀ x, HasDerivAt (fun x => exp A / B * exp (B * x) - L.F x) (exp A * exp (B * x) - exp (L.h x)) x := fun x => by
      have := ((((hasDerivAt_id x).const_mul B).exp).const_mul (exp A / B)).sub (L.slope_F x)
      refine this.congr_deriv ?_
      simp only [id, mul_one]; field_simp
    have mono : Monotone fun x => exp A / B * exp (B * x) - L.F x := monotone_of_deriv_nonneg (fun x => (d x).differentiableAt) fun x => by
      rw [(d x).deriv, ← exp_add, sub_nonneg, exp_le_exp]
      have := hAB x; have := neg_abs_le x; nlinarith
    have lim : Tendsto (fun x => exp A / B * exp (B * x) - L.F x) atBot (𝓝 0) := by
      have := ((tendsto_exp_atBot.comp (tendsto_id.const_mul_atBot B0)).const_mul (exp A / B)).sub L.bot
      simpa using this
    have := le_of_tendsto lim (by filter_upwards [eventually_le_atBot w] with y hy using mono hy)
    linarith
  have high : ∀ w, 1 - L.F w ≤ exp A / B * exp (-(B * w)) := fun w => by
    have d : ∀ x, HasDerivAt (fun x => exp A / B * exp (-(B * x)) - (1 - L.F x)) (-(exp A * exp (-(B * x))) + exp (L.h x)) x := fun x => by
      have h1 : HasDerivAt (fun x : ℝ => -(B * x)) (-B) x := ((hasDerivAt_id x).const_mul B).neg.congr_deriv (by ring)
      refine ((h1.exp.const_mul (exp A / B)).sub ((L.slope_F x).const_sub 1)).congr_deriv ?_
      field_simp; ring
    have anti : Antitone fun x => exp A / B * exp (-(B * x)) - (1 - L.F x) := antitone_of_deriv_nonpos (fun x => (d x).differentiableAt) fun x => by
      rw [(d x).deriv, ← exp_add]
      have : exp (L.h x) ≤ exp (A + -(B * x)) := exp_le_exp.2 (by have := hAB x; have := le_abs_self x; nlinarith)
      linarith
    have lim : Tendsto (fun x => exp A / B * exp (-(B * x)) - (1 - L.F x)) atTop (𝓝 0) := by
      have := ((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop B0)).const_mul (exp A / B)).sub (L.top.const_sub 1)
      simpa using this
    have := le_of_tendsto lim (by filter_upwards [eventually_ge_atTop w] with y hy using anti hy)
    linarith
  refine ⟨max (max A 0) (A - log B), B, B0, fun w => (hAB w).trans (by linarith [le_max_left A 0, le_max_left (max A 0) (A - log B)]), fun w => ?_, fun w => ?_⟩
  · rcases le_total 0 w with hw | hw
    · rw [max_eq_right (show -w ≤ 0 by linarith), mul_zero, sub_zero]
      exact (log_nonpos (L.F_pos w).le (L.F_lt_one w).le).trans ((le_max_right A 0).trans (le_max_left _ _))
    · rw [max_eq_left (show 0 ≤ -w by linarith)]
      have h1 := log_le_log (L.F_pos w) (low w)
      rw [log_mul (by positivity) (exp_ne_zero _), log_div (exp_ne_zero _) B0.ne', log_exp, log_exp] at h1
      linarith [le_max_right (max A 0) (A - log B)]
  · have p : 0 < 1 - L.F w := by linarith [L.F_lt_one w]
    rcases le_total w 0 with hw | hw
    · rw [max_eq_right hw, mul_zero, sub_zero]
      exact (log_nonpos p.le (by linarith [L.F_pos w])).trans ((le_max_right A 0).trans (le_max_left _ _))
    · rw [max_eq_left hw]
      have h1 := log_le_log p (high w)
      rw [log_mul (by positivity) (exp_ne_zero _), log_div (exp_ne_zero _) B0.ne', log_exp, log_exp] at h1
      linarith [le_max_right (max A 0) (A - log B)]

/-- The density has a largest value. -/
lemma f_bounded : ∃ M, 0 < M ∧ ∀ w, L.f w ≤ M := by
  obtain ⟨A, B, B0, h⟩ := L.far_out
  exact ⟨exp A, exp_pos A, fun w => exp_le_exp.2 ((h w).trans (by have := mul_nonneg B0.le (abs_nonneg w); linarith))⟩

lemma f_atBot : Tendsto L.f atBot (𝓝 0) := by
  obtain ⟨A, B, B0, h⟩ := L.far_out
  refine squeeze_zero' (Eventually.of_forall fun w => (L.f_pos w).le) (g := fun w => exp (A + B * w)) ?_ ?_
  · exact Eventually.of_forall fun w => exp_le_exp.2 ((h w).trans (by have := neg_abs_le w; nlinarith))
  · exact tendsto_exp_atBot.comp (tendsto_atBot_add_const_left _ A (tendsto_id.const_mul_atBot B0))

lemma f_atTop : Tendsto L.f atTop (𝓝 0) := by
  obtain ⟨A, B, B0, h⟩ := L.far_out
  refine squeeze_zero' (Eventually.of_forall fun w => (L.f_pos w).le) (g := fun w => exp (A + -(B * w))) ?_ ?_
  · exact Eventually.of_forall fun w => exp_le_exp.2 ((h w).trans (by have := le_abs_self w; nlinarith))
  · exact tendsto_exp_atBot.comp (tendsto_atBot_add_const_left _ A (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop B0)))

/-! ## Lemma 1: the chance of a range -/

/-- What the concavity rests on: the chance times the slope of the density is below the density times its rise. -/
lemma upper_end {p q : ℝ} (hpq : p < q) : L.h' q * (L.F q - L.F p) < L.f q - L.f p := by
  have d : ∀ x, HasDerivAt (fun x => L.f x - L.h' q * L.F x) ((L.h' x - L.h' q) * L.f x) x := fun x => by
    refine ((L.slope_f x).sub ((L.slope_F x).const_mul (L.h' q))).congr_deriv ?_
    rw [f]; ring
  have := strictMonoOn_of_deriv_pos (convex_Icc p q) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x hx => by
    rw [interior_Icc] at hx
    rw [(d x).deriv]; exact mul_pos (sub_pos.2 (L.falls hx.2)) (L.f_pos x)) (left_mem_Icc.2 hpq.le) (right_mem_Icc.2 hpq.le) hpq
  simp only at this; linarith

lemma lower_end {p q : ℝ} (hpq : p < q) : L.f q - L.f p < L.h' p * (L.F q - L.F p) := by
  have d : ∀ x, HasDerivAt (fun x => L.h' p * L.F x - L.f x) ((L.h' p - L.h' x) * L.f x) x := fun x => by
    refine (((L.slope_F x).const_mul (L.h' p)).sub (L.slope_f x)).congr_deriv ?_
    rw [f]; ring
  have := strictMonoOn_of_deriv_pos (convex_Icc p q) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x hx => by
    rw [interior_Icc] at hx
    rw [(d x).deriv]; exact mul_pos (sub_pos.2 (L.falls hx.1)) (L.f_pos x)) (left_mem_Icc.2 hpq.le) (right_mem_Icc.2 hpq.le) hpq
  simp only at this; linarith

lemma upper_F (q : ℝ) : L.h' q * L.F q < L.f q := by
  have h1 := L.upper_end (show q - 1 < q by linarith)
  have d : ∀ x, HasDerivAt (fun x => L.f x - L.h' q * L.F x) ((L.h' x - L.h' q) * L.f x) x := fun x => by
    refine ((L.slope_f x).sub ((L.slope_F x).const_mul (L.h' q))).congr_deriv ?_
    rw [f]; ring
  have mono := monotoneOn_of_deriv_nonneg (convex_Iic q) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) (fun x hx => by
    rw [interior_Iic] at hx
    rw [(d x).deriv]; exact mul_nonneg (sub_nonneg.2 (L.falls hx).le) (L.f_pos x).le)
  have lim : Tendsto (fun x => L.f x - L.h' q * L.F x) atBot (𝓝 0) := by simpa using L.f_atBot.sub (L.bot.const_mul (L.h' q))
  have h2 := le_of_tendsto lim (by filter_upwards [eventually_le_atBot (q - 1)] with y hy using mono (mem_Iic.2 (by linarith)) (mem_Iic.2 (by linarith)) hy)
  simp only at h2; linarith

lemma lower_S (p : ℝ) : -L.f p < L.h' p * (1 - L.F p) := by
  have h1 := L.lower_end (show p < p + 1 by linarith)
  have d : ∀ x, HasDerivAt (fun x => L.h' p * (1 - L.F x) + L.f x) (-(L.h' p - L.h' x) * L.f x) x := fun x => by
    refine ((((L.slope_F x).const_sub 1).const_mul (L.h' p)).add (L.slope_f x)).congr_deriv ?_
    rw [f]; ring
  have anti := antitoneOn_of_deriv_nonpos (convex_Ici p) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) (fun x hx => by
    rw [interior_Ici] at hx
    rw [(d x).deriv]; have := mul_nonneg (sub_nonneg.2 (L.falls hx).le) (L.f_pos x).le; linarith)
  have lim : Tendsto (fun x => L.h' p * (1 - L.F x) + L.f x) atTop (𝓝 0) := by simpa using ((L.top.const_sub 1).const_mul (L.h' p)).add L.f_atTop
  have h2 := le_of_tendsto lim (by filter_upwards [eventually_ge_atTop (p + 1)] with y hy using anti (mem_Ici.2 (by linarith)) (mem_Ici.2 (by linarith)) hy)
  simp only at h2; linarith

/-- **Lemma 1**, a unit found failed: the log of its chance. -/
theorem strictConcave_logF : StrictConcaveOn ℝ univ fun w => log (L.F w) := by
  apply strictConcave_of_derivs convex_univ (f' := fun w => L.f w / L.F w) (f'' := fun w => (L.h' w * L.f w * L.F w - L.f w * L.f w) / L.F w ^ 2)
  intro w _
  have p := L.F_pos w
  refine ⟨(L.slope_F w).log p.ne', (L.slope_f w).div (L.slope_F w) p.ne', div_neg_of_neg_of_pos ?_ (by positivity)⟩
  have := mul_lt_mul_of_pos_right (L.upper_F w) (L.f_pos w); nlinarith

/-- **Lemma 1**, a unit still running. -/
theorem strictConcave_logS : StrictConcaveOn ℝ univ fun w => log (1 - L.F w) := by
  apply strictConcave_of_derivs convex_univ (f' := fun w => -L.f w / (1 - L.F w)) (f'' := fun w => (-(L.h' w * L.f w) * (1 - L.F w) - -L.f w * -L.f w) / (1 - L.F w) ^ 2)
  intro w _
  have p : 0 < 1 - L.F w := by linarith [L.F_lt_one w]
  refine ⟨((L.slope_F w).const_sub 1).log p.ne', (L.slope_f w).neg.div ((L.slope_F w).const_sub 1) p.ne', div_neg_of_neg_of_pos ?_ (by positivity)⟩
  have := mul_lt_mul_of_pos_right (L.lower_S w) (L.f_pos w); nlinarith

/-- **Lemma 1**, a unit that failed between two ages: the log of the chance, as a function of both ends at once. The mean of two values is below the value at the mean of the two pairs of ends, unless they are the same pair. -/
theorem logRange_strict {p0 q0 p1 q1 a b : ℝ} (h0 : p0 < q0) (h1 : p1 < q1) (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (hne : p0 ≠ p1 ∨ q0 ≠ q1) :
    a * log (L.F q0 - L.F p0) + b * log (L.F q1 - L.F p1) < log (L.F (a * q0 + b * q1) - L.F (a * p0 + b * p1)) := by
  set u := q1 - q0 with hu
  set v := p1 - p0 with hv
  have order : ∀ t ∈ Icc (0 : ℝ) 1, p0 + t * v < q0 + t * u := fun t ht => by
    rw [hu, hv]
    rcases ht.1.eq_or_lt with rfl | h
    · linarith
    · nlinarith [mul_pos h (sub_pos.2 h1), mul_nonneg (sub_nonneg.2 ht.2) (sub_pos.2 h0).le]
  have dl : ∀ c d t : ℝ, HasDerivAt (fun t : ℝ => c + t * d) d t := fun c d t => by simpa using ((hasDerivAt_id t).mul_const d).const_add c
  have key : StrictConcaveOn ℝ (Icc (0 : ℝ) 1) fun t => log (L.F (q0 + t * u) - L.F (p0 + t * v)) := by
    apply strictConcave_of_derivs (convex_Icc 0 1) (f' := fun t => (L.f (q0 + t * u) * u - L.f (p0 + t * v) * v) / (L.F (q0 + t * u) - L.F (p0 + t * v)))
      (f'' := fun t => ((L.h' (q0 + t * u) * L.f (q0 + t * u) * u * u - L.h' (p0 + t * v) * L.f (p0 + t * v) * v * v) * (L.F (q0 + t * u) - L.F (p0 + t * v)) -
        (L.f (q0 + t * u) * u - L.f (p0 + t * v) * v) * (L.f (q0 + t * u) * u - L.f (p0 + t * v) * v)) / (L.F (q0 + t * u) - L.F (p0 + t * v)) ^ 2)
    intro t ht
    have ho := order t ht
    have pos : 0 < L.F (q0 + t * u) - L.F (p0 + t * v) := sub_pos.2 (L.F_strictMono ho)
    have dF : HasDerivAt (fun t => L.F (q0 + t * u) - L.F (p0 + t * v)) (L.f (q0 + t * u) * u - L.f (p0 + t * v) * v) t :=
      ((L.slope_F _).comp t (dl q0 u t)).sub ((L.slope_F _).comp t (dl p0 v t))
    have df : HasDerivAt (fun t => L.f (q0 + t * u) * u - L.f (p0 + t * v) * v) (L.h' (q0 + t * u) * L.f (q0 + t * u) * u * u - L.h' (p0 + t * v) * L.f (p0 + t * v) * v * v) t :=
      (((L.slope_f _).comp t (dl q0 u t)).mul_const u).sub (((L.slope_f _).comp t (dl p0 v t)).mul_const v)
    refine ⟨dF.log pos.ne', df.div dF pos.ne', div_neg_of_neg_of_pos ?_ (by positivity)⟩
    have e1 := L.upper_end ho
    have e2 := L.lower_end ho
    have pq := L.f_pos (q0 + t * u); have pp := L.f_pos (p0 + t * v)
    generalize L.f (q0 + t * u) = Q at *
    generalize L.f (p0 + t * v) = P at *
    generalize L.F (q0 + t * u) - L.F (p0 + t * v) = I at *
    generalize L.h' (q0 + t * u) = hq at *
    generalize L.h' (p0 + t * v) = hp at *
    have a1 : hq * Q * u * u * I ≤ Q * (Q - P) * u ^ 2 := by nlinarith [mul_le_mul_of_nonneg_right e1.le (mul_nonneg pq.le (sq_nonneg u))]
    have a2 : P * (Q - P) * v ^ 2 ≤ hp * P * v * v * I := by nlinarith [mul_le_mul_of_nonneg_right e2.le (mul_nonneg pp.le (sq_nonneg v))]
    have a3 : 0 ≤ Q * P * (u - v) ^ 2 := by positivity
    rcases eq_or_ne u 0 with u0 | u0
    · have v0 : v ≠ 0 := by
        rcases hne with h | h
        · rw [hv]; exact sub_ne_zero.2 (Ne.symm h)
        · exact absurd (sub_eq_zero.1 (hu ▸ u0)) (Ne.symm h)
      have a2' : P * (Q - P) * v ^ 2 < hp * P * v * v * I := by nlinarith [mul_lt_mul_of_pos_right e2 (mul_pos pp (sq_pos_of_ne_zero v0))]
      nlinarith
    · have a1' : hq * Q * u * u * I < Q * (Q - P) * u ^ 2 := by nlinarith [mul_lt_mul_of_pos_right e1 (mul_pos pq (sq_pos_of_ne_zero u0))]
      nlinarith
  have := key.2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_ne_one ha hb hab
  simp only [smul_eq_mul, mul_zero, mul_one, zero_add, zero_mul, add_zero, one_mul] at this
  have eb : a = 1 - b := by linarith
  have e1 : q0 + b * u = a * q0 + b * q1 := by rw [hu, eb]; ring
  have e2 : p0 + b * v = a * p0 + b * p1 := by rw [hv, eb]; ring
  have e3 : q0 + u = q1 := by rw [hu]; ring
  have e4 : p0 + v = p1 := by rw [hv]; ring
  rwa [e1, e2, e3, e4] at this

end Law

/-! ## The four laws -/

/-- The smallest extreme value, `h(w) = w - e^w`: Weibull and Gumbel. -/
noncomputable def minLaw : Law where
  h w := w - exp w
  h' w := 1 - exp w
  F w := 1 - exp (-exp w)
  slope_h w := (hasDerivAt_id w).sub (hasDerivAt_exp w)
  falls _ _ h := sub_lt_sub_left (exp_lt_exp.2 h) 1
  smooth := by fun_prop
  slope_F w := by
    have h1 : HasDerivAt (fun w : ℝ => -exp w) (-exp w) w := (hasDerivAt_exp w).neg
    refine (h1.exp.const_sub 1).congr_deriv ?_
    rw [sub_eq_add_neg, exp_add]; ring
  bot := by
    have := ((continuous_exp.tendsto (-0)).comp tendsto_exp_atBot.neg).const_sub 1
    simpa using this
  top := by
    have := (tendsto_exp_neg_atTop_nhds_zero.comp tendsto_exp_atTop).const_sub 1
    simpa using this

/-- The largest extreme value, `h(w) = -w - e^(-w)`: GumbelLEV. -/
noncomputable def maxLaw : Law where
  h w := -w - exp (-w)
  h' w := -1 + exp (-w)
  F w := exp (-exp (-w))
  slope_h w := by
    have h1 : HasDerivAt (fun w : ℝ => -w) (-1) w := (hasDerivAt_id w).neg
    refine (h1.sub h1.exp).congr_deriv ?_
    ring
  falls _ _ h := add_lt_add_right (exp_lt_exp.2 (neg_lt_neg h)) (-1)
  smooth := by fun_prop
  slope_F w := by
    have h1 : HasDerivAt (fun w : ℝ => -w) (-1) w := (hasDerivAt_id w).neg
    have h2 : HasDerivAt (fun w : ℝ => -exp (-w)) (-(exp (-w) * -1)) w := h1.exp.neg
    refine h2.exp.congr_deriv ?_
    rw [sub_eq_add_neg, exp_add]; ring
  bot := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)
  top := by
    have := (continuous_exp.tendsto (-0)).comp tendsto_exp_neg_atTop_nhds_zero.neg
    simp only [neg_zero, exp_zero] at this; exact this

/-- The logistic law, `h(w) = w - 2 log(1 + e^w)`: LogLogistic and Logistic. -/
noncomputable def logisticLaw : Law where
  h w := w - 2 * log (1 + exp w)
  h' w := 1 - 2 * (exp w / (1 + exp w))
  F w := 1 / (1 + exp (-w))
  slope_h w := (hasDerivAt_id w).sub ((((hasDerivAt_exp w).const_add 1).log (by positivity)).const_mul 2)
  falls x y h := by
    have a := exp_pos x; have b := exp_pos y
    have : exp x / (1 + exp x) < exp y / (1 + exp y) := by
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]; nlinarith [exp_lt_exp.2 h]
    linarith
  smooth := by
    have : ∀ w : ℝ, 1 + exp w ≠ 0 := fun w => by positivity
    fun_prop (disch := exact this _)
  slope_F w := by
    have h1 : HasDerivAt (fun w : ℝ => 1 + exp (-w)) (-exp (-w)) w := by simpa using ((hasDerivAt_id w).neg.exp).const_add 1
    have h2 := (hasDerivAt_const w (1 : ℝ)).div h1 (by positivity)
    refine h2.congr_deriv ?_
    have p : 0 < 1 + exp w := by positivity
    rw [exp_sub, two_mul, exp_add, exp_log p]
    have : exp (-w) * exp w = 1 := by rw [← exp_add]; simp
    have a := exp_pos w; have b := exp_pos (-w)
    have e : exp (-w) = 1 / exp w := by field_simp; exact this
    rw [e]
    generalize exp w = A at *
    field_simp
    ring
  bot := by
    have := (tendsto_atTop_add_const_left _ 1 (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)).inv_tendsto_atTop
    simp only [one_div]; exact this
  top := by
    have := (tendsto_exp_neg_atTop_nhds_zero.const_add 1).inv₀ (by norm_num)
    simp only [add_zero, inv_one] at this; simp only [one_div]; exact this

/-- The normal law, `h(w) = -w² / 2` less a constant: LogNormal and Normal. -/
noncomputable def normalLaw : Law where
  h w := -w ^ 2 / 2 - log allArea
  h' w := -w
  F w := area w / allArea
  slope_h w := by
    refine ((((hasDerivAt_pow 2 w).neg).div_const 2).sub_const _).congr_deriv ?_
    push_cast; ring
  falls _ _ h := neg_lt_neg h
  smooth := by fun_prop
  slope_F w := by
    refine ((hasDeriv_area w).div_const allArea).congr_deriv ?_
    have p : 0 < allArea := (area_pos 0).trans (area_lt_all 0)
    rw [exp_sub, exp_log p, bell]
  bot := by simpa using area_atBot.div_const allArea
  top := by
    have p : 0 < allArea := (area_pos 0).trans (area_lt_all 0)
    have := area_atTop.div_const allArea
    rwa [div_self p.ne'] at this

end Surpyval.RegressionsLaw

#print axioms Surpyval.RegressionsLaw.Law.far_out
#print axioms Surpyval.RegressionsLaw.Law.F_far
#print axioms Surpyval.RegressionsLaw.Law.strictConcave_logF
#print axioms Surpyval.RegressionsLaw.Law.strictConcave_logS
#print axioms Surpyval.RegressionsLaw.Law.logRange_strict
#print axioms Surpyval.RegressionsLaw.minLaw
#print axioms Surpyval.RegressionsLaw.maxLaw
#print axioms Surpyval.RegressionsLaw.logisticLaw
#print axioms Surpyval.RegressionsLaw.normalLaw
