import SurpyvalProofs.RingLevel
import SurpyvalProofs.RingLik

/-!
# The rings of the page

The loop and the variables of `docs/proofs/turning_count.rst`: an ellipse `μ + h cosh (s + i θ)` in `v`, with the shape `b = log (1 + e ^ v)`, and a polynomial for the log of the best scale. They are a `Chart` (`page_chart`, `page_chart_right`), so that Theorems 2 to 4 hold for them; `page_ring` says all of it at once.
-/

open Set Filter Topology Complex
open scoped Real ComplexConjugate

namespace Surpyval.RingTurns

attribute [local irreducible] cRate cTwice cThrice cAlong cAlongMoves

/-- The shape at `v`; and the same for a real part above 0, where it can be continued past the height `π`. -/
noncomputable def shapeAt (v : ℂ) : ℂ := log (1 + exp v)
noncomputable def shapeRight (v : ℂ) : ℂ := v + log (1 + exp (-v))

lemma shapeAt_real (x : ℝ) : shapeAt x = (Real.log (1 + Real.exp x) : ℝ) := by
  unfold shapeAt; rw [← ofReal_exp, ← ofReal_one, ← ofReal_add, ofReal_log (by positivity)]

lemma shapeRight_real (x : ℝ) : shapeRight x = (Real.log (1 + Real.exp x) : ℝ) := by
  have e : 1 + Real.exp x = Real.exp x * (1 + Real.exp (-x)) := by rw [mul_add, ← Real.exp_add]; simp [add_comm]
  unfold shapeRight
  rw [e, Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp, ofReal_add, ofReal_log (by positivity)]
  push_cast; rfl

/-- What an ellipse holds is not wider and not higher than itself. -/
lemma inRing_within {μ h s : ℝ} (hh : 0 < h) (hs : 0 < s) {v : ℂ} (hv : v ∈ inRing μ h s) : |v.im| ≤ h * Real.sinh s ∧ μ - h * Real.cosh s ≤ v.re := by
  obtain ⟨w, hw, rfl⟩ := hv
  have hw : |w.re| ≤ s := hw
  have a : ((μ : ℂ) + h * cosh w).re = μ + h * (Real.cosh w.re * Real.cos w.im) := by rw [← (cosh_parts w).1]; simp
  have b : ((μ : ℂ) + h * cosh w).im = h * (Real.sinh w.re * Real.sin w.im) := by rw [← (cosh_parts w).2]; simp
  simp only [a, b]
  have c1 : Real.cosh w.re ≤ Real.cosh s := by rw [← Real.cosh_abs w.re, ← Real.cosh_abs s]; exact Real.cosh_le_cosh.mpr (by rwa [abs_abs, abs_abs, abs_of_pos hs])
  have c2 : |Real.sinh w.re| ≤ Real.sinh s := by rw [Real.abs_sinh]; exact Real.sinh_le_sinh.mpr hw
  constructor
  · rw [abs_mul, abs_mul, abs_of_pos hh]
    exact mul_le_mul_of_nonneg_left ((mul_le_of_le_one_right (abs_nonneg _) (Real.abs_sin_le_one _)).trans c2) hh.le
  · have := mul_le_mul_of_nonneg_left (Real.neg_one_le_cos w.im) (Real.cosh_pos w.re).le
    nlinarith

lemma inRing_flips {μ h s : ℝ} {v : ℂ} (hv : v ∈ inRing μ h s) : conj v ∈ inRing μ h s := by
  obtain ⟨w, hw, rfl⟩ := hv
  exact ⟨conj w, by simpa using hw, by simp [cosh_conj]⟩

lemma one_add_exp_slit {v : ℂ} (hv : |v.im| < π) : 1 + exp v ∈ slitPlane := by
  rw [mem_slitPlane_iff]
  by_cases hs : v.im = 0
  · left
    rw [add_re, one_re, exp_re, hs, Real.cos_zero, mul_one]; positivity
  · right
    rw [add_im, one_im, zero_add, exp_im]
    refine mul_ne_zero (Real.exp_pos _).ne' fun e => hs ?_
    obtain ⟨a, b⟩ := abs_lt.mp hv
    exact (Real.sin_eq_zero_iff_of_lt_of_lt a b).mp e

lemma one_add_exp_slit' {v : ℂ} (hv : 0 < v.re) : 1 + exp (-v) ∈ slitPlane := by
  refine Or.inl ?_
  have a : ‖exp (-v)‖ < 1 := by rw [norm_exp, neg_re]; exact Real.exp_lt_one_iff.mpr (by linarith)
  have := (abs_le.mp (abs_re_le_norm (exp (-v)))).1
  rw [add_re, one_re]; linarith

lemma log_shape_rises {x y : ℝ} (hxy : x < y) : Real.log (1 + Real.exp x) < Real.log (1 + Real.exp y) :=
  Real.log_lt_log (by positivity) (by linarith [Real.exp_lt_exp.mpr hxy])

/-- **The first case of the page**: the height of the ellipse is below `π`. -/
theorem page_chart (μ : ℝ) {h s : ℝ} (hh : 0 < h) (hs : 0 < s) (low : h * Real.sinh s < π) {κ : ℂ → ℂ} (aκ : AnalyticOnNhd ℂ κ (inRing μ h s)) (mκ : ∀ v ∈ inRing μ h s, ∀ᶠ w in 𝓝 v, κ (conj w) = conj (κ w)) :
    Chart (inRing μ h s) (ring μ h s) shapeAt κ := by
  have slit : ∀ v ∈ inRing μ h s, 1 + exp v ∈ slitPlane := fun v hv => one_add_exp_slit ((inRing_within hh hs hv).1.trans_lt low)
  refine ⟨ring_loop μ hh hs, fun v hv => (analyticAt_const.add analyticAt_cexp).clog (slit v hv), aκ, fun v hv => ?_, fun v hv => inRing_flips hv, fun v hv => ?_, mκ, fun x y _ _ hxy => ?_⟩
  · have := (((hasDerivAt_exp v).const_add 1).clog (slit v hv)).deriv
    have e : deriv shapeAt v = exp v / (1 + exp v) := this
    rw [e]; exact div_ne_zero (exp_ne_zero _) (slitPlane_ne_zero (slit v hv))
  · have c : ContinuousAt (fun w : ℂ => 1 + exp w) v := by fun_prop
    filter_upwards [c.eventually (isOpen_slitPlane.mem_nhds (slit v hv))] with w hw
    unfold shapeAt
    rw [← log_conj _ (mem_slitPlane_iff_arg.mp hw).1, map_add, map_one, exp_conj]
  · rw [shapeAt_real, shapeAt_real]; exact log_shape_rises hxy

/-- **The second case**: the ellipse is to the right of 0, and of any height. -/
theorem page_chart_right (μ : ℝ) {h s : ℝ} (hh : 0 < h) (hs : 0 < s) (right : 0 < μ - h * Real.cosh s) {κ : ℂ → ℂ} (aκ : AnalyticOnNhd ℂ κ (inRing μ h s)) (mκ : ∀ v ∈ inRing μ h s, ∀ᶠ w in 𝓝 v, κ (conj w) = conj (κ w)) :
    Chart (inRing μ h s) (ring μ h s) shapeRight κ := by
  have slit : ∀ v ∈ inRing μ h s, 1 + exp (-v) ∈ slitPlane := fun v hv => one_add_exp_slit' (right.trans_le (inRing_within hh hs hv).2)
  refine ⟨ring_loop μ hh hs, fun v hv => analyticAt_id.add ((analyticAt_const.add analyticAt_id.neg.cexp).clog (slit v hv)), aκ, fun v hv => ?_, fun v hv => inRing_flips hv, fun v hv => ?_, mκ, fun x y _ _ hxy => ?_⟩
  · have := ((hasDerivAt_id v).add (((hasDerivAt_neg v).cexp.const_add 1).clog (slit v hv))).deriv
    have e : deriv shapeRight v = 1 + exp (-v) * -1 / (1 + exp (-v)) := this
    have n := slitPlane_ne_zero (slit v hv)
    rw [e, show 1 + exp (-v) * -1 / (1 + exp (-v)) = 1 / (1 + exp (-v)) by field_simp; ring]
    exact one_div_ne_zero n
  · have c : ContinuousAt (fun w : ℂ => 1 + exp (-w)) v := by fun_prop
    filter_upwards [c.eventually (isOpen_slitPlane.mem_nhds (slit v hv))] with w hw
    unfold shapeRight
    rw [map_add, ← log_conj _ (mem_slitPlane_iff_arg.mp hw).1, map_add, map_one, ← exp_conj, map_neg]
  · rw [shapeRight_real, shapeRight_real]; exact log_shape_rises hxy

/-- A polynomial with real coefficients will do for the guess. -/
lemma poly_guess (p : Polynomial ℝ) (D : Set ℂ) : AnalyticOnNhd ℂ (fun v => Polynomial.aeval v p) D ∧ ∀ v ∈ D, ∀ᶠ w in 𝓝 v, Polynomial.aeval (conj w) p = conj (Polynomial.aeval w p) :=
  ⟨AnalyticOnNhd.aeval_polynomial analyticOnNhd_id p, fun _ _ => Eventually.of_forall fun w => Polynomial.aeval_conj p w⟩

/-- So will a polynomial plus the log of the shape: the guess is then one of `log (k / b)`, as the page has it if some unit was followed from the start. -/
lemma poly_guess_scaled (p : Polynomial ℝ) {D : Set ℂ} {β : ℂ → ℂ} (aβ : AnalyticOnNhd ℂ β D) (right : ∀ v ∈ D, 0 < (β v).re) (mβ : ∀ v ∈ D, ∀ᶠ w in 𝓝 v, β (conj w) = conj (β w)) :
    AnalyticOnNhd ℂ (fun v => Polynomial.aeval v p + log (β v)) D ∧ ∀ v ∈ D, ∀ᶠ w in 𝓝 v, Polynomial.aeval (conj w) p + log (β (conj w)) = conj (Polynomial.aeval w p + log (β w)) := by
  refine ⟨fun v hv => ((poly_guess p D).1 v hv).add ((aβ v hv).clog (Or.inl (right v hv))), fun v hv => ?_⟩
  filter_upwards [mβ v hv, (aβ v hv).continuousAt.eventually (isOpen_slitPlane.mem_nhds (Or.inl (right v hv)))] with w h1 h2
  rw [h1, map_add, log_conj _ (mem_slitPlane_iff_arg.mp h2).1, Polynomial.aeval_conj]

/-- **The ring of the page is a `Chart`.** The ellipse is of a height below `π`, or to the right of 0; the shape is `log (1 + e ^ v)`; (a) holds; and the guess of the log of the best scale is a real polynomial `p`, or `p + log b` (a guess `p` of `log (k / b)`). -/
theorem page_setting (μ : ℝ) {h s : ℝ} (hh : 0 < h) (hs : 0 < s) {β : ℂ → ℂ} (place : (h * Real.sinh s < π ∧ β = shapeAt) ∨ (0 < μ - h * Real.cosh s ∧ β = shapeRight)) (a : ∀ θ, 0 < (β (ring μ h s θ)).re)
    (p : Polynomial ℝ) {κ : ℂ → ℂ} (guess : κ = (fun v => Polynomial.aeval v p) ∨ κ = fun v => Polynomial.aeval v p + log (β v)) :
    Chart (inRing μ h s) (ring μ h s) β κ ∧ (∀ v ∈ inRing μ h s, exp (β v) = 1 + exp v) ∧ ∀ x : ℝ, β x = (Real.log (1 + Real.exp x) : ℝ) := by
  obtain ⟨p1, p2⟩ := poly_guess p (inRing μ h s)
  have done : ∀ C : Chart (inRing μ h s) (ring μ h s) β (fun v => Polynomial.aeval v p), (∀ κ : ℂ → ℂ, AnalyticOnNhd ℂ κ (inRing μ h s) → (∀ v ∈ inRing μ h s, ∀ᶠ w in 𝓝 v, κ (conj w) = conj (κ w)) → Chart (inRing μ h s) (ring μ h s) β κ) →
      Chart (inRing μ h s) (ring μ h s) β κ := fun C any => by
    rcases guess with rfl | rfl
    · exact C
    · obtain ⟨q1, q2⟩ := poly_guess_scaled p C.shape (fun v hv => right_inside C.loop C.shape a hv) C.flips_shape
      exact any _ q1 q2
  rcases place with ⟨low, rfl⟩ | ⟨right, rfl⟩
  · refine ⟨done (page_chart μ hh hs low p1 p2) fun κ => page_chart μ hh hs low, fun v hv => ?_, shapeAt_real⟩
    exact exp_log (slitPlane_ne_zero (one_add_exp_slit ((inRing_within hh hs hv).1.trans_lt low)))
  · refine ⟨done (page_chart_right μ hh hs right p1 p2) fun κ => page_chart_right μ hh hs right, fun v hv => ?_, shapeRight_real⟩
    have := slitPlane_ne_zero (one_add_exp_slit' (right.trans_le (inRing_within hh hs hv).2))
    unfold shapeRight
    rw [exp_add, exp_log this, mul_add, ← exp_add, mul_one, add_neg_cancel, exp_zero, add_comm]

/-- The log-likelihood along the ellipse, for a log rate `f` (`lik_along`). -/
lemma lik_on_ring {rows : List Row} (legal : ∀ row ∈ rows, row.Legal) {μ h s : ℝ} {β κ : ℂ → ℂ} (C : Chart (inRing μ h s) (ring μ h s) β κ) {f : ℂ → ℂ} (af : AnalyticOnNhd ℂ f (inRing μ h s))
    (safe : ∀ v ∈ inRing μ h s, Safe rows (β v) (exp (f v))) (real : ∀ x : ℝ, (x : ℂ) ∈ inRing μ h s → β x = ((β x).re : ℂ) ∧ f x = ((f x).re : ℂ)) :
    ∃ L : ℂ → ℂ, AnalyticOnNhd ℂ L (inRing μ h s) ∧ (∀ x : ℝ, (x : ℂ) ∈ inRing μ h s → L x = (rateLik rows (β x).re (Real.exp (f x).re / (β x).re) : ℝ)) ∧
      ∀ θ, HasDerivAt (fun θ => L (ring μ h s θ)) (ringMoves h s θ * (deriv f (ring μ h s θ) * cRate rows (β (ring μ h s θ)) (exp (f (ring μ h s θ))) + deriv β (ring μ h s θ) * cAlong rows 0 1 (β (ring μ h s θ)) (exp (f (ring μ h s θ))))) θ := by
  obtain ⟨L, aL, e, d⟩ := lik_along legal C af safe real
  refine ⟨L, aL, e, fun θ => ?_⟩
  refine (HasDerivAt.comp_of_eq θ (d _ (C.loop.on θ)) (hasDeriv_ring μ h s θ) rfl).congr_deriv ?_
  rw [cAlong_split]; ring

/-- **A ring, all of it at once.** The rows are any rows, the ellipse and the guess are a `Chart` (`page_setting`), and what Theorem 2 asks for was checked on the ellipse (`Good`). Then there is one best scale at each shape inside, near the guess. There is an analytic function on the ring that is the log-likelihood at the shape and its best scale on the axis; `H` is its
slope along the ellipse: it comes back to its start after `2 π`, and `H (-θ) = - conj (H θ)`, so that its turns can be had from half of them (`half_turns`) and from finitely many values (`turns_by_arcs`); it is near the same slope for the guess; and if it turns `N + 1` times, and `N` pairs of neighbours at least among the known points
in the ring have slopes of different signs, then each of these pairs has exactly one level point between its two, a simple one, and there is no other in the ring. -/
theorem page_ring {rows : List Row} (legal : ∀ row ∈ rows, row.Legal) (hs' : ∃ row ∈ rows, row.Says) {μ h s : ℝ} (hh : 0 < h) (hs : 0 < s) {β κ : ℂ → ℂ} (C : Chart (inRing μ h s) (ring μ h s) β κ) {r : ℝ}
    (G : Good rows (ring μ h s) β κ r) :
    ∃ (u : ℂ → ℂ) (H : ℝ → ℂ),
      (∀ v ∈ inRing μ h s, ‖u v‖ < r ∧ cRate rows (β v) (exp (κ v + u v)) = 0 ∧ ∀ w, ‖w‖ ≤ r → cRate rows (β v) (exp (κ v + w)) = 0 → w = u v) ∧
      (∀ v ∈ inRing μ h s, ∀ r' T, 0 < r' → r' ≤ r → (∀ w : ℂ, ‖w‖ ≤ r' → ‖cThrice rows (β v) (exp (κ v + w))‖ ≤ T) →
        ‖cRate rows (β v) (exp (κ v))‖ + 1 / 2 * T * r' ^ 2 < ‖cTwice rows (β v) (exp (κ v))‖ * r' → ‖u v‖ < r') ∧
      (∀ θ, H θ = cAlong rows (deriv κ (ring μ h s θ) * ringMoves h s θ) (deriv β (ring μ h s θ) * ringMoves h s θ) (β (ring μ h s θ)) (exp (κ (ring μ h s θ) + u (ring μ h s θ)))) ∧
      (∃ L : ℂ → ℂ, AnalyticOnNhd ℂ L (inRing μ h s) ∧ (∀ x : ℝ, (x : ℂ) ∈ inRing μ h s → L x = (rateLik rows (β x).re (Real.exp (κ x + u x).re / (β x).re) : ℝ)) ∧ ∀ θ, HasDerivAt (fun θ => L (ring μ h s θ)) (H θ) θ) ∧
      (∃ L : ℂ → ℂ, AnalyticOnNhd ℂ L (inRing μ h s) ∧ (∀ x : ℝ, (x : ℂ) ∈ inRing μ h s → L x = (rateLik rows (β x).re (Real.exp (κ x).re / (β x).re) : ℝ)) ∧ ∀ θ, HasDerivAt (fun θ => L (ring μ h s θ)) (cAlong rows (deriv κ (ring μ h s θ) * ringMoves h s θ) (deriv β (ring μ h s θ) * ringMoves h s θ) (β (ring μ h s θ)) (exp (κ (ring μ h s θ)))) θ) ∧
      Continuous H ∧ (∀ θ, H (θ + 2 * π) = H θ) ∧ (∀ θ, H (-θ) = -conj (H θ)) ∧
      (∀ θ M, (∀ w : ℂ, ‖w‖ ≤ ‖u (ring μ h s θ)‖ →
          ‖cAlongMoves rows (deriv κ (ring μ h s θ) * ringMoves h s θ) (deriv β (ring μ h s θ) * ringMoves h s θ) (β (ring μ h s θ)) (exp (κ (ring μ h s θ) + w))‖ ≤ M) →
        ‖H θ - cAlong rows (deriv κ (ring μ h s θ) * ringMoves h s θ) (deriv β (ring μ h s θ) * ringMoves h s θ) (β (ring μ h s θ)) (exp (κ (ring μ h s θ)))‖ ≤ M * ‖u (ring μ h s θ)‖) ∧
      ((∀ θ, H θ ≠ 0) → ∃ Z : Finset ℂ, (∀ v, v ∈ Z ↔ v ∈ inRing μ h s ∧ cAlong rows 0 1 (β v) (exp (κ v + u v)) = 0) ∧ (∀ v ∈ Z, 1 ≤ analyticOrderNatAt (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) v) ∧
        Turns H ((∑ v ∈ Z, analyticOrderNatAt (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) v : ℕ) + 1)) ∧
      ((∀ θ, H θ ≠ 0) → ∀ N : ℕ, Turns H (N + 1) → ∀ (e : ℕ → ℝ) (n : ℕ), (∀ i < n, e i < e (i + 1)) → ∀ B : Finset ℕ,
        (∀ i ∈ B, i < n ∧ e i ∈ shapesIn (inRing μ h s) β ∧ e (i + 1) ∈ shapesIn (inRing μ h s) β) →
        (∀ i ∈ B, (Rising rows (e i) ∧ Falling rows (e (i + 1))) ∨ (Falling rows (e i) ∧ Rising rows (e (i + 1)))) → N ≤ B.card →
        N = B.card ∧ (∀ i ∈ B, OneLevel rows (e i) (e (i + 1)) ∧ ∃! b, b ∈ Ioo (e i) (e (i + 1)) ∧ LevelAt rows b) ∧ (∀ b ∈ shapesIn (inRing μ h s) β, HasBest rows b) ∧
          (∀ b ∈ shapesIn (inRing μ h s) β, LevelAt rows b → ∃ i ∈ B, b ∈ Ioo (e i) (e (i + 1))) ∧ ∀ v ∈ inRing μ h s, cAlong rows 0 1 (β v) (exp (κ v + u v)) = 0 → analyticOrderNatAt (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) v = 1) := by
  obtain ⟨u, au, hu, mu, real, closer⟩ := best_scale legal C G
  have hu' := fun v hv => (⟨(hu v hv).1, (hu v hv).2.1⟩ : ‖u v‖ < r ∧ cRate rows (β v) (exp (κ v + u v)) = 0)
  have once := ringMoves_once hh hs
  let H : ℝ → ℂ := fun θ => ringMoves h s θ * (deriv β (ring μ h s θ) * cAlong rows 0 1 (β (ring μ h s θ)) (exp (κ (ring μ h s θ) + u (ring μ h s θ))))
  obtain ⟨ag, cnt, same, close⟩ := ring_counts legal C G au hu' once H fun _ => rfl
  have guessReal : ∀ x : ℝ, (x : ℂ) ∈ inRing μ h s → κ x = ((κ x).re : ℂ) := fun x hx => by
    have := (C.flips_guess x hx).self_of_nhds; rw [conj_ofReal] at this
    exact (conj_eq_iff_re.mp this.symm).symm
  have like := lik_on_ring legal C (f := fun v => κ v + u v) (fun v hv => (C.guess v hv).add (au v hv)) (fun v hv => safe_inside legal C G hv (hu v hv).1.le) fun x hx => ⟨(real x hx).1, (real x hx).2.2.1⟩
  have likeGuess := lik_on_ring legal C (f := κ) C.guess (fun v hv => by have := safe_inside legal C G hv (u := 0) (by simpa using G.pos.le); rwa [add_zero] at this) fun x hx => ⟨(real x hx).1, guessReal x hx⟩
  refine ⟨u, H, hu, closer, same, ?_, ?_, ?_, fun θ => ?_, fun θ => slope_mirror legal C mu (fun θ => (ring_mirror μ h s θ).1) (fun θ => (ring_mirror μ h s θ).2) θ, close, cnt,
    fun H0 N T e n order B hB change enough => ring_settles legal hs' C G au hu' real once H (fun _ => rfl) H0 T e order B hB change enough⟩
  · obtain ⟨L, aL, e, d⟩ := like
    refine ⟨L, aL, e, fun θ => (d θ).congr_deriv ?_⟩
    show _ = ringMoves h s θ * (deriv β (ring μ h s θ) * cAlong rows 0 1 (β (ring μ h s θ)) (exp (κ (ring μ h s θ) + u (ring μ h s θ))))
    rw [(hu _ (C.loop.on θ)).2.1]; ring
  · obtain ⟨L, aL, e, d⟩ := likeGuess
    refine ⟨L, aL, e, fun θ => (d θ).congr_deriv ?_⟩
    rw [cAlong_split rows (deriv κ (ring μ h s θ) * ringMoves h s θ)]; ring
  · have c1 : Continuous (ringMoves h s) := by unfold ringMoves; exact continuous_const.mul ((continuous_sinh.comp (by fun_prop)).mul continuous_const)
    have on := C.loop.on
    have c2 : Continuous fun θ => deriv β (ring μ h s θ) := continuous_iff_continuousAt.mpr fun θ => ((C.shape _ (on θ)).deriv.continuousAt).comp C.loop.cont.continuousAt
    have c3 : Continuous fun θ => cAlong rows 0 1 (β (ring μ h s θ)) (exp (κ (ring μ h s θ) + u (ring μ h s θ))) := continuous_iff_continuousAt.mpr fun θ =>
      ContinuousAt.comp (f := ring μ h s) (g := fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) (ag _ (on θ)).continuousAt C.loop.cont.continuousAt
    exact c1.mul (c2.mul c3)
  · simp only [H, (ring_round μ h s θ).1, (ring_round μ h s θ).2]

end Surpyval.RingTurns

#print axioms Surpyval.RingTurns.page_setting
#print axioms Surpyval.RingTurns.page_ring
