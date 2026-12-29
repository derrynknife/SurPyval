import SurpyvalProofs.LogisticLook

/-!
# The Weibull regression without a search: what one unit adds

Lemmas 1 and 2 of `docs/proofs/weibull_direct_regressions.rst`, and the slopes of what a unit adds to minus the log-likelihood.

A unit is a *look* (`Kind`): what it adds hangs on two numbers only, `x`, the log of the cumulative hazard at its age (the first of
two), and the shape `b`. That is `Kind.val x b`. `fx` and `fb` are its slopes, `fxx`, `fxb` and `fbb` its second slopes.
-/

open Real Set Filter Topology

namespace Surpyval.WeibullRegressions

/-! ## Lemma 1 -/

/-- `q` of the page: minus the log of the chance to have failed, where the log of the cumulative hazard is `v`. -/
noncomputable def q (v : ℝ) : ℝ := -log (1 - exp (-exp v))

/-- `ε = z / (e^z - 1)` of the page, with `z = e^v`. -/
noncomputable def eps (v : ℝ) : ℝ := exp v / (exp (exp v) - 1)

/-- The second slope of `q`. -/
noncomputable def qBend (v : ℝ) : ℝ := eps v * (exp v + eps v - 1)

/-- The third slope of `q`. -/
noncomputable def qThird (v : ℝ) : ℝ := -(eps v * ((exp v + eps v - 1) * (exp v + 2 * eps v - 1) - exp v))

lemma grown_pos (v : ℝ) : 0 < exp (exp v) - 1 := sub_pos.2 (one_lt_exp_iff.2 (exp_pos v))

lemma eps_pos (v : ℝ) : 0 < eps v := div_pos (exp_pos v) (grown_pos v)

lemma eps_lt_one (v : ℝ) : eps v < 1 := by
  rw [eps, div_lt_one (grown_pos v)]
  linarith [add_one_lt_exp (exp_pos v).ne']

/-- `1 - z/2 < ε`. -/
lemma eps_gt (v : ℝ) : 1 - exp v / 2 < eps v := by
  -- `(2 - z) e^z < 2 + z`
  have key : ∀ z : ℝ, 0 < z → (2 - z) * exp z < 2 + z := fun z hz => by
    have d : ∀ t : ℝ, HasDerivAt (fun t : ℝ => 2 + t - (2 - t) * exp t) (1 - (1 - t) * exp t) t := fun t => by
      have a := ((hasDerivAt_id t).const_add 2).sub (((hasDerivAt_id t).const_sub 2).mul (hasDerivAt_exp t))
      refine a.congr_deriv ?_
      simp only [id]; ring
    have m : StrictMonoOn (fun t : ℝ => 2 + t - (2 - t) * exp t) (Ici 0) :=
      strictMonoOn_of_deriv_pos (convex_Ici 0) (fun t _ => (d t).continuousAt.continuousWithinAt) fun t ht => by
        rw [interior_Ici] at ht
        rw [(d t).deriv]
        have a := add_one_lt_exp (neg_ne_zero.2 (ne_of_gt ht))
        have b : exp (-t) * exp t = 1 := by rw [← exp_add]; simp
        nlinarith [exp_pos t]
    have := m self_mem_Ici hz.le hz
    simp only [exp_zero] at this; linarith
  rw [eps, lt_div_iff₀ (grown_pos v)]
  nlinarith [key (exp v) (exp_pos v)]

lemma qBend_pos (v : ℝ) : 0 < qBend v := mul_pos (eps_pos v) (by linarith [eps_gt v, exp_pos v])

lemma seen_pos (v : ℝ) : 0 < 1 - exp (-exp v) := sub_pos.2 (exp_lt_one_iff.2 (neg_lt_zero.2 (exp_pos v)))

lemma hasDeriv_q (v : ℝ) : HasDerivAt q (-eps v) v := by
  have a := ((((hasDerivAt_exp v).neg.exp).const_sub 1).log (seen_pos v).ne').neg
  refine a.congr_deriv ?_
  have e : exp (-exp v) * exp (exp v) = 1 := by rw [← exp_add]; simp
  have h1 := (seen_pos v).ne'
  have h2 := (grown_pos v).ne'
  simp only [eps, Pi.neg_apply]
  rw [neg_inj, div_eq_div_iff h1 h2]
  linear_combination (exp v) * e

lemma hasDeriv_eps (v : ℝ) : HasDerivAt eps (-qBend v) v := by
  have a := (hasDerivAt_exp v).div ((hasDerivAt_exp v).exp.sub_const 1) (grown_pos v).ne'
  refine a.congr_deriv ?_
  have h2 := (grown_pos v).ne'
  rw [qBend, eps]; field_simp; ring

lemma hasDeriv_qBend (v : ℝ) : HasDerivAt qBend (qThird v) v := by
  have a := (hasDeriv_eps v).mul (((hasDerivAt_exp v).add (hasDeriv_eps v)).sub_const 1)
  refine a.congr_deriv ?_
  simp only [qThird, qBend, Pi.add_apply]; ring

/-- **Lemma 1** of weibull_direct_regressions.rst. The slopes of `q` are `-ε`, `ε (z + ε - 1) > 0` and a third one between `-z` and 1 times
the second. -/
theorem weibull_regression_third_slope (v : ℝ) :
    HasDerivAt q (-eps v) v ∧ HasDerivAt (fun v => -eps v) (qBend v) v ∧ 0 < qBend v ∧ HasDerivAt qBend (qThird v) v ∧
      -(exp v * qBend v) ≤ qThird v ∧ qThird v ≤ qBend v := by
  have z0 := exp_pos v
  have e0 := eps_pos v
  have e1 := eps_lt_one v
  have e2 := eps_gt v
  refine ⟨hasDeriv_q v, (hasDeriv_eps v).neg.congr_deriv (neg_neg _), qBend_pos v, hasDeriv_qBend v, ?_, ?_⟩
  · have k : 0 ≤ exp v - (exp v + eps v - 1) * (2 * eps v - 1) := by nlinarith
    have := mul_nonneg e0.le k
    rw [qThird, qBend]; linarith
  · have k : 0 ≤ (exp v + eps v - 1) * (exp v + 2 * eps v) - exp v := by nlinarith
    have := mul_nonneg e0.le k
    rw [qThird, qBend]; linarith

/-! ## How fast the weights can fall (the first step of Theorem 3) -/

/-- Down by `d` the second slope of `q` falls no faster than `e^(-d)`, and up by `d` than `e^(-z (e^d - 1))`. -/
lemma qBend_slow (v d : ℝ) :
    (d ≤ 0 → exp d * qBend v ≤ qBend (v + d)) ∧ (0 ≤ d → exp (-(exp v * (exp d - 1))) * qBend v ≤ qBend (v + d)) := by
  constructor
  · intro hd
    have der : ∀ t, HasDerivAt (fun t => qBend t * exp (-t)) ((qThird t - qBend t) * exp (-t)) t := fun t => by
      refine ((hasDeriv_qBend t).mul (hasDerivAt_neg t).exp).congr_deriv ?_
      ring
    have anti : Antitone fun t => qBend t * exp (-t) := antitone_of_hasDerivAt_nonpos der fun t =>
      mul_nonpos_of_nonpos_of_nonneg (by have := (weibull_regression_third_slope t).2.2.2.2.2; linarith) (exp_pos _).le
    have a := anti (show v + d ≤ v by linarith)
    simp only at a
    have e : exp (-(v + d)) = exp (-v) * exp (-d) := by rw [← exp_add]; ring_nf
    have e' : exp d * exp (-d) = 1 := by rw [← exp_add]; simp
    rw [e] at a
    have a2 : qBend v ≤ qBend (v + d) * exp (-d) := le_of_mul_le_mul_right (by linarith) (exp_pos (-v))
    calc _ ≤ exp d * (qBend (v + d) * exp (-d)) := mul_le_mul_of_nonneg_left a2 (exp_pos d).le
      _ = _ := by linear_combination qBend (v + d) * e'
  · intro hd
    have der : ∀ t, HasDerivAt (fun t => qBend t * exp (exp t)) ((qThird t + exp t * qBend t) * exp (exp t)) t := fun t => by
      refine ((hasDeriv_qBend t).mul (hasDerivAt_exp t).exp).congr_deriv ?_
      ring
    have mono : Monotone fun t => qBend t * exp (exp t) := monotone_of_hasDerivAt_nonneg der fun t =>
      mul_nonneg (by have := (weibull_regression_third_slope t).2.2.2.2.1; linarith) (exp_pos _).le
    have a := mono (show v ≤ v + d by linarith)
    simp only at a
    have e : exp (exp (v + d)) = exp (exp v) * exp (exp v * (exp d - 1)) := by rw [← exp_add, exp_add v d]; ring_nf
    have e' : exp (-(exp v * (exp d - 1))) * exp (exp v * (exp d - 1)) = 1 := by rw [← exp_add]; simp
    rw [e] at a
    have a2 : qBend v ≤ qBend (v + d) * exp (exp v * (exp d - 1)) := le_of_mul_le_mul_right (by linarith) (exp_pos (exp v))
    calc _ ≤ exp (-(exp v * (exp d - 1))) * (qBend (v + d) * exp (exp v * (exp d - 1))) := mul_le_mul_of_nonneg_left a2 (exp_pos _).le
      _ = _ := by linear_combination qBend (v + d) * e'

/-- `ε` falls only as `v` rises, and then no faster than `e^(-z (e^d - 1))`. -/
lemma eps_slow (v d : ℝ) : (d ≤ 0 → eps v ≤ eps (v + d)) ∧ (0 ≤ d → exp (-(exp v * (exp d - 1))) * eps v ≤ eps (v + d)) := by
  constructor
  · intro hd
    have anti : Antitone eps := antitone_of_hasDerivAt_nonpos hasDeriv_eps fun t => neg_nonpos.2 (qBend_pos t).le
    exact anti (by linarith)
  · intro hd
    have der : ∀ t, HasDerivAt (fun t => eps t * exp (exp t)) ((1 - eps t) * eps t * exp (exp t)) t := fun t => by
      refine ((hasDeriv_eps t).mul (hasDerivAt_exp t).exp).congr_deriv ?_
      rw [qBend]; ring
    have mono : Monotone fun t => eps t * exp (exp t) := monotone_of_hasDerivAt_nonneg der fun t =>
      mul_nonneg (mul_nonneg (by linarith [eps_lt_one t]) (eps_pos t).le) (exp_pos _).le
    have a := mono (show v ≤ v + d by linarith)
    simp only at a
    have e : exp (exp (v + d)) = exp (exp v) * exp (exp v * (exp d - 1)) := by rw [← exp_add, exp_add v d]; ring_nf
    have e' : exp (-(exp v * (exp d - 1))) * exp (exp v * (exp d - 1)) = 1 := by rw [← exp_add]; simp
    rw [e] at a
    have a2 : eps v ≤ eps (v + d) * exp (exp v * (exp d - 1)) := le_of_mul_le_mul_right (by linarith) (exp_pos (exp v))
    calc _ ≤ exp (-(exp v * (exp d - 1))) * (eps (v + d) * exp (exp v * (exp d - 1))) := mul_le_mul_of_nonneg_left a2 (exp_pos _).le
      _ = _ := by linear_combination eps (v + d) * e'

/-- `e^d - 1 ≤ 1.72 d` for `0 ≤ d ≤ 1`: the chord. -/
lemma chord {d : ℝ} (h0 : 0 ≤ d) (h1 : d ≤ 1) : exp d - 1 ≤ 1.72 * d := by
  have c := convexOn_exp.2 (mem_univ (0 : ℝ)) (mem_univ (1 : ℝ)) (sub_nonneg.2 h1) h0 (by ring)
  simp only [smul_eq_mul, mul_zero, mul_one, zero_add, exp_zero] at c
  nlinarith [exp_one_lt_d9]

/-! ## Lemma 2 -/

/-- `w` of the page: the log of the hazard between the two ages, `τ` apart in the logs. -/
noncomputable def gapLog (τ x b : ℝ) : ℝ := x + log (exp (τ * b) - 1)

/-- Its slope in `b`: `τ / (1 - e^(-D))`. -/
noncomputable def pull (τ b : ℝ) : ℝ := τ / (1 - exp (-(τ * b)))

/-- `τ² V(D)`, with `V(D) = 1 / (4 sinh²(D/2))`: minus the second slope of `w` in `b`. -/
noncomputable def ownBend (τ b : ℝ) : ℝ := τ ^ 2 * (1 / (4 * sinh (τ * b / 2) ^ 2))

lemma ownBend_eq (τ b : ℝ) : ownBend τ b = (LS.End.gap τ).bend b := by simp only [ownBend, LS.End.bend]; ring

lemma ownBend_pos {τ b : ℝ} (hτ : 0 < τ) (hb : 0 < b) : 0 < ownBend τ b := by
  have : 0 < sinh (τ * b / 2) := sinh_pos_iff.2 (by positivity)
  unfold ownBend; positivity

lemma gapGrown_pos {τ b : ℝ} (hτ : 0 < τ) (hb : 0 < b) : 0 < exp (τ * b) - 1 := sub_pos.2 (one_lt_exp_iff.2 (by positivity))

lemma gapShare_pos {τ b : ℝ} (hτ : 0 < τ) (hb : 0 < b) : 0 < 1 - exp (-(τ * b)) :=
  sub_pos.2 (exp_lt_one_iff.2 (neg_lt_zero.2 (by positivity)))

lemma hasDeriv_logGap {τ b : ℝ} (hτ : 0 < τ) (hb : 0 < b) : HasDerivAt (fun b => log (exp (τ * b) - 1)) (pull τ b) b := by
  have a := ((((hasDerivAt_id b).const_mul τ).exp).sub_const 1).log (gapGrown_pos hτ hb).ne'
  refine a.congr_deriv ?_
  have e : exp (-(τ * b)) * exp (τ * b) = 1 := by rw [← exp_add]; simp
  have h1 := (gapGrown_pos hτ hb).ne'
  have h2 := (gapShare_pos hτ hb).ne'
  simp only [id, mul_one, pull]
  rw [div_eq_div_iff h1 h2]
  linear_combination -τ * e

lemma hasDeriv_pull {τ b : ℝ} (hτ : 0 < τ) (hb : 0 < b) : HasDerivAt (pull τ) (-ownBend τ b) b := by
  have a := (hasDerivAt_const b τ).div ((((hasDerivAt_id b).const_mul τ).neg.exp).const_sub 1) (gapShare_pos hτ hb).ne'
  refine a.congr_deriv ?_
  have h2 := (gapShare_pos hτ hb).ne'
  have s0 : sinh (τ * b / 2) ≠ 0 := (sinh_pos_iff.2 (by positivity)).ne'
  have e : 4 * sinh (τ * b / 2) ^ 2 * exp (-(τ * b)) = (1 - exp (-(τ * b))) ^ 2 := by
    have e1 : exp (-(τ * b)) = exp (-(τ * b / 2)) ^ 2 := by rw [sq, ← exp_add]; ring_nf
    have e2 : exp (τ * b / 2) * exp (-(τ * b / 2)) = 1 := by rw [← exp_add]; simp
    rw [e1, sinh_eq]
    linear_combination (exp (τ * b / 2) * exp (-(τ * b / 2)) + 1 - 2 * exp (-(τ * b / 2)) ^ 2) * e2
  simp only [id, mul_one, zero_mul, zero_sub, Pi.neg_apply, ownBend]
  rw [mul_one_div, neg_div, neg_inj, div_eq_div_iff (pow_ne_zero 2 h2) (by positivity)]
  linear_combination τ ^ 2 * e

/-- **Lemma 2** of weibull_direct_regressions.rst. Along a line on which the log hazard at the first age is `x + t x'` and `D = b τ` has
`b + t b'` for `b`, what a unit that failed between two ages adds has a second slope of three parts, none below 0; `w` is concave there; and
the second slope is 0 only where neither log hazard moves. -/
theorem weibull_regression_between_slopes {τ x x' b' : ℝ} {b : ℝ} (hτ : 0 < τ) (hb : 0 < b) :
    HasDerivAt (fun t => exp (x + t * x') + q (gapLog τ (x + t * x') (b + t * b'))) (exp x * x' - eps (gapLog τ x b) * (x' + pull τ b * b')) 0 ∧
    (∀ t, 0 < b + t * b' → HasDerivAt (fun t => gapLog τ (x + t * x') (b + t * b')) (x' + pull τ (b + t * b') * b') t ∧
      HasDerivAt (fun t => x' + pull τ (b + t * b') * b') (-(ownBend τ (b + t * b') * b' ^ 2)) t ∧ -(ownBend τ (b + t * b') * b' ^ 2) ≤ 0) ∧
    HasDerivAt (fun t => exp (x + t * x') * x' - eps (gapLog τ (x + t * x') (b + t * b')) * (x' + pull τ (b + t * b') * b'))
      (exp x * x' ^ 2 + qBend (gapLog τ x b) * (x' + pull τ b * b') ^ 2 + eps (gapLog τ x b) * ownBend τ b * b' ^ 2) 0 ∧
    0 ≤ exp x * x' ^ 2 ∧ 0 ≤ qBend (gapLog τ x b) * (x' + pull τ b * b') ^ 2 ∧ 0 ≤ eps (gapLog τ x b) * ownBend τ b * b' ^ 2 ∧
    (exp x * x' ^ 2 + qBend (gapLog τ x b) * (x' + pull τ b * b') ^ 2 + eps (gapLog τ x b) * ownBend τ b * b' ^ 2 = 0 → x' = 0 ∧ x' + τ * b' = 0) := by
  have lx : ∀ t : ℝ, HasDerivAt (fun t => x + t * x') x' t := fun t => by simpa using ((hasDerivAt_id t).mul_const x').const_add x
  have lb : ∀ t : ℝ, HasDerivAt (fun t => b + t * b') b' t := fun t => by simpa using ((hasDerivAt_id t).mul_const b').const_add b
  have dw : ∀ t, 0 < b + t * b' → HasDerivAt (fun t => gapLog τ (x + t * x') (b + t * b')) (x' + pull τ (b + t * b') * b') t := fun t ht =>
    (lx t).add (HasDerivAt.comp (h₂ := fun b => log (exp (τ * b) - 1)) t (hasDeriv_logGap hτ ht) (lb t))
  have dp : ∀ t, 0 < b + t * b' → HasDerivAt (fun t => x' + pull τ (b + t * b') * b') (-(ownBend τ (b + t * b') * b' ^ 2)) t := fun t ht =>
    (((HasDerivAt.comp (h₂ := pull τ) t (hasDeriv_pull hτ ht) (lb t)).mul_const b').const_add x').congr_deriv (by ring)
  have b0 : 0 < b + 0 * b' := by simpa using hb
  have o0 := ownBend_pos hτ hb
  have p1 : 0 ≤ exp x * x' ^ 2 := by positivity
  have p2 : 0 ≤ qBend (gapLog τ x b) * (x' + pull τ b * b') ^ 2 := mul_nonneg (qBend_pos _).le (sq_nonneg _)
  have p3 : 0 ≤ eps (gapLog τ x b) * ownBend τ b * b' ^ 2 := mul_nonneg (mul_pos (eps_pos _) o0).le (sq_nonneg _)
  refine ⟨?_, fun t ht => ⟨dw t ht, dp t ht, neg_nonpos.2 (mul_nonneg (ownBend_pos hτ ht).le (sq_nonneg _))⟩, ?_, p1, p2, p3, fun h => ?_⟩
  · refine ((lx 0).exp.add ((hasDeriv_q _).comp 0 (dw 0 b0))).congr_deriv ?_
    simp only [zero_mul, add_zero]; ring
  · refine (((lx 0).exp.mul_const x').sub (((hasDeriv_eps _).comp 0 (dw 0 b0)).mul (dp 0 b0))).congr_deriv ?_
    simp only [Function.comp_apply, zero_mul, add_zero]; ring
  · have h1 : exp x * x' ^ 2 = 0 := by linarith
    have h3 : eps (gapLog τ x b) * ownBend τ b * b' ^ 2 = 0 := by linarith
    have a : x' = 0 := by simpa [(exp_pos x).ne'] using h1
    have c : b' = 0 := by simpa [(eps_pos (gapLog τ x b)).ne', o0.ne'] using h3
    simp [a, c]

/-! ## The kinds of unit -/

/-- What is known of a unit, in the logs of the ages: `gap τ` failed between two ages that are `τ` apart in the logs, and `none` is a unit still
running at the age 0, which says nothing. -/
inductive Kind where
  | none
  | exact
  | running
  | failedBy
  | gap (τ : ℝ)

/-- The two ages differ. -/
def Kind.Legal : Kind → Prop
  | .gap τ => 0 < τ
  | _ => True

/-- What one unit adds to `F`. -/
noncomputable def Kind.val : Kind → ℝ → ℝ → ℝ
  | .none, _, _ => 0
  | .exact, x, b => exp x - x - log b
  | .running, x, _ => exp x
  | .failedBy, x, _ => q x
  | .gap τ, x, b => exp x + q (gapLog τ x b)

noncomputable def Kind.fx : Kind → ℝ → ℝ → ℝ
  | .none, _, _ => 0
  | .exact, x, _ => exp x - 1
  | .running, x, _ => exp x
  | .failedBy, x, _ => -eps x
  | .gap τ, x, b => exp x - eps (gapLog τ x b)

noncomputable def Kind.fb : Kind → ℝ → ℝ → ℝ
  | .exact, _, b => -b⁻¹
  | .gap τ, x, b => -(eps (gapLog τ x b) * pull τ b)
  | _, _, _ => 0

noncomputable def Kind.fxx : Kind → ℝ → ℝ → ℝ
  | .none, _, _ => 0
  | .exact, x, _ => exp x
  | .running, x, _ => exp x
  | .failedBy, x, _ => qBend x
  | .gap τ, x, b => exp x + qBend (gapLog τ x b)

noncomputable def Kind.fxb : Kind → ℝ → ℝ → ℝ
  | .gap τ, x, b => qBend (gapLog τ x b) * pull τ b
  | _, _, _ => 0

noncomputable def Kind.fbb : Kind → ℝ → ℝ → ℝ
  | .exact, _, b => (b ^ 2)⁻¹
  | .gap τ, x, b => qBend (gapLog τ x b) * pull τ b ^ 2 + eps (gapLog τ x b) * ownBend τ b
  | _, _, _ => 0

section slopes
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {X B : E → ℝ} {X' B' : E →L[ℝ] ℝ} {e : E}

lemma hasF_gapLog {τ : ℝ} (hτ : 0 < τ) (hX : HasFDerivAt X X' e) (hB : HasFDerivAt B B' e) (hb : 0 < B e) :
    HasFDerivAt (fun e => gapLog τ (X e) (B e)) (X' + pull τ (B e) • B') e :=
  hX.add (HasDerivAt.comp_hasFDerivAt (h₂ := fun b => log (exp (τ * b) - 1)) e (hasDeriv_logGap hτ hb) hB)

/-- `fx` and `fb` are the slopes of `val`. -/
lemma Kind.hasF_val {k : Kind} (hk : k.Legal) (hX : HasFDerivAt X X' e) (hB : HasFDerivAt B B' e) (hb : 0 < B e) :
    HasFDerivAt (fun e => k.val (X e) (B e)) (k.fx (X e) (B e) • X' + k.fb (X e) (B e) • B') e := by
  cases k with
  | none => simpa [Kind.val, Kind.fx, Kind.fb] using hasFDerivAt_const (0 : ℝ) e
  | exact =>
    refine ((hX.exp.sub hX).sub (hB.log hb.ne')).congr_fderiv ?_
    ext h; simp [Kind.fx, Kind.fb]; ring
  | running => refine hX.exp.congr_fderiv ?_; ext h; simp [Kind.fx, Kind.fb]
  | failedBy => refine ((hasDeriv_q _).comp_hasFDerivAt e hX).congr_fderiv ?_; ext h; simp [Kind.fx, Kind.fb]
  | gap τ =>
    refine (hX.exp.add ((hasDeriv_q _).comp_hasFDerivAt e (hasF_gapLog hk hX hB hb))).congr_fderiv ?_
    ext h; simp [Kind.fx, Kind.fb]; ring

/-- `fxx` and `fxb` are those of `fx`. -/
lemma Kind.hasF_fx {k : Kind} (hk : k.Legal) (hX : HasFDerivAt X X' e) (hB : HasFDerivAt B B' e) (hb : 0 < B e) :
    HasFDerivAt (fun e => k.fx (X e) (B e)) (k.fxx (X e) (B e) • X' + k.fxb (X e) (B e) • B') e := by
  cases k with
  | none => simpa [Kind.fx, Kind.fxx, Kind.fxb] using hasFDerivAt_const (0 : ℝ) e
  | exact => refine (hX.exp.sub_const 1).congr_fderiv ?_; ext h; simp [Kind.fxx, Kind.fxb]
  | running => refine hX.exp.congr_fderiv ?_; ext h; simp [Kind.fxx, Kind.fxb]
  | failedBy => refine ((hasDeriv_eps _).comp_hasFDerivAt e hX).neg.congr_fderiv ?_; ext h; simp [Kind.fxx, Kind.fxb]
  | gap τ =>
    refine (hX.exp.sub ((hasDeriv_eps _).comp_hasFDerivAt e (hasF_gapLog hk hX hB hb))).congr_fderiv ?_
    ext h; simp [Kind.fxx, Kind.fxb]; ring

/-- `fxb` and `fbb` are those of `fb`. -/
lemma Kind.hasF_fb {k : Kind} (hk : k.Legal) (hX : HasFDerivAt X X' e) (hB : HasFDerivAt B B' e) (hb : 0 < B e) :
    HasFDerivAt (fun e => k.fb (X e) (B e)) (k.fxb (X e) (B e) • X' + k.fbb (X e) (B e) • B') e := by
  cases k with
  | none => simpa [Kind.fb, Kind.fxb, Kind.fbb] using hasFDerivAt_const (0 : ℝ) e
  | exact => refine ((hasDerivAt_inv hb.ne').comp_hasFDerivAt e hB).neg.congr_fderiv ?_; ext h; simp [Kind.fxb, Kind.fbb]
  | running => simpa [Kind.fb, Kind.fxb, Kind.fbb] using hasFDerivAt_const (0 : ℝ) e
  | failedBy => simpa [Kind.fb, Kind.fxb, Kind.fbb] using hasFDerivAt_const (0 : ℝ) e
  | gap τ =>
    refine (((hasDeriv_eps _).comp_hasFDerivAt e (hasF_gapLog hk hX hB hb)).mul ((hasDeriv_pull hk hb).comp_hasFDerivAt e hB)).neg.congr_fderiv ?_
    ext h; simp [Kind.fxb, Kind.fbb]; ring

lemma smooth_eps : ContDiff ℝ 1 eps := by
  refine contDiff_exp.div (contDiff_exp.exp.sub contDiff_const) fun v => (grown_pos v).ne'

lemma smooth_qBend : ContDiff ℝ 1 qBend := smooth_eps.mul ((contDiff_exp.add smooth_eps).sub contDiff_const)

/-- The second slopes have continuous slopes of their own. -/
lemma Kind.smooth {k : Kind} (hk : k.Legal) (hX : ContDiffAt ℝ 1 X e) (hB : ContDiffAt ℝ 1 B e) (hb : 0 < B e) :
    ContDiffAt ℝ 1 (fun e => k.fxx (X e) (B e)) e ∧ ContDiffAt ℝ 1 (fun e => k.fxb (X e) (B e)) e ∧
      ContDiffAt ℝ 1 (fun e => k.fbb (X e) (B e)) e := by
  cases k with
  | none => exact ⟨contDiffAt_const, contDiffAt_const, contDiffAt_const⟩
  | exact => exact ⟨hX.exp, contDiffAt_const, (hB.pow 2).inv (pow_ne_zero 2 hb.ne')⟩
  | running => exact ⟨hX.exp, contDiffAt_const, contDiffAt_const⟩
  | failedBy => exact ⟨smooth_qBend.contDiffAt.comp e hX, contDiffAt_const, contDiffAt_const⟩
  | gap τ =>
    have hτ : 0 < τ := hk
    have hw : ContDiffAt ℝ 1 (fun e => gapLog τ (X e) (B e)) e :=
      hX.add (((contDiffAt_const.mul hB).exp.sub contDiffAt_const).log (gapGrown_pos hτ hb).ne')
    have hp : ContDiffAt ℝ 1 (fun e => pull τ (B e)) e :=
      contDiffAt_const.div (contDiffAt_const.sub (contDiffAt_const.mul hB).neg.exp) (gapShare_pos hτ hb).ne'
    have s0 : sinh (τ * B e / 2) ≠ 0 := (sinh_pos_iff.2 (by positivity)).ne'
    have ho : ContDiffAt ℝ 1 (fun e => ownBend τ (B e)) e :=
      contDiffAt_const.mul (contDiffAt_const.div (contDiffAt_const.mul (((contDiffAt_const.mul hB).div_const 2).sinh.pow 2)) (by positivity))
    have h1 := smooth_qBend.contDiffAt.comp e hw
    have h2 := smooth_eps.contDiffAt.comp e hw
    exact ⟨hX.exp.add h1, h1.mul hp, (h1.mul (hp.pow 2)).add (h2.mul ho)⟩

end slopes

/-! ## The second slope along a direction -/

/-- The part of the second slope that `H̄` keeps, along a direction in which `x` moves by `s` and `b` by `t`. -/
noncomputable def Kind.low : Kind → ℝ → ℝ → ℝ → ℝ → ℝ
  | .none, _, _, _, _ => 0
  | .exact, x, b, s, t => exp x * s ^ 2 + (b ^ 2)⁻¹ * t ^ 2
  | .running, x, _, s, _ => exp x * s ^ 2
  | .failedBy, x, _, s, _ => qBend x * s ^ 2
  | .gap τ, x, b, s, t => exp x * s ^ 2 + eps (gapLog τ x b) * ownBend τ b * t ^ 2

/-- The part that it leaves out: `q''(w) w'²` of a unit that failed between two ages. -/
noncomputable def Kind.rest : Kind → ℝ → ℝ → ℝ → ℝ → ℝ
  | .gap τ, x, b, s, t => qBend (gapLog τ x b) * (s + pull τ b * t) ^ 2
  | _, _, _, _, _ => 0

lemma Kind.second (k : Kind) (x b s t : ℝ) :
    k.fxx x b * s ^ 2 + 2 * (k.fxb x b * (s * t)) + k.fbb x b * t ^ 2 = k.low x b s t + k.rest x b s t := by
  cases k <;> simp only [Kind.fxx, Kind.fxb, Kind.fbb, Kind.low, Kind.rest] <;> ring

lemma Kind.rest_nonneg (k : Kind) (x b s t : ℝ) : 0 ≤ k.rest x b s t := by
  cases k <;> simp only [Kind.rest, le_refl]
  exact mul_nonneg (qBend_pos _).le (sq_nonneg _)

lemma Kind.low_nonneg {k : Kind} (hk : k.Legal) {b : ℝ} (hb : 0 < b) (x s t : ℝ) : 0 ≤ k.low x b s t := by
  cases k with
  | none => exact le_rfl
  | exact => simp only [Kind.low]; positivity
  | running => simp only [Kind.low]; positivity
  | failedBy => exact mul_nonneg (qBend_pos _).le (sq_nonneg _)
  | gap τ => exact add_nonneg (by positivity) (mul_nonneg (mul_pos (eps_pos _) (ownBend_pos hk hb)).le (sq_nonneg _))

/-- Whether a kind holds the move of `b` too: a failure at a known age (by `-log b`), or between two (both of its ages). -/
def Kind.HoldsShape : Kind → Prop
  | .exact => True
  | .gap _ => True
  | _ => False

/-- It is 0 only if nothing that the unit speaks of moves. -/
lemma Kind.still {k : Kind} (hk : k.Legal) {x b s t : ℝ} (hb : 0 < b) (h : k.low x b s t = 0) : (k ≠ .none → s = 0) ∧ (k.HoldsShape → t = 0) := by
  cases k with
  | none => exact ⟨fun h => absurd rfl h, fun h => h.elim⟩
  | exact =>
    simp only [Kind.low] at h
    have h1 : 0 ≤ exp x * s ^ 2 := by positivity
    have h2 : 0 ≤ (b ^ 2)⁻¹ * t ^ 2 := by positivity
    have a : exp x * s ^ 2 = 0 := by linarith
    have c : (b ^ 2)⁻¹ * t ^ 2 = 0 := by linarith
    exact ⟨fun _ => by simpa [(exp_pos x).ne'] using a, fun _ => by simpa [hb.ne'] using c⟩
  | running => exact ⟨fun _ => by simpa [Kind.low, (exp_pos x).ne'] using h, fun h => h.elim⟩
  | failedBy => exact ⟨fun _ => by simpa [Kind.low, (qBend_pos x).ne'] using h, fun h => h.elim⟩
  | gap τ =>
    have o := mul_pos (eps_pos (gapLog τ x b)) (ownBend_pos hk hb)
    simp only [Kind.low] at h
    have h1 : 0 ≤ exp x * s ^ 2 := by positivity
    have h2 : 0 ≤ eps (gapLog τ x b) * ownBend τ b * t ^ 2 := mul_nonneg o.le (sq_nonneg _)
    have a : exp x * s ^ 2 = 0 := by linarith
    have c : eps (gapLog τ x b) * ownBend τ b * t ^ 2 = 0 := by linarith
    refine ⟨fun _ => by simpa [(exp_pos x).ne'] using a, fun _ => ?_⟩
    rcases mul_eq_zero.1 c with c | c
    · exact absurd c o.ne'
    · simpa using c

end Surpyval.WeibullRegressions

#print axioms Surpyval.WeibullRegressions.weibull_regression_third_slope
#print axioms Surpyval.WeibullRegressions.weibull_regression_between_slopes
