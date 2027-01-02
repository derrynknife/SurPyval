import SurpyvalProofs.OneCurveBelow

/-!
# Two best answers at one shape

Theorem 5a of `docs/proofs/ph_one_curve.rst` (`two_best_at_one_shape`): a Weibull regression with one
covariate on three failures, two of them right truncated, has two different best answers with the same
shape. So with right truncation the best answers need not lie on one curve in the shape, and the
proof of `ph_peaks_of_curve`, which has no right truncation, does not carry over.

Units with the covariate -1 and 1 failed at the age `exp (-4)`, and are in the data because they failed by
the age 1. One with the covariate 0 failed at the age 1. The numbers are enclosed by the tactic
`dyadic_interval`, whose interval arithmetic Lean's kernel checks.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-- The three failures. -/
noncomputable def threeFailures : List (PHRow 1) :=
  [⟨⟨.failedAt (exp (-4)), 0, (1 : ℝ), 1⟩, ![-1]⟩,
   ⟨⟨.failedAt (exp (-4)), 0, (1 : ℝ), 1⟩, ![1]⟩,
   ⟨⟨.failedAt 1, 0, ⊤, 1⟩, ![0]⟩]

lemma exp_neg_four_lt : exp (-4) < 1 := by rw [exp_lt_one_iff]; norm_num

lemma threeFailures_legal : ∀ r ∈ threeFailures, r.row.Legal := by
  intro r h
  simp only [threeFailures, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl
  · exact ⟨one_pos, le_rfl, exp_pos _, WithTop.coe_le_coe.mpr exp_neg_four_lt.le⟩
  · exact ⟨one_pos, le_rfl, exp_pos _, WithTop.coe_le_coe.mpr exp_neg_four_lt.le⟩
  · exact ⟨one_pos, le_rfl, one_pos, le_top⟩

lemma threeFailures_fullRank : FullRank threeFailures := by
  intro c kappa h
  have h1 := h _ (show _ ∈ threeFailures from List.mem_cons_self) trivial
  have h2 := h _ (show _ ∈ threeFailures from List.mem_cons_of_mem _ List.mem_cons_self) trivial
  simp only [dotProduct, Fin.sum_univ_one, cons_val_fin_one] at h1 h2
  refine ⟨by linarith, funext fun i => ?_⟩
  rw [Fin.fin_one_eq_zero i, Pi.zero_apply]; linarith

/-! ## The log-likelihood as one expression -/

/-- What a truncated failure adds, but for what does not depend on `s`; `q` is `exp (-4 beta)`. -/
noncomputable def cutPart (q s : ℝ) : ℝ := s - q * exp s - log (1 - exp (-exp s))

/-- The log-likelihood in the shape `b`, the log rate `u` and the coefficient `g`. -/
noncomputable def three (b u g : ℝ) : ℝ :=
  3 * log b - 8 * b + 8 + u - exp u + cutPart (exp (-4 * b)) (u + g) + cutPart (exp (-4 * b)) (u - g)

lemma three_symm (b u g : ℝ) : three b u (-g) = three b u g := by
  unfold three; rw [sub_neg_eq_add, ← sub_eq_add_neg]; ring

lemma linLik_three {b : ℝ} (hb : 0 < b) (k : ℝ × (Fin 1 → ℝ)) :
    linLik threeFailures b k = three b k.1 (k.2 0) := by
  have p1 : (exp (-4)) ^ b = exp (-4 * b) := by rw [← exp_mul]
  have cut : ∀ s : ℝ, Row.inLogRate ⟨.failedAt (exp (-4)), 0, (1 : ℝ), 1⟩ b s =
      log b - 4 * b + 4 + cutPart (exp (-4 * b)) s := by
    intro s
    have h1 : log (b * exp (-4 * b) / exp (-4)) = log b - 4 * b + 4 := by
      rw [log_div (by positivity) (exp_ne_zero _), log_mul hb.ne' (exp_ne_zero _), log_exp, log_exp]
      ring
    simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, between]
    rw [log_dens_scaleAt hb (exp_pos s) (exp_pos _), surv_zero hb,
      surv_scaleAt hb (exp_pos s) zero_le_one, one_rpow, one_mul, p1, h1, log_exp, cutPart]
    ring_nf
  have last : ∀ s : ℝ, Row.inLogRate ⟨.failedAt 1, 0, ⊤, 1⟩ b s = log b + s - exp s := by
    intro s
    simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance]
    rw [log_dens_scaleAt hb (exp_pos s) one_pos, window_from_zero hb, one_rpow, log_exp, log_one]
    simp only [mul_one, div_one]; ring
  simp only [linLik, threeFailures, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, cut,
    last, dotProduct, Fin.sum_univ_one, cons_val_fin_one, three]
  rw [show k.1 + k.2 0 * -1 = k.1 - k.2 0 by ring, show k.1 + k.2 0 * 1 = k.1 + k.2 0 by ring,
    show k.1 + k.2 0 * 0 = k.1 by ring]
  ring

/-! ## It has a highest point -/

lemma chance_pos {x : ℝ} (hx : 0 < x) : 0 < 1 - exp (-x) := by
  have : exp (-x) < 1 := by rw [exp_lt_one_iff]; linarith
  linarith

lemma cutPart_le {q : ℝ} (s : ℝ) : cutPart q s ≤ log (1 + exp s) - q * exp s := by
  have hw := exp_pos s
  have h1 := chance_pos hw
  have h2 := add_one_le_exp (exp s)
  have h3 : exp (exp s) * exp (-exp s) = 1 := by rw [← exp_add]; simp
  have h4 : (1 + exp s) * exp (-exp s) ≤ 1 := by nlinarith [exp_pos (-exp s)]
  have h5 : exp s ≤ (1 + exp s) * (1 - exp (-exp s)) := by linarith
  have h6 := log_le_log hw h5
  rw [log_exp, log_mul (by positivity) h1.ne'] at h6
  unfold cutPart; linarith

lemma cutPart_le_two {q s u : ℝ} (hq : 0 < q) (hsu : s ≤ u) : cutPart q s ≤ log 2 + max u 0 := by
  refine (cutPart_le s).trans ?_
  have h1 : 1 + exp s ≤ 2 * exp (max u 0) := by
    have h2 : exp s ≤ exp (max u 0) := exp_le_exp.mpr (hsu.trans (le_max_left _ _))
    have h3 : 1 ≤ exp (max u 0) := one_le_exp (le_max_right _ _)
    linarith
  have h4 := log_le_log (by positivity) h1
  rw [log_mul two_ne_zero (exp_ne_zero _), log_exp] at h4
  linarith [mul_pos hq (exp_pos s)]

/-- For any `t` above 0, by the tangent of the log. -/
lemma cutPart_le_tangent {q s t : ℝ} (ht : 0 < t) :
    cutPart q s ≤ -log t - 1 + t + (t - q) * exp s := by
  refine (cutPart_le s).trans ?_
  have h1 := log_le_sub_one_of_pos (show 0 < t * (1 + exp s) by positivity)
  rw [log_mul ht.ne' (by positivity)] at h1
  linarith

lemma log_le_tangent {x c : ℝ} (hx : 0 < x) (hc : 0 < c) : log x ≤ log c + (x - c) / c := by
  have h := log_le_sub_one_of_pos (div_pos hx hc)
  rw [log_div hx.ne' hc.ne'] at h
  have e : (x - c) / c = x / c - 1 := by field_simp
  rw [e]; linarith

/-- A ceiling for a coefficient at least 0. -/
lemma three_le {b u g : ℝ} (hb : 0 < b) (hg : 0 ≤ g) :
    three b u g ≤ 3 * log b - 4 * b + 8 + log 2 + u + max u 0 - exp u := by
  have hq := exp_pos (-4 * b)
  have hq1 : exp (-4 * b) ≤ 1 := by rw [exp_le_one_iff]; linarith
  have h1 := cutPart_le_tangent (q := exp (-4 * b)) (s := u + g) hq
  rw [log_exp, sub_self, zero_mul] at h1
  have h2 := cutPart_le_two (s := u - g) (u := u) hq (by linarith)
  unfold three; linarith

/-- Out of a box the log-likelihood is below 2. -/
lemma three_far {b u g : ℝ} (hb : 0 < b) (hg : 0 ≤ g)
    (h : b < 1 / 10 ∨ 4 < b ∨ u < -4 ∨ 3 < u ∨ 30 < g) : three b u g < 2 := by
  have h0 := three_le (u := u) hb hg
  have n2 : log 2 < 0.6932 := by dyadic_interval [prec := 40]
  -- the part of the rate is never much
  have hu : u + max u 0 - exp u ≤ -0.6 := by
    rcases le_total u 0 with h1 | h1
    · rw [max_eq_right h1]; linarith [add_one_le_exp u]
    · rw [max_eq_left h1]
      have h2 := add_one_le_exp (u - log 2)
      rw [exp_sub, exp_log two_pos] at h2
      have h3 : 0.693 < log 2 := by dyadic_interval [prec := 40]
      linarith
  -- nor that of the shape
  have hB : 3 * log b - 4 * b ≤ -3.86 := by
    have h1 := log_le_tangent hb (show (0:ℝ) < 3 / 4 by norm_num)
    have h2 : log (3 / 4) < -0.287 := by dyadic_interval [prec := 40]
    have e : (b - 3 / 4) / (3 / 4) = 4 / 3 * b - 1 := by ring
    rw [e] at h1; linarith
  by_cases c1 : b < 1 / 10
  · have h1 := log_lt_log hb c1
    have h2 : log (1 / 10) < -2.3 := by dyadic_interval [prec := 40]
    linarith
  by_cases c2 : 4 < b
  · have h1 := log_le_tangent hb (show (0:ℝ) < 4 by norm_num)
    have h2 : log 4 < 1.39 := by dyadic_interval [prec := 40]
    linarith
  by_cases c3 : u < -4
  · rw [max_eq_right (by linarith)] at h0
    linarith [exp_pos u]
  by_cases c4 : 3 < u
  · rw [max_eq_left (by linarith)] at h0
    have h1 := add_one_le_exp (u - 3)
    have h2 : exp u = exp (u - 3) * exp 3 := by rw [← exp_add]; ring_nf
    have h3 : 20 < exp 3 := by dyadic_interval [prec := 40]
    have h4 : (u - 3 + 1) * 20 ≤ exp u := by
      rw [h2]; exact mul_le_mul h1 h3.le (by norm_num) (exp_pos _).le
    linarith
  have c5 : 30 < g := by tauto
  push Not at c1 c2 c3 c4
  -- with half of `q` for the tangent
  have hq : exp (-16) ≤ exp (-4 * b) := exp_le_exp.mpr (by linarith)
  have hq0 := exp_pos (-16 : ℝ)
  have hw : exp 26 ≤ exp (u + g) := exp_le_exp.mpr (by linarith)
  have h1 := cutPart_le_tangent (q := exp (-4 * b)) (s := u + g) (half_pos hq0)
  have h2 := cutPart_le_two (s := u - g) (u := u) (exp_pos (-4 * b)) (by linarith)
  have h3 : log (exp (-16) / 2) = -16 - log 2 := by
    rw [log_div (exp_ne_zero _) two_ne_zero, log_exp]
  rw [h3] at h1
  have h4 : (exp (-16) / 2 - exp (-4 * b)) * exp (u + g) ≤ -(exp (-16) / 2) * exp 26 := by
    have h5 : exp (-16) / 2 * exp 26 ≤ exp (-16) / 2 * exp (u + g) :=
      mul_le_mul_of_nonneg_left hw (by positivity)
    have h6 : (exp (-16) / 2 - exp (-4 * b)) * exp (u + g) ≤ -(exp (-16) / 2) * exp (u + g) :=
      mul_le_mul_of_nonneg_right (by linarith) (exp_pos _).le
    linarith
  have h7 : exp (-16) / 2 * exp 26 = exp 10 / 2 := by
    rw [div_mul_eq_mul_div, ← exp_add]; norm_num
  have h8 : 10000 < exp 10 := by dyadic_interval [prec := 40]
  have h9 : exp (-16) < 1 := by rw [exp_lt_one_iff]; norm_num
  have hm : max u 0 ≤ 3 := max_le c4 (by norm_num)
  unfold three
  linarith [add_one_le_exp u]

/-- A point that is higher. -/
lemma three_point : 2.13 < three (3 / 4) 0 3 := by
  unfold three cutPart
  have e1 : (-4 : ℝ) * (3 / 4) = -3 := by norm_num
  have e2 : exp (-3) * exp (0 + 3) = 1 := by rw [← exp_add]; norm_num
  have e3 : exp (-3) * exp (0 - 3) = exp (-6) := by rw [← exp_add]; norm_num
  rw [e1, e2, e3, zero_add, zero_sub, exp_zero]
  dyadic_interval [prec := 60]

lemma three_continuous {q : ℝ × ℝ × ℝ} (hb : 0 < q.1) :
    ContinuousAt (fun q : ℝ × ℝ × ℝ => three q.1 q.2.1 q.2.2) q := by
  have cut : ∀ s : ℝ × ℝ × ℝ → ℝ, Continuous s →
      ContinuousAt (fun q : ℝ × ℝ × ℝ => cutPart (exp (-4 * q.1)) (s q)) q := by
    intro s hs
    have h1 : Continuous fun q : ℝ × ℝ × ℝ => 1 - exp (-exp (s q)) := by fun_prop
    have h2 : Continuous fun q : ℝ × ℝ × ℝ => s q - exp (-4 * q.1) * exp (s q) := by fun_prop
    exact h2.continuousAt.sub (h1.continuousAt.log (chance_pos (exp_pos _)).ne')
  have h1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => log q.1) q := continuousAt_fst.log hb.ne'
  have h2 : Continuous fun q : ℝ × ℝ × ℝ => q.2.1 - exp q.2.1 - 8 * q.1 + 8 := by fun_prop
  have h := ((h1.const_mul 3).add h2.continuousAt).add
    ((cut (fun q => q.2.1 + q.2.2) (by fun_prop)).add (cut (fun q => q.2.1 - q.2.2) (by fun_prop)))
  refine h.congr (Eventually.of_forall fun q => ?_)
  simp only [three, Pi.add_apply]; ring

attribute [irreducible] three

lemma three_has_best : ∃ b u g, 0 < b ∧ ∀ b' u' g', 0 < b' → three b' u' g' ≤ three b u g := by
  set K : Set (ℝ × ℝ × ℝ) := Icc (1 / 10) 4 ×ˢ (Icc (-4) 3 ×ˢ Icc (-30) 30) with hK
  have hcomp : IsCompact K := isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)
  have hmem : ((3 / 4 : ℝ), (0 : ℝ), (3 : ℝ)) ∈ K := by
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> norm_num
  obtain ⟨m, hm, hmax⟩ := hcomp.exists_isMaxOn ⟨_, hmem⟩
    (f := fun q : ℝ × ℝ × ℝ => three q.1 q.2.1 q.2.2) fun q hq =>
      (three_continuous (lt_of_lt_of_le (by norm_num) hq.1.1)).continuousWithinAt
  have h1 : three (3 / 4) 0 3 ≤ three m.1 m.2.1 m.2.2 := hmax hmem
  refine ⟨m.1, m.2.1, m.2.2, lt_of_lt_of_le (by norm_num) hm.1.1, fun b u g hb => ?_⟩
  by_cases hin : (b, u, g) ∈ K
  · exact hmax hin
  · have h2 : three b u |g| < 2 := by
      refine three_far hb (abs_nonneg g) ?_
      by_contra hcon
      push Not at hcon
      obtain ⟨c1, c2, c3, c4, c5⟩ := hcon
      exact hin ⟨⟨c1, c2⟩, ⟨c3, c4⟩, abs_le.mp c5⟩
    have h3 : three b u |g| = three b u g := by
      rcases abs_choice g with h | h <;> rw [h]
      exact three_symm b u g
    linarith [three_point]

/-! ## Not with the coefficient 0 -/

/-- A concave function that is as high at `p` as at `p - h` and `p + h` is nowhere higher than twice
its value at `p` less the lower of those two. -/
lemma concave_ceiling_univ {f : ℝ → ℝ} (hf : ConcaveOn ℝ univ f) {p h M : ℝ} (hh : 0 < h)
    (h0 : f (p - h) ≤ f p) (h2 : f (p + h) ≤ f p) (hM0 : 2 * f p - f (p - h) < M)
    (hM2 : 2 * f p - f (p + h) < M) : ∀ x, f x < M := by
  -- on the far side of `q` from `r` the function is below the line through the two
  have line : ∀ x q r u : ℝ, 0 ≤ u → q - x = u * (r - q) →
      f x ≤ f q + u * (f q - f r) := by
    intro x q r u hu he
    have hu1 : 0 < 1 + u := by linarith
    have h := hf.2 (mem_univ x) (mem_univ r) (show (0:ℝ) ≤ 1 / (1 + u) by positivity)
      (show (0:ℝ) ≤ u / (1 + u) by positivity) (by field_simp)
    have e : 1 / (1 + u) * x + u / (1 + u) * r = q := by field_simp; linarith
    simp only [smul_eq_mul] at h
    rw [e] at h
    have h' := mul_le_mul_of_nonneg_left h hu1.le
    have e2 : (1 + u) * (1 / (1 + u) * f x + u / (1 + u) * f r) = f x + u * f r := by field_simp
    rw [e2] at h'
    linarith
  intro x
  rcases le_total x p with hxp | hxp
  · by_cases h3 : p - h ≤ x
    · have hu : (p - x) / h ≤ 1 := by rw [div_le_one hh]; linarith
      have h4 := line x p (p + h) ((p - x) / h)
        (div_nonneg (by linarith) hh.le) (by field_simp; ring)
      have h5 := mul_le_mul_of_nonneg_right hu (sub_nonneg.mpr h2)
      linarith
    · have h4 := line x (p - h) p ((p - h - x) / h)
        (div_nonneg (by linarith) hh.le) (by field_simp; ring)
      have h5 := mul_nonneg (show 0 ≤ (p - h - x) / h from div_nonneg (by linarith) hh.le)
        (sub_nonneg.mpr h0)
      linarith
  · by_cases h3 : x ≤ p + h
    · have hu : (x - p) / h ≤ 1 := by rw [div_le_one hh]; linarith
      have h4 := line x p (p - h) ((x - p) / h)
        (div_nonneg (by linarith) hh.le) (by field_simp; ring)
      have h5 := mul_le_mul_of_nonneg_right hu (sub_nonneg.mpr h0)
      linarith
    · have h4 := line x (p + h) p ((x - p - h) / h)
        (div_nonneg (by linarith) hh.le) (by field_simp; ring)
      have h5 := mul_nonneg (show 0 ≤ (x - p - h) / h from div_nonneg (by linarith) hh.le)
        (sub_nonneg.mpr h2)
      linarith

/-- The part of the rate, with the coefficient 0. -/
noncomputable def level (c u : ℝ) : ℝ := 3 * u - 2 * log (1 - exp (-exp u)) - c * exp u

lemma concave_level {c : ℝ} (hc : 1 ≤ c) : ConcaveOn ℝ univ (level c) := by
  have d1 : ∀ u, HasDerivAt (level c) (3 - 2 * massLogSlope 1 u - c * exp u) u := by
    intro u
    have h1 := (hasDeriv_massLog one_pos u).1
    have h2 : HasDerivAt (fun u : ℝ => 3 * u) 3 u := by simpa using (hasDerivAt_id u).const_mul 3
    have h := (h2.sub (h1.const_mul 2)).sub ((hasDerivAt_exp u).const_mul c)
    refine h.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    simp [level, logMass]
  have d2 : ∀ u, HasDerivAt (fun u => 3 - 2 * massLogSlope 1 u - c * exp u)
      ((1 - c) * exp u - 2 * hump (1 * exp u)) u := by
    intro u
    have h := (((hasDeriv_massLog one_pos u).2.const_mul 2).const_sub 3).sub
      ((hasDerivAt_exp u).const_mul c)
    exact h.congr_deriv (by ring)
  apply concaveOn_of_hasDerivWithinAt2_nonpos convex_univ
    (f' := fun u => 3 - 2 * massLogSlope 1 u - c * exp u)
    (f'' := fun u => (1 - c) * exp u - 2 * hump (1 * exp u))
  · exact fun u _ => (d1 u).continuousAt.continuousWithinAt
  · exact fun u _ => (d1 u).hasDerivWithinAt
  · exact fun u _ => (d2 u).hasDerivWithinAt
  · intro u _
    have h1 := hump_pos (show 0 < 1 * exp u by rw [one_mul]; exact exp_pos u)
    have h2 := mul_nonneg (show 0 ≤ c - 1 by linarith) (exp_pos u).le
    linarith

/-- From three values, each in an interval. -/
lemma level_below {c p : ℝ} (hc : 1 ≤ c) {l₀ u₀ l₁ u₁ l₂ u₂ M : ℝ}
    (h₀ : level c (p - 1 / 10) ∈ Icc l₀ u₀) (h₁ : level c p ∈ Icc l₁ u₁)
    (h₂ : level c (p + 1 / 10) ∈ Icc l₂ u₂) (c₀ : u₀ ≤ l₁) (c₂ : u₂ ≤ l₁)
    (m₀ : 2 * u₁ - l₀ < M) (m₂ : 2 * u₁ - l₂ < M) : ∀ u, level c u < M :=
  concave_ceiling_univ (concave_level hc) (by norm_num) (h₀.2.trans (c₀.trans h₁.1))
    (h₂.2.trans (c₂.trans h₁.1)) (by linarith [h₁.2, h₀.1]) (by linarith [h₁.2, h₂.1])

lemma level_one : ∀ u, level 1 u < 0.46 :=
  level_below (p := 19 / 20) (by norm_num)
    (show level 1 (19 / 20 - 1 / 10) ∈ Icc (0.412) (0.414) by unfold level; dyadic_interval [prec := 40])
    (show level 1 (19 / 20) ∈ Icc (0.420) (0.422) by unfold level; dyadic_interval [prec := 40])
    (show level 1 (19 / 20 + 1 / 10) ∈ Icc (0.410) (0.411) by unfold level; dyadic_interval [prec := 40])
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

lemma level_more : ∀ u, level 1.18 u < 0.07 :=
  level_below (p := 7 / 10) (by norm_num)
    (show level 1.18 (7 / 10 - 1 / 10) ∈ Icc (0.002) (0.003) by unfold level; dyadic_interval [prec := 40])
    (show level 1.18 (7 / 10) ∈ Icc (0.010) (0.011) by unfold level; dyadic_interval [prec := 40])
    (show level 1.18 (7 / 10 + 1 / 10) ∈ Icc (0.002) (0.003) by unfold level; dyadic_interval [prec := 40])
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

lemma three_zero_lt {b u : ℝ} (hb : 0 < b) : three b u 0 < 2.13 := by
  set q := exp (-4 * b) with hq
  have hq0 : 0 < q := exp_pos _
  have e : three b u 0 = 3 * log b - 8 * b + 8 + level (1 + 2 * q) u := by
    simp only [three, cutPart, level, add_zero, sub_zero, ← hq]; ring
  have less : ∀ c, c ≤ 1 + 2 * q → level (1 + 2 * q) u ≤ level c u := by
    intro c hc
    have := mul_le_mul_of_nonneg_right hc (exp_pos u).le
    unfold level; linarith
  rw [e]
  by_cases h : 6 / 10 ≤ b
  · have h1 := log_le_tangent hb (show (0:ℝ) < 6 / 10 by norm_num)
    have h2 : log (6 / 10) < -0.51 := by dyadic_interval [prec := 40]
    have h3 := less 1 (by linarith)
    have h4 := level_one u
    have e1 : (b - 6 / 10) / (6 / 10) = 5 / 3 * b - 1 := by ring
    rw [e1] at h1
    linarith
  · have h1 := log_le_tangent hb (show (0:ℝ) < 3 / 8 by norm_num)
    have h2 : log (3 / 8) < -0.98 := by dyadic_interval [prec := 40]
    have h3 : 0.09 < q := by
      have h4 : exp (-2.4) ≤ q := exp_le_exp.mpr (by linarith)
      have h5 : 0.09 < exp (-2.4) := by dyadic_interval [prec := 40]
      linarith
    have h4 := less 1.18 (by linarith)
    have h5 := level_more u
    have e1 : (b - 3 / 8) / (3 / 8) = 8 / 3 * b - 1 := by ring
    rw [e1] at h1
    linarith

/-! ## The theorem -/

/-- **Theorem 5a.** The three failures are legal rows and their covariate has full rank, and there are a
scale, a shape and a coefficient other than 0 that are a best answer, and stay one if the coefficient
changes its sign: no other regression is more likely than the one or the other. So there are two best
answers with one shape. -/
theorem two_best_at_one_shape :
    (∀ r ∈ threeFailures, r.row.Legal) ∧ FullRank threeFailures ∧
    ∃ alpha beta gamma : ℝ, 0 < alpha ∧ 0 < beta ∧ gamma ≠ 0 ∧
      ∀ (a b : ℝ) (g : Fin 1 → ℝ), 0 < a → 0 < b →
        phLogLik threeFailures a b g ≤ phLogLik threeFailures alpha beta ![gamma] ∧
        phLogLik threeFailures a b g ≤ phLogLik threeFailures alpha beta ![-gamma] := by
  refine ⟨threeFailures_legal, threeFailures_fullRank, ?_⟩
  obtain ⟨b, u, g, hb, hmax⟩ := three_has_best
  have hg : g ≠ 0 := by
    rintro rfl
    have h1 := hmax (3 / 4) 0 3 (by norm_num)
    linarith [three_point, three_zero_lt (u := u) hb]
  have val : ∀ x : ℝ, phLogLik threeFailures (scaleAt b (exp u)) b ![x] = three b u x := by
    intro x
    rw [phLogLik_rate, linLik_three hb]; simp
  refine ⟨scaleAt b (exp u), b, g, scaleAt_pos (exp_pos u), hb, hg, fun a' b' g' ha' hb' => ?_⟩
  rw [val, val, three_symm, phLogLik_eq _ ha' hb', linLik_three hb']
  exact ⟨hmax _ _ _ hb', hmax _ _ _ hb'⟩

end Surpyval

#print axioms Surpyval.two_best_at_one_shape
