import Mathlib

/-!
# The law behind a location and scale family

The page "Proofs That a Fit Has a Solution" (`docs/Proofs That a Fit Has a Solution.rst`), its part "The families and the
data" and Lemmas 1 and 2, for every law of the line at once.

A `Law` has a density `φ = exp h` above 0 everywhere, with `h` strictly concave: `h` has the slope `h'`, and `h'` falls
strictly. (The page has a continuous `h''` below 0, which is more.) `F` is its distribution function. The families of
the page are members of this in `FirstPageFamilies.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.FirstPageLaw

/-- A law of the line with the density `exp (h w)`, `h` strictly concave, and the distribution function `F`. -/
structure Law where
  /-- the log of the density -/
  h : ℝ → ℝ
  /-- its slope -/
  h' : ℝ → ℝ
  /-- the distribution function -/
  F : ℝ → ℝ
  slope : ∀ w, HasDerivAt h (h' w) w
  falls : StrictAnti h'
  dens : ∀ w, HasDerivAt F (exp (h w)) w
  bot : Tendsto F atBot (𝓝 0)
  top : Tendsto F atTop (𝓝 1)

namespace Law

variable (L : Law)

/-- The density. -/
noncomputable def φ (w : ℝ) : ℝ := exp (L.h w)

lemma φ_pos (w : ℝ) : 0 < L.φ w := exp_pos _

lemma hasDeriv_φ (w : ℝ) : HasDerivAt L.φ (L.φ w * L.h' w) w := (L.slope w).exp

lemma hasDeriv_F (w : ℝ) : HasDerivAt L.F (L.φ w) w := L.dens w

lemma continuous_F : Continuous L.F := continuous_iff_continuousAt.mpr fun w => (L.dens w).continuousAt

lemma continuous_h : Continuous L.h := continuous_iff_continuousAt.mpr fun w => (L.slope w).continuousAt

lemma continuous_φ : Continuous L.φ := L.continuous_h.rexp

lemma F_mono : StrictMono L.F := strictMono_of_hasDerivAt_pos L.dens fun _ => exp_pos _

lemma F_pos (w : ℝ) : 0 < L.F w :=
  lt_of_le_of_lt (L.F_mono.monotone.le_of_tendsto L.bot (w - 1)) (L.F_mono (by linarith))

lemma F_lt_one (w : ℝ) : L.F w < 1 :=
  lt_of_lt_of_le (L.F_mono (show w < w + 1 by linarith)) (L.F_mono.monotone.ge_of_tendsto L.top (w + 1))

/-- `h` is strictly concave. -/
lemma strictConcave_h : StrictConcaveOn ℝ univ L.h := by
  refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ L.continuous_h.continuousOn ?_
  have : deriv L.h = L.h' := funext fun w => (L.slope w).deriv
  rw [this]; exact L.falls.strictAntiOn _

/-- `h` lies below its tangents. -/
lemma h_le (p w : ℝ) : L.h w ≤ L.h p + L.h' p * (w - p) := by
  rcases lt_trichotomy w p with hw | rfl | hw
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope L.h L.h' hw L.continuous_h.continuousOn fun x _ => L.slope x
    have := L.falls hc.2
    rw [eq_div_iff (by linarith)] at e
    nlinarith
  · simp
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope L.h L.h' hw L.continuous_h.continuousOn fun x _ => L.slope x
    have := L.falls hc.1
    rw [eq_div_iff (by linarith)] at e
    nlinarith

/-! ## Three inequalities between a density and a chance -/

/-- Between `p` and `q` the density rises by less than its slope's log at `p`, and more than that at `q`, times the chance. -/
lemma rise {p q : ℝ} (hpq : p < q) :
    L.h' q * (L.F q - L.F p) < L.φ q - L.φ p ∧ L.φ q - L.φ p < L.h' p * (L.F q - L.F p) := by
  constructor
  · have key : StrictMonoOn (fun w => L.φ w - L.h' q * L.F w) (Icc p q) := by
      refine strictMonoOn_of_hasDerivWithinAt_pos (f' := fun w => L.φ w * (L.h' w - L.h' q)) (convex_Icc p q) ?_ ?_ ?_
      · exact (L.continuous_φ.sub (continuous_const.mul L.continuous_F)).continuousOn
      · intro w _
        exact (((L.hasDeriv_φ w).sub ((L.hasDeriv_F w).const_mul _)).congr_deriv (by ring)).hasDerivWithinAt
      · intro w hw
        rw [interior_Icc] at hw
        exact mul_pos (L.φ_pos w) (sub_pos.mpr (L.falls hw.2))
    have := key (left_mem_Icc.mpr hpq.le) (right_mem_Icc.mpr hpq.le) hpq
    simp only at this; linarith
  · have key : StrictAntiOn (fun w => L.φ w - L.h' p * L.F w) (Icc p q) := by
      refine strictAntiOn_of_hasDerivWithinAt_neg (f' := fun w => L.φ w * (L.h' w - L.h' p)) (convex_Icc p q) ?_ ?_ ?_
      · exact (L.continuous_φ.sub (continuous_const.mul L.continuous_F)).continuousOn
      · intro w _
        exact (((L.hasDeriv_φ w).sub ((L.hasDeriv_F w).const_mul _)).congr_deriv (by ring)).hasDerivWithinAt
      · intro w hw
        rw [interior_Icc] at hw
        exact mul_neg_of_pos_of_neg (L.φ_pos w) (sub_neg.mpr (L.falls hw.1))
    have := key (left_mem_Icc.mpr hpq.le) (right_mem_Icc.mpr hpq.le) hpq
    simp only at this; linarith

/-- The same from the lower end of the line. -/
lemma rise_bot (q : ℝ) : L.h' q * L.F q < L.φ q := by
  have h1 := (L.rise (show q - 1 < q by linarith)).1
  have h2 : 0 ≤ L.φ (q - 1) - L.h' q * L.F (q - 1) := by
    have t : Tendsto (fun w => -(L.h' q * L.F w)) atBot (𝓝 0) := by simpa using (L.bot.const_mul (L.h' q)).neg
    refine le_of_tendsto t ?_
    filter_upwards [Iio_mem_atBot (q - 1)] with w hw
    have h3 := (L.rise (show w < q - 1 from hw)).1
    have h4 : L.h' q * (L.F (q - 1) - L.F w) ≤ L.h' (q - 1) * (L.F (q - 1) - L.F w) :=
      mul_le_mul_of_nonneg_right (L.falls (show q - 1 < q by linarith)).le (sub_nonneg.mpr (L.F_mono hw).le)
    nlinarith [L.φ_pos w]
  nlinarith

/-- The same up to the upper end of the line. -/
lemma rise_top (p : ℝ) : -L.φ p < L.h' p * (1 - L.F p) := by
  have h1 := (L.rise (show p < p + 1 by linarith)).2
  have h2 : 0 ≤ L.φ (p + 1) + L.h' p * (1 - L.F (p + 1)) := by
    have t : Tendsto (fun w => L.h' p * (1 - L.F w)) atTop (𝓝 0) := by
      simpa using (L.top.const_sub 1).const_mul (L.h' p)
    refine le_of_tendsto t ?_
    filter_upwards [Ioi_mem_atTop (p + 1)] with w hw
    have h3 := (L.rise (show p + 1 < w from hw)).2
    have h4 : L.h' (p + 1) * (L.F w - L.F (p + 1)) ≤ L.h' p * (L.F w - L.F (p + 1)) :=
      mul_le_mul_of_nonneg_right (L.falls (show p < p + 1 by linarith)).le (sub_nonneg.mpr (L.F_mono hw).le)
    nlinarith [L.φ_pos w]
  nlinarith

/-! ## Lemma 1 -/

/-- The log of `G` is strictly concave where `G > 0` and `G G'' < G' ^ 2`. -/
lemma _root_.Surpyval.FirstPageLaw.strictConcave_log {D : Set ℝ} (hD : Convex ℝ D) {G G1 G2 : ℝ → ℝ}
    (h1 : ∀ t, HasDerivAt G (G1 t) t) (h2 : ∀ t, HasDerivAt G1 (G2 t) t) (hp : ∀ t ∈ D, 0 < G t)
    (hn : ∀ t ∈ D, G2 t * G t < G1 t ^ 2) : StrictConcaveOn ℝ D fun t => log (G t) := by
  have hc : Continuous G := continuous_iff_continuousAt.mpr fun t => (h1 t).continuousAt
  refine strictConcaveOn_of_deriv2_neg' hD (hc.continuousOn.log fun t ht => (hp t ht).ne') fun t ht => ?_
  have e : deriv (fun t => log (G t)) =ᶠ[𝓝 t] fun t => G1 t / G t := by
    filter_upwards [hc.continuousAt.eventually (lt_mem_nhds (hp t ht))] with u hu
    exact ((h1 u).log hu.ne').deriv
  have d : HasDerivAt (fun t => G1 t / G t) ((G2 t * G t - G1 t * G1 t) / G t ^ 2) t := (h2 t).div (h1 t) (hp t ht).ne'
  rw [Function.iterate_succ, Function.iterate_one, Function.comp_apply, e.deriv_eq, d.deriv]
  exact div_neg_of_neg_of_pos (by nlinarith [hn t ht]) (pow_pos (hp t ht) 2)

private lemma line (p y t : ℝ) : HasDerivAt (fun t => p + t * y) y t := by
  simpa using ((hasDerivAt_id t).mul_const y).const_add p

private lemma line_F (p y t : ℝ) : HasDerivAt (fun t => L.F (p + t * y)) (L.φ (p + t * y) * y) t :=
  (L.hasDeriv_F _).comp t (line p y t)

private lemma line_φ (p y t : ℝ) :
    HasDerivAt (fun t => L.φ (p + t * y) * y) (L.φ (p + t * y) * L.h' (p + t * y) * y * y) t :=
  ((L.hasDeriv_φ _).comp t (line p y t)).mul_const y

/-- Along a line of intervals the log of the chance is strictly concave, if an end moves. -/
lemma strictConcave_interval {p q x y : ℝ} (hxy : x ≠ 0 ∨ y ≠ 0) {D : Set ℝ} (hD : Convex ℝ D)
    (h : ∀ t ∈ D, p + t * y < q + t * x) :
    StrictConcaveOn ℝ D fun t => log (L.F (q + t * x) - L.F (p + t * y)) := by
  refine strictConcave_log hD (fun t => (L.line_F q x t).sub (L.line_F p y t))
    (fun t => (L.line_φ q x t).sub (L.line_φ p y t)) (fun t ht => sub_pos.mpr (L.F_mono (h t ht))) fun t ht => ?_
  obtain ⟨r1, r2⟩ := L.rise (h t ht)
  have hQ := L.φ_pos (q + t * x)
  have hP := L.φ_pos (p + t * y)
  set Q := L.φ (q + t * x)
  set P := L.φ (p + t * y)
  set I := L.F (q + t * x) - L.F (p + t * y)
  set a := L.h' (q + t * x)
  set b := L.h' (p + t * y)
  -- `Q (Q - a I) > Q P` and `P (P + b I) > P Q`
  have k1 : 0 < Q * (Q - P - a * I) := mul_pos hQ (by linarith)
  have k2 : 0 < P * (b * I - (Q - P)) := mul_pos hP (by linarith)
  have e : (Q * x - P * y) ^ 2 - (Q * a * x * x - P * b * y * y) * I
      = Q * (Q - P - a * I) * x ^ 2 + P * (b * I - (Q - P)) * y ^ 2 + P * Q * (x - y) ^ 2 := by ring
  have : 0 < Q * (Q - P - a * I) * x ^ 2 + P * (b * I - (Q - P)) * y ^ 2 := by
    rcases hxy with hx | hy
    · have := mul_pos k1 (by positivity : 0 < x ^ 2)
      have := mul_nonneg k2.le (sq_nonneg y)
      linarith
    · have := mul_pos k2 (by positivity : 0 < y ^ 2)
      have := mul_nonneg k1.le (sq_nonneg x)
      linarith
  have := mul_nonneg (mul_pos hP hQ).le (sq_nonneg (x - y))
  linarith

/-- The same for the chance to be at most an end that moves. -/
lemma strictConcave_below {q x : ℝ} (hx : x ≠ 0) {D : Set ℝ} (hD : Convex ℝ D) :
    StrictConcaveOn ℝ D fun t => log (L.F (q + t * x)) := by
  refine strictConcave_log hD (L.line_F q x) (L.line_φ q x) (fun t _ => L.F_pos _) fun t _ => ?_
  have h := L.rise_bot (q + t * x)
  have hQ := L.φ_pos (q + t * x)
  have := mul_pos (mul_pos hQ (sub_pos.mpr h)) (by positivity : 0 < x ^ 2)
  nlinarith

/-- The same for the chance to be above an end that moves. -/
lemma strictConcave_above {p y : ℝ} (hy : y ≠ 0) {D : Set ℝ} (hD : Convex ℝ D) :
    StrictConcaveOn ℝ D fun t => log (1 - L.F (p + t * y)) := by
  refine strictConcave_log hD (fun t => (L.line_F p y t).const_sub 1) (fun t => (L.line_φ p y t).neg)
    (fun t _ => sub_pos.mpr (L.F_lt_one _)) fun t _ => ?_
  have h := L.rise_top (p + t * y)
  have hQ := L.φ_pos (p + t * y)
  have := mul_pos (mul_pos hQ (show 0 < L.φ (p + t * y) + L.h' (p + t * y) * (1 - L.F (p + t * y)) by linarith))
    (by positivity : 0 < y ^ 2)
  nlinarith

/-! ### An interval with ends that may be infinite -/

/-- The distribution function on the line with its two ends. -/
noncomputable def Fe : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (w : ℝ) => L.F w

@[simp] lemma Fe_bot : L.Fe ⊥ = 0 := rfl
@[simp] lemma Fe_top : L.Fe ⊤ = 1 := rfl
@[simp] lemma Fe_coe (w : ℝ) : L.Fe (w : EReal) = L.F w := rfl

lemma Fe_mono : StrictMono L.Fe := by
  intro p q h
  induction p <;> induction q <;> simp_all [L.F_pos, L.F_lt_one, L.F_mono.lt_iff_lt]

/-- The chance of the interval from `p` to `q`: the integral of the density over it. -/
noncomputable def chance (p q : EReal) : ℝ := L.Fe q - L.Fe p

lemma chance_pos {p q : EReal} (h : p < q) : 0 < L.chance p q := sub_pos.mpr (L.Fe_mono h)

lemma chance_le_one (p q : EReal) : L.chance p q ≤ 1 := by
  have h1 : L.Fe q ≤ 1 := L.Fe_top ▸ L.Fe_mono.monotone le_top
  have h2 : 0 ≤ L.Fe p := L.Fe_bot ▸ L.Fe_mono.monotone bot_le
  unfold chance; linarith

/-- For finite ends it is the integral of the density. -/
lemma chance_eq_integral (p q : ℝ) : L.chance p q = ∫ w in p..q, L.φ w :=
  (intervalIntegral.integral_eq_sub_of_hasDerivAt (fun w _ => L.hasDeriv_F w)
    (L.continuous_φ.intervalIntegrable _ _)).symm

/-- So it is from the lower end of the line on, -/
lemma chance_eq_integral_bot (q : ℝ) : L.chance ⊥ q = ∫ w in Iic q, L.φ w := by
  have hi : MeasureTheory.IntegrableOn L.φ (Iic q) :=
    MeasureTheory.integrableOn_Iic_of_intervalIntegral_norm_bounded 1 q
      (fun _ => (L.continuous_φ.intervalIntegrable _ _).1) tendsto_id (Eventually.of_forall fun p => by
        simp only [norm_of_nonneg (L.φ_pos _).le, id]
        rw [← L.chance_eq_integral]; exact L.chance_le_one _ _)
  rw [MeasureTheory.integral_Iic_of_hasDerivAt_of_tendsto' (fun w _ => L.hasDeriv_F w) hi L.bot]
  simp [chance]

/-- and to its upper end; -/
lemma chance_eq_integral_top (p : ℝ) : L.chance p ⊤ = ∫ w in Ioi p, L.φ w := by
  have hi : MeasureTheory.IntegrableOn L.φ (Ioi p) :=
    MeasureTheory.integrableOn_Ioi_deriv_of_nonneg' (fun w _ => L.hasDeriv_F w) (fun w _ => (L.φ_pos w).le) L.top
  rw [MeasureTheory.integral_Ioi_of_hasDerivAt_of_tendsto' (fun w _ => L.hasDeriv_F w) hi L.top]
  simp [chance]

/-- **Lemma 1** of "Proofs That a Fit Has a Solution", for two finite ends. The log of the chance of an interval is strictly
concave in its two ends: between two different intervals it is above the line through the values at the two. -/
theorem interval_log_concave {p₀ q₀ p₁ q₁ : ℝ} (h₀ : p₀ < q₀) (h₁ : p₁ < q₁) (hne : p₀ ≠ p₁ ∨ q₀ ≠ q₁) {s t : ℝ}
    (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    s * log (L.chance p₀ q₀) + t * log (L.chance p₁ q₁)
      < log (L.chance ((s * p₀ + t * p₁ : ℝ) : EReal) ((s * q₀ + t * q₁ : ℝ) : EReal)) := by
  have hxy : q₁ - q₀ ≠ 0 ∨ p₁ - p₀ ≠ 0 := by
    rcases hne with h | h
    · exact Or.inr (sub_ne_zero.mpr h.symm)
    · exact Or.inl (sub_ne_zero.mpr h.symm)
  have := (L.strictConcave_interval (p := p₀) (q := q₀) hxy (convex_Icc 0 1) fun u hu => by
    nlinarith [mul_nonneg hu.1 (sub_pos.mpr h₁).le, mul_nonneg (sub_nonneg.mpr hu.2) (sub_pos.mpr h₀).le, hu.1, hu.2]).2
    (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_ne_one hs ht hst
  simp only [smul_eq_mul, zero_mul, add_zero, one_mul, mul_zero, zero_add, mul_one, add_sub_cancel] at this
  obtain rfl : s = 1 - t := by linarith
  simp only [chance, Fe_coe]
  rw [show (1 - t) * q₀ + t * q₁ = q₀ + t * (q₁ - q₀) by ring, show (1 - t) * p₀ + t * p₁ = p₀ + t * (p₁ - p₀) by ring]
  exact this

/-- **Lemma 1**, for an interval that begins at `-∞`. -/
theorem below_log_concave {q₀ q₁ : ℝ} (hne : q₀ ≠ q₁) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    s * log (L.chance ⊥ q₀) + t * log (L.chance ⊥ q₁) < log (L.chance ⊥ ((s * q₀ + t * q₁ : ℝ) : EReal)) := by
  have := (L.strictConcave_below (q := q₀) (sub_ne_zero.mpr hne.symm) (convex_Icc 0 1)).2
    (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_ne_one hs ht hst
  simp only [smul_eq_mul, zero_mul, add_zero, one_mul, mul_zero, zero_add, mul_one, add_sub_cancel] at this
  obtain rfl : s = 1 - t := by linarith
  simp only [chance, Fe_coe, Fe_bot, sub_zero]
  rwa [show (1 - t) * q₀ + t * q₁ = q₀ + t * (q₁ - q₀) by ring]

/-- **Lemma 1**, for an interval that goes on to `∞`. -/
theorem above_log_concave {p₀ p₁ : ℝ} (hne : p₀ ≠ p₁) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    s * log (L.chance p₀ ⊤) + t * log (L.chance p₁ ⊤) < log (L.chance ((s * p₀ + t * p₁ : ℝ) : EReal) ⊤) := by
  have := (L.strictConcave_above (p := p₀) (sub_ne_zero.mpr hne.symm) (convex_Icc 0 1)).2
    (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_ne_one hs ht hst
  simp only [smul_eq_mul, zero_mul, add_zero, one_mul, mul_zero, zero_add, mul_one, add_sub_cancel] at this
  obtain rfl : s = 1 - t := by linarith
  simp only [chance, Fe_coe, Fe_top]
  rwa [show (1 - t) * p₀ + t * p₁ = p₀ + t * (p₁ - p₀) by ring]

/-! ## Lemma 2 -/

lemma falls_somewhere : ∃ c, L.h' c < 0 := by
  by_contra! hn
  have hm : Monotone L.φ := monotone_of_hasDerivAt_nonneg L.hasDeriv_φ fun w => mul_nonneg (L.φ_pos w).le (hn w)
  have h0 := L.φ_pos 0
  have hmono : MonotoneOn (fun w => L.F w - L.φ 0 * w) (Ici 0) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (f' := fun w => L.φ w - L.φ 0) (convex_Ici 0) ?_ ?_ ?_
    · exact (L.continuous_F.sub (continuous_const.mul continuous_id)).continuousOn
    · intro w _
      exact (((L.hasDeriv_F w).sub ((hasDerivAt_id w).const_mul _)).congr_deriv (by simp)).hasDerivWithinAt
    · intro w hw
      rw [interior_Ici] at hw
      exact sub_nonneg.mpr (hm (le_of_lt hw))
  have := hmono (self_mem_Ici) (show (0 : ℝ) ≤ 1 / L.φ 0 by positivity) (by positivity : (0 : ℝ) ≤ 1 / L.φ 0)
  simp only [mul_zero, sub_zero] at this
  rw [mul_one_div_cancel h0.ne'] at this
  linarith [L.F_pos 0, L.F_lt_one (1 / L.φ 0)]

/-- The mirror image of a law. -/
noncomputable def mirror : Law where
  h w := L.h (-w)
  h' w := -L.h' (-w)
  F w := 1 - L.F (-w)
  slope w := ((L.slope (-w)).comp w (hasDerivAt_neg w)).congr_deriv (by ring)
  falls u v huv := neg_lt_neg (L.falls (neg_lt_neg huv))
  dens w := (((L.dens (-w)).comp w (hasDerivAt_neg w)).const_sub 1).congr_deriv (by ring)
  bot := by simpa using (L.top.comp tendsto_neg_atBot_atTop).const_sub 1
  top := by simpa using (L.bot.comp tendsto_neg_atTop_atBot).const_sub 1

lemma rises_somewhere : ∃ c, 0 < L.h' c := by
  obtain ⟨c, hc⟩ := L.mirror.falls_somewhere
  exact ⟨-c, neg_neg_iff_pos.mp hc⟩

/-- The density falls at least as fast as an exponential law to both sides. -/
theorem density_tails : ∃ A B : ℝ, 0 < A ∧ 0 < B ∧ ∀ w, L.φ w ≤ A * exp (-B * |w|) := by
  obtain ⟨c, hc⟩ := L.falls_somewhere
  obtain ⟨d, hd⟩ := L.rises_somewhere
  refine ⟨exp (max (L.h c - L.h' c * c) (L.h d - L.h' d * d)), min (-L.h' c) (L.h' d), exp_pos _,
    lt_min (by linarith) hd, fun w => ?_⟩
  rw [← exp_add]
  refine exp_le_exp.mpr ?_
  rcases le_total 0 w with hw | hw
  · rw [abs_of_nonneg hw]
    have h1 := L.h_le c w
    have h2 := le_max_left (L.h c - L.h' c * c) (L.h d - L.h' d * d)
    have h3 := mul_le_mul_of_nonneg_right (min_le_left (-L.h' c) (L.h' d)) hw
    nlinarith
  · rw [abs_of_nonpos hw]
    have h1 := L.h_le d w
    have h2 := le_max_right (L.h c - L.h' c * c) (L.h d - L.h' d * d)
    have h3 := mul_le_mul_of_nonneg_right (min_le_right (-L.h' c) (L.h' d)) (neg_nonneg.mpr hw)
    nlinarith

lemma F_tail {A B : ℝ} (hB : 0 < B) (h : ∀ w, L.φ w ≤ A * exp (-B * |w|)) {w : ℝ} (hw : w ≤ 0) :
    L.F w ≤ A / B * exp (B * w) := by
  have key : MonotoneOn (fun w => A / B * exp (B * w) - L.F w) (Iic 0) := by
    have hd : ∀ w, HasDerivAt (fun w => A / B * exp (B * w) - L.F w) (A * exp (B * w) - L.φ w) w := fun w => by
      have := (((hasDerivAt_id w).const_mul B).exp.const_mul (A / B)).sub (L.hasDeriv_F w)
      refine this.congr_deriv ?_
      simp only [id, mul_one]; field_simp
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Iic 0)
      (continuous_iff_continuousAt.mpr fun w => (hd w).continuousAt).continuousOn (fun w _ => (hd w).hasDerivWithinAt) ?_
    intro w hw
    rw [interior_Iic] at hw
    have := h w
    rw [abs_of_neg hw] at this
    rw [show B * w = -B * -w by ring]; linarith
  have t : Tendsto (fun w => A / B * exp (B * w) - L.F w) atBot (𝓝 0) := by
    simpa using ((tendsto_exp_atBot.comp (tendsto_id.const_mul_atBot hB)).const_mul (A / B)).sub L.bot
  have := le_of_tendsto t (b := A / B * exp (B * w) - L.F w) (by
    filter_upwards [Iic_mem_atBot w] with u hu
    exact key (le_trans hu hw) hw hu)
  linarith

/-- **Lemma 2** of "Proofs That a Fit Has a Solution". There are `A, B > 0` with `φ w ≤ A e^(-B |w|)` for every `w`, and an
interval whose points all have `|w| ≥ D` has a chance of at most `(2 A / B) e^(-B D)`. -/
theorem law_tails : ∃ A B : ℝ, 0 < A ∧ 0 < B ∧ (∀ w, L.φ w ≤ A * exp (-B * |w|)) ∧
    ∀ (p q : EReal) (D : ℝ), 0 ≤ D → p < q → (∀ w : ℝ, p < w → (w : EReal) < q → D ≤ |w|) →
      L.chance p q ≤ 2 * A / B * exp (-B * D) := by
  obtain ⟨A, B, hA, hB, h⟩ := L.density_tails
  refine ⟨A, B, hA, hB, h, fun p q D hD hpq hw => ?_⟩
  have low := L.F_tail hB h (show -D ≤ 0 by linarith)
  have up := L.mirror.F_tail hB (A := A) (fun w => by simpa [mirror, φ] using h (-w)) (show -D ≤ 0 by linarith)
  simp only [mirror, neg_neg] at up
  rw [show B * -D = -B * D by ring] at low up
  have e : 2 * A / B * exp (-B * D) = A / B * exp (-B * D) + A / B * exp (-B * D) := by ring
  have hE : 0 < A / B * exp (-B * D) := by positivity
  rw [e]
  -- the interval is on one side, or `D = 0`
  by_cases h1 : (D : EReal) ≤ p
  · have a := L.Fe_mono.monotone h1
    have b : L.Fe q ≤ 1 := L.Fe_top ▸ L.Fe_mono.monotone le_top
    rw [Fe_coe] at a
    unfold chance; linarith
  by_cases h2 : q ≤ ((-D : ℝ) : EReal)
  · have a := L.Fe_mono.monotone h2
    have b : 0 ≤ L.Fe p := L.Fe_bot ▸ L.Fe_mono.monotone bot_le
    rw [Fe_coe] at a
    unfold chance; linarith
  push Not at h1 h2
  -- otherwise it has a point nearer than `D`, unless `D = 0`
  rcases hD.eq_or_lt with rfl | hD
  · have := L.chance_le_one p q
    simp only [neg_zero, mul_zero, exp_zero, mul_one] at *
    linarith
  · exfalso
    obtain ⟨w, w1, w2⟩ := EReal.lt_iff_exists_real_btwn.mp
      (max_lt (lt_min hpq h1) (lt_min h2 (EReal.coe_lt_coe_iff.mpr (by linarith : -D < D))) :
        max p ((-D : ℝ) : EReal) < min q (D : EReal))
    have a := hw w (lt_of_le_of_lt (le_max_left _ _) w1) (lt_of_lt_of_le w2 (min_le_left _ _))
    have b := EReal.coe_lt_coe_iff.mp (lt_of_le_of_lt (le_max_right _ _) w1)
    have c := EReal.coe_lt_coe_iff.mp (lt_of_lt_of_le w2 (min_le_right _ _))
    exact absurd (abs_lt.mpr ⟨b, c⟩) (not_lt.mpr a)

end Law

end Surpyval.FirstPageLaw

#print axioms Surpyval.FirstPageLaw.Law.interval_log_concave
#print axioms Surpyval.FirstPageLaw.Law.below_log_concave
#print axioms Surpyval.FirstPageLaw.Law.above_log_concave
#print axioms Surpyval.FirstPageLaw.Law.law_tails
