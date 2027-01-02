import SurpyvalProofs.GeneralBest

/-!
# General lemmas: the log of a chance is concave

Nothing here is a statement of a page. A law on all numbers is given by `F` (the chance of `z` or less), its density `g`, and
the slope `ψ` of `log g`. If `ψ` falls, the density is log-concave, and then the logs of all chances that rows have are
concave, *jointly in the two ends* for a range (a theorem of Prékopa, 1973, here with a proof of a few lines for this case):

* `log_density_concave`: a failure at a known age, `log (g z)`;
* `log_below_concave`: found failed, `log (F z)`;
* `log_above_concave`: still running, `log (1 - F z)`;
* `log_range_concave`: failed between two looks, `log (F b - F a)` in `(a, b)` with `a < b`;

and each strictly if `ψ` falls strictly (`..._strictConcave`). For the laws that SurPyval has on a log scale or as they are:
the Normal has `ψ z = -z`, the smallest extreme value (Weibull) `ψ z = 1 - e^z`, the largest one `ψ z = e^{-z} - 1`, the Logistic
`ψ z = 1 - 2 F z`, the log of a Gamma with the shape `k` `ψ z = k - e^z`. The row of a sample has `z = (x - μ) / σ`, which is a
line in `(1 / σ, μ / σ)` and the coefficients: use `ConcaveOn.comp_linearMap` or `comp_affineMap`.

There is no window here: `log` of a chance *given* a window is a difference of two such logs and need not be concave.
-/

open Set Filter Topology Real

namespace Surpyval.GeneralLogConcave

open GeneralBest

/-- A law with a log-concave density on all numbers. -/
structure LogConcaveLaw (F g ψ : ℝ → ℝ) : Prop where
  /-- `g` is the density of `F` -/
  density : ∀ z, HasDerivAt F (g z) z
  /-- `ψ` is the slope of `log g` -/
  slope : ∀ z, HasDerivAt g (g z * ψ z) z
  pos : ∀ z, 0 < g z
  /-- the density is log-concave -/
  falls : Antitone ψ
  low : Tendsto F atBot (𝓝 0)
  high : Tendsto F atTop (𝓝 1)

variable {F g ψ : ℝ → ℝ} {a b z : ℝ}

namespace LogConcaveLaw

/-- Between two numbers the density rises by the chance between them times `ψ` somewhere between them. -/
lemma rise (h : LogConcaveLaw F g ψ) (hab : a < b) : ∃ c ∈ Ioo a b, g b - g a = (F b - F a) * ψ c := by
  obtain ⟨c, hc, e⟩ := exists_ratio_hasDerivAt_eq_ratio_slope F g hab
    (fun x _ => (h.density x).continuousAt.continuousWithinAt) (fun x _ => h.density x) g (fun z => g z * ψ z)
    (fun x _ => (h.slope x).continuousAt.continuousWithinAt) (fun x _ => h.slope x)
  refine ⟨c, hc, mul_right_cancel₀ (h.pos c).ne' ?_⟩
  linear_combination e

lemma strictMono (h : LogConcaveLaw F g ψ) : StrictMono F := strictMono_of_deriv_pos fun z => by
  rw [(h.density z).deriv]; exact h.pos z

lemma F_pos (h : LogConcaveLaw F g ψ) (z : ℝ) : 0 < F z :=
  lt_of_le_of_lt (le_of_tendsto h.low (eventually_atBot.2 ⟨z - 1, fun _ hb => h.strictMono.monotone hb⟩)) (h.strictMono (sub_one_lt z))

lemma F_lt_one (h : LogConcaveLaw F g ψ) (z : ℝ) : F z < 1 :=
  lt_of_lt_of_le (h.strictMono (lt_add_one z)) (ge_of_tendsto h.high (eventually_atTop.2 ⟨z + 1, fun _ hb => h.strictMono.monotone hb⟩))

/-- The law of `-z`: what is above becomes what is below. -/
lemma flip (h : LogConcaveLaw F g ψ) : LogConcaveLaw (fun z => 1 - F (-z)) (fun z => g (-z)) (fun z => -ψ (-z)) where
  density z := by
    have := ((h.density (-z)).comp z (hasDerivAt_neg z)).const_sub 1
    exact this.congr_deriv (by ring)
  slope z := ((h.slope (-z)).comp z (hasDerivAt_neg z)).congr_deriv (by ring)
  pos z := h.pos _
  falls x y hxy := neg_le_neg (h.falls (neg_le_neg hxy))
  low := by simpa using (h.high.comp tendsto_neg_atBot_atTop).const_sub 1
  high := by simpa using (h.low.comp tendsto_neg_atTop_atBot).const_sub 1

/-! ## One end -/

/-- `ψ F ≤ g`, with `<` if `ψ` falls strictly: the density is above the share of what is below. -/
lemma below (h : LogConcaveLaw F g ψ) (z : ℝ) : ψ z * F z ≤ g z ∧ (StrictAnti ψ → ψ z * F z < g z) := by
  have weak : ∀ z, ψ z * F z ≤ g z := fun z => by
    have hl : Tendsto (fun a => ψ z * (F z - F a)) atBot (𝓝 (ψ z * (F z - 0))) := (h.low.const_sub _).const_mul _
    rw [sub_zero] at hl
    refine le_of_tendsto hl (eventually_atBot.2 ⟨z - 1, fun a ha => ?_⟩)
    have haz : a < z := by linarith
    obtain ⟨c, hc, e⟩ := h.rise haz
    have h1 := mul_le_mul_of_nonneg_left (h.falls hc.2.le) (sub_pos.2 (h.strictMono haz)).le
    linarith [h.pos a]
  refine ⟨weak z, fun hs => ?_⟩
  obtain ⟨c, hc, e⟩ := h.rise (sub_one_lt z)
  have h0 := weak (z - 1)
  have h1 := mul_lt_mul_of_pos_left (hs hc.2) (sub_pos.2 (h.strictMono (sub_one_lt z)))
  have h2 := mul_le_mul_of_nonneg_right (h.falls (sub_one_lt z).le) (h.F_pos (z - 1)).le
  linarith

lemma hasDeriv_log_below (h : LogConcaveLaw F g ψ) (z : ℝ) : HasDerivAt (fun z => log (F z)) (g z / F z) z ∧
    HasDerivAt (fun z => g z / F z) (g z * (ψ z * F z - g z) / F z ^ 2) z :=
  ⟨(h.density z).log (h.F_pos z).ne', ((h.slope z).div (h.density z) (h.F_pos z).ne').congr_deriv (by ring)⟩

theorem log_below_concave (h : LogConcaveLaw F g ψ) : ConcaveOn ℝ univ fun z => log (F z) :=
  concaveOn_of_derivs convex_univ fun z _ => ⟨(h.hasDeriv_log_below z).1, (h.hasDeriv_log_below z).2,
    div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (h.pos z).le (by linarith [(h.below z).1])) (sq_nonneg _)⟩

theorem log_below_strictConcave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) : StrictConcaveOn ℝ univ fun z => log (F z) :=
  strictConcaveOn_of_derivs convex_univ fun z _ => ⟨(h.hasDeriv_log_below z).1, (h.hasDeriv_log_below z).2,
    div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (h.pos z) (by linarith [(h.below z).2 hs])) (pow_pos (h.F_pos z) 2)⟩

theorem log_above_concave (h : LogConcaveLaw F g ψ) : ConcaveOn ℝ univ fun z => log (1 - F z) := by
  have := h.flip.log_below_concave.comp_linearMap (-LinearMap.id)
  simpa [Function.comp_def] using this

theorem log_above_strictConcave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) : StrictConcaveOn ℝ univ fun z => log (1 - F z) := by
  have key := h.flip.log_below_strictConcave fun x y hxy => neg_lt_neg (hs (neg_lt_neg hxy))
  refine ⟨convex_univ, fun x _ y _ hne s t hs ht hst => ?_⟩
  have := key.2 (mem_univ (-x)) (mem_univ (-y)) (fun he => hne (neg_injective he)) hs ht hst
  simp only [neg_neg, smul_eq_mul] at this ⊢
  rwa [show -(s * -x + t * -y) = s * x + t * y by ring] at this

/-! ## The density -/

theorem log_density_concave (h : LogConcaveLaw F g ψ) : ConcaveOn ℝ univ fun z => log (g z) := by
  have hd : ∀ z, HasDerivAt (fun z => log (g z)) (ψ z) z := fun z =>
    ((h.slope z).log (h.pos z).ne').congr_deriv (mul_div_cancel_left₀ _ (h.pos z).ne')
  refine AntitoneOn.concaveOn_of_deriv convex_univ (fun z _ => (hd z).continuousAt.continuousWithinAt)
    (fun z _ => (hd z).differentiableAt.differentiableWithinAt) fun x _ y _ hxy => ?_
  rw [(hd x).deriv, (hd y).deriv]; exact h.falls hxy

theorem log_density_strictConcave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) : StrictConcaveOn ℝ univ fun z => log (g z) := by
  have hd : ∀ z, HasDerivAt (fun z => log (g z)) (ψ z) z := fun z =>
    ((h.slope z).log (h.pos z).ne').congr_deriv (mul_div_cancel_left₀ _ (h.pos z).ne')
  refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ (fun z _ => (hd z).continuousAt.continuousWithinAt) fun x _ y _ hxy => ?_
  rw [(hd x).deriv, (hd y).deriv]; exact hs hxy

/-! ## Both ends of a range -/

lemma convex_ranges : Convex ℝ {q : ℝ × ℝ | q.1 < q.2} := by
  intro x hx y hy s t hs ht hst
  simp only [mem_ofPred_eq, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] at hx hy ⊢
  rcases hs.eq_or_lt with h0 | h0
  · obtain rfl : t = 1 := by linarith
    rw [← h0]; linarith
  · nlinarith [mul_pos h0 (sub_pos.2 hx), mul_nonneg ht (sub_pos.2 hy).le]

/-- What the second slope of `log (F b - F a)` is made of, when `a` moves at the speed `α` and `b` at `β`. -/
lemma range_bend (h : LogConcaveLaw F g ψ) (hab : a < b) (α β : ℝ) :
    (β ^ 2 * (g b * ψ b) - α ^ 2 * (g a * ψ a)) * (F b - F a) - (β * g b - α * g a) ^ 2 ≤ 0 ∧
      (StrictAnti ψ → (α ≠ 0 ∨ β ≠ 0) →
        (β ^ 2 * (g b * ψ b) - α ^ 2 * (g a * ψ a)) * (F b - F a) - (β * g b - α * g a) ^ 2 < 0) := by
  obtain ⟨c, hc, e⟩ := h.rise hab
  have hH := sub_pos.2 (h.strictMono hab)
  have ga := h.pos a
  have gb := h.pos b
  have split : (β ^ 2 * (g b * ψ b) - α ^ 2 * (g a * ψ a)) * (F b - F a) - (β * g b - α * g a) ^ 2 =
      -(β ^ 2 * g b * ((F b - F a) * (ψ c - ψ b))) - α ^ 2 * g a * ((F b - F a) * (ψ a - ψ c)) - g a * g b * (α - β) ^ 2 := by
    linear_combination (-(β ^ 2 * g b) + α ^ 2 * g a) * e
  rw [split]
  have p1 := sub_nonneg.2 (h.falls hc.2.le)
  have p2 := sub_nonneg.2 (h.falls hc.1.le)
  refine ⟨?_, fun hs hne => ?_⟩
  · have : 0 ≤ β ^ 2 * g b * ((F b - F a) * (ψ c - ψ b)) := by positivity
    have : 0 ≤ α ^ 2 * g a * ((F b - F a) * (ψ a - ψ c)) := by positivity
    have : 0 ≤ g a * g b * (α - β) ^ 2 := by positivity
    linarith
  · have q1 := sub_pos.2 (hs hc.2)
    have q2 := sub_pos.2 (hs hc.1)
    have r1 : 0 ≤ β ^ 2 * g b * ((F b - F a) * (ψ c - ψ b)) := by positivity
    have r2 : 0 ≤ α ^ 2 * g a * ((F b - F a) * (ψ a - ψ c)) := by positivity
    have r3 : 0 ≤ g a * g b * (α - β) ^ 2 := by positivity
    rcases hne with hα | hβ
    · have : 0 < α ^ 2 * g a * ((F b - F a) * (ψ a - ψ c)) := by positivity
      linarith
    · have : 0 < β ^ 2 * g b * ((F b - F a) * (ψ c - ψ b)) := by positivity
      linarith

/-- The two slopes of `log (F b - F a)` along a line. -/
lemma range_line (h : LogConcaveLaw F g ψ) {x y : ℝ × ℝ} (hx : x.1 < x.2) (hy : y.1 < y.2) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    let A := fun t : ℝ => x.1 + t * (y.1 - x.1)
    let B := fun t : ℝ => x.2 + t * (y.2 - x.2)
    let d1 := fun t => ((y.2 - x.2) * g (B t) - (y.1 - x.1) * g (A t)) / (F (B t) - F (A t))
    A t < B t ∧ HasDerivAt (fun t : ℝ => log (F (x + t • (y - x)).2 - F (x + t • (y - x)).1)) (d1 t) t ∧
      HasDerivAt d1 ((((y.2 - x.2) ^ 2 * (g (B t) * ψ (B t)) - (y.1 - x.1) ^ 2 * (g (A t) * ψ (A t))) * (F (B t) - F (A t)) -
        ((y.2 - x.2) * g (B t) - (y.1 - x.1) * g (A t)) ^ 2) / (F (B t) - F (A t)) ^ 2) t := by
  intro A B d1
  have hAB : A t < B t := by
    have h1 : 0 < (1 - t) * (x.2 - x.1) + t * (y.2 - y.1) := by
      rcases ht.1.eq_or_lt with h0 | h0
      · rw [← h0]; linarith
      · nlinarith [mul_nonneg (sub_nonneg.2 ht.2) (sub_pos.2 hx).le, mul_pos h0 (sub_pos.2 hy)]
    simp only [A, B]; linarith
  have hA : HasDerivAt A (y.1 - x.1) t := (((hasDerivAt_id t).mul_const (y.1 - x.1)).const_add x.1).congr_deriv (one_mul _)
  have hB : HasDerivAt B (y.2 - x.2) t := (((hasDerivAt_id t).mul_const (y.2 - x.2)).const_add x.2).congr_deriv (one_mul _)
  have hH : HasDerivAt (fun t => F (B t) - F (A t)) ((y.2 - x.2) * g (B t) - (y.1 - x.1) * g (A t)) t :=
    (((h.density _).comp t hB).sub ((h.density _).comp t hA)).congr_deriv (by ring)
  have hG : HasDerivAt (fun t => (y.2 - x.2) * g (B t) - (y.1 - x.1) * g (A t))
      ((y.2 - x.2) ^ 2 * (g (B t) * ψ (B t)) - (y.1 - x.1) ^ 2 * (g (A t) * ψ (A t))) t :=
    ((((h.slope _).comp t hB).const_mul _).sub (((h.slope _).comp t hA).const_mul _)).congr_deriv (by ring)
  have pos := (sub_pos.2 (h.strictMono hAB)).ne'
  exact ⟨hAB, hH.log pos, (hG.div hH pos).congr_deriv (by ring)⟩

theorem log_range_concave (h : LogConcaveLaw F g ψ) : ConcaveOn ℝ {q : ℝ × ℝ | q.1 < q.2} fun q => log (F q.2 - F q.1) :=
  concaveOn_of_lines convex_ranges fun x hx y hy => ⟨_, _, fun t ht => by
    obtain ⟨hAB, h1, h2⟩ := h.range_line hx hy ht
    exact ⟨h1, h2, div_nonpos_of_nonpos_of_nonneg (h.range_bend hAB _ _).1 (sq_nonneg _)⟩⟩

theorem log_range_strictConcave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) :
    StrictConcaveOn ℝ {q : ℝ × ℝ | q.1 < q.2} fun q => log (F q.2 - F q.1) :=
  strictConcaveOn_of_lines convex_ranges fun x hx y hy hne => ⟨_, _, fun t ht => by
    obtain ⟨hAB, h1, h2⟩ := h.range_line hx hy ht
    refine ⟨h1, h2, div_neg_of_neg_of_pos ((h.range_bend hAB _ _).2 hs ?_) (pow_pos (sub_pos.2 (h.strictMono hAB)) 2)⟩
    by_contra hn
    rw [not_or, not_not, not_not, sub_eq_zero, sub_eq_zero] at hn
    exact hne (Prod.ext hn.1.symm hn.2.symm)⟩

/-! ## A law from its density -/

/-- A density `g` with the slope `ψ` of its log falling gives such a law. -/
theorem of_density (slope : ∀ z, HasDerivAt g (g z * ψ z) z) (pos : ∀ z, 0 < g z) (falls : Antitone ψ)
    (hi : MeasureTheory.Integrable g) (one : ∫ z, g z = 1) : LogConcaveLaw (fun z => ∫ u in Iic z, g u) g ψ where
  density z := by
    have hc : Continuous g := continuous_iff_continuousAt.2 fun z => (slope z).continuousAt
    have e : (fun z => ∫ u in Iic z, g u) = fun z => (∫ u in Iic 0, g u) + ∫ u in (0 : ℝ)..z, g u := by
      funext z
      rw [intervalIntegral.integral_Iic_sub_Iic hi.integrableOn hi.integrableOn |>.symm]; ring
    rw [e]
    exact (intervalIntegral.integral_hasDerivAt_right (hc.intervalIntegrable _ _) hc.aestronglyMeasurable.stronglyMeasurableAtFilter
      hc.continuousAt).const_add _
  slope := slope
  pos := pos
  falls := falls
  low := by
    have h1 := (MeasureTheory.aecover_Ioi (μ := MeasureTheory.volume) (tendsto_id (α := ℝ) (x := atBot))).integral_tendsto_of_countably_generated hi
    have h2 := h1.const_sub (∫ z, g z)
    rw [sub_self] at h2
    refine h2.congr fun z => ?_
    rw [← intervalIntegral.integral_Iic_add_Ioi (b := z) hi.integrableOn hi.integrableOn]; simp
  high := by
    rw [← one]
    exact (MeasureTheory.aecover_Iic (μ := MeasureTheory.volume) (tendsto_id (α := ℝ) (x := atTop))).integral_tendsto_of_countably_generated hi

end LogConcaveLaw

/-! ## Laws of the package on their log scale -/

/-- The smallest extreme value: the log of a Weibull or an Exponential, `F z = 1 - exp (-e^z)`. -/
theorem sev_law : LogConcaveLaw (fun z => 1 - exp (-exp z)) (fun z => exp (z - exp z)) (fun z => 1 - exp z) where
  density z := by
    have := ((hasDerivAt_exp z).neg.exp).const_sub 1
    refine this.congr_deriv ?_
    rw [sub_eq_add_neg, exp_add]; simp only [Pi.neg_apply]; ring
  slope z := ((hasDerivAt_id z).sub (hasDerivAt_exp z)).exp
  pos z := exp_pos _
  falls x y hxy := sub_le_sub_left (exp_le_exp.2 hxy) 1
  low := by
    have : Tendsto (fun z : ℝ => 1 - exp (-exp z)) atBot (𝓝 (1 - exp (-0))) :=
      (continuous_exp.continuousAt.tendsto.comp tendsto_exp_atBot.neg).const_sub 1
    simpa using this
  high := by
    have : Tendsto (fun z : ℝ => 1 - exp (-exp z)) atTop (𝓝 (1 - 0)) :=
      (tendsto_exp_neg_atTop_nhds_zero.comp tendsto_exp_atTop).const_sub 1
    simpa using this

theorem sev_slope_falls : StrictAnti fun z : ℝ => 1 - exp z := fun _ _ hxy => sub_lt_sub_left (exp_lt_exp.2 hxy) 1

/-- The Logistic: the log of a LogLogistic, `F z = 1 / (1 + e^{-z})`. -/
theorem logistic_law : LogConcaveLaw (fun z => (1 + exp (-z))⁻¹) (fun z => (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹))
    (fun z => 1 - 2 * (1 + exp (-z))⁻¹) := by
  have p : ∀ z : ℝ, 0 < 1 + exp (-z) := fun z => by positivity
  have hF : ∀ z : ℝ, HasDerivAt (fun z => (1 + exp (-z))⁻¹) ((1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)) z := fun z => by
    refine (((hasDerivAt_neg z).exp.const_add 1).inv (p z).ne').congr_deriv ?_
    have := (p z).ne'
    field_simp; ring
  have low : Tendsto (fun z : ℝ => (1 + exp (-z))⁻¹) atBot (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_left _ _ (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop))
  have high : Tendsto (fun z : ℝ => (1 + exp (-z))⁻¹) atTop (𝓝 1) := by
    simpa using (tendsto_exp_neg_atTop_nhds_zero.const_add 1).inv₀ (by norm_num)
  have rises : ∀ {x y : ℝ}, x ≤ y → (1 + exp (-x))⁻¹ ≤ (1 + exp (-y))⁻¹ := fun h =>
    inv_anti₀ (p _) (by linarith [exp_le_exp.2 (neg_le_neg h)])
  exact {
    density := hF
    slope := fun z => ((hF z).mul ((hF z).const_sub 1)).congr_deriv (by ring)
    pos := fun z => mul_pos (inv_pos.2 (p z)) (sub_pos.2 (inv_lt_one_of_one_lt₀ (by linarith [exp_pos (-z)])))
    falls := fun x y h => by have := rises h; dsimp only; linarith
    low := low
    high := high }

/-- The density of the standard Normal, and of its mirror image: `ψ z = -z`. (`F` as an integral; `NormalRegression.lean` has
the chance as `gaussianReal`.) -/
theorem normal_law : LogConcaveLaw (fun z => ∫ u in Iic z, exp (-u ^ 2 / 2) / √(2 * π)) (fun z => exp (-z ^ 2 / 2) / √(2 * π))
    (fun z => -z) := by
  have h2 : ∀ u : ℝ, -u ^ 2 / 2 = -(1 / 2) * u ^ 2 := fun u => by ring
  refine LogConcaveLaw.of_density (fun z => ?_) (fun z => by positivity) (fun _ _ h => neg_le_neg h) ?_ ?_
  · refine ((((hasDerivAt_pow 2 z).neg.div_const 2).exp).div_const _).congr_deriv ?_
    simp; ring
  · simp only [h2]; exact (integrable_exp_neg_mul_sq (by norm_num)).div_const _
  · simp only [h2, MeasureTheory.integral_div, integral_gaussian]
    rw [show π / (1 / 2) = 2 * π by ring]; exact div_self (by positivity)

/-- The log of a Gamma with the shape `k` (and the rate 1): `ψ z = k - e^z`. -/
theorem log_gamma_law {k : ℝ} (hk : 0 < k) : LogConcaveLaw (fun z => ∫ u in Iic z, exp (k * u - exp u) / Gamma k)
    (fun z => exp (k * z - exp z) / Gamma k) (fun z => k - exp z) := by
  have hG := Gamma_pos_of_pos hk
  have e : ∀ u : ℝ, |exp u| • (exp (-exp u) * exp u ^ (k - 1)) = exp (k * u - exp u) := fun u => by
    rw [abs_of_pos (exp_pos u), smul_eq_mul, ← exp_mul, ← exp_add, ← exp_add]; congr 1; ring
  have hi := (MeasureTheory.integrableOn_image_iff_integrableOn_abs_deriv_smul MeasurableSet.univ
    (fun u _ => (hasDerivAt_exp u).hasDerivWithinAt) exp_injective.injOn (fun x => exp (-x) * x ^ (k - 1))).1
    (by rw [image_univ, range_exp]; exact GammaIntegral_convergent hk)
  have hs := MeasureTheory.integral_image_eq_integral_abs_deriv_smul MeasurableSet.univ
    (fun u _ => (hasDerivAt_exp u).hasDerivWithinAt) exp_injective.injOn (fun x => exp (-x) * x ^ (k - 1))
  rw [image_univ, range_exp, ← Gamma_eq_integral hk] at hs
  simp only [e, MeasureTheory.integrableOn_univ, MeasureTheory.Measure.restrict_univ] at hi hs
  refine LogConcaveLaw.of_density (fun z => ?_) (fun z => by positivity) (fun x y h => ?_) (hi.div_const _) ?_
  · refine ((((hasDerivAt_id z).const_mul k).sub (hasDerivAt_exp z)).exp.div_const _).congr_deriv ?_
    simp; ring
  · exact sub_le_sub_left (exp_le_exp.2 h) k
  · rw [MeasureTheory.integral_div, ← hs]; exact div_self hG.ne'

end Surpyval.GeneralLogConcave
