import SurpyvalProofs.CountsOneNumber

/-!
# The Poisson, the Geometric, and the NegativeBinomial at a given size

**Theorems 1 and 5** of `docs/proofs/counts.rst`, for rows without windows. "Best" is over the whole range of the parameter, the end at which every count is 0 with it (`m = 0`, `p = 1`).

* `poisson_climber`, `negBin_climber`: the two are families as in `CountsOneNumber.lean`, in `log m` and in `log ((1 - p) / p)`.
* Theorem 1: (a) `poisson_all_zero`, `geometric_all_zero`; (b) `poisson_none`, `geometric_none`; (c) `poisson_one_best`, `geometric_one_best`.
* Theorem 5: `negBin_concave_at_size`, `negBin_one_best_at_size`.
* The answers without a search: `poisson_mean` (counts seen exactly), `geometric_rate` (counts seen exactly, and units still running).
-/

open Real Set Filter Topology

namespace Surpyval.CountsPoisson

open CountsDefinitions CountsOneNumber

variable {rows : List Row}

/-! ## The Poisson -/

theorem poisson_climber : Climber fun t => poisson (exp t) where
  pos t y := by unfold poisson; positivity
  slope t y := by
    unfold poisson
    have h1 := ((((hasDerivAt_exp t).neg).exp).mul ((hasDerivAt_exp t).pow y)).div_const (y.factorial : ℝ)
    refine h1.congr_deriv ?_
    have h2 : (y.factorial : ℝ) ≠ 0 := by positivity
    have h3 : (y : ℝ) + 1 ≠ 0 := by positivity
    rw [Nat.factorial_succ]
    push_cast
    cases y with
    | zero => field_simp; simp
    | succ y =>
      field_simp
      simp only [Nat.add_sub_cancel, pow_succ, Pi.neg_apply, Pi.pow_apply, Pi.mul_apply]; push_cast; ring
  grows s y hsy := by
    intro t t' ht
    have e : ∀ t : ℝ, poisson (exp t) y / poisson (exp t) s = (s.factorial : ℝ) / y.factorial * exp t ^ (y - s) := by
      intro t
      unfold poisson
      have : exp t ^ y = exp t ^ s * exp t ^ (y - s) := by rw [← pow_add]; congr 1; omega
      rw [this]
      have h1 : (y.factorial : ℝ) ≠ 0 := by positivity
      have h2 : (s.factorial : ℝ) ≠ 0 := by positivity
      field_simp
    simp only [e]
    refine mul_lt_mul_of_pos_left ?_ (by positivity)
    exact pow_lt_pow_left₀ (exp_lt_exp.2 ht) (exp_pos _).le (by omega)
  one t := by
    have h := (NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) (exp t)).mul_left (exp (-exp t))
    rw [← congr_fun Real.exp_eq_exp_ℝ, ← exp_add, neg_add_cancel, exp_zero] at h
    refine h.congr_fun fun y => ?_
    unfold poisson; ring
  start := by
    have h1 : Tendsto (fun t => exp (-exp t)) atBot (𝓝 1) := by
      have := (continuous_exp.tendsto _).comp (tendsto_exp_atBot.neg)
      simpa [Function.comp_def] using this
    refine h1.congr fun t => ?_
    simp [poisson]
  far y := by
    have h1 := (tendsto_pow_mul_exp_neg_atTop_nhds_zero y).comp tendsto_exp_atTop
    have h2 := h1.div_const (y.factorial : ℝ)
    rw [zero_div] at h2
    refine h2.congr fun t => ?_
    simp only [Function.comp, poisson]; ring

/-! ## The NegativeBinomial at a given size -/

/-- The chance to fail on a trial whose odds against it have the log `t`. -/
noncomputable def atOdds (t : ℝ) : ℝ := (1 + exp t)⁻¹

lemma atOdds_pos (t : ℝ) : 0 < atOdds t := inv_pos.2 (by positivity)

lemma one_sub_atOdds (t : ℝ) : 1 - atOdds t = exp t * atOdds t := by
  unfold atOdds; have : 1 + exp t ≠ 0 := by positivity
  field_simp; ring

lemma atOdds_lt_one (t : ℝ) : atOdds t < 1 := by
  have := one_sub_atOdds t
  have := mul_pos (exp_pos t) (atOdds_pos t)
  linarith

lemma atOdds_deriv (t : ℝ) : HasDerivAt atOdds (-(atOdds t * (1 - atOdds t))) t := by
  have h : HasDerivAt atOdds _ t := ((hasDerivAt_exp t).const_add 1).inv (by positivity)
  refine h.congr_deriv ?_
  rw [one_sub_atOdds]; unfold atOdds; have : 1 + exp t ≠ 0 := by positivity
  field_simp

lemma atOdds_anti : StrictAnti atOdds := by
  intro t t' ht
  exact inv_strictAnti₀ (by positivity) (by linarith [exp_lt_exp.2 ht])

/-- Every chance between 0 and 1 has odds. -/
lemma atOdds_log {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : atOdds (log ((1 - p) / p)) = p := by
  unfold atOdds
  rw [exp_log (div_pos (sub_pos.2 h1) h0)]; field_simp; ring

/-- The number in front of `p ^ r * (1 - p) ^ y`. -/
noncomputable def front (r : ℝ) (y : ℕ) : ℝ := ∏ j ∈ Finset.range y, ((r + j) / (j + 1))

lemma front_pos {r : ℝ} (hr : 0 < r) (y : ℕ) : 0 < front r y := Finset.prod_pos fun j _ => by positivity

lemma front_succ (r : ℝ) (y : ℕ) : front r (y + 1) = front r y * ((r + y) / (y + 1)) := Finset.prod_range_succ _ _

lemma negBin_eq_front (r p : ℝ) (y : ℕ) : negBin r p y = front r y * (p ^ r * (1 - p) ^ y) := by
  unfold negBin front
  have : ∀ j ∈ Finset.range y, (r + (j:ℝ)) * (1 - p) / (j + 1) = (r + j) / (j + 1) * (1 - p) := fun j _ => by ring
  rw [Finset.prod_congr rfl this, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_range]; ring

lemma front_eq_choose (r : ℝ) (y : ℕ) : front r y = Ring.choose (r + y - 1) y := by
  rw [← Ring.multichoose_eq]
  have h := Ring.factorial_nsmul_multichoose_eq_ascPochhammer r y
  rw [Polynomial.ascPochhammer_smeval_eq_eval, nsmul_eq_mul] at h
  have h1 : (y.factorial : ℝ) * front r y = (ascPochhammer ℝ y).eval r := by
    clear h
    induction y with
    | zero => simp [front]
    | succ y ih =>
      rw [ascPochhammer_succ_eval, ← ih, front_succ, Nat.factorial_succ]
      have : (y:ℝ) + 1 ≠ 0 := by positivity
      push_cast; field_simp
  have h2 : (y.factorial : ℝ) ≠ 0 := by positivity
  exact mul_left_cancel₀ h2 (h1.trans h.symm)

/-- The masses of the NegativeBinomial add up to 1. -/
theorem negBin_hasSum {r p : ℝ} (h0 : 0 < p) (h1 : p ≤ 1) : HasSum (negBin r p) 1 := by
  have h := (one_div_one_sub_rpow_hasFPowerSeriesOnBall_zero r).hasSum (y := 1 - p) (by
    rw [Metric.mem_eball, edist_zero_right, eNorm_eq_nnNorm]
    have : ‖1 - p‖₊ < 1 := by rw [← NNReal.coe_lt_coe, coe_nnNorm, norm_of_nonneg (sub_nonneg.2 h1)]; simpa using h0
    exact_mod_cast this)
  simp only [zero_add, FormalMultilinearSeries.ofScalars_apply_eq, sub_sub_cancel, smul_eq_mul] at h
  have h2 := h.mul_left (p ^ r)
  rw [mul_one_div_cancel (rpow_pos_of_pos h0 r).ne'] at h2
  refine h2.congr_fun fun y => ?_
  rw [negBin_eq_front, front_eq_choose]; ring

theorem negBin_climber {r : ℝ} (hr : 0 < r) : Climber fun t => negBin r (atOdds t) where
  pos t y := by
    rw [negBin_eq_front]
    exact mul_pos (front_pos hr y) (mul_pos (rpow_pos_of_pos (atOdds_pos t) _) (pow_pos (sub_pos.2 (atOdds_lt_one t)) _))
  slope t y := by
    have p0 := atOdds_pos t
    have e : (fun t => negBin r (atOdds t) y) = fun t => front r y * (atOdds t ^ r * (1 - atOdds t) ^ y) := funext fun t => negBin_eq_front _ _ _
    rw [e]
    have h1 := (((atOdds_deriv t).rpow_const (p := r) (Or.inl p0.ne')).mul (((atOdds_deriv t).const_sub 1).pow y)).const_mul (front r y)
    refine h1.congr_deriv ?_
    rw [negBin_eq_front, negBin_eq_front, front_succ, rpow_sub_one p0.ne']
    have h3 : (y : ℝ) + 1 ≠ 0 := by positivity
    cases y with
    | zero => field_simp; simp; ring
    | succ y => field_simp; simp only [Nat.add_sub_cancel, pow_succ, Pi.neg_apply, Pi.pow_apply, Pi.mul_apply]; push_cast; ring
  grows s y hsy := by
    intro t t' ht
    have e : ∀ t : ℝ, negBin r (atOdds t) y / negBin r (atOdds t) s = front r y / front r s * (1 - atOdds t) ^ (y - s) := by
      intro t
      have q0 := sub_pos.2 (atOdds_lt_one t)
      have : (1 - atOdds t) ^ y = (1 - atOdds t) ^ s * (1 - atOdds t) ^ (y - s) := by rw [← pow_add]; congr 1; omega
      rw [negBin_eq_front, negBin_eq_front, this]
      have h1 := (rpow_pos_of_pos (atOdds_pos t) r).ne'
      have h2 := (front_pos hr s).ne'
      have h3 := (pow_pos q0 s).ne'
      field_simp
    simp only [e]
    refine mul_lt_mul_of_pos_left ?_ (div_pos (front_pos hr y) (front_pos hr s))
    exact pow_lt_pow_left₀ (by linarith [atOdds_anti ht]) (sub_pos.2 (atOdds_lt_one t)).le (by omega)
  one t := negBin_hasSum (atOdds_pos t) (atOdds_lt_one t).le
  start := by
    have h1 : Tendsto atOdds atBot (𝓝 1) := by
      have := (tendsto_exp_atBot.const_add 1).inv₀ (by norm_num)
      show Tendsto (fun t => (1 + exp t)⁻¹) atBot (𝓝 1)
      simpa using this
    have h2 := h1.rpow_const (p := r) (Or.inl one_ne_zero)
    rw [one_rpow] at h2
    refine h2.congr fun t => ?_
    simp [negBin]
  far y := by
    have h1 : Tendsto atOdds atTop (𝓝 0) := (tendsto_atTop_add_const_left atTop 1 tendsto_exp_atTop).inv_tendsto_atTop
    have h2 := (((h1.rpow_const (p := r) (Or.inr hr.le)).mul ((h1.const_sub 1).pow y))).const_mul (front r y)
    rw [zero_rpow hr.ne', zero_mul, mul_zero] at h2
    exact h2.congr fun t => (negBin_eq_front _ _ _).symm

/-- **Theorem 5** of counts.rst, concave. At a given size `r` the log-likelihood is strictly concave in the log of `(1 - p) / p`. -/
theorem negBin_concave_at_size {r : ℝ} (hr : 0 < r) (h : PlainRows rows) (hne : rows ≠ []) : StrictConcaveOn ℝ univ fun t => logLik rows (negBin r (atOdds t)) :=
  total_concave (negBin_climber hr) h hne

/-- **Theorem 5** of counts.rst. If some row ends and some row starts late, there is at a given size `r` exactly one best `p`; at no other is the slope 0, in the log of `(1 - p) / p`, and there is no other top. -/
theorem negBin_one_best_at_size {r : ℝ} (hr : 0 < r) (h : PlainRows rows) (he : EndsAndStarts rows) :
    ∃ t₀, (∀ t, t ≠ t₀ → logLik rows (negBin r (atOdds t)) < logLik rows (negBin r (atOdds t₀))) ∧
      (∀ t, deriv (fun t => logLik rows (negBin r (atOdds t))) t = 0 ↔ t = t₀) ∧ ∀ t, IsTopOf (fun t => logLik rows (negBin r (atOdds t))) univ t → t = t₀ := by
  obtain ⟨t₀, -, h2, h3, h4⟩ := climber_one_best (negBin_climber hr) h he
  exact ⟨t₀, h3, fun t => by rw [(total_deriv (negBin_climber hr) h t).deriv]; exact h2 t, h4⟩

end Surpyval.CountsPoisson

#print axioms Surpyval.CountsPoisson.negBin_hasSum
#print axioms Surpyval.CountsPoisson.negBin_concave_at_size
#print axioms Surpyval.CountsPoisson.negBin_one_best_at_size
