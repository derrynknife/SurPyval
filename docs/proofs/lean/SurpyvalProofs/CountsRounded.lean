import SurpyvalProofs.CountsPoissonGeometric
import SurpyvalProofs.GeneralBest

/-!
# `Discretize`: a continuous life rounded up to a whole number

**Theorems 13 and 14** of `docs/proofs/counts.rst`. The count is `⌈T⌉`, and the masses are by `y = ⌈T⌉ - 1`, the trials survived (`rounded`).

* `rounded_share`, `rounded_lik`: Theorem 13. The chance of every row, windows too, is that of the range of `T` that it stands for (`span`).
* `rounded_exponential`, `rounded_exponential_none`: `Discretize` of an Exponential.
* `rounded_rayleigh_best_iff`, `rounded_rayleigh_one_best`: Theorem 14, for the Rayleigh with the scale `σ`. The proof is in `t = 1 / (2 σ ^ 2)`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountsRounded

open CountsDefinitions CountsOneNumber CountsLaws

variable {rows : List Row}

/-- The masses of `⌈T⌉ - 1`, where `T` has the law `P`. -/
noncomputable def rounded (P : Measure ℝ) (y : ℕ) : ℝ := P.real {t | ⌈t⌉ = (y : ℤ) + 1}

/-- The lives that round up to a count from `s + 1` to `b + 1`: above `s`, and up to `b + 1`. -/
def span (s : ℕ) : ℕ∞ → Set ℝ
  | ⊤ => Ioi (s:ℝ)
  | (b : ℕ) => Ioc (s:ℝ) (b + 1)

/-- The likelihood of the data for the law `P` of `T` itself, each row read as a range of `T`, given its window. -/
noncomputable def rangeLik (rows : List Row) (P : Measure ℝ) : ℝ := (rows.map fun r => (P.real (span r.s r.b) / P.real (span r.e r.d)) ^ r.n).prod

lemma ceil_eq (y : ℕ) : {t : ℝ | ⌈t⌉ = (y : ℤ) + 1} = Ioc (y:ℝ) (y + 1) := by
  ext t; simp only [mem_ofPred_eq, mem_Ioc, Int.ceil_eq_iff]; push_cast; simp

lemma sum_rounded (P : Measure ℝ) [IsProbabilityMeasure P] {s n : ℕ} (h : s ≤ n) : ∑ y ∈ Finset.Ico s n, rounded P y = P.real (Ioc (s:ℝ) n) := by
  induction n, h using Nat.le_induction with
  | base => simp
  | succ n h ih =>
    have hs : (s:ℝ) ≤ n := by exact_mod_cast h
    rw [Finset.sum_Ico_succ_top h, ih, rounded, ceil_eq, ← measureReal_union (Ioc_disjoint_Ioc_of_le le_rfl) measurableSet_Ioc, Ioc_union_Ioc_eq_Ioc hs (by linarith)]
    push_cast; rfl

/-- The chance of a range of counts is that of the range of `T`. -/
lemma chance_rounded (P : Measure ℝ) [IsProbabilityMeasure P] (h0 : P (Iic 0) = 0) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) : chance (rounded P) s b = P.real (span s b) := by
  induction b with
  | top =>
    have h1 := sum_rounded P (Nat.zero_le s)
    rw [Nat.Ico_zero_eq_range, Nat.cast_zero] at h1
    rw [chance_top, h1]
    have h2 : P.real (Iic (s:ℝ)) = P.real (Ioc 0 (s:ℝ)) := by
      have hs : (0:ℝ) ≤ s := Nat.cast_nonneg s
      rw [← Iic_union_Ioc_eq_Iic hs, measureReal_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc]
      simp [measureReal_def, h0]
    have h3 : P.real (Iic (s:ℝ))ᶜ = 1 - P.real (Iic (s:ℝ)) := probReal_compl_eq_one_sub measurableSet_Iic
    rw [← h2, ← h3, compl_Iic]; rfl
  | coe b =>
    have hsb : s ≤ b := by exact_mod_cast hsb
    have h1 := sum_rounded P (show s ≤ b + 1 by omega)
    have e : Finset.Ico s (b + 1) = Finset.Icc s b := by ext; simp
    rw [chance_coe, ← e, h1]; push_cast; rfl

/-- **Theorem 13** of counts.rst, one row. For a life `T > 0` with any law, the chance of a row for `⌈T⌉`, given its window, is that of the range of `T` that it stands for, given that of its window. -/
theorem rounded_share (P : Measure ℝ) [IsProbabilityMeasure P] (h0 : P (Iic 0) = 0) {r : Row} (hr : r.Legal) : r.share (rounded P) = P.real (span r.s r.b) / P.real (span r.e r.d) := by
  rw [Row.share, chance_rounded P h0 hr.order, chance_rounded P h0 ((Nat.cast_le.2 hr.start).trans (hr.order.trans hr.stop))]

/-- **Theorem 13** of counts.rst. The likelihood for `⌈T⌉` is that for `T` itself, with each row read as a range of `T`. -/
theorem rounded_lik (P : Measure ℝ) [IsProbabilityMeasure P] (h0 : P (Iic 0) = 0) (hr : ∀ r ∈ rows, r.Legal) : lik rows (rounded P) = rangeLik rows P := by
  unfold lik rangeLik
  rw [List.map_congr_left fun r m => by rw [rounded_share P h0 (hr r m)] ]

/-! ## The Exponential -/

/-- `Discretize` of an Exponential with the rate `l` is the Geometric with `p = 1 - exp (- l)`. -/
theorem rounded_exponential (P : Measure ℝ) [IsProbabilityMeasure P] {l : ℝ} (hl : 0 < l) (h : ∀ x, 0 ≤ x → P.real (Iic x) = 1 - exp (-(l * x))) : rounded P = geometric (1 - exp (-l)) ∧ 1 - exp (-l) ∈ Ioo (0:ℝ) 1 := by
  refine ⟨funext fun y => ?_, sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos hl)), sub_lt_self 1 (exp_pos _)⟩
  have hy : (0:ℝ) ≤ y := Nat.cast_nonneg y
  have e := measureReal_union (μ := P) (Iic_disjoint_Ioc (a := (y:ℝ)) (c := (y:ℝ) + 1) le_rfl) measurableSet_Ioc
  rw [Iic_union_Ioc_eq_Iic (by linarith), h _ hy, h _ (by linarith)] at e
  have e2 : exp (-(l * ((y:ℝ) + 1))) = exp (-l) ^ y * exp (-l) := by rw [← pow_succ, ← exp_nat_mul]; congr 1; push_cast; ring
  have e3 : exp (-(l * (y:ℝ))) = exp (-l) ^ y := by rw [← exp_nat_mul]; congr 1; ring
  rw [rounded, ceil_eq, geometric, sub_sub_cancel]
  rw [e2, e3] at e; linarith

/-- With no row that starts late there is no best rate: `p = 1` is no member. -/
theorem rounded_exponential_none (hr : PlainRows rows) (hne : rows ≠ []) (hs : ∀ r ∈ rows, ¬r.StartsLate) : ¬∃ l, Highest (fun l => lik rows (geometric (1 - exp (-l)))) (Ioi 0) l := by
  refine none_of_limit (k := atTop) (F := fun l : ℝ => l) (fun l hl => ?_) (eventually_gt_atTop 0) ?_
  · have hl : 0 < l := hl
    exact (CountsPoissonGeometric.geometric_all_zero hr hne hs).2 _ ⟨sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos hl)), sub_lt_self 1 (exp_pos _)⟩
  · have h1 : Tendsto (fun l : ℝ => 1 - exp (-l)) atTop (𝓝 1) := by simpa using tendsto_exp_neg_atTop_nhds_zero.const_sub 1
    have h2 := lik_tendsto hr (F := fun l : ℝ => geometric (1 - exp (-l))) (g := geometric 1) fun y => h1.mul ((h1.const_sub 1).pow y)
    rwa [(CountsPoissonGeometric.geometric_all_zero hr hne hs).1] at h2

/-! ## The Rayleigh -/

/-- The masses of SurPyval's `Discretize(Rayleigh)`, by `t = 1 / (2 σ ^ 2)`. -/
noncomputable def steps (t : ℝ) (y : ℕ) : ℝ := exp (-((y:ℝ) ^ 2 * t)) - exp (-(((y:ℝ) + 1) ^ 2 * t))

/-- The same by the scale `σ`: the chance of a Rayleigh between `y` and `y + 1`. -/
noncomputable def rayleighCounts (σ : ℝ) : ℕ → ℝ := steps (1 / (2 * σ ^ 2))

lemma sum_steps (t : ℝ) (n : ℕ) : ∑ y ∈ Finset.range n, steps t y = 1 - exp (-((n:ℝ) ^ 2 * t)) := by
  induction n with
  | zero => simp
  | succ n ih => rw [Finset.sum_range_succ, ih, steps]; push_cast; ring

lemma steps_law {t : ℝ} (ht : 0 < t) : Law (steps t) := by
  have pos : ∀ y, 0 < steps t y := fun y => by
    refine sub_pos.2 (exp_lt_exp.2 (neg_lt_neg (mul_lt_mul_of_pos_right ?_ ht)))
    have : (0:ℝ) ≤ y := Nat.cast_nonneg y
    nlinarith
  refine ⟨pos, ?_⟩
  rw [hasSum_iff_tendsto_nat_of_nonneg fun y => (pos y).le]
  simp only [sum_steps]
  have h1 : Tendsto (fun n : ℕ => (n:ℝ) ^ 2 * t) atTop atTop := ((tendsto_pow_atTop two_ne_zero).comp tendsto_natCast_atTop_atTop).atTop_mul_const ht
  simpa using (tendsto_exp_neg_atTop_nhds_zero.comp h1).const_sub 1

/-- The log of the chance of a row. -/
noncomputable def logStep (s : ℕ) : ℕ∞ → ℝ → ℝ
  | ⊤ => fun t => -((s:ℝ) ^ 2 * t)
  | (b : ℕ) => fun t => -((s:ℝ) ^ 2 * t) + log (1 - exp (-((((b:ℝ) + 1) ^ 2 - (s:ℝ) ^ 2) * t)))

/-- Its slope. -/
noncomputable def logStepSlope (s : ℕ) : ℕ∞ → ℝ → ℝ
  | ⊤ => fun _ => -(s:ℝ) ^ 2
  | (b : ℕ) => fun t => -(s:ℝ) ^ 2 + (((b:ℝ) + 1) ^ 2 - (s:ℝ) ^ 2) / (exp ((((b:ℝ) + 1) ^ 2 - (s:ℝ) ^ 2) * t) - 1)

lemma gap_pos {s b : ℕ} (h : s ≤ b) : 0 < ((b:ℝ) + 1) ^ 2 - (s:ℝ) ^ 2 := by
  have h1 : (s:ℝ) ≤ b := by exact_mod_cast h
  have h2 : (0:ℝ) ≤ s := Nat.cast_nonneg s
  nlinarith

lemma chance_steps {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) {t : ℝ} (ht : 0 < t) : log (chance (steps t) s b) = logStep s b t := by
  induction b with
  | top => rw [chance_top, sum_steps, sub_sub_cancel, log_exp]; rfl
  | coe b =>
    have hsb : s ≤ b := by exact_mod_cast hsb
    have k := gap_pos hsb
    rw [chance_fin (fun _ : ℝ => steps t) 0 hsb, sum_steps, sum_steps]
    have e : 1 - exp (-(((b + 1 : ℕ) : ℝ) ^ 2 * t)) - (1 - exp (-((s:ℝ) ^ 2 * t))) = exp (-((s:ℝ) ^ 2 * t)) * (1 - exp (-((((b:ℝ) + 1) ^ 2 - (s:ℝ) ^ 2) * t))) := by
      rw [mul_sub, ← exp_add]; push_cast; ring_nf
    have p : 0 < 1 - exp (-((((b:ℝ) + 1) ^ 2 - (s:ℝ) ^ 2) * t)) := sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos k ht)))
    rw [e, log_mul (exp_pos _).ne' p.ne', log_exp]; rfl

lemma logStep_deriv {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) {t : ℝ} (ht : 0 < t) : HasDerivAt (logStep s b) (logStepSlope s b t) t := by
  have d : HasDerivAt (fun t => -((s:ℝ) ^ 2 * t)) (-(s:ℝ) ^ 2) t :=
    ((hasDerivAt_id t).const_mul ((s:ℝ) ^ 2)).neg.congr_deriv (by ring)
  induction b with
  | top => exact d
  | coe b =>
    have k := gap_pos (show s ≤ b by exact_mod_cast hsb)
    set g := ((b:ℝ) + 1) ^ 2 - (s:ℝ) ^ 2
    have p : 0 < 1 - exp (-(g * t)) := sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos k ht)))
    have d2 := (((((hasDerivAt_id t).const_mul g).neg.exp).const_sub 1).log p.ne')
    refine (d.add d2).congr_deriv ?_
    show _ = -(s:ℝ) ^ 2 + g / (exp (g * t) - 1)
    have q : 0 < exp (g * t) - 1 := sub_pos.2 (one_lt_exp_iff.2 (mul_pos k ht))
    simp only [id, Pi.neg_apply]
    congr 1
    have e : exp (g * t) * exp (-(g * t)) = 1 := by rw [← exp_add]; simp
    rw [div_eq_div_iff p.ne' q.ne']; linear_combination g * e

lemma logStepSlope_falls {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) : AntitoneOn (logStepSlope s b) (Ioi 0) ∧ (b < ⊤ → StrictAntiOn (logStepSlope s b) (Ioi 0)) := by
  induction b with
  | top => exact ⟨fun _ _ _ _ _ => le_rfl, fun h => (lt_irrefl _ h).elim⟩
  | coe b =>
    have k := gap_pos (show s ≤ b by exact_mod_cast hsb)
    have st : StrictAntiOn (logStepSlope s (b : ℕ∞)) (Ioi 0) := fun t ht t' ht' h => by
      have ht : 0 < t := ht
      have q : 0 < exp ((((b:ℝ) + 1) ^ 2 - (s:ℝ) ^ 2) * t) - 1 := sub_pos.2 (one_lt_exp_iff.2 (mul_pos k ht))
      refine (add_lt_add_iff_left _).2 (div_lt_div_of_pos_left k q (sub_lt_sub_right (exp_lt_exp.2 (mul_lt_mul_of_pos_left h k)) 1))
    exact ⟨st.antitoneOn, fun _ => st⟩

/-- The slope of the log-likelihood in `t`. -/
noncomputable def stepsSlope (rows : List Row) (t : ℝ) : ℝ := (rows.map fun r => r.n * logStepSlope r.s r.b t).sum

lemma steps_deriv (hr : PlainRows rows) {t : ℝ} (ht : 0 < t) : HasDerivAt (fun t => logLik rows (steps t)) (stepsSlope rows t) t := by
  have gen : ∀ l : List Row, (∀ r ∈ l, r ∈ rows) → HasDerivAt (fun t => (l.map fun r => r.n * logStep r.s r.b t).sum) (l.map fun r => r.n * logStepSlope r.s r.b t).sum t := by
    intro l
    induction l with
    | nil => intro _; simpa using hasDerivAt_const t (0:ℝ)
    | cons r l ih =>
      intro hl
      simp only [List.map_cons, List.sum_cons]
      exact ((logStep_deriv (hr.legal r (hl r (by simp))).order ht).const_mul r.n).add (ih fun q hq => hl q (by simp [hq]))
  refine (gen rows fun _ h => h).congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds ht] with z hz
  rw [logLik_eq hr, List.map_congr_left fun r m => by rw [chance_steps (hr.legal r m).order hz] ]

lemma steps_concave (hr : PlainRows rows) (he : ∃ r ∈ rows, r.Ends) : StrictConcaveOn ℝ (Ioi 0) fun t => logLik rows (steps t) := by
  refine StrictAntiOn.strictConcaveOn_of_deriv (convex_Ioi 0) (fun t ht => (steps_deriv hr ht).continuousAt.continuousWithinAt) ?_
  rw [interior_Ioi]
  intro t ht t' ht' h
  rw [(steps_deriv hr ht).deriv, (steps_deriv hr ht').deriv]
  obtain ⟨r, m, hb⟩ := he
  exact List.sum_lt_sum _ _ (fun r m => mul_le_mul_of_nonneg_left ((logStepSlope_falls (hr.legal r m).order).1 ht ht' h.le) (hr.legal r m).weight.le)
    ⟨r, m, mul_lt_mul_of_pos_left ((logStepSlope_falls (hr.legal r m).order).2 hb ht ht' h) (hr.legal r m).weight⟩

lemma steps_zero : steps 0 = neverOr 1 := by ext y; simp [steps, neverOr]

lemma steps_start (hr : PlainRows rows) : Tendsto (fun t => lik rows (steps t)) (𝓝[>] 0) (𝓝 (lik rows (neverOr 1))) := by
  refine lik_tendsto hr fun y => ?_
  rw [← steps_zero]
  have : Continuous fun t => steps t y := by unfold steps; fun_prop
  exact (this.tendsto 0).mono_left nhdsWithin_le_nhds

lemma steps_far (hr : PlainRows rows) : Tendsto (fun t => lik rows (steps t)) atTop (𝓝 (lik rows (neverOr 0))) := by
  refine lik_tendsto hr fun y => ?_
  have g : ∀ {a : ℝ}, 0 < a → Tendsto (fun t : ℝ => exp (-(a * t))) atTop (𝓝 0) := fun ha => tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop ha)
  unfold steps
  have h2 := g (show 0 < ((y:ℝ) + 1) ^ 2 by positivity)
  cases y with
  | zero => simpa [neverOr] using h2.const_sub 1
  | succ y => simpa [neverOr] using (g (show (0:ℝ) < ((y + 1 : ℕ) : ℝ) ^ 2 by positivity)).sub h2

/-- By `t`: exactly one best, and only there the slope is 0. -/
lemma steps_one_best (hr : PlainRows rows) (he : EndsAndStarts rows) :
    ∃ t₀, 0 < t₀ ∧ (∀ t, 0 < t → t ≠ t₀ → logLik rows (steps t) < logLik rows (steps t₀)) ∧ ∀ t, 0 < t → (stepsSlope rows t = 0 ↔ t = t₀) := by
  obtain ⟨⟨r1, m1, e1⟩, r2, m2, e2⟩ := he
  have hc := steps_concave hr ⟨r1, m1, e1⟩
  have toBot : ∀ {l : Filter ℝ}, (∀ᶠ t in l, 0 < t) → Tendsto (fun t => lik rows (steps t)) l (𝓝 0) → Tendsto (fun t => logLik rows (steps t)) l atBot := fun hl h => by
    have h1 := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨h, hl.mono fun t ht => (steps_law ht).lik_pos hr.legal⟩)
    exact h1.congr' (hl.mono fun t ht => (steps_law ht).log_lik hr.legal)
  have low := steps_start hr
  rw [lik_zero_of_ends hr m1 e1] at low
  have high := steps_far hr
  rw [lik_zero_of_late hr m2 e2] at high
  obtain ⟨t₀, ht⟩ := GeneralBest.exists_highest_pos (fun t ht => (steps_deriv hr ht).continuousAt.continuousWithinAt) (toBot self_mem_nhdsWithin low) (toBot (eventually_gt_atTop 0) high)
  refine ⟨t₀, ht.1, fun t h0 hne => GeneralBest.highest_lt (f := fun t => logLik rows (steps t)) hc ht h0 hne, fun t h0 => ?_⟩
  rw [← GeneralBest.highest_iff_slope isOpen_Ioi hc (fun t ht => steps_deriv hr ht) h0]
  exact ⟨fun h1 => GeneralBest.highest_unique hc h1 ht, fun h1 => h1 ▸ ht⟩

lemma by_scale {t : ℝ} (ht : 0 < t) : ∃ σ, 0 < σ ∧ 1 / (2 * σ ^ 2) = t :=
  ⟨√(1 / (2 * t)), sqrt_pos.2 (by positivity), by rw [sq_sqrt (by positivity)]; field_simp⟩

lemma scale_inj {σ τ : ℝ} (hσ : 0 < σ) (hτ : 0 < τ) (h : 1 / (2 * σ ^ 2) = 1 / (2 * τ ^ 2)) : σ = τ := by
  rw [div_eq_div_iff (by positivity) (by positivity)] at h
  exact (sq_eq_sq₀ hσ.le hτ.le).1 (by linarith)

/-- **Theorem 14** of counts.rst. If some row ends and some starts late, exactly one scale is best, and it is the only point at which the slope is 0. -/
theorem rounded_rayleigh_one_best (hr : PlainRows rows) (he : EndsAndStarts rows) :
    ∃ σ₀, 0 < σ₀ ∧ (∀ σ, 0 < σ → σ ≠ σ₀ → lik rows (rayleighCounts σ) < lik rows (rayleighCounts σ₀)) ∧ ∀ σ, 0 < σ → (deriv (fun σ => logLik rows (rayleighCounts σ)) σ = 0 ↔ σ = σ₀) := by
  obtain ⟨t₀, h0, h1, h2⟩ := steps_one_best hr he
  obtain ⟨σ₀, hσ, rfl⟩ := by_scale h0
  refine ⟨σ₀, hσ, fun σ hs hne => ?_, fun σ hs => ?_⟩
  · exact lik_lt_of_log (steps_law (by positivity)) (steps_law h0) hr.legal (h1 _ (by positivity) fun h => hne (scale_inj hs hσ h))
  · have ht : 0 < 1 / (2 * σ ^ 2) := by positivity
    have d1 : HasDerivAt (fun σ : ℝ => 1 / (2 * σ ^ 2)) (-(1 / σ ^ 3)) σ := by
      have := ((hasDerivAt_const σ (1:ℝ)).div ((hasDerivAt_pow 2 σ).const_mul 2) (by positivity))
      refine this.congr_deriv ?_
      push_cast; field_simp; ring
    have d := (steps_deriv hr ht).comp σ d1
    have e : deriv (fun σ => logLik rows (rayleighCounts σ)) σ = stepsSlope rows (1 / (2 * σ ^ 2)) * -(1 / σ ^ 3) := d.deriv
    rw [e, mul_eq_zero, or_iff_left (neg_ne_zero.2 (by positivity)), h2 _ ht]
    exact ⟨fun h => scale_inj hs hσ h, fun h => by rw [h]⟩

/-- **Theorem 14** of counts.rst. `Discretize(Rayleigh)` has a best answer exactly if some row ends and some starts late. -/
theorem rounded_rayleigh_best_iff (hr : PlainRows rows) (hne : rows ≠ []) : (∃ σ, Highest (fun σ => lik rows (rayleighCounts σ)) (Ioi 0) σ) ↔ EndsAndStarts rows := by
  constructor
  · intro h
    by_contra hc
    have below : ∀ σ ∈ Ioi (0:ℝ), lik rows (rayleighCounts σ) < 1 := fun σ hs => (steps_law (by have : 0 < σ := hs; positivity)).lik_lt_one hr hne
    have back : ∀ t : ℝ, 0 < t → 0 < √(1 / (2 * t)) ∧ rayleighCounts √(1 / (2 * t)) = steps t := fun t ht =>
      ⟨sqrt_pos.2 (by positivity), by unfold rayleighCounts; congr 1; rw [sq_sqrt (by positivity)]; field_simp⟩
    by_cases h1 : ∃ r ∈ rows, r.Ends
    · have h2 : ∀ r ∈ rows, ¬r.StartsLate := fun r m h => hc ⟨h1, r, m, h⟩
      have lim := steps_far hr
      rw [lik_all_zero hr h2] at lim
      refine none_of_limit (k := atTop) (F := fun t : ℝ => √(1 / (2 * t))) below ((eventually_gt_atTop 0).mono fun t ht => (back t ht).1) ?_ h
      exact lim.congr' ((eventually_gt_atTop 0).mono fun t ht => by show _ = lik rows (rayleighCounts √(1 / (2 * t))); rw [(back t ht).2])
    · push Not at h1
      have lim := steps_start hr
      rw [lik_never hr h1] at lim
      refine none_of_limit (k := 𝓝[>] (0:ℝ)) (F := fun t : ℝ => √(1 / (2 * t))) below (eventually_mem_nhdsWithin.mono fun t ht => (back t ht).1) ?_ h
      exact lim.congr' (eventually_mem_nhdsWithin.mono fun t ht => by show _ = lik rows (rayleighCounts √(1 / (2 * t))); rw [(back t ht).2])
  · intro h
    obtain ⟨σ₀, h0, h1, -⟩ := rounded_rayleigh_one_best hr h
    refine ⟨σ₀, h0, fun σ hs => ?_⟩
    rcases eq_or_ne σ σ₀ with rfl | hne
    · exact le_rfl
    · exact (h1 σ hs hne).le

end Surpyval.CountsRounded

#print axioms Surpyval.CountsRounded.rounded_share
#print axioms Surpyval.CountsRounded.rounded_lik
#print axioms Surpyval.CountsRounded.rounded_exponential
#print axioms Surpyval.CountsRounded.rounded_exponential_none
#print axioms Surpyval.CountsRounded.rounded_rayleigh_one_best
#print axioms Surpyval.CountsRounded.rounded_rayleigh_best_iff
