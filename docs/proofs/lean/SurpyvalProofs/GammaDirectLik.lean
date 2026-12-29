import SurpyvalProofs.GammaDirectRunning

/-!
# The slopes of the log-likelihood of failures and running units

For rows that are failures at known ages and units still running (`Row.Watched`), in `κ = log k` and `θ = log m`: `scaledLik rows (κ, θ)` is the log-likelihood of SurPyval's rows at the Gamma with the shape `e^κ` and the rate `e^(κ - θ)`.

* `lik_slopes`: its first three slopes along any line, `likOne`, `likTwo` and `likThree`: the sums over the rows of those of Lemma 1 of `docs/proofs/gamma_direct.rst`.
* `likOne_linear`, `likTwo_quadratic`: the first is linear in the direction, the second a quadratic form.
* `continuous_likOne`, `continuous_likTwo`: both depend on the place without a jump.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-- A failure at a known age or a unit still running, at an age above 0, with nothing truncated and a weight above 0. -/
def Row.Watched (row : Row) : Prop := row.Plain ∧ ((∃ x, row.seen = .failedAt x) ∨ ∃ x, row.seen = .running x)

end Surpyval

namespace Surpyval.GammaDirectLik

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaBetaGompertzExists GammaDirectRunning

lemma Watched.age_pos {row : Row} (h : row.Watched) : 0 < row.age := by
  obtain ⟨⟨⟨-, -, hl⟩, ⟨h1, h2⟩, hs⟩, h⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h1 h2; subst h1 h2
  rcases h with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
  · exact hl.1
  · exact hs x rfl

/-! ## Row by row -/

/-- The first slope of a row's part along `(a, b)`. -/
noncomputable def rowOne (a b κ θ : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => gOne a b κ θ (log x)
  | .running x => runOne (log x) a b κ θ
  | _ => 0

/-- The second. -/
noncomputable def rowTwo (a b κ θ : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => gTwo a b κ θ (log x)
  | .running x => runTwo (log x) a b κ θ
  | _ => 0

/-- The third. -/
noncomputable def rowThree (a b κ θ : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => gThree a b κ θ (log x)
  | .running x => runThree (log x) a b κ θ
  | _ => 0

/-- What a row adds: `g` at a failure less the log of its age, or the log of the chance to run on. -/
lemma logSeen_failedAt {x l n : ℝ} {r : WithTop ℝ} (h : (⟨.failedAt x, l, r, n⟩ : Row).Watched) (κ θ : ℝ) : logSeen ⟨.failedAt x, l, r, n⟩ κ θ = gOf κ θ (log x) - log x := by
  have hx : 0 < x := Watched.age_pos h
  rw [logSeen_failed hx]; rfl

lemma logSeen_running {x l n : ℝ} {r : WithTop ℝ} (h : (⟨.running x, l, r, n⟩ : Row).Watched) (κ θ : ℝ) : logSeen ⟨.running x, l, r, n⟩ κ θ = log (cut (log x) (fun _ => 1) κ θ) := by
  have hx : 0 < x := Watched.age_pos h
  obtain ⟨⟨-, ⟨rfl, rfl⟩, -⟩, -⟩ := h
  rw [← log_surv hx]; rfl

/-- **The slopes of a row's part along a line** (Lemma 1 of gamma_direct.rst). -/
lemma row_slopes {row : Row} (h : row.Watched) (κ θ a b t : ℝ) : HasDerivAt (fun t => logSeen row (κ + t * a) (θ + t * b)) (rowOne a b (κ + t * a) (θ + t * b) row) t ∧
    HasDerivAt (fun t => rowOne a b (κ + t * a) (θ + t * b) row) (rowTwo a b (κ + t * a) (θ + t * b) row) t ∧
    HasDerivAt (fun t => rowTwo a b (κ + t * a) (θ + t * b) row) (rowThree a b (κ + t * a) (θ + t * b) row) t := by
  obtain ⟨seen, l, r, n⟩ := row
  rcases h.2 with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
  · refine ⟨?_, slope_two κ θ a b (log x) t, slope_three κ θ a b (log x) t⟩
    simp only [logSeen_failedAt h]
    exact (slope_one κ θ a b (log x) t).sub_const _
  · obtain ⟨d1, d2, d3⟩ := running_slopes (log x) κ θ a b t
    refine ⟨?_, d2, d3⟩
    simp only [logSeen_running h]
    exact d1

/-! ## The sums -/

/-- The first slope of the log-likelihood along `(a, b)`. -/
noncomputable def likOne (rows : List Row) (a b κ θ : ℝ) : ℝ := (rows.map fun row => row.n * rowOne a b κ θ row).sum
/-- The second. -/
noncomputable def likTwo (rows : List Row) (a b κ θ : ℝ) : ℝ := (rows.map fun row => row.n * rowTwo a b κ θ row).sum
/-- The third. -/
noncomputable def likThree (rows : List Row) (a b κ θ : ℝ) : ℝ := (rows.map fun row => row.n * rowThree a b κ θ row).sum

variable {rows : List Row}

lemma hasDerivAt_listSum {f f' : Row → ℝ → ℝ} {t : ℝ} (h : ∀ row ∈ rows, HasDerivAt (f row) (f' row t) t) :
    HasDerivAt (fun t => (rows.map fun row => row.n * f row t).sum) (rows.map fun row => row.n * f' row t).sum t := by
  induction rows with
  | nil => simpa using hasDerivAt_const t (0 : ℝ)
  | cons row rest ih =>
    simp only [List.map_cons, List.sum_cons]
    exact ((h row (by simp)).const_mul row.n).add (ih fun q hq => h q (by simp [hq]))

/-- **The first three slopes of the log-likelihood along any line.** -/
theorem lik_slopes (h : ∀ row ∈ rows, row.Watched) (κ θ a b t : ℝ) : HasDerivAt (fun t => scaledLik rows (κ + t * a, θ + t * b)) (likOne rows a b (κ + t * a) (θ + t * b)) t ∧
    HasDerivAt (fun t => likOne rows a b (κ + t * a) (θ + t * b)) (likTwo rows a b (κ + t * a) (θ + t * b)) t ∧
    HasDerivAt (fun t => likTwo rows a b (κ + t * a) (θ + t * b)) (likThree rows a b (κ + t * a) (θ + t * b)) t := by
  refine ⟨?_, hasDerivAt_listSum (f' := fun row t => rowTwo a b (κ + t * a) (θ + t * b) row) fun row hr => (row_slopes (h row hr) κ θ a b t).2.1,
    hasDerivAt_listSum (f' := fun row t => rowThree a b (κ + t * a) (θ + t * b) row) fun row hr => (row_slopes (h row hr) κ θ a b t).2.2⟩
  simp only [scaledLik_eq fun row hr => (h row hr).1]
  exact hasDerivAt_listSum (f' := fun row t => rowOne a b (κ + t * a) (θ + t * b) row) fun row hr => (row_slopes (h row hr) κ θ a b t).1

/-! ## Linear and quadratic in the direction -/

lemma gOne_linear (a b κ θ τ : ℝ) : gOne a b κ θ τ = a * gOne 1 0 κ θ τ + b * gOne 0 1 κ θ τ := by unfold gOne; ring

lemma gTwo_quadratic (a b κ θ τ : ℝ) : gTwo a b κ θ τ = a ^ 2 * gTwo 1 0 κ θ τ + a * b * (gTwo 1 1 κ θ τ - gTwo 1 0 κ θ τ - gTwo 0 1 κ θ τ) + b ^ 2 * gTwo 0 1 κ θ τ := by unfold gTwo; ring

lemma runOne_linear (q a b κ θ : ℝ) : runOne q a b κ θ = a * runOne q 1 0 κ θ + b * runOne q 0 1 κ θ := by
  have h1 := (good_slopes 1 0 κ θ).1
  have h2 := (good_slopes 0 1 κ θ).1
  unfold runOne
  rw [show gOne a b κ θ = fun τ => a * gOne 1 0 κ θ τ + b * gOne 0 1 κ θ τ from funext fun τ => gOne_linear a b κ θ τ, mean_add (h1.smul _) (h2.smul _), mean_smul, mean_smul]

/-- `E[g''] + E[g'²]`. -/
lemma runTwo_eq (q a b κ θ : ℝ) : runTwo q a b κ θ = mean q (fun τ => gTwo a b κ θ τ + gOne a b κ θ τ ^ 2) κ θ - runOne q a b κ θ ^ 2 := by
  obtain ⟨-, h2, -, h11, -, -⟩ := good_slopes a b κ θ
  unfold runTwo; rw [mean_square, mean_add h2 h11]; unfold runOne; ring

lemma runTwo_quadratic (q a b κ θ : ℝ) : runTwo q a b κ θ = a ^ 2 * runTwo q 1 0 κ θ + a * b * (runTwo q 1 1 κ θ - runTwo q 1 0 κ θ - runTwo q 0 1 κ θ) + b ^ 2 * runTwo q 0 1 κ θ := by
  have g : ∀ a b, Good κ θ fun τ => gTwo a b κ θ τ + gOne a b κ θ τ ^ 2 := fun a b => (good_slopes a b κ θ).2.1.add (good_slopes a b κ θ).2.2.2.1
  have e : (fun τ => gTwo a b κ θ τ + gOne a b κ θ τ ^ 2) = fun τ => ((a ^ 2 - a * b) * (gTwo 1 0 κ θ τ + gOne 1 0 κ θ τ ^ 2) + a * b * (gTwo 1 1 κ θ τ + gOne 1 1 κ θ τ ^ 2)) +
      (b ^ 2 - a * b) * (gTwo 0 1 κ θ τ + gOne 0 1 κ θ τ ^ 2) := by
    funext τ; rw [gTwo_quadratic a b, gOne_linear a b, gOne_linear 1 1]; ring
  simp only [runTwo_eq]
  rw [e, mean_add (((g 1 0).smul _).add ((g 1 1).smul _)) ((g 0 1).smul _), mean_add ((g 1 0).smul _) ((g 1 1).smul _), mean_smul, mean_smul, mean_smul, runOne_linear q a b, runOne_linear q 1 1]
  ring

lemma rowOne_linear (a b κ θ : ℝ) (row : Row) : rowOne a b κ θ row = a * rowOne 1 0 κ θ row + b * rowOne 0 1 κ θ row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp only [rowOne]
  · exact gOne_linear ..
  · exact runOne_linear ..
  all_goals ring

lemma rowTwo_quadratic (a b κ θ : ℝ) (row : Row) :
    rowTwo a b κ θ row = a ^ 2 * rowTwo 1 0 κ θ row + a * b * (rowTwo 1 1 κ θ row - rowTwo 1 0 κ θ row - rowTwo 0 1 κ θ row) + b ^ 2 * rowTwo 0 1 κ θ row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp only [rowTwo]
  · exact gTwo_quadratic ..
  · exact runTwo_quadratic ..
  all_goals ring

lemma likOne_linear (rows : List Row) (a b κ θ : ℝ) : likOne rows a b κ θ = a * likOne rows 1 0 κ θ + b * likOne rows 0 1 κ θ := by
  unfold likOne
  induction rows with
  | nil => simp
  | cons row rest ih => simp only [List.map_cons, List.sum_cons]; rw [ih, rowOne_linear a b]; ring

/-- The second slope along `(1, 0)` and then `(0, 1)`. -/
noncomputable def likCross (rows : List Row) (κ θ : ℝ) : ℝ := (likTwo rows 1 1 κ θ - likTwo rows 1 0 κ θ - likTwo rows 0 1 κ θ) / 2

lemma likTwo_quadratic (rows : List Row) (a b κ θ : ℝ) : likTwo rows a b κ θ = a ^ 2 * likTwo rows 1 0 κ θ + 2 * (a * b) * likCross rows κ θ + b ^ 2 * likTwo rows 0 1 κ θ := by
  unfold likCross likTwo
  induction rows with
  | nil => simp
  | cons row rest ih => simp only [List.map_cons, List.sum_cons]; rw [ih, rowTwo_quadratic a b]; ring

/-! ## No jumps -/

/-- An integral with `e^g` over the ages above `q` depends on the place without a jump. -/
lemma continuous_cut (q : ℝ) {W : ℝ → ℝ → ℝ → ℝ} (hW : Continuous fun p : ℝ × ℝ × ℝ => W p.1 p.2.1 p.2.2) (hC : ∀ κ₂, ∃ C, ∀ κ θ τ, κ ≤ κ₂ → |W κ θ τ| ≤ C * (1 + pOf κ θ τ) ^ 3) :
    Continuous fun p : ℝ × ℝ => cut q (W p.1 p.2) p.1 p.2 := by
  refine continuous_iff_continuousAt.2 fun p₀ => ?_
  obtain ⟨C, c⟩ := hC (p₀.1 + 1)
  obtain ⟨B, hB, bB⟩ := box_bound (p₀.1 - 1) (p₀.1 + 1) (|p₀.2| + 1)
  have cg : Continuous fun p : ℝ × ℝ × ℝ => gOf p.1 p.2.1 p.2.2 := by
    have h1 := (differentiable_logN.continuous.comp (continuous_fst (X := ℝ) (Y := ℝ × ℝ)))
    have h2 : Continuous fun p : ℝ × ℝ × ℝ => pOf p.1 p.2.1 p.2.2 := by have := continuous_phi; unfold pOf; fun_prop
    exact h1.neg.sub h2
  have near : ∀ᶠ p : ℝ × ℝ in 𝓝 p₀, |p.1 - p₀.1| < 1 ∧ |p.2 - p₀.2| < 1 := by
    filter_upwards [Metric.ball_mem_nhds p₀ one_pos] with p hp
    rw [Metric.mem_ball, Prod.dist_eq, max_lt_iff, dist_eq, dist_eq] at hp; exact hp
  have full : Continuous fun p : ℝ × ℝ × ℝ => W p.1 p.2.1 p.2.2 * exp (gOf p.1 p.2.1 p.2.2) := hW.mul (continuous_exp.comp cg)
  refine continuousAt_of_dominated (bound := fun τ => |C| * B τ) ?_ ?_ (hB.const_mul _).integrableOn ?_
  · exact Eventually.of_forall fun p => (full.comp (by fun_prop : Continuous fun τ : ℝ => (p.1, p.2, τ))).aestronglyMeasurable
  · filter_upwards [near] with p hp
    refine Eventually.of_forall fun τ => ?_
    have a1 := abs_lt.1 hp.1
    have a2 : |p.2| ≤ |p₀.2| + 1 := by have := abs_sub_abs_le_abs_sub p.2 p₀.2; linarith [hp.2]
    have hP := pOf_nonneg p.1 p.2 τ
    rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le]
    calc _ ≤ C * (1 + pOf p.1 p.2 τ) ^ 3 * exp (gOf p.1 p.2 τ) := mul_le_mul_of_nonneg_right (c _ _ τ (by linarith)) (exp_pos _).le
      _ ≤ |C| * (1 + pOf p.1 p.2 τ) ^ 3 * exp (gOf p.1 p.2 τ) := by gcongr; exact le_abs_self C
      _ = |C| * ((1 + pOf p.1 p.2 τ) ^ 3 * exp (gOf p.1 p.2 τ)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (bB _ _ τ (by linarith) (by linarith) a2) (abs_nonneg _)
  · exact Eventually.of_forall fun τ => (full.comp (by fun_prop : Continuous fun p : ℝ × ℝ => (p.1, p.2, τ))).continuousAt

lemma continuous_mean (q : ℝ) {W : ℝ → ℝ → ℝ → ℝ} (hW : Continuous fun p : ℝ × ℝ × ℝ => W p.1 p.2.1 p.2.2) (hC : ∀ κ₂, ∃ C, ∀ κ θ τ, κ ≤ κ₂ → |W κ θ τ| ≤ C * (1 + pOf κ θ τ) ^ 3) :
    Continuous fun p : ℝ × ℝ => mean q (W p.1 p.2) p.1 p.2 := by
  refine (continuous_cut q hW hC).div (continuous_cut q (W := fun _ _ _ => 1) continuous_const fun _ => ⟨1, fun κ θ τ _ => ?_⟩) fun p => (cut_pos q p.1 p.2).ne'
  have hp := pOf_nonneg κ θ τ
  rw [abs_one, one_mul]; exact one_le_pow₀ (by linarith)

lemma continuous_gOne_all (a b : ℝ) : Continuous fun p : ℝ × ℝ × ℝ => gOne a b p.1 p.2.1 p.2.2 := by
  have h1 : Continuous fun p : ℝ × ℝ × ℝ => beta (exp p.1) := (continuous_iff_continuousAt.2 fun x => (hasDerivAt_beta x).continuousAt).comp continuous_fst
  have := continuous_phi
  unfold gOne pOf eOf; fun_prop

lemma continuous_gTwo_all (a b : ℝ) : Continuous fun p : ℝ × ℝ × ℝ => gTwo a b p.1 p.2.1 p.2.2 := by
  have h1 : Continuous fun p : ℝ × ℝ × ℝ => beta (exp p.1) := (continuous_iff_continuousAt.2 fun x => (hasDerivAt_beta x).continuousAt).comp continuous_fst
  have h2 : Continuous fun p : ℝ × ℝ × ℝ => spread (exp p.1) := by
    have h3 : Continuous fun κ : ℝ => spread (exp κ) := continuous_iff_continuousAt.2 fun x =>
      ContinuousAt.comp (f := exp) (g := spread) (hasDerivAt_spread (exp_pos x)).continuousAt continuous_exp.continuousAt
    exact h3.comp continuous_fst
  have := continuous_phi
  unfold gTwo pOf eOf; fun_prop

lemma continuous_runOne (q a b : ℝ) : Continuous fun p : ℝ × ℝ => runOne q a b p.1 p.2 := by
  refine continuous_mean q (W := gOne a b) (continuous_gOne_all a b) fun κ₂ => ?_
  obtain ⟨K, hK, k⟩ := slopes_le a b κ₂
  refine ⟨K, fun κ θ τ h => (k κ θ τ h).1.trans (mul_le_mul_of_nonneg_left (le_self_pow₀ ?_ (by norm_num)) (by linarith))⟩
  linarith [pOf_nonneg κ θ τ]

lemma continuous_runTwo (q a b : ℝ) : Continuous fun p : ℝ × ℝ => runTwo q a b p.1 p.2 := by
  simp only [runTwo_eq]
  refine Continuous.sub ?_ ((continuous_runOne q a b).pow 2)
  refine continuous_mean q (W := fun κ θ τ => gTwo a b κ θ τ + gOne a b κ θ τ ^ 2) ((continuous_gTwo_all a b).add ((continuous_gOne_all a b).pow 2)) fun κ₂ => ?_
  obtain ⟨K, hK, k⟩ := slopes_le a b κ₂
  refine ⟨K + K ^ 2, fun κ θ τ h => ?_⟩
  obtain ⟨g1, g2, -⟩ := k κ θ τ h
  have hQ : 1 ≤ 1 + pOf κ θ τ := by linarith [pOf_nonneg κ θ τ]
  refine (abs_add_le _ _).trans ?_
  rw [abs_pow]
  have m1 := pow_le_pow_left₀ (abs_nonneg _) g1 2
  have m2 : K * (1 + pOf κ θ τ) ≤ K * (1 + pOf κ θ τ) ^ 3 := mul_le_mul_of_nonneg_left (le_self_pow₀ hQ (by norm_num)) (by linarith)
  have m3 : K ^ 2 * (1 + pOf κ θ τ) ^ 2 ≤ K ^ 2 * (1 + pOf κ θ τ) ^ 3 := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hQ (by norm_num)) (by positivity)
  linarith

lemma continuous_likOne (rows : List Row) (a b : ℝ) : Continuous fun p : ℝ × ℝ => likOne rows a b p.1 p.2 := by
  unfold likOne
  induction rows with
  | nil => simpa using continuous_const
  | cons row rest ih =>
    simp only [List.map_cons, List.sum_cons]
    refine (continuous_const.mul ?_).add ih
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x =>
      have c : Continuous fun p : ℝ × ℝ => ((p.1, p.2, log x) : ℝ × ℝ × ℝ) := by fun_prop
      show Continuous fun p : ℝ × ℝ => gOne a b p.1 p.2 (log x)
      exact Continuous.comp (f := fun p : ℝ × ℝ => ((p.1, p.2, log x) : ℝ × ℝ × ℝ)) (continuous_gOne_all a b) c
    | running x => exact continuous_runOne _ _ _
    | failedBy x => exact continuous_const
    | failedBetween x y => exact continuous_const

lemma continuous_likTwo (rows : List Row) (a b : ℝ) : Continuous fun p : ℝ × ℝ => likTwo rows a b p.1 p.2 := by
  unfold likTwo
  induction rows with
  | nil => simpa using continuous_const
  | cons row rest ih =>
    simp only [List.map_cons, List.sum_cons]
    refine (continuous_const.mul ?_).add ih
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x =>
      have c : Continuous fun p : ℝ × ℝ => ((p.1, p.2, log x) : ℝ × ℝ × ℝ) := by fun_prop
      show Continuous fun p : ℝ × ℝ => gTwo a b p.1 p.2 (log x)
      exact Continuous.comp (f := fun p : ℝ × ℝ => ((p.1, p.2, log x) : ℝ × ℝ × ℝ)) (continuous_gTwo_all a b) c
    | running x => exact continuous_runTwo _ _ _
    | failedBy x => exact continuous_const
    | failedBetween x y => exact continuous_const

end Surpyval.GammaDirectLik

#print axioms Surpyval.GammaDirectLik.lik_slopes
