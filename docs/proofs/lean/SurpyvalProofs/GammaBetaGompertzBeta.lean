import SurpyvalProofs.GammaBetaGompertzBetaLaw

/-!
# The Beta: one flat point, and the fit in hand

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 7 (case 2) and Theorem 15: exact failures at two different ages or more make the log-likelihood of the exact failures strictly concave with a closed and bounded set above any number; every other row only takes away from it; and on a triangle the
log-likelihood is below what its corners say.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzBeta

open GammaDirectLaw GammaDirectDigamma GammaBetaGompertzSharper GammaBetaGompertzBetaLaw

variable {rows : List Row}

/-- The weight of all rows. -/
noncomputable def allRows (rows : List Row) : ℝ := (rows.map fun row => row.n).sum

/-- The page's `C`: the log-likelihood of the exact failures alone. -/
noncomputable def exactLik (rows : List Row) (v : ℝ × ℝ) : ℝ := betaLogLik (rows.filter isExact) v.1 v.2

/-- Exact failures at two different ages. -/
def TwoAges (rows : List Row) : Prop := ∃ r₁ ∈ rows, ∃ r₂ ∈ rows, ∃ x y, r₁.seen = .failedAt x ∧ r₂.seen = .failedAt y ∧ x ≠ y

/-- The page's `D(ν, ν̄)`: how far `log B` is above its tangent plane at `ν̄`, with the slope in terms of `ψ`, the slope of `log Γ`. -/
noncomputable def lift (v w : ℝ × ℝ) : ℝ := logB v - logB w - ((v.1 - w.1) * (psi w.1 - psi (w.1 + w.2)) + (v.2 - w.2) * (psi w.2 - psi (w.1 + w.2)))

lemma sum_split (rows : List Row) (g : Row → ℝ) (c : ℝ) : (rows.map fun row => row.n * (g row - c)).sum = (rows.map fun row => row.n * g row).sum - allRows rows * c := by
  induction rows with
  | nil => simp [allRows]
  | cons row rows ih => simp only [allRows, List.map_cons, List.sum_cons] at ih ⊢; rw [ih]; ring

lemma lik_split (h : ∀ row ∈ rows, InUnit row) {v : ℝ × ℝ} (hv : v ∈ Both) : betaLogLik rows v.1 v.2 = (rows.map fun row => row.n * rowMass row v).sum - allRows rows * logB v := by
  rw [beta_lik h hv, sum_split rows (fun row => rowMass row v)]

lemma sum_convex (h : ∀ row ∈ rows, InUnit row) : ConvexOn ℝ Both fun v => (rows.map fun row => row.n * rowMass row v).sum := by
  induction rows with
  | nil => simpa using convexOn_const (0 : ℝ) both_convex
  | cons row rows ih =>
    have h1 := h row List.mem_cons_self
    exact (((rowMass_convex h1).smul h1.1.1.1.le).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))).congr fun v _ => by simp

/-- The sums over exact failures are lines. -/
lemma sum_line (h : ∀ row ∈ rows, isExact row = true) (v w : ℝ × ℝ) {a b : ℝ} (hab : a + b = 1) :
    (rows.map fun row => row.n * rowMass row (a • v + b • w)).sum = a * (rows.map fun row => row.n * rowMass row v).sum + b * (rows.map fun row => row.n * rowMass row w).sum := by
  induction rows with
  | nil => simp
  | cons row rows ih =>
    have h1 := h row List.mem_cons_self
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x =>
      simp only [List.map_cons, List.sum_cons, ih fun r hr => h r (List.mem_cons_of_mem _ hr)]
      change n * ages _ x + _ = a * (n * ages v x + _) + b * (n * ages w x + _)
      rw [ages_mean v w hab]; ring
    | _ => simp [isExact] at h1

lemma exact_rows (h : ∀ row ∈ rows, InUnit row) : (∀ row ∈ rows.filter isExact, InUnit row) ∧ ∀ row ∈ rows.filter isExact, isExact row = true :=
  ⟨fun row hr => h row (List.mem_filter.1 hr).1, fun _ hr => (List.mem_filter.1 hr).2⟩

lemma weight_pos (h : ∀ row ∈ rows, InUnit row) (hne : rows ≠ []) : 0 < allRows rows :=
  List.sum_pos _ (fun w hw => by obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hw; exact (h d hd).1.1.1) (by simpa using hne)

lemma exact_there (h2 : TwoAges rows) : rows.filter isExact ≠ [] := by
  obtain ⟨r, hr, -, -, x, -, hx, -, -⟩ := h2
  exact List.ne_nil_of_mem (List.mem_filter.2 ⟨hr, by unfold isExact; rw [hx]⟩)

/-- The log-likelihood of the exact failures is strictly concave. -/
lemma exactLik_concave (h : ∀ row ∈ rows, InUnit row) (h2 : TwoAges rows) : StrictConcaveOn ℝ Both (exactLik rows) := by
  obtain ⟨h1, he⟩ := exact_rows h
  have hn := weight_pos h1 (exact_there h2)
  refine ⟨both_convex, fun v hv w hw hvw a b ha hb hab => ?_⟩
  have := mul_lt_mul_of_pos_left (logB_convex.2 hv hw hvw ha hb hab) hn
  simp only [smul_eq_mul] at this ⊢
  unfold exactLik
  rw [lik_split h1 hv, lik_split h1 hw, lik_split h1 (both_convex hv hw ha.le hb.le hab), sum_line he v w hab]
  linarith

/-- Where a strictly concave function is flat it is higher than anywhere else. -/
lemma flat_lower {F : ℝ × ℝ → ℝ} {J : Set (ℝ × ℝ)} (conc : StrictConcaveOn ℝ J F) {v w : ℝ × ℝ} (hv : v ∈ J) (flat : HasFDerivAt F (0 : ℝ × ℝ →L[ℝ] ℝ) v) (hw : w ∈ J) (hne : w ≠ v) : F w < F v := by
  refine GeneralBest.highest_lt conc (GeneralBest.highest_of_flat conc.concaveOn hv fun y _ => ?_) hw hne
  have d : HasDerivAt (fun t : ℝ => v + t • (y - v)) (y - v) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - v)).const_add v
  have h3 := HasFDerivAt.comp_hasDerivAt (0 : ℝ) (by simpa using flat) d
  exact h3.congr_deriv (show _ = (0 : ℝ) from rfl)

/-- **Theorem 7, case 2** of gamma_beta_gompertz.rst: a Beta with exact failures at two different ages or more, and no other row. Where the slope of the log-likelihood is zero in both parameters, every other Beta has a lower one: there is no more than one such point, and it is the best answer. -/
theorem beta_one_flat (h : ∀ row ∈ rows, InUnit row) (he : ∀ row ∈ rows, isExact row = true) (h2 : TwoAges rows) {v : ℝ × ℝ} (hv : v ∈ Both) (flat : HasFDerivAt (fun v : ℝ × ℝ => betaLogLik rows v.1 v.2) (0 : ℝ × ℝ →L[ℝ] ℝ) v) {w : ℝ × ℝ} (hw : w ∈ Both) (hne : w ≠ v) :
    betaLogLik rows w.1 w.2 < betaLogLik rows v.1 v.2 := by
  have e : rows.filter isExact = rows := List.filter_eq_self.2 he
  have conc := exactLik_concave h h2
  have e2 : exactLik rows = fun v : ℝ × ℝ => betaLogLik rows v.1 v.2 := by funext v; unfold exactLik; rw [e]
  rw [e2] at conc
  exact flat_lower conc hv flat hw hne

/-! ## The region -/

/-- With exact failures at two ages, `log B` outgrows the line that they make, at every end of the quadrant. -/
lemma mass_grows {X Y : ℝ} (hX : X < 0) (hXY : Y < log (1 - exp X)) (hY : Y < 0) : ∃ δ > 0, ∃ c, ∀ v ∈ Both, δ * (v.1 + v.2) - c ≤ logB v - (v.1 * X + v.2 * Y) ∧ -log v.1 - (v.1 + v.2) * log 2 ≤ logB v - (v.1 * X + v.2 * Y) ∧ -log v.2 - (v.1 + v.2) * log 2 ≤ logB v - (v.1 * X + v.2 * Y) := by
  have g1 : exp X < 1 := exp_lt_one_iff.2 hX
  -- a stretch of ages at which both logs are above the means
  obtain ⟨x2, h1, h2, h3⟩ : ∃ x2, exp X < x2 ∧ x2 < 1 ∧ Y < log (1 - x2) := by
    have ct : ContinuousAt (fun x => log (1 - x)) (exp X) := ((continuousAt_const.sub continuousAt_id).log (by change 1 - exp X ≠ 0; linarith))
    have ev : ∀ᶠ x in 𝓝[>] (exp X), Y < log (1 - x) := (ct.eventually (lt_mem_nhds hXY)).filter_mono nhdsWithin_le_nhds
    obtain ⟨x, h1, h2⟩ := (ev.and (Ioo_mem_nhdsGT g1)).exists
    exact ⟨x, h2.1, h2.2, h1⟩
  obtain ⟨x1, h4, h5⟩ := exists_between h1
  have p1 : 0 < x1 := (exp_pos X).trans h4
  have l1 : X < log x1 := by rw [← log_exp X]; exact log_lt_log (exp_pos X) h4
  set δ := min (log x1 - X) (log (1 - x2) - Y) with hδ
  have dp : 0 < δ := lt_min (by linarith) (by linarith)
  have below : ∀ v ∈ Both, ∀ {A : Set ℝ}, A ⊆ Ioo 0 1 → IsOpen A → ∀ {m : ℝ}, 0 < m → m ≤ ∫ x in A, exp (ages v x) → log m ≤ logB v := fun v hv A hA oA m hm hle => by
    rw [← whole_mass hv]
    exact log_le_log hm (hle.trans (setIntegral_mono_set (ages_integrable hv) (Eventually.of_forall fun t => (exp_pos _).le) (Eventually.of_forall fun x hx => hA hx)))
  have neg : ∀ x ∈ Ioo (0 : ℝ) 1, log x < 0 ∧ log (1 - x) < 0 := fun x hx => ⟨log_neg hx.1 hx.2, log_neg (by linarith [hx.2]) (by linarith [hx.1])⟩
  have half : ∀ {a b : ℝ}, 0 < a → 0 < b → -log a - (a + b) * log 2 ≤ logB (a, b) := fun {a b} ha hb => by
    have hv : (a, b) ∈ Both := ⟨ha, hb⟩
    have sub : Ioo (0 : ℝ) (1 / 2) ⊆ Ioo 0 1 := Ioo_subset_Ioo_right (by norm_num)
    have i := (intervalIntegral.intervalIntegrable_rpow' (a := 0) (b := 1 / 2) (r := a - 1) (by linarith)).1
    have e1 : ∫ x in Ioo (0 : ℝ) (1 / 2), x ^ (a - 1) = (1 / 2) ^ a / a := by
      rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le (by norm_num), integral_rpow (.inl (by linarith))]
      rw [sub_add_cancel, zero_rpow ha.ne', sub_zero]
    have k : exp (-(b * log 2)) * ((1 / 2) ^ a / a) ≤ ∫ x in Ioo (0 : ℝ) (1 / 2), exp (ages (a, b) x) := by
      rw [← e1, ← integral_const_mul]
      refine setIntegral_mono_on ((i.mono_set Ioo_subset_Ioc_self).const_mul _) ((ages_integrable hv).mono_set sub) measurableSet_Ioo fun x hx => ?_
      have hx' := sub hx
      rw [rpow_def_of_pos hx.1, ← exp_add]
      refine exp_le_exp.2 ?_
      have : -log 2 ≤ log (1 - x) := by rw [← log_inv]; exact log_le_log (by norm_num) (by linarith [hx.2])
      have h6 := (neg x hx').2
      simp only [ages]; nlinarith
    have := below (a, b) hv sub isOpen_Ioo (by positivity) k
    rw [log_mul (exp_pos _).ne' (by positivity), log_exp, log_div (by positivity) ha.ne', log_rpow (by norm_num), one_div, log_inv] at this
    linarith
  refine ⟨δ, dp, -log (x2 - x1), fun v hv => ⟨?_, ?_, ?_⟩⟩
  · have sub : Ioo x1 x2 ⊆ Ioo 0 1 := Ioo_subset_Ioo p1.le h2.le
    have k : (x2 - x1) * exp (δ * (v.1 + v.2) + (v.1 * X + v.2 * Y)) ≤ ∫ x in Ioo x1 x2, exp (ages v x) := by
      have e1 : ∫ _ in Ioo x1 x2, exp (δ * (v.1 + v.2) + (v.1 * X + v.2 * Y)) = (x2 - x1) * exp (δ * (v.1 + v.2) + (v.1 * X + v.2 * Y)) := by
        rw [setIntegral_const, smul_eq_mul]; congr 1; simp [Measure.real, h5.le]
      rw [← e1]
      refine setIntegral_mono_on (by simp) ((ages_integrable hv).mono_set sub) measurableSet_Ioo fun x hx => exp_le_exp.2 ?_
      obtain ⟨n1, n2⟩ := neg x (sub hx)
      have m1 : δ + X ≤ log x := by have := log_le_log p1 hx.1.le; linarith [min_le_left (log x1 - X) (log (1 - x2) - Y)]
      have m2 : δ + Y ≤ log (1 - x) := by have := log_le_log (show 0 < 1 - x2 by linarith) (show 1 - x2 ≤ 1 - x by linarith [hx.2]); linarith [min_le_right (log x1 - X) (log (1 - x2) - Y)]
      have := mul_le_mul_of_nonneg_left m1 hv.1.le
      have := mul_le_mul_of_nonneg_left m2 hv.2.le
      unfold ages; linarith
    have := below v hv sub isOpen_Ioo (mul_pos (sub_pos.2 h5) (exp_pos _)) k
    rw [log_mul (sub_pos.2 h5).ne' (exp_pos _).ne', log_exp] at this
    linarith
  · have := half hv.1 hv.2
    have a1 := mul_neg_of_pos_of_neg hv.1 hX
    have a2 := mul_neg_of_pos_of_neg hv.2 hY
    have e : logB (v.1, v.2) = logB v := rfl
    rw [e] at this; linarith
  · have := half hv.2 hv.1
    have a1 := mul_neg_of_pos_of_neg hv.1 hX
    have a2 := mul_neg_of_pos_of_neg hv.2 hY
    have e : logB (v.2, v.1) = logB v := by unfold logB; simp only; rw [add_comm v.2 v.1]; ring
    rw [e] at this; linarith

/-- The sums of the exact failures, as a line in `(a, b)`. -/
lemma exact_sums (h : ∀ row ∈ rows, InUnit row) (he : ∀ row ∈ rows, isExact row = true) (h2 : TwoAges rows) : ∃ X Y c : ℝ, X < 0 ∧ Y < 0 ∧ Y < log (1 - exp X) ∧
    ∀ v, (rows.map fun row => row.n * rowMass row v).sum = allRows rows * (v.1 * X + v.2 * Y) - c := by
  have hN : 0 < allRows rows := weight_pos h (by obtain ⟨r, hr, -⟩ := h2; exact List.ne_nil_of_mem hr)
  -- the log of the age of a row, and that of one less it
  set p : Row → ℝ := fun row => match row.seen with | .failedAt x => log x | _ => 0 with hp
  set q : Row → ℝ := fun row => match row.seen with | .failedAt x => log (1 - x) | _ => 0 with hq
  have age : ∀ row ∈ rows, ∃ x, row.seen = .failedAt x ∧ 0 < x ∧ x < 1 := fun row hr => by
    have h1 := h row hr
    have h3 := he row hr
    obtain ⟨⟨⟨-, hl0, hl⟩, -, -⟩, h4⟩ := h1
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => exact ⟨x, rfl, lt_of_le_of_lt hl0 hl.1, h4⟩
    | _ => simp [isExact] at h3
  set P := (rows.map fun row => row.n * p row).sum with hP
  set Q := (rows.map fun row => row.n * q row).sum with hQ
  have mass : ∀ row ∈ rows, ∀ v : ℝ × ℝ, rowMass row v = (v.1 - 1) * p row + (v.2 - 1) * q row := fun row hr v => by
    obtain ⟨x, hx, -⟩ := age row hr
    simp only [rowMass, hp, hq, hx, ages]
  have line : ∀ v : ℝ × ℝ, (rows.map fun row => row.n * rowMass row v).sum = (v.1 - 1) * P + (v.2 - 1) * Q := fun v => by
    rw [hP, hQ, ← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
    exact congrArg List.sum (List.map_congr_left fun row hr => by rw [mass row hr]; ring)
  have ne : rows ≠ [] := by obtain ⟨r, hr, -⟩ := h2; exact List.ne_nil_of_mem hr
  have Pn : P < 0 := by
    have := List.sum_lt_sum_of_ne_nil ne (f := fun row => row.n * p row) (g := fun _ => (0 : ℝ)) fun row hr => by
      obtain ⟨x, hx, x0, x1⟩ := age row hr
      simp only [hp, hx]; exact mul_neg_of_pos_of_neg (h row hr).1.1.1 (log_neg x0 x1)
    simpa using this
  have Qn : Q < 0 := by
    have := List.sum_lt_sum_of_ne_nil ne (f := fun row => row.n * q row) (g := fun _ => (0 : ℝ)) fun row hr => by
      obtain ⟨x, hx, x0, x1⟩ := age row hr
      simp only [hq, hx]; exact mul_neg_of_pos_of_neg (h row hr).1.1.1 (log_neg (by linarith) (by linarith))
    simpa using this
  refine ⟨P / allRows rows, Q / allRows rows, P + Q, div_neg_of_neg_of_pos Pn hN, div_neg_of_neg_of_pos Qn hN, ?_, fun v => by rw [line]; field_simp; ring⟩
  set X := P / allRows rows with hX
  have Xn : X < 0 := div_neg_of_neg_of_pos Pn hN
  set g := exp X with hg
  have g0 : 0 < g := exp_pos X
  have g1 : g < 1 := exp_lt_one_iff.2 Xn
  -- the tangent of `log(1 - x)` in `log x`
  have tan : ∀ x, 0 < x → x < 1 → log (1 - x) ≤ log (1 - g) - g / (1 - g) * (log x - X) ∧ (x ≠ g → log (1 - x) < log (1 - g) - g / (1 - g) * (log x - X)) := fun x x0 x1 => by
    have w : 0 < 1 - g := by linarith
    have a1 := log_le_sub_one_of_pos (show 0 < (1 - x) / (1 - g) from div_pos (by linarith) w)
    have a2 := log_le_sub_one_of_pos (show 0 < x / g from div_pos x0 g0)
    rw [log_div (by linarith) w.ne'] at a1
    rw [log_div x0.ne' g0.ne', hg, log_exp, ← hg] at a2
    have a3 := mul_le_mul_of_nonneg_left a2 (div_pos g0 w).le
    have e : (1 - x) / (1 - g) - 1 = -(g / (1 - g) * (x / g - 1)) := by field_simp; ring
    refine ⟨by linarith, fun hne => ?_⟩
    have a4 := log_lt_sub_one_of_pos (show 0 < x / g from div_pos x0 g0) (fun hc => hne ((div_eq_one_iff_eq g0.ne').1 hc))
    rw [log_div x0.ne' g0.ne', hg, log_exp, ← hg] at a4
    have := mul_lt_mul_of_pos_left a4 (div_pos g0 w)
    linarith
  obtain ⟨r₁, m1, r₂, m2, x, y, hx, hy, hxy⟩ := h2
  have lt : Q < (rows.map fun row => row.n * (log (1 - g) - g / (1 - g) * (p row - X))).sum := by
    refine List.sum_lt_sum _ _ (fun row hr => ?_) ?_
    · obtain ⟨z, hz, z0, z1⟩ := age row hr
      simp only [hp, hq, hz]; exact mul_le_mul_of_nonneg_left (tan z z0 z1).1 (h row hr).1.1.1.le
    · have pick : ∀ row ∈ rows, ∀ z, row.seen = .failedAt z → z ≠ g → row.n * q row < row.n * (log (1 - g) - g / (1 - g) * (p row - X)) := fun row hr z hz hne => by
        obtain ⟨z', hz', z0, z1⟩ := age row hr
        obtain rfl : z = z' := by rw [hz] at hz'; exact Seen.failedAt.inj hz'
        simp only [hp, hq, hz]; exact mul_lt_mul_of_pos_left ((tan z z0 z1).2 hne) (h row hr).1.1.1
      by_cases hc : x = g
      · exact ⟨r₂, m2, pick r₂ m2 y hy fun h => hxy (by rw [hc, h])⟩
      · exact ⟨r₁, m1, pick r₁ m1 x hx hc⟩
  have e : (rows.map fun row => row.n * (log (1 - g) - g / (1 - g) * (p row - X))).sum = allRows rows * log (1 - g) := by
    have e1 : ∀ row : Row, row.n * (log (1 - g) - g / (1 - g) * (p row - X)) = row.n * (log (1 - g) + g / (1 - g) * X) + -(g / (1 - g)) * (row.n * p row) := fun row => by ring
    simp only [e1]
    rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_right, ← hP]
    have : P = allRows rows * X := by rw [hX]; field_simp
    rw [this]; unfold allRows; ring
  rw [e] at lt
  rw [div_lt_iff₀ hN]; linarith

/-- **Theorem 15 (a)** of gamma_beta_gompertz.rst. A Beta with exact failures at two different ages or more, and any other rows. The log-likelihood `L` is at most `C`, that of the exact failures alone. The parameters with `C` at least any number are a closed, bounded and convex set in `a, b > 0`. And where the
tangent plane of `C`, at any `ν`, is below `c`, `L` is: so half planes cut out a polygon that holds every point with `L ≥ c`. -/
theorem beta_region (h : ∀ row ∈ rows, InUnit row) (h2 : TwoAges rows) :
    (∀ v ∈ Both, betaLogLik rows v.1 v.2 ≤ exactLik rows v) ∧ (∀ c, IsCompact {v | v ∈ Both ∧ c ≤ exactLik rows v} ∧ Convex ℝ {v | v ∈ Both ∧ c ≤ exactLik rows v}) ∧
      ∀ v ∈ Both, ∀ C' : ℝ × ℝ →L[ℝ] ℝ, HasFDerivAt (exactLik rows) C' v → ∀ w ∈ Both, ∀ c, exactLik rows v + C' (w - v) < c → betaLogLik rows w.1 w.2 < c := by
  obtain ⟨h1, he⟩ := exact_rows h
  have conc := exactLik_concave h h2
  have below : ∀ v ∈ Both, betaLogLik rows v.1 v.2 ≤ exactLik rows v := fun v hv => by
    unfold exactLik
    rw [beta_lik h hv, beta_lik h1 hv]
    clear conc h1 he h2
    induction rows with
    | nil => simp
    | cons row rows ih =>
      have ih := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
      have h3 := h row List.mem_cons_self
      by_cases hx : isExact row = true
      · rw [List.filter_cons_of_pos hx]; simp only [List.map_cons, List.sum_cons]; linarith
      · rw [List.filter_cons_of_neg hx]; simp only [List.map_cons, List.sum_cons]
        have := mul_nonpos_of_nonneg_of_nonpos h3.1.1.1.le ((log_seen h3 hv).2 (by simpa using hx))
        linarith
  refine ⟨below, fun c => ⟨?_, conc.concaveOn.convex_ge c⟩, fun v hv C' hC w hw c hlt => ?_⟩
  · have hN := weight_pos h1 (exact_there h2)
    have h2' : TwoAges (rows.filter isExact) := by
      obtain ⟨r₁, m1, r₂, m2, x, y, hx, hy, hxy⟩ := h2
      exact ⟨r₁, List.mem_filter.2 ⟨m1, by unfold isExact; rw [hx]⟩, r₂, List.mem_filter.2 ⟨m2, by unfold isExact; rw [hy]⟩, x, y, hx, hy, hxy⟩
    obtain ⟨X, Y, c0, hX, hY, hXY, hs⟩ := exact_sums h1 he h2'
    obtain ⟨δ, hδ, c1, hg⟩ := mass_grows hX hXY hY
    set N := allRows (rows.filter isExact)
    have eC : ∀ v ∈ Both, exactLik rows v = -(N * (logB v - (v.1 * X + v.2 * Y))) - c0 := fun v hv => by
      unfold exactLik; rw [lik_split h1 hv, hs]; ring
    set M := (-c0 - c) / N with hM
    set T := (M + c1) / δ with hT
    have up : ∀ v ∈ Both, c ≤ exactLik rows v → logB v - (v.1 * X + v.2 * Y) ≤ M := fun v hv hc => by
      rw [eC v hv] at hc; rw [hM, le_div_iff₀ hN]; linarith
    have sumT : ∀ v ∈ Both, c ≤ exactLik rows v → v.1 + v.2 ≤ T := fun v hv hc => by
      rw [hT, le_div_iff₀ hδ]; linarith [up v hv hc, (hg v hv).1]
    have l2 : 0 < log 2 := log_pos one_lt_two
    set ε := exp (-(M + T * log 2)) with hε
    have low : ∀ v ∈ Both, c ≤ exactLik rows v → ε ≤ v.1 ∧ ε ≤ v.2 := fun v hv hc => by
      have a1 := up v hv hc
      have a2 := mul_le_mul_of_nonneg_right (sumT v hv hc) l2.le
      constructor
      · rw [hε, ← le_log_iff_exp_le hv.1]; linarith [(hg v hv).2.1]
      · rw [hε, ← le_log_iff_exp_le hv.2]; linarith [(hg v hv).2.2]
    have K : IsCompact (Icc ε T ×ˢ Icc ε T) := isCompact_Icc.prod isCompact_Icc
    have KB : Icc ε T ×ˢ Icc ε T ⊆ Both := fun v hv => ⟨(exp_pos _).trans_le hv.1.1, (exp_pos _).trans_le hv.2.1⟩
    have cont : ContinuousOn (exactLik rows) (Icc ε T ×ˢ Icc ε T) := by
      have : ContinuousOn (fun v => -(N * (logB v - (v.1 * X + v.2 * Y))) - c0) (Icc ε T ×ˢ Icc ε T) := ((continuousOn_const.mul ((logB_cont.mono KB).sub (by fun_prop))).neg).sub continuousOn_const
      exact this.congr fun v hv => eC v (KB hv)
    have e : {v | v ∈ Both ∧ c ≤ exactLik rows v} = (Icc ε T ×ˢ Icc ε T) ∩ exactLik rows ⁻¹' Ici c := by
      ext v; constructor
      · rintro ⟨hv, hc⟩
        have a1 := low v hv hc
        have a2 := sumT v hv hc
        have v1 := hv.1
        have v2 := hv.2
        exact ⟨⟨⟨a1.1, by linarith⟩, ⟨a1.2, by linarith⟩⟩, hc⟩
      · rintro ⟨hv, hc⟩; exact ⟨KB hv, hc⟩
    rw [e]
    exact K.of_isClosed_subset (cont.preimage_isClosed_of_isClosed K.isClosed isClosed_Ici) inter_subset_left
  · have d : HasDerivAt (fun t : ℝ => v + t • (w - v)) (w - v) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (w - v)).const_add v
    have h3 := HasFDerivAt.comp_hasDerivAt (0 : ℝ) (by simpa using hC) d
    exact (below w hw).trans_lt ((GeneralBest.le_tangent conc.concaveOn hv hw h3).trans_lt hlt)

/-! ## The triangles -/

/-- `log B` is above its tangent planes. -/
lemma lift_nonneg {v w : ℝ × ℝ} (hv : v ∈ Both) (hw : w ∈ Both) : 0 ≤ lift v w := by
  have h := GeneralBest.le_tangent (f := fun v => -logB v) logB_convex.convexOn.neg hw hv (logB_slope hw (v - w)).neg
  simp only [Prod.fst_sub, Prod.snd_sub] at h
  unfold lift; linarith

/-- On the polygon with any corners, a triangle or another. -/
lemma corners (h : ∀ row ∈ rows, InUnit row) {κ : Type*} {ν : κ → ℝ × ℝ} (hν : ∀ j, ν j ∈ Both) {w : ℝ × ℝ} (hw : w ∈ Both) {v : ℝ × ℝ} (hv : v ∈ convexHull ℝ (range ν)) :
    ∃ j, betaLogLik rows v.1 v.2 ≤ betaLogLik rows (ν j).1 (ν j).2 + allRows rows * lift (ν j) w := by
  have hn : 0 ≤ allRows rows := List.sum_nonneg fun z hz => by obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hz; exact (h d hd).1.1.1.le
  have sub : range ν ⊆ Both := range_subset_iff.2 hν
  have hvB : v ∈ Both := convexHull_min sub both_convex hv
  have conv : ConvexOn ℝ Both fun v => betaLogLik rows v.1 v.2 + allRows rows * lift v w := by
    have line : ConvexOn ℝ Both fun v : ℝ × ℝ => -(allRows rows * (logB w + ((v.1 - w.1) * (psi w.1 - psi (w.1 + w.2)) + (v.2 - w.2) * (psi w.2 - psi (w.1 + w.2))))) := by
      refine ⟨both_convex, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩
      simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
      obtain rfl : b = 1 - a := by linarith
      ring
    refine ((sum_convex h).add line).congr fun v hv => ?_
    simp only [Pi.add_apply]; rw [lik_split h hv]; unfold lift; ring
  obtain ⟨_, ⟨j, rfl⟩, hj⟩ := (conv.subset (convexHull_min sub both_convex) (convex_convexHull ℝ _)).exists_ge_of_mem_convexHull (subset_convexHull ℝ _) hv
  refine ⟨j, le_trans ?_ hj⟩
  have := mul_nonneg hn (lift_nonneg hvB hw)
  linarith

/-- **Theorem 15 (b)** of gamma_beta_gompertz.rst. On a triangle with the corners `ν₁, ν₂, ν₃`, and for any point `ν̄`, `L` is at most the highest of `L(ν_j) + n D(ν_j, ν̄)`, with `n` the weight of all rows, whatever the rows are. -/
theorem beta_triangle (h : ∀ row ∈ rows, InUnit row) {ν : Fin 3 → ℝ × ℝ} (hν : ∀ j, ν j ∈ Both) {w : ℝ × ℝ} (hw : w ∈ Both) {v : ℝ × ℝ} (hv : v ∈ convexHull ℝ (range ν)) :
    betaLogLik rows v.1 v.2 ≤ Finset.univ.sup' Finset.univ_nonempty fun j => betaLogLik rows (ν j).1 (ν j).2 + allRows rows * lift (ν j) w := by
  obtain ⟨j, hj⟩ := corners h hν hw hv
  exact hj.trans (Finset.le_sup' (fun j => betaLogLik rows (ν j).1 (ν j).2 + allRows rows * lift (ν j) w) (Finset.mem_univ j))

/-- **Theorem 15 (b)** of gamma_beta_gompertz.rst, what follows. If triangles hold every point with `L ≥ c`, where `c` is `L` at the fit, and each has a bound of at most `c + ε`, no parameters are more than `ε` above the fit; and there is a best answer. -/
theorem beta_verified (h : ∀ row ∈ rows, InUnit row) (h2 : TwoAges rows) {fit : ℝ × ℝ} (hfit : fit ∈ Both) {ε : ℝ} (hε : 0 ≤ ε) {κ : Type*} {ν : κ → Fin 3 → ℝ × ℝ} (hν : ∀ k j, ν k j ∈ Both) {w : κ → ℝ × ℝ} (hw : ∀ k, w k ∈ Both)
    (cover : ∀ v ∈ Both, betaLogLik rows fit.1 fit.2 ≤ betaLogLik rows v.1 v.2 → ∃ k, v ∈ convexHull ℝ (range (ν k)))
    (bound : ∀ k j, betaLogLik rows (ν k j).1 (ν k j).2 + allRows rows * lift (ν k j) (w k) ≤ betaLogLik rows fit.1 fit.2 + ε) :
    (∀ v ∈ Both, betaLogLik rows v.1 v.2 ≤ betaLogLik rows fit.1 fit.2 + ε) ∧ ∃ best ∈ Both, ∀ v ∈ Both, betaLogLik rows v.1 v.2 ≤ betaLogLik rows best.1 best.2 := by
  constructor
  · intro v hv
    by_cases hc : betaLogLik rows fit.1 fit.2 ≤ betaLogLik rows v.1 v.2
    · obtain ⟨k, hk⟩ := cover v hv hc
      obtain ⟨j, hj⟩ := corners h (hν k) (hw k) hk
      exact hj.trans (bound k j)
    · linarith [not_le.1 hc]
  · obtain ⟨below, reg, -⟩ := beta_region h h2
    have K := (reg (betaLogLik rows fit.1 fit.2)).1
    have cont : ContinuousOn (fun v : ℝ × ℝ => betaLogLik rows v.1 v.2) Both := by
      have : ContinuousOn (fun v => (rows.map fun row => row.n * rowMass row v).sum - allRows rows * logB v) Both := ((sum_convex h).continuousOn both_open).sub (continuousOn_const.mul logB_cont)
      exact this.congr fun v hv => lik_split h hv
    obtain ⟨m, hm, top⟩ := K.exists_isMaxOn ⟨fit, hfit, below fit hfit⟩ (cont.mono fun v hv => hv.1)
    refine ⟨m, hm.1, fun v hv => ?_⟩
    by_cases hc : betaLogLik rows fit.1 fit.2 ≤ betaLogLik rows v.1 v.2
    · exact top ⟨hv, hc.trans (below v hv)⟩
    · exact (not_le.1 hc).le.trans (top ⟨hfit, below fit hfit⟩)

end Surpyval.GammaBetaGompertzBeta

#print axioms Surpyval.GammaBetaGompertzBeta.beta_one_flat
#print axioms Surpyval.GammaBetaGompertzBeta.beta_region
#print axioms Surpyval.GammaBetaGompertzBeta.beta_triangle
#print axioms Surpyval.GammaBetaGompertzBeta.beta_verified
