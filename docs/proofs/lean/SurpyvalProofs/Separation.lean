import SurpyvalProofs.OneCurvePH

/-!
# When a Weibull regression has a best answer at a shape

Theorem 2 (b) of `docs/proofs/ph_one_curve.rst`, for rows in windows without an end: there is a best
scale with best coefficients at a shape if and only if the covariates do not *separate* the rows
(`NotSeparated`). The shape is not in that condition. So there is a best at every shape
(`best_at_every_shape`), or there is one at none and the log-likelihood has no top at all
(`no_top_if_separated`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-- What is known starts later than the window. -/
def Row.StartsInside (row : Row) : Prop :=
  match row.seen with
  | .failedAt x => row.l < x
  | .running x => row.l < x
  | .failedBy _ => False
  | .failedBetween a _ => row.l < a

/-- What is known ends sooner than the window. -/
def Row.EndsInside (row : Row) : Prop :=
  match row.seen with
  | .failedAt x => (x : WithTop ℝ) < row.r
  | .running _ => False
  | .failedBy x => (x : WithTop ℝ) < row.r
  | .failedBetween _ b => (b : WithTop ℝ) < row.r

/-- The covariates do not separate the rows: no mix of the 1 and the covariates, but the empty one, is
at most 0 for each row that starts inside its window and at least 0 for each that ends inside. -/
def NotSeparated (rows : List (PHRow p)) : Prop :=
  ∀ (c : ℝ) (kappa : Fin p → ℝ),
    (∀ r ∈ rows, (r.row.StartsInside → c + kappa ⬝ᵥ r.z ≤ 0) ∧
      (r.row.EndsInside → 0 ≤ c + kappa ⬝ᵥ r.z)) → c = 0 ∧ kappa = 0

/-- A row that starts or ends inside its window says something. -/
lemma Row.says_of_inside {row : Row} (h : row.StartsInside ∨ row.EndsInside) : row.Says := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => trivial
  | running x => exact h.resolve_right id
  | failedBy x => exact h.resolve_left id
  | failedBetween a b => exact h

lemma NotSeparated.fullRank {rows : List (PHRow p)} (h : NotSeparated rows) : FullRank rows := by
  intro c kappa h0
  exact h c kappa fun r hr => ⟨fun hs => (h0 r hr (Row.says_of_inside (Or.inl hs))).le,
    fun he => (h0 r hr (Row.says_of_inside (Or.inr he))).ge⟩

/-! ## One row, far out -/

/-- What a row adds, in the log of its rate, as one expression: `e` is 1 for a failure at a known age
and 0 for the others. -/
lemma row_form {row : Row} (h : row.Legal) (hr : row.r = ⊤) {beta : ℝ} (hb : 0 < beta) :
    ∃ (A C : ℝ) (d : WithTop ℝ) (e : ℝ), 0 ≤ A ∧ 0 < d ∧
      (∀ s, row.inLogRate beta s = row.n * (e * (s + C) - A * exp s + logMass d (exp s))) ∧
      (row.StartsInside ↔ 0 < A) ∧ (row.EndsInside ↔ e = 1 ∨ d ≠ ⊤) ∧ (e = 0 ∨ e = 1 ∧ 0 < A) := by
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hr
  subst hr
  obtain ⟨hn, hl, h⟩ := h
  have window : ∀ s : ℝ, log (between (scaleAt beta (exp s)) beta l ⊤) = -(l ^ beta * exp s) := by
    intro s
    rw [log_between_scaleAt hb (exp_pos s) hl (WithTop.coe_lt_top l)]; simp [gap, logMass]
  have range : ∀ (a : ℝ) (q : WithTop ℝ), l ≤ a → (a : WithTop ℝ) < q → ∀ s : ℝ,
      n * (log (between (scaleAt beta (exp s)) beta a q) -
        log (between (scaleAt beta (exp s)) beta l ⊤)) =
      n * (0 * (s + 0) - (a ^ beta - l ^ beta) * exp s + logMass (gap beta a q) (exp s)) := by
    intro a q hla haq s
    rw [window, log_between_scaleAt hb (exp_pos s) (hl.trans hla) haq]; ring
  have grow : ∀ a, l ≤ a → 0 ≤ a ^ beta - l ^ beta := fun a ha =>
    sub_nonneg.mpr (rpow_le_rpow hl ha hb.le)
  have iff : ∀ a, l ≤ a → (l < a ↔ 0 < a ^ beta - l ^ beta) := fun a ha => by
    rw [sub_pos, rpow_lt_rpow_iff hl (hl.trans ha) hb]
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    refine ⟨x ^ beta - l ^ beta, log (beta * x ^ beta / x), ⊤, 1, grow x h.1.le,
      WithTop.coe_lt_top 0, fun s => ?_, iff x h.1.le, ?_, Or.inr ⟨rfl, (iff x h.1.le).mp h.1⟩⟩
    · simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, logMass]
      rw [window, log_dens_scaleAt hb (exp_pos s) hx, log_exp]; ring
    · exact ⟨fun _ => Or.inl rfl, fun _ => WithTop.coe_lt_top x⟩
  | running x =>
    refine ⟨x ^ beta - l ^ beta, 0, ⊤, 0, grow x h.1, WithTop.coe_lt_top 0,
      range x ⊤ h.1 (WithTop.coe_lt_top x), iff x h.1, ?_, Or.inl rfl⟩
    simp [Row.EndsInside]
  | failedBy x =>
    have hlx : (l : WithTop ℝ) < x := WithTop.coe_lt_coe.mpr h.1
    refine ⟨l ^ beta - l ^ beta, 0, gap beta l x, 0, grow l le_rfl, gap_pos hb hl hlx,
      range l x le_rfl hlx, ?_, ?_, Or.inl rfl⟩
    · simp [Row.StartsInside]
    · exact ⟨fun _ => Or.inr WithTop.coe_ne_top, fun _ => WithTop.coe_lt_top x⟩
  | failedBetween a b =>
    have hab : (a : WithTop ℝ) < b := WithTop.coe_lt_coe.mpr h.2.1
    refine ⟨a ^ beta - l ^ beta, 0, gap beta a b, 0, grow a h.1, gap_pos hb (hl.trans h.1) hab,
      range a b h.1 hab, iff a h.1, ?_, Or.inl rfl⟩
    exact ⟨fun _ => Or.inr WithTop.coe_ne_top, fun _ => WithTop.coe_lt_top b⟩

lemma logMass_nonpos {d : WithTop ℝ} (hd : 0 < d) {r : ℝ} (hr : 0 < r) : logMass d r ≤ 0 := by
  induction d with
  | top => exact le_rfl
  | coe d =>
    have hd : 0 < d := WithTop.coe_pos.mp hd
    have h1 : exp (-(d * r)) < 1 := by rw [exp_lt_one_iff]; linarith [mul_pos hd hr]
    exact log_nonpos (by linarith) (by linarith [exp_pos (-(d * r))])

lemma logMass_mono {d : WithTop ℝ} (hd : 0 < d) {r r' : ℝ} (hr : 0 < r) (h : r ≤ r') :
    logMass d r ≤ logMass d r' := by
  induction d with
  | top => exact le_rfl
  | coe d =>
    have hd : 0 < d := WithTop.coe_pos.mp hd
    have h1 : exp (-(d * r)) < 1 := by rw [exp_lt_one_iff]; linarith [mul_pos hd hr]
    have h2 : exp (-(d * r')) ≤ exp (-(d * r)) := by
      rw [exp_le_exp]; linarith [mul_le_mul_of_nonneg_left h hd.le]
    exact log_le_log (by linarith) (by linarith)

/-- A chance to fail in a short time is small. -/
lemma logMass_le_log {d : ℝ} (hd : 0 < d) {r : ℝ} (hr : 0 < r) :
    logMass (d : ℝ) r ≤ log d + log r := by
  have h1 : exp (-(d * r)) < 1 := by rw [exp_lt_one_iff]; linarith [mul_pos hd hr]
  rw [← log_mul hd.ne' hr.ne']
  exact log_le_log (by linarith) (by linarith [add_one_le_exp (-(d * r))])

/-- `s - A exp s` has a highest value. -/
lemma line_sub_exp_le {A : ℝ} (hA : 0 < A) (s : ℝ) : s - A * exp s ≤ -log A - 1 := by
  have h := add_one_le_exp (s + log A)
  rw [exp_add, exp_log hA] at h
  linarith

/-- However great or small the rate, a row adds no more than some number. -/
lemma row_bounded {row : Row} (h : row.Legal) (hr : row.r = ⊤) {beta : ℝ} (hb : 0 < beta) :
    ∃ M, ∀ s, row.inLogRate beta s ≤ M := by
  obtain ⟨A, C, d, e, hA, hd, hf, -, -, he⟩ := row_form h hr hb
  have hn : 0 < row.n := h.1
  rcases he with rfl | ⟨rfl, hA'⟩
  · refine ⟨0, fun s => ?_⟩
    rw [hf]
    have h1 := logMass_nonpos hd (exp_pos s)
    have h2 := mul_nonneg hA (exp_pos s).le
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (by linarith)
  · refine ⟨row.n * (C + (-log A - 1)), fun s => ?_⟩
    rw [hf]
    have h1 := logMass_nonpos hd (exp_pos s)
    have h2 := line_sub_exp_le hA' s
    exact mul_le_mul_of_nonneg_left (by linarith) hn.le

/-- It goes to minus infinity with a great rate if it starts inside its window. -/
lemma row_atTop {row : Row} (h : row.Legal) (hr : row.r = ⊤) {beta : ℝ} (hb : 0 < beta)
    (hs : row.StartsInside) : Tendsto (row.inLogRate beta) atTop atBot := by
  obtain ⟨A, C, d, e, -, hd, hf, hA, -, he⟩ := row_form h hr hb
  have hA := hA.mp hs
  have hn : 0 < row.n := h.1
  -- `e s - A exp s` is below `-(A / 2) exp s` and a number
  have key : ∀ s, row.inLogRate beta s ≤
      row.n * (|C| + |(-log (A / 2) - 1)| + -(A / 2) * exp s) := by
    intro s
    rw [hf]
    have h1 := logMass_nonpos hd (exp_pos s)
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    rcases he with rfl | ⟨rfl, -⟩
    · have h2 := mul_pos (half_pos hA) (exp_pos s)
      linarith [abs_nonneg C, abs_nonneg (-log (A / 2) - 1)]
    · have h2 := line_sub_exp_le (half_pos hA) s
      linarith [le_abs_self C, le_abs_self (-log (A / 2) - 1)]
  refine tendsto_atBot_mono key ?_
  have h3 : Tendsto (fun s => -(A / 2) * exp s) atTop atBot :=
    tendsto_exp_atTop.const_mul_atTop_of_neg (by linarith)
  exact (tendsto_atBot_add_const_left _ _ h3).const_mul_atBot hn

/-- It goes to minus infinity with a small rate if it ends inside its window. -/
lemma row_atBot {row : Row} (h : row.Legal) (hr : row.r = ⊤) {beta : ℝ} (hb : 0 < beta)
    (hs : row.EndsInside) : Tendsto (row.inLogRate beta) atBot atBot := by
  obtain ⟨A, C, d, e, hA, hd, hf, -, hE, he⟩ := row_form h hr hb
  have hn : 0 < row.n := h.1
  have key : ∃ K, ∀ s, row.inLogRate beta s ≤ row.n * (K + s) := by
    rcases he with rfl | ⟨rfl, -⟩
    · have hd' : d ≠ ⊤ := (hE.mp hs).resolve_left (by norm_num)
      obtain ⟨d, rfl⟩ := WithTop.ne_top_iff_exists.mp hd'
      refine ⟨log d, fun s => ?_⟩
      rw [hf]
      have h1 := logMass_le_log (WithTop.coe_pos.mp hd) (exp_pos s)
      rw [log_exp] at h1
      have h2 := mul_nonneg hA (exp_pos s).le
      exact mul_le_mul_of_nonneg_left (by linarith) hn.le
    · refine ⟨C, fun s => ?_⟩
      rw [hf]
      have h1 := logMass_nonpos hd (exp_pos s)
      have h2 := mul_nonneg hA (exp_pos s).le
      exact mul_le_mul_of_nonneg_left (by linarith) hn.le
  obtain ⟨K, key⟩ := key
  exact tendsto_atBot_mono key ((tendsto_atBot_add_const_left _ _ tendsto_id).const_mul_atBot hn)

/-- A row does not fall on the way in a direction `v` that it allows. -/
lemma row_not_falls {row : Row} (h : row.Legal) (hr : row.r = ⊤) {beta : ℝ} (hb : 0 < beta)
    {v : ℝ} (h1 : row.StartsInside → v ≤ 0) (h2 : row.EndsInside → 0 ≤ v) (s : ℝ) :
    row.inLogRate beta s ≤ row.inLogRate beta (s + v) := by
  obtain ⟨A, C, d, e, hA, hd, hf, hS, hE, he⟩ := row_form h hr hb
  have hn : 0 < row.n := h.1
  rw [hf, hf]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  rcases lt_trichotomy v 0 with hv | rfl | hv
  · have hE' : ¬(e = 1 ∨ d ≠ ⊤) := fun hc => absurd (h2 (hE.mpr hc)) (not_le.mpr hv)
    push Not at hE'
    obtain ⟨he1, rfl⟩ := hE'
    have he0 : e = 0 := he.resolve_right fun hc => he1 hc.1
    have h3 : exp (s + v) ≤ exp s := exp_le_exp.mpr (by linarith)
    have h4 := mul_le_mul_of_nonneg_left h3 hA
    simp only [he0, logMass]; linarith
  · simp
  · have hA0 : A = 0 :=
      le_antisymm (not_lt.mp fun hc => absurd (h1 (hS.mpr hc)) (not_le.mpr hv)) hA
    have he0 : e = 0 := he.resolve_right fun hc => by linarith [hc.2]
    have h3 := logMass_mono hd (exp_pos s) (exp_le_exp.mpr (show s ≤ s + v by linarith))
    simp only [he0, hA0]; linarith

/-! ## A highest point of a concave function -/

/-- A continuous concave function on a space with finitely many dimensions has a highest point if on
every line out from 0 it is somewhere lower than at 0. -/
lemma exists_highest_of_lines {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [FiniteDimensional ℝ E] {f : E → ℝ} (hf : ConcaveOn ℝ univ f) (hc : Continuous f)
    (h : ∀ d : E, d ≠ 0 → ∃ t : ℝ, 0 < t ∧ f (t • d) < f 0) : ∃ k, Highest f univ k := by
  have : ProperSpace E := FiniteDimensional.proper ℝ E
  -- once lower, always lower
  have stay : ∀ (d : E) (t s : ℝ), 0 < t → t ≤ s → f (t • d) < f 0 → f (s • d) < f 0 := by
    intro d t s ht hts hlow
    by_contra hcon
    have hs : 0 < s := ht.trans_le hts
    have hseg : t • d ∈ segment ℝ (0:E) (s • d) := by
      rw [segment_eq_image']
      refine ⟨t / s, ⟨(div_pos ht hs).le, (div_le_one hs).mpr hts⟩, ?_⟩
      simp only [sub_zero, zero_add, smul_smul, div_mul_cancel₀ _ hs.ne']
    have h1 := hf.min_le_of_mem_segment (mem_univ _) (mem_univ _) hseg
    rw [min_eq_left (not_lt.mp hcon)] at h1
    exact absurd hlow (not_lt.mpr h1)
  -- how far, for all directions at once
  have hT : ∃ T : ℝ, 0 < T ∧ ∀ d ∈ Metric.sphere (0:E) 1, ∀ s, T ≤ s → f (s • d) < f 0 := by
    refine (isCompact_sphere (0:E) 1).induction_on
      (p := fun K => ∃ T : ℝ, 0 < T ∧ ∀ d ∈ K, ∀ s, T ≤ s → f (s • d) < f 0) ?_ ?_ ?_ ?_
    · exact ⟨1, one_pos, fun d hd => absurd hd (notMem_empty d)⟩
    · rintro K K' hKK ⟨T, hT, hK⟩
      exact ⟨T, hT, fun d hd => hK d (hKK hd)⟩
    · rintro K K' ⟨T, hT, hK⟩ ⟨T', -, hK'⟩
      refine ⟨max T T', lt_max_of_lt_left hT, fun d hd s hs => ?_⟩
      rcases hd with hd | hd
      · exact hK d hd s ((le_max_left _ _).trans hs)
      · exact hK' d hd s ((le_max_right _ _).trans hs)
    · intro d hd
      have hd0 : d ≠ 0 := by
        rintro rfl
        simp at hd
      obtain ⟨t, ht, hlow⟩ := h d hd0
      have hcd : ContinuousAt (fun d : E => f (t • d)) d := by fun_prop
      refine ⟨{d | f (t • d) < f 0}, mem_nhdsWithin_of_mem_nhds (hcd.eventually_lt_const hlow), t,
        ht, fun d' hd' s hs => stay d' t s ht hs hd'⟩
  obtain ⟨T, hT, hfar⟩ := hT
  obtain ⟨m, -, hmax⟩ := (isCompact_closedBall (0:E) T).exists_isMaxOn
    ⟨0, Metric.mem_closedBall_self hT.le⟩ hc.continuousOn
  refine ⟨m, mem_univ _, fun k _ => ?_⟩
  by_cases hk : k ∈ Metric.closedBall (0:E) T
  · exact hmax hk
  · rw [mem_closedBall_zero_iff, not_le] at hk
    have hk0 : 0 < ‖k‖ := hT.trans hk
    have h1 := hfar (‖k‖⁻¹ • k) (by
      rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hk0.ne'])
      ‖k‖ hk.le
    rw [smul_smul, mul_inv_cancel₀ hk0.ne', one_smul] at h1
    exact h1.le.trans (hmax (Metric.mem_closedBall_self hT.le))

/-! ## The sample -/

lemma linLik_continuous {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ}
    (hb : 0 < b) : Continuous (linLik rows b) := by
  rw [continuous_iff_continuousAt]
  intro k
  have h1 := (continuousOn_linLik h).continuousAt
    ((isOpen_Ioi.prod isOpen_univ).mem_nhds (⟨hb, mem_univ k⟩ : (b, k) ∈ Ioi (0:ℝ) ×ˢ univ))
  exact ContinuousAt.comp (g := fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2)
    (f := fun k => (b, k)) (x := k) h1 (by fun_prop)

/-- Each of the terms is bounded from above, and one goes to minus infinity: so does the sum. -/
lemma sum_atBot {rows : List (PHRow p)} {F : PHRow p → ℝ → ℝ}
    (hM : ∀ r ∈ rows, ∃ M, ∀ t, F r t ≤ M) (h : ∃ r ∈ rows, Tendsto (F r) atTop atBot) :
    Tendsto (fun t => (rows.map fun r => F r t).sum) atTop atBot := by
  have bounded : ∀ l : List (PHRow p), (∀ r ∈ l, ∃ M, ∀ t, F r t ≤ M) →
      ∃ M, ∀ t, (l.map fun r => F r t).sum ≤ M := by
    intro l hl
    induction l with
    | nil => exact ⟨0, fun t => by simp⟩
    | cons r l ih =>
      obtain ⟨M, hM⟩ := hl r List.mem_cons_self
      obtain ⟨M', hM'⟩ := ih fun r hr => hl r (List.mem_cons_of_mem _ hr)
      refine ⟨M + M', fun t => ?_⟩
      simp only [List.map_cons, List.sum_cons]
      exact add_le_add (hM t) (hM' t)
  induction rows with
  | nil => obtain ⟨r, hr, -⟩ := h; exact absurd hr List.not_mem_nil
  | cons r rows ih =>
    simp only [List.map_cons, List.sum_cons]
    obtain ⟨r', hr', ht⟩ := h
    rcases List.mem_cons.mp hr' with rfl | hr'
    · obtain ⟨M, hM'⟩ := bounded rows fun r hr => hM r (List.mem_cons_of_mem _ hr)
      exact tendsto_atBot_mono (fun t => add_le_add_right (hM' t) _)
        (tendsto_atBot_add_const_right _ M ht)
    · obtain ⟨M, hM'⟩ := hM r List.mem_cons_self
      exact tendsto_atBot_mono (fun t => add_le_add_left (hM' t) _)
        (tendsto_atBot_add_const_left _ M
          (ih (fun r hr => hM r (List.mem_cons_of_mem _ hr)) ⟨r', hr', ht⟩))

/-- **Theorem 2 (b).** Legal rows in windows without an end, covariates of full rank. At a shape there
is a best scale with best coefficients if and only if the covariates do not separate the rows. The
shape is not in the condition. -/
theorem best_iff_notSeparated {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hr : ∀ r ∈ rows, r.row.r = ⊤) (hf : FullRank rows) {beta : ℝ} (hb : 0 < beta) :
    beta ∈ bestPHShapes rows ↔ NotSeparated rows := by
  rw [← curveSet_linLik]
  constructor
  · rintro ⟨-, k, hk⟩ c kappa hdir
    by_contra hne
    have h1 : linLik rows beta k ≤ linLik rows beta (k + (c, kappa)) := by
      refine List.sum_le_sum fun r hrr => ?_
      have e : (k + (c, kappa)).1 + (k + (c, kappa)).2 ⬝ᵥ r.z =
          (k.1 + k.2 ⬝ᵥ r.z) + (c + kappa ⬝ᵥ r.z) := by
        simp only [Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
      rw [e]
      exact row_not_falls (h r hrr) (hr r hrr) hb (hdir r hrr).1 (hdir r hrr).2 _
    have h2 := hk.lt (strictConcave_linLik h hr hf hb) (mem_univ (k + (c, kappa))) (fun he => ?_)
    · exact absurd h1 (not_le.mpr h2)
    · have h3 : (c, kappa) = (0 : ℝ × (Fin p → ℝ)) := by simpa using he
      exact hne ⟨congrArg Prod.fst h3, congrArg Prod.snd h3⟩
  · intro hsep
    refine ⟨hb, exists_highest_of_lines (strictConcave_linLik h hr hf hb).concaveOn
      (linLik_continuous h hb) fun d hd => ?_⟩
    -- some row is against the direction
    have hex : ∃ r ∈ rows, (r.row.StartsInside ∧ 0 < d.1 + d.2 ⬝ᵥ r.z) ∨
        (r.row.EndsInside ∧ d.1 + d.2 ⬝ᵥ r.z < 0) := by
      by_contra hcon
      push Not at hcon
      obtain ⟨h1, h2⟩ := hsep d.1 d.2 fun r hrr => hcon r hrr
      exact hd (Prod.ext h1 h2)
    have hlim : Tendsto (fun t : ℝ => linLik rows beta (t • d)) atTop atBot := by
      have e : ∀ (t : ℝ) (z : Fin p → ℝ), (t • d).1 + (t • d).2 ⬝ᵥ z = (d.1 + d.2 ⬝ᵥ z) * t := by
        intro t z
        simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring
      simp only [linLik, e]
      refine sum_atBot (F := fun r t => r.row.inLogRate beta ((d.1 + d.2 ⬝ᵥ r.z) * t)) ?_ ?_
      · intro r hrr
        obtain ⟨M, hM⟩ := row_bounded (h r hrr) (hr r hrr) hb
        exact ⟨M, fun t => hM _⟩
      · obtain ⟨r, hrr, ⟨hs, hv⟩ | ⟨hs, hv⟩⟩ := hex
        · exact ⟨r, hrr, (row_atTop (h r hrr) (hr r hrr) hb hs).comp
            (tendsto_id.const_mul_atTop hv)⟩
        · exact ⟨r, hrr, (row_atBot (h r hrr) (hr r hrr) hb hs).comp
            (tendsto_id.const_mul_atTop_of_neg hv)⟩
    obtain ⟨t, ht, ht0⟩ := ((hlim.eventually_lt_atBot (linLik rows beta 0)).and
      (eventually_gt_atTop 0)).exists
    exact ⟨t, ht0, ht⟩

/-- If the covariates do not separate the rows there is a best scale with best coefficients at every
shape. (Full rank is a part of that.) -/
theorem best_at_every_shape {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hr : ∀ r ∈ rows, r.row.r = ⊤) (hsep : NotSeparated rows) : bestPHShapes rows = Ioi 0 := by
  ext beta
  exact ⟨fun hb => hb.1, fun hb => (best_iff_notSeparated h hr hsep.fullRank hb).mpr hsep⟩

/-- If they do there is a best at no shape, and the log-likelihood has no top at all: at every point
some other point as near as one likes is higher. -/
theorem no_top_if_separated {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hr : ∀ r ∈ rows, r.row.r = ⊤) (hf : FullRank rows) (hsep : ¬NotSeparated rows) :
    bestPHShapes rows = ∅ ∧ ∀ alpha beta gamma, ¬IsPHTop rows alpha beta gamma := by
  have none : ∀ beta, beta ∉ bestPHShapes rows := fun beta hbeta =>
    hsep ((best_iff_notSeparated h hr hf hbeta.1).mp hbeta)
  refine ⟨eq_empty_of_forall_notMem none, ?_⟩
  rintro alpha beta gamma ⟨ha, hb, hev⟩
  refine none beta ⟨hb, alpha, gamma, ha, (highest_iff ha hb).mp ⟨mem_univ _, fun k' hk' => ?_⟩⟩
  refine IsMaxOn.of_isLocalMaxOn_of_concaveOn (mem_univ _) ?_
    (strictConcave_linLik h hr hf hb).concaveOn hk'
  refine Filter.Eventually.filter_mono nhdsWithin_le_nhds ?_
  have hc : ContinuousAt (fun k : ℝ × (Fin p → ℝ) => (scaleAt beta (exp k.1), beta, k.2))
      (logRate alpha beta, gamma) := by
    refine ContinuousAt.prodMk ?_ (by fun_prop)
    exact ContinuousAt.rpow_const (by fun_prop) (Or.inl (exp_pos _).ne')
  have ht := hc.tendsto
  simp only [scaleAt_logRate ha hb] at ht
  filter_upwards [ht.eventually hev] with k hk
  simpa only [phLogLik_rate, phLogLik_eq rows ha hb] using hk

end Surpyval

#print axioms Surpyval.best_iff_notSeparated
#print axioms Surpyval.best_at_every_shape
#print axioms Surpyval.no_top_if_separated
