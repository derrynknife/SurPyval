import SurpyvalProofs.Rate

/-!
# Failures and running units with late entry: one peak or none, and which

Every row is a failure at a known age or a unit still running, and no window has an end; each unit may
have come under watch at an age of its own (`Row.Followed`). At least one unit failed. Then

* two tops are the same point, and a top is higher than every other Weibull
  (`one_top_followed`, `top_is_best_followed`);
* if every unit came late there is a best answer exactly if the mean log age of the failures is later than the middle of
  the time watched, on the log of the age, and no one age explains every row (`best_iff_late`);
* if some unit was watched from the start there is one exactly if no one age explains every row
  (`best_iff_from_start`).

This is Theorem 7 of `docs/proofs/truncated.rst` for the Weibull.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The data, and the two means -/

/-- A failure at a known age or a unit still running, in a window without an end. -/
def Row.Followed (row : Row) : Prop :=
  row.r = ⊤ ∧ ∃ x, row.seen = .failedAt x ∨ row.seen = .running x

/-- The age up to which a unit was watched. -/
def Row.last (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween _ b => b

/-- The weight of the row's failures at a known age. -/
def Row.failed (row : Row) : ℝ :=
  match row.seen with
  | .failedAt _ => row.n
  | _ => 0

/-- The weight of all failures at a known age. -/
def failedWeight (rows : List Row) : ℝ := (rows.map Row.failed).sum

/-- The mean log age of the failures. -/
noncomputable def meanLogAge (rows : List Row) : ℝ :=
  (rows.map fun row => row.failed * log row.last).sum / failedWeight rows

/-- The time watched, on the log of the age: a unit is watched from `log l` to `log x`. -/
noncomputable def timeWatched (rows : List Row) : ℝ :=
  (rows.map fun row => row.n * (log row.last - log row.l)).sum

/-- The middle of the time watched, on the log of the age: the mean of `v` over all the time watched. (The
integral of `v` from `log l` to `log x` is half the difference of the squares.) -/
noncomputable def middleWatched (rows : List Row) : ℝ :=
  (rows.map fun row => row.n * ((log row.last ^ 2 - log row.l ^ 2) / 2)).sum / timeWatched rows

/-- Every unit that was watched at all came later than the age `0`. -/
def AllLate (rows : List Row) : Prop := ∀ row ∈ rows, row.Says → 0 < row.l

/-- Some unit was watched from the age `0` on. -/
def SomeFromStart (rows : List Row) : Prop := ∃ row ∈ rows, row.Says ∧ row.l = 0

/-! ## A top is the best where the log-likelihood is strictly concave in other parameters -/

lemma top_is_best_of_chart {rows : List Row} {A : ℝ × ℝ → ℝ} {C : ℝ → ℝ → ℝ}
    (hc : StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1} (fun p => logLik rows (A p) p.1))
    (hA : ∀ p : ℝ × ℝ, 0 < p.1 → ContinuousAt A p)
    (hC : ∀ a b, 0 < a → 0 < b → A (b, C a b) = a) {alpha beta : ℝ} (ht : IsTop rows alpha beta) :
    ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → logLik rows a b < logLik rows alpha beta := by
  obtain ⟨ha, hb, ht⟩ := ht
  set f := fun p : ℝ × ℝ => logLik rows (A p) p.1 with hf
  have hv : ∀ a b, 0 < a → 0 < b → f (b, C a b) = logLik rows a b := by
    intro a b ha hb; simp only [hf]; rw [hC a b ha hb]
  have hloc : IsLocalMaxOn f {p : ℝ × ℝ | 0 < p.1} (beta, C alpha beta) := by
    have hcont : ContinuousAt (fun p : ℝ × ℝ => (A p, p.1)) (beta, C alpha beta) :=
      (hA _ hb).prodMk continuousAt_fst
    have e0 : (fun p : ℝ × ℝ => (A p, p.1)) (beta, C alpha beta) = (alpha, beta) :=
      Prod.ext (hC alpha beta ha hb) rfl
    have := hcont.eventually (by rw [e0]; exact ht)
    refine Filter.Eventually.filter_mono nhdsWithin_le_nhds ?_
    filter_upwards [this] with p hp
    rw [hv alpha beta ha hb]; exact hp
  have hm : IsMaxOn f {p : ℝ × ℝ | 0 < p.1} (beta, C alpha beta) :=
    IsMaxOn.of_isLocalMaxOn_of_concaveOn hb hloc hc.concaveOn
  intro a b ha' hb' hne
  have hle : f (b, C a b) ≤ f (beta, C alpha beta) := hm (show (0:ℝ) < b from hb')
  rw [hv a b ha' hb', hv alpha beta ha hb] at hle
  refine lt_of_le_of_ne hle fun heq => hne ?_
  have hm' : IsMaxOn f {p : ℝ × ℝ | 0 < p.1} (b, C a b) := by
    intro q hq
    show f q ≤ _
    rw [hv a b ha' hb', heq, ← hv alpha beta ha hb]; exact hm hq
  have e := hc.eq_of_isMaxOn hm' hm (show (0:ℝ) < b from hb') (show (0:ℝ) < beta from hb)
  have e1 : b = beta := congrArg Prod.fst e
  have e2 : a = alpha := by rw [← hC a b ha' hb', e, hC alpha beta ha hb]
  exact Prod.ext e2 e1

lemma IsBest.isTop {rows : List Row} {a b : ℝ} (h : IsBest rows a b) : IsTop rows a b := by
  refine ⟨h.1, h.2.1, ?_⟩
  have h1 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), 0 < p.1 := continuousAt_fst.eventually (lt_mem_nhds h.1)
  have h2 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), 0 < p.2 := continuousAt_snd.eventually (lt_mem_nhds h.2.1)
  filter_upwards [h1, h2] with p h1 h2 using h.2.2 _ _ h1 h2

/-! ## The rows, in `beta` and `g`, the log of `beta * alpha ^ (-beta)` -/

/-- the scale with the shape `beta` and `g = log (beta * alpha ^ (-beta))` -/
noncomputable def scaleOf (p : ℝ × ℝ) : ℝ := scaleAt p.1 (exp p.2 / p.1)

lemma scaleOf_pos {p : ℝ × ℝ} (hp : 0 < p.1) : 0 < scaleOf p := scaleAt_pos (by positivity)

lemma scaleOf_chart (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    scaleOf (b, log (b * a ^ (-b))) = a := by
  have h : 0 < a ^ (-b) := rpow_pos_of_pos ha _
  simp only [scaleOf]
  rw [exp_log (by positivity), mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb]

lemma scaleOf_continuous (p : ℝ × ℝ) (hp : 0 < p.1) : ContinuousAt scaleOf p := by
  unfold scaleOf scaleAt
  apply ContinuousAt.rpow
  · exact continuousAt_snd.rexp.div continuousAt_fst hp.ne'
  · exact continuousAt_const.div continuousAt_fst hp.ne'
  · exact Or.inl (by positivity)

/-- the cumulative hazard of a unit while it was watched, for `beta * alpha ^ (-beta) = 1` -/
noncomputable def Row.watch (row : Row) (beta : ℝ) : ℝ := (row.last ^ beta - row.l ^ beta) / beta

lemma Row.ages {row : Row} (h : row.Legal) (hf : row.Followed) :
    0 < row.n ∧ 0 ≤ row.l ∧ row.l ≤ row.last ∧ (row.Says ↔ row.l < row.last) ∧ 0 ≤ row.failed ∧
      (0 < row.failed → row.Says) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, x, hx⟩ := hf
  obtain ⟨hn, hl, h⟩ := h
  rcases hx with rfl | rfl
  · exact ⟨hn, hl, h.1.le, ⟨fun _ => h.1, fun _ => trivial⟩, hn.le, fun _ => trivial⟩
  · exact ⟨hn, hl, h.1, Iff.rfl, le_rfl, fun h => absurd h (lt_irrefl _)⟩

lemma row_followed {row : Row} (h : row.Legal) (hf : row.Followed) {p : ℝ × ℝ} (hp : 0 < p.1) :
    row.logLik (scaleOf p) p.1 = row.failed * (p.2 + p.1 * log row.last - log row.last) -
      row.n * (exp p.2 * row.watch p.1) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, x, hx⟩ := hf
  obtain ⟨hn, hl, h⟩ := h
  obtain ⟨b, g⟩ := p
  have hb : 0 < b := hp
  have hlam : 0 < exp g / b := by positivity
  rcases hx with rfl | rfl
  · have hx : 0 < x := lt_of_le_of_lt hl h.1
    simp only [Row.logLik, Row.seenChance, Row.windowChance, Row.failed, Row.watch, Row.last, scaleOf]
    rw [log_dens_scaleAt hb hlam hx, log_between_scaleAt hb hlam hl (WithTop.coe_lt_top l),
      log_div (exp_ne_zero _) hb.ne', log_exp, log_div (by positivity) hx.ne',
      log_mul hb.ne' (by positivity), log_rpow hx]
    simp only [gap, logMass]
    field_simp; ring
  · have hx : 0 ≤ x := hl.trans h.1
    simp only [Row.logLik, Row.seenChance, Row.windowChance, Row.failed, Row.watch, Row.last, scaleOf]
    rw [log_between_scaleAt hb hlam hx (WithTop.coe_lt_top x),
      log_between_scaleAt hb hlam hl (WithTop.coe_lt_top l)]
    simp only [gap, logMass]
    field_simp; ring

/-- the length of the time watched on the log of the age, `⊤` from the age `0` -/
noncomputable def Row.span (row : Row) : WithTop ℝ :=
  if row.l = 0 then ⊤ else ((log row.last - log row.l : ℝ) : WithTop ℝ)

lemma Row.span_pos {row : Row} (hl : 0 ≤ row.l) (h : row.l < row.last) : 0 < row.span := by
  unfold Row.span
  split_ifs with h0
  · exact WithTop.coe_lt_top 0
  · exact WithTop.coe_pos.mpr (sub_pos.mpr (log_lt_log (lt_of_le_of_ne hl (Ne.symm h0)) h))

/-- minus the log of `Row.watch` -/
noncomputable def Row.watchLog (row : Row) (beta : ℝ) : ℝ :=
  (log beta + 0) + (-log row.last * beta - logMass row.span beta)

lemma watch_eq_exp {row : Row} (hl : 0 ≤ row.l) (h : row.l < row.last) {beta : ℝ} (hb : 0 < beta) :
    row.watch beta = exp (-row.watchLog beta) := by
  have hx : 0 < row.last := lt_of_le_of_lt hl h
  have e : -row.watchLog beta = log row.last * beta + logMass row.span beta - log beta := by
    unfold Row.watchLog; ring
  rw [e, exp_sub, exp_add, exp_log hb, ← rpow_def_of_pos hx]
  unfold Row.watch Row.span
  split_ifs with h0
  · simp [logMass, h0, zero_rpow hb.ne']
  · have hl' : 0 < row.l := lt_of_le_of_ne hl (Ne.symm h0)
    have hd : 0 < (log row.last - log row.l) * beta :=
      mul_pos (sub_pos.mpr (log_lt_log hl' h)) hb
    have : exp (-((log row.last - log row.l) * beta)) < 1 := by rw [exp_lt_one_iff]; linarith
    simp only [logMass]
    rw [exp_log (by linarith), mul_sub, mul_one, rpow_def_of_pos hx, ← exp_add,
      rpow_def_of_pos hl']
    congr 3; ring

lemma watchLog_falls {row : Row} (hl : 0 ≤ row.l) (h : row.l < row.last) :
    Falls True row.watchLog := falls_exact _ _ (Row.span_pos hl h)

lemma watch_nonneg {row : Row} (hl : 0 ≤ row.l) (h : row.l ≤ row.last) {beta : ℝ} (hb : 0 < beta) :
    0 ≤ row.watch beta :=
  div_nonneg (sub_nonneg.mpr (rpow_le_rpow hl h hb.le)) hb.le

lemma watch_pos {row : Row} (hl : 0 ≤ row.l) (h : row.l < row.last) {beta : ℝ} (hb : 0 < beta) :
    0 < row.watch beta := by rw [watch_eq_exp hl h hb]; exact exp_pos _

/-- Measured in an age `t` that is not before the end, the watch falls as the shape grows. -/
lemma watch_gather {row : Row} (hl : 0 ≤ row.l) (hlt : row.l < row.last) {t : ℝ} (hxt : row.last ≤ t)
    {b b' : ℝ} (hb : 0 < b) (hbb : b < b') :
    row.watch b' * exp (-(b' * log t)) < row.watch b * exp (-(b * log t)) := by
  have hb' : 0 < b' := hb.trans hbb
  have hx : 0 < row.last := lt_of_le_of_lt hl hlt
  have hxt : log row.last ≤ log t := log_le_log hx hxt
  have hd' := Row.span_pos hl hlt
  have key : StrictMonoOn (fun r => row.watchLog r + r * log t) (Ioi 0) := by
    have der : ∀ r : ℝ, 0 < r → HasDerivAt (fun r => row.watchLog r + r * log t)
        (r⁻¹ + (-log row.last - massSlope row.span r) + log t) r := by
      intro r hr
      have h0 : HasDerivAt (fun r : ℝ => -log row.last * r) (-log row.last) r := by
        simpa using (hasDerivAt_id r).const_mul (-log row.last)
      have h1 : HasDerivAt (fun r : ℝ => r * log t) (log t) r := by
        simpa using (hasDerivAt_id r).mul_const (log t)
      exact (((hasDerivAt_log hr.ne').add_const 0).add
        (h0.sub (hasDeriv_mass hd' hr).1)).add h1
    apply strictMonoOn_of_deriv_pos (convex_Ioi 0)
    · exact fun r hr => (der r hr).continuousAt.continuousWithinAt
    · intro r hr
      rw [interior_Ioi] at hr
      have hr : 0 < r := hr
      rw [(der r hr).deriv]
      have : massSlope row.span r < r⁻¹ := by
        revert hd'
        generalize row.span = d
        intro hd'
        induction d with
        | top => show (0:ℝ) < r⁻¹; positivity
        | coe d =>
          have hd0 : 0 < d := WithTop.coe_pos.mp hd'
          have h2 := add_one_lt_exp (mul_pos hd0 hr).ne'
          show d / (exp (d * r) - 1) < r⁻¹
          rw [inv_eq_one_div, div_lt_div_iff₀ (by nlinarith [mul_pos hd0 hr]) hr]
          linarith
      linarith
  have k := key hb hb' hbb
  simp only at k
  rw [watch_eq_exp hl hlt hb, watch_eq_exp hl hlt hb', ← exp_add, ← exp_add]
  refine exp_lt_exp.mpr ?_
  linarith

lemma row_followed_mean {row : Row} (h : row.Legal) (hf : row.Followed) {s0 g0 s1 g1 a b : ℝ}
    (h0 : 0 < s0) (h1 : 0 < s1) (hne : (s0, g0) ≠ (s1, g1)) (ha : 0 < a) (hb : 0 < b)
    (hab : a + b = 1) :
    a * row.logLik (scaleOf (s0, g0)) s0 + b * row.logLik (scaleOf (s1, g1)) s1 ≤
        row.logLik (scaleOf (a * s0 + b * s1, a * g0 + b * g1)) (a * s0 + b * s1) ∧
      (row.Says → a * row.logLik (scaleOf (s0, g0)) s0 + b * row.logLik (scaleOf (s1, g1)) s1 <
        row.logLik (scaleOf (a * s0 + b * s1, a * g0 + b * g1)) (a * s0 + b * s1)) := by
  obtain ⟨hn, hl, hlx, hs, -, -⟩ := Row.ages h hf
  have hm : 0 < a * s0 + b * s1 := by positivity
  rw [row_followed h hf (p := (s0, g0)) h0, row_followed h hf (p := (s1, g1)) h1,
    row_followed h hf (p := (a * s0 + b * s1, a * g0 + b * g1)) hm]
  simp only
  have line : a * (row.failed * (g0 + s0 * log row.last - log row.last)) +
      b * (row.failed * (g1 + s1 * log row.last - log row.last)) =
      row.failed * (a * g0 + b * g1 + (a * s0 + b * s1) * log row.last - log row.last) := by
    have : b = 1 - a := by linarith
    subst this; ring
  have strict : row.l < row.last → exp (a * g0 + b * g1) * row.watch (a * s0 + b * s1) <
      a * (exp g0 * row.watch s0) + b * (exp g1 * row.watch s1) := by
    intro hlt
    rw [watch_eq_exp hl hlt h0, watch_eq_exp hl hlt h1, watch_eq_exp hl hlt hm, ← exp_add, ← exp_add,
      ← exp_add]
    have hc := (watchLog_falls hl hlt).strict trivial
    by_cases hss : s0 = s1
    · have hg : g0 ≠ g1 := fun hg => hne (Prod.ext hss hg)
      subst hss
      have e : a * s0 + b * s0 = s0 := by rw [← add_mul, hab, one_mul]
      have := strictConvexOn_exp.2 (mem_univ (g0 + -row.watchLog s0))
        (mem_univ (g1 + -row.watchLog s0)) (fun h => hg (add_right_cancel h)) ha hb hab
      simp only [smul_eq_mul] at this
      rw [e]
      convert this using 2
      have : b = 1 - a := by linarith
      subst this; ring
    · have k := hc.2 h0 h1 hss ha hb hab
      simp only [smul_eq_mul] at k
      have k2 := convexOn_exp.2 (mem_univ (g0 + -row.watchLog s0))
        (mem_univ (g1 + -row.watchLog s1)) ha.le hb.le hab
      simp only [smul_eq_mul] at k2
      refine lt_of_lt_of_le (exp_lt_exp.mpr ?_) k2
      linarith
  have weak : exp (a * g0 + b * g1) * row.watch (a * s0 + b * s1) ≤
      a * (exp g0 * row.watch s0) + b * (exp g1 * row.watch s1) := by
    rcases hlx.eq_or_lt with h' | h'
    · simp [Row.watch, h']
    · exact (strict h').le
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left weak hn.le]
  · intro hS
    nlinarith [mul_lt_mul_of_pos_left (strict (hs.mp hS)) hn]

lemma one_says {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)
    (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) : ∃ row ∈ rows, 0 < row.failed ∧ row.Says := by
  obtain ⟨row, hrow, x, hx⟩ := hd
  have hn : 0 < row.failed := by simp only [Row.failed, hx]; exact (h row hrow).1
  exact ⟨row, hrow, hn, (Row.ages (h row hrow) (hf row hrow)).2.2.2.2.2 hn⟩

/-- **Strictly concave in both parameters at once**, in `beta` and the log of `beta * alpha ^ (-beta)`. -/
theorem strict_followed {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) :
    StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1} (fun p => logLik rows (scaleOf p) p.1) := by
  refine ⟨?_, ?_⟩
  · exact (convex_Ioi (0:ℝ)).is_linear_preimage (IsLinearMap.mk (fun _ _ => rfl) fun _ _ => rfl)
  · rintro ⟨s0, g0⟩ h0 ⟨s1, g1⟩ h1 hne a b ha hb hab
    obtain ⟨row, hrow, -, hs⟩ := one_says h hf hd
    have e : (rows.map fun row => a * row.logLik (scaleOf (s0, g0)) s0 +
        b * row.logLik (scaleOf (s1, g1)) s1).sum =
        a * logLik rows (scaleOf (s0, g0)) s0 + b * logLik rows (scaleOf (s1, g1)) s1 := by
      rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left]; rfl
    show a * logLik rows (scaleOf (s0, g0)) s0 + b * logLik rows (scaleOf (s1, g1)) s1 < _
    rw [← e]
    exact List.sum_lt_sum _ _
      (fun row hrow => (row_followed_mean (h row hrow) (hf row hrow) h0 h1 hne ha hb hab).1)
      ⟨row, hrow, (row_followed_mean (h row hrow) (hf row hrow) h0 h1 hne ha hb hab).2 hs⟩

/-- **A top is the best answer, and strictly better than every other Weibull.** -/
theorem top_is_best_followed {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
    {alpha beta : ℝ} (ht : IsTop rows alpha beta) :
    ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → logLik rows a b < logLik rows alpha beta :=
  top_is_best_of_chart (strict_followed h hf hd) scaleOf_continuous scaleOf_chart ht

/-- **One peak at most.** Two tops are the same point. -/
theorem one_top_followed {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
    {a b a' b' : ℝ} (ht : IsTop rows a b) (ht' : IsTop rows a' b') : a = a' ∧ b = b' := by
  by_contra hne
  have hne : (a, b) ≠ (a', b') := fun e => hne (Prod.mk.inj e)
  exact lt_asymm (top_is_best_followed h hf hd ht' a b ht.1 ht.2.1 hne)
    (top_is_best_followed h hf hd ht a' b' ht'.1 ht'.2.1 hne.symm)

/-! ## The best scale at each shape is taken out -/

/-- the cumulative hazard of all units while they were watched, for `beta * alpha ^ (-beta) = 1` -/
noncomputable def total (rows : List Row) (beta : ℝ) : ℝ :=
  (rows.map fun row => row.n * row.watch beta).sum

/-- the same with the age measured in the mean log age `m` of the failures; the best shape makes this the
lowest -/
noncomputable def scaled (rows : List Row) (m beta : ℝ) : ℝ := total rows beta * exp (-(beta * m))

lemma failedWeight_pos {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) :
    0 < failedWeight rows := by
  obtain ⟨row, hrow, hn, -⟩ := one_says h hf hd
  have := List.sum_lt_sum (l := rows) (fun _ => (0:ℝ)) Row.failed
    (fun row hrow => (Row.ages (h row hrow) (hf row hrow)).2.2.2.2.1) ⟨row, hrow, hn⟩
  simpa [failedWeight] using this

lemma total_pos {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) {beta : ℝ}
    (hb : 0 < beta) : 0 < total rows beta := by
  obtain ⟨row, hrow, -, hs⟩ := one_says h hf hd
  have := List.sum_lt_sum (l := rows) (fun _ => (0:ℝ)) (fun row => row.n * row.watch beta)
    (fun row hrow => by
      obtain ⟨hn, hl, hlx, -⟩ := Row.ages (h row hrow) (hf row hrow)
      exact mul_nonneg hn.le (watch_nonneg hl hlx hb)) ⟨row, hrow, by
      obtain ⟨hn, hl, hlx, hs', -⟩ := Row.ages (h row hrow) (hf row hrow)
      exact mul_pos hn (watch_pos hl (hs'.mp hs) hb)⟩
  simpa [total] using this

lemma sum_followed {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, row.Followed) (hD : failedWeight rows ≠ 0) {beta : ℝ} (g : ℝ) (hb : 0 < beta) :
    logLik rows (scaleOf (beta, g)) beta =
      failedWeight rows * (g + beta * meanLogAge rows - meanLogAge rows) -
        exp g * total rows beta := by
  have e : failedWeight rows * meanLogAge rows =
      (rows.map fun row => row.failed * log row.last).sum := by
    unfold meanLogAge; field_simp
  have e2 : failedWeight rows * (g + beta * meanLogAge rows - meanLogAge rows) =
      failedWeight rows * g + (beta - 1) * (failedWeight rows * meanLogAge rows) := by ring
  rw [e2, e]
  clear e e2 hD
  unfold logLik failedWeight total
  induction rows with
  | nil => simp
  | cons row rows ih =>
    have ih := ih (fun r hr => h r (List.mem_cons_of_mem _ hr))
      (fun r hr => hf r (List.mem_cons_of_mem _ hr))
    have h1 := row_followed (h row List.mem_cons_self) (hf row List.mem_cons_self)
      (p := (beta, g)) hb
    simp only [List.map_cons, List.sum_cons]
    simp only at h1
    rw [ih, h1]; ring

/-- the highest value at the shape `beta` -/
noncomputable def ridge (rows : List Row) (beta : ℝ) : ℝ :=
  failedWeight rows * (log (failedWeight rows) - log (scaled rows (meanLogAge rows) beta) -
    meanLogAge rows - 1)

section
variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)
  (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
include h hf hd

lemma log_scaled {beta : ℝ} (hb : 0 < beta) (m : ℝ) :
    log (scaled rows m beta) = log (total rows beta) - beta * m := by
  unfold scaled
  rw [log_mul (total_pos h hf hd hb).ne' (exp_ne_zero _), log_exp]; ring

lemma le_ridge {beta : ℝ} (hb : 0 < beta) (g : ℝ) :
    logLik rows (scaleOf (beta, g)) beta ≤ ridge rows beta := by
  have hD := failedWeight_pos h hf hd
  have hT := total_pos h hf hd hb
  rw [sum_followed h hf hD.ne' g hb, ridge, log_scaled h hf hd hb]
  have k := log_le_sub_one_of_pos (x := exp g * total rows beta / failedWeight rows) (by positivity)
  rw [log_div (by positivity) hD.ne', log_mul (exp_ne_zero _) hT.ne', log_exp] at k
  have k2 := mul_le_mul_of_nonneg_left k hD.le
  have k3 : failedWeight rows * (exp g * total rows beta / failedWeight rows - 1) =
      exp g * total rows beta - failedWeight rows := by field_simp
  rw [k3] at k2
  linarith

lemma eq_ridge {beta : ℝ} (hb : 0 < beta) :
    logLik rows (scaleOf (beta, log (failedWeight rows / total rows beta))) beta =
      ridge rows beta := by
  have hD := failedWeight_pos h hf hd
  have hT := total_pos h hf hd hb
  rw [sum_followed h hf hD.ne' _ hb, ridge, log_scaled h hf hd hb, exp_log (by positivity),
    log_div hD.ne' hT.ne', div_mul_cancel₀ _ hT.ne']
  ring

lemma scaled_pos {beta : ℝ} (hb : 0 < beta) (m : ℝ) : 0 < scaled rows m beta :=
  mul_pos (total_pos h hf hd hb) (exp_pos _)

lemma ridge_le_iff {b b' : ℝ} (hb : 0 < b) (hb' : 0 < b') :
    ridge rows b' ≤ ridge rows b ↔
      scaled rows (meanLogAge rows) b ≤ scaled rows (meanLogAge rows) b' := by
  have hD := failedWeight_pos h hf hd
  rw [← log_le_log_iff (scaled_pos h hf hd hb _) (scaled_pos h hf hd hb' _)]
  unfold ridge
  rw [mul_le_mul_iff_right₀ hD]
  constructor <;> intro k <;> linarith

/-- There is a best answer exactly if `scaled` has a lowest value over the shapes. -/
lemma best_iff_lowest : (∃ a b, IsBest rows a b) ↔ ∃ b, 0 < b ∧ ∀ b', 0 < b' →
    scaled rows (meanLogAge rows) b ≤ scaled rows (meanLogAge rows) b' := by
  constructor
  · rintro ⟨a, b, ha, hb, hbest⟩
    refine ⟨b, hb, fun b' hb' => (ridge_le_iff h hf hd hb hb').mp ?_⟩
    rw [← eq_ridge h hf hd hb']
    refine (hbest _ _ (scaleOf_pos (p := (b', _)) hb') hb').trans ?_
    have := le_ridge h hf hd hb (log (b * a ^ (-b)))
    rwa [scaleOf_chart a b ha hb] at this
  · rintro ⟨b, hb, hlow⟩
    refine ⟨_, b, scaleOf_pos (p := (b, log (failedWeight rows / total rows b))) hb, hb,
      fun a' b' ha' hb' => ?_⟩
    rw [eq_ridge h hf hd hb, ← scaleOf_chart a' b' ha' hb']
    exact (le_ridge h hf hd hb' _).trans ((ridge_le_iff h hf hd hb hb').mpr (hlow b' hb'))

/-! ## If one age explains every row -/

lemma none_if_explained (he : OneAgeExplains rows) : ¬∃ a b, IsBest rows a b := by
  obtain ⟨t, ht, he⟩ := he
  have hD := failedWeight_pos h hf hd
  -- every failure is at `t`, and no unit is watched for longer
  have at_t : ∀ row ∈ rows, row.failed * log row.last = row.failed * log t := by
    intro row hrow
    have h1 := he row hrow
    obtain ⟨hr, x, hx | hx⟩ := hf row hrow
    · simp only [Row.ExplainedBy, hx, hr] at h1
      have : x = t := le_antisymm h1.1 (h1.2 (WithTop.coe_lt_top x))
      simp [Row.last, hx, this]
    · simp [Row.failed, hx]
  have to_t : ∀ row ∈ rows, row.Says → row.last ≤ t := by
    intro row hrow hs
    have h1 := he row hrow
    obtain ⟨hr, x, hx | hx⟩ := hf row hrow
    · simp only [Row.ExplainedBy, hx] at h1; simpa [Row.last, hx] using h1.1
    · simp only [Row.ExplainedBy, hx] at h1
      simp only [Row.Says, hx] at hs
      simpa [Row.last, hx] using h1 hs
  have hm : meanLogAge rows = log t := by
    unfold meanLogAge
    rw [List.map_congr_left at_t, List.sum_map_mul_right]
    exact mul_div_cancel_left₀ _ hD.ne'
  -- so `scaled` falls for ever
  have falls : StrictAntiOn (scaled rows (log t)) (Ioi 0) := by
    intro b hb b' hb' hbb
    have hb : 0 < b := hb
    have hb' : 0 < b' := hb'
    have row_falls : ∀ row ∈ rows, row.Says →
        row.n * row.watch b' * exp (-(b' * log t)) < row.n * row.watch b * exp (-(b * log t)) := by
      intro row hrow hs
      obtain ⟨hn, hl, hlx, hs', -⟩ := Row.ages (h row hrow) (hf row hrow)
      have hlt := hs'.mp hs
      rw [mul_assoc, mul_assoc]
      exact mul_lt_mul_of_pos_left (watch_gather hl hlt (to_t row hrow hs) hb hbb) hn
    unfold scaled total
    rw [← List.sum_map_mul_right, ← List.sum_map_mul_right]
    obtain ⟨row, hrow, -, hs⟩ := one_says h hf hd
    refine List.sum_lt_sum _ _ ?_ ⟨row, hrow, row_falls row hrow hs⟩
    intro row hrow
    by_cases hs : row.Says
    · exact (row_falls row hrow hs).le
    · obtain ⟨hn, hl, hlx, hs', -⟩ := Row.ages (h row hrow) (hf row hrow)
      have e : row.l = row.last := le_antisymm hlx (not_lt.mp fun h' => hs (hs'.mpr h'))
      simp [Row.watch, e]
  rw [best_iff_lowest h hf hd]
  rintro ⟨b, hb, hlow⟩
  rw [hm] at hlow
  have := falls (show (0:ℝ) < b from hb) (show (0:ℝ) < b + 1 by linarith) (lt_add_one b)
  exact absurd (hlow (b + 1) (by linarith)) (not_le.mpr this)

/-! ## If none does -/

omit hd in
/-- One unit's share is no more than the total. -/
lemma one_le_total {row : Row} (hrow : row ∈ rows) {b : ℝ} (hb : 0 < b) :
    row.n * row.watch b ≤ total rows b := by
  unfold total
  refine List.single_le_sum ?_ _ (List.mem_map_of_mem hrow)
  intro y hy
  obtain ⟨row', hrow', rfl⟩ := List.mem_map.mp hy
  obtain ⟨hn, hl, hlx, -⟩ := Row.ages (h row' hrow') (hf row' hrow')
  exact mul_nonneg hn.le (watch_nonneg hl hlx hb)

/-- Some unit was watched to a log age later than the mean of the failures. -/
lemma watched_later (hn : ¬OneAgeExplains rows) :
    ∃ row ∈ rows, row.Says ∧ meanLogAge rows < log row.last := by
  have hD := failedWeight_pos h hf hd
  obtain ⟨row0, hrow0, -, hs0⟩ := one_says h hf hd
  obtain ⟨top, ⟨htop, hstop⟩, hmax⟩ := Set.exists_max_image {row | row ∈ rows ∧ row.Says} Row.last
    ((List.finite_toSet rows).subset fun _ h => h.1) ⟨row0, hrow0, hs0⟩
  obtain ⟨-, hl, -, hs', -⟩ := Row.ages (h top htop) (hf top htop)
  have ht : 0 < top.last := lt_of_le_of_lt hl (hs'.mp hstop)
  refine ⟨top, htop, hstop, ?_⟩
  have : ∃ row ∈ rows, ¬row.ExplainedBy top.last := by
    by_contra hc
    push Not at hc
    exact hn ⟨top.last, ht, hc⟩
  obtain ⟨row, hrow, hr⟩ := this
  have early : 0 < row.failed ∧ 0 < row.last ∧ row.last < top.last := by
    have hl' := h row hrow
    obtain ⟨hr', x, hx | hx⟩ := hf row hrow
    · have hs : row.Says := by simp [Row.Says, hx]
      have h1 := hmax row ⟨hrow, hs⟩
      have hl2 : row.l < x := by have := hl'.2.2; simp only [hx] at this; exact this.1
      simp only [Row.ExplainedBy, hx, hr', not_and] at hr
      simp only [Row.last, hx] at h1 ⊢
      refine ⟨by simp only [Row.failed, hx]; exact hl'.1, lt_of_le_of_lt hl'.2.1 hl2, ?_⟩
      by_contra hc
      exact hr h1 fun _ => not_lt.mp hc
    · simp only [Row.ExplainedBy, hx] at hr
      push Not at hr
      have hs : row.Says := by simp only [Row.Says, hx]; exact hr.1
      have h1 := hmax row ⟨hrow, hs⟩
      simp only [Row.last, hx] at h1
      exact absurd h1 (not_le.mpr hr.2)
  have k : (rows.map fun row => row.failed * log row.last).sum <
      (rows.map fun row => row.failed * log top.last).sum := by
    refine List.sum_lt_sum _ _ ?_
      ⟨row, hrow, mul_lt_mul_of_pos_left (log_lt_log early.2.1 early.2.2) early.1⟩
    intro row hrow
    obtain ⟨-, hl, -, hs', hf0, hfs⟩ := Row.ages (h row hrow) (hf row hrow)
    rcases hf0.eq_or_lt with h0 | h0
    · rw [← h0]; simp
    · exact mul_le_mul_of_nonneg_left (log_le_log (lt_of_le_of_lt hl (hs'.mp (hfs h0)))
        (hmax row ⟨hrow, hfs h0⟩)) hf0
  rw [List.sum_map_mul_right] at k
  unfold meanLogAge
  rw [div_lt_iff₀ hD, mul_comm]
  exact k

/-- Far out `scaled` is as large as one likes. -/
lemma large_far_out (hn : ¬OneAgeExplains rows) (K : ℝ) :
    ∃ q, 0 < q ∧ ∀ b, q < b → K < scaled rows (meanLogAge rows) b := by
  obtain ⟨row, hrow, hs, hlt⟩ := watched_later h hf hd hn
  obtain ⟨hw, hl, -, hs', -⟩ := Row.ages (h row hrow) (hf row hrow)
  have hlx := hs'.mp hs
  have hx : 0 < row.last := lt_of_le_of_lt hl hlx
  set m := meanLogAge rows
  set d := log row.last - m with hd'
  have hd0 : 0 < d := sub_pos.mpr hlt
  set c := 1 - row.l / row.last with hc
  have hc0 : 0 < c := by rw [hc, sub_pos, div_lt_one hx]; exact hlx
  set k := row.n * c * (d ^ 2 / 2) with hk
  have hk0 : 0 < k := by positivity
  refine ⟨max 1 (|K| / k), lt_of_lt_of_le one_pos (le_max_left _ _), fun b hb => ?_⟩
  have hb1 : 1 < b := lt_of_le_of_lt (le_max_left _ _) hb
  have hb0 : 0 < b := by linarith
  have hbK : |K| < k * b := by
    have := lt_of_le_of_lt (le_max_right _ _) hb
    rw [div_lt_iff₀ hk0] at this; linarith
  have e1 : row.last ^ b - row.l ^ b = row.last ^ b * (1 - (row.l / row.last) ^ b) := by
    rw [div_rpow hl hx.le]
    have := (rpow_pos_of_pos hx b).ne'
    field_simp
  have e2 : (row.l / row.last) ^ b ≤ row.l / row.last := by
    have := rpow_le_rpow_of_exponent_ge' (div_nonneg hl hx.le) ((div_le_one hx).mpr hlx.le)
      zero_le_one hb1.le
    rwa [rpow_one] at this
  have e3 : (d * b) ^ 2 / 2 ≤ exp (d * b) := by
    have := quadratic_le_exp_of_nonneg (x := d * b) (by positivity)
    nlinarith [mul_pos hd0 hb0]
  have e4 : row.last ^ b * exp (-(b * m)) = exp (d * b) := by
    rw [rpow_def_of_pos hx, ← exp_add]; congr 1; rw [hd']; ring
  calc K ≤ |K| := le_abs_self K
    _ < k * b := hbK
    _ = row.n * (((d * b) ^ 2 / 2) * c / b) := by rw [hk]; field_simp
    _ ≤ row.n * (exp (d * b) * (1 - (row.l / row.last) ^ b) / b) := by
        gcongr
        rw [hc]; linarith
    _ = row.n * row.watch b * exp (-(b * m)) := by
        have e5 : row.watch b = row.last ^ b * (1 - (row.l / row.last) ^ b) / b := by
          rw [← e1]; rfl
        rw [← e4, e5]; ring
    _ ≤ scaled rows m b := by
        unfold scaled
        exact mul_le_mul_of_nonneg_right (one_le_total h hf hrow hb0) (exp_pos _).le

omit hd in
lemma scaled_continuous (m : ℝ) : ContinuousOn (scaled rows m) (Ioi 0) := by
  unfold scaled total
  refine ContinuousOn.mul ?_ (by fun_prop)
  apply continuousOn_list_sum
  intro row hrow
  obtain ⟨-, hl, hlx, -⟩ := Row.ages (h row hrow) (hf row hrow)
  have hw : ContinuousOn row.watch (Ioi 0) := by
    intro b hb
    have hb : 0 < b := hb
    exact (((continuousAt_const.rpow continuousAt_id (Or.inr hb)).sub
      (continuousAt_const.rpow continuousAt_id (Or.inr hb))).div continuousAt_id
        hb.ne').continuousWithinAt
  exact continuousOn_const.mul hw

/-- If near 0 `scaled` is no lower than somewhere, it has a lowest value. -/
lemma lowest_of_ends (hn : ¬OneAgeExplains rows) {b1 p : ℝ} (hb1 : 0 < b1) (hp : 0 < p)
    (near : ∀ b, 0 < b → b < p →
      scaled rows (meanLogAge rows) b1 ≤ scaled rows (meanLogAge rows) b) :
    ∃ a b, IsBest rows a b := by
  rw [best_iff_lowest h hf hd]
  obtain ⟨q, hq, far⟩ := large_far_out h hf hd hn (scaled rows (meanLogAge rows) b1)
  set lo := min p b1
  set hi := max q b1
  have hlo : 0 < lo := lt_min hp hb1
  have hmem : b1 ∈ Icc lo hi := ⟨min_le_right _ _, le_max_right _ _⟩
  obtain ⟨b, hbm, hmin⟩ := isCompact_Icc.exists_isMinOn ⟨b1, hmem⟩
    ((scaled_continuous h hf (meanLogAge rows)).mono fun b hb => lt_of_lt_of_le hlo hb.1)
  refine ⟨b, lt_of_lt_of_le hlo hbm.1, fun b' hb' => ?_⟩
  have h1 : scaled rows (meanLogAge rows) b ≤ scaled rows (meanLogAge rows) b1 := hmin hmem
  by_cases c1 : b' < lo
  · exact h1.trans (near b' hb' (lt_of_lt_of_le c1 (min_le_left _ _)))
  · by_cases c2 : hi < b'
    · exact h1.trans (far b' (lt_of_le_of_lt (le_max_left _ _) c2)).le
    · exact hmin ⟨not_lt.mp c1, not_lt.mp c2⟩

/-- **Some unit was watched from the start.** Then there is a best answer exactly if no one age explains
every row. -/
theorem best_iff_from_start (hs : SomeFromStart rows) :
    (∃ a b, IsBest rows a b) ↔ ¬OneAgeExplains rows := by
  refine ⟨fun hb he => none_if_explained h hf hd he hb, fun hn => ?_⟩
  obtain ⟨row, hrow, hs, hl0⟩ := hs
  obtain ⟨hw, hl, -, hs', -⟩ := Row.ages (h row hrow) (hf row hrow)
  have hx : 0 < row.last := lt_of_le_of_lt hl (hs'.mp hs)
  set m := meanLogAge rows
  set K := scaled rows m 1 with hK
  have hK0 : 0 < K := scaled_pos h hf hd one_pos m
  set c := row.n * exp (-|log row.last - m|) with hc
  have hc0 : 0 < c := by positivity
  refine lowest_of_ends h hf hd hn one_pos (p := min 1 (c / K)) (lt_min one_pos (by positivity)) ?_
  intro b hb hbp
  have hb1 : b < 1 := lt_of_lt_of_le hbp (min_le_left _ _)
  have hbK : b * K < c := by
    have := lt_of_lt_of_le hbp (min_le_right _ _); rwa [lt_div_iff₀ hK0] at this
  have e1 : row.n * row.watch b * exp (-(b * m)) = row.n * exp (b * (log row.last - m)) / b := by
    unfold Row.watch
    rw [hl0, zero_rpow hb.ne', sub_zero, rpow_def_of_pos hx,
      show b * (log row.last - m) = log row.last * b + -(b * m) by ring, exp_add]
    ring
  have e2 : -|log row.last - m| ≤ b * (log row.last - m) := by
    have h1 := neg_abs_le (log row.last - m)
    nlinarith [abs_nonneg (log row.last - m)]
  show K ≤ scaled rows m b
  calc K ≤ c / b := by rw [le_div_iff₀ hb]; linarith
    _ ≤ row.n * exp (b * (log row.last - m)) / b := by rw [hc]; gcongr
    _ = row.n * row.watch b * exp (-(b * m)) := e1.symm
    _ ≤ scaled rows m b := by
        unfold scaled
        exact mul_le_mul_of_nonneg_right (one_le_total h hf hrow hb) (exp_pos _).le

end

/-! ## Every unit came late -/

/-- the time watched and its middle, for one unit -/
noncomputable def Row.len (row : Row) : ℝ := log row.last - log row.l
noncomputable def Row.mid (row : Row) : ℝ := (log row.last + log row.l) / 2

/-- a bound from above that is smooth at 0 -/
noncomputable def upper (rows : List Row) (m beta : ℝ) : ℝ :=
  (rows.map fun row => row.n * (row.len * (exp (beta * (row.mid - m)) * cosh (beta * row.len / 2)))).sum

lemma watch_late {row : Row} (hl : 0 < row.l) (h : row.l < row.last) {b : ℝ} (m : ℝ) :
    row.watch b * exp (-(b * m)) = 2 * exp (b * (row.mid - m)) * sinh (b * row.len / 2) / b := by
  unfold Row.watch Row.mid Row.len
  rw [sinh_eq, rpow_def_of_pos (hl.trans h), rpow_def_of_pos hl]
  have e1 : exp (log row.last * b) * exp (-(b * m)) =
      exp (b * ((log row.last + log row.l) / 2 - m)) * exp (b * (log row.last - log row.l) / 2) := by
    rw [← exp_add, ← exp_add]; ring_nf
  have e2 : exp (log row.l * b) * exp (-(b * m)) =
      exp (b * ((log row.last + log row.l) / 2 - m)) *
        exp (-(b * (log row.last - log row.l) / 2)) := by
    rw [← exp_add, ← exp_add]; ring_nf
  rw [div_mul_eq_mul_div, sub_mul, e1, e2]; ring

lemma sinh_le_mul_cosh {z : ℝ} (hz : 0 ≤ z) : sinh z ≤ z * cosh z := by
  have hm : MonotoneOn (fun z => z * cosh z - sinh z) (Ici 0) := by
    have der : ∀ z : ℝ, HasDerivAt (fun z => z * cosh z - sinh z) (z * sinh z) z := by
      intro z
      refine (((hasDerivAt_id z).mul (hasDerivAt_cosh z)).sub (hasDerivAt_sinh z)).congr_deriv ?_
      simp
    apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
    · exact fun z _ => (der z).continuousAt.continuousWithinAt
    · exact fun z _ => (der z).differentiableAt.differentiableWithinAt
    · intro z hz
      rw [interior_Ici] at hz
      rw [(der z).deriv]
      exact mul_nonneg (le_of_lt hz) (sinh_pos_iff.mpr hz).le
  have := hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr hz) hz
  simp only [zero_mul, sinh_zero, sub_zero] at this
  linarith

section
variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)
  (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hlate : AllLate rows)
include h hf

/-- a row that says nothing was watched for no time -/
lemma len_zero {row : Row} (hrow : row ∈ rows) (hs : ¬row.Says) : row.l = row.last := by
  obtain ⟨-, -, hlx, hs', -⟩ := Row.ages (h row hrow) (hf row hrow)
  exact le_antisymm hlx (not_lt.mp fun h' => hs (hs'.mpr h'))

include hlate

lemma len_pos {row : Row} (hrow : row ∈ rows) (hs : row.Says) :
    0 < row.l ∧ row.l < row.last ∧ 0 < row.len := by
  obtain ⟨-, -, -, hs', -⟩ := Row.ages (h row hrow) (hf row hrow)
  have hl := hlate row hrow hs
  exact ⟨hl, hs'.mp hs, sub_pos.mpr (log_lt_log hl (hs'.mp hs))⟩

lemma len_nonneg {row : Row} (hrow : row ∈ rows) : 0 ≤ row.len := by
  by_cases hs : row.Says
  · exact (len_pos h hf hlate hrow hs).2.2.le
  · simp [Row.len, len_zero h hf hrow hs]

/-- `scaled` between two bounds, row by row -/
lemma row_bounds {row : Row} (hrow : row ∈ rows) {b : ℝ} (hb : 0 < b) (m : ℝ) :
    (row.Says → row.len * exp (b * (row.mid - m)) < row.watch b * exp (-(b * m))) ∧
    row.len * exp (b * (row.mid - m)) ≤ row.watch b * exp (-(b * m)) ∧
    row.watch b * exp (-(b * m)) ≤ row.len * (exp (b * (row.mid - m)) * cosh (b * row.len / 2)) := by
  by_cases hs : row.Says
  · obtain ⟨hl, hlx, hL⟩ := len_pos h hf hlate hrow hs
    rw [watch_late hl hlx m]
    have hz : 0 < b * row.len / 2 := by positivity
    have hE := exp_pos (b * (row.mid - m))
    have k1 : b * row.len / 2 < sinh (b * row.len / 2) := self_lt_sinh_iff.mpr hz
    have k2 := sinh_le_mul_cosh hz.le
    have low : row.len * exp (b * (row.mid - m)) <
        2 * exp (b * (row.mid - m)) * sinh (b * row.len / 2) / b := by
      rw [lt_div_iff₀ hb]
      nlinarith [mul_lt_mul_of_pos_left k1 hE]
    refine ⟨fun _ => low, low.le, ?_⟩
    rw [div_le_iff₀ hb]
    nlinarith [mul_le_mul_of_nonneg_left k2 hE.le]
  · have e := len_zero h hf hrow hs
    refine ⟨fun h' => absurd h' hs, ?_, ?_⟩ <;> simp [Row.len, Row.watch, e]

include hd

lemma timeWatched_pos : 0 < timeWatched rows := by
  obtain ⟨row, hrow, -, hs⟩ := one_says h hf hd
  have := List.sum_lt_sum (l := rows) (fun _ => (0:ℝ)) (fun row => row.n * row.len)
    (fun row hrow => mul_nonneg (h row hrow).1.le (len_nonneg h hf hlate hrow))
    ⟨row, hrow, mul_pos (h row hrow).1 (len_pos h hf hlate hrow hs).2.2⟩
  simpa [timeWatched, Row.len] using this

lemma middle_sum (m : ℝ) : (rows.map fun row => row.n * (row.len * (row.mid - m))).sum =
    timeWatched rows * (middleWatched rows - m) := by
  have hT := (timeWatched_pos h hf hd hlate).ne'
  have e : timeWatched rows * middleWatched rows =
      (rows.map fun row => row.n * ((log row.last ^ 2 - log row.l ^ 2) / 2)).sum := by
    unfold middleWatched; field_simp
  rw [mul_sub, e, eq_sub_iff_add_eq]
  unfold timeWatched
  rw [← List.sum_map_mul_right, ← List.sum_map_add]
  congr 1
  apply List.map_congr_left
  intro row _
  unfold Row.len Row.mid; ring

/-- `scaled` is above `T e^(beta (M - m))` -/
lemma scaled_gt {b : ℝ} (hb : 0 < b) (m : ℝ) :
    timeWatched rows * (1 + b * (middleWatched rows - m)) < scaled rows m b := by
  obtain ⟨row, hrow, -, hs⟩ := one_says h hf hd
  have e : timeWatched rows * (1 + b * (middleWatched rows - m)) =
      (rows.map fun row => row.n * (row.len * (1 + b * (row.mid - m)))).sum := by
    have e1 : (rows.map fun row => row.n * (row.len * (1 + b * (row.mid - m)))).sum =
        timeWatched rows + b * (rows.map fun row => row.n * (row.len * (row.mid - m))).sum := by
      unfold timeWatched
      rw [← List.sum_map_mul_left, ← List.sum_map_add]
      congr 1
      apply List.map_congr_left
      intro row _
      unfold Row.len; ring
    rw [e1, middle_sum h hf hd hlate m]; ring
  rw [e]
  unfold scaled total
  rw [← List.sum_map_mul_right]
  have tan : ∀ row : Row, 1 + b * (row.mid - m) ≤ exp (b * (row.mid - m)) := fun row => by
    linarith [add_one_le_exp (b * (row.mid - m))]
  refine List.sum_lt_sum _ _ ?_ ⟨row, hrow, ?_⟩
  · intro row hrow
    have h1 := (row_bounds h hf hlate hrow hb m).2.1
    have h2 := mul_le_mul_of_nonneg_left (tan row) (len_nonneg h hf hlate hrow)
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (h2.trans h1) (h row hrow).1.le
  · have h1 := (row_bounds h hf hlate hrow hb m).1 hs
    have h2 := mul_le_mul_of_nonneg_left (tan row) (len_nonneg h hf hlate hrow)
    rw [mul_assoc]
    exact mul_lt_mul_of_pos_left (lt_of_le_of_lt h2 h1) (h row hrow).1

omit hd in
lemma scaled_le_upper {b : ℝ} (hb : 0 < b) (m : ℝ) : scaled rows m b ≤ upper rows m b := by
  unfold scaled total upper
  rw [← List.sum_map_mul_right]
  refine List.sum_le_sum fun row hrow => ?_
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (row_bounds h hf hlate hrow hb m).2.2 (h row hrow).1.le

omit h hf hd hlate in
lemma upper_zero (m : ℝ) : upper rows m 0 = timeWatched rows := by
  simp [upper, timeWatched, Row.len]

lemma upper_deriv (m : ℝ) :
    HasDerivAt (upper rows m) (timeWatched rows * (middleWatched rows - m)) 0 := by
  rw [← middle_sum h hf hd hlate m]
  clear h hf hd hlate
  unfold upper
  induction rows with
  | nil => simpa using hasDerivAt_const (0:ℝ) (0:ℝ)
  | cons row rows ih =>
    simp only [List.map_cons, List.sum_cons]
    refine HasDerivAt.add ?_ ih
    refine ((HasDerivAt.const_mul row.len ?_)).const_mul row.n
    have h1 : HasDerivAt (fun b : ℝ => b * (row.mid - m)) (row.mid - m) 0 := by
      simpa using (hasDerivAt_id (0:ℝ)).mul_const (row.mid - m)
    have h2 : HasDerivAt (fun b : ℝ => b * row.len / 2) (row.len / 2) 0 := by
      simpa using ((hasDerivAt_id (0:ℝ)).mul_const row.len).div_const 2
    refine (h1.exp.mul h2.cosh).congr_deriv ?_
    simp

/-- **Every unit came late.** There is a best answer exactly if the mean log age of the failures is later
than the middle of the time watched, and no one age explains every row. -/
theorem best_iff_late :
    (∃ a b, IsBest rows a b) ↔ middleWatched rows < meanLogAge rows ∧ ¬OneAgeExplains rows := by
  have hT := timeWatched_pos h hf hd hlate
  set m := meanLogAge rows with hm
  constructor
  · intro hbest
    refine ⟨?_, fun he => none_if_explained h hf hd he hbest⟩
    by_contra hc
    have hc : m ≤ middleWatched rows := not_lt.mp hc
    obtain ⟨b, hb, hlow⟩ := (best_iff_lowest h hf hd).mp hbest
    -- every value is above the limit at 0, and some come near it
    have h1 : timeWatched rows < scaled rows m b := by
      refine lt_of_le_of_lt ?_ (scaled_gt h hf hd hlate hb m)
      nlinarith [mul_nonneg hb.le (sub_nonneg.mpr hc)]
    have h2 : ∀ᶠ b' in 𝓝 (0:ℝ), upper rows m b' < scaled rows m b := by
      have := (upper_deriv h hf hd hlate m).continuousAt.eventually_lt_const
        (u := scaled rows m b) (by rw [upper_zero]; exact h1)
      exact this
    have h3 : ∀ᶠ b' in 𝓝[>] (0:ℝ), upper rows m b' < scaled rows m b :=
      h2.filter_mono nhdsWithin_le_nhds
    obtain ⟨b', hlt, hb'⟩ := (h3.and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
    exact absurd (hlow b' hb') (not_le.mpr (lt_of_le_of_lt (scaled_le_upper h hf hlate hb' m) hlt))
  · rintro ⟨hlt, hn⟩
    -- somewhere `scaled` is below its limit at 0
    have hneg : timeWatched rows * (middleWatched rows - m) < 0 :=
      mul_neg_of_pos_of_neg hT (sub_neg.mpr hlt)
    have h1 : ∃ b1, 0 < b1 ∧ scaled rows m b1 < timeWatched rows := by
      have h2 := (hasDerivAt_iff_tendsto_slope_zero.mp
        (upper_deriv h hf hd hlate m)).eventually_lt_const hneg
      have h3 : ∀ᶠ t in 𝓝[>] (0:ℝ), t⁻¹ • (upper rows m (0 + t) - upper rows m 0) < 0 :=
        h2.filter_mono (nhdsWithin_mono _ fun t ht => (ne_of_gt ht))
      obtain ⟨t, h4, ht⟩ := (h3.and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
      have ht : 0 < t := ht
      refine ⟨t, ht, lt_of_le_of_lt (scaled_le_upper h hf hlate ht m) ?_⟩
      rw [zero_add, upper_zero, smul_eq_mul] at h4
      by_contra hc
      exact absurd h4 (not_lt.mpr (mul_nonneg (inv_pos.mpr ht).le
        (sub_nonneg.mpr (not_lt.mp hc))))
    obtain ⟨b1, hb1, h1⟩ := h1
    set gapT := timeWatched rows - scaled rows m b1 with hg
    have hg0 : 0 < gapT := sub_pos.mpr h1
    set s := timeWatched rows * (m - middleWatched rows) with hs
    have hs0 : 0 < s := mul_pos hT (sub_pos.mpr hlt)
    refine lowest_of_ends h hf hd hn hb1 (p := gapT / s) (by positivity) fun b hb hbp => ?_
    have h2 := scaled_gt h hf hd hlate hb m
    rw [lt_div_iff₀ hs0] at hbp
    have e : timeWatched rows * (1 + b * (middleWatched rows - m)) = timeWatched rows - b * s := by
      rw [hs]; ring
    rw [e] at h2
    show scaled rows m b1 ≤ scaled rows m b
    linarith

end

end Surpyval

#print axioms Surpyval.top_is_best_followed
#print axioms Surpyval.one_top_followed
#print axioms Surpyval.best_iff_from_start
#print axioms Surpyval.best_iff_late
