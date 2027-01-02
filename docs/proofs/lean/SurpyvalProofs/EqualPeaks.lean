import SurpyvalProofs.OneCurve

/-!
# Two equally high Weibulls: the balance of the counts, and the two kinds of tie

Theorems 5 and 6 of `docs/proofs/equal_peaks.rst`, for any legal data.

* `level_tie_iff`: two Weibulls are both level points of the likelihood and equally high if and only if the
  counts satisfy five equations, all of them linear in the counts. Every peak is a level point
  (`IsPeak.level`).
* `tie_lasts`: two Weibulls that make every row equally likely are equally high for all counts.
* `tie_breaks`, `ties_countable`: if some row is more likely under one of two best answers than under the
  other, any other count of that row breaks the tie, and such ties are there for countably many counts of
  the row at most.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## Theorem 5 -/

/-- What one unit of the row adds to the log-likelihood. -/
noncomputable def Row.unitLik (row : Row) (p : ℝ × ℝ) : ℝ :=
  log (row.seenChance p.1 p.2) - log (row.windowChance p.1 p.2)

/-- The log-likelihood is a sum of the counts times what one unit adds: a straight line in every count. -/
lemma logLik_eq_sum (rows : List Row) (a b : ℝ) :
    logLik rows a b = (rows.map fun row => row.n * row.unitLik (a, b)).sum := rfl

/-- The slope of what one unit adds, in the scale and in the shape. -/
noncomputable def Row.slopeScale (row : Row) (p : ℝ × ℝ) : ℝ := fderiv ℝ row.unitLik p (1, 0)

noncomputable def Row.slopeShape (row : Row) (p : ℝ × ℝ) : ℝ := fderiv ℝ row.unitLik p (0, 1)

/-- `(alpha, beta)` is a level point: the log-likelihood has the slope 0 there in every direction. -/
def IsLevel (rows : List Row) (alpha beta : ℝ) : Prop :=
  HasFDerivAt (fun p : ℝ × ℝ => logLik rows p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (alpha, beta)

/-- What one unit adds has a slope in the scale and the shape at once. -/
lemma Row.differentiableAt_unitLik {row : Row} (h : row.Legal) {alpha beta : ℝ} (ha : 0 < alpha)
    (hb : 0 < beta) : DifferentiableAt ℝ row.unitLik (alpha, beta) := by
  have hl : 0 < alpha ^ (-beta) := rpow_pos_of_pos ha _
  have hn : row.n ≠ 0 := h.1.ne'
  have h1 := (analyticAt_row (q := (beta, alpha ^ (-beta))) h hb hl).differentiableAt
  have h2 : DifferentiableAt ℝ (fun p : ℝ × ℝ => (p.2, p.1 ^ (-p.2))) (alpha, beta) := by
    refine differentiableAt_snd.prodMk ?_
    exact differentiableAt_fst.rpow differentiableAt_snd.neg ha.ne'
  have h3 := (DifferentiableAt.comp (alpha, beta) (f := fun p : ℝ × ℝ => (p.2, p.1 ^ (-p.2))) h1 h2).const_mul
    row.n⁻¹
  refine h3.congr_of_eventuallyEq ?_
  filter_upwards [eventually_pos (q := (alpha, beta)) ha hb] with p hp
  simp only [Function.comp_apply, scaleAt_rate hp.1 hp.2, Row.logLik, Row.unitLik]
  rw [inv_mul_cancel_left₀ hn]

lemma hasFDerivAt_logLik {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {alpha beta : ℝ}
    (ha : 0 < alpha) (hb : 0 < beta) :
    HasFDerivAt (fun p : ℝ × ℝ => logLik rows p.1 p.2)
      (rows.map fun row => row.n • fderiv ℝ row.unitLik (alpha, beta)).sum (alpha, beta) := by
  induction rows with
  | nil => simpa [logLik] using hasFDerivAt_const (0:ℝ) (alpha, beta)
  | cons row rows ih =>
    have h1 := (Row.differentiableAt_unitLik (h row List.mem_cons_self) ha hb).hasFDerivAt.const_mul row.n
    have h2 := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    have h3 := h1.add h2
    simp only [List.map_cons, List.sum_cons]
    exact h3

lemma sum_apply (rows : List Row) (f : Row → ℝ × ℝ →L[ℝ] ℝ) (v : ℝ × ℝ) :
    (rows.map f).sum v = (rows.map fun row => f row v).sum := by
  induction rows with
  | nil => simp
  | cons row rows ih => simp [ih]

/-- A level point is one at which two sums over the rows are 0. -/
theorem isLevel_iff {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {alpha beta : ℝ} (ha : 0 < alpha)
    (hb : 0 < beta) : IsLevel rows alpha beta ↔
      (rows.map fun row => row.n * row.slopeScale (alpha, beta)).sum = 0 ∧
      (rows.map fun row => row.n * row.slopeShape (alpha, beta)).sum = 0 := by
  have hd := hasFDerivAt_logLik h ha hb
  have e : ∀ v : ℝ × ℝ, (rows.map fun row => row.n • fderiv ℝ row.unitLik (alpha, beta)).sum v =
      (rows.map fun row => row.n * fderiv ℝ row.unitLik (alpha, beta) v).sum := fun v => by
    rw [sum_apply]; rfl
  constructor
  · intro h0
    have h1 := hd.unique h0
    refine ⟨?_, ?_⟩
    · have := e (1, 0); rw [h1] at this; exact this.symm
    · have := e (0, 1); rw [h1] at this; exact this.symm
  · rintro ⟨h1, h2⟩
    have h3 : (rows.map fun row => row.n • fderiv ℝ row.unitLik (alpha, beta)).sum = 0 := by
      refine ContinuousLinearMap.ext fun v => ?_
      have hv : v = v.1 • ((1:ℝ), (0:ℝ)) + v.2 • ((0:ℝ), (1:ℝ)) := by ext <;> simp
      rw [hv, map_add, map_smul, map_smul, e, e]
      unfold Row.slopeScale at h1
      unfold Row.slopeShape at h2
      rw [h1, h2]; simp
    unfold IsLevel
    rw [← h3]; exact hd

/-- Every top, and so every peak and every best answer, is a level point. -/
theorem IsTop.level {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {alpha beta : ℝ}
    (hp : IsTop rows alpha beta) : IsLevel rows alpha beta := by
  have hd := hasFDerivAt_logLik h hp.1 hp.2.1
  have hm : IsLocalMax (fun p : ℝ × ℝ => logLik rows p.1 p.2) (alpha, beta) := hp.2.2
  have := hm.hasFDerivAt_eq_zero hd
  unfold IsLevel
  rwa [this] at hd

lemma IsPeak.top {rows : List Row} {alpha beta : ℝ} (hp : IsPeak rows alpha beta) :
    IsTop rows alpha beta := by
  refine ⟨hp.1, hp.2.1, ?_⟩
  filter_upwards [hp.2.2] with p hp'
  rcases eq_or_ne p (alpha, beta) with rfl | hne
  · exact le_rfl
  · exact (hp' hne).le

theorem IsPeak.level {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {alpha beta : ℝ}
    (hp : IsPeak rows alpha beta) : IsLevel rows alpha beta := hp.top.level h

/-- **Theorem 5.** Two Weibulls `v` and `w` are both level points and equally high if and only if the counts
satisfy these five equations. Each is linear in the counts: what multiplies a count depends on the row, on
`v` and on `w` alone. -/
theorem level_tie_iff {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {v w : ℝ × ℝ} (hv : 0 < v.1 ∧ 0 < v.2)
    (hw : 0 < w.1 ∧ 0 < w.2) :
    (IsLevel rows v.1 v.2 ∧ IsLevel rows w.1 w.2 ∧ logLik rows v.1 v.2 = logLik rows w.1 w.2) ↔
      (rows.map fun row => row.n * row.slopeScale v).sum = 0 ∧
      (rows.map fun row => row.n * row.slopeShape v).sum = 0 ∧
      (rows.map fun row => row.n * row.slopeScale w).sum = 0 ∧
      (rows.map fun row => row.n * row.slopeShape w).sum = 0 ∧
      (rows.map fun row => row.n * (row.unitLik v - row.unitLik w)).sum = 0 := by
  have e : (rows.map fun row => row.n * (row.unitLik v - row.unitLik w)).sum =
      logLik rows v.1 v.2 - logLik rows w.1 w.2 := by
    rw [logLik_eq_sum, logLik_eq_sum]
    clear h
    induction rows with
    | nil => simp
    | cons row rows ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih]; ring
  rw [isLevel_iff h hv.1 hv.2, isLevel_iff h hw.1 hw.2, e, sub_eq_zero]
  tauto

/-! ## Theorem 6 -/

/-- The data with `m` units in the row `row`, and all other rows as they are. -/
def withCount (row : Row) (rest : List Row) (m : ℝ) : List Row := { row with n := m } :: rest

lemma logLik_withCount (row : Row) (rest : List Row) (m a b : ℝ) :
    logLik (withCount row rest m) a b = m * row.unitLik (a, b) + logLik rest a b := by
  simp only [withCount, logLik, List.map_cons, List.sum_cons]; rfl

/-- Two best answers are equally high. -/
lemma IsBest.eq {rows : List Row} {a b a' b' : ℝ} (h : IsBest rows a b) (h' : IsBest rows a' b') :
    logLik rows a b = logLik rows a' b' :=
  le_antisymm (h'.2.2 a b h.1 h.2.1) (h.2.2 a' b' h'.1 h'.2.1)

/-- **Theorem 6, row by row.** If every row is equally likely under two Weibulls, these two are equally high for every
count of every row. (At other counts they need not be the peaks.) -/
theorem tie_lasts {rows : List Row} {v w : ℝ × ℝ} (h : ∀ row ∈ rows, row.unitLik v = row.unitLik w)
    (count : Row → ℝ) :
    logLik (rows.map fun row => { row with n := count row }) v.1 v.2 =
      logLik (rows.map fun row => { row with n := count row }) w.1 w.2 := by
  simp only [logLik, List.map_map]
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  have := h row hrow
  unfold Row.unitLik at this
  change count row * _ = count row * _
  rw [show log (Row.seenChance v.1 v.2 { row with n := count row }) -
      log (Row.windowChance v.1 v.2 { row with n := count row }) = log (row.seenChance v.1 v.2) -
      log (row.windowChance v.1 v.2) from rfl, this]
  rfl

/-- **Theorem 6, knife-edge.** Let a row be more likely under `v` than under `w`, and let the two be equally
high with `m` units in that row. With more units `v` is higher, and with fewer `w` is. -/
theorem tie_breaks {row : Row} {rest : List Row} {v w : ℝ × ℝ} {m m' : ℝ}
    (hd : row.unitLik w < row.unitLik v)
    (h : logLik (withCount row rest m) v.1 v.2 = logLik (withCount row rest m) w.1 w.2) :
    (m < m' → logLik (withCount row rest m') w.1 w.2 < logLik (withCount row rest m') v.1 v.2) ∧
    (m' < m → logLik (withCount row rest m') v.1 v.2 < logLik (withCount row rest m') w.1 w.2) := by
  simp only [logLik_withCount] at h ⊢
  constructor <;> intro hm <;> nlinarith [mul_pos (sub_pos.mpr hm) (sub_pos.mpr hd)]

/-- The counts of the row at which two best answers do not agree on it. -/
def tieCounts (row : Row) (rest : List Row) : Set ℝ :=
  {m | ∃ v w : ℝ × ℝ, IsBest (withCount row rest m) v.1 v.2 ∧ IsBest (withCount row rest m) w.1 w.2 ∧
    row.unitLik w < row.unitLik v}

/-- With more units in a row the best answer makes the row no less likely. -/
lemma best_follows {row : Row} {rest : List Row} {v w : ℝ × ℝ} {m m' : ℝ} (hm : m < m')
    (hv : IsBest (withCount row rest m) v.1 v.2) (hw : IsBest (withCount row rest m') w.1 w.2) :
    row.unitLik v ≤ row.unitLik w := by
  have h1 := hv.2.2 w.1 w.2 hw.1 hw.2.1
  have h2 := hw.2.2 v.1 v.2 hv.1 hv.2.1
  simp only [logLik_withCount] at h1 h2
  by_contra hcon
  nlinarith [mul_pos (sub_pos.mpr hm) (sub_pos.mpr (not_le.mp hcon))]

/-- **Theorem 6, how rare.** With all other rows held, two best answers that do not agree on a row are there
for countably many counts of that row at most. -/
theorem ties_countable (row : Row) (rest : List Row) : (tieCounts row rest).Countable := by
  classical
  have ex : ∀ m : ℝ, ∃ q : ℚ, m ∈ tieCounts row rest → ∃ v w : ℝ × ℝ,
      IsBest (withCount row rest m) v.1 v.2 ∧ IsBest (withCount row rest m) w.1 w.2 ∧
      row.unitLik w < q ∧ (q : ℝ) < row.unitLik v := by
    intro m
    by_cases hm : m ∈ tieCounts row rest
    · obtain ⟨v, w, hv, hw, hlt⟩ := hm
      obtain ⟨q, h1, h2⟩ := exists_rat_btwn hlt
      exact ⟨q, fun _ => ⟨v, w, hv, hw, h1, h2⟩⟩
    · exact ⟨0, fun h => absurd h hm⟩
  choose q hq using ex
  have key : ∀ m ∈ tieCounts row rest, ∀ m' ∈ tieCounts row rest, m < m' → q m < q m' := by
    intro m hm m' hm' hlt
    obtain ⟨v, w, hv, hw, h1, h2⟩ := hq m hm
    obtain ⟨v', w', hv', hw', h1', h2'⟩ := hq m' hm'
    have h3 := best_follows hlt hv hw'
    exact_mod_cast h2.trans (lt_of_le_of_lt h3 h1')
  refine MapsTo.countable_of_injOn (f := q) (t := univ) (fun _ _ => mem_univ _) ?_ countable_univ
  intro m hm m' hm' he
  by_contra hne
  rcases lt_or_gt_of_ne hne with h | h
  · exact absurd he (key m hm m' hm' h).ne
  · exact absurd he (key m' hm' m hm h).ne'

end Surpyval

#print axioms Surpyval.isLevel_iff
#print axioms Surpyval.IsPeak.level
#print axioms Surpyval.level_tie_iff
#print axioms Surpyval.tie_lasts
#print axioms Surpyval.tie_breaks
#print axioms Surpyval.ties_countable
