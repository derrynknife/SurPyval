import SurpyvalProofs.SolvedManyPeaksPieces
import SurpyvalProofs.SolvedManyPeaksExplained
import SurpyvalProofs.TruncatedLimitsReached

/-!
# The best limit of the page on windows is the number that Theorem 1 asks for

`docs/proofs/solved_many_peaks.rst` takes `B^∞` from Theorem 2 of the page on windows (`limitTop`; `below_limits` and `limits_reached` in `TruncatedLimitsWhole.lean` and `TruncatedLimitsReached.lean`). That is about rows on the line, the logs of the ages here, all of which say something.
`weibLimit rows` is that number for the rows of `Definitions.lean`; the logs of the exact ages, times their weights, are off, as they are in the log-likelihood.

* `weib_limit_facts`: no value at a rate of 0 is above it, and it is not above `L`. (Rows that say nothing add 0.)
* `weibull_solved`: Theorem 1 with that number and the ceilings of Lemma 5, and nothing assumed but (D); `weib_package_serves`: the package's ceilings on the pieces are as it asks.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksWindows

open SolvedManyPeaksMethod SolvedManyPeaksRanges SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksPieces SolvedManyPeaksRight SolvedManyPeaksStart SolvedManyPeaksFar SolvedManyPeaksZero TruncatedDefinitions TruncatedPackage TruncatedLimits TruncatedLimitsWhole TruncatedLimitsReached TruncatedFour TruncatedEnough

open Classical in
/-- The rows that say something. -/
noncomputable def speaking (rows : List Row) : List Row := rows.filter Row.Says

variable {rows : List Row}

lemma mem_speaking {row : Row} : row ∈ speaking rows ↔ row ∈ rows ∧ row.Says := by classical simp [speaking]

/-- A sum over the rows that say something is one over all, if the others add 0. -/
lemma sum_speaking {F : Row → ℝ} (h0 : ∀ row ∈ rows, ¬row.Says → F row = 0) : sumRows (speaking rows) F = sumRows rows F := by
  classical
  unfold speaking sumRows
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    have ih := ih fun row hr => h0 row (List.mem_cons_of_mem _ hr)
    by_cases hs : r.Says
    · rw [List.filter_cons_of_pos (by simpa using hs)]; simp only [List.map_cons, List.sum_cons]; rw [ih]
    · rw [List.filter_cons_of_neg (by simpa using hs)]; simp only [List.map_cons, List.sum_cons]; rw [ih, h0 r List.mem_cons_self hs, zero_add]

lemma sum_get (l : List Row) (F : Row → ℝ) : ∑ i, F (l.get i) = sumRows l F := by
  unfold sumRows; rw [← List.sum_ofFn]; congr 1; exact List.ofFn_getElem_eq_map l F

lemma from_rows (i : Fin (speaking rows).length) : (speaking rows).get i ∈ rows ∧ ((speaking rows).get i).Says := mem_speaking.mp ((speaking rows).get_mem i)

lemma to_index {row : Row} (hr : row ∈ rows) (hs : row.Says) : ∃ i, (speaking rows).get i = row := List.get_of_mem (mem_speaking.mpr ⟨hr, hs⟩)

lemma late_says {row : Row} (hl : row.l < row.start) : row.Says := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => trivial
  | running x => exact hl
  | failedBy x => exact absurd hl (lt_irrefl _)
  | failedBetween a b => exact Or.inl hl

lemma early_says {row : Row} (hl : row.stop < row.r) : row.Says := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => trivial
  | running x => exact absurd hl (lt_irrefl _)
  | failedBy x => exact hl
  | failedBetween a b => exact Or.inr hl

/-- They as data on the line, by the logs of the ages. -/
noncomputable def logsOf (rows : List Row) (i : Fin (speaking rows).length) : LineRow := ((speaking rows).get i).onLog
/-- What the exact ages add. -/
noncomputable def ageSum (rows : List Row) : ℝ := sumRows (speaking rows) Row.logAge
/-- The best limit, `B^∞` of the page on windows. -/
noncomputable def weibLimit (rows : List Row) : EReal := limitTop (logsOf rows) - (ageSum rows : EReal)

lemma silent_value {row : Row} (h : row.Legal) (hs : ¬row.Says) (b k : ℝ) : row.valueAt b k = 0 := by
  have e : row.exact = 0 ∧ row.aliveAt = row.l ∧ row.goneBy = row.r := by
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, -, hk⟩ := h
    cases seen with
    | failedAt x => exact absurd trivial hs
    | running x => exact ⟨rfl, (le_antisymm hk.1 (not_lt.mp hs)).symm, rfl⟩
    | failedBy x => exact ⟨rfl, rfl, le_antisymm hk.2 (not_lt.mp hs)⟩
    | failedBetween p q =>
      have hs := not_or.mp hs
      exact ⟨rfl, (le_antisymm hk.1 (not_lt.mp hs.1)).symm, le_antisymm hk.2.2 (not_lt.mp hs.2)⟩
  unfold Row.valueAt
  rw [e.1, e.2.1, e.2.2]; simp [hazSize]

lemma logs_lik (h : ∀ row ∈ rows, row.Legal) {alpha b : ℝ} (ha : 0 < alpha) (hb : 0 < b) : logLik rows alpha b = smallest.lik (logsOf rows) b (-(b * log alpha)) - ageSum rows := by
  have hs : ∀ row ∈ speaking rows, row.Legal := fun row hr => h row (mem_speaking.mp hr).1
  have hL : ∀ i, ((speaking rows).get i).Legal := fun i => hs _ ((speaking rows).get_mem i)
  have k0 : 0 < b * alpha ^ (-b) := mul_pos hb (rpow_pos_of_pos ha _)
  have e1 : logLik rows alpha b = logLik (speaking rows) alpha b := by
    have a1 := logLik_sumRows h hb k0
    have a2 := logLik_sumRows hs hb k0
    rw [rateLik, mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb] at a1 a2
    rw [a1, a2]; exact (sum_speaking fun row hr hn => silent_value (h row hr) hn b _).symm
  have e2 : logLik (speaking rows) alpha b = ∑ i, Row.logLik alpha b ((speaking rows).get i) := (sum_get (speaking rows) (Row.logLik alpha b)).symm
  rw [e1, e2, weibull_logLik ha hb hL, weibull_ageLik ha hb hL, ageSum, ← sum_get]; rfl

lemma logs_data (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : Data (logsOf rows) := by
  refine data_onLog (fun i => h _ (from_rows i).1) (fun i => (from_rows i).2) ?_
  obtain ⟨row, hr, hs⟩ := apart_says hD
  obtain ⟨i, -⟩ := to_index hr hs
  exact ⟨i⟩

lemma logEnd_pos {x : ℝ} (hx : 0 < x) : logEnd x = (log x : ℝ) := by unfold logEnd; rw [ite_eq_right (not_le.mpr hx)]

lemma logEnd_below {l s : ℝ} (hs : 0 < s) (h : l < s) : logEnd l < (log s : ℝ) := by
  unfold logEnd
  split_ifs with c
  · exact EReal.bot_lt_coe _
  · exact EReal.coe_lt_coe_iff.mpr (log_lt_log (not_le.mp c) h)

/-- (D) is what Theorem 2 of the page on windows asks for. -/
lemma logs_no_time (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : NoTime (logsOf rows) := by
  classical
  obtain ⟨s, e, ⟨r1, m1, h1, h2⟩, ⟨r2, m2, h3, h4⟩, hh⟩ := hD
  have s0 : 0 < s := (h r1 m1).2.1.trans_lt h2
  have e0 : 0 < e := by
    have hl := h r2 m2
    obtain ⟨seen, l, r, n⟩ := r2
    obtain ⟨-, hl, hk⟩ := hl
    cases seen with
    | failedAt x => obtain rfl : x = e := WithTop.coe_injective h3; exact hl.trans_lt hk.1
    | running x =>
      change r = (e : WithTop ℝ) at h3
      change (e : WithTop ℝ) < r at h4
      rw [h3] at h4; exact absurd h4 (lt_irrefl _)
    | failedBy x => obtain rfl : x = e := WithTop.coe_injective h3; exact hl.trans_lt hk.1
    | failedBetween a x => obtain rfl : x = e := WithTop.coe_injective h3; exact (hl.trans hk.1).trans_lt hk.2.1
  obtain ⟨i, hi⟩ := to_index m1 (late_says (by rw [h1]; exact h2))
  obtain ⟨j, hj⟩ := to_index m2 (early_says (by rw [h3]; exact h4))
  have a1 : ((log s : ℝ) : EReal) ≤ lastStart (logsOf rows) := by
    refine le_trans (le_of_eq ?_) (le_iSup (fun i => insideStart (logsOf rows i)) i)
    have st : r1.onLog.starts = ((log s : ℝ) : EReal) := by
      obtain ⟨seen, l, r, n⟩ := r1
      cases seen with
      | failedAt x => obtain rfl : x = s := h1; rfl
      | running x => obtain rfl : x = s := h1; exact logEnd_pos s0
      | failedBy x => obtain rfl : l = s := h1; exact logEnd_pos s0
      | failedBetween a b => obtain rfl : a = s := h1; exact logEnd_pos s0
    unfold insideStart logsOf
    rw [hi, st, ite_eq_left (show r1.onLog.l < ((log s : ℝ) : EReal) from logEnd_below s0 h2)]
  have a2 : firstEnd (logsOf rows) ≤ ((log e : ℝ) : EReal) := by
    refine (iInf_le (fun i => insideEnd (logsOf rows i)) j).trans (le_of_eq ?_)
    have st : r2.onLog.stops = ((log e : ℝ) : EReal) := by
      obtain ⟨seen, l, r, n⟩ := r2
      cases seen with
      | failedAt x => obtain rfl : x = e := WithTop.coe_injective h3; rfl
      | running x =>
        change r = (e : WithTop ℝ) at h3
        change (e : WithTop ℝ) < r at h4
        rw [h3] at h4; exact absurd h4 (lt_irrefl _)
      | failedBy x => obtain rfl : x = e := WithTop.coe_injective h3; exact logEnd_pos e0
      | failedBetween a x => obtain rfl : x = e := WithTop.coe_injective h3; exact logEnd_pos e0
    have w : ((log e : ℝ) : EReal) < r2.onLog.r := by
      change ((log e : ℝ) : EReal) < logEndTop r2.r
      generalize r2.r = r at *
      induction r with
      | top => exact EReal.coe_lt_top _
      | coe r =>
        have h4 := WithTop.coe_lt_coe.mp h4
        change ((log e : ℝ) : EReal) < logEnd r
        rw [logEnd_pos (e0.trans h4)]; exact EReal.coe_lt_coe_iff.mpr (log_lt_log e0 h4)
    unfold insideEnd logsOf
    rw [hj, st, ite_eq_left w]
  rcases hh with c | ⟨rfl, k⟩
  · exact Or.inl ((a2.trans_lt (EReal.coe_lt_coe_iff.mpr (log_lt_log e0 c))).trans_le a1)
  · rcases (a2.trans a1).lt_or_eq with c | c
    · exact Or.inl c
    · refine Or.inr ⟨c, ?_⟩
      rintro ⟨i, y, hy⟩
      have ex := k _ (from_rows i).1
      unfold logsOf at hy
      generalize (speaking rows).get i = row at *
      obtain ⟨seen, l, r, n⟩ := row
      cases seen <;> simp [Row.onLog, Row.exact] at hy ex

/-- **What Theorem 1 asks of the best limit**, by Theorem 2 of the page on windows: no value at a rate of 0 is above it, and it is not above `L`. -/
theorem weib_limit_facts (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : (∀ b, (b, 0) ∈ domain rows → (inTwo rows (b, 0) : EReal) ≤ weibLimit rows) ∧ ∀ L : ℝ, IsLUB (values rows) L → weibLimit rows ≤ L := by
  have dat := logs_data h hD
  have nt := logs_no_time h hD
  have lev : LevAllowed .smallest (logsOf rows) := fun hc => by cases hc
  have move : ∀ {x : ℝ}, (x : EReal) ≤ weibLimit rows ↔ ((x + ageSum rows : ℝ) : EReal) ≤ limitTop (logsOf rows) := fun {x} => by
    rw [EReal.coe_add]; unfold weibLimit
    exact EReal.le_sub_iff_add_le (Or.inl (EReal.coe_ne_bot _)) (Or.inl (EReal.coe_ne_top _))
  constructor
  · intro b hb
    have b0 : 0 < b := hb.1
    have h0 : SolvedManyPeaksRows.openFound rows = 0 := hb.2.resolve_right (lt_irrefl _)
    rw [move]
    by_contra hc
    obtain ⟨M, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (not_le.mp hc)
    have h2 := EReal.coe_lt_coe_iff.mp h2
    obtain ⟨a0, A, R, -, box⟩ := below_limits Family.smallest.usual (lev.ends.steepFalls Family.smallest.tame dat) dat nt h1
    have lim := limit_at_zero h h0 b0
    have far : ∀ᶠ alpha : ℝ in atTop, R < b * log alpha := (tendsto_log_atTop.const_mul_atTop b0).eventually_gt_atTop R
    obtain ⟨alpha, g1, g2, g3⟩ := ((lim.eventually (lt_mem_nhds (show M - ageSum rows < inTwo rows (b, 0) by linarith))).and (far.and (eventually_gt_atTop 0))).exists
    rw [logs_lik h g3 b0] at g1
    have := (box b (-(b * log alpha)) b0 (show M ≤ smallest.lik (logsOf rows) b (-(b * log alpha)) by linarith)).2.2
    rw [abs_neg] at this
    linarith [le_abs_self (b * log alpha)]
  · intro L hL
    by_contra hc
    obtain ⟨y, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (not_le.mp hc)
    have h1 := EReal.coe_lt_coe_iff.mp h1
    obtain ⟨y', h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
    have h3 := EReal.coe_lt_coe_iff.mp h3
    have h5 : ((y + ageSum rows : ℝ) : EReal) < limitTop (logsOf rows) := (EReal.coe_lt_coe_iff.mpr (by linarith)).trans_le (move.mp h4.le)
    obtain ⟨a, b, ha, -, hy⟩ := limits_reached Family.smallest.usual dat h5 1 0 0 one_pos
    have e := logs_lik h (exp_pos (-b / a)) ha
    rw [log_exp, show -(a * (-b / a)) = b by field_simp] at e
    have := hL.1 ⟨_, _, exp_pos (-b / a), ha, rfl⟩
    have hy : y + ageSum rows < smallest.lik (logsOf rows) a b := hy
    linarith

/-- The package's ceilings on the pieces do what Theorem 1 asks, with that limit. -/
theorem weib_package_serves (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {L top : ℝ} (hL : IsLUB (values rows) L) (htop : L ≤ top) :
    PieceCeiling rows (fun x y => asReal top (pieceCeiling rows (weibLimit rows) x y)) (weibLimit rows) := pieceCeiling_serves h hD (weib_limit_facts h hD).1 hL htop

/-- **Theorem 1** of solved_many_peaks.rst, with the best limit of the page on windows for `B^∞` and nothing assumed but (D): the method stops for every `ε > 0`, and then `L - ε ≤ H ≤ L` and no Weibull is above `H + ε`. -/
theorem weibull_solved (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {U : ℝ → ℝ → ℝ} (hU : PieceCeiling rows U (weibLimit rows)) {L ε : ℝ} (hL : IsLUB (values rows) L) (hε : 0 < ε) :
    (¬∃ s : ℕ → State, Begins (highest rows) (weibLimit rows) (s 0) ∧ ∀ n, Goes (highest rows) U (lowerCeiling rows) (upperCeiling rows) ε (s n) (s (n + 1))) ∧
      ∀ s t H, Begins (highest rows) (weibLimit rows) s → Relation.ReflTransGen (Goes (highest rows) U (lowerCeiling rows) (upperCeiling rows) ε) s t → Looked (highest rows) t H → Stops U (lowerCeiling rows) (upperCeiling rows) ε t H →
        L - ε ≤ H ∧ H ≤ L ∧ ∀ alpha b, 0 < alpha → 0 < b → logLik rows alpha b ≤ H + ε :=
  ⟨weibull_ends h hD hU hL ((weib_limit_facts h hD).2 L hL) hε, fun _ _ _ hs hgo hlook hstop => weibull_right h hD hU hL ((weib_limit_facts h hD).2 L hL) hε hs hgo hlook hstop⟩

end Surpyval.SolvedManyPeaksWindows

#print axioms Surpyval.SolvedManyPeaksWindows.weib_limit_facts
#print axioms Surpyval.SolvedManyPeaksWindows.weibull_solved
#print axioms Surpyval.SolvedManyPeaksWindows.weib_package_serves
