import SurpyvalProofs.EveryLimit

/-!
# The product of spacings of a Weibull is the likelihood of made-up rows

The pages `docs/proofs/other_measures.rst` (Theorem 6) and `docs/proofs/direct_moments_and_spacings.rst` (Theorem 6), for a fit by `how="MPS"` to any data:
failures at known ages, units still running, units found failed and ranges, each row in a window `(tl, tr]` of its own.

The measure. Let `x_1 < ... < x_k` be the different ages of the failures at known ages, and `x_0 = 0`. At each `x_j` one unit that failed there is chosen: the one
that came in first, and of these the one whose window ends last. It adds the log of the *gap* before it, `F(x_j) - F(max(x_{j-1}, tl))`, over the chance
`F(tr) - F(tl)` of its own window. All the others that failed at `x_j` add the log of the density there, over the chance of their own window. The unit that was
chosen at the last age `x_k` adds the gap after it too, `F(tr) - F(x_k)` over the chance of its window, if its window ends later. Any other row adds what it adds to
the log-likelihood.

* `spacings_is_likelihood`: this is the log-likelihood of made-up rows, which are legal rows of `Definitions.lean`, for every Weibull. So whatever is proven of the
  log-likelihood of every data set holds of it.
* `madeUp_at_most`, `spacings_le_ties`, `spacings_nonpos`: each factor but those of the tied failures is a chance, at most 1. So the measure can only run off by a tie.
* `spacings_best_iff_reaches_every_limit`: when there is a best Weibull, with any windows: Theorem 18 of `docs/proofs/truncated_regressions.rst` for the made-up rows.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureSpacings

/-! ## The data -/

/-- The age of a failure at a known age (`c = 0`). -/
def knownAge (row : Row) : Option ℝ :=
  match row.seen with
  | .failedAt x => some x
  | _ => none

/-- The rows that a fit by spacings takes: legal rows of any kind, and one unit or more in a row of failures at a known age. -/
def Data (rows : List Row) : Prop := ∀ row ∈ rows, row.Legal ∧ ((∃ x, row.seen = .failedAt x) → 1 ≤ row.n)

/-- The different ages `x_1 < ... < x_k` of the failures at known ages. -/
noncomputable def ages (rows : List Row) : Finset ℝ := (rows.filterMap knownAge).toFinset

/-- The rows of failures at the age `x`. -/
noncomputable def failedThere (rows : List Row) (x : ℝ) : List Row := rows.filter fun row => knownAge row = some x

/-- What the choice is by: the start of the window, and then its end, the later the better. -/
noncomputable def cameIn (row : Row) : ℝ ×ₗ (WithTop ℝ)ᵒᵈ := toLex (row.l, OrderDual.toDual row.r)

/-- The unit that is chosen at the age `x`: of those that failed there the one that came in first, and of these the one whose window ends last. (See `chosen_is`; the
row after `getD` is never used.) -/
noncomputable def chosen (rows : List Row) (x : ℝ) : Row := ((failedThere rows x).argmin cameIn).getD ⟨.failedAt x, 0, ⊤, 1⟩

open Classical in
/-- Every other unit that failed at the age `x`: those of the other rows, and those of the row of the chosen one but for itself, if there are any. -/
noncomputable def others (rows : List Row) (x : ℝ) : List Row :=
  (if 1 < (chosen rows x).n then [{chosen rows x with n := (chosen rows x).n - 1}] else []) ++ (failedThere rows x).erase (chosen rows x)

/-- The age of failure before `x`: `x_{j-1}` for `x = x_j`, and 0 for the first. -/
noncomputable def ageBefore (rows : List Row) (x : ℝ) : ℝ := (insert 0 ((ages rows).filter (· < x))).max' (Finset.insert_nonempty _ _)

/-- The rows of the units whose age of failure is not known: still running, found failed, or failed in a range. -/
noncomputable def noted (rows : List Row) : List Row := rows.filter fun row => knownAge row = none

/-! ## The measure -/

/-- The gap before `x`: the chance to fail after the age of failure before it, or the start of the window if that is later, and by `x`; in the window of the chosen unit. -/
noncomputable def gapBefore (rows : List Row) (x alpha beta : ℝ) : ℝ :=
  between alpha beta (max (ageBefore rows x) (chosen rows x).l) (x : ℝ) / between alpha beta (chosen rows x).l (chosen rows x).r

/-- The gap after `x`: the chance to fail after `x` and by the end of the window, in the window of the chosen unit. -/
noncomputable def gapAfter (rows : List Row) (x alpha beta : ℝ) : ℝ :=
  between alpha beta x (chosen rows x).r / between alpha beta (chosen rows x).l (chosen rows x).r

/-- What the other units that failed at `x` add: for each the log of the density at `x`, over the chance of its own window. -/
noncomputable def tied (rows : List Row) (x alpha beta : ℝ) : ℝ :=
  ((others rows x).map fun row => row.n * log (dens alpha beta x / between alpha beta row.l row.r)).sum

/-- **The log of the product of spacings** of the Weibull `(alpha, beta)`. -/
noncomputable def logSpacings (rows : List Row) (alpha beta : ℝ) : ℝ :=
  ∑ x ∈ ages rows, (log (gapBefore rows x alpha beta) + tied rows x alpha beta) +
    (if h : (ages rows).Nonempty then
      if (((ages rows).max' h : ℝ) : WithTop ℝ) < (chosen rows ((ages rows).max' h)).r then log (gapAfter rows ((ages rows).max' h) alpha beta) else 0
     else 0) +
    logLik (noted rows) alpha beta

/-! ## The made-up rows -/

/-- One unit that failed in the gap before `x`, in the window of the chosen unit. (For the first age, or where the window starts later than the age before, this says the
same as a unit found failed at `x`.) -/
noncomputable def gapRow (rows : List Row) (x : ℝ) : Row :=
  ⟨.failedBetween (max (ageBefore rows x) (chosen rows x).l) x, (chosen rows x).l, (chosen rows x).r, 1⟩

/-- One unit still running at the last age of failure, in the window of the unit chosen there; no row if that window ends there, or if no age of failure is known. -/
noncomputable def lastRow (rows : List Row) : List Row :=
  if h : (ages rows).Nonempty then
    if (((ages rows).max' h : ℝ) : WithTop ℝ) < (chosen rows ((ages rows).max' h)).r then
      [⟨.running ((ages rows).max' h), (chosen rows ((ages rows).max' h)).l, (chosen rows ((ages rows).max' h)).r, 1⟩] else []
  else []

/-- **The made-up rows**: a unit that failed in each gap, the tied failures but one at each age, a unit still running at the last age, and the other rows as they are. -/
noncomputable def madeUp (rows : List Row) : List Row :=
  (ages rows).toList.flatMap (fun x => gapRow rows x :: others rows x) ++ lastRow rows ++ noted rows

/-! ## What the definitions say -/

variable {rows : List Row} {x : ℝ}

lemma knownAge_iff {row : Row} : knownAge row = some x ↔ row.seen = .failedAt x := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [knownAge]

lemma knownAge_none {row : Row} : knownAge row = none ↔ ∀ x, row.seen ≠ .failedAt x := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [knownAge]

lemma mem_ages : x ∈ ages rows ↔ ∃ row ∈ rows, row.seen = .failedAt x := by
  simp [ages, knownAge_iff]

lemma mem_failedThere {row : Row} : row ∈ failedThere rows x ↔ row ∈ rows ∧ row.seen = .failedAt x := by
  simp [failedThere, knownAge_iff]

lemma mem_noted {row : Row} : row ∈ noted rows ↔ row ∈ rows ∧ ∀ x, row.seen ≠ .failedAt x := by
  simp [noted, knownAge_none]

/-- The chosen unit failed at `x`; no other unit that did came in earlier, and none that came in with it has a window that ends later. -/
theorem chosen_is (hx : x ∈ ages rows) : (chosen rows x ∈ rows ∧ (chosen rows x).seen = .failedAt x) ∧
    ∀ row ∈ rows, row.seen = .failedAt x → (chosen rows x).l < row.l ∨ (chosen rows x).l = row.l ∧ row.r ≤ (chosen rows x).r := by
  obtain ⟨row, hr, hs⟩ := mem_ages.mp hx
  have hm : row ∈ failedThere rows x := mem_failedThere.mpr ⟨hr, hs⟩
  obtain ⟨c, hc⟩ : ∃ c, (failedThere rows x).argmin cameIn = some c := by
    refine Option.ne_none_iff_exists'.mp fun e => ?_
    rw [List.argmin_eq_none] at e
    simp [e] at hm
  have e : chosen rows x = c := by rw [chosen, hc]; rfl
  rw [e]
  refine ⟨mem_failedThere.mp (List.argmin_mem hc), fun row' hr' hs' => ?_⟩
  have k := List.le_of_mem_argmin (mem_failedThere.mpr ⟨hr', hs'⟩) hc
  rcases Prod.Lex.le_iff.mp k with k | ⟨k1, k2⟩
  · exact Or.inl k
  · exact Or.inr ⟨k1, k2⟩

/-- `ageBefore` is 0 or an age of failure before `x`, and none lies between the two. -/
theorem ageBefore_is (hx : 0 < x) : (ageBefore rows x = 0 ∨ ageBefore rows x ∈ ages rows) ∧ ageBefore rows x < x ∧ 0 ≤ ageBefore rows x ∧
    ∀ y ∈ ages rows, y < x → y ≤ ageBefore rows x := by
  have hm := (insert 0 ((ages rows).filter (· < x))).max'_mem (Finset.insert_nonempty _ _)
  have hM := fun y => (insert 0 ((ages rows).filter (· < x))).le_max' y
  refine ⟨?_, ?_, hM 0 (Finset.mem_insert_self _ _), fun y hy hyx => hM y (Finset.mem_insert_of_mem (Finset.mem_filter.mpr ⟨hy, hyx⟩))⟩
  · rcases Finset.mem_insert.mp hm with h | h
    · exact Or.inl h
    · exact Or.inr (Finset.mem_filter.mp h).1
  · rcases Finset.mem_insert.mp hm with h | h
    · rw [ageBefore, h]; exact hx
    · exact (Finset.mem_filter.mp h).2

lemma chosen_window (h : Data rows) (hx : x ∈ ages rows) : 0 ≤ (chosen rows x).l ∧ (chosen rows x).l < x ∧ (x : WithTop ℝ) ≤ (chosen rows x).r ∧ 1 ≤ (chosen rows x).n := by
  obtain ⟨⟨hm, hs⟩, -⟩ := chosen_is hx
  obtain ⟨⟨-, hl, hk⟩, h1⟩ := h _ hm
  rw [hs] at hk
  exact ⟨hl, hk.1, hk.2, h1 ⟨x, hs⟩⟩

lemma failure_ages_pos (h : Data rows) (hx : x ∈ ages rows) : 0 < x := by
  obtain ⟨h1, h2, -⟩ := chosen_window h hx
  exact h1.trans_lt h2

lemma mem_others (h : Data rows) (hx : x ∈ ages rows) {row : Row} (hr : row ∈ others rows x) : row.Legal ∧ row.seen = .failedAt x := by
  rcases List.mem_append.mp hr with hr | hr
  · split_ifs at hr with h1
    · obtain rfl := List.mem_singleton.mp hr
      obtain ⟨⟨hm, hs⟩, -⟩ := chosen_is hx
      obtain ⟨⟨-, hl⟩, -⟩ := h _ hm
      exact ⟨⟨sub_pos.mpr h1, hl⟩, hs⟩
    · simp at hr
  · classical
    obtain ⟨hm, hs⟩ := mem_failedThere.mp (List.mem_of_mem_erase hr)
    exact ⟨(h row hm).1, hs⟩

lemma gapRow_legal (h : Data rows) (hx : x ∈ ages rows) : (gapRow rows x).Legal := by
  obtain ⟨h1, h2, h3, -⟩ := chosen_window h hx
  exact ⟨one_pos, h1, le_max_right _ _, max_lt (ageBefore_is (failure_ages_pos h hx)).2.1 h2, h3⟩

lemma lastRow_is {row : Row} (hr : row ∈ lastRow rows) : ∃ h : (ages rows).Nonempty, (((ages rows).max' h : ℝ) : WithTop ℝ) < (chosen rows ((ages rows).max' h)).r ∧
    row = ⟨.running ((ages rows).max' h), (chosen rows ((ages rows).max' h)).l, (chosen rows ((ages rows).max' h)).r, 1⟩ := by
  unfold lastRow at hr
  split_ifs at hr with h1 h2
  · exact ⟨h1, h2, List.mem_singleton.mp hr⟩
  all_goals simp at hr

lemma mem_madeUp {row : Row} : row ∈ madeUp rows ↔ (∃ x ∈ ages rows, row = gapRow rows x ∨ row ∈ others rows x) ∨ row ∈ lastRow rows ∨ row ∈ noted rows := by
  simp [madeUp]

/-- The made-up rows make sense. -/
theorem madeUp_legal (h : Data rows) : ∀ row ∈ madeUp rows, row.Legal := by
  intro row hr
  rcases mem_madeUp.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
  · exact gapRow_legal h hx
  · exact (mem_others h hx hr).1
  · obtain ⟨hn, hlt, rfl⟩ := lastRow_is hr
    obtain ⟨h1, h2, -⟩ := chosen_window h ((ages rows).max'_mem hn)
    exact ⟨one_pos, h1, h2.le, hlt⟩
  · exact (h row (mem_noted.mp hr).1).1

/-! ## (a) The measure is a likelihood -/

lemma logLik_of_append (rows₁ rows₂ : List Row) (a b : ℝ) : logLik (rows₁ ++ rows₂) a b = logLik rows₁ a b + logLik rows₂ a b := by
  simp [logLik]

lemma logLik_flatMap (s : Finset ℝ) (f : ℝ → List Row) (a b : ℝ) : logLik (s.toList.flatMap f) a b = ∑ x ∈ s, logLik (f x) a b := by
  rw [← Finset.sum_map_toList s]
  induction s.toList with
  | nil => simp [logLik]
  | cons x l ih => rw [List.flatMap_cons, logLik_of_append, ih, List.map_cons, List.sum_cons]

/-- **Theorem 6**, for any rows in any windows. The log of the product of spacings is the log-likelihood of the made-up rows, for every Weibull, and the made-up rows are
legal. So a theorem on the log-likelihood of every data set, in windows or not, holds of the spacings too. -/
theorem spacings_is_likelihood (h : Data rows) : (∀ row ∈ madeUp rows, row.Legal) ∧
    ∀ alpha beta, 0 < alpha → 0 < beta → logSpacings rows alpha beta = logLik (madeUp rows) alpha beta := by
  refine ⟨madeUp_legal h, fun a b ha hb => ?_⟩
  have one : ∀ row : Row, row.Legal → ∀ c, row.seenChance a b = c → row.n * log (c / between a b row.l row.r) = row.logLik a b := by
    rintro row hr c rfl
    rw [Row.logLik, ← log_div (Row.seenChance_pos hr ha hb).ne' (Row.windowChance_pos hr ha hb).ne']; rfl
  unfold logSpacings madeUp
  rw [logLik_of_append, logLik_of_append, logLik_flatMap]
  congr 2
  · refine Finset.sum_congr rfl fun x hx => ?_
    have e1 := one _ (gapRow_legal h hx) _ rfl
    rw [show (gapRow rows x).n = 1 from rfl, one_mul] at e1
    rw [logLik, List.map_cons, List.sum_cons, ← e1]
    refine congrArg₂ _ rfl (congrArg List.sum (List.map_congr_left fun row hr => ?_))
    obtain ⟨hl, hs⟩ := mem_others h hx hr
    exact one row hl _ (by rw [Row.seenChance, hs])
  · unfold lastRow
    split_ifs with h1 h2
    · have e1 := one ⟨.running ((ages rows).max' h1), (chosen rows ((ages rows).max' h1)).l, (chosen rows ((ages rows).max' h1)).r, 1⟩ (by
        obtain ⟨k1, k2, -⟩ := chosen_window h ((ages rows).max'_mem h1)
        exact ⟨one_pos, k1, k2.le, h2⟩) _ rfl
      rw [one_mul] at e1
      rw [logLik, List.map_singleton, List.sum_singleton, ← e1]; rfl
    all_goals simp [logLik]

/-! ## (b) Each factor but a tied failure is a chance -/

/-- A row that is not a failure at a known age adds at most 0: what is known of it has a chance of at most 1, given its window. -/
lemma logLik_le_zero {row : Row} (h : row.Legal) (hs : ∀ x, row.seen ≠ .failedAt x) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : row.logLik a b ≤ 0 := by
  refine (Row.le_most h ha hb le_rfl).trans (le_of_eq ?_)
  have h0 : row.exact = 0 := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => exact absurd rfl (hs x)
    | _ => rfl
  rw [Row.most, h0]; ring

/-- A made-up row is a tied failure, or it adds at most 0 to the measure, whatever the Weibull. -/
theorem madeUp_at_most (h : Data rows) {row : Row} (hr : row ∈ madeUp rows) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    (∃ x ∈ ages rows, row ∈ others rows x) ∨ row.logLik a b ≤ 0 := by
  have hl := madeUp_legal h row hr
  rcases mem_madeUp.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
  · exact Or.inr (logLik_le_zero hl (fun _ => by simp [gapRow]) ha hb)
  · exact Or.inl ⟨x, hx, hr⟩
  · obtain ⟨hn, hlt, rfl⟩ := lastRow_is hr
    exact Or.inr (logLik_le_zero hl (fun _ => by simp) ha hb)
  · exact Or.inr (logLik_le_zero hl (mem_noted.mp hr).2 ha hb)

lemma sum_nonpos' {l : List Row} {a b : ℝ} (h : ∀ row ∈ l, row.logLik a b ≤ 0) : logLik l a b ≤ 0 := by
  have := List.sum_le_sum (f := fun row : Row => row.logLik a b) (g := fun _ => (0 : ℝ)) h
  simpa [logLik] using this

/-- **The measure can only run off by a tie**: it is at most what the tied failures add. -/
theorem spacings_le_ties (h : Data rows) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logSpacings rows a b ≤ ∑ x ∈ ages rows, tied rows x a b := by
  have hl := madeUp_legal h
  rw [(spacings_is_likelihood h).2 a b ha hb, madeUp, logLik_of_append, logLik_of_append, logLik_flatMap]
  have k2 : logLik (lastRow rows) a b ≤ 0 := sum_nonpos' fun row hr => by
    obtain ⟨hn, hlt, e⟩ := lastRow_is hr
    exact logLik_le_zero (hl row (mem_madeUp.mpr (Or.inr (Or.inl hr)))) (fun _ => by simp [e]) ha hb
  have k3 : logLik (noted rows) a b ≤ 0 := sum_nonpos' fun row hr => logLik_le_zero (hl row (mem_madeUp.mpr (Or.inr (Or.inr hr)))) (mem_noted.mp hr).2 ha hb
  have k1 : ∑ x ∈ ages rows, logLik (gapRow rows x :: others rows x) a b ≤ ∑ x ∈ ages rows, tied rows x a b := by
    refine Finset.sum_le_sum fun x hx => ?_
    have e : tied rows x a b = logLik (others rows x) a b := congrArg List.sum (List.map_congr_left fun row hr => by
      obtain ⟨hr, hs⟩ := mem_others h hx hr
      rw [Row.logLik, ← log_div (Row.seenChance_pos hr ha hb).ne' (Row.windowChance_pos hr ha hb).ne', Row.windowChance, Row.seenChance, hs])
    have k := logLik_le_zero (gapRow_legal h hx) (fun _ => by simp [gapRow]) ha hb
    rw [e, logLik, List.map_cons, List.sum_cons]
    exact add_le_of_nonpos_left k
  linarith

/-- The failures at known ages are all at different ages: no two rows share one, and each is of one unit. -/
def NoTies (rows : List Row) : Prop := ∀ x ∈ ages rows, others rows x = []

/-- With no two failures at one known age the measure is the log of a chance: it is at most 0 for every Weibull. -/
theorem spacings_nonpos (h : Data rows) (ht : NoTies rows) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logSpacings rows a b ≤ 0 := by
  refine (spacings_le_ties h ha hb).trans (le_of_eq (Finset.sum_eq_zero fun x hx => ?_))
  rw [tied, ht x hx]; rfl

/-! ## (d) With windows: when there is a best Weibull -/

/-- `(alpha, beta)` is a *best answer* of a fit by spacings: no Weibull has a larger product of spacings. -/
def IsBestSpacings (rows : List Row) (alpha beta : ℝ) : Prop := 0 < alpha ∧ 0 < beta ∧ ∀ a b, 0 < a → 0 < b → logSpacings rows a b ≤ logSpacings rows alpha beta

/-- The best answers are those of the likelihood of the made-up rows. -/
theorem best_iff_madeUp (h : Data rows) (a b : ℝ) : IsBestSpacings rows a b ↔ IsBest (madeUp rows) a b := by
  have e := (spacings_is_likelihood h).2
  constructor
  · rintro ⟨ha, hb, k⟩
    exact ⟨ha, hb, fun a' b' ha' hb' => by rw [← e a' b' ha' hb', ← e a b ha hb]; exact k a' b' ha' hb'⟩
  · rintro ⟨ha, hb, k⟩
    exact ⟨ha, hb, fun a' b' ha' hb' => by rw [e a' b' ha' hb', e a b ha hb]; exact k a' b' ha' hb'⟩

/-- Near any Weibull the two are the same function: their peaks, slopes and curvatures are the same. -/
theorem spacings_near (h : Data rows) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    (fun p : ℝ × ℝ => logSpacings rows p.1 p.2) =ᶠ[𝓝 (a, b)] fun p => logLik (madeUp rows) p.1 p.2 := by
  filter_upwards [continuousAt_fst.eventually (lt_mem_nhds ha), continuousAt_snd.eventually (lt_mem_nhds hb)] with p h1 h2
  exact (spacings_is_likelihood h).2 _ _ h1 h2

/-- A *top* of the product of spacings: near it, in both parameters at once, no point is higher. -/
def IsTopSpacings (rows : List Row) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), logSpacings rows p.1 p.2 ≤ logSpacings rows alpha beta

/-- A *peak* of the product of spacings: near it every other point is lower. -/
def IsPeakSpacings (rows : List Row) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), p ≠ (alpha, beta) → logSpacings rows p.1 p.2 < logSpacings rows alpha beta

theorem top_iff_madeUp (h : Data rows) (a b : ℝ) : IsTopSpacings rows a b ↔ IsTop (madeUp rows) a b := by
  refine and_congr_right fun ha => and_congr_right fun hb => ?_
  have e := (spacings_is_likelihood h).2 a b ha hb
  exact eventually_congr ((spacings_near h ha hb).mono fun p hp => by simp only at hp; rw [hp, e])

theorem peak_iff_madeUp (h : Data rows) (a b : ℝ) : IsPeakSpacings rows a b ↔ IsPeak (madeUp rows) a b := by
  refine and_congr_right fun ha => and_congr_right fun hb => ?_
  have e := (spacings_is_likelihood h).2 a b ha hb
  exact eventually_congr ((spacings_near h ha hb).mono fun p hp => by simp only at hp; rw [hp, e])

lemma isBest_plain (rows : List Row) (a b : ℝ) : (∃ g, IsPHBest (plain rows) a b g) ↔ IsBest rows a b := by
  constructor
  · rintro ⟨g, ha, hb, k⟩
    exact ⟨ha, hb, fun a' b' ha' hb' => by have := k a' b' 0 ha' hb'; rwa [phLogLik_plain, phLogLik_plain] at this⟩
  · rintro ⟨ha, hb, k⟩
    exact ⟨0, ha, hb, fun a' b' g' ha' hb' => by rw [phLogLik_plain, phLogLik_plain]; exact k a' b' ha' hb'⟩

/-- One sample in windows: the likelihood has a best Weibull exactly if some Weibull is at least as likely as every limit of the three ways, and no one age explains every
row if some row is a failure at a known age. This is `ph_best_iff_reaches_every_limit` without covariates. -/
theorem sample_best_iff_reaches_every_limit (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) :
    (∃ a b, IsBest rows a b) ↔ (OneAgeExplains rows → ∀ row ∈ rows, ∀ x, row.seen ≠ .failedAt x) ∧
      ∃ a b, 0 < a ∧ 0 < b ∧ ∀ v, WayLimit (plain rows) v → v ≤ logLik rows a b := by
  have hl : ∀ r ∈ plain rows, r.row.Legal := by
    intro r hr
    obtain ⟨row, hm, rfl⟩ := List.mem_map.mp hr
    exact h row hm
  have hk : FullRank (plain rows) := by
    intro c kappa k
    obtain ⟨row, hm, hs⟩ := hs
    have := k ⟨row, 0⟩ (List.mem_map.mpr ⟨row, hm, rfl⟩) hs
    refine ⟨by simpa using this, funext fun i => i.elim0⟩
  have hr : RuleExplains (plain rows) ↔ OneAgeExplains rows := by
    constructor
    · rintro ⟨c, kappa, k⟩
      refine ⟨exp c, exp_pos c, fun row hm => ?_⟩
      have := k ⟨row, 0⟩ (List.mem_map.mpr ⟨row, hm, rfl⟩)
      simpa using this
    · rintro ⟨t, ht, k⟩
      refine ⟨log t, 0, fun r hr => ?_⟩
      obtain ⟨row, hm, rfl⟩ := List.mem_map.mp hr
      simpa [exp_log ht] using k row hm
  have key := ph_best_iff_reaches_every_limit hl hk
  have e1 : (∃ a b g, IsPHBest (plain rows) a b g) ↔ ∃ a b, IsBest rows a b :=
    exists_congr fun a => exists_congr fun b => isBest_plain rows a b
  rw [← e1, key, hr]
  refine and_congr (imp_congr_right fun _ => ?_) ?_
  · constructor
    · exact fun k row hm => k ⟨row, 0⟩ (List.mem_map.mpr ⟨row, hm, rfl⟩)
    · intro k r hr
      obtain ⟨row, hm, rfl⟩ := List.mem_map.mp hr
      exact k row hm
  · constructor
    · rintro ⟨a, b, g, ha, hb, k⟩
      exact ⟨a, b, ha, hb, fun v hv => by rw [← phLogLik_plain rows a b g]; exact k v hv⟩
    · rintro ⟨a, b, ha, hb, k⟩
      exact ⟨a, b, 0, ha, hb, fun v hv => by rw [phLogLik_plain]; exact k v hv⟩

/-- **When there is a best answer, with any rows and any windows.** Some made-up row says something. Then a Weibull has the largest product of spacings exactly if some Weibull's
product is at least as large as every limit that the likelihood of the made-up rows can run off to, and, where one age explains every made-up row, there is no tie. -/
theorem spacings_best_iff_reaches_every_limit (h : Data rows) (hs : ∃ row ∈ madeUp rows, row.Says) :
    (∃ a b, IsBestSpacings rows a b) ↔ (OneAgeExplains (madeUp rows) → NoTies rows) ∧
      ∃ a b, 0 < a ∧ 0 < b ∧ ∀ v, WayLimit (plain (madeUp rows)) v → v ≤ logSpacings rows a b := by
  have e : (∃ a b, IsBestSpacings rows a b) ↔ ∃ a b, IsBest (madeUp rows) a b := exists_congr fun a => exists_congr fun b => best_iff_madeUp h a b
  rw [e, sample_best_iff_reaches_every_limit (madeUp_legal h) hs]
  refine and_congr (imp_congr_right fun _ => ?_) (exists_congr fun a => exists_congr fun b => and_congr_right fun ha => and_congr_right fun hb => ?_)
  · constructor
    · intro k x hx
      refine List.eq_nil_iff_forall_not_mem.mpr fun row hr => ?_
      exact k row (mem_madeUp.mpr (Or.inl ⟨x, hx, Or.inr hr⟩)) x (mem_others h hx hr).2
    · intro k row hr y hy
      rcases mem_madeUp.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
      · simp [gapRow] at hy
      · rw [k x hx] at hr; simp at hr
      · obtain ⟨hn, hlt, rfl⟩ := lastRow_is hr
        simp at hy
      · exact (mem_noted.mp hr).2 y hy
  · rw [(spacings_is_likelihood h).2 a b ha hb]

/-- If no made-up row says anything, every Weibull has the same product of spacings: 1. -/
theorem all_same_if_none_says (h : Data rows) (hs : ∀ row ∈ madeUp rows, ¬row.Says) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logSpacings rows a b = 0 := by
  rw [(spacings_is_likelihood h).2 a b ha hb, logLik]
  refine List.sum_eq_zero fun y hy => ?_
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
  have hl := madeUp_legal h row hr
  have hs := hs row hr
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, -, hl⟩ := hl
  have e : (Row.seenChance a b ⟨seen, l, r, n⟩) = Row.windowChance a b ⟨seen, l, r, n⟩ := by
    cases seen with
    | failedAt x => exact absurd trivial hs
    | running x =>
      have : l = x := le_antisymm hl.1 (not_lt.mp hs)
      subst this; rfl
    | failedBy x =>
      have : (x : WithTop ℝ) = r := le_antisymm hl.2 (not_lt.mp hs)
      subst this; rfl
    | failedBetween p q =>
      obtain ⟨k1, k2⟩ := not_or.mp hs
      have e1 : l = p := le_antisymm hl.1 (not_lt.mp k1)
      have e2 : (q : WithTop ℝ) = r := le_antisymm hl.2.2 (not_lt.mp k2)
      subst e1 e2; rfl
  rw [Row.logLik, e, sub_self, mul_zero]

/-- When some made-up row says something: there is a tie, or some row of the data without a known age says something, or at some age of failure the window of the chosen unit
ends later or starts before the age of failure before it. -/
theorem says_iff (h : Data rows) : (∃ row ∈ madeUp rows, row.Says) ↔ ¬NoTies rows ∨ (∃ row ∈ rows, (∀ x, row.seen ≠ .failedAt x) ∧ row.Says) ∨
    ∃ x ∈ ages rows, (chosen rows x).l < ageBefore rows x ∨ (x : WithTop ℝ) < (chosen rows x).r := by
  constructor
  · rintro ⟨row, hr, hs⟩
    rcases mem_madeUp.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
    · refine Or.inr (Or.inr ⟨x, hx, ?_⟩)
      rcases hs with hs | hs
      · exact Or.inl ((lt_max_iff.mp hs).resolve_right (lt_irrefl _))
      · exact Or.inr hs
    · exact Or.inl fun k => by rw [k x hx] at hr; simp at hr
    · obtain ⟨hn, hlt, rfl⟩ := lastRow_is hr
      exact Or.inr (Or.inr ⟨_, (ages rows).max'_mem hn, Or.inr hlt⟩)
    · exact Or.inr (Or.inl ⟨row, (mem_noted.mp hr).1, (mem_noted.mp hr).2, hs⟩)
  · rintro (k | ⟨row, hr, h1, h2⟩ | ⟨x, hx, k⟩)
    · obtain ⟨x, hx, k⟩ : ∃ x ∈ ages rows, others rows x ≠ [] := by simpa [NoTies] using k
      obtain ⟨row, hr⟩ := List.exists_mem_of_ne_nil _ k
      exact ⟨row, mem_madeUp.mpr (Or.inl ⟨x, hx, Or.inr hr⟩), by rw [Row.Says, (mem_others h hx hr).2]; trivial⟩
    · exact ⟨row, mem_madeUp.mpr (Or.inr (Or.inr (mem_noted.mpr ⟨hr, h1⟩))), h2⟩
    · refine ⟨_, mem_madeUp.mpr (Or.inl ⟨x, hx, Or.inl rfl⟩), ?_⟩
      exact k.imp (fun k => lt_max_of_lt_left k) id

end Surpyval.MeasureSpacings

#print axioms Surpyval.MeasureSpacings.chosen_is
#print axioms Surpyval.MeasureSpacings.ageBefore_is
#print axioms Surpyval.MeasureSpacings.spacings_is_likelihood
#print axioms Surpyval.MeasureSpacings.madeUp_at_most
#print axioms Surpyval.MeasureSpacings.spacings_nonpos
#print axioms Surpyval.MeasureSpacings.best_iff_madeUp
#print axioms Surpyval.MeasureSpacings.peak_iff_madeUp
#print axioms Surpyval.MeasureSpacings.spacings_best_iff_reaches_every_limit
#print axioms Surpyval.MeasureSpacings.all_same_if_none_says
