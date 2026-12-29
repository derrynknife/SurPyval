import SurpyvalProofs.SolvedGompertzPieces
import SurpyvalProofs.SolvedManyPeaksWindows
import SurpyvalProofs.TruncatedGompertz

/-!
# The best limit of the page on windows is the number that Theorem 1 asks for

`docs/proofs/solved_gompertz.rst` takes `B^∞` from Theorem 16 (a) of the page on windows, `gompertz_limits` in `TruncatedGompertz.lean`. That is about rows on the line, all of which say something. `onAge` is a row of `Definitions.lean` as such a row, and
`limitOf rows` the number `gompTop` of the rows that say something.

* `limit_facts`: `R ≤ limitOf rows ≤ L`, and no value at a rate of 0 is above it. (Rows that say nothing add 0.)
* `gomp_solved`: Theorem 1 with that number, the package's ceilings on the pieces and beyond the lower end, and nothing assumed but (D).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzWindows

open SolvedManyPeaksWindows SolvedManyPeaksMethod SolvedManyPeaksRanges SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksPieces SolvedManyPeaksRows SolvedGompertzCurve SolvedGompertzDown SolvedGompertzRight SolvedGompertzPieces SolvedGompertzRate TruncatedDefinitions TruncatedMembers TruncatedGomp TruncatedGompLimits TruncatedGompertz
  TruncatedLimitsWhole TruncatedTouch

/-- An end that may be infinite. -/
noncomputable def far : WithTop ℝ → EReal
  | ⊤ => ⊤
  | (x : ℝ) => (x : EReal)

/-- A row of `Definitions.lean` as a row on the line, the ages as they are. -/
noncomputable def onAge (row : Row) : LineRow where
  seen := match row.seen with
    | .failedAt x => .at x
    | .running x => .within x (far row.r)
    | .failedBy x => .within row.l x
    | .failedBetween a b => .within a b
  l := row.l
  r := far row.r
  n := row.n

lemma far_le {a b : WithTop ℝ} : far a ≤ far b ↔ a ≤ b := by
  induction a <;> induction b <;> simp [far]
lemma far_lt {a b : WithTop ℝ} : far a < far b ↔ a < b := by
  induction a <;> induction b <;> simp [far]
lemma le_far {a : ℝ} {b : WithTop ℝ} : (a : EReal) ≤ far b ↔ (a : WithTop ℝ) ≤ b := far_le (a := (a : WithTop ℝ))
lemma lt_far {a : ℝ} {b : WithTop ℝ} : (a : EReal) < far b ↔ (a : WithTop ℝ) < b := far_lt (a := (a : WithTop ℝ))
lemma far_top {a : WithTop ℝ} : far a = ⊤ ↔ a = ⊤ := by induction a <;> simp [far]

lemma onAge_legal {row : Row} (h : row.Legal) : (onAge row).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, hk⟩ := h
  refine ⟨hn, ?_⟩
  cases seen with
  | failedAt x => exact ⟨EReal.coe_lt_coe_iff.mpr hk.1, le_far.mpr hk.2⟩
  | running x => exact ⟨EReal.coe_le_coe_iff.mpr hk.1, lt_far.mpr hk.2, le_rfl⟩
  | failedBy x => exact ⟨le_rfl, EReal.coe_lt_coe_iff.mpr hk.1, le_far.mpr hk.2⟩
  | failedBetween a b => exact ⟨EReal.coe_le_coe_iff.mpr hk.1, EReal.coe_lt_coe_iff.mpr hk.2.1, le_far.mpr hk.2.2⟩

lemma onAge_says {row : Row} (h : row.Says) : (onAge row).Says := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => trivial
  | running x => exact Or.inl (EReal.coe_lt_coe_iff.mpr h)
  | failedBy x => exact Or.inr (lt_far.mpr h)
  | failedBetween a b => exact h.imp EReal.coe_lt_coe_iff.mpr lt_far.mpr

lemma onAge_adds (b k : ℝ) (row : Row) : gompAdd b k (onAge row) = row.n * (log (row.gompSeen b k) - log (gompBetween b k row.l row.r)) := by
  have e : ∀ (p : ℝ) (q : WithTop ℝ), gompUpTo b k (far q) - gompUpTo b k (p : EReal) = gompBetween b k p q := fun p q => by
    induction q with
    | top => simp [far, gompBetween]
    | coe q => simp only [far, gompBetween, gompUpTo_coe]; ring
  obtain ⟨seen, l, r, n⟩ := row
  unfold gompAdd
  show n * (log (gompSeen b k _) - log (gompUpTo b k (far r) - gompUpTo b k (l : EReal))) = _
  rw [e]
  cases seen with
  | failedAt x => rfl
  | running x => simp only [onAge, gompSeen, Row.gompSeen, e]
  | failedBy x =>
    have := e l x
    simp only [far] at this
    simp only [onAge, gompSeen, Row.gompSeen, this]
  | failedBetween p q =>
    have := e p q
    simp only [far] at this
    simp only [onAge, gompSeen, Row.gompSeen, this]

lemma silent {row : Row} (h : row.Legal) (hs : ¬row.Says) (b k : ℝ) : row.n * (log (row.gompSeen b k) - log (gompBetween b k row.l row.r)) = 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, -, hk⟩ := h
  cases seen with
  | failedAt x => exact absurd trivial hs
  | running x =>
    obtain rfl : l = x := le_antisymm hk.1 (not_lt.mp hs)
    simp [Row.gompSeen]
  | failedBy x =>
    obtain rfl : r = x := le_antisymm (not_lt.mp hs) hk.2
    simp [Row.gompSeen]
  | failedBetween p q =>
    have hs := not_or.mp hs
    obtain rfl : l = p := le_antisymm hk.1 (not_lt.mp hs.1)
    obtain rfl : r = q := le_antisymm (not_lt.mp hs.2) hk.2.2
    simp [Row.gompSeen]

/-- They as data on the line. -/
noncomputable def lineOf (rows : List Row) (i : Fin (speaking rows).length) : LineRow := onAge ((speaking rows).get i)
/-- The best limit, `B^∞` of the page on windows. -/
noncomputable def limitOf (rows : List Row) : EReal := gompTop (lineOf rows)

variable {rows : List Row}

/-- A sum over the data on the line is one over the rows, if those that say nothing add 0. -/
lemma sum_line {F : Row → ℝ} (h0 : ∀ row ∈ rows, ¬row.Says → F row = 0) : ∑ i, F ((speaking rows).get i) = sumRows rows F := by
  rw [sum_get]; exact sum_speaking h0

lemma line_lik (h : ∀ row ∈ rows, row.Legal) (b k : ℝ) : gompLine (lineOf rows) b k = gompLogLik rows b k := by
  unfold gompLine lineOf
  simp only [onAge_adds]
  exact sum_line (F := fun row => row.n * (log (row.gompSeen b k) - log (gompBetween b k row.l row.r))) fun row hr hs => silent (h row hr) hs b k

lemma line_data (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : Data (lineOf rows) ∧ Aged (lineOf rows) := by
  refine ⟨⟨fun i => onAge_legal (h _ (from_rows i).1), fun i => onAge_says (from_rows i).2, ?_⟩, fun i => EReal.coe_nonneg.mpr (h _ (from_rows i).1).2.1⟩
  obtain ⟨row, hr, hs⟩ := apart_says hD
  obtain ⟨i, -⟩ := to_index hr hs
  exact ⟨i⟩

lemma onAge_starts (row : Row) : (onAge row).starts = (row.start : EReal) := by
  obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl
lemma onAge_stops (row : Row) : (onAge row).stops = far row.stop := by
  obtain ⟨seen, l, r, n⟩ := row; cases seen <;> rfl

/-- (D) is what Theorem 16 asks for: no single age explains the rows, or one is touched from both sides without an exact failure. -/
lemma line_no_time (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : NoTime (lineOf rows) := by
  classical
  obtain ⟨s, e, ⟨r1, m1, h1, h2⟩, ⟨r2, m2, h3, h4⟩, hh⟩ := hD
  obtain ⟨i, hi⟩ := to_index m1 (late_says (by rw [h1]; exact h2))
  obtain ⟨j, hj⟩ := to_index m2 (early_says (by rw [h3]; exact h4))
  have a1 : (s : EReal) ≤ lastStart (lineOf rows) := by
    refine le_trans (le_of_eq ?_) (le_iSup (fun i => insideStart (lineOf rows i)) i)
    unfold insideStart lineOf
    rw [hi, onAge_starts, h1, ite_eq_left (show (onAge r1).l < (s : EReal) from EReal.coe_lt_coe_iff.mpr h2)]
  have a2 : firstEnd (lineOf rows) ≤ (e : EReal) := by
    refine (iInf_le (fun i => insideEnd (lineOf rows i)) j).trans (le_of_eq ?_)
    unfold insideEnd lineOf
    rw [hj, onAge_stops, h3, ite_eq_left (show far (e : WithTop ℝ) < (onAge r2).r from far_lt.mpr h4)]; rfl
  rcases hh with c | ⟨rfl, k⟩
  · exact Or.inl ((a2.trans_lt (EReal.coe_lt_coe_iff.mpr c)).trans_le a1)
  · rcases (a2.trans a1).lt_or_eq with c | c
    · exact Or.inl c
    · refine Or.inr ⟨c, ?_⟩
      rintro ⟨i, y, hy⟩
      have ex := k _ (from_rows i).1
      unfold lineOf at hy
      generalize (speaking rows).get i = row at *
      obtain ⟨seen, l, r, n⟩ := row
      cases seen <;> simp [onAge, Row.exact] at hy ex

lemma found_iff {row : Row} (h : row.Legal) (hs : row.Says) : FoundRow (onAge row) ↔ Row.EntryGone row := by
  unfold FoundRow Row.EntryGone
  rw [onAge_starts]
  have e1 : ((row.start : EReal) = (onAge row).l) ↔ row.aliveAt = row.l := by rw [start_eq]; exact EReal.coe_eq_coe_iff
  have e2 : (onAge row).r = ⊤ ↔ row.r = ⊤ := far_top
  rw [e1, e2]
  refine and_congr_right fun a => ⟨fun b => ⟨b, ?_⟩, fun b => b.1⟩
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd a (ne_of_gt h.2.2.1)
  | running x => exact absurd a (ne_of_gt hs)
  | failedBy x => exact WithTop.coe_ne_top
  | failedBetween a b => exact WithTop.coe_ne_top

lemma run_iff {row : Row} : RunRow (onAge row) ↔ Row.StillThere row := by
  unfold RunRow Row.StillThere
  rw [onAge_starts, onAge_stops, start_eq, far_top]
  refine and_congr EReal.coe_lt_coe_iff ?_
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [Row.stop, Row.exact, Row.goneBy]

lemma gone_says {row : Row} (hg : Row.EntryGone row) : row.Says := by
  obtain ⟨h1, h2, h3⟩ := hg
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => trivial
  | running x => exact absurd h2 h3
  | failedBy x => obtain rfl : r = ⊤ := h2; exact WithTop.coe_lt_top _
  | failedBetween a b => obtain rfl : r = ⊤ := h2; exact Or.inr (WithTop.coe_lt_top _)

lemma there_says {row : Row} (hs : Row.StillThere row) : row.Says := late_says (by rw [start_eq]; exact hs.1)

/-- `R` of the page is one of the limits of Theorem 16, or minus infinity. -/
lemma entry_le (h : ∀ row ∈ rows, row.Legal) : entryLimit rows ≤ limitOf rows := by
  classical
  by_cases nr : EntryRuledOut rows
  · unfold entryLimit; rw [ite_eq_left nr]; exact bot_le
  have Dl : ∀ i, ((lineOf rows i).l : EReal) = (((speaking rows).get i).l : EReal) := fun i => rfl
  have both : ∀ c, BothAt (lineOf rows) c ↔ (∃ row ∈ rows, Row.EntryGone row ∧ row.l = c) ∧ ∃ row ∈ rows, Row.StillThere row ∧ row.l = c := fun c => by
    refine and_congr ⟨?_, ?_⟩ ⟨?_, ?_⟩
    · rintro ⟨i, h1, h2⟩
      exact ⟨_, (from_rows i).1, (found_iff (h _ (from_rows i).1) (from_rows i).2).mp h1, EReal.coe_eq_coe_iff.mp h2⟩
    · rintro ⟨row, hr, h1, h2⟩
      obtain ⟨i, rfl⟩ := to_index hr (gone_says h1)
      exact ⟨i, (found_iff (h _ hr) (gone_says h1)).mpr h1, EReal.coe_eq_coe_iff.mpr h2⟩
    · rintro ⟨i, h1, h2⟩
      exact ⟨_, (from_rows i).1, run_iff.mp h1, EReal.coe_eq_coe_iff.mp h2⟩
    · rintro ⟨row, hr, h1, h2⟩
      obtain ⟨i, rfl⟩ := to_index hr (there_says h1)
      exact ⟨i, run_iff.mpr h1, EReal.coe_eq_coe_iff.mpr h2⟩
  have allowed : EntryAllowed (lineOf rows) := by
    refine ⟨fun i hi => ?_, fun i j hi hj => ?_⟩
    · by_contra hc
      refine nr (Or.inl ⟨_, (from_rows i).1, ?_, ?_⟩)
      · unfold lineOf at hi; rw [onAge_starts, start_eq] at hi; exact EReal.coe_lt_coe_iff.mp hi
      · unfold lineOf at hc; rw [onAge_stops, far_top] at hc
        generalize (speaking rows).get i = row at *
        obtain ⟨seen, l, r, n⟩ := row
        cases seen with
        | failedAt x => exact Or.inl rfl
        | running x => exact Or.inr hc
        | failedBy x => exact Or.inr WithTop.coe_ne_top
        | failedBetween a b => exact Or.inr WithTop.coe_ne_top
    · by_contra hc
      exact nr (Or.inr ⟨_, (from_rows i).1, run_iff.mp hi, _, (from_rows j).1, (found_iff (h _ (from_rows j).1) (from_rows j).2).mp hj, EReal.coe_lt_coe_iff.mp (not_le.mp hc)⟩)
  have wF : ∀ c, foundAt (lineOf rows) c = goneAt rows c := fun c => by
    unfold foundAt goneAt
    rw [← sum_line (F := fun row => if Row.EntryGone row ∧ row.l = c then row.n else 0) fun row _ hs => ite_eq_right fun hh => hs (gone_says hh.1)]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : (FoundRow (lineOf rows i) ∧ (lineOf rows i).l = (c : EReal)) ↔ (Row.EntryGone ((speaking rows).get i) ∧ ((speaking rows).get i).l = c) :=
      and_congr (found_iff (h _ (from_rows i).1) (from_rows i).2) EReal.coe_eq_coe_iff
    simp only [this]; rfl
  have wR : ∀ c, runAt (lineOf rows) c = thereAt rows c := fun c => by
    unfold runAt thereAt
    rw [← sum_line (F := fun row => if Row.StillThere row ∧ row.l = c then row.n else 0) fun row hr hs => ite_eq_right fun hh => hs (there_says hh.1)]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : (RunRow (lineOf rows i) ∧ (lineOf rows i).l = (c : EReal)) ↔ (Row.StillThere ((speaking rows).get i) ∧ ((speaking rows).get i).l = c) := and_congr run_iff EReal.coe_eq_coe_iff
    simp only [this]; rfl
  refine le_sSup (Or.inr ⟨allowed, ?_⟩)
  unfold entryLimit
  rw [ite_eq_right nr]
  by_cases hc : ∃ c, (∃ row ∈ rows, Row.EntryGone row ∧ row.l = c) ∧ ∃ row ∈ rows, Row.StillThere row ∧ row.l = c
  · rw [dite_eq_left hc]
    exact Or.inr ⟨hc.choose, (both _).mpr hc.choose_spec, by rw [wF, wR]⟩
  · rw [dite_eq_right hc]
    exact Or.inl ⟨fun ⟨c, hh⟩ => hc ⟨c, (both c).mp hh⟩, rfl⟩

/-- **What Theorem 1 asks of the best limit**, by Theorem 16 (a) of the page on windows: `R` is not above it, nor is any value at a rate of 0, and it is not above `L`. -/
theorem limit_facts (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) : entryLimit rows ≤ limitOf rows ∧ (∀ b, (b, 0) ∈ gDomain rows → (gTwo rows (b, 0) : EReal) ≤ limitOf rows) ∧ ∀ L : ℝ, IsLUB (gValues rows) L → limitOf rows ≤ L := by
  obtain ⟨dat, aged⟩ := line_data h hD
  obtain ⟨⟨most, θ, -, lim⟩, -⟩ := gompertz_limits dat aged (line_no_time h hD)
  refine ⟨entry_le h, fun b hb => ?_, fun L hL => ?_⟩
  · have h0 : SolvedManyPeaksRows.openFound rows = 0 := hb.resolve_right (lt_irrefl _)
    have z : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) atTop (𝓝[>] 0) :=
      tendsto_nhdsWithin_iff.mpr ⟨tendsto_one_div_add_atTop_nhds_zero_nat, Eventually.of_forall fun k => by rw [mem_Ioi]; positivity⟩
    have t := (gomp_limit_at_zero h h0 b).comp z
    have m := most (fun k : ℕ => ⟨(b, 1 / ((k : ℝ) + 1)), by positivity⟩) (out_of_rate (z.mono_right nhdsWithin_le_nhds))
    have t2 : Tendsto (fun k : ℕ => (gompLine (lineOf rows) b (1 / ((k : ℝ) + 1)) : EReal)) atTop (𝓝 (gTwo rows (b, 0) : EReal)) := by
      simp only [line_lik h]; exact (continuous_coe_real_ereal.tendsto _).comp t
    rwa [t2.limsup_eq] at m
  · refine le_of_tendsto' lim fun k => ?_
    rw [line_lik h]
    exact EReal.coe_le_coe_iff.mpr (hL.1 ⟨_, _, (θ k).2, rfl⟩)

/-- **Theorem 1** of solved_gompertz.rst, nothing assumed but (D) and what the package does: `H` begins at `B^∞` or higher, the pieces have ceilings that do what Lemma 1 gives (`GPieceCeiling`; those of the package do, `gPieceCeiling_serves`), and beyond
the lower end is the least over a few ages `c`, the page's among them. The method stops for every `ε > 0`, and then `L - ε ≤ H ≤ L` and no Gompertz is above `H + ε`. -/
theorem gomp_solved (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {U : ℝ → ℝ → ℝ} (hU : GPieceCeiling rows U (limitOf rows)) (S : Finset ℝ) (hS : ∃ c ∈ S, LastEntry rows c) {L ε : ℝ} (hL : IsLUB (gValues rows) L) (hε : 0 < ε) :
    let E : ℝ → EReal := fun B => ⨅ c ∈ S, shownAt rows c B
    (¬∃ s : ℕ → State, SolvedGompertzMethod.Begins (gHighest rows) (limitOf rows) (s 0) ∧ ∀ n, SolvedGompertzMethod.Goes (gHighest rows) U (fun v => E (-v)) (gUpperCeiling rows) ε (s n) (s (n + 1))) ∧
      ∀ s t H, SolvedGompertzMethod.Begins (gHighest rows) (limitOf rows) s → Relation.ReflTransGen (SolvedGompertzMethod.Goes (gHighest rows) U (fun v => E (-v)) (gUpperCeiling rows) ε) s t →
        SolvedGompertzMethod.Looked (gHighest rows) t H → Stops U (fun v => E (-v)) (gUpperCeiling rows) ε t H → L - ε ≤ H ∧ H ≤ L ∧ ∀ b k, 0 < k → gompLogLik rows b k ≤ H + ε := by
  obtain ⟨f1, -, f3⟩ := limit_facts h hD
  exact ⟨gomp_ends h hD hU (few_serve h S hS) f1 hL (f3 L hL) hε, fun s t H hs hgo hlook hstop => gomp_right h hD hU (few_serve h S hS) f1 hL (f3 L hL) hε hs hgo hlook hstop⟩

/-- The package's ceilings on the pieces do what `gomp_solved` asks. -/
theorem package_serves (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {L top : ℝ} (hL : IsLUB (gValues rows) L) (htop : L ≤ top) :
    GPieceCeiling rows (fun x y => asReal top (gPieceCeiling rows (limitOf rows) x y)) (limitOf rows) := gPieceCeiling_serves h hD (limit_facts h hD).2.1 hL htop

end Surpyval.SolvedGompertzWindows

#print axioms Surpyval.SolvedGompertzWindows.limit_facts
#print axioms Surpyval.SolvedGompertzWindows.gomp_solved
#print axioms Surpyval.SolvedGompertzWindows.package_serves
