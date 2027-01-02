import SurpyvalProofs.MeasureSpacings
import SurpyvalProofs.FirstPageMembers

/-!
# The product of spacings of a Weibull without windows: when there is a best answer, that there is one peak only, the climb, and the fit in hand

Theorem 7 of `docs/proofs/other_measures.rst` for the Weibull, with units that failed in a range allowed. The data are rows of any kind, and no unit has a window.
Each theorem is one of the first page of proofs (`FirstPageFamilies.lean`), used on the made-up rows of `MeasureSpacings.lean`.

* `spacings_two_ages`: with failures at two different ages there is exactly one best Weibull, whatever else is in the data.
* `spacings_best_iff`: with failures at two different ages, two failures at one age, or a range that starts after the age 0, there is exactly one best Weibull if no one
  age explains every row of the data, and none if one does.
* `spacings_one_failure_iff`, `spacings_one_failure_exists_iff`, `spacings_line`: with one failure at a known age or none, and otherwise only units found failed and
  units still running, there is exactly one best Weibull if no one age explains every row and the mean log age of the failure and the units found failed is above that of
  the failure and the units still running. If all are at one age, there is a whole line of best Weibulls. Otherwise there is none.
* `spacings_only_peak`: there is no other peak. `spacings_climb`, `spacings_climb_one_failure`: a climb reaches the best. `spacings_gap`: how far a fit is from the best at
  most.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureSpacings

open FirstPageLaw FirstPageRows FirstPageExists FirstPageLooked FirstPageClimb FirstPageCeiling FirstPageFamilies FirstPageMembers

/-! ## Rows without a window, on the first page -/

/-- The rows as those of the first page. -/
def asUnits (rows : List Row) : List Units := rows.map fun row => ⟨row.seen, row.n⟩

/-- The chance to have failed by the age `x`, and the density, of the Weibull `θ = (alpha, beta)`. -/
noncomputable def weibF (θ : ℝ × ℝ) (x : ℝ) : ℝ := 1 - surv θ.1 θ.2 x
/-- The density. -/
noncomputable def weibf (θ : ℝ × ℝ) (x : ℝ) : ℝ := dens θ.1 θ.2 x

lemma member : Family smallest .log scales ofScale toScale weibF weibf := weibull_member

variable {rows : List Row}

lemma asUnits_legal (h : ∀ row ∈ rows, row.Legal) (hw : ∀ row ∈ rows, row.NoWindow) : ∀ u ∈ asUnits rows, u.Legal .log := by
  intro u hu
  obtain ⟨⟨seen, l, r, n⟩, hr, rfl⟩ := List.mem_map.mp hu
  obtain ⟨hn, -, hl⟩ := h _ hr
  obtain ⟨rfl, -⟩ : l = 0 ∧ r = ⊤ := hw _ hr
  refine ⟨hn, ?_⟩
  cases seen with
  | failedAt x => exact hl.1
  | running x => exact hl.1
  | failedBy x => exact hl.1
  | failedBetween a b => exact ⟨hl.1, hl.2.1⟩

lemma lik_asUnits (hw : ∀ row ∈ rows, row.NoWindow) {θ : ℝ × ℝ} (hθ : θ ∈ scales) :
    FirstPageFamilies.lik weibF weibf (asUnits rows) θ = logLik rows θ.1 θ.2 := by
  unfold FirstPageFamilies.lik asUnits logLik
  rw [List.map_map]
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw _ hr
  have e0 := surv_zero (alpha := θ.1) hθ.2
  have e1 : between θ.1 θ.2 0 ⊤ = 1 := e0
  simp only [Function.comp, Row.logLik, Row.windowChance, e1, log_one, sub_zero]
  cases seen <;> simp [LS.seenChance, Row.seenChance, weibF, weibf, between, e0]

lemma oneAge_iff (h : ∀ row ∈ rows, row.Legal) (hw : ∀ row ∈ rows, row.NoWindow) : OneAge .log (asUnits rows) ↔ OneAgeExplains rows := by
  refine exists_congr fun t => and_congr_right fun ht => ?_
  have ht : 0 < t := ht
  unfold asUnits
  rw [List.forall_mem_map]
  refine forall₂_congr fun row hr => ?_
  obtain ⟨-, -, hl⟩ := h row hr
  obtain ⟨h1, h2⟩ := hw row hr
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h1 h2; subst h1 h2
  cases seen with
  | failedAt x => simp [Units.ExplainedBy, Row.ExplainedBy, le_antisymm_iff]
  | running x =>
    have : 0 ≤ x := hl.1
    simp only [Units.ExplainedBy, Row.ExplainedBy]
    exact ⟨fun k _ => k, fun k => this.eq_or_lt.elim (fun e => e ▸ ht.le) k⟩
  | failedBy x => simp [Units.ExplainedBy, Row.ExplainedBy]
  | failedBetween a b =>
    have : 0 ≤ a := hl.1
    simp only [Units.ExplainedBy, Row.ExplainedBy, WithTop.coe_lt_top, forall_const]
    exact and_congr_left fun _ => ⟨fun k _ => k, fun k => this.eq_or_lt.elim (fun e => e ▸ ht.le) k⟩

/-! ## The made-up rows without a window -/

variable {x : ℝ}

lemma chosen_noWindow (hw : ∀ row ∈ rows, row.NoWindow) (hx : x ∈ ages rows) : (chosen rows x).NoWindow := hw _ (chosen_is hx).1.1

lemma madeUp_noWindow (hw : ∀ row ∈ rows, row.NoWindow) : ∀ row ∈ madeUp rows, row.NoWindow := by
  intro row hr
  rcases mem_madeUp.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
  · exact chosen_noWindow hw hx
  · rcases List.mem_append.mp hr with hr | hr
    · split_ifs at hr with h1
      · obtain rfl := List.mem_singleton.mp hr
        exact chosen_noWindow hw hx
      · simp at hr
    · classical
      exact hw row (mem_failedThere.mp (List.mem_of_mem_erase hr)).1
  · obtain ⟨hn, hlt, rfl⟩ := lastRow_is hr
    exact chosen_noWindow hw ((ages rows).max'_mem hn)
  · exact hw row (mem_noted.mp hr).1

lemma gapRow_plain (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (hx : x ∈ ages rows) : gapRow rows x = ⟨.failedBetween (ageBefore rows x) x, 0, ⊤, 1⟩ := by
  obtain ⟨h1, h2⟩ := chosen_noWindow hw hx
  rw [gapRow, h1, h2, max_eq_left (ageBefore_is (failure_ages_pos h hx)).2.2.1]

lemma lastRow_plain (hw : ∀ row ∈ rows, row.NoWindow) (hn : (ages rows).Nonempty) : lastRow rows = [⟨.running ((ages rows).max' hn), 0, ⊤, 1⟩] := by
  obtain ⟨h1, h2⟩ := chosen_noWindow hw ((ages rows).max'_mem hn)
  rw [lastRow, dite_eq_left hn, h1, h2, ite_eq_left (WithTop.coe_lt_top _)]

/-- An age explains the made-up rows exactly if it explains the data. -/
theorem explains_madeUp (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) : OneAgeExplains (madeUp rows) ↔ OneAgeExplains rows := by
  refine exists_congr fun t => and_congr_right fun ht => ⟨fun k row hr => ?_, fun k row hr => ?_⟩
  · rcases e : knownAge row with _ | x
    · exact k row (mem_madeUp.mpr (Or.inr (Or.inr (mem_noted.mpr ⟨hr, knownAge_none.mp e⟩))))
    · have hs := knownAge_iff.mp e
      have hx : x ∈ ages rows := mem_ages.mpr ⟨row, hr, hs⟩
      have k1 := k _ (mem_madeUp.mpr (Or.inl ⟨x, hx, Or.inl rfl⟩))
      rw [gapRow_plain h hw hx] at k1
      have k2 := k ⟨.running ((ages rows).max' ⟨x, hx⟩), 0, ⊤, 1⟩ (mem_madeUp.mpr (Or.inr (Or.inl (by rw [lastRow_plain hw ⟨x, hx⟩]; exact List.mem_singleton.mpr rfl))))
      have hM := (ages rows).le_max' x hx
      have k3 : x ≤ t := hM.trans (k2 ((failure_ages_pos h hx).trans_le hM))
      rw [Row.ExplainedBy, hs]
      exact ⟨k3, fun _ => k1.2 (WithTop.coe_lt_top _)⟩
  · have one : ∀ x ∈ ages rows, x = t := by
      intro x hx
      obtain ⟨row, hr, hs⟩ := mem_ages.mp hx
      have k1 := k row hr
      rw [Row.ExplainedBy, hs, (hw row hr).2] at k1
      exact le_antisymm k1.1 (k1.2 (WithTop.coe_lt_top _))
    rcases mem_madeUp.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
    · obtain ⟨-, b1, -⟩ := ageBefore_is (rows := rows) (failure_ages_pos h hx)
      rw [gapRow_plain h hw hx]
      have := one x hx
      subst this
      exact ⟨fun _ => b1.le, fun _ => le_rfl⟩
    · have := one x hx
      subst this
      rw [Row.ExplainedBy, (mem_others h hx hr).2]
      exact ⟨le_rfl, fun _ => le_rfl⟩
    · obtain ⟨hn, hlt, rfl⟩ := lastRow_is hr
      exact fun _ => (one _ ((ages rows).max'_mem hn)).le
    · exact k row (mem_noted.mp hr).1

/-- **The measure of the page.** Without windows the log of the product of spacings is the sum of `log {F(x_j) - F(x_{j-1})}` over the ages of failure, `log {1 - F(x_k)}`,
`(n_j - 1) log f(x_j)` with the number `n_j` of the failures at `x_j`, and what the other rows add to the log-likelihood. -/
theorem spacings_plain (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) {a b : ℝ} (hb : 0 < b) : logSpacings rows a b =
    ∑ x ∈ ages rows, (log (weibF (a, b) x - weibF (a, b) (ageBefore rows x)) + (((failedThere rows x).map Row.n).sum - 1) * log (dens a b x)) +
      (if hn : (ages rows).Nonempty then log (1 - weibF (a, b) ((ages rows).max' hn)) else 0) + logLik (noted rows) a b := by
  have win : ∀ x ∈ ages rows, between a b (chosen rows x).l (chosen rows x).r = 1 := fun x hx => by
    obtain ⟨h1, h2⟩ := chosen_noWindow hw hx
    rw [h1, h2, window_from_zero hb]
  unfold logSpacings
  congr 2
  · refine Finset.sum_congr rfl fun x hx => ?_
    obtain ⟨h1, h2⟩ := chosen_noWindow hw hx
    congr 1
    · rw [gapBefore, win x hx, div_one, h1, max_eq_left (ageBefore_is (failure_ages_pos h hx)).2.2.1]
      simp only [between, weibF]; congr 1; ring
    · have e : tied rows x a b = ((others rows x).map fun row => row.n * log (dens a b x)).sum := by
        refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
        have hwr : row.NoWindow := madeUp_noWindow hw row (mem_madeUp.mpr (Or.inl ⟨x, hx, Or.inr hr⟩))
        rw [hwr.1, hwr.2, window_from_zero hb, div_one]
      classical
      have p1 := ((List.perm_cons_erase (mem_failedThere.mpr (chosen_is hx).1)).map Row.n).sum_eq
      rw [List.map_cons, List.sum_cons] at p1
      have n1 := (chosen_window h hx).2.2.2
      rw [e, List.sum_map_mul_right, p1, others, List.map_append, List.sum_append]
      congr 1
      split_ifs with k
      · simp only [List.map_singleton, List.sum_singleton]; ring
      · rw [le_antisymm (not_lt.mp k) n1]; simp
  · split_ifs with hn k
    · obtain ⟨h1, h2⟩ := chosen_noWindow hw ((ages rows).max'_mem hn)
      rw [gapAfter, win _ ((ages rows).max'_mem hn), div_one, h2]
      simp only [between, weibF]; congr 1; ring
    · obtain ⟨h1, h2⟩ := chosen_noWindow hw ((ages rows).max'_mem hn)
      rw [h2] at k
      exact absurd (WithTop.coe_lt_top _) k
    · rfl

/-! ## What the data can be -/

/-- Failures at two different ages, two or more failures at one age, or a unit that failed in a range that starts after the age 0. -/
def Enough (rows : List Row) : Prop := (∃ x ∈ ages rows, ∃ y ∈ ages rows, x < y) ∨ ¬NoTies rows ∨ ∃ row ∈ rows, ∃ a b, row.seen = .failedBetween a b ∧ 0 < a

lemma enough_twoEnds (h : Data rows) (he : Enough rows) : ∃ row ∈ madeUp rows, row.TwoEnds := by
  rcases he with ⟨x, hx, y, hy, hxy⟩ | k | ⟨row, hr, a, b, hs, ha⟩
  · refine ⟨gapRow rows y, mem_madeUp.mpr (Or.inl ⟨y, hy, Or.inl rfl⟩), Or.inr ⟨_, _, rfl, lt_max_of_lt_left ?_⟩⟩
    exact (failure_ages_pos h hx).trans_le ((ageBefore_is (failure_ages_pos h hy)).2.2.2 x hx hxy)
  · obtain ⟨x, hx, k⟩ : ∃ x ∈ ages rows, others rows x ≠ [] := by simpa [NoTies] using k
    obtain ⟨row, hr⟩ := List.exists_mem_of_ne_nil _ k
    exact ⟨row, mem_madeUp.mpr (Or.inl ⟨x, hx, Or.inr hr⟩), Or.inl ⟨x, (mem_others h hx hr).2⟩⟩
  · exact ⟨row, mem_madeUp.mpr (Or.inr (Or.inr (mem_noted.mpr ⟨hr, by simp [hs]⟩))), Or.inr ⟨a, b, hs, ha⟩⟩

lemma twoEnds_asUnits {l : List Row} (h2 : ∃ row ∈ l, row.TwoEnds) : ∃ u ∈ asUnits l, u.TwoEnds .log := by
  obtain ⟨row, hr, h2⟩ := h2
  refine ⟨_, List.mem_map.mpr ⟨row, hr, rfl⟩, ?_⟩
  obtain ⟨seen, l, r, n⟩ := row
  rcases h2 with ⟨x, hs⟩ | ⟨a, b, hs, ha⟩ <;> simp only at hs <;> subst hs
  · exact trivial
  · exact ha

/-- Best answers, one way of saying it and the other. -/
lemma isBest_iff_scales (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (θ : ℝ × ℝ) : IsBestSpacings rows θ.1 θ.2 ↔
    θ ∈ scales ∧ ∀ θ' ∈ scales, FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows)) θ' ≤ FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows)) θ := by
  have e : ∀ θ ∈ scales, FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows)) θ = logSpacings rows θ.1 θ.2 := fun θ hθ => by
    rw [lik_asUnits (madeUp_noWindow hw) hθ, (spacings_is_likelihood h).2 _ _ hθ.1 hθ.2]
  constructor
  · rintro ⟨h1, h2, k⟩
    exact ⟨⟨h1, h2⟩, fun θ' hθ' => by rw [e θ ⟨h1, h2⟩, e θ' hθ']; exact k _ _ hθ'.1 hθ'.2⟩
  · rintro ⟨hθ, k⟩
    refine ⟨hθ.1, hθ.2, fun a b ha hb => ?_⟩
    have := k (a, b) ⟨ha, hb⟩
    rwa [e θ hθ, e (a, b) ⟨ha, hb⟩] at this

/-- **Theorem 7, cases 1 and 2**, for the Weibull, with ranges allowed: with failures at two different ages, two failures at one age, or a range that starts after the age 0,
there is exactly one best Weibull if no one age explains every row of the data, and otherwise none. -/
theorem spacings_best_iff (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : Enough rows) :
    ((∃! θ : ℝ × ℝ, IsBestSpacings rows θ.1 θ.2) ↔ ¬OneAgeExplains rows) ∧ ((∃ a b, IsBestSpacings rows a b) ↔ ¬OneAgeExplains rows) := by
  have hl := asUnits_legal (madeUp_legal h) (madeUp_noWindow hw)
  have h2 := twoEnds_asUnits (enough_twoEnds h he)
  have e := isBest_iff_scales h hw
  have hone : ¬OneAge .log (asUnits (madeUp rows)) ↔ ¬OneAgeExplains rows := by rw [oneAge_iff (madeUp_legal h) (madeUp_noWindow hw), explains_madeUp h hw]
  constructor
  · rw [← hone, ← family_best_iff member hl h2]
    exact existsUnique_congr e
  · rw [← hone, ← family_best_exists_iff member hl h2]
    constructor
    · rintro ⟨a, b, k⟩
      obtain ⟨k1, k2⟩ := (e (a, b)).mp k
      exact ⟨(a, b), k1, k2⟩
    · rintro ⟨θ, k1, k2⟩
      exact ⟨θ.1, θ.2, (e θ).mpr ⟨k1, k2⟩⟩

/-- **Theorem 7, case 1**: with failures at two different ages there is exactly one best Weibull, whatever else is in the data. -/
theorem spacings_two_ages (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (h2 : ∃ x ∈ ages rows, ∃ y ∈ ages rows, x < y) :
    ∃! θ : ℝ × ℝ, IsBestSpacings rows θ.1 θ.2 := by
  refine (spacings_best_iff h hw (Or.inl h2)).1.mpr ?_
  rintro ⟨t, ht, k⟩
  obtain ⟨x, hx, y, hy, hxy⟩ := h2
  have one : ∀ x ∈ ages rows, x = t := by
    intro x hx
    obtain ⟨row, hr, hs⟩ := mem_ages.mp hx
    have k1 := k row hr
    rw [Row.ExplainedBy, hs, (hw row hr).2] at k1
    exact le_antisymm k1.1 (k1.2 (WithTop.coe_lt_top _))
  exact hxy.ne ((one x hx).trans (one y hy).symm)

end Surpyval.MeasureSpacings

#print axioms Surpyval.MeasureSpacings.spacings_plain
#print axioms Surpyval.MeasureSpacings.spacings_best_iff
#print axioms Surpyval.MeasureSpacings.spacings_two_ages
