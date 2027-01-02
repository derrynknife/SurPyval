import SurpyvalProofs.MeasureSpacingsBest

/-!
# The product of spacings of a Weibull with one failure at a known age, or none

Theorem 7, case 3, of `docs/proofs/other_measures.rst`, for the Weibull. No unit has a window, one failure at the most has a known age, and of any other unit it is known
only that it was still running at an age or was found failed at one (`¬Enough`). See the head of `MeasureSpacingsBest.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureSpacings

open FirstPageMembers

variable {rows : List Row} {x : ℝ}

/-! ## The means -/

/-- The weight of a row among those that failed: the failure at a known age and the units found failed. (A range from the age 0 says the same as found failed at its end.) -/
def countsFailed (row : Row) : ℝ :=
  match row.seen with
  | .running _ => 0
  | _ => row.n

/-- The weight of a row among those that ran: the failure at a known age and the units still running. One that was running at the age 0 says nothing and does not count. -/
noncomputable def countsRan (row : Row) : ℝ :=
  match row.seen with
  | .failedAt _ => row.n
  | .running x => if 0 < x then row.n else 0
  | _ => 0

/-- `ū`: the mean log age of the failure and the units found failed. -/
noncomputable def meanLogFailed (rows : List Row) : ℝ := (rows.map fun row => countsFailed row * log row.last).sum / (rows.map countsFailed).sum

/-- `v̄`: the mean log age of the failure and the units still running. -/
noncomputable def meanLogRan (rows : List Row) : ℝ := (rows.map fun row => countsRan row * log row.last).sum / (rows.map countsRan).sum

/-- Without two ages of failure, without a tie, and without a range that starts after the age 0, a row without a known age is only found failed or still running. -/
lemma onlyCensored (h : Data rows) (he : ¬Enough rows) : ∀ row ∈ noted rows, row.OnlyCensored := by
  intro row hr
  obtain ⟨hr, hs⟩ := mem_noted.mp hr
  obtain ⟨-, h0, hl⟩ := (h row hr).1
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd rfl (hs x)
  | running x => trivial
  | failedBy x => trivial
  | failedBetween a b =>
    refine le_antisymm (not_lt.mp fun ha => he (Or.inr (Or.inr ⟨_, hr, a, b, rfl, ha⟩))) ?_
    exact le_trans h0 hl.1

/-- The data and the made-up rows in this case: no failure at a known age, or one. -/
lemma two_shapes (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) :
    (ages rows = ∅ ∧ rows.Perm (noted rows) ∧ madeUp rows = noted rows) ∨
    ∃ x, 0 < x ∧ ages rows = {x} ∧ rows.Perm (⟨.failedAt x, 0, ⊤, 1⟩ :: noted rows) ∧
      madeUp rows = ⟨.failedBetween 0 x, 0, ⊤, 1⟩ :: ⟨.running x, 0, ⊤, 1⟩ :: noted rows := by
  classical
  have split : rows.Perm ((rows.filter fun row => !decide (knownAge row = none)) ++ noted rows) := by
    refine (List.perm_append_comm.trans ?_).symm
    exact List.filter_append_perm (fun row => decide (knownAge row = none)) rows
  rcases (ages rows).eq_empty_or_nonempty with e | ⟨x, hx⟩
  · left
    have e1 : (rows.filter fun row => !decide (knownAge row = none)) = [] := by
      refine List.filter_eq_nil_iff.mpr fun row hr => ?_
      rcases k : knownAge row with _ | x
      · simp
      · have : x ∈ ages rows := mem_ages.mpr ⟨row, hr, knownAge_iff.mp k⟩
        rw [e] at this; simp at this
    rw [e1, List.nil_append] at split
    refine ⟨e, split, ?_⟩
    simp [madeUp, lastRow, e]
  · right
    obtain ⟨he1, he2⟩ := not_or.mp he
    obtain ⟨he2, -⟩ := not_or.mp he2
    have he2 : NoTies rows := not_not.mp he2
    have x0 := failure_ages_pos h hx
    have only : ages rows = {x} := by
      refine Finset.eq_singleton_iff_unique_mem.mpr ⟨hx, fun y hy => ?_⟩
      rcases lt_trichotomy x y with k | k | k
      · exact absurd ⟨x, hx, y, hy, k⟩ he1
      · exact k.symm
      · exact absurd ⟨y, hy, x, hx, k⟩ he1
    have hn : (ages rows).Nonempty := ⟨x, hx⟩
    have hM : (ages rows).max' hn = x := by simp [only]
    -- the only failure
    have eo : others rows x = [] := he2 x hx
    obtain ⟨⟨c1, c2⟩, -⟩ := chosen_is hx
    obtain ⟨w1, w2⟩ := chosen_noWindow hw hx
    have n1 := (chosen_window h hx).2.2.2
    unfold others at eo
    obtain ⟨o1, o2⟩ := List.append_eq_nil_iff.mp eo
    have n2 : (chosen rows x).n = 1 := le_antisymm (not_lt.mp fun k => by simp [k] at o1) n1
    have ec : chosen rows x = ⟨.failedAt x, 0, ⊤, 1⟩ := by
      cases hc : chosen rows x with
      | mk seen l r n => rw [hc] at c2 w1 w2 n2; simp only at c2 w1 w2 n2; rw [c2, w1, w2, n2]
    have p1 : (failedThere rows x).Perm [⟨.failedAt x, 0, ⊤, 1⟩] := by
      have := List.perm_cons_erase (mem_failedThere.mpr ⟨c1, c2⟩)
      rwa [o2, ec] at this
    have e1 : (rows.filter fun row => !decide (knownAge row = none)) = failedThere rows x := by
      refine List.filter_congr fun row hr => ?_
      rcases k : knownAge row with _ | y
      · simp
      · have : y ∈ ages rows := mem_ages.mpr ⟨row, hr, knownAge_iff.mp k⟩
        rw [only, Finset.mem_singleton] at this
        simp [this]
    refine ⟨x, x0, only, ?_, ?_⟩
    · rw [e1] at split
      exact split.trans (p1.append_right _)
    · have b0 : ageBefore rows x = 0 := by
        obtain ⟨k1, k2, -⟩ := ageBefore_is (rows := rows) x0
        refine k1.resolve_right fun k => ?_
        rw [only, Finset.mem_singleton] at k
        exact k2.ne k
      have l1 := lastRow_plain hw hn
      rw [hM] at l1
      have g1 := gapRow_plain h hw hx
      rw [b0] at g1
      rw [madeUp, l1, only, Finset.toList_singleton, List.flatMap_singleton, g1, he2 x hx]
      rfl

lemma noted_weights {row : Row} (hr : row ∈ noted rows) : row.found = countsFailed row ∧ row.alive = countsRan row := by
  obtain ⟨seen, l, r, n⟩ := row
  have hs := (mem_noted.mp hr).2
  cases seen with
  | failedAt x => exact absurd rfl (hs x)
  | _ => exact ⟨rfl, rfl⟩

/-- A sum over the made-up rows of a number for each age, by the weights found failed or still running, is the sum over the data by theirs. -/
lemma sums_madeUp (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) (g : ℝ → ℝ) :
    ((madeUp rows).map fun row => row.found * g row.last).sum = (rows.map fun row => countsFailed row * g row.last).sum ∧
    ((madeUp rows).map fun row => row.alive * g row.last).sum = (rows.map fun row => countsRan row * g row.last).sum := by
  have n1 : ((noted rows).map fun row => row.found * g row.last) = (noted rows).map fun row => countsFailed row * g row.last :=
    List.map_congr_left fun row hr => by rw [(noted_weights hr).1]
  have n2 : ((noted rows).map fun row => row.alive * g row.last) = (noted rows).map fun row => countsRan row * g row.last :=
    List.map_congr_left fun row hr => by rw [(noted_weights hr).2]
  rcases two_shapes h hw he with ⟨-, p, e⟩ | ⟨x, x0, -, p, e⟩
  · rw [e, (p.map _).sum_eq, (p.map _).sum_eq, n1, n2]
    exact ⟨rfl, rfl⟩
  · rw [e, (p.map _).sum_eq, (p.map _).sum_eq]
    simp only [List.map_cons, List.sum_cons, n1, n2]
    simp [Row.found, Row.alive, Row.last, countsFailed, countsRan, x0]

lemma weights_madeUp (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) :
    ((madeUp rows).map Row.found).sum = (rows.map countsFailed).sum ∧ ((madeUp rows).map Row.alive).sum = (rows.map countsRan).sum := by
  have := sums_madeUp h hw he fun _ => 1
  simpa using this

lemma means_madeUp (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) :
    meanLogFound (madeUp rows) = meanLogFailed rows ∧ meanLogAlive (madeUp rows) = meanLogRan rows := by
  obtain ⟨e1, e2⟩ := sums_madeUp h hw he log
  obtain ⟨e3, e4⟩ := weights_madeUp h hw he
  rw [meanLogFound, meanLogAlive, e1, e2, e3, e4]
  exact ⟨rfl, rfl⟩

lemma madeUp_onlyCensored (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) : ∀ row ∈ madeUp rows, row.OnlyCensored := by
  intro row hr
  have k := onlyCensored h he
  rcases two_shapes h hw he with ⟨-, -, e⟩ | ⟨x, x0, -, -, e⟩ <;> rw [e] at hr
  · exact k row hr
  · rcases List.mem_cons.mp hr with rfl | hr
    · rfl
    rcases List.mem_cons.mp hr with rfl | hr
    · trivial
    · exact k row hr

/-! ## Case 3 -/

/-- **Theorem 7, case 3**, for the Weibull: one failure at a known age, or none, and otherwise only units found failed and units still running. There is exactly one best
Weibull if no one age explains every row, and the mean log age of the failure and the units found failed is above that of the failure and the units still running; and
otherwise there is not exactly one. -/
theorem spacings_one_failure_iff (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) :
    (∃! θ : ℝ × ℝ, IsBestSpacings rows θ.1 θ.2) ↔ ¬OneAgeExplains rows ∧ meanLogRan rows < meanLogFailed rows := by
  have hl := asUnits_legal (madeUp_legal h) (madeUp_noWindow hw)
  obtain ⟨e1, e2⟩ := means_madeUp h hw he
  rw [← explains_madeUp h hw, ← e1, ← e2, ← best_iff_only_censored (madeUp_legal h) (madeUp_noWindow hw) (madeUp_onlyCensored h hw he)]
  exact existsUnique_congr fun θ => best_iff_madeUp h _ _

/-- The ages in the data are not all one: two rows end at different ages above 0. -/
def TwoEndAges (rows : List Row) : Prop := ∃ e e' : ℝ, e ≠ e' ∧ (∃ row ∈ rows, row.HasEnd e) ∧ ∃ row ∈ rows, row.HasEnd e'

lemma hasEnd_madeUp {e : ℝ} (k : ∃ row ∈ rows, row.HasEnd e) : ∃ row ∈ madeUp rows, row.HasEnd e := by
  obtain ⟨row, hr, h0, k⟩ := k
  rcases e : knownAge row with _ | x
  · exact ⟨row, mem_madeUp.mpr (Or.inr (Or.inr (mem_noted.mpr ⟨hr, knownAge_none.mp e⟩))), h0, k⟩
  · have hs := knownAge_iff.mp e
    rw [hs] at k
    subst k
    exact ⟨gapRow rows _, mem_madeUp.mpr (Or.inl ⟨_, mem_ages.mpr ⟨row, hr, hs⟩, Or.inl rfl⟩), h0, Or.inr rfl⟩

lemma twoAges_madeUp (h : Data rows) (h2 : ¬NoTies rows ∨ TwoEndAges rows) : TwoAges (madeUp rows) := by
  rcases h2 with k | ⟨e, e', hne, k1, k2⟩
  · obtain ⟨x, hx, k⟩ : ∃ x ∈ ages rows, others rows x ≠ [] := by simpa [NoTies] using k
    obtain ⟨row, hr⟩ := List.exists_mem_of_ne_nil _ k
    exact Or.inl ⟨row, mem_madeUp.mpr (Or.inl ⟨x, hx, Or.inr hr⟩), x, (mem_others h hx hr).2⟩
  · exact Or.inr ⟨e, e', hne, hasEnd_madeUp k1, hasEnd_madeUp k2⟩

/-- **One peak.** Unless the rows all end at one age, and there is no tie: a Weibull near which none has a larger product of spacings has the largest of all, and every other
Weibull has a smaller one. So there is one peak at most, and one best answer at most. -/
theorem spacings_top_is_best (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (h2 : ¬NoTies rows ∨ TwoEndAges rows) {a b : ℝ} (ht : IsTopSpacings rows a b) :
    ∀ a' b' : ℝ, 0 < a' → 0 < b' → (a', b') ≠ (a, b) → logSpacings rows a' b' < logSpacings rows a b := by
  intro a' b' ha' hb' hne
  have := top_is_best_no_windows (madeUp_legal h) (madeUp_noWindow hw) (twoAges_madeUp h h2) ((top_iff_madeUp h a b).mp ht) a' b' ha' hb' hne
  rwa [(spacings_is_likelihood h).2 _ _ ha' hb', (spacings_is_likelihood h).2 _ _ ht.1 ht.2.1]

lemma isTop_of_best {a b : ℝ} (hb : IsBestSpacings rows a b) : IsTopSpacings rows a b := by
  obtain ⟨h1, h2, k⟩ := hb
  refine ⟨h1, h2, ?_⟩
  filter_upwards [continuousAt_fst.eventually (lt_mem_nhds h1), continuousAt_snd.eventually (lt_mem_nhds h2)] with p k1 k2 using k _ _ k1 k2

/-- **"Otherwise there is none"**: with the rows not all at one age there is a best Weibull in case 3 only under the same condition. -/
theorem spacings_one_failure_exists_iff (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) (h2 : TwoEndAges rows) :
    (∃ a b, IsBestSpacings rows a b) ↔ ¬OneAgeExplains rows ∧ meanLogRan rows < meanLogFailed rows := by
  rw [← spacings_one_failure_iff h hw he]
  constructor
  · rintro ⟨a, b, k⟩
    refine ⟨(a, b), k, fun θ kθ => ?_⟩
    by_contra hne
    have := spacings_top_is_best h hw (Or.inr h2) (isTop_of_best k) θ.1 θ.2 kθ.1 kθ.2.1 hne
    exact absurd (kθ.2.2 a b k.1 k.2.1) (not_le.mpr this)
  · rintro ⟨θ, k, -⟩
    exact ⟨θ.1, θ.2, k⟩

/-! ## All at one age: a line of best answers -/

/-- `A log p + B log (1 - p)` is highest at `p = A / (A + B)` alone. -/
lemma share_best {A B p : ℝ} (hA : 0 < A) (hB : 0 < B) (hp : 0 < p) (hp1 : p < 1) :
    A * log p + B * log (1 - p) ≤ A * log (A / (A + B)) + B * log (1 - A / (A + B)) ∧
      (A * log p + B * log (1 - p) = A * log (A / (A + B)) + B * log (1 - A / (A + B)) → p = A / (A + B)) := by
  have hN : 0 < A + B := add_pos hA hB
  set q := A / (A + B) with hq
  have hq0 : 0 < q := div_pos hA hN
  have hq1 : 1 - q = B / (A + B) := by rw [hq]; field_simp; ring
  have hq1' : 0 < 1 - q := by rw [hq1]; exact div_pos hB hN
  have hp' : 0 < 1 - p := sub_pos.mpr hp1
  have k1 : log p - log q ≤ p / q - 1 := by rw [← log_div hp.ne' hq0.ne']; exact log_le_sub_one_of_pos (div_pos hp hq0)
  have k2 : log (1 - p) - log (1 - q) ≤ (1 - p) / (1 - q) - 1 := by
    rw [← log_div hp'.ne' hq1'.ne']; exact log_le_sub_one_of_pos (div_pos hp' hq1')
  have e1 : A * (p / q - 1) + B * ((1 - p) / (1 - q) - 1) = 0 := by rw [hq1, hq]; field_simp; ring
  refine ⟨by nlinarith, fun e => ?_⟩
  by_contra hne
  have k3 : log p - log q < p / q - 1 := by
    rw [← log_div hp.ne' hq0.ne']
    exact log_lt_sub_one_of_pos (div_pos hp hq0) fun k => hne ((div_eq_one_iff_eq hq0.ne').mp k)
  nlinarith [mul_lt_mul_of_pos_left k3 hA]

/-- Every row is at the one age `x`: then the measure hangs on the chance of failure by `x` alone. -/
lemma value_at_one_age (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) (h1 : ∀ e, (∃ row ∈ rows, row.HasEnd e) → e = x) {a b : ℝ} (ha : 0 < a)
    (hb : 0 < b) : logSpacings rows a b = (rows.map countsFailed).sum * log (1 - surv a b x) + (rows.map countsRan).sum * log (1 - (1 - surv a b x)) := by
  obtain ⟨eA, eB⟩ := weights_madeUp h hw he
  have ends : ∀ row ∈ madeUp rows, row.logLik a b = row.found * log (1 - surv a b x) + row.alive * log (surv a b x) := by
    intro row hr
    have hends : ∀ e, row.HasEnd e → e = x := by
      intro e k
      rcases two_shapes h hw he with ⟨-, -, emade⟩ | ⟨x', x0', k1, -, emade⟩
      · rw [emade] at hr
        exact h1 e ⟨row, (mem_noted.mp hr).1, k⟩
      · have : x' = x := by
          obtain ⟨row', hr', hs'⟩ := mem_ages.mp (by rw [k1]; exact Finset.mem_singleton_self x' : x' ∈ ages rows)
          exact h1 x' ⟨row', hr', x0', by rw [hs']⟩
        subst this
        rw [emade] at hr
        rcases List.mem_cons.mp hr with rfl | hr
        · obtain ⟨k0, k⟩ := k
          exact k.resolve_left k0.ne'
        rcases List.mem_cons.mp hr with rfl | hr
        · exact k.2
        · exact h1 e ⟨row, (mem_noted.mp hr).1, k⟩
    obtain ⟨-, -, hl⟩ := madeUp_legal h row hr
    obtain ⟨w1, w2⟩ := madeUp_noWindow hw row hr
    have ho := madeUp_onlyCensored h hw he row hr
    obtain ⟨seen, l, r, n⟩ := row
    simp only at w1 w2; subst w1 w2
    have e0 : surv a b 0 = 1 := surv_zero hb
    cases seen with
    | failedAt y => exact ho.elim
    | running y =>
      rcases (show 0 ≤ y from hl.1).eq_or_lt with rfl | hy
      · simp [Row.logLik, Row.seenChance, Row.windowChance, between, Row.found, Row.alive, e0]
      · obtain rfl := hends y ⟨hy, rfl⟩
        simp [Row.logLik, Row.seenChance, Row.windowChance, between, Row.found, Row.alive, e0, hy]
    | failedBy y =>
      obtain rfl := hends y ⟨hl.1, rfl⟩
      simp [Row.logLik, Row.seenChance, Row.windowChance, between, Row.found, Row.alive, e0]
    | failedBetween p q =>
      obtain rfl : p = 0 := ho
      obtain rfl := hends q ⟨hl.2.1, Or.inr rfl⟩
      simp [Row.logLik, Row.seenChance, Row.windowChance, between, Row.found, Row.alive, e0]
  rw [(spacings_is_likelihood h).2 a b ha hb, logLik, List.map_congr_left ends, ← eA, ← eB, sub_sub_cancel, List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right]

lemma counts_nonneg (h : Data rows) : 0 ≤ (rows.map countsFailed).sum ∧ 0 ≤ (rows.map countsRan).sum := by
  constructor <;>
  · refine List.sum_nonneg fun y hy => ?_
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    have hn := (h row hr).1.1.le
    obtain ⟨seen, l, r, n⟩ := row
    cases seen <;> simp only [countsFailed, countsRan] <;> first | exact hn | exact le_rfl | (split_ifs <;> first | exact hn | exact le_rfl)

/-- A failure at a known age counts among those that failed and among those that ran. -/
lemma counts_pos (h : Data rows) (hx : x ∈ ages rows) : 0 < (rows.map countsFailed).sum ∧ 0 < (rows.map countsRan).sum := by
  obtain ⟨row, hr, hs⟩ := mem_ages.mp hx
  have hn := (h row hr).1.1
  have nn : ∀ f : Row → ℝ, (∀ row ∈ rows, 0 ≤ f row) → f row ≤ (rows.map f).sum := fun f hf =>
    List.single_le_sum (fun y hy => by obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy; exact hf row hr) _ (List.mem_map_of_mem hr)
  have k : ∀ row ∈ rows, 0 ≤ countsFailed row ∧ 0 ≤ countsRan row := by
    intro row hr
    have hn := (h row hr).1.1.le
    obtain ⟨seen, l, r, n⟩ := row
    constructor <;> cases seen <;> simp only [countsFailed, countsRan] <;> first | exact hn | exact le_rfl | (split_ifs <;> first | exact hn | exact le_rfl)
  constructor
  · exact (show 0 < countsFailed row by rw [countsFailed, hs]; exact hn).trans_le (nn _ fun row hr => (k row hr).1)
  · exact (show 0 < countsRan row by rw [countsRan, hs]; exact hn).trans_le (nn _ fun row hr => (k row hr).2)

lemma share_inside {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (x0 : 0 < x) : 0 < 1 - surv a b x ∧ 1 - surv a b x < 1 := by
  have := surv_lt ha hb le_rfl x0
  rw [surv_zero hb] at this
  exact ⟨sub_pos.mpr this, sub_lt_self _ (exp_pos _)⟩

/-- For every shape one scale gives a chance of failure by `x`. -/
lemma scale_for {q b : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hb : 0 < b) (x0 : 0 < x) : ∃! a, 0 < a ∧ 1 - surv a b x = q := by
  set w := -log (1 - q) with hw'
  have w0 : 0 < w := neg_pos.mpr (log_neg (by linarith) (by linarith))
  have solves : ∀ a, 1 - surv a b x = q ↔ (x / a) ^ b = w := by
    intro a
    rw [hw', surv]
    constructor
    · intro k
      rw [← k, sub_sub_cancel, log_exp, neg_neg]
    · intro k
      rw [k, neg_neg, exp_log (by linarith)]; ring
  have hW : 0 < w ^ (1 / b) := rpow_pos_of_pos w0 _
  refine ⟨x / w ^ (1 / b), ⟨div_pos x0 hW, (solves _).mpr ?_⟩, ?_⟩
  · rw [div_div_cancel₀ x0.ne', ← rpow_mul w0.le, one_div_mul_cancel hb.ne', rpow_one]
  · rintro a ⟨ha, k⟩
    have k := (solves a).mp k
    rw [← k, ← rpow_mul (by positivity), mul_one_div_cancel hb.ne', rpow_one, div_div_cancel₀ x0.ne']

/-- **"There is a whole line of them if every unit is at `x`."** One failure at the known age `x`, and otherwise only units found failed and units still running, all of them at
`x`. (Or no failure at a known age, but units of both of the other kinds, all at `x`.) The best Weibulls are those with one chance of failure by `x`: the share of those that
failed, with the failure counted among them and among those that ran. For every shape there is one. -/
theorem spacings_line (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) (h1 : ∀ e, (∃ row ∈ rows, row.HasEnd e) → e = x) (x0 : 0 < x)
    (hA : 0 < (rows.map countsFailed).sum) (hB : 0 < (rows.map countsRan).sum) :
    (∀ a b, 0 < a → 0 < b → (IsBestSpacings rows a b ↔ 1 - surv a b x = (rows.map countsFailed).sum / ((rows.map countsFailed).sum + (rows.map countsRan).sum))) ∧
      ∀ b, 0 < b → ∃! a, IsBestSpacings rows a b := by
  have value := fun a b (ha : 0 < a) (hb : 0 < b) => value_at_one_age h hw he h1 ha hb
  generalize (rows.map countsFailed).sum = A at *
  generalize (rows.map countsRan).sum = B at *
  have scale := fun b (hb : 0 < b) => scale_for (div_pos hA (add_pos hA hB)) ((div_lt_one (add_pos hA hB)).mpr (by linarith)) hb x0
  have main : ∀ a b, 0 < a → 0 < b → (IsBestSpacings rows a b ↔ 1 - surv a b x = A / (A + B)) := by
    intro a b ha hb
    obtain ⟨a0, ⟨ha0, e0⟩, -⟩ := scale b hb
    constructor
    · intro k
      have k1 := k.2.2 a0 b ha0 hb
      rw [value a0 b ha0 hb, value a b ha hb, e0] at k1
      obtain ⟨i1, i2⟩ := share_inside ha hb x0
      obtain ⟨s1, s2⟩ := share_best hA hB i1 i2
      exact s2 (le_antisymm s1 k1)
    · intro k
      refine ⟨ha, hb, fun a' b' ha' hb' => ?_⟩
      obtain ⟨i1, i2⟩ := share_inside ha' hb' x0
      rw [value a' b' ha' hb', value a b ha hb, k]
      exact (share_best hA hB i1 i2).1
  refine ⟨main, fun b hb => ?_⟩
  obtain ⟨a, ⟨ha, k⟩, honly⟩ := scale b hb
  exact ⟨a, (main a b ha hb).mpr k, fun a' ka' => honly a' ⟨ka'.1, (main a' b ka'.1 hb).mp ka'⟩⟩

/-- All the units at one age, and all of them found failed there, or all still running: no Weibull is the best, as the measure comes as near to 0 as one likes and is below it. -/
theorem spacings_none_of_one_kind (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) (h1 : ∀ e, (∃ row ∈ rows, row.HasEnd e) → e = x) (x0 : 0 < x)
    (hk : 0 < (rows.map countsFailed).sum ∧ (rows.map countsRan).sum = 0 ∨ (rows.map countsFailed).sum = 0 ∧ 0 < (rows.map countsRan).sum) :
    ¬∃ a b, IsBestSpacings rows a b := by
  rintro ⟨a, b, ha, hb, k⟩
  have value := fun a b (ha : 0 < a) (hb : 0 < b) => value_at_one_age h hw he h1 ha hb
  obtain ⟨i1, i2⟩ := share_inside ha hb x0
  rcases hk with ⟨hA, hB⟩ | ⟨hA, hB⟩
  · obtain ⟨a', ⟨ha', e⟩, -⟩ := scale_for (q := (1 + (1 - surv a b x)) / 2) (by linarith) (by linarith) hb x0
    have k1 := k a' b ha' hb
    rw [value a' b ha' hb, value a b ha hb, hB, e, zero_mul, zero_mul, add_zero, add_zero] at k1
    exact absurd k1 (not_le.mpr (mul_lt_mul_of_pos_left (log_lt_log i1 (by linarith)) hA))
  · obtain ⟨a', ⟨ha', e⟩, -⟩ := scale_for (q := (1 - surv a b x) / 2) (by linarith) (by linarith) hb x0
    have k1 := k a' b ha' hb
    rw [value a' b ha' hb, value a b ha hb, hA, e, zero_mul, zero_mul, zero_add, zero_add] at k1
    exact absurd k1 (not_le.mpr (mul_lt_mul_of_pos_left (log_lt_log (by linarith) (by linarith)) hB))

end Surpyval.MeasureSpacings

#print axioms Surpyval.MeasureSpacings.spacings_one_failure_iff
#print axioms Surpyval.MeasureSpacings.spacings_one_failure_exists_iff
#print axioms Surpyval.MeasureSpacings.spacings_top_is_best
#print axioms Surpyval.MeasureSpacings.spacings_line
#print axioms Surpyval.MeasureSpacings.spacings_none_of_one_kind
