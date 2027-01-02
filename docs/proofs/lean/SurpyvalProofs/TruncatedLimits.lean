import SurpyvalProofs.TruncatedLaws

/-!
# Truncated data and a Weibull: there is a best answer exactly if some Weibull reaches the number to beat

Any mix of failures at known ages, running units, units found failed and ranges, each with a window of its own (`TruncatedLaws.lean`).

`EveryLimit.lean` has every limit of a Weibull with proportional hazards. With no covariates that is the plain Weibull, and here its limits are shown to be the laws
of `TruncatedLaws.lean`: none is above `numberToBeat` (`way_le_number`), and they come as near to it as one likes (`number_le_ways`). So there is a best answer if
and only if some Weibull reaches that number (`best_iff_reaches_number`), which is Theorem 2 of `docs/proofs/truncated.rst`. It is shown for all rows, with no
condition.
-/

open Real Set Filter Topology

namespace Surpyval.Truncated

variable {rows : List Row}

/-! ## The limits of `EveryLimit.lean`, for one sample -/

lemma atRow_plain (r : PHRow 0) (k : ℝ × (Fin 0 → ℝ)) : atRow r k = k.1 := by simp [atRow, dotProduct]

lemma mem_plain_iff {r : PHRow 0} : r ∈ plain rows ↔ ∃ row ∈ rows, r = ⟨row, 0⟩ := by
  simp only [plain, List.mem_map]
  exact ⟨fun ⟨row, h, e⟩ => ⟨row, h, e.symm⟩, fun ⟨row, h, e⟩ => ⟨row, h, e.symm⟩⟩

lemma legal_plain (h : ∀ row ∈ rows, row.Legal) : ∀ r ∈ plain rows, r.row.Legal := by
  intro r hr
  obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
  exact h row hrow

lemma fullRank_plain (hs : ∃ row ∈ rows, row.Says) : FullRank (plain rows) := by
  intro c kappa k
  obtain ⟨row, hr, hsay⟩ := hs
  have := k ⟨row, 0⟩ (mem_plain_iff.mpr ⟨row, hr, rfl⟩) hsay
  exact ⟨by simpa [dotProduct] using this, Subsingleton.elim _ _⟩

lemma ruleExplains_plain : RuleExplains (plain rows) ↔ OneAgeExplains rows := by
  constructor
  · rintro ⟨c, kappa, k⟩
    refine ⟨exp c, exp_pos c, fun row hr => ?_⟩
    have := k ⟨row, 0⟩ (mem_plain_iff.mpr ⟨row, hr, rfl⟩)
    simpa [dotProduct] using this
  · rintro ⟨t, ht, k⟩
    refine ⟨log t, 0, fun r hr => ?_⟩
    obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
    simpa [dotProduct, exp_log ht] using k row hrow

lemma best_plain_iff : (∃ a b g, IsPHBest (plain rows) a b g) ↔ ∃ a b, IsBest rows a b := by
  constructor
  · rintro ⟨a, b, g, h1, h2, h3⟩
    exact ⟨a, b, h1, h2, fun a' b' h1' h2' => by have := h3 a' b' 0 h1' h2'; rwa [phLogLik_plain, phLogLik_plain] at this⟩
  · rintro ⟨a, b, h1, h2, h3⟩
    exact ⟨a, b, 0, h1, h2, fun a' b' g' h1' h2' => by rw [phLogLik_plain, phLogLik_plain]; exact h3 a' b' h1' h2'⟩

lemma sum_plain (f : PHRow 0 → ℝ) : ((plain rows).map f).sum = (rows.map fun row => f ⟨row, 0⟩).sum := by
  unfold plain; rw [List.map_map]; rfl

lemma sum_eq_of {f g : Row → ℝ} (h : ∀ row ∈ rows, f row = g row) : (rows.map f).sum = (rows.map g).sum :=
  congrArg List.sum (List.map_congr_left h)

/-- No failure at a known age, if one age explains every row. -/
def NoExactThen (rows : List Row) : Prop := lastStart rows ≤ firstEnd rows → ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x

section Values

variable (h : ∀ row ∈ rows, row.Legal)
include h

lemma rare_value (hR : RiseAllowed rows) (b : ℝ) (hb : 0 < b) : (rows.map fun row => row.rare b).sum = riseLawLik rows b := by
  classical
  unfold riseLawLik
  refine sum_eq_of fun row hr => ?_
  by_cases ht : row.r = ⊤
  · rw [ite_eq_right (not_not.mpr ht)]
    exact rare_open ht ((rise_iff h).mp hR row hr) b
  · rw [ite_eq_left ht, under_rise (h row hr) ht hb]

lemma fall_value {H : ℝ} (hH : 0 < H) : (rows.map fun row => if row.l = 0 then 0 else row.adds 0 H).sum = fallLawLik rows H := by
  classical
  unfold fallLawLik
  refine sum_eq_of fun row hr => ?_
  have h0 : 0 ≤ row.l := (h row hr).2.1
  by_cases hl : row.l = 0
  · rw [ite_eq_left hl, ite_eq_right (by rw [hl]; exact lt_irrefl _)]
  · have hl' := lt_of_le_of_ne h0 (Ne.symm hl)
    rw [ite_eq_right hl, ite_eq_left hl', under_fall (h row hr) hl' hH]

lemma flat_value (hF : FlatAllowed rows) : (rows.map fun row => if row.l = 0 then 0 else row.rare 0).sum =
    (rows.map fun row => by classical exact if 0 < row.l ∧ row.r ≠ ⊤ then underLaw flatMass flatDens row else 0).sum := by
  classical
  refine sum_eq_of fun row hr => ?_
  have h0 : 0 ≤ row.l := (h row hr).2.1
  by_cases hl : row.l = 0
  · rw [ite_eq_left hl, ite_eq_right (by rw [hl]; exact fun h => lt_irrefl _ h.1)]
  · have hl' := lt_of_le_of_ne h0 (Ne.symm hl)
    rw [ite_eq_right hl]
    by_cases ht : row.r = ⊤
    · rw [ite_eq_right fun h => h.2 ht]
      exact rare_open ht (fun ho => hl (((flat_iff_sides h).mp hF row hr).2 ho).1) 0
    · rw [ite_eq_left ⟨hl', ht⟩, under_flat (h row hr) hl' ht]

lemma start_value (hF : FlatAllowed rows) (H : ℝ) : (rows.map fun row => if row.l = 0 then row.atStart H else 0).sum =
    freeFailed rows * log (1 - exp (-H)) + freeRunning rows * -H := by
  classical
  unfold freeFailed freeRunning
  rw [← List.sum_map_mul_right, ← List.sum_map_mul_right, ← List.sum_map_add]
  refine sum_eq_of fun row hr => ?_
  obtain ⟨k1, k2⟩ := (flat_iff_sides h).mp hF row hr
  by_cases hl : row.l = 0
  · rw [ite_eq_left hl]
    unfold Row.atStart
    by_cases hs : row.StartsInside
    · obtain ⟨k3, k4⟩ := k1 hs hl
      rw [ite_eq_left hs, ite_eq_right (show ¬(row.l = 0 ∧ row.r = ⊤ ∧ row.EndsInside) from fun k => k4 ⟨k.2.2, k3⟩), ite_eq_left ⟨hl, k3, hs⟩]; ring
    · by_cases ho : row.EndsOpen
      · rw [ite_eq_right hs, ite_eq_left ho, ite_eq_left ⟨hl, ho.2, ho.1⟩, ite_eq_right fun k => hs k.2.2]; ring
      · rw [ite_eq_right hs, ite_eq_right ho, ite_eq_right fun k => ho ⟨k.2.2, k.2.1⟩, ite_eq_right fun k => hs k.2.2]; ring
  · rw [ite_eq_right hl, ite_eq_right fun k => hl k.1, ite_eq_right fun k => hl k.1]; ring

omit h in
lemma sideWeight_nonneg (h : ∀ row ∈ rows, row.Legal) (P : Row → Prop) [DecidablePred P] : 0 ≤ (rows.map fun row => if P row then row.n else 0).sum := by
  refine List.sum_nonneg fun y hy => ?_
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
  split_ifs
  exacts [(h row hr).1.le, le_rfl]

omit h in
lemma sideWeight_pos (h : ∀ row ∈ rows, row.Legal) (P : Row → Prop) [DecidablePred P] {row : Row} (hr : row ∈ rows) (hP : P row) :
    0 < (rows.map fun row => if P row then row.n else 0).sum := by
  have key : (if P row then row.n else 0) ≤ (rows.map fun row => if P row then row.n else 0).sum := by
    refine List.single_le_sum (fun y hy => ?_) _ (List.mem_map.mpr ⟨row, hr, rfl⟩)
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    split_ifs
    exacts [(h row hr).1.le, le_rfl]
  rw [ite_eq_left hP] at key
  exact (h row hr).1.trans_le key

lemma freeFailed_nonneg : 0 ≤ freeFailed rows := by classical exact sideWeight_nonneg h _
lemma freeRunning_nonneg : 0 ≤ freeRunning rows := by classical exact sideWeight_nonneg h _
lemma endingThere_nonneg : 0 ≤ endingThere rows := by classical exact sideWeight_nonneg h _
lemma startingThere_nonneg : 0 ≤ startingThere rows := by classical exact sideWeight_nonneg h _

open Classical in
/-- What a steep way ends at: at the one age `c` that all share, the two shares. -/
lemma steep_value {t : ℝ} (ht : 0 < t) (H : ℝ) :
    (rows.map fun row => (if row.StartsInside ∧ log row.aliveAt = log t then -(row.n * H) else 0) +
      if row.EndsInside ∧ log row.endAge = log t then row.n * log (1 - exp (-H)) else 0).sum =
    (rows.map fun row => if row.EndsInside ∧ row.endAge = t then row.n else 0).sum * log (1 - exp (-H)) +
      (rows.map fun row => if row.StartsInside ∧ row.aliveAt = t then row.n else 0).sum * -H := by
  rw [← List.sum_map_mul_right, ← List.sum_map_mul_right, ← List.sum_map_add]
  refine sum_eq_of fun row hr => ?_
  obtain ⟨p1, p2⟩ := ages_pos (h row hr)
  have e1 : (row.StartsInside ∧ log row.aliveAt = log t) ↔ (row.StartsInside ∧ row.aliveAt = t) :=
    and_congr_right fun hs => ⟨fun k => log_injOn_pos (p1 hs) ht k, fun k => by rw [k]⟩
  have e2 : (row.EndsInside ∧ log row.endAge = log t) ↔ (row.EndsInside ∧ row.endAge = t) :=
    and_congr_right fun hs => ⟨fun k => log_injOn_pos (p2 hs).1 ht k, fun k => by rw [k]⟩
  simp only [e1, e2]
  split_ifs <;> ring

end Values

section Number

variable (h : ∀ row ∈ rows, row.Legal)
include h

lemma flatLik_eq (hF : FlatAllowed rows) : flatLawLik rows = (rows.map fun row => if row.l = 0 then 0 else row.rare 0).sum + twoShares (freeFailed rows) (freeRunning rows) := by
  classical
  rw [flat_value h hF]; rfl

/-- the numbers of the shared age, at that age -/
lemma there_eq {t : ℝ} (h1 : lastStart rows = t) (h2 : firstEnd rows = t) (H : ℝ) :
    endingThere rows * log (1 - exp (-H)) + startingThere rows * -H = steepLimit (plain rows) (log t, 0) (log H, 0) ∨ H ≤ 0 ∨ t ≤ 0 := by
  classical
  by_cases hH : H ≤ 0
  · exact Or.inr (Or.inl hH)
  by_cases ht : t ≤ 0
  · exact Or.inr (Or.inr ht)
  left
  unfold steepLimit endingThere startingThere
  rw [sum_plain]
  simp only [atRow_plain, h1, h2, EReal.coe_eq_coe_iff, exp_log (not_le.mp hH)]
  convert (steep_value h (not_le.mp ht) H).symm

/-- If no one age strictly between is left, the value of any steep way is at most the number of the one age. -/
lemma steep_nonpos (gamma k : ℝ × (Fin 0 → ℝ)) : steepLimit (plain rows) gamma k ≤ 0 := by
  classical
  unfold steepLimit
  refine (List.sum_le_sum (g := fun _ => (0 : ℝ)) fun r hr => ?_).trans (by simp)
  have hn := (legal_plain h r hr).1
  have e := exp_pos (atRow r k)
  have l1 : log (1 - exp (-exp (atRow r k))) ≤ 0 :=
    log_nonpos (fail_pos e).le (by linarith [exp_pos (-exp (atRow r k))])
  have n1 : -(r.row.n * exp (atRow r k)) ≤ 0 := by nlinarith
  have n2 : r.row.n * log (1 - exp (-exp (atRow r k))) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hn.le l1
  split_ifs <;> linarith

/-- **Each limit is at most the number to beat.** -/
theorem way_le_number (hx : NoExactThen rows) {v : ℝ} (hv : WayLimit (plain rows) v) : (v : EReal) ≤ numberToBeat rows := by
  classical
  unfold numberToBeat
  rw [ite_eq_right (show ¬(lastStart rows ≤ firstEnd rows ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) from fun k => hx k.1 k.2)]
  -- where some age with room explains every row, 0 is enough
  have zero : ∀ v : ℝ, (∀ row ∈ rows, ¬row.StartsInside) → v ≤ 0 → (v : EReal) ≤
      (if lastStart rows < firstEnd rows then 0 else if lastStart rows = firstEnd rows then ((twoShares (endingThere rows) (startingThere rows) : ℝ) : EReal) else ⊥) := by
    intro v k hv0
    have e : lastStart rows = ⊥ := le_bot_iff.mp (lastStart_le.mpr fun row hr hs => absurd hs (k row hr))
    have e2 : lastStart rows < firstEnd rows := by
      rw [e]
      rcases firstEnd_mem rows with h2 | ⟨row, hr, hs, h2⟩
      · rw [h2]; exact bot_lt_top
      · rw [← h2]; exact EReal.bot_lt_coe _
    rw [ite_eq_left e2]; exact_mod_cast hv0
  rcases hv with ⟨kappa, k, b, hb, ⟨w1, w2, r0, hr0, w3⟩, rfl⟩ | ⟨theta, k, hw, rfl⟩ | ⟨gamma, k, hw, rfl⟩
  · -- a rare way
    simp only [atRow_plain] at w1 w2 w3
    have w1' : ∀ row ∈ rows, row.StartsInside → kappa.1 ≤ 0 := fun row hr => w1 ⟨row, 0⟩ (mem_plain_iff.mpr ⟨row, hr, rfl⟩)
    have w2' : ∀ row ∈ rows, row.EndsOpen → 0 ≤ kappa.1 := fun row hr => w2 ⟨row, 0⟩ (mem_plain_iff.mpr ⟨row, hr, rfl⟩)
    unfold rareLimit
    rw [sum_plain]
    simp only [atRow_plain]
    rcases lt_or_gt_of_ne w3 with hk | hk
    · have hR : RiseAllowed rows := (rise_iff h).mpr fun row hr ho => absurd (w2' row hr ho) (not_le.mpr hk)
      refine le_sup_of_le_right ?_
      rw [ite_eq_left hR]
      simp only [hk.ne, hk, ite_false, ite_true]
      rw [rare_value h hR b hb]
      exact le_iSup (fun b : {b : ℝ // 0 < b} => ((riseLawLik rows b : ℝ) : EReal)) ⟨b, hb⟩
    · refine le_sup_of_le_left (le_sup_of_le_left (le_sup_of_le_left ?_))
      simp only [hk.ne', not_lt.mpr hk.le, ite_false]
      rw [show (rows.map fun _ => (0 : ℝ)).sum = 0 by simp]
      exact zero 0 (fun row hr hs => absurd (w1' row hr hs) (not_le.mpr hk)) le_rfl
  · -- a flat way
    have hw' : ∀ row ∈ rows, (row.StartsInside → row.l = 0 → row.r = ⊤ ∧ 1 ≤ theta.1) ∧ (row.StartsInside → 0 < row.l → 0 ≤ theta.1) ∧
        (row.EndsOpen → row.l = 0 → ¬row.StartsInside → theta.1 ≤ 1) ∧ (row.EndsOpen → (0 < row.l ∨ row.StartsInside) → theta.1 ≤ 0) := by
      intro row hr
      have := hw ⟨row, 0⟩ (mem_plain_iff.mpr ⟨row, hr, rfl⟩)
      simpa only [atRow_plain] using this
    have l0 : ∀ row ∈ rows, row.l ≠ 0 → 0 < row.l := fun row hr hl => lt_of_le_of_ne (h row hr).2.1 (Ne.symm hl)
    unfold flatLimit
    rw [sum_plain]
    simp only [atRow_plain]
    -- above 0 the flat law is not ruled out
    have flatOK : 0 < theta.1 → FlatAllowed rows := fun hp => (flat_iff_sides h).mpr fun row hr => by
      obtain ⟨a1, a2, a3, a4⟩ := hw' row hr
      refine ⟨fun hs hl => ⟨(a1 hs hl).1, fun ho => ?_⟩, fun ho => ?_⟩
      · linarith [a4 ho (Or.inr hs)]
      · exact ⟨by by_contra hl; linarith [a4 ho (Or.inl (l0 row hr hl))], fun hs => by linarith [a4 ho (Or.inr hs)]⟩
    rcases lt_trichotomy theta.1 0 with ht | ht | ht
    · refine le_sup_of_le_left (le_sup_of_le_left (le_sup_of_le_left ?_))
      have e1 : theta.1 ≠ 1 := by linarith
      simp only [e1, ht.ne, not_lt.mpr ht.le, ite_false, ite_self]
      rw [show (rows.map fun _ => (0 : ℝ)).sum = 0 by simp]
      refine zero 0 (fun row hr hs => ?_) le_rfl
      obtain ⟨a1, a2, -, -⟩ := hw' row hr
      by_cases hl : row.l = 0
      · linarith [(a1 hs hl).2]
      · linarith [a2 hs (l0 row hr hl)]
    · -- the law that falls
      have hF : FallAllowed rows := (fall_iff h).mpr fun row hr hl hs => by linarith [((hw' row hr).1 hs hl).2]
      refine le_sup_of_le_left (le_sup_of_le_right ?_)
      rw [ite_eq_left hF]
      simp only [ht, ite_true, ite_false, zero_ne_one]
      rw [fall_value h (exp_pos _)]
      exact le_iSup (fun H : {H : ℝ // 0 < H} => ((fallLawLik rows H : ℝ) : EReal)) ⟨exp k.1, exp_pos _⟩
    · have hF := flatOK ht
      refine le_sup_of_le_left (le_sup_of_le_left (le_sup_of_le_right ?_))
      rw [ite_eq_left hF, EReal.coe_le_coe_iff, flatLik_eq h hF]
      simp only [ht.ne', ht, ite_true, ite_false]
      by_cases h1 : theta.1 = 1
      · simp only [h1, ite_true]
        have e : (rows.map fun row => if row.l = 0 then row.atStart (exp k.1) else row.rare 0).sum =
            (rows.map fun row => if row.l = 0 then 0 else row.rare 0).sum + (rows.map fun row => if row.l = 0 then row.atStart (exp k.1) else 0).sum := by
          rw [← List.sum_map_add]
          refine sum_eq_of fun row _ => ?_
          split_ifs <;> simp
        rw [e, start_value h hF]
        have := share_le_hazard (freeFailed_nonneg h) (freeRunning_nonneg h) (exp_pos k.1)
        linarith
      · simp only [h1, ite_false]
        -- then all units without a window failed, or none did
        have : twoShares (freeFailed rows) (freeRunning rows) = 0 := by
          rcases lt_or_gt_of_ne h1 with h1 | h1
          · have : freeRunning rows = 0 := by
              unfold freeRunning
              refine List.sum_eq_zero fun y hy => ?_
              obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
              rw [ite_eq_right fun k => by linarith [((hw' row hr).1 k.2.2 k.1).2]]
            rw [this, (twoShares_zero _).1]
          · have : freeFailed rows = 0 := by
              unfold freeFailed
              refine List.sum_eq_zero fun y hy => ?_
              obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
              refine ite_eq_right fun k => ?_
              obtain ⟨b1, b2⟩ := ((flat_iff_sides h).mp hF row hr).2 ⟨k.2.2, k.2.1⟩
              linarith [(hw' row hr).2.2.1 ⟨k.2.2, k.2.1⟩ b1 b2]
            rw [this, (twoShares_zero _).2]
        linarith
  · -- a steep way
    refine le_sup_of_le_left (le_sup_of_le_left (le_sup_of_le_left ?_))
    have hw' : ∀ row ∈ rows, row.ExplainedBy (exp gamma.1) := by
      intro row hr
      have := hw ⟨row, 0⟩ (mem_plain_iff.mpr ⟨row, hr, rfl⟩)
      simpa only [atRow_plain] using this
    obtain ⟨h1, h2⟩ := (explains_iff h (exp_pos _)).mp hw'
    rcases (h1.trans h2).lt_or_eq with hlt | heq
    · rw [ite_eq_left hlt]; exact_mod_cast steep_nonpos h gamma k
    · rw [ite_eq_right heq.not_lt, ite_eq_left heq, EReal.coe_le_coe_iff]
      have e1 : lastStart rows = ((exp gamma.1 : ℝ) : EReal) := le_antisymm h1 (heq ▸ h2)
      have e2 : firstEnd rows = ((exp gamma.1 : ℝ) : EReal) := heq ▸ e1
      rcases there_eq h e1 e2 (exp k.1) with e | e | e
      · rw [log_exp, log_exp] at e
        have e3 : gamma = (gamma.1, 0) := Prod.ext rfl (Subsingleton.elim _ _)
        have e4 : k = (k.1, 0) := Prod.ext rfl (Subsingleton.elim _ _)
        rw [e3, e4, ← e]
        exact share_le_hazard (endingThere_nonneg h) (startingThere_nonneg h) (exp_pos _)
      · exact absurd e (not_le.mpr (exp_pos _))
      · exact absurd e (not_le.mpr (exp_pos _))

end Number

section Reached

variable (h : ∀ row ∈ rows, row.Legal)
include h

/-- **Whatever is below the number to beat is below some limit.** -/
theorem number_le_ways (hne : ∃ row, row ∈ rows) (hx : NoExactThen rows) {m : EReal} (hm : m < numberToBeat rows) :
    ∃ v, WayLimit (plain rows) v ∧ m < v := by
  classical
  unfold numberToBeat at hm
  rw [ite_eq_right (show ¬(lastStart rows ≤ firstEnd rows ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) from fun k => hx k.1 k.2)] at hm
  have back : ∀ {P : Row → Prop}, (∀ row ∈ rows, P row) → ∀ r ∈ plain rows, P r.row := fun k r hr => by
    obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr; exact k row hrow
  have l0 : ∀ row ∈ rows, row.l ≠ 0 → 0 < row.l := fun row hr hl => lt_of_le_of_ne (h row hr).2.1 (Ne.symm hl)
  -- the steep way at an age that explains every row
  have steepWay : ∀ t : ℝ, 0 < t → lastStart rows ≤ t → (t : EReal) ≤ firstEnd rows → IsSteepWay (plain rows) (log t, 0) := by
    intro t ht h1 h2 r hr
    rw [atRow_plain, exp_log ht]
    exact back ((explains_iff h ht).mpr ⟨h1, h2⟩) r hr
  rcases lt_sup_iff.mp hm with hm | hm
  · rcases lt_sup_iff.mp hm with hm | hm
    · rcases lt_sup_iff.mp hm with hm | hm
      · -- one age
        by_cases hlt : lastStart rows < firstEnd rows
        · rw [ite_eq_left hlt] at hm
          obtain ⟨t, ht, h1, h2⟩ := room_between h hlt
          refine ⟨_, Or.inr (Or.inr ⟨(log t, 0), 0, steepWay t ht h1.le h2.le, rfl⟩), ?_⟩
          have : steepLimit (plain rows) (log t, 0) 0 = 0 := by
            unfold steepLimit
            rw [sum_plain]
            refine List.sum_eq_zero fun y hy => ?_
            obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
            obtain ⟨p1, p2⟩ := ages_pos (h row hr)
            simp only [atRow_plain]
            rw [ite_eq_right fun k => ?_, ite_eq_right fun k => ?_, add_zero]
            · have e : row.endAge = t := log_injOn_pos (p2 k.1).1 ht k.2
              have := le_firstEnd.mp le_rfl row hr k.1
              rw [e] at this
              exact absurd (h2.trans_le this) (lt_irrefl _)
            · have e : row.aliveAt = t := log_injOn_pos (p1 k.1) ht k.2
              have := lastStart_le.mp le_rfl row hr k.1
              rw [e] at this
              exact absurd (this.trans_lt h1) (lt_irrefl _)
          rw [this]; exact_mod_cast hm
        · by_cases heq : lastStart rows = firstEnd rows
          · rw [ite_eq_right hlt, ite_eq_left heq] at hm
            -- some row starts there and some ends there
            obtain ⟨r1, hr1, hs1, e1⟩ : ∃ row ∈ rows, row.StartsInside ∧ (row.aliveAt : EReal) = lastStart rows := by
              rcases lastStart_mem rows with h1 | h1
              · rcases firstEnd_mem rows with h2 | ⟨row, hr, hs, h2⟩
                · exact absurd (h1.symm.trans (heq.trans h2)) bot_ne_top
                · exact absurd (h2.trans (heq.symm.trans h1)) (EReal.coe_ne_bot _)
              · exact h1
            obtain ⟨r2, hr2, hs2, e2⟩ : ∃ row ∈ rows, row.EndsInside ∧ (row.endAge : EReal) = firstEnd rows := by
              rcases firstEnd_mem rows with h1 | h1
              · exact absurd (e1.trans (heq.trans h1)) (EReal.coe_ne_top _)
              · exact h1
            have ht := (ages_pos (h r1 hr1)).1 hs1
            have hu : 0 < endingThere rows := sideWeight_pos h _ hr2 ⟨hs2, e2⟩
            have hv : 0 < startingThere rows := sideWeight_pos h _ hr1 ⟨hs1, e1⟩
            obtain ⟨H, hH, e⟩ := share_reached hu hv
            refine ⟨_, Or.inr (Or.inr ⟨(log r1.aliveAt, 0), (log H, 0), steepWay _ ht e1.ge (e1.le.trans heq.le), rfl⟩), ?_⟩
            rcases there_eq h e1.symm (heq.symm.trans e1.symm) H with e' | e' | e'
            · rw [← e', e]; exact hm
            · exact absurd hH (not_lt.mpr e')
            · exact absurd ht (not_lt.mpr e')
          · rw [ite_eq_right hlt, ite_eq_right heq] at hm
            exact absurd hm not_lt_bot
      · -- the flat law
        by_cases hF : FlatAllowed rows
        · rw [ite_eq_left hF, flatLik_eq h hF] at hm
          have k := (flat_iff_sides h).mp hF
          have hu := freeFailed_nonneg h
          have hv := freeRunning_nonneg h
          rcases hv.eq_or_lt with hv | hv
          · refine ⟨_, Or.inr (Or.inl ⟨(1 / 2, 0), 0, ?_, rfl⟩), ?_⟩
            · intro r hr
              obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
              obtain ⟨k1, k2⟩ := k row hrow
              simp only [atRow_plain]
              refine ⟨fun hs hl => ?_, fun _ _ => by norm_num, fun _ _ _ => by norm_num, fun ho hor => ?_⟩
              · have : 0 < freeRunning rows := by
                  unfold freeRunning
                  exact sideWeight_pos h _ hrow ⟨hl, (k1 hs hl).1, hs⟩
                linarith
              · rcases hor with hor | hor
                · exact absurd (k2 ho).1 hor.ne'
                · exact absurd hor (k2 ho).2
            · unfold flatLimit
              rw [sum_plain]
              simp only [atRow_plain]
              norm_num
              rw [← hv, (twoShares_zero _).1, add_zero] at hm
              exact hm
          rcases hu.eq_or_lt with hu | hu
          · refine ⟨_, Or.inr (Or.inl ⟨(2, 0), 0, ?_, rfl⟩), ?_⟩
            · intro r hr
              obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
              obtain ⟨k1, k2⟩ := k row hrow
              simp only [atRow_plain]
              refine ⟨fun hs hl => ⟨(k1 hs hl).1, by norm_num⟩, fun _ _ => by norm_num, fun ho hl _ => ?_, fun ho hor => ?_⟩
              · have : 0 < freeFailed rows := by
                  unfold freeFailed
                  exact sideWeight_pos h _ hrow ⟨hl, ho.2, ho.1⟩
                linarith
              · rcases hor with hor | hor
                · exact absurd (k2 ho).1 hor.ne'
                · exact absurd hor (k2 ho).2
            · unfold flatLimit
              rw [sum_plain]
              simp only [atRow_plain]
              norm_num
              rw [← hu, (twoShares_zero _).2, add_zero] at hm
              exact hm
          · obtain ⟨H, hH, eH⟩ := share_reached hu hv
            refine ⟨_, Or.inr (Or.inl ⟨(1, 0), (log H, 0), ?_, rfl⟩), ?_⟩
            · intro r hr
              obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
              obtain ⟨k1, k2⟩ := k row hrow
              simp only [atRow_plain]
              refine ⟨fun hs hl => ⟨(k1 hs hl).1, le_rfl⟩, fun _ _ => by norm_num, fun _ _ _ => le_rfl, fun ho hor => ?_⟩
              rcases hor with hor | hor
              · exact absurd (k2 ho).1 hor.ne'
              · exact absurd hor (k2 ho).2
            · unfold flatLimit
              rw [sum_plain]
              simp only [atRow_plain, one_ne_zero, zero_lt_one, ite_true, ite_false, exp_log hH]
              have e : (rows.map fun row => if row.l = 0 then row.atStart H else row.rare 0).sum =
                  (rows.map fun row => if row.l = 0 then 0 else row.rare 0).sum + (rows.map fun row => if row.l = 0 then row.atStart H else 0).sum := by
                rw [← List.sum_map_add]
                refine sum_eq_of fun row _ => ?_
                split_ifs <;> simp
              rw [e, start_value h hF, eH]
              exact hm
        · rw [ite_eq_right hF] at hm
          exact absurd hm not_lt_bot
    · -- the law that falls
      by_cases hF : FallAllowed rows
      · rw [ite_eq_left hF] at hm
        obtain ⟨⟨H, hH⟩, hm⟩ := lt_iSup_iff.mp hm
        refine ⟨_, Or.inr (Or.inl ⟨0, (log H, 0), ?_, rfl⟩), ?_⟩
        · intro r hr
          obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
          have k := (fall_iff h).mp hF row hrow
          simp only [atRow_plain]
          exact ⟨fun hs hl => absurd hs (k hl), fun _ _ => le_rfl, fun _ _ _ => zero_le_one, fun _ _ => le_rfl⟩
        · unfold flatLimit
          rw [sum_plain]
          simp only [atRow_plain, Prod.fst_zero, ite_true, zero_ne_one, ite_false, exp_log hH]
          rw [fall_value h hH]
          exact hm
      · rw [ite_eq_right hF] at hm
        exact absurd hm not_lt_bot
  · -- the law that rises
    by_cases hR : RiseAllowed rows
    · rw [ite_eq_left hR] at hm
      obtain ⟨⟨b, hb⟩, hm⟩ := lt_iSup_iff.mp hm
      obtain ⟨r0, hr0⟩ := hne
      have k := (rise_iff h).mp hR
      refine ⟨_, Or.inl ⟨(-1, 0), 0, b, hb, ⟨fun r _ _ => ?_, fun r hr ho => ?_, ⟨r0, 0⟩, mem_plain_iff.mpr ⟨r0, hr0, rfl⟩, ?_⟩, rfl⟩, ?_⟩
      · rw [atRow_plain]; norm_num
      · exact absurd ho (back k r hr)
      · rw [atRow_plain]; norm_num
      · unfold rareLimit
        rw [sum_plain]
        simp only [atRow_plain]
        norm_num
        rw [rare_value h hR b hb]
        exact hm
    · rw [ite_eq_right hR] at hm
      exact absurd hm not_lt_bot

/-- The number to beat is the least upper bound of the limits. -/
lemma number_le_iff (hne : ∃ row, row ∈ rows) (hx : NoExactThen rows) (m : ℝ) :
    numberToBeat rows ≤ m ↔ ∀ v, WayLimit (plain rows) v → v ≤ m := by
  constructor
  · intro k v hv
    exact_mod_cast (way_le_number h hx hv).trans k
  · intro k
    by_contra hc
    obtain ⟨v, hv, hlt⟩ := number_le_ways h hne hx (not_le.mp hc)
    exact absurd (k v hv) (not_le.mpr (by exact_mod_cast hlt))

omit h in
lemma number_top (hx : ¬NoExactThen rows) : numberToBeat rows = ⊤ := by
  classical
  unfold NoExactThen at hx
  push Not at hx
  unfold numberToBeat
  rw [ite_eq_left hx]

omit h in
/-- A row that says nothing adds nothing, whatever the law. -/
lemma under_quiet {row : Row} (h : row.Legal) (hq : ¬row.Says) (m : ℝ → WithTop ℝ → ℝ) (d : ℝ → ℝ) : underLaw m d row = 0 := by
  obtain ⟨-, -, hl⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  unfold underLaw
  cases seen with
  | failedAt x => exact absurd trivial hq
  | running x =>
    have : x = l := le_antisymm (not_lt.mp hq) hl.1
    subst this; simp
  | failedBy x =>
    have : (x : WithTop ℝ) = r := le_antisymm hl.2 (not_lt.mp hq)
    subst this; simp
  | failedBetween a c =>
    have h1 : ¬(l < a ∨ (c : WithTop ℝ) < r) := hq
    push Not at h1
    have e1 : a = l := le_antisymm h1.1 hl.1
    have e2 : (c : WithTop ℝ) = r := le_antisymm hl.2.2 h1.2
    subst e1; subst e2; simp

omit h in
/-- What a row adds to the log-likelihood, in the same words. -/
lemma logLik_under {row : Row} {a b : ℝ} : row.logLik a b = underLaw (between a b) (dens a b) row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> rfl

lemma quiet (hs : ¬∃ row ∈ rows, row.Says) (a b : ℝ) : logLik rows a b = 0 := by
  unfold logLik
  refine List.sum_eq_zero fun y hy => ?_
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
  rw [logLik_under, under_quiet (h row hr) fun k => hs ⟨row, hr, k⟩]

lemma number_quiet (hs : ¬∃ row ∈ rows, row.Says) : numberToBeat rows = 0 := by
  classical
  have q : ∀ row ∈ rows, ∀ m d, underLaw m d row = 0 := fun row hr m d => under_quiet (h row hr) (fun k => hs ⟨row, hr, k⟩) m d
  have i1 : ∀ row ∈ rows, ¬row.StartsInside := fun row hr k => hs ⟨row, hr, Row.says_of_inside (Or.inl k)⟩
  have i2 : ∀ row ∈ rows, ¬row.EndsInside := fun row hr k => hs ⟨row, hr, Row.says_of_inside (Or.inr k)⟩
  have e1 : lastStart rows = ⊥ := le_bot_iff.mp (lastStart_le.mpr fun row hr k => absurd k (i1 row hr))
  have e2 : firstEnd rows = ⊤ := top_le_iff.mp (le_firstEnd.mpr fun row hr k => absurd k (i2 row hr))
  have n1 : fallLawLik rows = fun _ => 0 := by
    funext H; unfold fallLawLik
    exact List.sum_eq_zero fun y hy => by obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy; simp [q row hr]
  have n2 : riseLawLik rows = fun _ => 0 := by
    funext H; unfold riseLawLik
    exact List.sum_eq_zero fun y hy => by obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy; simp [q row hr]
  have n3 : flatLawLik rows = 0 := by
    have k1 : freeFailed rows = 0 := by
      unfold freeFailed
      exact List.sum_eq_zero fun y hy => by obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy; simp [i2 row hr]
    unfold flatLawLik
    rw [k1, (twoShares_zero _).2, add_zero]
    exact List.sum_eq_zero fun y hy => by obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy; simp [q row hr]
  have nox : ¬(lastStart rows ≤ firstEnd rows ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) := by
    rintro ⟨-, row, hr, x, e⟩
    exact hs ⟨row, hr, by unfold Row.Says; rw [e]; trivial⟩
  unfold numberToBeat
  rw [ite_eq_right nox, e1, e2, ite_eq_left bot_lt_top, n1, n2, n3]
  refine le_antisymm (sup_le (sup_le (sup_le le_rfl ?_) ?_) ?_) (le_sup_of_le_left (le_sup_of_le_left le_sup_left))
  · split_ifs <;> simp
  · split_ifs
    · exact iSup_le fun _ => le_rfl
    · exact bot_le
  · split_ifs
    · exact iSup_le fun _ => le_rfl
    · exact bot_le

/-- **When a Weibull has a highest likelihood**, for any rows, each with a window of its own: exactly if some Weibull is at least as likely as every law that the
Weibull tends to, whose best log-likelihood is worked out from the rows alone (`numberToBeat`). This is Theorem 2 of the page. -/
theorem best_iff_reaches_number : (∃ a b, IsBest rows a b) ↔ ∃ a b, 0 < a ∧ 0 < b ∧ numberToBeat rows ≤ (logLik rows a b : ℝ) := by
  by_cases hs : ∃ row ∈ rows, row.Says
  · by_cases hx : NoExactThen rows
    · obtain ⟨r0, hr0, -⟩ := id hs
      have key := ph_best_iff_reaches_every_limit (legal_plain h) (fullRank_plain hs)
      rw [best_plain_iff] at key
      rw [key]
      constructor
      · rintro ⟨-, a, b, g, ha, hb, hup⟩
        refine ⟨a, b, ha, hb, (number_le_iff h ⟨r0, hr0⟩ hx _).mpr fun v hv => ?_⟩
        have := hup v hv
        rwa [phLogLik_plain] at this
      · rintro ⟨a, b, ha, hb, hup⟩
        refine ⟨fun he r hr x e => ?_, a, b, 0, ha, hb, fun v hv => ?_⟩
        · obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
          exact hx ((oneAge_iff_ages h).mp (ruleExplains_plain.mp he)) ⟨row, hrow, x, e⟩
        · rw [phLogLik_plain]; exact (number_le_iff h ⟨r0, hr0⟩ hx _).mp hup v hv
    · constructor
      · intro hbest
        unfold NoExactThen at hx
        push Not at hx
        obtain ⟨he, row, hr, x, e⟩ := hx
        refine absurd (best_plain_iff.mpr hbest) (none_if_rule_windows (legal_plain h) ⟨⟨row, 0⟩, mem_plain_iff.mpr ⟨row, hr, rfl⟩, ?_⟩
          (ruleExplains_plain.mpr ((oneAge_iff_ages h).mpr he)))
        unfold Row.exact; simp only [e]
      · rintro ⟨a, b, -, -, k⟩
        rw [number_top hx] at k
        exact absurd k (not_le.mpr (EReal.coe_lt_top _))
  · constructor
    · rintro ⟨a, b, ha, hb, -⟩
      refine ⟨a, b, ha, hb, ?_⟩
      rw [quiet h hs, number_quiet h hs]; exact le_rfl
    · rintro ⟨a, b, ha, hb, -⟩
      exact ⟨a, b, ha, hb, fun a' b' _ _ => by rw [quiet h hs, quiet h hs]⟩

end Reached

end Surpyval.Truncated

#print axioms Surpyval.Truncated.way_le_number
#print axioms Surpyval.Truncated.number_le_ways
#print axioms Surpyval.Truncated.best_iff_reaches_number
