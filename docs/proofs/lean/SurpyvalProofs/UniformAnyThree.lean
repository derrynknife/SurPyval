import SurpyvalProofs.UniformAnyNoWindows

/-!
# The Uniform without windows: when there is a best answer

**Theorem 3** of `docs/proofs/uniform_any.rst`, with `alpha` and `beta` of `UniformAnyLines.lean`. (That the log-likelihood is concave is `no_windows_concave`.)

* (a) `no_windows_many`: if `β < α`, every `[a, b]` between the two is a best answer, and there are two.
* (b) `no_windows_one_age_known`, `no_windows_one_age`, `no_windows_one_age_none_single`: if `α = β`, the likelihood has no upper limit where a unit failed at that age; and else every narrow enough law with the best share before that age is a best answer, and no best answer is the only one.
* (c) `no_windows_one_best`: if `α < β` and a unit failed at a known age or between two finite ages, there is exactly one best answer.
* (d) `no_windows_censored_one_best`, `no_windows_censored_none`: if `α < β` and all units are found failed or still running, there is exactly one where the mean age of those found failed is above that of those still running, and none otherwise.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyThree

open UniformAnyDefinitions UniformAnyLines UniformAnyNoWindows

variable {rows : List Row} {α β : ℝ} {P Q : ℝ × ℝ}

/-! ## (a) -/

lemma prod_le_one' {f : Row → ℝ} {l : List Row} (h0 : ∀ row ∈ l, 0 ≤ f row) (h1 : ∀ row ∈ l, f row ≤ 1) : (l.map f).prod ≤ 1 := by
  induction l with
  | nil => simp
  | cons r l ih =>
    simp only [List.map_cons, List.prod_cons]
    exact mul_le_one₀ (h1 r (by simp)) (List.prod_nonneg (by simpa using fun q hq => h0 q (by simp [hq])))
      (ih (fun q hq => h0 q (by simp [hq])) fun q hq => h1 q (by simp [hq]))

lemma lin_sum (f g : Row → ℝ) (x y : ℝ) (l : List Row) : (l.map fun row => f row * x + g row * y).sum = (l.map f).sum * x + (l.map g).sum * y := by
  induction l with
  | nil => simp
  | cons r l ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- No row has a chance above 1 where no failure has a known age. -/
lemma lik_le_one (hl : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, ∀ x, row.seen ≠ .failedAt x) {a b : ℝ} (hab : a < b) : lik rows a b ≤ 1 := by
  refine prod_le_one' (fun row _ => rpow_nonneg (share_nonneg hab row) _) fun row hrow => ?_
  refine rpow_le_one (share_nonneg hab row) ?_ (hl row hrow).1.le
  have h := hl row hrow
  have hn := hr row hrow
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => exact (hn x rfl).elim
  | within s e => exact div_le_one_of_le₀ (div_le_div_of_nonneg_right (len_mono h.2.1 h.2.2.1) (sub_pos.2 hab).le) (chance_nonneg hab _ _)

lemma none_known (h : beta rows < alpha rows) : ∀ row ∈ rows, ∀ x, row.seen ≠ .failedAt x := by
  intro row hrow x hx
  have h1 := le_alpha.1 le_rfl row hrow
  have h2 := beta_le.1 le_rfl row hrow
  rw [stop, hx] at h1
  rw [begin, hx] at h2
  exact absurd (h1.trans h2) (not_le.2 h)

/-- **Theorem 3 (a)** of uniform_any.rst. Without windows, if `β < α`, every law between the two has the likelihood 1, the highest there is. -/
theorem no_windows_level (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : beta rows < alpha rows) {a b : ℝ} (hab : a < b)
    (ha : beta rows ≤ a) (hb : (b : EReal) ≤ alpha rows) : IsBest rows a b ∧ lik rows a b = 1 := by
  have hn := none_known h
  have one : lik rows a b = 1 := by
    refine List.prod_eq_one ?_
    simp only [List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
    intro row hrow
    have h1 := le_alpha.1 hb row hrow
    have h2 := beta_le.1 ha row hrow
    have h3 := hn row hrow
    have h4 := hw row hrow
    obtain ⟨seen, t, r, w⟩ := row
    obtain ⟨rfl, rfl⟩ : t = ⊥ ∧ r = ⊤ := h4
    cases seen with
    | failedAt x => exact (h3 x rfl).elim
    | within s e =>
      have e1 : lower a s = a := by
        induction s with
        | bot => rfl
        | coe s => exact max_eq_left (EReal.coe_le_coe_iff.1 h2)
      have e2 : upper b e = b := by
        induction e with
        | top => rfl
        | coe e => exact min_eq_left (EReal.coe_le_coe_iff.1 h1)
      have : len a b s e = b - a := by rw [len, e1, e2, max_eq_right (sub_pos.2 hab).le]
      rw [share_within hab, this, len_whole hab.le, div_self (sub_pos.2 hab).ne', one_rpow]
  exact ⟨⟨hab, fun a' b' h' => one ▸ lik_le_one hl hn h'⟩, one⟩

/-- **Theorem 3 (a)** of uniform_any.rst, many. If `β < α`, there are two best answers that differ. -/
theorem no_windows_many (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : beta rows < alpha rows) :
    ∃ a b a' b', IsBest rows a b ∧ IsBest rows a' b' ∧ (a, b) ≠ (a', b') := by
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 h
  obtain ⟨y, h3, h4⟩ := EReal.lt_iff_exists_real_btwn.1 h2
  have hxy : x < y := EReal.coe_lt_coe_iff.1 h3
  have hm : (x + y) / 2 < y := by linarith
  have hm' : x < (x + y) / 2 := by linarith
  refine ⟨x, y, x, (x + y) / 2, (no_windows_level hl hw h hxy h1.le h4.le).1,
    (no_windows_level hl hw h hm' h1.le ((EReal.coe_lt_coe_iff.2 hm).trans h4).le).1, fun he => ?_⟩
  have := (Prod.mk.inj he).2
  linarith

/-! ## (c) -/

/-- A unit failed at a known age, or between two finite ages. -/
def SomeFinite (rows : List Row) : Prop := ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ s e : ℝ, row.seen = .within (s : WithBot ℝ) (e : WithTop ℝ)

lemma ages_of (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : alpha rows < beta rows) : ∃ α β : ℝ, Ages rows α β := by
  obtain ⟨α, β, h1, h2, -, -⟩ := real_ages h.le
  exact ⟨α, β, hl, hw, h1, h2, by rw [h1, h2] at h; exact EReal.coe_lt_coe_iff.1 h⟩

/-- **Theorem 3 (c)** of uniform_any.rst. Without windows, if `α < β` and a unit failed at a known age or between two finite ages, there is exactly one best answer. -/
theorem no_windows_one_best (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : alpha rows < beta rows) (hf : SomeFinite rows) :
    ∃! p : ℝ × ℝ, IsBest rows p.1 p.2 := by
  obtain ⟨α, β, A⟩ := ages_of hl hw h
  have ex : ∃ a b, IsBest rows a b := by
    have hab : α - 1 < β + 1 := by linarith [A.lt]
    refine exists_best_of_above A ⟨lineOf (α - 1) (β + 1), (mem_tri hab).2 ⟨by linarith, by linarith⟩, lineOf_pos hab, fun P hP h0 => ?_⟩
    have : value rows P = 0 := by
      obtain ⟨row, hrow, hk⟩ := hf
      refine List.prod_eq_zero (List.mem_map.2 ⟨row, hrow, ?_⟩)
      have hv : rowValue P row = 0 := by
        obtain ⟨seen, t, r, w⟩ := row
        rcases hk with ⟨x, hx⟩ | ⟨s, e, hx⟩
        · obtain rfl : seen = .failedAt x := hx
          exact h0
        · obtain rfl : seen = .within (s : WithBot ℝ) (e : WithTop ℝ) := hx
          have hh : ∀ x, height P x = P.2 := fun x => by rw [height, h0]; ring
          have h1 := hP.2.1
          have h2 := hP.2.2
          rw [hh] at h1 h2
          show min 1 (height P e) - max 0 (height P s) = 0
          rw [hh, hh, min_eq_right h2, max_eq_right h1, sub_self]
      rw [hv, zero_rpow (hl row hrow).1.ne']
    rw [this]; exact wide_possible A
  obtain ⟨a, b, hB⟩ := ex
  refine ⟨(a, b), hB, fun q hq => ?_⟩
  obtain ⟨h1, h2⟩ := one_only A hq hB
  exact Prod.ext h1 h2

/-! ## (d) -/

/-- All units are found failed or still running. -/
def OnlyCensored (rows : List Row) : Prop :=
  ∀ row ∈ rows, (∃ e : ℝ, row.seen = .within ⊥ (e : WithTop ℝ)) ∨ ∃ s : ℝ, row.seen = .within (s : WithBot ℝ) ⊤

/-- The weight of a row of units found failed, 0 for any other. -/
def foundWeight (row : Row) : ℝ :=
  match row.seen with
  | .within ⊥ (_ : ℝ) => row.w
  | _ => 0

/-- The weight of a row of units still running, 0 for any other. -/
def runningWeight (row : Row) : ℝ :=
  match row.seen with
  | .within (_ : ℝ) ⊤ => row.w
  | _ => 0

/-- Weight times age for units found failed. -/
def foundAge (row : Row) : ℝ :=
  match row.seen with
  | .within ⊥ (e : ℝ) => row.w * e
  | _ => 0

/-- Weight times age for units still running. -/
def runningAge (row : Row) : ℝ :=
  match row.seen with
  | .within (s : ℝ) ⊤ => row.w * s
  | _ => 0

/-- The mean age of the units found failed. -/
noncomputable def meanFound (rows : List Row) : ℝ := (rows.map foundAge).sum / (rows.map foundWeight).sum

/-- The mean age of the units still running. -/
noncomputable def meanRunning (rows : List Row) : ℝ := (rows.map runningAge).sum / (rows.map runningWeight).sum

/-- The share `v₀` found failed. -/
noncomputable def shareFound (rows : List Row) : ℝ := (rows.map foundWeight).sum / ((rows.map foundWeight).sum + (rows.map runningWeight).sum)

lemma foundWeight_nonneg (hl : ∀ row ∈ rows, row.Legal) : ∀ row ∈ rows, 0 ≤ foundWeight row := by
  intro row hrow
  unfold foundWeight
  split
  · exact (hl row hrow).1.le
  · exact le_rfl

lemma runningWeight_nonneg (hl : ∀ row ∈ rows, row.Legal) : ∀ row ∈ rows, 0 ≤ runningWeight row := by
  intro row hrow
  unfold runningWeight
  split
  · exact (hl row hrow).1.le
  · exact le_rfl

lemma sum_pos_of {f : Row → ℝ} (h : ∀ row ∈ rows, 0 ≤ f row) {row : Row} (hrow : row ∈ rows) (hp : 0 < f row) : 0 < (rows.map f).sum :=
  hp.trans_le (List.single_le_sum (by simpa using h) _ (List.mem_map_of_mem hrow))

/-- Both kinds are there, one found failed at `α` and one still running at `β`. -/
lemma both_kinds (A : Ages rows α β) (hc : OnlyCensored rows) :
    (∃ row ∈ rows, row.seen = .within ⊥ (α : WithTop ℝ)) ∧ ∃ row ∈ rows, row.seen = .within (β : WithBot ℝ) ⊤ := by
  have hle : alpha rows ≤ beta rows := by rw [A.low, A.high]; exact EReal.coe_le_coe_iff.2 A.lt.le
  obtain ⟨α', β', h1, h2, ⟨p, hp, h3⟩, ⟨q, hq, h4⟩⟩ := real_ages hle
  obtain rfl : α = α' := EReal.coe_injective (A.low.symm.trans h1)
  obtain rfl : β = β' := EReal.coe_injective (A.high.symm.trans h2)
  refine ⟨⟨p, hp, ?_⟩, ⟨q, hq, ?_⟩⟩
  · rcases hc p hp with ⟨e, he⟩ | ⟨s, hs⟩
    · rw [stop, he] at h3; rw [he, EReal.coe_injective h3]
    · rw [stop, hs] at h3; exact absurd h3 (EReal.coe_ne_top _).symm
  · rcases hc q hq with ⟨e, he⟩ | ⟨s, hs⟩
    · rw [begin, he] at h4; exact absurd h4 (EReal.coe_ne_bot _).symm
    · rw [begin, hs] at h4; rw [hs, EReal.coe_injective h4]

lemma weights_pos (A : Ages rows α β) (hc : OnlyCensored rows) : 0 < (rows.map foundWeight).sum ∧ 0 < (rows.map runningWeight).sum := by
  obtain ⟨⟨p, hp, h1⟩, ⟨q, hq, h2⟩⟩ := both_kinds A hc
  refine ⟨sum_pos_of (foundWeight_nonneg A.legal) hp ?_, sum_pos_of (runningWeight_nonneg A.legal) hq ?_⟩
  · rw [foundWeight, h1]; exact (A.legal p hp).1
  · rw [runningWeight, h2]; exact (A.legal q hq).1

lemma shareFound_mem (A : Ages rows α β) (hc : OnlyCensored rows) : 0 < shareFound rows ∧ shareFound rows < 1 := by
  obtain ⟨h1, h2⟩ := weights_pos A hc
  exact ⟨div_pos h1 (by linarith), (div_lt_one (by linarith)).2 (by linarith)⟩

/-- The slope of the log-likelihood in `u` at `(0, v₀)`. -/
noncomputable def sideSlope (rows : List Row) : ℝ :=
  (rows.map foundAge).sum / shareFound rows - (rows.map runningAge).sum / (1 - shareFound rows)

lemma sideSlope_eq (A : Ages rows α β) (hc : OnlyCensored rows) :
    sideSlope rows = ((rows.map foundWeight).sum + (rows.map runningWeight).sum) * (meanFound rows - meanRunning rows) := by
  obtain ⟨h1, h2⟩ := weights_pos A hc
  have h3 : 1 - shareFound rows = (rows.map runningWeight).sum / ((rows.map foundWeight).sum + (rows.map runningWeight).sum) := by
    unfold shareFound; field_simp; ring
  rw [sideSlope, h3, shareFound, meanFound, meanRunning]
  field_simp

/-- What the tangent at `(0, v₀)` gives a row. -/
noncomputable def tangent (v0 : ℝ) (P : ℝ × ℝ) (row : Row) : ℝ :=
  foundWeight row * log v0 + runningWeight row * log (1 - v0)
    + (foundAge row * P.1 + foundWeight row * (P.2 - v0)) / v0 - (runningAge row * P.1 + runningWeight row * (P.2 - v0)) / (1 - v0)

lemma tangent_sum (A : Ages rows α β) (hc : OnlyCensored rows) (P : ℝ × ℝ) :
    (rows.map (tangent (shareFound rows) P)).sum
      = (rows.map foundWeight).sum * log (shareFound rows) + (rows.map runningWeight).sum * log (1 - shareFound rows) + sideSlope rows * P.1 := by
  have split : ∀ v0 : ℝ, ∀ l : List Row, (l.map (tangent v0 P)).sum = (l.map foundWeight).sum * log v0 + (l.map runningWeight).sum * log (1 - v0)
      + ((l.map foundAge).sum * P.1 + (l.map foundWeight).sum * (P.2 - v0)) / v0
        - ((l.map runningAge).sum * P.1 + (l.map runningWeight).sum * (P.2 - v0)) / (1 - v0) := by
    intro v0 l
    induction l with
    | nil => simp
    | cons r l ih => simp only [List.map_cons, List.sum_cons, ih, tangent]; ring
  obtain ⟨h1, h2⟩ := weights_pos A hc
  obtain ⟨h3, h4⟩ := shareFound_mem A hc
  have h5 : (rows.map foundWeight).sum / shareFound rows = (rows.map runningWeight).sum / (1 - shareFound rows) := by
    have h6 : 1 - shareFound rows = (rows.map runningWeight).sum / ((rows.map foundWeight).sum + (rows.map runningWeight).sum) := by
      unfold shareFound; field_simp; ring
    rw [h6, shareFound]; field_simp
  rw [split, sideSlope, add_div, add_div, mul_div_right_comm (rows.map foundWeight).sum, mul_div_right_comm (rows.map runningWeight).sum, h5]
  ring

lemma log_tangent {x v : ℝ} (hx : 0 < x) (hv : 0 < v) : log x ≤ log v + (x - v) / v ∧ (x ≠ v → log x < log v + (x - v) / v) := by
  have h1 : 0 < x / v := div_pos hx hv
  have e : (x - v) / v = x / v - 1 := by field_simp
  have e2 : log x = log v + log (x / v) := by rw [log_div hx.ne' hv.ne']; ring
  rw [e, e2]
  refine ⟨by linarith [log_le_sub_one_of_pos h1], fun hne => ?_⟩
  have : x / v ≠ 1 := fun h2 => hne ((div_eq_one_iff_eq hv.ne').1 h2)
  linarith [log_lt_sub_one_of_pos h1 this]

/-- A row is below the tangent, strictly unless the share failed at its age is `v₀`. -/
lemma row_le_tangent (A : Ages rows α β) (hc : OnlyCensored rows) {row : Row} (hrow : row ∈ rows) (hp : 0 < rowValue P row) :
    row.w * log (rowValue P row) ≤ tangent (shareFound rows) P row ∧
      ((∃ e : ℝ, row.seen = .within ⊥ (e : WithTop ℝ) ∧ height P e ≠ shareFound rows) ∨ (∃ s : ℝ, row.seen = .within (s : WithBot ℝ) ⊤ ∧ height P s ≠ shareFound rows) →
        row.w * log (rowValue P row) < tangent (shareFound rows) P row) := by
  obtain ⟨h3, h4⟩ := shareFound_mem A hc
  set v0 := shareFound rows
  have hw := (A.legal row hrow).1
  have hk := hc row hrow
  obtain ⟨seen, t, r, w⟩ := row
  change 0 < w at hw
  rcases hk with ⟨e, he⟩ | ⟨s, hs⟩
  · obtain rfl : seen = .within ⊥ (e : WithTop ℝ) := he
    have e1 : rowValue P ⟨.within ⊥ (e : WithTop ℝ), t, r, w⟩ = min 1 (height P e) := sub_zero _
    have e2 : tangent v0 P ⟨.within ⊥ (e : WithTop ℝ), t, r, w⟩ = w * (log v0 + (height P e - v0) / v0) := by
      show w * log v0 + 0 * log (1 - v0) + (w * e * P.1 + w * (P.2 - v0)) / v0 - (0 * P.1 + 0 * (P.2 - v0)) / (1 - v0) = _
      unfold height; ring
    rw [e1] at hp ⊢
    rw [e2]
    show w * _ ≤ _ ∧ (_ → w * _ < _)
    have h5 : 0 < height P e := (lt_min_iff.1 hp).2
    have h6 := log_le_log hp (min_le_right 1 (height P e))
    refine ⟨mul_le_mul_of_nonneg_left (h6.trans (log_tangent h5 h3).1) hw.le, ?_⟩
    rintro (⟨e', h7, h8⟩ | ⟨s, h7, -⟩)
    · obtain rfl : e = e' := WithTop.coe_injective (Seen.within.inj h7).2
      exact mul_lt_mul_of_pos_left (h6.trans_lt ((log_tangent h5 h3).2 h8)) hw
    · exact absurd (Seen.within.inj h7).2 (WithTop.coe_ne_top)
  · obtain rfl : seen = .within (s : WithBot ℝ) ⊤ := hs
    have e1 : rowValue P ⟨.within (s : WithBot ℝ) ⊤, t, r, w⟩ = 1 - max 0 (height P s) := rfl
    have e2 : tangent v0 P ⟨.within (s : WithBot ℝ) ⊤, t, r, w⟩ = w * (log (1 - v0) + ((1 - height P s) - (1 - v0)) / (1 - v0)) := by
      show 0 * log v0 + w * log (1 - v0) + (0 * P.1 + 0 * (P.2 - v0)) / v0 - (w * s * P.1 + w * (P.2 - v0)) / (1 - v0) = _
      unfold height; ring
    rw [e1] at hp ⊢
    rw [e2]
    show w * _ ≤ _ ∧ (_ → w * _ < _)
    have h5 : 0 < 1 - height P s := hp.trans_le (sub_le_sub_left (le_max_right _ _) _)
    have h6 := log_le_log hp (sub_le_sub_left (le_max_right 0 (height P s)) 1)
    refine ⟨mul_le_mul_of_nonneg_left (h6.trans (log_tangent h5 (by linarith)).1) hw.le, ?_⟩
    rintro (⟨e, h7, -⟩ | ⟨s', h7, h8⟩)
    · exact absurd (Seen.within.inj h7).1 (WithBot.coe_ne_bot)
    · obtain rfl : s = s' := WithBot.coe_injective (Seen.within.inj h7).1
      exact mul_lt_mul_of_pos_left (h6.trans_lt ((log_tangent h5 (by linarith)).2 fun h9 => h8 (by linarith))) hw

/-- The value at `(0, v₀)`. -/
lemma side_value (A : Ages rows α β) (hc : OnlyCensored rows) :
    (∀ row ∈ rows, 0 < rowValue ((0:ℝ), shareFound rows) row) ∧
      log (value rows ((0:ℝ), shareFound rows)) = (rows.map foundWeight).sum * log (shareFound rows) + (rows.map runningWeight).sum * log (1 - shareFound rows) := by
  obtain ⟨h3, h4⟩ := shareFound_mem A hc
  set v0 := shareFound rows
  have hh : ∀ x, height ((0:ℝ), v0) x = v0 := fun x => by simp [height]
  have each : ∀ row ∈ rows, 0 < rowValue ((0:ℝ), v0) row ∧ row.w * log (rowValue ((0:ℝ), v0) row) = foundWeight row * log v0 + runningWeight row * log (1 - v0) := by
    intro row hrow
    have hk := hc row hrow
    obtain ⟨seen, t, r, w⟩ := row
    rcases hk with ⟨e, he⟩ | ⟨s, hs⟩
    · obtain rfl : seen = .within ⊥ (e : WithTop ℝ) := he
      have e1 : rowValue ((0:ℝ), v0) ⟨.within ⊥ (e : WithTop ℝ), t, r, w⟩ = v0 := by
        show min 1 (height ((0:ℝ), v0) e) - 0 = v0
        rw [hh, min_eq_right h4.le, sub_zero]
      rw [e1]; refine ⟨h3, ?_⟩
      show w * log v0 = w * log v0 + 0 * log (1 - v0); ring
    · obtain rfl : seen = .within (s : WithBot ℝ) ⊤ := hs
      have e1 : rowValue ((0:ℝ), v0) ⟨.within (s : WithBot ℝ) ⊤, t, r, w⟩ = 1 - v0 := by
        show 1 - max 0 (height ((0:ℝ), v0) s) = 1 - v0
        rw [hh, max_eq_right h3.le]
      rw [e1]; refine ⟨by linarith, ?_⟩
      show w * log (1 - v0) = 0 * log v0 + w * log (1 - v0); ring
  refine ⟨fun row hrow => (each row hrow).1, ?_⟩
  rw [log_value fun row hrow => (each row hrow).1]
  have : (rows.map fun row => row.w * log (rowValue ((0:ℝ), v0) row)) = rows.map fun row => foundWeight row * log v0 + runningWeight row * log (1 - v0) :=
    List.map_congr_left fun row hrow => (each row hrow).2
  rw [this, lin_sum]

lemma side_mem (A : Ages rows α β) (hc : OnlyCensored rows) : ((0:ℝ), shareFound rows) ∈ Tri α β := by
  obtain ⟨h3, h4⟩ := shareFound_mem A hc
  exact ⟨le_rfl, by simp [height, h3.le], by simp [height, h4.le]⟩

/-- No line of the triangle is above the tangent at `(0, v₀)`, and those with `u > 0` are below it. -/
lemma below_tangent (A : Ages rows α β) (hc : OnlyCensored rows) (hP : P ∈ Tri α β) (hv : 0 < value rows P) :
    log (value rows P) ≤ log (value rows ((0:ℝ), shareFound rows)) + sideSlope rows * P.1 ∧
      (0 < P.1 → log (value rows P) < log (value rows ((0:ℝ), shareFound rows)) + sideSlope rows * P.1) := by
  have rP := (value_pos_iff A hP).1 hv
  rw [(side_value A hc).2, ← tangent_sum A hc, log_value rP]
  refine ⟨List.sum_le_sum fun row hrow => (row_le_tangent A hc hrow (rP row hrow)).1, fun h0 => ?_⟩
  obtain ⟨⟨p, hp, h1⟩, ⟨q, hq, h2⟩⟩ := both_kinds A hc
  refine List.sum_lt_sum _ _ (fun row hrow => (row_le_tangent A hc hrow (rP row hrow)).1) ?_
  by_cases h3 : height P α = shareFound rows
  · refine ⟨q, hq, (row_le_tangent A hc hq (rP q hq)).2 (Or.inr ⟨β, h2, fun h4 => ?_⟩)⟩
    exact absurd (height_strict h0 A.lt) (by rw [h3, h4]; exact lt_irrefl _)
  · exact ⟨p, hp, (row_le_tangent A hc hp (rP p hp)).2 (Or.inl ⟨α, h1, h3⟩)⟩

lemma side_near (A : Ages rows α β) (hc : OnlyCensored rows) : ∀ᶠ u in 𝓝 (0:ℝ), ∀ x ∈ ({α, β} : Set ℝ), 0 < height (u, shareFound rows) x ∧ height (u, shareFound rows) x < 1 := by
  obtain ⟨h3, h4⟩ := shareFound_mem A hc
  have one : ∀ x : ℝ, ∀ᶠ u in 𝓝 (0:ℝ), 0 < height (u, shareFound rows) x ∧ height (u, shareFound rows) x < 1 := by
    intro x
    have hcont : Continuous fun u : ℝ => height (u, shareFound rows) x := by unfold height; fun_prop
    have h0 : height ((0:ℝ), shareFound rows) x = shareFound rows := by simp [height]
    have l1 := hcont.tendsto 0
    simp only [h0] at l1
    exact (l1.eventually (lt_mem_nhds h3)).and (l1.eventually (gt_mem_nhds h4))
  filter_upwards [one α, one β] with u h1 h2 x hx
  rcases hx with rfl | hx
  · exact h1
  · rw [mem_singleton_iff.1 hx]; exact h2

/-- **Theorem 3 (d)** of uniform_any.rst, one best answer. Without windows, if `α < β` and all units are found failed or still running, with the mean age of those found failed above that of those still running, there is exactly one best answer. -/
theorem no_windows_censored_one_best (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : alpha rows < beta rows) (hc : OnlyCensored rows)
    (hm : meanRunning rows < meanFound rows) : ∃! p : ℝ × ℝ, IsBest rows p.1 p.2 := by
  obtain ⟨α, β, A⟩ := ages_of hl hw h
  obtain ⟨h3, h4⟩ := shareFound_mem A hc
  obtain ⟨w1, w2⟩ := weights_pos A hc
  have hD : 0 < sideSlope rows := by rw [sideSlope_eq A hc]; exact mul_pos (by linarith) (sub_pos.2 hm)
  set v0 := shareFound rows with hv0
  -- along `(u, v₀)` the log-likelihood has the slope `sideSlope` at 0
  have rows0 := (side_value A hc).1
  have near : ∀ᶠ u in 𝓝 (0:ℝ), ∀ row ∈ rows, 0 < rowValue (u, v0) row := by
    have : ∀ row ∈ rows, ∀ᶠ u in 𝓝 (0:ℝ), 0 < rowValue (u, v0) row := by
      intro row hrow
      have hcont : Continuous fun u : ℝ => rowValue (u, v0) row := (rowValue_continuous row).comp (by fun_prop)
      exact (hcont.tendsto 0).eventually (lt_mem_nhds (rows0 row hrow))
    exact (List.finite_toSet rows).eventually_all.2 this
  have hder : HasDerivAt (fun u : ℝ => (rows.map fun row => row.w * log (rowValue (u, v0) row)).sum) (sideSlope rows) 0 := by
    have each : ∀ row ∈ rows, HasDerivAt (fun u : ℝ => row.w * log (rowValue (u, v0) row)) (foundAge row / v0 - runningAge row / (1 - v0)) 0 := by
      intro row hrow
      have hk := hc row hrow
      have hline : ∀ x : ℝ, HasDerivAt (fun u : ℝ => height (u, v0) x) x 0 := by
        intro x
        have := ((hasDerivAt_id (0:ℝ)).mul_const x).add_const v0
        simpa [height] using this
      have hh : ∀ x : ℝ, height ((0:ℝ), v0) x = v0 := fun x => by simp [height]
      obtain ⟨seen, t, r, w⟩ := row
      rcases hk with ⟨e, he⟩ | ⟨s, hs⟩
      · obtain rfl : seen = .within ⊥ (e : WithTop ℝ) := he
        have k1 := ((hline e).log (by rw [hh]; exact h3.ne')).const_mul w
        rw [hh] at k1
        have k2 : (fun u : ℝ => w * log (rowValue (u, v0) ⟨.within ⊥ (e : WithTop ℝ), t, r, w⟩)) =ᶠ[𝓝 0] fun u => w * log (height (u, v0) e) := by
          have hcont : Continuous fun u : ℝ => height (u, v0) e := by unfold height; fun_prop
          have l1 := hcont.tendsto 0
          simp only [hh] at l1
          filter_upwards [l1.eventually (gt_mem_nhds h4)] with u hu
          show w * log (min 1 (height (u, v0) e) - 0) = _
          rw [sub_zero, min_eq_right hu.le]
        refine (k1.congr_of_eventuallyEq k2).congr_deriv ?_
        show w * (e / v0) = w * e / v0 - 0 / (1 - v0); ring
      · obtain rfl : seen = .within (s : WithBot ℝ) ⊤ := hs
        have k1 := (((hline s).const_sub 1).log (by rw [hh]; linarith)).const_mul w
        rw [hh] at k1
        have k2 : (fun u : ℝ => w * log (rowValue (u, v0) ⟨.within (s : WithBot ℝ) ⊤, t, r, w⟩)) =ᶠ[𝓝 0] fun u => w * log (1 - height (u, v0) s) := by
          have hcont : Continuous fun u : ℝ => height (u, v0) s := by unfold height; fun_prop
          have l1 := hcont.tendsto 0
          simp only [hh] at l1
          filter_upwards [l1.eventually (lt_mem_nhds h3)] with u hu
          show w * log (1 - max 0 (height (u, v0) s)) = _
          rw [max_eq_right hu.le]
        refine (k1.congr_of_eventuallyEq k2).congr_deriv ?_
        show w * (-s / (1 - v0)) = 0 / v0 - w * s / (1 - v0); ring
    have tot : HasDerivAt (fun u : ℝ => (rows.map fun row => row.w * log (rowValue (u, v0) row)).sum) (rows.map fun row => foundAge row / v0 - runningAge row / (1 - v0)).sum 0 := by
      have gen : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) →
          HasDerivAt (fun u : ℝ => (l.map fun row => row.w * log (rowValue (u, v0) row)).sum) (l.map fun row => foundAge row / v0 - runningAge row / (1 - v0)).sum 0 := by
        intro l
        induction l with
        | nil => intro _; simpa using hasDerivAt_const (0:ℝ) (0:ℝ)
        | cons r l ih =>
          intro hsub
          simp only [List.map_cons, List.sum_cons]
          exact (each r (hsub r (by simp))).add (ih fun q hq => hsub q (by simp [hq]))
      exact gen rows fun _ h => h
    refine tot.congr_deriv ?_
    have := lin_sum foundAge runningAge (1 / v0) (-(1 / (1 - v0))) rows
    rw [sideSlope, ← hv0]
    calc _ = (rows.map fun row => foundAge row * (1 / v0) + runningAge row * (-(1 / (1 - v0)))).sum := by
          congr 1; exact List.map_congr_left fun row _ => by ring
      _ = _ := by rw [this]; ring
  -- so some law near `u = 0` is above it
  have up : ∀ᶠ u in 𝓝[>] (0:ℝ), (rows.map fun row => row.w * log (rowValue ((0:ℝ), v0) row)).sum < (rows.map fun row => row.w * log (rowValue (u, v0) row)).sum := by
    have l1 := hder.tendsto_slope.mono_left (nhdsWithin_mono (0:ℝ) (s := Ioi 0) (fun u hu => (mem_Ioi.1 hu).ne'))
    filter_upwards [l1.eventually (lt_mem_nhds hD), self_mem_nhdsWithin] with u hu h0
    rw [slope_def_field, sub_zero] at hu
    have := (div_pos_iff_of_pos_right h0).1 hu
    linarith
  obtain ⟨u, ⟨⟨hu1, hu2⟩, hu3⟩, hu0⟩ := (((up.and ((near.filter_mono nhdsWithin_le_nhds))).and ((side_near A hc).filter_mono nhdsWithin_le_nhds)).and self_mem_nhdsWithin).exists
  have hu0 : 0 < u := hu0
  have hT : (u, v0) ∈ Tri α β := ⟨hu0.le, (hu3 α (by simp)).1.le, (hu3 β (by simp)).2.le⟩
  have hv : 0 < value rows (u, v0) := (value_pos_iff A hT).2 hu2
  have hs : 0 < value rows ((0:ℝ), v0) := (value_pos_iff A (side_mem A hc)).2 rows0
  have above : value rows ((0:ℝ), v0) < value rows (u, v0) := by
    rw [← log_lt_log_iff hs hv, log_value rows0, log_value hu2]; exact hu1
  obtain ⟨a, b, hB⟩ := exists_best_of_above A ⟨(u, v0), hT, hu0, fun P hP h0 => by
    refine lt_of_le_of_lt ?_ above
    rcases (value_nonneg A hP).lt_or_eq with h5 | h5
    · rw [← log_le_log_iff h5 hs]
      have := (below_tangent A hc hP h5).1
      rw [h0, mul_zero, add_zero] at this; exact this
    · rw [← h5]; exact hs.le⟩
  refine ⟨(a, b), hB, fun q hq => ?_⟩
  obtain ⟨h1, h2⟩ := one_only A hq hB
  exact Prod.ext h1 h2

/-- **Theorem 3 (d)** of uniform_any.rst, none. If the mean age of the units found failed is not above that of those still running, there is no best answer. -/
theorem no_windows_censored_none (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : alpha rows < beta rows) (hc : OnlyCensored rows)
    (hm : meanFound rows ≤ meanRunning rows) : ¬∃ a b, IsBest rows a b := by
  rintro ⟨a, b, hB⟩
  obtain ⟨α, β, A⟩ := ages_of hl hw h
  obtain ⟨w1, w2⟩ := weights_pos A hc
  have hD : sideSlope rows ≤ 0 := by rw [sideSlope_eq A hc]; exact mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
  obtain ⟨hT, hv, hmax⟩ := line_of_best A hB
  have h0 := lineOf_pos hB.1
  have h1 := (below_tangent A hc hT hv).2 h0
  have hs : 0 < value rows ((0:ℝ), shareFound rows) := (value_pos_iff A (side_mem A hc)).2 (side_value A hc).1
  have h2 : value rows (lineOf a b) < value rows ((0:ℝ), shareFound rows) := by
    rw [← log_lt_log_iff hv hs]
    have := mul_nonpos_of_nonpos_of_nonneg hD h0.le
    linarith
  -- laws come as near as one likes to `(0, v₀)`
  have hcont : Continuous fun u : ℝ => value rows (u, shareFound rows) := (value_continuous hl).comp (by fun_prop)
  have l1 := (hcont.tendsto 0).eventually (lt_mem_nhds h2)
  obtain ⟨u, ⟨hu1, hu3⟩, hu0⟩ := (((l1.and (side_near A hc)).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
  have hu0 : 0 < u := hu0
  exact absurd (hmax (u, shareFound rows) ⟨hu0.le, (hu3 α (by simp)).1.le, (hu3 β (by simp)).2.le⟩ hu0) (not_le.2 hu1)

end Surpyval.UniformAnyThree

#print axioms Surpyval.UniformAnyThree.no_windows_level
#print axioms Surpyval.UniformAnyThree.no_windows_many
#print axioms Surpyval.UniformAnyThree.no_windows_one_best
#print axioms Surpyval.UniformAnyThree.no_windows_censored_one_best
#print axioms Surpyval.UniformAnyThree.no_windows_censored_none
