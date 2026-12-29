import SurpyvalProofs.UniformAnyLimits

/-!
# The Uniform for any data: the cells

**Theorem 6** of `docs/proofs/uniform_any.rst`. Order all ends of ranges and windows. While `a` and `b` each stay between two neighbours, the log-likelihood is `f b + g a + const - M log (b - a)`.

* `SameCell rows a₀ b₀ a b`: every end of a range or a window lies on the same side of `a` as of `a₀`, and of `b` as of `b₀`.
* `cellEnd` is `f`, a sum of logs of `b - s` and `b - t`; `cellStart` is `g`, of `e - a` and `r - a`; `cellRest` is a constant; `cellWeight` is `M`, the weight of the units whose window holds `[a, b]` and whose range does not (a known age never does).
* `cell_formula`: the formula. `cell_best`: a best answer inside such a cell has `f' b = M / (b - a)` and `g' a = -M / (b - a)`.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyCells

open UniformAnyDefinitions UniformAnyLines UniformAnyOneAge

/-! ## One interval -/

/-- `(s, e]` holds the law of `[a, b]`. -/
def Holds (a b : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : Prop := s < (a : WithBot ℝ) ∧ (b : WithTop ℝ) < e

open Classical in
/-- `log (b - s)` for an interval that begins after `a` and ends after `b`. -/
noncomputable def endLog (a₀ b₀ : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) (b : ℝ) : ℝ :=
  if ¬s < (a₀ : WithBot ℝ) ∧ (b₀ : WithTop ℝ) < e then log (b - s.unbotD 0) else 0

open Classical in
/-- `log (e - a)` for an interval that begins before `a` and ends before `b`. -/
noncomputable def startLog (a₀ b₀ : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) (a : ℝ) : ℝ :=
  if s < (a₀ : WithBot ℝ) ∧ ¬(b₀ : WithTop ℝ) < e then log (e.untopD 0 - a) else 0

open Classical in
/-- `log (e - s)` for an interval inside `[a, b]`. -/
noncomputable def restLog (a₀ b₀ : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : ℝ :=
  if ¬s < (a₀ : WithBot ℝ) ∧ ¬(b₀ : WithTop ℝ) < e then log (e.untopD 0 - s.unbotD 0) else 0

open Classical in
/-- 1 for an interval that holds `[a, b]`. -/
noncomputable def holdsOne (a₀ b₀ : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : ℝ := if Holds a₀ b₀ s e then 1 else 0

/-- The ends of `(s, e]` lie on the same sides of `a` and `b` as of `a₀` and `b₀`. -/
def SameSides (a₀ b₀ a b : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : Prop :=
  (s < (a : WithBot ℝ) ↔ s < (a₀ : WithBot ℝ)) ∧ ((b : WithTop ℝ) < e ↔ (b₀ : WithTop ℝ) < e)

lemma lower_of_lt {a : ℝ} {s : WithBot ℝ} (h : s < (a : WithBot ℝ)) : lower a s = a := by
  induction s with
  | bot => rfl
  | coe s => exact max_eq_left (WithBot.coe_lt_coe.1 h).le

lemma lower_of_not {a : ℝ} {s : WithBot ℝ} (h : ¬s < (a : WithBot ℝ)) : lower a s = s.unbotD 0 := by
  induction s with
  | bot => exact (h (WithBot.bot_lt_coe a)).elim
  | coe s => exact max_eq_right (WithBot.coe_le_coe.1 (not_lt.1 h))

lemma upper_of_lt {b : ℝ} {e : WithTop ℝ} (h : (b : WithTop ℝ) < e) : upper b e = b := by
  induction e with
  | top => rfl
  | coe e => exact min_eq_left (WithTop.coe_lt_coe.1 h).le

lemma upper_of_not {b : ℝ} {e : WithTop ℝ} (h : ¬(b : WithTop ℝ) < e) : upper b e = e.untopD 0 := by
  induction e with
  | top => exact (h (WithTop.coe_lt_top b)).elim
  | coe e => exact min_eq_right (WithTop.coe_le_coe.1 (not_lt.1 h))

/-- The four formulas of a length at once. -/
lemma log_len {a₀ b₀ a b : ℝ} {s : WithBot ℝ} {e : WithTop ℝ} (h : SameSides a₀ b₀ a b s e) (hp : 0 < len a b s e) :
    log (len a b s e) = endLog a₀ b₀ s e b + startLog a₀ b₀ s e a + restLog a₀ b₀ s e + holdsOne a₀ b₀ s e * log (b - a) := by
  rw [len_eq (len_pos_iff.1 hp).le]
  unfold endLog startLog restLog holdsOne Holds
  by_cases h1 : s < (a₀ : WithBot ℝ) <;> by_cases h2 : (b₀ : WithTop ℝ) < e
  · rw [lower_of_lt (h.1.2 h1), upper_of_lt (h.2.2 h2)]; simp [h1, h2]
  · rw [lower_of_lt (h.1.2 h1), upper_of_not (fun h3 => h2 (h.2.1 h3))]; simp [h1, h2]
  · rw [lower_of_not (fun h3 => h1 (h.1.1 h3)), upper_of_lt (h.2.2 h2)]; simp [h1, h2]
  · rw [lower_of_not (fun h3 => h1 (h.1.1 h3)), upper_of_not (fun h3 => h2 (h.2.1 h3))]; simp [h1, h2]

/-! ## All rows -/

/-- Every end of a range or a window lies on the same side of `a` as of `a₀`, and of `b` as of `b₀`. -/
def SameCell (rows : List Row) (a₀ b₀ a b : ℝ) : Prop :=
  ∀ row ∈ rows, SameSides a₀ b₀ a b row.t row.r ∧ ∀ s e, row.seen = .within s e → SameSides a₀ b₀ a b s e

/-- A sum over the ranges less that over the windows, with the weights. -/
noncomputable def overRows (rows : List Row) (F : WithBot ℝ → WithTop ℝ → ℝ) : ℝ :=
  (rows.map fun row => row.w * ((match row.seen with
    | .failedAt _ => 0
    | .within s e => F s e) - F row.t row.r)).sum

/-- The page's `f`. -/
noncomputable def cellEnd (rows : List Row) (a₀ b₀ b : ℝ) : ℝ := overRows rows fun s e => endLog a₀ b₀ s e b

/-- The page's `g`. -/
noncomputable def cellStart (rows : List Row) (a₀ b₀ a : ℝ) : ℝ := overRows rows fun s e => startLog a₀ b₀ s e a

/-- The page's constant. -/
noncomputable def cellRest (rows : List Row) (a₀ b₀ : ℝ) : ℝ := overRows rows fun s e => restLog a₀ b₀ s e

open Classical in
/-- The page's `M`: the weight of the units whose window holds `[a, b]` and whose range does not. A known age never does. -/
noncomputable def cellWeight (rows : List Row) (a₀ b₀ : ℝ) : ℝ :=
  (rows.map fun row => if Holds a₀ b₀ row.t row.r ∧ ¬(∃ s e, row.seen = .within s e ∧ Holds a₀ b₀ s e) then row.w else 0).sum

variable {rows : List Row} {a₀ b₀ a b : ℝ}

lemma overRows_add (F G : WithBot ℝ → WithTop ℝ → ℝ) : overRows rows F + overRows rows G = overRows rows fun s e => F s e + G s e := by
  unfold overRows
  induction rows with
  | nil => simp
  | cons r l ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [← ih]
    cases r.seen <;> simp only <;> ring

lemma overRows_mul (F : WithBot ℝ → WithTop ℝ → ℝ) (c : ℝ) : overRows rows (fun s e => F s e * c) = overRows rows F * c := by
  unfold overRows
  induction rows with
  | nil => simp
  | cons r l ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    cases r.seen <;> simp only <;> ring

lemma weight_eq (hl : ∀ row ∈ rows, row.Legal) : overRows rows (holdsOne a₀ b₀) = -cellWeight rows a₀ b₀ := by
  unfold overRows cellWeight
  induction rows with
  | nil => simp
  | cons row l ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih fun q hq => hl q (by simp [hq]), neg_add]
    congr 1
    have h := hl row (by simp)
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x =>
      by_cases h1 : Holds a₀ b₀ t r <;> simp [holdsOne, h1]
    | within s e =>
      by_cases h2 : Holds a₀ b₀ s e
      · have h1 : Holds a₀ b₀ t r := ⟨h.2.1.trans_lt h2.1, h2.2.trans_le h.2.2.1⟩
        simp [holdsOne, h1, h2]
      · by_cases h1 : Holds a₀ b₀ t r <;> simp [holdsOne, h1, h2]

/-- **Theorem 6** of uniform_any.rst, the formula. While `a` and `b` stay between the same neighbours among the ends of the ranges and windows, the log-likelihood is a function of `b`, a function of `a`, a constant, and `-M log (b - a)`. -/
theorem cell_formula (hl : ∀ row ∈ rows, row.Legal) (hab : a < b) (hp : ∀ row ∈ rows, row.Possible a b) (hc : ∀ row ∈ rows, row.Clear a)
    (hs : SameCell rows a₀ b₀ a b) :
    log (lik rows a b) = cellEnd rows a₀ b₀ b + cellStart rows a₀ b₀ a + cellRest rows a₀ b₀ - cellWeight rows a₀ b₀ * log (b - a) := by
  rw [(uniform_log_lik hab hl hp hc).2]
  have e : logLik rows a b = overRows rows fun s e => endLog a₀ b₀ s e b + startLog a₀ b₀ s e a + restLog a₀ b₀ s e + holdsOne a₀ b₀ s e * log (b - a) := by
    unfold logLik overRows
    congr 1
    refine List.map_congr_left fun row hrow => ?_
    have hw := window_pos hab (hl row hrow) (hp row hrow) (hc row hrow)
    have h1 := log_len (hs row hrow).1 hw
    have h2 := (hs row hrow).2
    have h3 := hp row hrow
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x => show w * -log (len a b t r) = _; rw [h1]; simp only; ring
    | within s e =>
      show w * (log (len a b s e) - log (len a b t r)) = _
      rw [h1, log_len (h2 s e rfl) h3]
  have e2 := weight_eq (a₀ := a₀) (b₀ := b₀) hl
  rw [e, ← overRows_add (F := fun s e => endLog a₀ b₀ s e b + startLog a₀ b₀ s e a + restLog a₀ b₀ s e), ← overRows_add (F := fun s e => endLog a₀ b₀ s e b + startLog a₀ b₀ s e a),
    ← overRows_add (F := fun s e => endLog a₀ b₀ s e b), overRows_mul, e2]
  unfold cellEnd cellStart cellRest
  ring

/-! ## A best answer inside a cell -/

/-- `a` and `b` are at no end of a range or a window and at no known age. -/
def Inside (rows : List Row) (a b : ℝ) : Prop :=
  ∀ row ∈ rows, (row.t ≠ (a : WithBot ℝ) ∧ row.t ≠ (b : WithBot ℝ) ∧ row.r ≠ (a : WithTop ℝ) ∧ row.r ≠ (b : WithTop ℝ)) ∧
    (∀ s e, row.seen = .within s e → s ≠ (a : WithBot ℝ) ∧ s ≠ (b : WithBot ℝ) ∧ e ≠ (a : WithTop ℝ) ∧ e ≠ (b : WithTop ℝ)) ∧
      ∀ x, row.seen = .failedAt x → x ≠ a ∧ x ≠ b

lemma start_side {a : ℝ} {s : WithBot ℝ} (h : s ≠ (a : WithBot ℝ)) : ∀ᶠ a' : ℝ in 𝓝 a, (s < (a' : WithBot ℝ) ↔ s < (a : WithBot ℝ)) := by
  induction s with
  | bot => exact Eventually.of_forall fun a' => by simp [WithBot.bot_lt_coe]
  | coe s =>
    have h' : s ≠ a := fun h1 => h (by rw [h1])
    rcases lt_or_gt_of_ne h' with h1 | h1
    · filter_upwards [lt_mem_nhds h1] with a' ha'
      simp only [WithBot.coe_lt_coe, h1, iff_true]; exact ha'
    · filter_upwards [gt_mem_nhds h1] with a' ha'
      simp only [WithBot.coe_lt_coe, h1.not_gt, iff_false, not_lt]; exact le_of_lt ha'

lemma end_side {b : ℝ} {e : WithTop ℝ} (h : e ≠ (b : WithTop ℝ)) : ∀ᶠ b' : ℝ in 𝓝 b, ((b' : WithTop ℝ) < e ↔ (b : WithTop ℝ) < e) := by
  induction e with
  | top => exact Eventually.of_forall fun b' => by simp [WithTop.coe_lt_top]
  | coe e =>
    have h' : e ≠ b := fun h1 => h (by rw [h1])
    rcases lt_or_gt_of_ne h' with h1 | h1
    · filter_upwards [lt_mem_nhds h1] with b' hb'
      simp only [WithTop.coe_lt_coe, h1.not_gt, iff_false, not_lt]; exact le_of_lt hb'
    · filter_upwards [gt_mem_nhds h1] with b' hb'
      simp only [WithTop.coe_lt_coe, h1, iff_true]; exact hb'

/-- Laws near one that is inside a cell are in the same cell. -/
lemma near_sameCell (h : Inside rows a b) : (∀ᶠ b' : ℝ in 𝓝 b, SameCell rows a b a b') ∧ ∀ᶠ a' : ℝ in 𝓝 a, SameCell rows a b a' b := by
  constructor
  · refine (List.finite_toSet rows).eventually_all.2 fun row hrow => ?_
    obtain ⟨⟨-, -, -, h1⟩, h2, -⟩ := h row hrow
    filter_upwards [end_side h1, (show ∀ᶠ b' : ℝ in 𝓝 b, ∀ s e, row.seen = .within s e → ((b' : WithTop ℝ) < e ↔ (b : WithTop ℝ) < e) from by
      obtain ⟨seen, t, r, w⟩ := row
      cases seen with
      | failedAt x => exact Eventually.of_forall fun _ s e h3 => by simp at h3
      | within s e =>
        filter_upwards [end_side (h2 s e rfl).2.2.2] with b' hb' s' e' h3
        obtain ⟨rfl, rfl⟩ := Seen.within.inj h3
        exact hb')] with b' k1 k2
    exact ⟨⟨Iff.rfl, k1⟩, fun s e h3 => ⟨Iff.rfl, k2 s e h3⟩⟩
  · refine (List.finite_toSet rows).eventually_all.2 fun row hrow => ?_
    obtain ⟨⟨h1, -, -, -⟩, h2, -⟩ := h row hrow
    filter_upwards [start_side h1, (show ∀ᶠ a' : ℝ in 𝓝 a, ∀ s e, row.seen = .within s e → (s < (a' : WithBot ℝ) ↔ s < (a : WithBot ℝ)) from by
      obtain ⟨seen, t, r, w⟩ := row
      cases seen with
      | failedAt x => exact Eventually.of_forall fun _ s e h3 => by simp at h3
      | within s e =>
        filter_upwards [start_side (h2 s e rfl).1] with a' ha' s' e' h3
        obtain ⟨rfl, rfl⟩ := Seen.within.inj h3
        exact ha')] with a' k1 k2
    exact ⟨⟨k1, Iff.rfl⟩, fun s e h3 => ⟨k2 s e h3, Iff.rfl⟩⟩

/-- Laws near a possible one that is inside a cell are possible. -/
lemma near_possible (hab : a < b) (h : Inside rows a b) (hp : ∀ row ∈ rows, row.Possible a b) :
    ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), p.1 < p.2 ∧ ∀ row ∈ rows, row.Possible p.1 p.2 ∧ row.Clear p.1 := by
  have h0 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), p.1 < p.2 := (isOpen_lt continuous_fst continuous_snd).mem_nhds hab
  refine h0.and ((List.finite_toSet rows).eventually_all.2 fun row hrow => ?_)
  have hp' := hp row hrow
  obtain ⟨-, -, h3⟩ := h row hrow
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x =>
    obtain ⟨n1, n2⟩ := h3 x rfl
    have k1 : a < x := lt_of_le_of_ne hp'.1 (Ne.symm n1)
    have k2 : x < b := lt_of_le_of_ne hp'.2 n2
    have o1 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), p.1 < x := (isOpen_lt continuous_fst continuous_const).mem_nhds k1
    have o2 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), x < p.2 := (isOpen_lt continuous_const continuous_snd).mem_nhds k2
    filter_upwards [o1, o2] with p p1 p2
    exact ⟨⟨p1.le, p2.le⟩, Or.inl p1⟩
  | within s e =>
    have o1 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), 0 < len p.1 p.2 s e := (isOpen_lt continuous_const (UniformAnyLimits.len_continuous₂ s e)).mem_nhds hp'
    filter_upwards [o1] with p p1
    exact ⟨p1, trivial⟩

lemma overRows_deriv {F : ℝ → WithBot ℝ → WithTop ℝ → ℝ} {x : ℝ}
    (h : ∀ row ∈ rows, DifferentiableAt ℝ (fun y => F y row.t row.r) x ∧ ∀ s e, row.seen = .within s e → DifferentiableAt ℝ (fun y => F y s e) x) :
    DifferentiableAt ℝ (fun y => overRows rows (F y)) x := by
  unfold overRows
  induction rows with
  | nil => simp
  | cons row l ih =>
    simp only [List.map_cons, List.sum_cons]
    refine DifferentiableAt.add ?_ (ih fun q hq => h q (by simp [hq]))
    obtain ⟨h1, h2⟩ := h row (by simp)
    refine (DifferentiableAt.sub ?_ h1).const_mul _
    cases hs : row.seen with
    | failedAt x => exact differentiableAt_const _
    | within s e => exact h2 s e hs

lemma endLog_diff {s : WithBot ℝ} {e : WithTop ℝ} (hp : 0 < len a b s e) : DifferentiableAt ℝ (endLog a b s e) b := by
  unfold endLog
  by_cases h : ¬s < (a : WithBot ℝ) ∧ (b : WithTop ℝ) < e
  · simp only [h, not_false_eq_true, and_self, ite_true]
    have h1 := len_pos_iff.1 hp
    rw [lower_of_not h.1, upper_of_lt h.2] at h1
    exact (differentiableAt_id.sub_const _).log (sub_pos.2 h1).ne'
  · simp only [h, ite_false]; exact differentiableAt_const _

lemma startLog_diff {s : WithBot ℝ} {e : WithTop ℝ} (hp : 0 < len a b s e) : DifferentiableAt ℝ (startLog a b s e) a := by
  unfold startLog
  by_cases h : s < (a : WithBot ℝ) ∧ ¬(b : WithTop ℝ) < e
  · simp only [h, not_false_eq_true, and_self, ite_true]
    have h1 := len_pos_iff.1 hp
    rw [lower_of_lt h.1, upper_of_not h.2] at h1
    exact (differentiableAt_id.const_sub _).log (sub_pos.2 h1).ne'
  · simp only [h, ite_false]; exact differentiableAt_const _

/-- **Theorem 6** of uniform_any.rst, a best answer. One that is inside a cell, at no end and at no known age, has `f' b = M / (b - a)` and `g' a = -M / (b - a)`. -/
theorem cell_best (hl : ∀ row ∈ rows, row.Legal) (hB : IsBest rows a b) (hp : ∀ row ∈ rows, row.Possible a b) (h : Inside rows a b) :
    HasDerivAt (cellEnd rows a b) (cellWeight rows a b / (b - a)) b ∧ HasDerivAt (cellStart rows a b) (-cellWeight rows a b / (b - a)) a := by
  have hab := hB.1
  have hd : b - a ≠ 0 := (sub_pos.2 hab).ne'
  have near := near_possible hab h hp
  have hc : ∀ row ∈ rows, row.Clear a := fun row hrow => ((near.self_of_nhds).2 row hrow).2
  have wpos := fun row hrow => window_pos hab (hl row hrow) (hp row hrow) (hc row hrow)
  have rpos : ∀ row ∈ rows, ∀ s e, row.seen = .within s e → 0 < len a b s e := by
    intro row hrow s e hs
    have := hp row hrow
    rwa [Row.Possible, hs] at this
  have pos := (uniform_log_lik hab hl hp hc).1
  constructor
  · have d1 : DifferentiableAt ℝ (cellEnd rows a b) b := overRows_deriv (F := fun y s e => endLog a b s e y) fun row hrow =>
      ⟨endLog_diff (wpos row hrow), fun s e hs => endLog_diff (rpos row hrow s e hs)⟩
    have near' : ∀ᶠ b' : ℝ in 𝓝 b, a < b' ∧ ∀ row ∈ rows, row.Possible a b' ∧ row.Clear a :=
      (show Tendsto (fun b' : ℝ => (a, b')) (𝓝 b) (𝓝 (a, b)) from (Continuous.prodMk_right a).tendsto b).eventually near
    have hloc : IsLocalMax (fun b' => cellEnd rows a b b' - cellWeight rows a b * log (b' - a)) b := by
      filter_upwards [near', (near_sameCell h).1] with b' h1 h2
      have e1 := cell_formula hl h1.1 (fun row hrow => (h1.2 row hrow).1) (fun row hrow => (h1.2 row hrow).2) h2
      have e2 := cell_formula hl hab hp hc ((near_sameCell h).1.self_of_nhds)
      have p1 := (uniform_log_lik h1.1 hl (fun row hrow => (h1.2 row hrow).1) (fun row hrow => (h1.2 row hrow).2)).1
      have := log_le_log p1 (hB.2 a b' h1.1)
      rw [e1, e2] at this
      linarith
    have d2 : HasDerivAt (fun b' => cellEnd rows a b b' - cellWeight rows a b * log (b' - a)) (deriv (cellEnd rows a b) b - cellWeight rows a b * (1 / (b - a))) b :=
      d1.hasDerivAt.sub ((((hasDerivAt_id b).sub_const a).log hd).const_mul _)
    have := hloc.hasDerivAt_eq_zero d2
    have e : deriv (cellEnd rows a b) b = cellWeight rows a b / (b - a) := by rw [div_eq_mul_one_div]; linarith
    rw [← e]; exact d1.hasDerivAt
  · have d1 : DifferentiableAt ℝ (cellStart rows a b) a := overRows_deriv (F := fun y s e => startLog a b s e y) fun row hrow =>
      ⟨startLog_diff (wpos row hrow), fun s e hs => startLog_diff (rpos row hrow s e hs)⟩
    have near' : ∀ᶠ a' : ℝ in 𝓝 a, a' < b ∧ ∀ row ∈ rows, row.Possible a' b ∧ row.Clear a' :=
      (show Tendsto (fun a' : ℝ => (a', b)) (𝓝 a) (𝓝 (a, b)) from (Continuous.prodMk_left b).tendsto a).eventually near
    have hloc : IsLocalMax (fun a' => cellStart rows a b a' - cellWeight rows a b * log (b - a')) a := by
      filter_upwards [near', (near_sameCell h).2] with a' h1 h2
      have e1 := cell_formula hl h1.1 (fun row hrow => (h1.2 row hrow).1) (fun row hrow => (h1.2 row hrow).2) h2
      have e2 := cell_formula hl hab hp hc ((near_sameCell h).2.self_of_nhds)
      have p1 := (uniform_log_lik h1.1 hl (fun row hrow => (h1.2 row hrow).1) (fun row hrow => (h1.2 row hrow).2)).1
      have := log_le_log p1 (hB.2 a' b h1.1)
      rw [e1, e2] at this
      linarith
    have d2 : HasDerivAt (fun a' => cellStart rows a b a' - cellWeight rows a b * log (b - a')) (deriv (cellStart rows a b) a - cellWeight rows a b * (-1 / (b - a))) a :=
      d1.hasDerivAt.sub ((((hasDerivAt_id a).const_sub b).log hd).const_mul _)
    have := hloc.hasDerivAt_eq_zero d2
    have e : deriv (cellStart rows a b) a = -cellWeight rows a b / (b - a) := by
      have : deriv (cellStart rows a b) a = cellWeight rows a b * (-1 / (b - a)) := by linarith
      rw [this]; ring
    rw [← e]; exact d1.hasDerivAt

end Surpyval.UniformAnyCells

#print axioms Surpyval.UniformAnyCells.cell_formula
#print axioms Surpyval.UniformAnyCells.cell_best
