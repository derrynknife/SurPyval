import SurpyvalProofs.PhOneCurveGroups
import SurpyvalProofs.LateEntryAny

/-!
# The ends of the one curve

Lemma 2 (`no_more_than`, `missed_no_more_than`) and Theorem 2a (`rules_miss`, `curve_far`, `curve_near_zero`, `best_answer_from_start`, `curve_at_zero`, `best_answer_late`) of `docs/proofs/ph_one_curve.rst`, for rows in windows without an end.

A rule gives a unit an age by the log: `c + κ'z`; that of `k = (u, γ)` at the shape `b` is `-(u + γ'z) / b`. `Misses t δ row` is that the age with the log `t` misses the row by `δ`. With `logAge` added the density of an exact failure is that of the log of the age.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveEnds

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveSlopes Surpyval.PhOneCurveSmooth

variable {p : ℕ}

/-! ## Lemma 2 -/

/-- `1 - e^(-β d)`, `d` the log of the start of what is known less that of the window. -/
noncomputable def left (row : Row) (b : ℝ) : ℝ := 1 - (row.l / row.start) ^ b

/-- The page's `e_i(β)`: the first bound of Lemma 2 for an exact failure, 0 for any other row. -/
noncomputable def firstBound (row : Row) (b : ℝ) : ℝ :=
  match row.seen with
  | .failedAt _ => row.n * (log b - 1 - log (left row b))
  | _ => 0

/-- The age with the log `t` misses the row by `δ`: what is known starts later than its window, and `δ` or more after it, or ends sooner than its window, and `δ` or more before it. -/
def Misses (t δ : ℝ) (row : Row) : Prop := (row.StartsInside ∧ t + δ ≤ log row.start) ∨ (row.EndsInside ∧ ∃ e : ℝ, row.stop = e ∧ log e ≤ t - δ)

lemma start_pos {row : Row} (h : row.Legal) (hs : row.StartsInside) : 0 < row.start ∧ row.l < row.start := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hl, h⟩ := h
  cases seen with
  | failedAt x => exact ⟨hl.trans_lt hs, hs⟩
  | running x => exact ⟨hl.trans_lt hs, hs⟩
  | failedBy x => exact absurd hs id
  | failedBetween a x => exact ⟨hl.trans_lt hs, hs⟩

lemma left_pos {row : Row} (h : row.Legal) (hs : row.StartsInside) {b : ℝ} (hb : 0 < b) : 0 < left row b ∧ left row b ≤ 1 := by
  obtain ⟨h0, h1⟩ := start_pos h hs
  have q : row.l / row.start < 1 := (div_lt_one h0).2 h1
  have q0 : 0 ≤ row.l / row.start := div_nonneg h.2.1 h0.le
  unfold left
  exact ⟨sub_pos.2 (rpow_lt_one q0 q hb), by linarith [rpow_nonneg q0 b]⟩

/-- A row that starts inside, by the hazard `e^z` at the start of what is known. -/
lemma start_form {row : Row} (h : row.Legal) (hr : row.r = ⊤) (hs : row.StartsInside) {b : ℝ} (hb : 0 < b) (s : ℝ) :
    ((∃ x, row.seen = .failedAt x) ∧ row.inLogRate b s + row.logAge = row.n * (log b + (s + b * log row.start) - exp (s + b * log row.start) * left row b)) ∨
    ((¬∃ x, row.seen = .failedAt x) ∧ row.logAge = 0 ∧ row.inLogRate b s ≤ -(row.n * (exp (s + b * log row.start) * left row b))) := by
  obtain ⟨h0, h1⟩ := start_pos h hs
  have hl := h.2.1
  have hn : 0 < row.n := h.1
  have ez : exp (s + b * log row.start) = row.start ^ b * exp s := by rw [exp_add, rpow_def_of_pos h0]; ring_nf
  have el : exp (s + b * log row.start) * left row b = (row.start ^ b - row.l ^ b) * exp s := by
    rw [ez, left, div_rpow hl h0.le]; have := (rpow_pos_of_pos h0 b).ne'; field_simp
  rw [el]
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hr; subst hr
  have window : log (between (scaleAt b (exp s)) b l ⊤) = -(l ^ b * exp s) := by
    rw [log_between_scaleAt hb (exp_pos s) hl (WithTop.coe_lt_top l)]; simp [gap, logMass]
  cases seen with
  | failedAt x =>
    refine Or.inl ⟨⟨x, rfl⟩, ?_⟩
    have hx : 0 < x := h0
    simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, Row.start, Row.logAge]
    rw [window, log_dens_scaleAt hb (exp_pos s) hx, log_exp, log_div (by have := rpow_pos_of_pos hx b; positivity) hx.ne', log_mul hb.ne' (rpow_pos_of_pos hx b).ne', log_rpow hx]; ring
  | running x =>
    refine Or.inr ⟨by simp, rfl, le_of_eq ?_⟩
    simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, Row.start]
    rw [window, log_between_scaleAt hb (exp_pos s) (hl.trans h.2.2.1) (WithTop.coe_lt_top x)]; simp only [gap, logMass]; ring
  | failedBy x => exact absurd hs id
  | failedBetween a x =>
    refine Or.inr ⟨by simp, rfl, ?_⟩
    have hax : (a : WithTop ℝ) < x := WithTop.coe_lt_coe.2 h.2.2.2.1
    simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, Row.start]
    rw [window, log_between_scaleAt hb (exp_pos s) (hl.trans h.2.2.1) hax]
    have := logMass_nonpos (gap_pos hb (hl.trans h.2.2.1) hax) (exp_pos s)
    have := mul_nonpos_of_nonneg_of_nonpos hn.le this
    simp only at this; linarith

/-- A row that ends inside adds no more than the log of the hazard at the end of what is known. -/
lemma stop_form {row : Row} (h : row.Legal) (hr : row.r = ⊤) (hs : row.EndsInside) {e : ℝ} (he : row.stop = e) {b : ℝ} (hb : 0 < b) (s : ℝ) :
    row.inLogRate b s + row.logAge ≤ row.n * (max (log b) 0 + (s + b * log e)) := by
  have hn : 0 < row.n := h.1
  have hl := h.2.1
  by_cases hf : ∃ x, row.seen = .failedAt x
  · have hin : row.StartsInside := by
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨x, hx⟩ := hf; simp only at hx; subst hx; exact h.2.2.1
    have es : row.start = e := by
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨x, hx⟩ := hf; simp only at hx; subst hx; exact WithTop.coe_injective he
    rcases start_form h hr hin hb s with ⟨-, f⟩ | ⟨hno, -⟩
    · rw [f, es]
      have := mul_pos (exp_pos (s + b * log e)) (left_pos h hin hb).1
      exact mul_le_mul_of_nonneg_left (by linarith [le_max_left (log b) 0]) hn.le
    · exact absurd hf hno
  · obtain ⟨seen, l, r, n⟩ := row
    simp only at hr; subst hr
    have window : log (between (scaleAt b (exp s)) b l ⊤) = -(l ^ b * exp s) := by
      rw [log_between_scaleAt hb (exp_pos s) hl (WithTop.coe_lt_top l)]; simp [gap, logMass]
    -- a range from `a` to `x`
    have range : ∀ a x : ℝ, l ≤ a → a < x → n * (log (between (scaleAt b (exp s)) b a x) - log (between (scaleAt b (exp s)) b l ⊤)) ≤ n * (max (log b) 0 + (s + b * log x)) := fun a x ha hax => by
      have a0 := hl.trans ha
      have x0 := a0.trans_lt hax
      rw [window, log_between_scaleAt hb (exp_pos s) a0 (WithTop.coe_lt_coe.2 hax)]
      refine mul_le_mul_of_nonneg_left ?_ (le_of_lt hn)
      have g : 0 < x ^ b - a ^ b := sub_pos.2 (rpow_lt_rpow a0 hax hb)
      have m := logMass_le_log g (exp_pos s)
      rw [log_exp] at m
      have k : log (x ^ b - a ^ b) ≤ b * log x := by
        rw [← log_rpow x0]; exact log_le_log g (by linarith [rpow_nonneg a0 b])
      have c : l ^ b * exp s ≤ a ^ b * exp s := mul_le_mul_of_nonneg_right (rpow_le_rpow hl ha hb.le) (exp_pos s).le
      have := le_max_right (log b) 0
      show -(a ^ b * exp s) + logMass ((x ^ b - a ^ b : ℝ) : WithTop ℝ) (exp s) - -(l ^ b * exp s) ≤ _
      linarith
    cases seen with
    | failedAt x => exact absurd ⟨x, rfl⟩ hf
    | running x => exact absurd hs id
    | failedBy x => obtain rfl := WithTop.coe_injective he; have := range l x le_rfl h.2.2.1; simpa [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, Row.logAge] using this
    | failedBetween a x => obtain rfl := WithTop.coe_injective he; have := range a x h.2.2.1 h.2.2.2.1; simpa [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, Row.logAge] using this

/-- **Lemma 2** of ph_one_curve.rst, first sentence: an exact failure adds at most `n (log β - 1 - log (1 - e^(-β d)))` whatever `k` is, any other row at most 0. The density is that of the log of the age. -/
theorem no_more_than {row : Row} (h : row.Legal) (hr : row.r = ⊤) {b : ℝ} (hb : 0 < b) (s : ℝ) : row.inLogRate b s + row.logAge ≤ firstBound row b := by
  have hn : 0 < row.n := h.1
  by_cases hf : ∃ x, row.seen = .failedAt x
  · have hin : row.StartsInside := by
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨x, hx⟩ := hf; simp only at hx; subst hx; exact h.2.2.1
    rcases start_form h hr hin hb s with ⟨-, f⟩ | ⟨hno, -⟩
    · have e : firstBound row b = row.n * (log b - 1 - log (left row b)) := by obtain ⟨x, hx⟩ := hf; unfold firstBound; rw [hx]
      rw [f, e]
      have := line_sub_exp_le (left_pos h hin hb).1 (s + b * log row.start)
      exact mul_le_mul_of_nonneg_left (by linarith) hn.le
    · exact absurd hf hno
  · have e : firstBound row b = 0 ∧ row.logAge = 0 := by
      unfold firstBound Row.logAge
      cases hs : row.seen with
      | failedAt x => exact absurd ⟨x, hs⟩ hf
      | _ => exact ⟨rfl, rfl⟩
    rw [e.1, e.2, add_zero]
    obtain ⟨A, C, d, ε, hA, hd, f, -, -, hε⟩ := row_form h hr hb
    -- the log of a chance
    have : row.inLogRate b s = row.n * (log (row.seenChance (scaleAt b (exp s)) b) - log (row.windowChance (scaleAt b (exp s)) b)) := rfl
    have hl := h.2.1
    obtain ⟨seen, l, r, n⟩ := row
    simp only at hr; subst hr
    have window : log (between (scaleAt b (exp s)) b l ⊤) = -(l ^ b * exp s) := by
      rw [log_between_scaleAt hb (exp_pos s) hl (WithTop.coe_lt_top l)]; simp [gap, logMass]
    have range : ∀ (a : ℝ) (q : WithTop ℝ), l ≤ a → (a : WithTop ℝ) < q → n * (log (between (scaleAt b (exp s)) b a q) - log (between (scaleAt b (exp s)) b l ⊤)) ≤ 0 := fun a q ha hq => by
      rw [window, log_between_scaleAt hb (exp_pos s) (hl.trans ha) hq]
      have := logMass_nonpos (gap_pos hb (hl.trans ha) hq) (exp_pos s)
      have c : l ^ b * exp s ≤ a ^ b * exp s := mul_le_mul_of_nonneg_right (rpow_le_rpow hl ha hb.le) (exp_pos s).le
      exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt hn) (by linarith)
    cases seen with
    | failedAt x => exact absurd ⟨x, rfl⟩ hf
    | running x => exact range x ⊤ h.2.2.1 (WithTop.coe_lt_top x)
    | failedBy x => exact range l x le_rfl (WithTop.coe_lt_coe.2 h.2.2.1)
    | failedBetween a x => exact range a x h.2.2.1 (WithTop.coe_lt_coe.2 h.2.2.2.1)

/-- **Lemma 2** of ph_one_curve.rst, second sentence. If the rule `-s / β` misses the row by `δ > 0`, the row adds at most `n` times `log⁺ β - β δ` where it ends too soon, and `n` times `log⁺ β + β δ - e^(β δ) (1 - e^(-β d))` where it starts too late, once `e^(β δ) (1 - e^(-β d)) ≥ 1`. -/
theorem missed_no_more_than {row : Row} (h : row.Legal) (hr : row.r = ⊤) {b δ : ℝ} (hb : 0 < b) (hδ : 0 < δ) (s : ℝ) (hm : Misses (-s / b) δ row) (h1 : row.StartsInside → 1 ≤ exp (b * δ) * left row b) :
    (row.EndsInside ∧ row.inLogRate b s + row.logAge ≤ row.n * (max (log b) 0 - b * δ)) ∨ (row.StartsInside ∧ row.inLogRate b s + row.logAge ≤ row.n * (max (log b) 0 + b * δ - exp (b * δ) * left row b)) := by
  have hn : 0 < row.n := h.1
  have hbδ : 0 < b * δ := mul_pos hb hδ
  rcases hm with ⟨hs, hm⟩ | ⟨hs, e, he, hm⟩
  · right
    refine ⟨hs, ?_⟩
    have z : b * δ ≤ s + b * log row.start := by
      have := mul_le_mul_of_nonneg_left hm hb.le
      rw [mul_add, mul_div_cancel₀ _ hb.ne'] at this; linarith
    have L := (left_pos h hs hb).1
    have h1 := h1 hs
    set y := s + b * log row.start with hy
    -- `z - e^z L` falls from where `e^z L ≥ 1`
    have fall : y - exp y * left row b ≤ b * δ - exp (b * δ) * left row b := by
      have : exp y = exp (b * δ) * exp (y - b * δ) := by rw [← exp_add]; congr 1; ring
      rw [this]
      have a := add_one_le_exp (y - b * δ)
      nlinarith [mul_le_mul_of_nonneg_left a (show 0 ≤ exp (b * δ) * left row b by linarith)]
    rcases start_form h hr hs hb s with ⟨-, f⟩ | ⟨-, f1, f2⟩
    · rw [f]; exact mul_le_mul_of_nonneg_left (by linarith [le_max_left (log b) 0]) hn.le
    · rw [f1, add_zero]
      refine f2.trans ?_
      rw [← mul_neg]
      have : exp (b * δ) * left row b ≤ exp y * left row b := mul_le_mul_of_nonneg_right (exp_le_exp.2 z) L.le
      exact mul_le_mul_of_nonneg_left (by linarith [le_max_right (log b) 0]) hn.le
  · left
    refine ⟨hs, (stop_form h hr hs he hb s).trans (mul_le_mul_of_nonneg_left ?_ hn.le)⟩
    have := mul_le_mul_of_nonneg_left hm hb.le
    rw [mul_sub, mul_div_cancel₀ _ hb.ne'] at this; linarith

/-! ## Theorem 2a (a) -/

variable {rows : List (PHRow p)}

/-- By how much an age misses a row, and 0 if it explains it. -/
noncomputable def missOf (row : Row) (t : ℝ) : ℝ := by
  classical exact max (if row.StartsInside then log row.start - t else 0) (if row.EndsInside then t - log (row.stop.untopD 0) else 0)

lemma ends_stop {row : Row} (hs : row.EndsInside) : ∃ e : ℝ, row.stop = e := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact ⟨x, rfl⟩
  | running x => exact absurd hs id
  | failedBy x => exact ⟨x, rfl⟩
  | failedBetween a x => exact ⟨x, rfl⟩

lemma misses_of {row : Row} {t δ : ℝ} (hδ : 0 < δ) (h : δ ≤ missOf row t) : Misses t δ row := by
  classical
  unfold missOf at h
  rcases le_max_iff.1 h with h | h
  · split_ifs at h with hs
    · exact Or.inl ⟨hs, by linarith⟩
    · linarith
  · split_ifs at h with hs
    · obtain ⟨e, he⟩ := ends_stop hs
      refine Or.inr ⟨hs, e, he, ?_⟩
      rw [he] at h; simp only [WithTop.untopD_coe] at h; linarith
    · linarith

/-- An age that misses a row by nothing explains it. -/
lemma explained_of {row : Row} (h : row.Legal) (hr : row.r = ⊤) {t : ℝ} (h0 : missOf row t ≤ 0) : row.ExplainedBy (exp t) := by
  classical
  unfold missOf at h0
  obtain ⟨h1, h2⟩ := max_le_iff.1 h0
  have a : row.StartsInside → row.start ≤ exp t := fun hs => by
    rw [ite_eq_left hs] at h1
    rw [← log_le_iff_le_exp (start_pos h hs).1]; linarith
  have b : ∀ e : ℝ, row.EndsInside → 0 < e → row.stop = e → exp t ≤ e := fun e hs he hst => by
    rw [ite_eq_left hs, hst] at h2; simp only [WithTop.untopD_coe] at h2
    rw [← le_log_iff_exp_le he]; linarith
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hr; subst hr
  obtain ⟨-, hl, h⟩ := h
  cases seen with
  | failedAt x => exact ⟨a h.1, fun hx => b x hx (hl.trans_lt h.1) rfl⟩
  | running x => exact fun hx => a hx
  | failedBy x => exact fun hx => b x hx (hl.trans_lt h.1) rfl
  | failedBetween c x => exact ⟨fun hc => a hc, fun hx => b x hx ((hl.trans h.1).trans_lt h.2.1) rfl⟩

lemma missOf_continuous (row : Row) : Continuous (missOf row) := by
  classical
  unfold missOf
  split_ifs <;> fun_prop

/-- **Theorem 2a (a)** of ph_one_curve.rst, first half: let the covariates not separate the rows (there is a curve). If no rule explains every row, there is a `δ > 0` by which each rule misses some row. -/
theorem rules_miss (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hs : NotSeparated rows) (hr : ¬RuleExplains rows) :
    ∃ δ, 0 < δ ∧ ∀ (c : ℝ) (κ : Fin p → ℝ), ∃ r ∈ rows, Misses (c + κ ⬝ᵥ r.z) δ r.row := by
  classical
  have ne : rows ≠ [] := by
    rintro rfl
    obtain ⟨h1, -⟩ := hs 1 0 (fun r hr => absurd hr List.not_mem_nil); exact one_ne_zero h1
  set G : ℝ × (Fin p → ℝ) → ℝ := fun k => (rows.map fun r => max (missOf r.row (k.1 + k.2 ⬝ᵥ r.z)) 0).sum with hG
  set H : ℝ × (Fin p → ℝ) → ℝ := fun k => (rows.map fun r => max (if r.row.StartsInside then -(k.1 + k.2 ⬝ᵥ r.z) else 0) (if r.row.EndsInside then k.1 + k.2 ⬝ᵥ r.z else 0)).sum with hH
  have pl : ∀ z : Fin p → ℝ, Continuous fun k : ℝ × (Fin p → ℝ) => k.1 + k.2 ⬝ᵥ z := fun z => by
    unfold dotProduct; fun_prop
  have cG : Continuous G := continuous_list_sum _ fun r _ => ((missOf_continuous r.row).comp (pl r.z)).max continuous_const
  have cH : Continuous H := continuous_list_sum _ fun r _ => by have := pl r.z; split_ifs <;> fun_prop
  -- `H` is above 0 but at 0, and grows with the size
  have nn : ∀ k : ℝ × (Fin p → ℝ), ∀ r ∈ rows, 0 ≤ max (if r.row.StartsInside then -(k.1 + k.2 ⬝ᵥ r.z) else 0) (if r.row.EndsInside then k.1 + k.2 ⬝ᵥ r.z else 0) := fun k r _ => by
    by_cases h1 : r.row.StartsInside <;> by_cases h2 : r.row.EndsInside <;> simp only [h1, h2, ite_true, ite_false]
    · rcases le_total 0 (k.1 + k.2 ⬝ᵥ r.z) with h | h
      · exact le_max_of_le_right h
      · exact le_max_of_le_left (by linarith)
    · exact le_max_right _ _
    · exact le_max_left _ _
    · exact le_max_left _ _
  have H0 : ∀ k : ℝ × (Fin p → ℝ), k ≠ 0 → 0 < H k := fun k hk => by
    refine lt_of_le_of_ne (List.sum_nonneg fun x hx => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hx; exact nn k r hr) fun he => hk ?_
    have z : ∀ r ∈ rows, max (if r.row.StartsInside then -(k.1 + k.2 ⬝ᵥ r.z) else 0) (if r.row.EndsInside then k.1 + k.2 ⬝ᵥ r.z else 0) ≤ 0 := fun r hr => by
      have := List.single_le_sum (l := rows.map fun r => max (if r.row.StartsInside then -(k.1 + k.2 ⬝ᵥ r.z) else 0) (if r.row.EndsInside then k.1 + k.2 ⬝ᵥ r.z else 0)) (fun x hx => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hx; exact nn k r hr) _ (List.mem_map.2 ⟨r, hr, rfl⟩)
      exact this.trans_eq he.symm
    obtain ⟨a, b⟩ := hs (-k.1) (-k.2) fun r hr => by
      obtain ⟨z1, z2⟩ := max_le_iff.1 (z r hr)
      rw [neg_dotProduct]
      refine ⟨fun h1 => ?_, fun h2 => ?_⟩
      · rw [ite_eq_left h1] at z1; linarith
      · rw [ite_eq_left h2] at z2; linarith
    exact Prod.ext (neg_eq_zero.1 a) (neg_eq_zero.1 b)
  have Hs : ∀ (t : ℝ) (k : ℝ × (Fin p → ℝ)), 0 ≤ t → H (t • k) = t * H k := fun t k ht' => by
    simp only [hH, ← List.sum_map_mul_left]
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have e : (t • k).1 + (t • k).2 ⬝ᵥ r.z = t * (k.1 + k.2 ⬝ᵥ r.z) := by simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring
    rw [e, mul_max_of_nonneg _ _ ht']
    congr 1 <;> split_ifs <;> ring
  obtain ⟨d, d0, hd⟩ : ∃ d, 0 < d ∧ ∀ k, d * ‖k‖ ≤ H k := by
    have : Nontrivial (ℝ × (Fin p → ℝ)) := ⟨(1, 0), 0, fun h => one_ne_zero (congrArg Prod.fst h)⟩
    obtain ⟨k0, hk0, hmin⟩ := (isCompact_sphere (0 : ℝ × (Fin p → ℝ)) 1).exists_isMinOn (NormedSpace.sphere_nonempty.2 zero_le_one) cH.continuousOn
    have k0n : ‖k0‖ = 1 := by simpa using hk0
    refine ⟨H k0, H0 k0 fun h => by rw [h, norm_zero] at k0n; exact zero_ne_one k0n, fun k => ?_⟩
    rcases eq_or_ne k 0 with rfl | hk
    · rw [norm_zero, mul_zero]; exact List.sum_nonneg fun x hx => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hx; exact nn 0 r hr
    · have n0 := norm_pos_iff.2 hk
      have := hmin (show ‖k‖⁻¹ • k ∈ Metric.sphere (0 : ℝ × (Fin p → ℝ)) 1 by simp [norm_smul, n0.ne'])
      have := this.trans_eq (Hs _ k (inv_pos.2 n0).le)
      rw [inv_mul_eq_div, le_div_iff₀ n0] at this; exact this
  -- `G ≥ H` less a constant
  set W := (rows.map fun r => |log r.row.start| + |log (r.row.stop.untopD 0)|).sum with hW
  have low : ∀ k, H k - W ≤ G k := fun k => by
    rw [sub_le_iff_le_add, hG, hW, ← List.sum_map_add]
    refine List.sum_le_sum fun r _ => ?_
    have a := abs_nonneg (log r.row.start); have b := abs_nonneg (log (r.row.stop.untopD 0))
    have a1 := neg_abs_le (log r.row.start); have b1 := le_abs_self (log (r.row.stop.untopD 0))
    have m := le_max_left (missOf r.row (k.1 + k.2 ⬝ᵥ r.z)) 0
    refine max_le ?_ ?_
    · have : (if r.row.StartsInside then log r.row.start - (k.1 + k.2 ⬝ᵥ r.z) else 0) ≤ missOf r.row (k.1 + k.2 ⬝ᵥ r.z) := le_max_left _ _
      split_ifs at this ⊢ <;> linarith
    · have : (if r.row.EndsInside then (k.1 + k.2 ⬝ᵥ r.z) - log (r.row.stop.untopD 0) else 0) ≤ missOf r.row (k.1 + k.2 ⬝ᵥ r.z) := le_max_right _ _
      split_ifs at this ⊢ <;> linarith
  have G0 : ∀ k, 0 < G k := fun k => by
    by_contra hno
    push Not at hno
    have z : ∀ r ∈ rows, missOf r.row (k.1 + k.2 ⬝ᵥ r.z) ≤ 0 := fun r hr => by
      have := List.single_le_sum (l := rows.map fun r => max (missOf r.row (k.1 + k.2 ⬝ᵥ r.z)) 0) (fun x hx => by obtain ⟨r, _, rfl⟩ := List.mem_map.1 hx; exact le_max_right _ _) _ (List.mem_map.2 ⟨r, hr, rfl⟩)
      exact (le_max_left _ _).trans (this.trans hno)
    exact hr ⟨k.1, k.2, fun r hr => explained_of (h r hr) (ht r hr) (z r hr)⟩
  -- so it has a least value
  have coer : Tendsto G (cocompact _) atTop := by
    refine tendsto_atTop_mono (fun k => ?_) (tendsto_atTop_add_const_right _ (-W) ((tendsto_norm_cocompact_atTop (E := ℝ × (Fin p → ℝ))).const_mul_atTop d0))
    have := hd k; have := low k; linarith
  obtain ⟨k0, hk0⟩ := cG.exists_forall_le coer
  have len : 0 < (rows.length : ℝ) := by exact_mod_cast List.length_pos_iff.2 ne
  refine ⟨G k0 / rows.length, div_pos (G0 k0) len, fun c κ => ?_⟩
  by_contra hno
  push Not at hno
  have lt : ∀ r ∈ rows, max (missOf r.row (c + κ ⬝ᵥ r.z)) 0 < G k0 / rows.length := fun r hr => by
    refine max_lt ?_ (div_pos (G0 k0) len)
    by_contra hcon
    push Not at hcon
    exact hno r hr (misses_of (div_pos (G0 k0) len) hcon)
  obtain ⟨r, hr'⟩ := List.exists_mem_of_ne_nil rows ne
  have := List.sum_lt_sum (l := rows) (fun r => max (missOf r.row (c + κ ⬝ᵥ r.z)) 0) (fun _ => G k0 / rows.length) (fun r hr => (lt r hr).le) ⟨r, hr', lt r hr'⟩
  rw [List.map_const', List.sum_replicate, nsmul_eq_mul, mul_div_cancel₀ _ len.ne'] at this
  exact absurd (hk0 (c, κ)) (not_le.2 this)

/-- The curve is at most what bounds every member. -/
lemma curve_le {b B : ℝ} (hB : ∀ a g, 0 < a → phLogLik rows a b g ≤ B) : bestPHLik rows b ≤ B :=
  csSup_le ⟨_, 1, 0, one_pos, rfl⟩ (by rintro _ ⟨a, g, ha, rfl⟩; exact hB a g ha)

/-- **Theorem 2a (a)** of ph_one_curve.rst, second half: if there is a curve and no rule explains every row, the curve goes to minus infinity as the shape grows. -/
theorem curve_far (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hs : NotSeparated rows) (hr : ¬RuleExplains rows) : Tendsto (bestPHLik rows) atTop atBot := by
  obtain ⟨C, d, hd, fall⟩ := falls_any h ht hs.fullRank hr ((notSeparated_iff hs.fullRank).mp hs) fun _ => -log 1
  have lim : Tendsto (fun b : ℝ => C - d * b) atTop atBot := by
    have := (tendsto_id.const_mul_atTop hd).const_mul_atTop_of_neg (show (-1 : ℝ) < 0 by norm_num)
    have := tendsto_atBot_add_const_left atTop C this
    refine this.congr fun b => ?_
    simp only [id]; ring
  refine tendsto_atBot_mono' _ ?_ lim
  filter_upwards [eventually_ge_atTop 1] with b hb
  refine curve_le fun a g ha => ?_
  have b0 : 0 < b := by linarith
  rw [phLogLik_eq_any' h ht g ha b0]
  refine (fall _ b0.le fun r hr => bounded_pos (h r hr) (ht r hr) one_pos hb).trans ?_
  have : b ≤ ‖(b, log (b * a ^ (-b)), g)‖ := (le_abs_self b).trans (norm_fst_le (b, log (b * a ^ (-b)), g))
  have := mul_le_mul_of_nonneg_left this hd.le
  linarith

/-- **Theorem 2a (b)** of ph_one_curve.rst: if some unit watched from the start failed at a known age or between two ages, the curve goes to minus infinity as the shape goes to 0. (Any windows.) -/
theorem curve_near_zero (h : ∀ r ∈ rows, r.row.Legal) (hx : ∃ r ∈ rows, r.row.FromStart) : Tendsto (bestPHLik rows) (𝓝[>] 0) atBot := by
  obtain ⟨r0, hr0, hs⟩ := hx
  obtain ⟨C, hC⟩ := Row.start_small (h r0 hr0) hs
  set K := (rows.map fun r => r.row.most 1 1).sum + (C - r0.row.most 1 1) with hK
  have lim : Tendsto (fun b : ℝ => K + r0.row.n * log b) (𝓝[>] 0) atBot :=
    tendsto_atBot_add_const_left _ K (tendsto_log_nhdsGT_zero.const_mul_atBot (h r0 hr0).1)
  refine tendsto_atBot_mono' _ ?_ lim
  filter_upwards [Ioc_mem_nhdsGT zero_lt_one] with b hb
  refine curve_le fun a g ha => ?_
  rw [phLogLik_eq rows ha hb.1 g, linLik]
  have one : r0.row.inLogRate b (logRate a b + g ⬝ᵥ r0.z) ≤ r0.row.most 1 1 + (C - r0.row.most 1 1 + r0.row.n * log b) := by
    have := hC b (exp (logRate a b + g ⬝ᵥ r0.z)) hb.1 hb.2 (exp_pos _); unfold Row.inLogRate; linarith
  have := list_one (l := rows) (F := fun r => r.row.inLogRate b (logRate a b + g ⬝ᵥ r.z)) (G := fun r => r.row.most 1 1)
    (fun r hr => (Row.le_most (h r hr) (scaleAt_pos (exp_pos _)) hb.1 le_rfl).trans (Row.most_small (h r hr) hb.1 hb.2)) hr0 one
  rw [hK]; linarith

/-- The curve is continuous. -/
lemma curve_continuous (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hs : NotSeparated rows) : ContinuousOn (bestPHLik rows) (Ioi 0) := by
  have c := (highestAt_continuous isOpen_Ioi isOpen_univ (continuousOn_linLik h) fun b hb => strictConcave_linLik h ht hs.fullRank hb).2.2
  rw [curveSet_linLik, best_at_every_shape h ht hs] at c
  have e := highCurve_linLik rows
  rw [best_at_every_shape h ht hs] at e
  exact c.congr e.symm

/-- A highest value of the curve is a best answer. -/
lemma best_of_curve (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hs : NotSeparated rows) {b : ℝ} (hb : 0 < b) (hmax : ∀ b', 0 < b' → bestPHLik rows b' ≤ bestPHLik rows b) : ∃ a b g, IsPHBest rows a b g := by
  have at_ : ∀ b, 0 < b → ∃ a g, 0 < a ∧ (∀ a' g', 0 < a' → phLogLik rows a' b g' ≤ phLogLik rows a b g) ∧ bestPHLik rows b = phLogLik rows a b g := fun b hb => by
    have : b ∈ bestPHShapes rows := by rw [best_at_every_shape h ht hs]; exact hb
    obtain ⟨-, a, g, ha, hag⟩ := this
    exact ⟨a, g, ha, hag, bestPHLik_eq ha hag⟩
  obtain ⟨a, g, ha, -, e⟩ := at_ b hb
  refine ⟨a, b, g, ha, hb, fun a' b' g' ha' hb' => ?_⟩
  obtain ⟨a2, g2, -, h2, e2⟩ := at_ b' hb'
  exact (h2 a' g' ha').trans (by rw [← e2, ← e]; exact hmax b' hb')

/-- **Theorem 2a (c)** of ph_one_curve.rst: with (a) and (b) there is a best answer. -/
theorem best_answer_from_start (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hs : NotSeparated rows) (hr : ¬RuleExplains rows) (hx : ∃ r ∈ rows, r.row.FromStart) : ∃ a b g, IsPHBest rows a b g := by
  have c := curve_continuous h ht hs
  obtain ⟨b1, h1⟩ := eventually_atTop.1 ((curve_far h ht hs hr).eventually_le_atBot (bestPHLik rows 1))
  obtain ⟨b0, hb0, h0⟩ := (mem_nhdsGT_iff_exists_Ioo_subset (a := (0 : ℝ))).1 ((curve_near_zero h hx).eventually_le_atBot (bestPHLik rows 1))
  have b0p : 0 < b0 := hb0
  set lo := min (b0 / 2) 1; set hi := max b1 1
  have lo0 : 0 < lo := lt_min (half_pos b0p) one_pos
  have one : (1 : ℝ) ∈ Icc lo hi := ⟨min_le_right _ _, le_max_right _ _⟩
  obtain ⟨b, hb, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨1, one⟩ (c.mono fun x hx => lo0.trans_le hx.1)
  refine best_of_curve h ht hs (lo0.trans_le hb.1) fun b' hb' => ?_
  rcases lt_or_ge b' lo with hl | hl
  · exact (h0 ⟨hb', by have := hl.trans_le (min_le_left _ _); linarith⟩ : bestPHLik rows b' ≤ _).trans (hmax one)
  · rcases lt_or_ge hi b' with hh | hh
    · exact (h1 b' ((le_max_left _ _).trans hh.le)).trans (hmax one)
    · exact hmax ⟨hl, hh⟩

end Surpyval.PhOneCurveEnds

#print axioms Surpyval.PhOneCurveEnds.no_more_than
#print axioms Surpyval.PhOneCurveEnds.missed_no_more_than
#print axioms Surpyval.PhOneCurveEnds.rules_miss
#print axioms Surpyval.PhOneCurveEnds.curve_far
#print axioms Surpyval.PhOneCurveEnds.curve_near_zero
#print axioms Surpyval.PhOneCurveEnds.best_answer_from_start
