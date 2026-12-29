import SurpyvalProofs.PhOneCurveForms

/-!
# Proportional hazards on any baseline that is held

Theorem 9 of `docs/proofs/ph_one_curve.rst`. The cumulative hazard of a unit is `e^s H(t)`, `s` its log rate, `H` a baseline that is 0 at the age 0, rises and has no bound, with the slope `h` (`Baseline`). `baseRow` is what a row adds, written out from these. At one baseline it is what a row of the ages `H(x)` adds under an Exponential, but for a constant (`base_row`), and Theorems 2, 3, 4 and 6 are carried over: `base_no_ends`, `base_middle_rule`, `base_same_covariates`, `base_groups`. `base_surface` has the peaks over the numbers `ψ` of the baseline, and `base_groups_surface` in `PhOneCurveSurface.lean` those with groups.

`v z k` is the log rate of a unit with the covariates `z`: `k.1 + k.2 ⬝ᵥ z` with a number for the level, `k ⬝ᵥ z` without one. A baseline on the whole line is one here for the exponentials of the ages.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveBaseline

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveSmooth Surpyval.PhOneCurveGroups Surpyval.PhOneCurveForms

/-- A baseline: its cumulative hazard `H` and its hazard `h`. -/
structure Baseline (H h : ℝ → ℝ) : Prop where
  zero : H 0 = 0
  cont : ContinuousOn H (Ici 0)
  rises : StrictMonoOn H (Ici 0)
  far : Tendsto H atTop atTop
  slope : ∀ x, 0 < x → HasDerivAt H (h x) x
  pos : ∀ x, 0 < x → 0 < h x

/-! ## What a row adds -/

/-- The chance to fail after `x` and by `q`, at the rate `t`. -/
noncomputable def baseBetween (H : ℝ → ℝ) (t x : ℝ) : WithTop ℝ → ℝ
  | ⊤ => exp (-(H x * t))
  | (q : ℝ) => exp (-(H x * t)) - exp (-(H q * t))

/-- What a row adds to the log-likelihood at the log rate `s`: the log of the chance (the density `e^s h(x) e^(-e^s H(x))` for an exact failure) of what is known, given the window. -/
noncomputable def baseRow (H h : ℝ → ℝ) (row : Row) (s : ℝ) : ℝ :=
  row.n * (log (match row.seen with
    | .failedAt x => exp s * h x * exp (-(H x * exp s))
    | .running x => baseBetween H (exp s) x row.r
    | .failedBy x => baseBetween H (exp s) row.l x
    | .failedBetween a x => baseBetween H (exp s) a x) - log (baseBetween H (exp s) row.l row.r))

/-- The same row with the ages `H(x)`. -/
noncomputable def onHazard (H : ℝ → ℝ) (row : Row) : Row :=
  ⟨match row.seen with
    | .failedAt x => .failedAt (H x)
    | .running x => .running (H x)
    | .failedBy x => .failedBy (H x)
    | .failedBetween a x => .failedBetween (H a) (H x), H row.l, row.r.map H, row.n⟩

/-- The constant: the log of the hazard at an exact failure. -/
noncomputable def hazardOf (h : ℝ → ℝ) (row : Row) : ℝ := match row.seen with | .failedAt x => row.n * log (h x) | _ => 0

variable {H h : ℝ → ℝ}

lemma Baseline.nonneg (hB : Baseline H h) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ H x := by
  rw [← hB.zero]; exact hB.rises.monotoneOn (mem_Ici.2 le_rfl) hx hx

lemma Baseline.lt (hB : Baseline H h) {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) : H x < H y ↔ x < y := hB.rises.lt_iff_lt hx hy

lemma Baseline.le (hB : Baseline H h) {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) : H x ≤ H y ↔ x ≤ y := hB.rises.le_iff_le hx hy

/-- The end of a window or a range, on the scale of the hazard. -/
lemma Baseline.lt_top (hB : Baseline H h) {x : ℝ} {q : WithTop ℝ} (hx : 0 ≤ x) (hq : ∀ y : ℝ, q = y → 0 ≤ y) : ((H x : ℝ) : WithTop ℝ) < q.map H ↔ (x : WithTop ℝ) < q := by
  cases q with
  | top => simp
  | coe q => rw [WithTop.map_coe, WithTop.coe_lt_coe, WithTop.coe_lt_coe]; exact hB.lt hx (hq q rfl)

lemma Baseline.le_top (hB : Baseline H h) {x : ℝ} {q : WithTop ℝ} (hx : 0 ≤ x) (hq : ∀ y : ℝ, q = y → 0 ≤ y) : ((H x : ℝ) : WithTop ℝ) ≤ q.map H ↔ (x : WithTop ℝ) ≤ q := by
  cases q with
  | top => simp
  | coe q => rw [WithTop.map_coe, WithTop.coe_le_coe, WithTop.coe_le_coe]; exact hB.le hx (hq q rfl)

/-- The kinds of a row are the same on the scale of the hazard. -/
lemma onHazard_facts (hB : Baseline H h) {row : Row} (hr : row.Legal) : (onHazard H row).Legal ∧ ((onHazard H row).r = ⊤ ↔ row.r = ⊤) ∧ ((onHazard H row).Says ↔ row.Says) ∧ ((onHazard H row).StartsInside ↔ row.StartsInside) ∧ ((onHazard H row).EndsInside ↔ row.EndsInside) ∧ ((onHazard H row).Curved ↔ row.Curved) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, hk⟩ := hr
  have hl : 0 ≤ l := hl
  have top : r.map H = ⊤ ↔ r = ⊤ := by cases r <;> simp
  have l0 := hB.nonneg hl
  -- ages in the window are at least 0
  have r0 : ∀ x : ℝ, 0 ≤ x → (x : WithTop ℝ) ≤ r → ∀ y : ℝ, r = y → 0 ≤ y := fun x hx hxr y hy => by subst hy; exact hx.trans (WithTop.coe_le_coe.1 hxr)
  cases seen with
  | failedAt x =>
    have x0 := hl.trans (le_of_lt hk.1)
    exact ⟨⟨hn, l0, (hB.lt hl x0).2 hk.1, (hB.le_top x0 (r0 x x0 hk.2)).2 hk.2⟩, top, Iff.rfl, hB.lt hl x0, hB.lt_top x0 (r0 x x0 hk.2), Iff.rfl⟩
  | running x =>
    have x0 := hl.trans hk.1
    exact ⟨⟨hn, l0, (hB.le hl x0).2 hk.1, (hB.lt_top x0 (r0 x x0 hk.2.le)).2 hk.2⟩, top, hB.lt hl x0, hB.lt hl x0, Iff.rfl, and_congr (hB.lt hl x0) (not_congr top)⟩
  | failedBy x =>
    have x0 := hl.trans (le_of_lt hk.1)
    have e := hB.lt_top x0 (r0 x x0 hk.2)
    exact ⟨⟨hn, l0, (hB.lt hl x0).2 hk.1, (hB.le_top x0 (r0 x x0 hk.2)).2 hk.2⟩, top, e, Iff.rfl, e, e⟩
  | failedBetween a x =>
    have a0 := hl.trans hk.1
    have x0 := a0.trans hk.2.1.le
    have e := hB.lt_top x0 (r0 x x0 hk.2.2)
    exact ⟨⟨hn, l0, (hB.le hl a0).2 hk.1, (hB.lt a0 x0).2 hk.2.1, (hB.le_top x0 (r0 x x0 hk.2.2)).2 hk.2.2⟩, top, or_congr (hB.lt hl a0) e, hB.lt hl a0, e, or_congr (hB.lt hl a0) e⟩

/-- **On the scale of the hazard a row adds what it adds under an Exponential**, and the log of the hazard at an exact failure, which does not depend on the log rate. -/
theorem base_row (hB : Baseline H h) {row : Row} (hr : row.Legal) (s : ℝ) : baseRow H h row s = (onHazard H row).inLogRate 1 s + hazardOf h row := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, hk⟩ := hr
  have hl : 0 ≤ l := hl
  have btw : ∀ (x : ℝ) (q : WithTop ℝ), 0 ≤ x → (∀ y : ℝ, q = y → 0 ≤ y) → baseBetween H (exp s) x q = between (scaleAt 1 (exp s)) 1 (H x) (q.map H) := fun x q hx hq => by
    cases q with
    | top => show exp (-(H x * exp s)) = surv _ _ _; rw [surv_scaleAt one_pos (exp_pos s) (hB.nonneg hx), rpow_one]
    | coe q => show exp (-(H x * exp s)) - exp (-(H q * exp s)) = surv _ _ (H x) - surv _ _ (H q); rw [surv_scaleAt one_pos (exp_pos s) (hB.nonneg hx), surv_scaleAt one_pos (exp_pos s) (hB.nonneg (hq q rfl)), rpow_one, rpow_one]
  have fin : ∀ x : ℝ, 0 ≤ x → ∀ y : ℝ, (x : WithTop ℝ) = y → 0 ≤ y := fun x hx y hy => by rw [← WithTop.coe_injective hy]; exact hx
  have r0 : ∀ x : ℝ, 0 ≤ x → (x : WithTop ℝ) ≤ r → ∀ y : ℝ, r = y → 0 ≤ y := fun x hx hxr y hy => by subst hy; exact hx.trans (WithTop.coe_le_coe.1 hxr)
  cases seen with
  | failedAt x =>
    have x0 : 0 < x := hl.trans_lt hk.1
    have X0 : 0 < H x := by rw [← hB.zero]; exact (hB.lt le_rfl x0.le).2 x0
    simp only [baseRow, onHazard, Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, hazardOf]
    rw [btw l r hl (r0 x x0.le hk.2), log_dens_scaleAt one_pos (exp_pos s) X0, rpow_one, one_mul, div_self X0.ne', log_one, log_mul (mul_pos (exp_pos s) (hB.pos x x0)).ne' (exp_ne_zero _), log_mul (exp_ne_zero s) (hB.pos x x0).ne', log_exp, log_exp]
    ring
  | running x =>
    have x0 := hl.trans hk.1
    simp only [baseRow, onHazard, Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, hazardOf]
    rw [btw l r hl (r0 x x0 hk.2.le), btw x r x0 (r0 x x0 hk.2.le), add_zero]
  | failedBy x =>
    have x0 := hl.trans (le_of_lt hk.1)
    simp only [baseRow, onHazard, Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, hazardOf]
    rw [btw l r hl (r0 x x0 hk.2), btw l x hl (fin x x0), add_zero, WithTop.map_coe]
  | failedBetween a x =>
    have a0 := hl.trans hk.1
    have x0 := a0.trans hk.2.1.le
    simp only [baseRow, onHazard, Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, hazardOf]
    rw [btw l r hl (r0 x x0 hk.2.2), btw a x a0 (fin x x0), add_zero, WithTop.map_coe]

/-! ## Theorem 3 on a baseline -/

/-- The middle rule on a baseline: `H(a) + H(b) ≥ H(l) + H(r)`. -/
def BaseMiddle (H : ℝ → ℝ) (row : Row) : Prop := ∀ q r : ℝ, row.stop = q → row.r = r → H row.l + H r ≤ H row.start + H q

lemma onHazard_middle (row : Row) : (onHazard H row).MiddleRule 1 ↔ BaseMiddle H row := by
  obtain ⟨seen, l, r, n⟩ := row
  have st : (onHazard H ⟨seen, l, r, n⟩).start = H (Row.start ⟨seen, l, r, n⟩) := by cases seen <;> rfl
  have sp : (onHazard H ⟨seen, l, r, n⟩).stop = (Row.stop ⟨seen, l, r, n⟩).map H := by cases seen <;> rfl
  unfold Row.MiddleRule BaseMiddle
  rw [st, sp]
  simp only [rpow_one]
  constructor
  · intro k q r' hq hr
    exact k (H q) (H r') (by rw [hq]; rfl) (by show WithTop.map H r = _; rw [show r = (r' : WithTop ℝ) from hr]; rfl)
  · intro k q r' hq hr
    have hr : WithTop.map H r = r' := hr
    cases r with
    | top => simp at hr
    | coe r =>
      cases hs : Row.stop ⟨seen, l, (r : ℝ), n⟩ with
      | top => rw [hs] at hq; simp at hq
      | coe q0 =>
        rw [hs] at hq
        have e1 : H q0 = q := WithTop.coe_injective hq
        have e2 : H r = r' := WithTop.coe_injective hr
        rw [← e1, ← e2]; exact k q0 r hs rfl

/-- **Theorem 9, with Theorem 3**: at a held baseline a row is concave in its log rate exactly if it has the middle rule `H(a) + H(b) ≥ H(l) + H(r)`, and then strictly, if it says something. -/
theorem base_middle_rule (hB : Baseline H h) {row : Row} (hr : row.Legal) : (ConcaveOn ℝ univ (baseRow H h row) ↔ BaseMiddle H row) ∧ (BaseMiddle H row → row.Says → StrictConcaveOn ℝ univ (baseRow H h row)) := by
  have F := onHazard_facts hB hr
  have e : baseRow H h row = fun s => (onHazard H row).inLogRate 1 s + hazardOf h row := funext (base_row hB hr)
  have e' : (onHazard H row).inLogRate 1 = fun s => baseRow H h row s + -hazardOf h row := funext fun s => by rw [base_row hB hr]; ring
  refine ⟨?_, fun hm hs => ?_⟩
  · rw [← onHazard_middle, ← concave_iff_middleRule F.1 one_pos]
    constructor
    · intro k; rw [e']; exact k.add_const _
    · intro k; rw [e]; exact k.add_const _
  · rw [e]; exact (strict_of_middleRule F.1 one_pos ((onHazard_middle row).2 hm) (F.2.2.1.2 hs)).add_const _

/-! ## Theorems 2, 4 and 6 on a baseline -/

variable {p : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {rows : List (PHRow p)} {v : (Fin p → ℝ) → E →L[ℝ] ℝ}

/-- The log-likelihood on a baseline. -/
noncomputable def baseLik (rows : List (PHRow p)) (v : (Fin p → ℝ) → E →L[ℝ] ℝ) (H h : ℝ → ℝ) (k : E) : ℝ := (rows.map fun r => baseRow H h r.row (v r.z k)).sum

/-- The rows on the scale of the hazard. -/
noncomputable def hazardRows (H : ℝ → ℝ) (rows : List (PHRow p)) : List (PHRow p) := rows.map fun r => ⟨onHazard H r.row, r.z⟩

lemma mem_hazardRows {r' : PHRow p} : r' ∈ hazardRows H rows ↔ ∃ r ∈ rows, (⟨onHazard H r.row, r.z⟩ : PHRow p) = r' := List.mem_map

lemma baseLik_eq (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (k : E) : baseLik rows v H h k = formLik (hazardRows H rows) v 1 k + (rows.map fun r => hazardOf h r.row).sum := by
  rw [baseLik, formLik, hazardRows, List.map_map, ← List.sum_map_add]
  exact congrArg List.sum (List.map_congr_left fun r hrr => base_row hB (hr r hrr) _)

lemma hazardRows_legal (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) : ∀ r ∈ hazardRows H rows, r.row.Legal := fun r' hr' => by
  obtain ⟨r, hrr, rfl⟩ := mem_hazardRows.1 hr'; exact (onHazard_facts hB (hr r hrr)).1

lemma hazardRows_rank (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (hf : FormRank rows v) : FormRank (hazardRows H rows) v := fun k hk => hf k fun r hrr hs =>
  hk ⟨onHazard H r.row, r.z⟩ (mem_hazardRows.2 ⟨r, hrr, rfl⟩) ((onHazard_facts hB (hr r hrr)).2.2.1.2 hs)

lemma hazardRows_separated (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) : FormNotSeparated (hazardRows H rows) v ↔ FormNotSeparated rows v := by
  constructor
  · refine fun hk k hd => hk k fun r' hr' => ?_
    obtain ⟨r, hrr, rfl⟩ := mem_hazardRows.1 hr'
    have F := onHazard_facts hB (hr r hrr)
    exact ⟨fun h1 => (hd r hrr).1 (F.2.2.2.1.1 h1), fun h2 => (hd r hrr).2 ⟨F.2.2.2.2.1.1 h2.1, F.2.1.1 h2.2⟩⟩
  · refine fun hk k hd => hk k fun r hrr => ?_
    have F := onHazard_facts hB (hr r hrr)
    have := hd _ (mem_hazardRows.2 ⟨r, hrr, rfl⟩)
    exact ⟨fun h1 => this.1 (F.2.2.2.1.2 h1), fun h2 => this.2 ⟨F.2.2.2.2.1.2 h2.1, F.2.1.2 h2.2⟩⟩

lemma highest_add_const {F : Type*} {f : F → ℝ} {S : Set F} {k : F} (c : ℝ) : Highest (fun k => f k + c) S k ↔ Highest f S k := by
  unfold Highest; simp only [add_le_add_iff_right]

/-- **(3)** on a baseline: for each value of the covariates, the sum over its rows in windows that end of `n (H(l) + H(r) - H(a) - H(b))` is at most twice that over the others of `n (H(a) - H(l))`. (`middles` has half of it, less the other side.) -/
def BaseRule (H : ℝ → ℝ) (rows : List (PHRow p)) : Prop := SameCovariatesRule (hazardRows H rows) 1

/-- **Theorem 9, with Theorem 4**: at a held baseline, with (3) on the scale of the hazard, the log-likelihood is strictly concave in `k`, and has a highest point under the condition of Corollary 1 (b), which does not depend on the baseline. -/
theorem base_same_covariates [FiniteDimensional ℝ E] (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (hf : FormRank rows v) (hm : BaseRule H rows) :
    StrictConcaveOn ℝ univ (baseLik rows v H h) ∧ ((∃ k, Highest (baseLik rows v H h) univ k) ↔ FormNotSeparated rows v) := by
  have e : baseLik rows v H h = fun k => formLik (hazardRows H rows) v 1 k + (rows.map fun r => hazardOf h r.row).sum := funext (baseLik_eq hB hr)
  have hl := hazardRows_legal hB hr; have hf' := hazardRows_rank hB hr hf
  constructor
  · rw [e]; exact (form_strictConcave hl hf' one_pos hm).add_const _
  · rw [e, ← hazardRows_separated hB hr, ← form_best_iff hl hf' one_pos hm]
    exact exists_congr fun k => highest_add_const _

/-- Rows with the middle rule have (3), and so have rows in windows without an end. -/
lemma base_rule_of_middle (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (hm : ∀ r ∈ rows, r.row.r = ⊤ ∨ BaseMiddle H r.row) : BaseRule H rows :=
  rule_of_middle (hazardRows_legal hB hr) one_pos fun r' hr' => by
    obtain ⟨r, hrr, rfl⟩ := mem_hazardRows.1 hr'
    rcases hm r hrr with h | h
    · exact middleRule_of_top ((onHazard_facts hB (hr r hrr)).2.1.2 h) 1
    · exact (onHazard_middle r.row).2 h

/-- **Theorem 9, with Theorem 2**: at a held baseline and without windows that end the log-likelihood is strictly concave in `k`, and has a highest point exactly if no direction is as in Theorem 2 (b). -/
theorem base_no_ends [FiniteDimensional ℝ E] (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hf : FormRank rows v) :
    StrictConcaveOn ℝ univ (baseLik rows v H h) ∧ ((∃ k, Highest (baseLik rows v H h) univ k) ↔ ∀ k, (∀ r ∈ rows, (r.row.StartsInside → v r.z k ≤ 0) ∧ (r.row.EndsInside → 0 ≤ v r.z k)) → k = 0) := by
  have := base_same_covariates hB hr hf (base_rule_of_middle hB hr fun r hrr => Or.inl (ht r hrr))
  refine ⟨this.1, this.2.trans (forall_congr' fun k => ?_)⟩
  refine imp_congr_left (forall₂_congr fun r hrr => and_congr_right fun _ => ?_)
  exact ⟨fun k he => k ⟨he, ht r hrr⟩, fun k he => k he.1⟩

lemma hazardRows_values : values (hazardRows H rows) = values rows := Finset.ext fun z => by
  rw [mem_values, mem_values]
  constructor
  · rintro ⟨r', hr', rfl⟩; obtain ⟨r, hrr, rfl⟩ := mem_hazardRows.1 hr'; exact ⟨r, hrr, rfl⟩
  · rintro ⟨r, hrr, rfl⟩; exact ⟨_, mem_hazardRows.2 ⟨r, hrr, rfl⟩, rfl⟩

/-- What the rows of one value add at the rate `θ`, on a baseline. -/
noncomputable def baseGroup (rows : List (PHRow p)) (H h : ℝ → ℝ) (z : Fin p → ℝ) (θ : ℝ) : ℝ := ((groupRows rows z).map fun row => baseRow H h row (log θ)).sum

lemma hazardRows_group (z : Fin p → ℝ) : groupRows (hazardRows H rows) z = (groupRows rows z).map (onHazard H) := by
  classical
  unfold groupRows hazardRows
  rw [List.filter_map, List.map_map, List.map_map]; rfl

lemma baseGroup_eq (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (z : Fin p → ℝ) {θ : ℝ} (hθ : 0 < θ) : baseGroup rows H h z θ = rateLik (groupRows (hazardRows H rows) z) 1 θ + ((groupRows rows z).map (hazardOf h)).sum := by
  rw [hazardRows_group, baseGroup, rateLik, logLik, List.map_map, ← List.sum_map_add]
  refine congrArg List.sum (List.map_congr_left fun row hrow => ?_)
  obtain ⟨r, hrr, -, rfl⟩ := mem_groupRows.1 hrow
  rw [base_row hB (hr r hrr), Row.inLogRate, exp_log hθ]; rfl

lemma base_highest (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (z : Fin p → ℝ) (θ : ℝ) : Highest (baseGroup rows H h z) (Ioi 0) θ ↔ Highest (rateLik (groupRows (hazardRows H rows) z) 1) (Ioi 0) θ := by
  constructor
  · rintro ⟨a, b⟩
    refine ⟨a, fun θ' h' => ?_⟩
    have := b θ' h'; rw [baseGroup_eq hB hr z h', baseGroup_eq hB hr z a] at this; linarith
  · rintro ⟨a, b⟩
    refine ⟨a, fun θ' h' => ?_⟩
    have := b θ' h'; rw [baseGroup_eq hB hr z h', baseGroup_eq hB hr z a]; linarith

/-- **Theorem 9, with Theorem 6**: at a held baseline, with as many values of the covariates as numbers in `k`, for any rows in any windows, a `k` is the highest point exactly if each value has its own best rate there; there is one exactly if each value has a best rate; the value is then the sum of theirs; and a top in `k` is the highest point. -/
theorem base_groups [FiniteDimensional ℝ E] (hB : Baseline H h) (hr : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) (hf : FormRank rows v) (hcard : (values rows).card = Module.finrank ℝ E) :
    (∀ k, Highest (baseLik rows v H h) univ k ↔ ∀ z ∈ values rows, Highest (baseGroup rows H h z) (Ioi 0) (exp (v z k))) ∧
    ((∃ k, Highest (baseLik rows v H h) univ k) ↔ ∀ z ∈ values rows, ∃ θ, Highest (baseGroup rows H h z) (Ioi 0) θ) ∧
    (∀ k, baseLik rows v H h k = ∑ z ∈ values rows, baseGroup rows H h z (exp (v z k))) ∧ ∀ k, IsLocalMax (baseLik rows v H h) k → Highest (baseLik rows v H h) univ k := by
  have e : baseLik rows v H h = fun k => formLik (hazardRows H rows) v 1 k + (rows.map fun r => hazardOf h r.row).sum := funext (baseLik_eq hB hr)
  have hs' : ∀ r ∈ hazardRows H rows, r.row.Says := fun r' hr' => by obtain ⟨r, hrr, rfl⟩ := mem_hazardRows.1 hr'; exact (onHazard_facts hB (hr r hrr)).2.2.1.2 (hs r hrr)
  obtain ⟨g1, g2, -, g4⟩ := form_groups (hazardRows_legal hB hr) hs' (hazardRows_rank hB hr hf) (by rw [hazardRows_values]; exact hcard) one_pos
  rw [hazardRows_values] at g1 g2
  refine ⟨fun k => ?_, ?_, fun k => ?_, fun k hk => ?_⟩
  · rw [e, highest_add_const, g1]; exact forall₂_congr fun z _ => (base_highest hB hr z _).symm
  · rw [e]
    refine (exists_congr fun k => highest_add_const _).trans (g2.trans (forall₂_congr fun z _ => ?_))
    exact ⟨fun ⟨_, θ, hθ⟩ => ⟨θ, (base_highest hB hr z θ).2 hθ⟩, fun ⟨θ, hθ⟩ => ⟨mem_Ioi.2 one_pos, θ, (base_highest hB hr z θ).1 hθ⟩⟩
  · -- the rows by their values
    classical
    have key : ∀ (l : List (PHRow p)) (Z : Finset (Fin p → ℝ)), (∀ r ∈ l, r.z ∈ Z) → baseLik l v H h k = ∑ z ∈ Z, baseGroup l H h z (exp (v z k)) := by
      intro l Z hZ
      induction l with
      | nil => simp [baseLik, baseGroup, groupRows]
      | cons r l ih =>
        have := ih fun r hr => hZ r (List.mem_cons_of_mem _ hr)
        have g : ∀ z, baseGroup (r :: l) H h z (exp (v z k)) = (if z = r.z then baseRow H h r.row (v z k) else 0) + baseGroup l H h z (exp (v z k)) := fun z => by
          unfold baseGroup groupRows
          by_cases hz : r.z = z
          · rw [List.filter_cons_of_pos (by simpa using hz), List.map_cons, List.map_cons, List.sum_cons, log_exp, ite_eq_left hz.symm]
          · rw [List.filter_cons_of_neg (by simpa using hz), ite_eq_right (Ne.symm hz), zero_add]
        simp only [g]
        rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Z r.z, ite_eq_left (hZ r List.mem_cons_self), ← this]
        simp [baseLik]
    exact key rows _ fun r hrr => mem_values.2 ⟨r, hrr, rfl⟩
  · have : IsLocalMax (formLik (hazardRows H rows) v 1) k := by
      rw [e] at hk; filter_upwards [hk] with k' hk' using by linarith
    rw [e]; exact (highest_add_const _).2 (g4 k this)

/-! ## The surface over the numbers of the baseline -/

variable {B : Type*} [TopologicalSpace B] {Hs hs : B → ℝ → ℝ} {I : Set B}

/-- **Theorem 9** of ph_one_curve.rst, its last sentence, with Theorem 4 (so with Theorem 2 and with the middle rule too). `ψ` in `I`, an open set of any space, are the numbers of the baseline. If the log-likelihood is continuous in `(ψ, k)` and (3) holds at each `ψ`, all peaks lie on one surface `(ψ, k(ψ))`, and are the peaks of the highest value `ℓ*(ψ)`. -/
theorem base_surface [FiniteDimensional ℝ E] (hI : IsOpen I) (hB : ∀ ψ ∈ I, Baseline (Hs ψ) (hs ψ)) (hr : ∀ r ∈ rows, r.row.Legal) (hf : FormRank rows v) (hm : ∀ ψ ∈ I, BaseRule (Hs ψ) rows)
    (hc : ContinuousOn (fun q : B × E => baseLik rows v (Hs q.1) (hs q.1) q.2) (I ×ˢ univ)) :
    (∀ {ψ k}, IsPeakOf (fun q : B × E => baseLik rows v (Hs q.1) (hs q.1) q.2) (I ×ˢ univ) (ψ, k) → k = highestAt (fun ψ => baseLik rows v (Hs ψ) (hs ψ)) univ ψ) ∧
    BijOn Prod.fst {q | IsPeakOf (fun q : B × E => baseLik rows v (Hs q.1) (hs q.1) q.2) (I ×ˢ univ) q} {ψ | IsPeakOf (highCurve (fun ψ => baseLik rows v (Hs ψ) (hs ψ)) univ) (curveSet (fun ψ => baseLik rows v (Hs ψ) (hs ψ)) I univ) ψ} := by
  have conc := fun ψ hψ => (base_same_covariates (v := v) (hB ψ hψ) hr hf (hm ψ hψ)).1
  exact ⟨fun hp => ((isPeak_iff_highCurve hI isOpen_univ hc conc).1 hp).2.1, peaks_bijOn_highCurve hI isOpen_univ hc conc⟩

end Surpyval.PhOneCurveBaseline

#print axioms Surpyval.PhOneCurveBaseline.base_row
#print axioms Surpyval.PhOneCurveBaseline.base_middle_rule
#print axioms Surpyval.PhOneCurveBaseline.base_same_covariates
#print axioms Surpyval.PhOneCurveBaseline.base_no_ends
#print axioms Surpyval.PhOneCurveBaseline.base_groups
#print axioms Surpyval.PhOneCurveBaseline.base_surface
