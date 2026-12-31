import SurpyvalProofs.EtaSigma
import SurpyvalProofs.TurningCount
import SurpyvalProofs.RingLevel

/-!
# The rows taken apart into pieces, and shapes near 0

`docs/proofs/turning_count.rst` takes every row apart into *pieces*: stretches of ages that are run through or failed in, each with a weight. `rowPieces` does this for one row and `pieces` for all of them, and `rate_pieces` and `line_pieces` say that the two slopes are the page's sums over them.
A piece from the start of time has `s = 0`, as the ages are here themselves and not their logs.

**Theorem 5** is `no_best_small` (a), `no_level_small` (b), `no_level_small_rate` (c), and `no_level_small_rare` (d, in `PiecesRare.lean`). (3) of the page, the slope with `u = k / b` held as `N / b + S`, is `slope_held`, and `heldCount_eq` says what `N` is.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## Pieces -/

/-- A stretch of ages `(s, e]` with a weight. `gone`: the unit is known to have failed in it; else it was run through. -/
structure Piece where
  s : ℝ
  e : ℝ
  W : ℝ
  gone : Bool

namespace Piece

/-- `E`, the hazard over the piece with `k = 1`; `m`, the mean log age; `V`, the variance; and `δ`. -/
noncomputable def E (J : Piece) (b : ℝ) : ℝ := hazSize J.s J.e b
noncomputable def m (J : Piece) (b : ℝ) : ℝ := ageMean J.s J.e b
noncomputable def V (J : Piece) (b : ℝ) : ℝ := ageVar J.s J.e b
noncomputable def δ (J : Piece) (b : ℝ) : ℝ := tailOf b J.s J.e

/-- `ψ`: `η(z)` for a piece failed in, and `-z` for one run through. -/
noncomputable def psi (J : Piece) (z : ℝ) : ℝ := if J.gone then etaOf z else -z

/-- An age or 0, and a later one. -/
def Fine (J : Piece) : Prop := 0 ≤ J.s ∧ J.s < J.e

lemma E_pos {J : Piece} (h : J.Fine) {b : ℝ} (hb : 0 < b) : 0 < J.E b := hazSize_pos h.1 h.2 hb

/-- `m = e - 1 / b + δ`. -/
lemma m_form {J : Piece} (h : J.Fine) {b : ℝ} (hb : 0 < b) : J.m b = log J.e - 1 / b + J.δ b := by
  obtain ⟨hs, hse⟩ := h
  unfold m δ tailOf
  rcases hs.eq_or_lt with e | hs
  · rw [← e, ite_eq_left rfl, ageMean_start (hs.trans_lt hse) hb]; ring
  · have hl : 0 < log J.e - log J.s := sub_pos.mpr (log_lt_log hs hse)
    have pp := rpow_pos_of_pos hs b
    have e : J.e ^ b = J.s ^ b * exp (b * (log J.e - log J.s)) := by
      rw [rpow_def_of_pos (hs.trans hse), rpow_def_of_pos hs, ← exp_add]; congr 1; ring
    have g := (expm1_pos (mul_pos hb hl)).ne'
    unfold ageMean
    rw [ite_eq_right hs.ne', e]
    have : J.s ^ b * exp (b * (log J.e - log J.s)) - J.s ^ b ≠ 0 := by
      rw [show J.s ^ b * exp (b * (log J.e - log J.s)) - J.s ^ b = J.s ^ b * (exp (b * (log J.e - log J.s)) - 1) by ring]; exact mul_ne_zero pp.ne' g
    field_simp; ring

end Piece

/-- A sum over pieces. -/
noncomputable def sumP (P : List Piece) (F : Piece → ℝ) : ℝ := (P.map F).sum

lemma sumP_congr {P : List Piece} {F G : Piece → ℝ} (h : ∀ J ∈ P, F J = G J) : sumP P F = sumP P G := by
  unfold sumP; rw [List.map_congr_left h]

lemma sumP_le {P : List Piece} {F G : Piece → ℝ} (h : ∀ J ∈ P, F J ≤ G J) : sumP P F ≤ sumP P G := List.sum_le_sum h

lemma sumP_add (P : List Piece) (F G : Piece → ℝ) : (sumP P fun J => F J + G J) = sumP P F + sumP P G := List.sum_map_add

lemma sumP_scaled (P : List Piece) (F : Piece → ℝ) (c : ℝ) : (sumP P fun J => c * F J) = c * sumP P F := List.sum_map_mul_left P F c

lemma sumP_sub (P : List Piece) (F G : Piece → ℝ) : (sumP P fun J => F J - G J) = sumP P F - sumP P G := by
  have := sumP_add P (fun J => F J - G J) G
  simp only [sub_add_cancel] at this; linarith

lemma sumP_neg (P : List Piece) (F : Piece → ℝ) : (sumP P fun J => -F J) = -sumP P F := by
  have := sumP_scaled P F (-1)
  simpa only [neg_mul, one_mul] using this

lemma sumP_abs (P : List Piece) (F : Piece → ℝ) : |sumP P F| ≤ sumP P fun J => |F J| := by
  unfold sumP
  induction P with
  | nil => simp
  | cons J P ih => simp only [List.map_cons, List.sum_cons]; exact (abs_add_le _ _).trans (by linarith)

/-! ## The pieces of a row -/

/-- A piece that ends where the range does, if it has an end. -/
def endPiece (f : ℝ → Piece) : WithTop ℝ → List Piece
  | ⊤ => []
  | (q : ℝ) => [f q]

open Classical in
/-- The pieces of a row: *run through* `(l, p]`, if `p > l`; *failed in* `(p, q]`, if the unit failed by `q` and not just at an age; and the window `(l, r]`, if it ends, with minus the weight. -/
noncomputable def rowPieces (row : Row) : List Piece :=
  (if row.l < row.aliveAt then [⟨row.l, row.aliveAt, row.n, false⟩] else []) ++
    (endPiece (fun q => ⟨row.aliveAt, q, row.n, true⟩) row.goneBy ++ endPiece (fun r => ⟨row.l, r, -row.n, true⟩) row.r)

/-- The pieces of the data. -/
noncomputable def pieces (rows : List Row) : List Piece := rows.flatMap rowPieces

/-- `X`: the weight of the failures at known ages; `A`: the same, times the log of the age. -/
noncomputable def exactly (rows : List Row) : ℝ := sumRows rows fun row => row.n * row.exact
noncomputable def exactAges (rows : List Row) : ℝ := sumRows rows fun row => row.n * (row.exact * log row.aliveAt)

lemma sumP_pieces (rows : List Row) (F : Piece → ℝ) : sumP (pieces rows) F = sumRows rows fun row => sumP (rowPieces row) F := by
  unfold pieces sumRows sumP
  induction rows with
  | nil => rfl
  | cons row rows ih => simp only [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons, ih]

open Classical in
lemma sumP_row (row : Row) (F : Piece → ℝ) : sumP (rowPieces row) F =
    (if row.l < row.aliveAt then F ⟨row.l, row.aliveAt, row.n, false⟩ else 0) + onEnd (fun q => F ⟨row.aliveAt, q, row.n, true⟩) row.goneBy + onEnd (fun r => F ⟨row.l, r, -row.n, true⟩) row.r := by
  have e : ∀ (f : ℝ → Piece) (q : WithTop ℝ), ((endPiece f q).map F).sum = onEnd (fun q => F (f q)) q := fun f q => by
    induction q with
    | top => rfl
    | coe q => simp [endPiece, onEnd]
  unfold sumP rowPieces
  rw [List.map_append, List.map_append, List.sum_append, List.sum_append, e, e]
  split_ifs <;> simp [add_assoc]

/-- The pieces of legal rows are stretches. -/
lemma pieces_fine {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ∀ J ∈ pieces rows, J.Fine := by
  intro J hJ
  obtain ⟨row, hr, hJ⟩ := List.mem_flatMap.mp hJ
  obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  unfold rowPieces at hJ
  rcases List.mem_append.mp hJ with k | k
  · split_ifs at k with c
    · rw [List.mem_singleton.mp k]; exact ⟨hl, c⟩
    · exact absurd k List.not_mem_nil
  rcases List.mem_append.mp k with k | k
  · generalize row.goneBy = q at *
    induction q with
    | top => exact absurd k List.not_mem_nil
    | coe q => rw [List.mem_singleton.mp k]; exact ⟨hl.trans hls, WithTop.coe_lt_coe.mp hstop⟩
  · generalize row.r = r at *
    induction r with
    | top => exact absurd k List.not_mem_nil
    | coe r => rw [List.mem_singleton.mp k]; exact ⟨hl, WithTop.coe_lt_coe.mp hlr⟩

lemma onEnd_scaled (f : ℝ → ℝ) (c : ℝ) (q : WithTop ℝ) : onEnd (fun x => c * f x) q = c * onEnd f q := by
  induction q with
  | top => exact (mul_zero c).symm
  | coe q => rfl

section Slopes

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
include h

/-- **`ℓ_c = ∑ W ψ + X`.** -/
theorem rate_pieces (b k : ℝ) : rateSum rows b k = (sumP (pieces rows) fun J => J.W * J.psi (k * J.E b)) + exactly rows := by
  unfold rateSum exactly
  rw [sumP_pieces, ← sumRows_add]
  refine sumRows_congr fun row hr => ?_
  obtain ⟨-, -, hls, -⟩ := Row.parts (h row hr)
  rw [sumP_row]
  simp only [Piece.psi, Piece.E, Bool.false_eq_true, ite_false, ite_true, neg_mul]
  rw [onEnd_scaled]
  have e : onEnd (fun r => -(row.n * etaOf (k * hazSize row.l r b))) row.r = -row.n * onEnd (fun r => etaOf (k * hazSize row.l r b)) row.r := by
    rw [← onEnd_scaled]; exact onEnd_combine fun x _ => by ring
  rw [e]
  unfold Row.inRate
  split_ifs with c
  · ring
  · have : row.l = row.aliveAt := le_antisymm hls (not_lt.mp c)
    rw [← this]; simp only [hazSize, sub_self, zero_div]; ring

/-- **The slope along a line** on which `log k` moves at the rate `φ` is `∑ W ψ (m + φ) + A + φ X`. For `φ = 0` it is the page's `ℓ_b`, and for `φ = - τ` the page's `F_τ` in (1). -/
theorem line_pieces (φ b k : ℝ) : lineSum rows φ b k = (sumP (pieces rows) fun J => J.W * J.psi (k * J.E b) * (J.m b + φ)) + exactAges rows + φ * exactly rows := by
  unfold lineSum exactly exactAges
  rw [sumP_pieces, ← sumRows_scaled, ← sumRows_add, ← sumRows_add]
  refine sumRows_congr fun row hr => ?_
  obtain ⟨-, -, hls, -⟩ := Row.parts (h row hr)
  rw [sumP_row]
  simp only [Piece.psi, Piece.E, Piece.m, Bool.false_eq_true, ite_false, ite_true]
  have e1 : onEnd (fun q => row.n * etaOf (k * hazSize row.aliveAt q b) * (ageMean row.aliveAt q b + φ)) row.goneBy = row.n * onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (φ + ageMean row.aliveAt q b)) row.goneBy := by
    rw [← onEnd_scaled]; exact onEnd_combine fun x _ => by ring
  have e2 : onEnd (fun r => -row.n * etaOf (k * hazSize row.l r b) * (ageMean row.l r b + φ)) row.r = -row.n * onEnd (fun r => etaOf (k * hazSize row.l r b) * (φ + ageMean row.l r b)) row.r := by
    rw [← onEnd_scaled]; exact onEnd_combine fun x _ => by ring
  rw [e1, e2]
  unfold Row.alongLine
  split_ifs with c
  · ring
  · have : row.l = row.aliveAt := le_antisymm hls (not_lt.mp c)
    rw [← this]; simp only [hazSize, sub_self, zero_div]; ring

omit h in
/-- A level point, in the pieces. -/
lemma flat_pieces (b k : ℝ) : FlatAt rows b k ↔ rateSum rows b k = 0 ∧ lineSum rows 0 b k = 0 := by
  refine ⟨fun f => ⟨f.1, f.2 0⟩, fun f => ⟨f.1, fun c => ?_⟩⟩
  have := line_same f.1 c 0
  exact this.trans f.2

end Slopes

/-! ## Shapes near 0 -/

/-- `θ`: `1 / 2` for a piece failed in, and 1 for one run through. -/
noncomputable def Piece.half (J : Piece) : ℝ := if J.gone then 1 / 2 else 1

/-- `N` of (3): the exact failures, and the weights of the pieces with a start that were failed in. -/
noncomputable def heldCount (rows : List Row) : ℝ := exactly rows + sumP (pieces rows) fun J => if J.s ≠ 0 ∧ J.gone then J.W else 0

/-- `S` of (3), at `u = k / b`. -/
noncomputable def heldSum (rows : List Row) (b u : ℝ) : ℝ :=
  (sumP (pieces rows) fun J => if J.s ≠ 0 then J.W * (if J.gone then J.m b - sigmaOf (u * b * J.E b) * (u * J.E b * (1 + b * J.m b)) else -(u * J.E b * (1 + b * J.m b)))
    else J.W * (if J.gone then etaOf (u * b * J.E b) * log J.e else -(u * b * J.E b * log J.e))) + exactAges rows

section Small

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
include h

/-- **(3)**: with `u = k / b` held the slope in `b` is `N / b + S`. -/
theorem slope_held {b u : ℝ} (hb : 0 < b) (hu : 0 < u) : lineSum rows (1 / b) b (u * b) = heldCount rows / b + heldSum rows b u := by
  rw [line_pieces h, heldCount, heldSum, add_div, div_eq_mul_one_div (sumP _ _), mul_comm (sumP _ _) (1 / b), ← sumP_scaled]
  rw [show exactly rows / b = 1 / b * exactly rows by ring]
  have : (sumP (pieces rows) fun J => J.W * J.psi (u * b * J.E b) * (J.m b + 1 / b)) = (sumP (pieces rows) fun J => 1 / b * if J.s ≠ 0 ∧ J.gone then J.W else 0) +
      sumP (pieces rows) fun J => if J.s ≠ 0 then J.W * (if J.gone then J.m b - sigmaOf (u * b * J.E b) * (u * J.E b * (1 + b * J.m b)) else -(u * J.E b * (1 + b * J.m b)))
        else J.W * (if J.gone then etaOf (u * b * J.E b) * log J.e else -(u * b * J.E b * log J.e)) := by
    rw [← sumP_add]
    refine sumP_congr fun J hJ => ?_
    have f := pieces_fine h J hJ
    have z := mul_pos (mul_pos hu hb) (J.E_pos f hb)
    have b0 := hb.ne'
    unfold Piece.psi
    by_cases s : J.s = 0
    · have : J.m b + 1 / b = log J.e := by unfold Piece.m; rw [s, ageMean_start (by have := f.2; rwa [s] at this) hb]; ring
      rw [this]
      cases J.gone <;> simp [s] <;> ring
    · cases J.gone
      · simp only [s, ne_eq, not_false_eq_true, Bool.false_eq_true, and_false, ite_false, ite_true]; field_simp; ring
      · simp only [s, ne_eq, not_false_eq_true, and_self, ite_true]; rw [eta_sigma_eq z]; field_simp; ring
  rw [this]; ring

/-- **What `N` is**: the weight of the rows of the kind (5) of `counting_peaks.rst`, the units that were seen to run at some age, or came in at one, are known to have failed, and have not a window with two ends. So `N ≥ 0`. -/
theorem heldCount_eq [DecidablePred Row.Fifth] : heldCount rows = (sumRows rows fun row => if row.Fifth then row.n else 0) ∧ 0 ≤ heldCount rows := by
  classical
  have e : heldCount rows = sumRows rows fun row => if row.Fifth then row.n else 0 := by
    unfold heldCount exactly
    rw [sumP_pieces, ← sumRows_add]
    refine sumRows_congr fun row hr => ?_
    obtain ⟨-, hl, hls, hstop, hlr, hkind⟩ := Row.parts (h row hr)
    rw [sumP_row]
    simp only [Bool.false_eq_true, and_false, ite_false, and_true, ite_self, zero_add]
    suffices key : (row.Fifth → row.n * row.exact + (onEnd (fun _ => if row.aliveAt ≠ 0 then row.n else 0) row.goneBy + onEnd (fun _ => if row.l ≠ 0 then -row.n else 0) row.r) = row.n) ∧
        (¬row.Fifth → row.n * row.exact + (onEnd (fun _ => if row.aliveAt ≠ 0 then row.n else 0) row.goneBy + onEnd (fun _ => if row.l ≠ 0 then -row.n else 0) row.r) = 0) by
      by_cases c : row.Fifth
      · rw [ite_eq_left c]; exact key.1 c
      · rw [ite_eq_right c]; exact key.2 c
    unfold Row.Fifth Row.Gone
    generalize row.goneBy = q at *
    generalize row.r = r at *
    have pos : 0 < row.aliveAt ↔ row.aliveAt ≠ 0 := ⟨ne_of_gt, fun k => lt_of_le_of_ne (hl.trans hls) (Ne.symm k)⟩
    have lp : row.l ≠ 0 → row.aliveAt ≠ 0 := fun k => ((lt_of_le_of_ne hl (Ne.symm k)).trans_le hls).ne'
    rcases hkind with ⟨h1, rfl, h3⟩ | ⟨h1, h2⟩
    · have p : row.aliveAt ≠ 0 := (hl.trans_lt h3).ne'
      induction r with
      | top => simp [h1, p, pos, onEnd]
      | coe r => by_cases l0 : row.l = 0 <;> simp [h1, p, pos, onEnd, l0]
    · induction q with
      | top => rw [top_le_iff.mp h2]; simp [h1, onEnd]
      | coe q => induction r with
        | top => by_cases p0 : row.aliveAt = 0 <;> simp [h1, pos, onEnd, p0]
        | coe r =>
          by_cases l0 : row.l = 0
          · by_cases p0 : row.aliveAt = 0 <;> simp [h1, pos, onEnd, p0, l0]
          · simp [h1, pos, onEnd, l0, lp l0]
  refine ⟨e, e ▸ sumRows_atLeast fun row hr => ?_⟩
  split_ifs
  · exact (Row.parts (h row hr)).1.le
  · exact le_rfl

/-- `σ` of `counting_peaks.rst`, the slope in `k` at `k = 0`, is `- ∑ W θ E`. -/
lemma start_pieces (b : ℝ) : startSlope rows b = -sumP (pieces rows) fun J => J.W * J.half * J.E b := by
  unfold startSlope
  rw [sumP_pieces, ← sumRows_neg]
  refine sumRows_congr fun row hr => ?_
  obtain ⟨-, -, hls, -⟩ := Row.parts (h row hr)
  rw [sumP_row]
  simp only [Piece.half, Piece.E, Bool.false_eq_true, ite_false, ite_true]
  have e1 : onEnd (fun q => row.n * (1 / 2) * hazSize row.aliveAt q b) row.goneBy = row.n * onEnd (fun q => hazSize row.aliveAt q b / 2) row.goneBy := by
    rw [← onEnd_scaled]; exact onEnd_combine fun x _ => by ring
  have e2 : onEnd (fun r => -row.n * (1 / 2) * hazSize row.l r b) row.r = -row.n * onEnd (fun r => hazSize row.l r b / 2) row.r := by
    rw [← onEnd_scaled]; exact onEnd_combine fun x _ => by ring
  rw [e1, e2]
  split_ifs with c
  · ring
  · have : row.l = row.aliveAt := le_antisymm hls (not_lt.mp c)
    rw [← this]; simp only [hazSize, sub_self, zero_div]; ring

/-- **Theorem 5 (a).** Every unit that is known to have failed is in a window that ends, and `∑ W θ E > 0` for all `b ≤ B`. Then no `b ≤ B` has a best scale: the slope in it is below 0 at every scale. -/
theorem no_best_small {B : ℝ} (win : ∀ row ∈ rows, row.Gone → row.r ≠ ⊤) (pos : ∀ b ∈ Ioc 0 B, 0 < sumP (pieces rows) fun J => J.W * J.half * J.E b) :
    ∀ b ∈ Ioc 0 B, ∀ k, 0 < k → rateSum rows b k < 0 := fun b hb k hk => by
  have := rate_below_start h hb.1 hk win
  rw [start_pieces h] at this
  nlinarith [pos b hb]

variable (hs : ∃ row ∈ rows, row.Says)
include hs

/-- **Theorem 5 (b).** The slope in the scale is above 0 at `u₁` and below 0 at `u₂` for all `b ≤ B`, and one of `S > 0`; `N / B + S > 0`; `N = 0` and `S < 0` holds for all `b ≤ B` and `u₁ ≤ u ≤ u₂`. Then no `b ≤ B` is a level point. -/
theorem no_level_small {B u₁ u₂ : ℝ} (h1 : 0 < u₁) (h2 : 0 < u₂) (up : ∀ b ∈ Ioc 0 B, 0 < rateSum rows b (u₁ * b)) (down : ∀ b ∈ Ioc 0 B, rateSum rows b (u₂ * b) < 0)
    (one : (∀ b ∈ Ioc 0 B, ∀ u ∈ Icc u₁ u₂, 0 < heldSum rows b u) ∨ (∀ b ∈ Ioc 0 B, ∀ u ∈ Icc u₁ u₂, 0 < heldCount rows / B + heldSum rows b u) ∨
      heldCount rows = 0 ∧ ∀ b ∈ Ioc 0 B, ∀ u ∈ Icc u₁ u₂, heldSum rows b u < 0) : ∀ b ∈ Ioc 0 B, ¬LevelAt rows b := by
  classical
  rintro b hb ⟨k, hk, f⟩
  have b0 := hb.1
  have N0 := (heldCount_eq h).2
  refine Turning.no_flat_between h hs b0 (mul_pos h1 b0) (mul_pos h2 b0) (up b hb) (down b hb) (1 / b) (fun k hk => ?_) k hk f
  have m : k / b ∈ Icc u₁ u₂ := ⟨by rw [le_div_iff₀ b0]; exact hk.1.le, by rw [div_le_iff₀ b0]; exact hk.2.le⟩
  have := slope_held h b0 (h1.trans_le m.1)
  rw [div_mul_cancel₀ _ b0.ne'] at this
  rw [this]
  rcases one with o | o | ⟨o1, o2⟩
  · have := o b hb _ m; have := div_nonneg N0 b0.le; linarith
  · have := o b hb _ m; have := div_le_div_of_nonneg_left N0 b0 hb.2; linarith
  · have := o2 b hb _ m; rw [o1, zero_div, zero_add]; exact this.ne

/-- **Theorem 5 (c).** The same with `k` in the place of `u`, and `ℓ_b = ∑ W ψ m + A` in the place of the slope with `u` held. -/
theorem no_level_small_rate {B k₁ k₂ : ℝ} (h1 : 0 < k₁) (h2 : 0 < k₂) (up : ∀ b ∈ Ioc 0 B, 0 < rateSum rows b k₁) (down : ∀ b ∈ Ioc 0 B, rateSum rows b k₂ < 0)
    (one : ∀ b ∈ Ioc 0 B, ∀ k ∈ Icc k₁ k₂, (sumP (pieces rows) fun J => J.W * J.psi (k * J.E b) * J.m b) + exactAges rows ≠ 0) : ∀ b ∈ Ioc 0 B, ¬LevelAt rows b := by
  rintro b hb ⟨k, hk, f⟩
  refine Turning.no_flat_between h hs hb.1 h1 h2 (up b hb) (down b hb) 0 (fun k hk => ?_) k hk f
  rw [line_pieces h]; simp only [add_zero, zero_mul]; exact one b hb k ⟨hk.1.le, hk.2.le⟩

end Small

end Surpyval

#print axioms Surpyval.rate_pieces
#print axioms Surpyval.line_pieces
#print axioms Surpyval.slope_held
#print axioms Surpyval.heldCount_eq
#print axioms Surpyval.no_best_small
#print axioms Surpyval.no_level_small
#print axioms Surpyval.no_level_small_rate
