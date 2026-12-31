import SurpyvalProofs.FineStrips

/-!
# Very large shapes, where one age explains every row

**Theorem 6** of `docs/proofs/turning_count.rst`. `P` is the last age to which a unit was seen to run, and it explains every row (`OneAge`). `w = k P ^ b / b` is held, the hazard from no start up to `P`, and `H` is a piece that ends at `P`, whose mean age is the page's `τ`.
The page's list of what the pieces add to the slope is `late_list`; (a) is `late_piece_most` and `no_level_large`, and (b) is `late_sign` and `no_level_large_first`.
-/

open Real Set Filter Topology

namespace Surpyval

/-- **An age `P` explains every row**: no unit was seen to run past `P` after it came in (on the page `P` is the last such age, which the theorems do not need); there are no failures at known ages; and a unit found failed by an age `q < P` was so in a window that ends at `q`. -/
structure OneAge (rows : List Row) (P : ℝ) : Prop where
  pos : 0 < P
  reach : ∀ row ∈ rows, row.l < row.aliveAt → row.aliveAt ≤ P
  none : ∀ row ∈ rows, row.exact = 0
  early : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → q < P → row.r = q

/-- `k` for the hazard `w` up to `P`. -/
noncomputable def rateAt (P b w : ℝ) : ℝ := w * b / P ^ b

/-- `e ^ (- b (P - x))` for the log ages: `(x / P) ^ b`, which is 0 for no start. -/
noncomputable def ageShare (P b x : ℝ) : ℝ := (x / P) ^ b

section Shares

variable {P b x w : ℝ}

lemma ageShare_nonneg (hP : 0 < P) (hx : 0 ≤ x) : 0 ≤ ageShare P b x := by unfold ageShare; positivity

lemma ageShare_exp (hP : 0 < P) (hx : 0 < x) : ageShare P b x = exp (b * (log x - log P)) := by
  unfold ageShare; rw [rpow_def_of_pos (div_pos hx hP), log_div hx.ne' hP.ne']; congr 1; ring

lemma ageShare_zero (hb : 0 < b) : ageShare P b 0 = 0 := by unfold ageShare; rw [zero_div, zero_rpow hb.ne']

lemma ageShare_self (hP : 0 < P) : ageShare P b P = 1 := by unfold ageShare; rw [div_self hP.ne', one_rpow]

lemma ageShare_le (hP : 0 < P) (hb : 0 < b) {y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) : ageShare P b x ≤ ageShare P b y :=
  rpow_le_rpow (div_nonneg hx hP.le) (div_le_div_of_nonneg_right hxy hP.le) hb.le

/-- The hazard of a piece. -/
lemma haz_share (hP : 0 < P) (hb : 0 < b) {J : Piece} (hJ : J.Fine) : rateAt P b w * J.E b = w * (ageShare P b J.e - ageShare P b J.s) := by
  unfold rateAt Piece.E hazSize ageShare
  rw [div_rpow (hJ.1.trans hJ.2.le) hP.le, div_rpow hJ.1 hP.le]
  have := (rpow_pos_of_pos hP b).ne'
  have := hb.ne'
  field_simp

/-- `z δ = w d e ^ (- b (P - s))`. -/
lemma haz_rest (hP : 0 < P) (hb : 0 < b) {J : Piece} (hJ : J.Fine) : rateAt P b w * J.E b * J.δ b = w * ageShare P b J.s * J.d := by
  rw [haz_share hP hb hJ]
  unfold Piece.δ Piece.d tailOf
  obtain ⟨hs, hse⟩ := hJ
  rcases hs.eq_or_lt with e | hs
  · rw [← e, ite_eq_left rfl, ageShare_zero hb]; ring
  · have hl : 0 < log J.e - log J.s := sub_pos.mpr (log_lt_log hs hse)
    have g := (expm1_pos (mul_pos hb hl)).ne'
    have e : ageShare P b J.e = ageShare P b J.s * exp (b * (log J.e - log J.s)) := by rw [ageShare_exp hP hs, ageShare_exp hP (hs.trans hse), ← exp_add]; congr 1; ring
    rw [ite_eq_right hs.ne', e]; field_simp

lemma rateAt_pos (hP : 0 < P) (hb : 0 < b) (hw : 0 < w) : 0 < rateAt P b w := by unfold rateAt; positivity

end Shares

/-- `0 ≤ δ ≤ 1 / b`. -/
lemma rest_between {J : Piece} (hJ : J.Fine) {b : ℝ} (hb : 0 < b) : 0 ≤ J.δ b ∧ J.δ b ≤ 1 / b := by
  have := ageMean_in hb hJ.1 hJ.2
  have e := J.m_form hJ hb
  unfold Piece.m at e
  exact ⟨by linarith [this.2.1], by linarith [this.1]⟩

/-- `|η(y) - η(z)| ≤ |y - z| / 2`. -/
lemma eta_gap {y z : ℝ} (hy : 0 < y) (hz : 0 < z) : |etaOf y - etaOf z| ≤ 1 / 2 * |y - z| := by
  have := (convex_Ioi (0:ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le (f := etaOf) (f' := fun z => -(etaOf z * (1 - sigmaOf z))) (C := 1 / 2)
    (fun x hx => (eta_slope hx).1.hasDerivWithinAt) (fun x hx => by
      obtain ⟨-, a, b⟩ := eta_slope (z := x) hx
      rw [norm_eq_abs, abs_neg, abs_of_pos a]; exact b) (mem_Ioi.mpr hz) (mem_Ioi.mpr hy)
  simpa only [norm_eq_abs] using this

section Late

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {P : ℝ} (hP : OneAge rows P)
include h hP

omit h in
/-- A piece that ends after `P` was failed in. -/
lemma late_gone : ∀ J ∈ pieces rows, P < J.e → J.gone := by
  intro J hJ lt
  obtain ⟨row, hr, hJ⟩ := List.mem_flatMap.mp hJ
  unfold rowPieces at hJ
  rcases List.mem_append.mp hJ with k | k
  · split_ifs at k with c
    · rw [List.mem_singleton.mp k] at lt; exact absurd lt (not_lt.mpr (hP.reach row hr c))
    · exact absurd k List.not_mem_nil
  rcases List.mem_append.mp k with k | k
  · generalize row.goneBy = q at *
    induction q with
    | top => exact absurd k List.not_mem_nil
    | coe q => rw [List.mem_singleton.mp k]
  · generalize row.r = r at *
    induction r with
    | top => exact absurd k List.not_mem_nil
    | coe r => rw [List.mem_singleton.mp k]

/-- **The early pieces that were failed in are, for each end, of weights that add up to 0.** -/
lemma early_even (f : ℝ → ℝ) : (sumP (pieces rows) fun J => if J.e < P ∧ J.gone then J.W * f J.e else 0) = 0 := by
  rw [sumP_pieces]
  have : (sumRows rows fun row => sumP (rowPieces row) fun J => if J.e < P ∧ J.gone then J.W * f J.e else 0) = sumRows rows fun row => 0 * row.n := by
    refine sumRows_congr fun row hr => ?_
    obtain ⟨-, -, -, -, -, hkind⟩ := Row.parts (h row hr)
    have h1 : row.goneBy ≤ row.r := by
      rcases hkind with ⟨h1, -⟩ | h1
      · rw [hP.none row hr] at h1; norm_num at h1
      · exact h1.2
    have early := hP.early row hr
    rw [sumP_row]
    simp only [Bool.false_eq_true, and_false, ite_false, and_true, ite_self, zero_add, zero_mul]
    generalize row.goneBy = q at *
    generalize row.r = r at *
    induction q with
    | top => rw [top_le_iff.mp h1]; simp [onEnd]
    | coe q =>
      by_cases c : q < P
      · rw [early q rfl c]; simp only [onEnd, c, ite_true]; ring
      · induction r with
        | top => simp only [onEnd, c, ite_false, add_zero]
        | coe r =>
          have : ¬r < P := fun k => c ((WithTop.coe_le_coe.mp h1).trans_lt k)
          simp only [onEnd, c, this, ite_false, add_zero]
  rw [this, sumRows_scaled, zero_mul]

omit h in
lemma no_exact : exactly rows = 0 ∧ exactAges rows = 0 := by
  unfold exactly exactAges
  constructor
  · rw [show (sumRows rows fun row => row.n * row.exact) = sumRows rows fun row => 0 * row.n from sumRows_congr fun row hr => by rw [hP.none row hr]; ring, sumRows_scaled, zero_mul]
  · rw [show (sumRows rows fun row => row.n * (row.exact * log row.aliveAt)) = sumRows rows fun row => 0 * row.n from sumRows_congr fun row hr => by rw [hP.none row hr]; ring, sumRows_scaled, zero_mul]

end Late

/-- The four kinds of the page's list, at `k` with the hazard `w` up to `P`: what a piece that ends by `P` adds; the most that is left out of that, for an early one failed in; and what a late one adds. -/
noncomputable def Piece.byP (J H : Piece) (P b w : ℝ) : ℝ :=
  if J.e = P then J.W * J.psi (rateAt P b w * J.E b) * (J.δ b - H.δ b)
  else if J.e < P then
    if J.gone then J.W * etaOf (rateAt P b w * J.E b) * J.δ b
    else J.W * (w * (log P - log J.e) * ageShare P b J.e - w * (log P - log J.s) * ageShare P b J.s + rateAt P b w * J.E b * H.δ b)
  else 0
noncomputable def Piece.byPErr (J H : Piece) (P b w : ℝ) : ℝ := if J.e < P ∧ J.gone then 1 / 2 * |J.W| * (w * ageShare P b J.s) * (log P - log J.e + H.δ b) else 0
noncomputable def Piece.late (J H : Piece) (P b w : ℝ) : ℝ := if P < J.e then J.W * etaOf (rateAt P b w * J.E b) * (log J.e - log P + J.δ b - H.δ b) else 0

section List

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {P : ℝ} (hP : OneAge rows P) {H : Piece} (hH : H.Fine) (hHe : H.e = P)
include h hP hH hHe

/-- **The page's list.** With `τ` the mean age over `H`, the slope `F_τ` (at the best scale, `g`) is the sum of what the pieces add, to within the sum of what is left out. -/
theorem late_list {b w : ℝ} (hb : 0 < b) (hw : 0 < w) :
    |lineSum rows (-H.m b) b (rateAt P b w) - ((sumP (pieces rows) fun J => J.byP H P b w) + sumP (pieces rows) fun J => J.late H P b w)| ≤ sumP (pieces rows) fun J => J.byPErr H P b w := by
  have fine := pieces_fine h
  have P0 := hP.pos
  have k0 := rateAt_pos P0 hb hw
  have δH := rest_between hH hb
  have mH := Piece.m_form hH hb
  rw [hHe] at mH
  have even := early_even h hP fun e => (log e - log P - H.δ b) * etaOf (w * ageShare P b e)
  -- what is left out
  have rest : lineSum rows (-H.m b) b (rateAt P b w) = (sumP (pieces rows) fun J => J.byP H P b w) + (sumP (pieces rows) fun J => J.late H P b w) +
      sumP (pieces rows) fun J => if J.e < P ∧ J.gone then J.W * (log J.e - log P - H.δ b) * (etaOf (rateAt P b w * J.E b) - etaOf (w * ageShare P b J.e)) else 0 := by
    rw [line_pieces h, (no_exact hP).1, (no_exact hP).2, mul_zero, add_zero, add_zero]
    have : (sumP (pieces rows) fun J => J.W * J.psi (rateAt P b w * J.E b) * (J.m b + -H.m b)) = (sumP (pieces rows) fun J => J.byP H P b w) + (sumP (pieces rows) fun J => J.late H P b w) +
      (sumP (pieces rows) fun J => if J.e < P ∧ J.gone then J.W * (log J.e - log P - H.δ b) * (etaOf (rateAt P b w * J.E b) - etaOf (w * ageShare P b J.e)) else 0) +
      sumP (pieces rows) fun J => if J.e < P ∧ J.gone then J.W * ((log J.e - log P - H.δ b) * etaOf (w * ageShare P b J.e)) else 0 := by
      rw [← sumP_add, ← sumP_add, ← sumP_add]
      refine sumP_congr fun J hJ => ?_
      have f := fine J hJ
      rw [mH, Piece.m_form f hb]
      unfold Piece.byP Piece.late Piece.psi
      rcases lt_trichotomy J.e P with c | c | c
      · rw [ite_eq_right c.ne, ite_eq_left c, ite_eq_right (not_lt.mpr c.le)]
        cases g : J.gone
        · simp only [c, Bool.false_eq_true, and_false, ite_false]
          have r := haz_rest (w := w) P0 hb f
          have z := haz_share (w := w) P0 hb f
          unfold Piece.d at r
          have : rateAt P b w * J.E b * (log J.e - log P) = w * (ageShare P b J.e - ageShare P b J.s) * (log J.e - log P) := by rw [z]
          linear_combination (-J.W) * r - J.W * this
        · simp only [c, and_self, ite_true]; ring
      · have n1 : ¬(J.e < P ∧ J.gone = true) := fun k => absurd k.1 (not_lt.mpr c.ge)
        rw [ite_eq_left c, ite_eq_right (not_lt.mpr c.le), ite_eq_right n1, ite_eq_right n1, c]; ring
      · have n1 : ¬(J.e < P ∧ J.gone = true) := fun k => absurd k.1 (not_lt.mpr c.le)
        rw [ite_eq_right c.ne', ite_eq_right (not_lt.mpr c.le), ite_eq_left c, ite_eq_right n1, ite_eq_right n1, ite_eq_left (late_gone hP J hJ c)]; ring
    rw [this, even]; ring
  rw [rest, add_sub_cancel_left]
  refine (sumP_abs _ _).trans (sumP_le fun J hJ => ?_)
  have f := fine J hJ
  unfold Piece.byPErr
  split_ifs with c
  · have e0 : 0 < J.e := f.1.trans_lt f.2
    have lg := log_lt_log e0 c.1
    have z := haz_share (w := w) P0 hb f
    have s0 := ageShare_nonneg (b := b) P0 f.1
    have near := eta_gap (mul_pos k0 (J.E_pos f hb)) (mul_pos hw (by rw [ageShare_exp P0 e0]; exact exp_pos _ : 0 < ageShare P b J.e))
    have gap : |rateAt P b w * J.E b - w * ageShare P b J.e| = w * ageShare P b J.s := by
      rw [z, show w * (ageShare P b J.e - ageShare P b J.s) - w * ageShare P b J.e = -(w * ageShare P b J.s) by ring, abs_neg, abs_of_nonneg (mul_nonneg hw.le s0)]
    rw [gap] at near
    rw [abs_mul, abs_mul, show |log J.e - log P - H.δ b| = log P - log J.e + H.δ b by rw [abs_of_neg (by linarith [δH.1])]; ring]
    have : 0 ≤ |J.W| * (log P - log J.e + H.δ b) := mul_nonneg (abs_nonneg _) (by linarith [δH.1])
    calc _ ≤ |J.W| * (log P - log J.e + H.δ b) * (1 / 2 * (w * ageShare P b J.s)) := mul_le_mul_of_nonneg_left near this
      _ = _ := by ring
  · rw [abs_zero]

end List

/-! ## (a) -/

/-- `z_B = w₁ e ^ (B (e - P)) (1 - e ^ (- B d))`, the hazard of a late piece at `B` and `w₁`, and the most that the piece adds to `e ^ (b x₀) g`. -/
noncomputable def Piece.hazB (J : Piece) (P B w₁ : ℝ) : ℝ := w₁ * (ageShare P B J.e - ageShare P B J.s)
noncomputable def Piece.lateMost (J : Piece) (P B w₁ x₀ : ℝ) : ℝ := if P < J.e then 1.6 * |J.W| * J.hazB P B w₁ * exp (B * x₀ - J.hazB P B w₁) * (log J.e - log P + 1 / B) else 0

/-- `η(z) ≤ 1.6 z e ^ (- z)` for `z ≥ 1`. -/
lemma eta_late {z : ℝ} (hz : 1 ≤ z) : etaOf z ≤ 1.6 * (z * exp (-z)) := by
  have z0 : 0 < z := by linarith
  have g := expm1_pos z0
  have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  have big : 2.7 < exp z := lt_of_lt_of_le (by linarith [exp_one_gt_d9]) (exp_le_exp.mpr hz)
  unfold etaOf
  rw [div_le_iff₀ g]
  have : exp (-z) * (exp z - 1) = 1 - exp (-z) := by rw [mul_sub, e, mul_one]
  have small : exp (-z) ≤ 1 / 2.7 := by rw [exp_neg, inv_eq_one_div]; exact one_div_le_one_div_of_le (by norm_num) big.le
  calc z ≤ 1.6 * z * (1 - exp (-z)) := by norm_num at small ⊢; nlinarith
    _ = 1.6 * (z * exp (-z)) * (exp z - 1) := by rw [← this]; ring

/-- `z e ^ (- z)` falls from 1 on. -/
lemma haz_falls {y z : ℝ} (hy : 1 ≤ y) (hyz : y ≤ z) : z * exp (-z) ≤ y * exp (-y) := by
  have e : exp (-z) = exp (-y) * exp (-(z - y)) := by rw [← exp_add]; congr 1; ring
  have g := add_one_le_exp (z - y)
  have i : exp (-(z - y)) * exp (z - y) = 1 := by rw [← exp_add]; simp
  have p := exp_pos (-(z - y))
  have : z * exp (-(z - y)) ≤ y := by
    have : z ≤ y * exp (z - y) := by nlinarith
    calc z * exp (-(z - y)) ≤ y * exp (z - y) * exp (-(z - y)) := mul_le_mul_of_nonneg_right this p.le
      _ = y := by rw [mul_assoc, mul_comm (exp (z - y)), i, mul_one]
  rw [e]
  calc z * (exp (-y) * exp (-(z - y))) = exp (-y) * (z * exp (-(z - y))) := by ring
    _ ≤ exp (-y) * y := mul_le_mul_of_nonneg_left this (exp_pos _).le
    _ = _ := by ring

/-- From `B` on the hazard of a late piece grows at least as `e ^ (b (e - P))`. -/
lemma late_grows {J : Piece} (hJ : J.Fine) {P B b w₁ w : ℝ} (P0 : 0 < P) (hB : 0 < B) (hb : B ≤ b) (hw₁ : 0 < w₁) (hw : w₁ ≤ w) (late : P < J.e) :
    J.hazB P B w₁ * exp ((b - B) * (log J.e - log P)) ≤ w * (ageShare P b J.e - ageShare P b J.s) ∧ 0 < J.hazB P B w₁ := by
  have e0 := P0.trans late
  have b0 := hB.trans_le hb
  have lt : ageShare P B J.s < ageShare P B J.e := rpow_lt_rpow (div_nonneg hJ.1 P0.le) (div_lt_div_of_pos_right hJ.2 P0) hB
  have up : ageShare P b J.e = ageShare P B J.e * exp ((b - B) * (log J.e - log P)) := by rw [ageShare_exp P0 e0, ageShare_exp P0 e0, ← exp_add]; congr 1; ring
  have dn : ageShare P b J.s ≤ ageShare P B J.s * exp ((b - B) * (log J.e - log P)) := by
    rcases hJ.1.eq_or_lt with e | s0
    · rw [← e, ageShare_zero b0, ageShare_zero hB]; simp
    · rw [ageShare_exp P0 s0, ageShare_exp P0 s0, ← exp_add]
      refine exp_le_exp.mpr ?_
      have := log_lt_log s0 hJ.2
      nlinarith [mul_nonneg (sub_nonneg.mpr hb) (sub_pos.mpr this).le]
  refine ⟨?_, mul_pos hw₁ (sub_pos.mpr lt)⟩
  unfold Piece.hazB
  have p := exp_pos ((b - B) * (log J.e - log P))
  calc w₁ * (ageShare P B J.e - ageShare P B J.s) * exp ((b - B) * (log J.e - log P)) ≤ w * (ageShare P B J.e - ageShare P B J.s) * exp ((b - B) * (log J.e - log P)) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hw (sub_pos.mpr lt).le) p.le
    _ ≤ _ := by rw [up]; nlinarith [mul_le_mul_of_nonneg_left dn (hw₁.le.trans hw)]

/-- **Theorem 6 (a), the late pieces.** Let `z ≥ 1 + x₀ / (e - P)` at `b = B` and `w = w₁`. Then for all `b ≥ B` and `w ≥ w₁` the piece adds to `e ^ (b x₀) g` at most `1.6 |W| z_B e ^ (B x₀ - z_B) (e - P + 1 / B)`. -/
theorem late_piece_most {J H : Piece} (hJ : J.Fine) (hH : H.Fine) {P B b w₁ w x₀ : ℝ} (P0 : 0 < P) (hB : 0 < B) (hb : B ≤ b) (hw₁ : 0 < w₁) (hw : w₁ ≤ w) (x0 : 0 ≤ x₀)
    (large : P < J.e → 1 + x₀ / (log J.e - log P) ≤ J.hazB P B w₁) : exp (b * x₀) * |J.late H P b w| ≤ J.lateMost P B w₁ x₀ := by
  unfold Piece.late Piece.lateMost
  split_ifs with late
  · have b0 := hB.trans_le hb
    have g : 0 < log J.e - log P := sub_pos.mpr (log_lt_log P0 late)
    obtain ⟨grow, zB⟩ := late_grows hJ P0 hB hb hw₁ hw late
    have lg := large late
    rw [haz_share P0 b0 hJ]
    have z1 : 1 ≤ J.hazB P B w₁ := le_trans (by linarith [div_nonneg x0 g.le]) lg
    set zb := J.hazB P B w₁ with hzb
    set t := b - B with ht
    set G := log J.e - log P with hG
    have t0 : 0 ≤ t := sub_nonneg.mpr hb
    have ζ1 : 1 ≤ zb * exp (t * G) := by have := one_le_exp (mul_nonneg t0 g.le); nlinarith
    have eta : etaOf (w * (ageShare P b J.e - ageShare P b J.s)) ≤ 1.6 * (zb * exp (t * G) * exp (-(zb * exp (t * G)))) :=
      (eta_late (ζ1.trans grow)).trans (mul_le_mul_of_nonneg_left (haz_falls ζ1 grow) (by norm_num))
    have eta0 : 0 < etaOf (w * (ageShare P b J.e - ageShare P b J.s)) := etaOf_pos (by linarith)
    have gap : |log J.e - log P + J.δ b - H.δ b| ≤ G + 1 / B := by
      have a := rest_between hJ b0
      have c := rest_between hH b0
      have : 1 / b ≤ 1 / B := one_div_le_one_div_of_le hB hb
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    -- the exponent is the highest at `B`
    have ex : b * x₀ + t * G - zb * exp (t * G) ≤ B * x₀ - zb := by
      have a := add_one_le_exp (t * G)
      have c : x₀ + G ≤ zb * G := by
        have := mul_le_mul_of_nonneg_right lg g.le
        rw [add_mul, one_mul, div_mul_cancel₀ _ g.ne'] at this; linarith
      have : zb * (t * G) ≤ zb * (exp (t * G) - 1) := mul_le_mul_of_nonneg_left (by linarith) zB.le
      have : t * (x₀ + G) ≤ t * (zb * G) := mul_le_mul_of_nonneg_left c t0
      have : b * x₀ = B * x₀ + t * x₀ := by rw [ht]; ring
      linarith
    rw [abs_mul, abs_mul, abs_of_pos eta0]
    have W0 := abs_nonneg J.W
    calc exp (b * x₀) * (|J.W| * etaOf (w * (ageShare P b J.e - ageShare P b J.s)) * |G + J.δ b - H.δ b|)
        ≤ exp (b * x₀) * (|J.W| * (1.6 * (zb * exp (t * G) * exp (-(zb * exp (t * G))))) * (G + 1 / B)) := by
          refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
          exact mul_le_mul (mul_le_mul_of_nonneg_left eta W0) gap (abs_nonneg _) (mul_nonneg W0 (eta0.le.trans eta))
      _ = 1.6 * |J.W| * zb * exp (b * x₀ + t * G - zb * exp (t * G)) * (G + 1 / B) := by
          rw [sub_eq_add_neg (b * x₀ + t * G), exp_add, exp_add]; ring
      _ ≤ 1.6 * |J.W| * zb * exp (B * x₀ - zb) * (G + 1 / B) := by
          refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ex) (by positivity)) ?_
          have := one_div_pos.mpr hB; linarith
  · simp

section Large

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {P : ℝ} (hP : OneAge rows P) {H : Piece} (hH : H.Fine) (hHe : H.e = P)
include h hs hP hH hHe

omit hH hHe in
/-- A level point from `B` on is at some `w` from `w₁` to `w₂`. -/
lemma level_large {B w₁ w₂ : ℝ} (hB : 0 < B) (h1 : 0 < w₁) (h2 : 0 < w₂) (up : ∀ b, B ≤ b → 0 < rateSum rows b (rateAt P b w₁)) (down : ∀ b, B ≤ b → rateSum rows b (rateAt P b w₂) < 0)
    (H : Piece) (held : ∀ b, B ≤ b → ∀ w ∈ Icc w₁ w₂, lineSum rows (-H.m b) b (rateAt P b w) ≠ 0) : ∀ b, B ≤ b → ¬LevelAt rows b := by
  rintro b hb ⟨k, hk, f⟩
  have b0 := hB.trans_le hb
  have P0 := hP.pos
  refine Turning.no_flat_between h hs b0 (rateAt_pos P0 b0 h1) (rateAt_pos P0 b0 h2) (up b hb) (down b hb) (-H.m b) (fun k hk => ?_) k hk f
  have pp := rpow_pos_of_pos P0 b
  have e : k = rateAt P b (k * P ^ b / b) := by unfold rateAt; have := b0.ne'; have := pp.ne'; field_simp
  rw [e]
  refine held b hb _ ⟨?_, ?_⟩
  · have := hk.1.le; unfold rateAt at this; rw [le_div_iff₀ b0]; rwa [div_le_iff₀ pp] at this
  · have := hk.2.le; unfold rateAt at this; rw [div_le_iff₀ b0]; rwa [le_div_iff₀ pp] at this

/-- **Theorem 6 (a).** The slope in the scale is above 0 at `w₁` and below 0 at `w₂` for all `b ≥ B`; each late piece has `z ≥ 1 + x₀ / (e - P)` at `B` and `w₁`. If the page's sum times `e ^ (b x₀)`, with all that is left out and the most of the late pieces taken off, is above 0 for all `b ≥ B` and `w₁ ≤ w ≤ w₂`, or with both added it is below 0, no `b ≥ B` is a level point. On the page `x₀` is the smallest of the gaps; any `x₀ ≥ 0` will do. -/
theorem no_level_large {B w₁ w₂ x₀ : ℝ} (hB : 0 < B) (h1 : 0 < w₁) (h2 : 0 < w₂) (x0 : 0 ≤ x₀) (up : ∀ b, B ≤ b → 0 < rateSum rows b (rateAt P b w₁)) (down : ∀ b, B ≤ b → rateSum rows b (rateAt P b w₂) < 0)
    (large : ∀ J ∈ pieces rows, P < J.e → 1 + x₀ / (log J.e - log P) ≤ J.hazB P B w₁)
    (one : (∀ b, B ≤ b → ∀ w ∈ Icc w₁ w₂, (sumP (pieces rows) fun J => J.lateMost P B w₁ x₀) < exp (b * x₀) * ((sumP (pieces rows) fun J => J.byP H P b w) - sumP (pieces rows) fun J => J.byPErr H P b w)) ∨
      ∀ b, B ≤ b → ∀ w ∈ Icc w₁ w₂, exp (b * x₀) * ((sumP (pieces rows) fun J => J.byP H P b w) + sumP (pieces rows) fun J => J.byPErr H P b w) < -sumP (pieces rows) fun J => J.lateMost P B w₁ x₀) :
    ∀ b, B ≤ b → ¬LevelAt rows b := by
  refine level_large h hs hP hB h1 h2 up down H fun b hb w hw e => ?_
  have b0 := hB.trans_le hb
  have lst := late_list h hP hH hHe b0 (h1.trans_le hw.1)
  rw [e, zero_sub, abs_neg] at lst
  have most : exp (b * x₀) * |sumP (pieces rows) fun J => J.late H P b w| ≤ sumP (pieces rows) fun J => J.lateMost P B w₁ x₀ := by
    calc _ ≤ exp (b * x₀) * sumP (pieces rows) fun J => |J.late H P b w| := mul_le_mul_of_nonneg_left (sumP_abs _ _) (exp_pos _).le
      _ ≤ _ := by rw [← sumP_scaled]; exact sumP_le fun J hJ => late_piece_most (pieces_fine h J hJ) hH hP.pos hB hb h1 hw.1 x0 (large J hJ)
  have p := exp_pos (b * x₀)
  have a := abs_le.mp lst
  have c := abs_le.mp (le_refl |sumP (pieces rows) fun J => J.late H P b w|)
  rcases one with o | o
  · have := o b hb w hw
    have : exp (b * x₀) * ((sumP (pieces rows) fun J => J.byP H P b w) - sumP (pieces rows) fun J => J.byPErr H P b w) ≤ exp (b * x₀) * |sumP (pieces rows) fun J => J.late H P b w| :=
      mul_le_mul_of_nonneg_left (by linarith) p.le
    linarith
  · have := o b hb w hw
    have : exp (b * x₀) * -|sumP (pieces rows) fun J => J.late H P b w| ≤ exp (b * x₀) * ((sumP (pieces rows) fun J => J.byP H P b w) + sumP (pieces rows) fun J => J.byPErr H P b w) :=
      mul_le_mul_of_nonneg_left (by linarith) p.le
    linarith

end Large

/-! ## (b) -/

/-- `1 - e ^ (- b d)` of a piece; 1 for one from the start. -/
noncomputable def Piece.width (J : Piece) (b : ℝ) : ℝ := 1 - ageShare J.e b J.s

lemma width_between {J : Piece} (hJ : J.Fine) {b : ℝ} (hb : 0 < b) : 0 < J.width b ∧ J.width b ≤ 1 := by
  have e0 := hJ.1.trans_lt hJ.2
  unfold Piece.width
  have := ageShare_nonneg (b := b) e0 hJ.1
  have : ageShare J.e b J.s < 1 := rpow_lt_one (div_nonneg hJ.1 e0.le) ((div_lt_one e0).mpr hJ.2) hb
  constructor <;> linarith

lemma width_grows {J : Piece} (hJ : J.Fine) {B b : ℝ} (hB : 0 < B) (hb : B ≤ b) : J.width B ≤ J.width b := by
  have e0 := hJ.1.trans_lt hJ.2
  unfold Piece.width
  have b0 := hB.trans_le hb
  have : ageShare J.e b J.s ≤ ageShare J.e B J.s := by
    rcases hJ.1.eq_or_lt with e | s0
    · rw [← e, ageShare_zero b0, ageShare_zero hB]
    · exact rpow_le_rpow_of_exponent_ge (div_pos s0 e0) ((div_le_one e0).mpr hJ.2.le) hb
  linarith

lemma share_width {J : Piece} (hJ : J.Fine) {P b : ℝ} (P0 : 0 < P) : ageShare P b J.e - ageShare P b J.s = ageShare P b J.e * J.width b := by
  have e0 := hJ.1.trans_lt hJ.2
  unfold Piece.width ageShare
  have : (J.s / P) ^ b = (J.e / P) ^ b * (J.s / J.e) ^ b := by
    rw [← mul_rpow (div_nonneg e0.le P0.le) (div_nonneg hJ.1 e0.le)]; congr 1; field_simp
  rw [this]; ring

/-- `η(z) = z e ^ (- z) / (1 - e ^ (- z))`. -/
lemma eta_down {z : ℝ} (hz : 0 < z) : etaOf z = z * exp (-z) / (1 - exp (-z)) := by
  have g := expm1_pos hz
  have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  have g' : 0 < 1 - exp (-z) := by have := exp_lt_one_iff.mpr (neg_lt_zero.mpr hz); linarith
  unfold etaOf
  rw [div_eq_div_iff g.ne' g'.ne']
  linear_combination (-z) * e

/-- The most that `ε` can be: at `B` and `w₁`. -/
noncomputable def Piece.epsMost (J : Piece) (P e₁ B w₁ : ℝ) : ℝ := exp (B * (log J.e - log e₁) - w₁ * (J.width B * ageShare P B J.e - ageShare P B e₁))

/-- `η(z)` over that of a piece that ends at `e₁` falls with `b` and `w`. -/
lemma eps_most {J : Piece} (hJ : J.Fine) {P e₁ B b w₁ w s₁ : ℝ} (P0 : 0 < P) (he : P < e₁) (hB : 0 < B) (hb : B ≤ b) (hw₁ : 0 < w₁) (hw : w₁ ≤ w) (hs₁ : 0 ≤ s₁) (late : e₁ < J.e)
    (first : 1 ≤ w₁ * ageShare P B e₁) (wide : 1 ≤ J.width B * exp (B * (log J.e - log e₁))) :
    let z := rateAt P b w * J.E b
    let f := w * ageShare P b e₁ * exp (-(w * ageShare P b e₁) + w * ageShare P b s₁)
    0 ≤ z * exp (-z) / f ∧ z * exp (-z) / f ≤ J.epsMost P e₁ B w₁ := by
  intro z f
  have b0 := hB.trans_le hb
  have w0 := hw₁.trans_le hw
  have e1 := P0.trans he
  have e0 := e1.trans late
  have x0 : 0 < ageShare P b e₁ := by rw [ageShare_exp P0 e1]; exact exp_pos _
  have x1 : 0 < ageShare P B e₁ := by rw [ageShare_exp P0 e1]; exact exp_pos _
  have f0 : 0 < f := by positivity
  have z0 : 0 < z := mul_pos (rateAt_pos P0 b0 w0) (J.E_pos hJ b0)
  refine ⟨(div_pos (mul_pos z0 (exp_pos _)) f0).le, ?_⟩
  set G := log J.e - log e₁ with hG
  have G0 : 0 < G := sub_pos.mpr (log_lt_log e1 late)
  have a0 : 0 < log e₁ - log P := sub_pos.mpr (log_lt_log P0 he)
  have up : ∀ b, ageShare P b J.e = ageShare P b e₁ * exp (b * G) := fun b => by rw [ageShare_exp P0 e0, ageShare_exp P0 e1, ← exp_add]; congr 1; rw [hG]; ring
  have zz : z = w * (ageShare P b J.e * J.width b) := by rw [← share_width hJ P0]; exact haz_share P0 b0 hJ
  have θ0 := width_between hJ hB
  have θb := width_between hJ b0
  have grow := width_grows hJ hB hb
  set t := b - B with ht
  have t0 : 0 ≤ t := sub_nonneg.mpr hb
  have eb : exp (b * G) = exp (B * G) * exp (t * G) := by rw [← exp_add]; congr 1; rw [ht]; ring
  have xb : ageShare P b e₁ = ageShare P B e₁ * exp (t * (log e₁ - log P)) := by rw [ageShare_exp P0 e1, ageShare_exp P0 e1, ← exp_add]; congr 1; rw [ht]; ring
  have one := one_le_exp (mul_nonneg t0 G0.le)
  have two := one_le_exp (mul_nonneg t0 a0.le)
  have three := add_one_le_exp (t * G)
  -- the quotient
  have q : z * exp (-z) / f = exp (b * G) * J.width b * exp (-z + w * ageShare P b e₁) * exp (-(w * ageShare P b s₁)) := by
    rw [div_eq_iff f0.ne']
    have : exp (-z + w * ageShare P b e₁) * exp (-(w * ageShare P b s₁)) * exp (-(w * ageShare P b e₁) + w * ageShare P b s₁) = exp (-z) := by rw [← exp_add, ← exp_add]; congr 1; ring
    calc z * exp (-z) = w * ageShare P b e₁ * (exp (b * G) * J.width b) * exp (-z) := by nth_rw 1 [zz, up]; ring
      _ = _ := by rw [← this]; ring
  have s0 : exp (-(w * ageShare P b s₁)) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg w0.le (ageShare_nonneg P0 hs₁)))
  -- the exponent
  have big : 1 ≤ J.width B * exp (b * G) := by
    rw [eb, ← mul_assoc]; exact one_le_mul_of_one_le_of_one_le wide one
  have ex : b * G + (-z + w * ageShare P b e₁) ≤ B * G - w₁ * (J.width B * ageShare P B J.e - ageShare P B e₁) := by
    have h1 : w₁ * (ageShare P b e₁ * (J.width B * exp (b * G) - 1)) ≤ z - w * ageShare P b e₁ := by
      have : J.width B * exp (b * G) ≤ J.width b * exp (b * G) := mul_le_mul_of_nonneg_right grow (exp_pos _).le
      calc _ ≤ w * (ageShare P b e₁ * (J.width B * exp (b * G) - 1)) := mul_le_mul_of_nonneg_right hw (mul_nonneg x0.le (sub_nonneg.mpr big))
        _ ≤ w * (ageShare P b e₁ * (J.width b * exp (b * G) - 1)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith) x0.le) w0.le
        _ = _ := by rw [zz, up]; ring
    have h2 : w₁ * ageShare P B e₁ * (J.width B * exp (b * G) - 1) ≤ w₁ * (ageShare P b e₁ * (J.width B * exp (b * G) - 1)) := by
      rw [xb, mul_assoc]
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right ?_ (sub_nonneg.mpr big)) hw₁.le
      nlinarith
    have h3 : t * G ≤ w₁ * ageShare P B e₁ * (J.width B * exp (B * G) * (exp (t * G) - 1)) := by
      have k0 := mul_nonneg t0 G0.le
      have : t * G ≤ J.width B * exp (B * G) * (exp (t * G) - 1) := by nlinarith
      nlinarith
    have : b * G = B * G + t * G := by rw [ht]; ring
    rw [up B, this]
    rw [eb] at h1 h2
    nlinarith
  rw [q]
  calc _ ≤ exp (b * G) * J.width b * exp (-z + w * ageShare P b e₁) * 1 := mul_le_mul_of_nonneg_left s0 (mul_nonneg (mul_nonneg (exp_pos _).le θb.1.le) (exp_pos _).le)
    _ ≤ exp (b * G) * 1 * exp (-z + w * ageShare P b e₁) * 1 := by
        refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left θb.2 (exp_pos _).le) (exp_pos _).le) zero_le_one
    _ = exp (b * G + (-z + w * ageShare P b e₁)) := by rw [exp_add (b * G)]; ring
    _ ≤ _ := exp_le_exp.mpr ex

/-- The page's two sums, for a choice of the `ε`. -/
noncomputable def firstSum (rows : List Row) (H : Piece) (P e₁ s₁ b w : ℝ) : ℝ :=
  sumP (pieces rows) fun J => if J.e = e₁ then J.W * (J.width b / (1 - exp (-(rateAt P b w * J.E b)))) * exp (-(w * (ageShare P b s₁ - ageShare P b J.s))) * (J.m b - H.m b) else 0
noncomputable def laterSum (rows : List Row) (H : Piece) (P e₁ b w : ℝ) (ε : Piece → ℝ) : ℝ :=
  sumP (pieces rows) fun J => if e₁ < J.e then J.W * ε J * ((J.m b - H.m b) / (1 - exp (-(rateAt P b w * J.E b)))) else 0

section First

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {P : ℝ} (hP : OneAge rows P) {H : Piece} (hH : H.Fine) (hHe : H.e = P)
include h hP hHe

/-- **Theorem 6 (b), the sign.** All the pieces that end by `P` are of the stretch of `H`, and the others end at `e₁ > P` or later. With `w₁ e ^ (B (e₁ - P)) ≥ 1`, and `(1 - e ^ (- B d)) e ^ (B (e - e₁)) ≥ 1` for each piece that ends after `e₁`, the slope `F_τ` (at the best scale, `g`) is a positive number times the page's two sums. On the page `s₁` is the last start of the pieces that end at `e₁`; any will do. -/
theorem late_sign {B b w₁ w e₁ s₁ : ℝ} (hB : 0 < B) (hb : B ≤ b) (hw₁ : 0 < w₁) (hw : w₁ ≤ w) (he : P < e₁) (hs₁ : 0 ≤ s₁) (kinds : ∀ J ∈ pieces rows, (J.e = P ∧ J.s = H.s) ∨ e₁ ≤ J.e)
    (first : 1 ≤ w₁ * ageShare P B e₁) (wide : ∀ J ∈ pieces rows, e₁ < J.e → 1 ≤ J.width B * exp (B * (log J.e - log e₁))) :
    ∃ f, 0 < f ∧ ∃ ε : Piece → ℝ, (∀ J ∈ pieces rows, e₁ < J.e → 0 ≤ ε J ∧ ε J ≤ J.epsMost P e₁ B w₁) ∧ lineSum rows (-H.m b) b (rateAt P b w) = f * (firstSum rows H P e₁ s₁ b w + laterSum rows H P e₁ b w ε) := by
  have fine := pieces_fine h
  have P0 := hP.pos
  have b0 := hB.trans_le hb
  have w0 := hw₁.trans_le hw
  have e1 := P0.trans he
  have x0 : 0 < ageShare P b e₁ := by rw [ageShare_exp P0 e1]; exact exp_pos _
  have f0 : 0 < w * ageShare P b e₁ * exp (-(w * ageShare P b e₁) + w * ageShare P b s₁) := by positivity
  refine ⟨_, f0, fun J => rateAt P b w * J.E b * exp (-(rateAt P b w * J.E b)) / (w * ageShare P b e₁ * exp (-(w * ageShare P b e₁) + w * ageShare P b s₁)),
    fun J hJ late => eps_most (fine J hJ) P0 he hB hb hw₁ hw hs₁ late first (wide J hJ late), ?_⟩
  rw [line_pieces h, (no_exact hP).1, (no_exact hP).2, mul_zero, add_zero, add_zero]
  unfold firstSum laterSum
  rw [← sumP_add, ← sumP_scaled]
  refine sumP_congr fun J hJ => ?_
  have z0 : 0 < rateAt P b w * J.E b := mul_pos (rateAt_pos P0 b0 w0) (J.E_pos (fine J hJ) b0)
  rcases kinds J hJ with ⟨c, c'⟩ | c
  · have n1 : ¬J.e = e₁ := by rw [c]; exact he.ne
    have n2 : ¬e₁ < J.e := by rw [c]; exact not_lt.mpr he.le
    have : J.m b = H.m b := by unfold Piece.m; rw [c, c', hHe]
    rw [ite_eq_right n1, ite_eq_right n2, this]; ring
  · have g := late_gone hP J hJ (he.trans_le c)
    have psi : J.psi (rateAt P b w * J.E b) = rateAt P b w * J.E b * exp (-(rateAt P b w * J.E b)) / (1 - exp (-(rateAt P b w * J.E b))) := by
      unfold Piece.psi; rw [ite_eq_left g]; exact eta_down z0
    rw [psi]
    rcases c.eq_or_lt with c | c
    · rw [ite_eq_left c.symm, ite_eq_right (not_lt.mpr c.ge), add_zero]
      have z : rateAt P b w * J.E b = w * ageShare P b e₁ * J.width b := by rw [haz_share P0 b0 (fine J hJ), share_width (fine J hJ) P0, ← c]; ring
      have z' : rateAt P b w * J.E b = w * (ageShare P b e₁ - ageShare P b J.s) := by rw [haz_share P0 b0 (fine J hJ), ← c]
      have e : exp (-(rateAt P b w * J.E b)) = exp (-(w * ageShare P b e₁) + w * ageShare P b s₁) * exp (-(w * (ageShare P b s₁ - ageShare P b J.s))) := by rw [← exp_add]; congr 1; rw [z']; ring
      generalize hD : 1 - exp (-(rateAt P b w * J.E b)) = D
      rw [e, z]; ring
    · rw [ite_eq_right c.ne', ite_eq_left c, zero_add]
      have := f0.ne'
      field_simp; ring

include hs

/-- **Theorem 6 (b).** With the slope in the scale above 0 at `w₁` and below 0 at `w₂`, as in (a), no `b ≥ B` is a level point if the page's two sums are above 0 for all `b ≥ B`, `w₁ ≤ w ≤ w₂` and all `ε` in their ranges, or below 0. -/
theorem no_level_large_first {B w₁ w₂ e₁ s₁ : ℝ} (hB : 0 < B) (h1 : 0 < w₁) (h2 : 0 < w₂) (up : ∀ b, B ≤ b → 0 < rateSum rows b (rateAt P b w₁)) (down : ∀ b, B ≤ b → rateSum rows b (rateAt P b w₂) < 0)
    (he : P < e₁) (hs₁ : 0 ≤ s₁) (kinds : ∀ J ∈ pieces rows, (J.e = P ∧ J.s = H.s) ∨ e₁ ≤ J.e) (first : 1 ≤ w₁ * ageShare P B e₁) (wide : ∀ J ∈ pieces rows, e₁ < J.e → 1 ≤ J.width B * exp (B * (log J.e - log e₁)))
    (one : (∀ b, B ≤ b → ∀ w ∈ Icc w₁ w₂, ∀ ε : Piece → ℝ, (∀ J ∈ pieces rows, e₁ < J.e → 0 ≤ ε J ∧ ε J ≤ J.epsMost P e₁ B w₁) → 0 < firstSum rows H P e₁ s₁ b w + laterSum rows H P e₁ b w ε) ∨
      ∀ b, B ≤ b → ∀ w ∈ Icc w₁ w₂, ∀ ε : Piece → ℝ, (∀ J ∈ pieces rows, e₁ < J.e → 0 ≤ ε J ∧ ε J ≤ J.epsMost P e₁ B w₁) → firstSum rows H P e₁ s₁ b w + laterSum rows H P e₁ b w ε < 0) :
    ∀ b, B ≤ b → ¬LevelAt rows b := by
  refine level_large h hs hP hB h1 h2 up down H fun b hb w hw e => ?_
  obtain ⟨f, f0, ε, hε, k⟩ := late_sign h hP hHe hB hb h1 hw.1 he hs₁ kinds first wide
  rw [e] at k
  have := (mul_eq_zero.mp k.symm).resolve_left f0.ne'
  rcases one with o | o
  · exact (o b hb w hw ε hε).ne' this
  · exact (o b hb w hw ε hε).ne this

end First

end Surpyval

#print axioms Surpyval.late_list
#print axioms Surpyval.late_piece_most
#print axioms Surpyval.no_level_large
#print axioms Surpyval.late_sign
#print axioms Surpyval.no_level_large_first
