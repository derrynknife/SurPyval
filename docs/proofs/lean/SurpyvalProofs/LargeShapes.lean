import SurpyvalProofs.SmallShapes

/-!
# No peak at large shapes, for any rows

**Theorem 16** of `docs/proofs/counting_peaks.rst` for a Weibull (`no_flat_large`), and that its hypothesis holds from some shape on (`large_end_there`). The ages are `P`, `T` and those of the rows, and the page's `y = log x` is written out: the page's `e ^ (- B (P - p))` is `(p / P) ^ B` here, which is 0 for a `p` at the start.

`w = k P ^ b / b` is the hazard at the age `P`. Where it is not below `e ^ (- b g / 2)` the slope with the hazard at `P` held is below 0. Where it is, the slope in `log k` is above 0, or that with the hazard at `T` held is below 0.
-/

open Real Set Filter Topology

namespace Surpyval

/-- `P` is the greatest age `p` of the rows with `p > l`, no end is after `T`, and the ends after `P` at which a unit was found failed are `g` or more after it, on the log scale. -/
structure EndsAt (rows : List Row) (P T g : ℝ) : Prop where
  most : ∀ row ∈ rows, row.l < row.aliveAt → row.aliveAt ≤ P
  there : ∃ row ∈ rows, row.l < row.aliveAt ∧ row.aliveAt = P
  last : P ≤ T
  lastBy : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → q ≤ T
  lastWin : ∀ row ∈ rows, ∀ r : ℝ, row.r = r → r ≤ T
  gap : 0 < g
  far : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → P < q → g ≤ log q - log P

/-- `ρ` of the page for `q < r`, with `d = r - q`. -/
noncomputable def rhoOf (B e d : ℝ) : ℝ := if 1 / B ≤ d then -(e * (d - 1 / B)) else 1 / B - d

/-- `ρ` of the page for `q = r`, not exact. -/
noncomputable def tailOf (B p q : ℝ) : ℝ := if p = 0 then 0 else (log q - log p) / (exp (B * (log q - log p)) - 1)

open Classical in
/-- `w*` of the page. -/
noncomputable def levelMost (rows : List Row) (P B : ℝ) : ℝ :=
  goneWeight rows / sumRows rows fun row => if row.l < row.aliveAt ∧ row.aliveAt = P then row.n * (1 - (row.l / P) ^ B) else 0

open Classical in
/-- What the hazard that the unit lived through adds at most, with the hazard at the age `t` held and `w` at `P`. -/
noncomputable def Row.liveCost (B w P t : ℝ) (row : Row) : ℝ :=
  if row.l < row.aliveAt then w * (row.aliveAt / P) ^ B * (log t - log row.aliveAt + 1 / B) else 0

open Classical in
/-- `ρ` of the page, for a row in a window that ends at `r`; `e q` is the number in the place of `η₀`. -/
noncomputable def Row.winCost (B : ℝ) (e : ℝ → ℝ) (row : Row) : ℝ :=
  onEnd (fun r => if row.exact = 1 then 1 / B - (log r - log row.aliveAt)
    else onEnd (fun q => if q = r then tailOf B row.aliveAt q else rhoOf B (e q) (log r - log q)) row.goneBy) row.r

open Classical in
/-- What a row known to have failed adds at most in (a), by where `q` and `r` are about `P`. -/
noncomputable def Row.goneCost (B w P g : ℝ) (row : Row) : ℝ :=
  if row.r ≤ (P : WithTop ℝ) then row.winCost B fun q => etaOf (w * (q / P) ^ B)
  else if row.exact = 1 then -(log P - log row.aliveAt)
  else onEnd (fun q => if P < q then (log q - log P) * exp (-(exp (B * (log q - log P - g / 2)) * (1 - (row.aliveAt / q) ^ B)) / 2)
    else -(etaOf (w * (q / P) ^ B) * (log P - log q))) row.goneBy

open Classical in
/-- What a row adds at least to the slope in `log k`, where `w < ω`. -/
noncomputable def Row.rateLeast (ω P : ℝ) (row : Row) : ℝ :=
  (if row.r = ⊤ then (if row.exact = 1 then 1 else if row.goneBy ≤ (P : WithTop ℝ) then etaOf ω else 0) else 0) - if row.l < row.aliveAt then ω else 0

open Classical in
/-- **The hypothesis of Theorem 16** at the shape `B`: `B (r - P) > 1` for each end `r > P`, (a), and (b). -/
structure SteepEnough (rows : List Row) (P T g B : ℝ) : Prop where
  pos : 0 < B
  after : ∀ row ∈ rows, ∀ r : ℝ, row.r = r → P < r → 1 < B * (log r - log P)
  a : (sumRows rows fun row => row.n * (row.liveCost B (levelMost rows P B) P P + row.goneCost B (levelMost rows P B) P g)) < 0
  b : (∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → q ≤ P) ∨
    0 < (sumRows rows fun row => row.n * row.rateLeast (exp (-(B * g / 2))) P) ∨
    (sumRows rows fun row => row.n * (row.liveCost B (exp (-(B * g / 2))) P T + row.winCost B fun q => if q ≤ P then etaOf (exp (-(B * g / 2))) else 0)) < 0

/-! ## Parts of a row -/

/-- `η(z) ≤ e ^ (- z / 2)`. -/
lemma eta_below {z : ℝ} (hz : 0 < z) : etaOf z ≤ exp (-z / 2) := by
  unfold etaOf
  rw [div_le_iff₀ (expm1_pos hz)]
  have e : exp (-z / 2) * (exp z - 1) = 2 * sinh (z / 2) := by
    rw [sinh_eq, mul_sub, ← exp_add, mul_one, show -z / 2 + z = z / 2 by ring, show -z / 2 = -(z / 2) by ring]; ring
  rw [e]
  linarith [self_le_sinh_iff.mpr (by linarith : 0 ≤ z / 2)]

lemma level_at {P x k b : ℝ} (hP : 0 < P) (hx : 0 ≤ x) : k * x ^ b / b = k * P ^ b / b * (x / P) ^ b := by
  rw [div_rpow hx hP.le]
  have := (rpow_pos_of_pos hP b).ne'
  field_simp

lemma ratio_anti {P x b B : ℝ} (hP : 0 < P) (hx : 0 ≤ x) (hxP : x ≤ P) (hB : 0 < B) (hBb : B ≤ b) : (x / P) ^ b ≤ (x / P) ^ B :=
  rpow_le_rpow_of_exponent_ge' (div_nonneg hx hP.le) ((div_le_one hP).mpr hxP) hB.le hBb

lemma ratio_one {P x b : ℝ} (hP : 0 < P) (hx : 0 ≤ x) (hxP : x ≤ P) (hb : 0 < b) : (x / P) ^ b ≤ 1 :=
  rpow_le_one (div_nonneg hx hP.le) ((div_le_one hP).mpr hxP) hb.le

lemma aliveAt_le_r {row : Row} (h : row.Legal) : (row.aliveAt : WithTop ℝ) ≤ row.r := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, -, h⟩ := h
  cases seen with
  | failedAt x => exact h.2
  | running x => exact h.2.le
  | failedBy x => exact (WithTop.coe_le_coe.mpr h.1.le).trans h.2
  | failedBetween a b => exact (WithTop.coe_le_coe.mpr h.2.1.le).trans h.2.2

section Parts

variable {b B k : ℝ} (hb : 0 < b) (hB : 0 < B) (hBb : B ≤ b) (hk : 0 < k)

include hb hk in
/-- (iii) of the page: the hazard lived through, about an age `t` that is not before `p`. -/
lemma live_at {l p t : ℝ} (hl : 0 ≤ l) (hlp : l < p) (ht : log p ≤ t) : -(k * hazSize l p b * (-t + ageMean l p b)) ≤ k * p ^ b / b * (t - log p + 1 / b) := by
  have g := power_gap hl hlp hb
  have e : k * p ^ b / b * (t - log p + 1 / b) - -(k * hazSize l p b * (-t + ageMean l p b)) = k / b * (l ^ b * (t - log l + 1 / b)) := by
    unfold hazSize ageMean
    have := g.ne'
    field_simp; ring
  have : 0 ≤ k / b * (l ^ b * (t - log l + 1 / b)) := by
    rcases hl.eq_or_lt with rfl | l0
    · rw [zero_rpow hb.ne']; simp
    · have := log_le_log l0 hlp.le
      have h1 := one_div_pos.mpr hb
      exact mul_nonneg (div_pos hk hb).le (mul_nonneg (rpow_nonneg hl b) (by linarith))
  linarith

include hb hB hBb in
lemma mean_tail {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : ageMean p q b ≤ log q - 1 / b + tailOf B p q := by
  have hq := hp.trans_lt hpq
  unfold tailOf
  rcases hp.eq_or_lt with rfl | hp0
  · rw [ite_eq_left rfl, ageMean_start hq hb, add_zero]
  · rw [ite_eq_right hp0.ne']
    have g := power_gap hp hpq hb
    have hl : 0 < log q - log p := sub_pos.mpr (log_lt_log hp0 hpq)
    have pp := rpow_pos_of_pos hp0 b
    have e : q ^ b = p ^ b * exp (b * (log q - log p)) := by
      rw [rpow_def_of_pos hq, rpow_def_of_pos hp0, ← exp_add]; congr 1; ring
    have form : ageMean p q b = log q - 1 / b + p ^ b * (log q - log p) / (q ^ b - p ^ b) := by
      unfold ageMean
      have := g.ne'
      field_simp; ring
    have x1 : 0 < exp (B * (log q - log p)) - 1 := by linarith [add_one_lt_exp (mul_pos hB hl).ne', mul_pos hB hl]
    have x2 : exp (B * (log q - log p)) ≤ exp (b * (log q - log p)) := exp_le_exp.mpr (mul_le_mul_of_nonneg_right hBb hl.le)
    have : p ^ b * (log q - log p) / (q ^ b - p ^ b) = (log q - log p) / (exp (b * (log q - log p)) - 1) := by
      rw [e, div_eq_div_iff (by rw [← e]; exact g.ne') (by linarith)]; ring
    rw [form, this]
    gcongr

lemma tail_nonneg {p q : ℝ} (hB : 0 < B) (hp : 0 ≤ p) (hpq : p < q) : 0 ≤ tailOf B p q := by
  unfold tailOf
  split_ifs with h
  · exact le_rfl
  · have hl : 0 < log q - log p := sub_pos.mpr (log_lt_log (lt_of_le_of_ne hp (Ne.symm h)) hpq)
    exact div_nonneg hl.le (by linarith [add_one_lt_exp (mul_pos hB hl).ne', mul_pos hB hl])

lemma eta_window {l p q r : ℝ} (hb : 0 < b) (hk : 0 < k) (hl : 0 ≤ l) (hlp : l ≤ p) (hpq : p < q) (hqr : q ≤ r) :
    etaOf (k * hazSize l r b) ≤ etaOf (k * hazSize p q b) := by
  have hp := hl.trans hlp
  refine etaOf_anti (mul_pos hk (hazSize_pos hp hpq hb)) (mul_le_mul_of_nonneg_left ?_ hk.le)
  unfold hazSize
  exact div_le_div_of_nonneg_right (sub_le_sub (rpow_le_rpow (hp.trans hpq.le) hqr hb.le) (rpow_le_rpow hl hlp hb.le)) hb.le

include hb hB hBb hk in
/-- The third point of the proof, for a failure at a known age. -/
lemma win_exact {l p r t : ℝ} (hl : 0 ≤ l) (hlr : l < r) (ht : log r ≤ t) :
    (-t + log p) - etaOf (k * hazSize l r b) * (-t + ageMean l r b) ≤ 1 / B - (log r - log p) := by
  obtain ⟨m1, m2, -⟩ := ageMean_in hb hl hlr
  have z := mul_pos hk (hazSize_pos hl hlr hb)
  have h1 : etaOf (k * hazSize l r b) * (t - ageMean l r b) ≤ 1 * (t - ageMean l r b) := mul_le_mul_of_nonneg_right (etaLe z) (by linarith)
  have h2 := one_div_le_one_div_of_le hB hBb
  linarith

include hb hB hBb hk in
/-- The third point of the proof, for a unit found failed by `q`. -/
lemma win_range {l p q r t e : ℝ} (hl : 0 ≤ l) (hlp : l ≤ p) (hpq : p < q) (hqr : q ≤ r) (ht : log r ≤ t) (he : q < r → e ≤ etaOf (k * hazSize p q b)) :
    etaOf (k * hazSize p q b) * (-t + ageMean p q b) - etaOf (k * hazSize l r b) * (-t + ageMean l r b) ≤ if q = r then tailOf B p q else rhoOf B e (log r - log q) := by
  have hp := hl.trans hlp
  have hq := hp.trans_lt hpq
  have hlr := hlp.trans_lt (hpq.trans_le hqr)
  obtain ⟨m1, m2, -⟩ := ageMean_in hb hl hlr
  obtain ⟨m3, -, -⟩ := ageMean_in hb hp hpq
  have z := mul_pos hk (hazSize_pos hp hpq hb)
  have e0 := etaOf_pos z
  have e1 := etaLe z
  have ord := eta_window hb hk hl hlp hpq hqr
  have first : etaOf (k * hazSize p q b) * (-t + ageMean p q b) - etaOf (k * hazSize l r b) * (-t + ageMean l r b) ≤ etaOf (k * hazSize p q b) * (ageMean p q b - ageMean l r b) := by
    have := mul_le_mul_of_nonneg_right ord (show 0 ≤ t - ageMean l r b by linarith)
    linarith
  refine first.trans ?_
  have h2 := one_div_le_one_div_of_le hB hBb
  split_ifs with c
  · subst c
    have m := mean_tail hb hB hBb hp hpq
    have tn := tail_nonneg hB hp hpq
    calc _ ≤ etaOf (k * hazSize p q b) * tailOf B p q := mul_le_mul_of_nonneg_left (by linarith) e0.le
      _ ≤ 1 * tailOf B p q := mul_le_mul_of_nonneg_right e1 tn
      _ = _ := one_mul _
  · have he := he (lt_of_le_of_ne hqr c)
    have g : etaOf (k * hazSize p q b) * (ageMean p q b - ageMean l r b) ≤ etaOf (k * hazSize p q b) * (1 / B - (log r - log q)) := mul_le_mul_of_nonneg_left (by linarith) e0.le
    refine g.trans ?_
    unfold rhoOf
    split_ifs with c2
    · have := mul_le_mul_of_nonneg_right he (show 0 ≤ log r - log q - 1 / B by linarith)
      linarith
    · have := mul_le_mul_of_nonneg_right e1 (show 0 ≤ 1 / B - (log r - log q) by linarith)
      linarith

end Parts

/-! ## The row in the two cases -/

section OneRow

variable {b B k P : ℝ} (hb : 0 < b) (hB : 0 < B) (hBb : B ≤ b) (hk : 0 < k) (hP : 0 < P)
include hb hB hBb hk hP

/-- The hazard lived through, against `Row.liveCost`. -/
lemma live_row {row : Row} (h : row.Legal) {w t : ℝ} (hw : k * P ^ b / b ≤ w) (hm : row.l < row.aliveAt → row.aliveAt ≤ P) (hPt : P ≤ t) :
    -(k * hazSize row.l row.aliveAt b * (-log t + ageMean row.l row.aliveAt b)) ≤ row.liveCost B w P t := by
  obtain ⟨-, hl, hls, -⟩ := Row.parts h
  unfold Row.liveCost
  split_ifs with c
  · have p0 := hl.trans_lt c
    have hpP := hm c
    have lt := log_le_log p0 (hpP.trans hPt)
    refine (live_at hb hk hl c lt).trans ?_
    rw [level_at hP p0.le]
    have w0 : 0 ≤ k * P ^ b / b := by positivity
    have h1 := one_div_le_one_div_of_le hB hBb
    have h2 := one_div_pos.mpr hb
    have h3 := ratio_anti hP p0.le hpP hB hBb
    have h4 : 0 ≤ (row.aliveAt / P) ^ b := by positivity
    exact mul_le_mul (mul_le_mul hw h3 h4 (w0.trans hw)) (by linarith) (by linarith) (mul_nonneg (w0.trans hw) (h4.trans h3))
  · have : row.l = row.aliveAt := le_antisymm hls (not_lt.mp c)
    rw [this]; simp [hazSize]

omit hB hBb in
/-- The hazard over a stretch, from that at `P`. -/
lemma haz_level {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : k * hazSize p q b = k * P ^ b / b * (q / P) ^ b * (1 - (p / q) ^ b) := by
  have hq := hp.trans_lt hpq
  rw [← level_at hP hq.le, div_rpow hp hq.le]
  have := (rpow_pos_of_pos hq b).ne'
  unfold hazSize; field_simp

omit hP in
/-- A window that ends by `t`, against `Row.winCost`. -/
lemma win_row {row : Row} (h : row.Legal) {t : ℝ} (e : ℝ → ℝ) {r : ℝ} (hr : row.r = r) (hrt : r ≤ t)
    (he : ∀ q : ℝ, row.goneBy = q → q < r → e q ≤ etaOf (k * hazSize row.aliveAt q b)) :
    row.exact * (-log t + log row.aliveAt) + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (-log t + ageMean row.aliveAt q b)) row.goneBy -
      onEnd (fun r => etaOf (k * hazSize row.l r b) * (-log t + ageMean row.l r b)) row.r ≤ row.winCost B e := by
  obtain ⟨-, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  rw [hr] at hlr hkind
  have hlr := WithTop.coe_lt_coe.mp hlr
  have lt := log_le_log (hl.trans_lt hlr) hrt
  unfold Row.winCost
  rw [hr, gEnd_coe, gEnd_coe]
  rcases hkind with ⟨h1, h2, -⟩ | ⟨h1, h2⟩
  · rw [h1, h2, gEnd_top, ite_eq_left rfl, one_mul, add_zero]
    exact win_exact hb hB hBb hk hl hlr lt
  · rw [h1, ite_eq_right zero_ne_one, zero_mul, zero_add]
    generalize row.goneBy = q at *
    induction q with
    | top => exact absurd h2 (not_le.mpr (WithTop.coe_lt_top r))
    | coe q =>
      rw [gEnd_coe, gEnd_coe]
      exact win_range hb hB hBb hk hl hls (WithTop.coe_lt_coe.mp hstop) (WithTop.coe_le_coe.mp h2) lt (he q rfl)

/-- **The case `w ≥ e ^ (- b g / 2)`**, or no unit found failed after `P`: with the hazard at `P` held. -/
lemma row_first {row : Row} (h : row.Legal) {w g : ℝ} (hw : k * P ^ b / b ≤ w) (hm : row.l < row.aliveAt → row.aliveAt ≤ P)
    (ha : ∀ r : ℝ, row.r = r → P < r → 1 < B * (log r - log P)) (g0 : 0 < g) (hg : ∀ q : ℝ, row.goneBy = q → P < q → g ≤ log q - log P ∧ exp (-(b * g / 2)) ≤ k * P ^ b / b) :
    row.alongLine (-log P) b k ≤ row.n * (row.liveCost B w P P + row.goneCost B w P g) := by
  have live := live_row hb hB hBb hk hP h hw hm le_rfl
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have w0 : 0 < k * P ^ b / b := by positivity
  -- a window that ends after `P` takes away
  have win : ¬row.r ≤ (P : WithTop ℝ) → 0 ≤ onEnd (fun r => etaOf (k * hazSize row.l r b) * (-log P + ageMean row.l r b)) row.r := fun c => by
    generalize row.r = r at *
    induction r with
    | top => rw [gEnd_top]
    | coe r =>
      rw [gEnd_coe]
      have hr := WithTop.coe_lt_coe.mp hlr
      have hPr := WithTop.coe_lt_coe.mp (not_le.mp c)
      have h1 := ha r rfl hPr
      have h2 := (ageMean_in hb hl hr).2.1
      have h3 : 1 / b ≤ log r - log P := by
        rw [div_le_iff₀ hb]
        have := mul_le_mul_of_nonneg_right hBb (sub_nonneg.mpr (log_le_log hP hPr.le))
        linarith
      exact mul_nonneg (etaOf_pos (mul_pos hk (hazSize_pos hl hr hb))).le (by linarith)
  -- a stretch that ends by `P` has at most the hazard that `w` gives
  have small : ∀ {q : ℝ}, row.aliveAt < q → q ≤ P → etaOf (w * (q / P) ^ B) ≤ etaOf (k * hazSize row.aliveAt q b) := fun {q} hq hqP => by
    have hp := hl.trans hls
    have q0 := hp.trans_lt hq
    refine etaOf_anti (mul_pos hk (hazSize_pos hp hq hb)) ?_
    rw [haz_level hb hk hP hp hq]
    have h1 := ratio_anti hP q0.le hqP hB hBb
    have h2 : 0 ≤ (row.aliveAt / q) ^ b := by positivity
    have h3 : 0 ≤ (q / P) ^ b := by positivity
    calc _ ≤ k * P ^ b / b * (q / P) ^ b * 1 := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ = k * P ^ b / b * (q / P) ^ b := mul_one _
      _ ≤ _ := mul_le_mul hw h1 h3 (w0.le.trans hw)
  have rest : row.exact * (-log P + log row.aliveAt) + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (-log P + ageMean row.aliveAt q b)) row.goneBy -
      onEnd (fun r => etaOf (k * hazSize row.l r b) * (-log P + ageMean row.l r b)) row.r ≤ row.goneCost B w P g := by
    unfold Row.goneCost
    split_ifs with c1 c2
    · obtain ⟨r, hr⟩ := WithTop.ne_top_iff_exists.mp (ne_of_lt (c1.trans_lt (WithTop.coe_lt_top P)))
      have hrP : r ≤ P := WithTop.coe_le_coe.mp (hr ▸ c1)
      exact win_row hb hB hBb hk h _ hr.symm hrP fun q hq hqr => small (WithTop.coe_lt_coe.mp (hq ▸ hstop)) (hqr.le.trans hrP)
    · have w1 := win c1
      rcases hkind with ⟨-, h2, -⟩ | ⟨h1, -⟩
      · rw [c2, h2, gEnd_top]; linarith
      · rw [h1] at c2; exact absurd c2 zero_ne_one
    · have w1 := win c1
      rcases hkind with ⟨h1, -⟩ | ⟨h1, -⟩
      · exact absurd h1 c2
      · rw [h1, zero_mul, zero_add]
        generalize row.goneBy = q at *
        induction q with
        | top => rw [gEnd_top, gEnd_top]; linarith
        | coe q =>
          rw [gEnd_coe, gEnd_coe]
          have hp := hl.trans hls
          have hq := WithTop.coe_lt_coe.mp hstop
          have q0 := hp.trans_lt hq
          have z := mul_pos hk (hazSize_pos hp hq hb)
          have m := (ageMean_in hb hp hq).1
          have e0 := etaOf_pos z
          split_ifs with c3
          · obtain ⟨g1, g2⟩ := hg q rfl c3
            have hd : 0 < log q - log P := by linarith
            have zl : exp (B * (log q - log P - g / 2)) * (1 - (row.aliveAt / q) ^ B) ≤ k * hazSize row.aliveAt q b := by
              rw [haz_level hb hk hP hp hq]
              have e1 : (q / P) ^ b = exp (b * (log q - log P)) := by
                rw [rpow_def_of_pos (div_pos q0 hP), log_div q0.ne' hP.ne', mul_comm]
              have h1 : exp (B * (log q - log P - g / 2)) ≤ k * P ^ b / b * (q / P) ^ b := by
                calc exp (B * (log q - log P - g / 2)) ≤ exp (b * (log q - log P - g / 2)) := exp_le_exp.mpr (mul_le_mul_of_nonneg_right hBb (by linarith))
                  _ = exp (-(b * g / 2)) * (q / P) ^ b := by rw [e1, ← exp_add]; congr 1; ring
                  _ ≤ _ := mul_le_mul_of_nonneg_right g2 (by positivity)
              have h2 := ratio_anti q0 hp hq.le hB hBb
              have h3 := ratio_one q0 hp hq.le hB
              exact mul_le_mul h1 (by linarith) (by linarith) (by positivity)
            have h1 : etaOf (k * hazSize row.aliveAt q b) * (-log P + ageMean row.aliveAt q b) ≤ etaOf (k * hazSize row.aliveAt q b) * (log q - log P) := mul_le_mul_of_nonneg_left (by linarith) e0.le
            have h2 := eta_below z
            have h3 : exp (-(k * hazSize row.aliveAt q b) / 2) ≤ exp (-(exp (B * (log q - log P - g / 2)) * (1 - (row.aliveAt / q) ^ B)) / 2) := exp_le_exp.mpr (by linarith)
            have h4 := mul_le_mul_of_nonneg_right (h2.trans h3) hd.le
            linarith
          · have hqP := not_lt.mp c3
            have hd : 0 ≤ log P - log q := sub_nonneg.mpr (log_le_log q0 hqP)
            have h1 : etaOf (k * hazSize row.aliveAt q b) * (-log P + ageMean row.aliveAt q b) ≤ etaOf (k * hazSize row.aliveAt q b) * -(log P - log q) := mul_le_mul_of_nonneg_left (by linarith) e0.le
            have h2 := mul_le_mul_of_nonneg_right (small hq hqP) hd
            linarith
  unfold Row.alongLine
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  linarith

omit hB hBb in
/-- The case `w < ω`: the slope in `log k`. -/
lemma row_rate {row : Row} (h : row.Legal) {ω : ℝ} (hw : k * P ^ b / b ≤ ω) (hm : row.l < row.aliveAt → row.aliveAt ≤ P) :
    row.n * row.rateLeast ω P ≤ row.inRate b k := by
  classical
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have w0 : 0 < k * P ^ b / b := by positivity
  have hp := hl.trans hls
  have live : k * hazSize row.l row.aliveAt b ≤ if row.l < row.aliveAt then ω else 0 := by
    split_ifs with c
    · rw [haz_level hb hk hP hl c]
      have h1 := ratio_one hP hp (hm c) hb
      have h2 : 0 ≤ (row.l / row.aliveAt) ^ b := by positivity
      have h3 : 0 ≤ (row.aliveAt / P) ^ b := by positivity
      calc _ ≤ k * P ^ b / b * (row.aliveAt / P) ^ b * 1 := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
        _ ≤ k * P ^ b / b * 1 * 1 := by gcongr
        _ ≤ _ := by linarith
    · rw [le_antisymm hls (not_lt.mp c)]; simp [hazSize]
  have gain := (row_gain h hb hk).1
  unfold Row.inRate Row.rateLeast
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have rest : (if row.r = ⊤ then (if row.exact = 1 then 1 else if row.goneBy ≤ (P : WithTop ℝ) then etaOf ω else 0) else 0) ≤
      row.exact + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b)) row.goneBy - onEnd (fun r => etaOf (k * hazSize row.l r b)) row.r := by
    split_ifs with c1 c2 c3
    · rcases hkind with ⟨-, h2, -⟩ | ⟨h1, -⟩
      · rw [c1, c2, h2, gEnd_top, gEnd_top]; linarith
      · rw [h1] at c2; exact absurd c2 zero_ne_one
    · rcases hkind with ⟨h1, -⟩ | ⟨h1, -⟩
      · exact absurd h1 c2
      · rw [c1, h1, gEnd_top, zero_add, sub_zero]
        generalize row.goneBy = q at *
        induction q with
        | top => exact absurd c3 (not_le.mpr (WithTop.coe_lt_top P))
        | coe q =>
          rw [gEnd_coe]
          have hq := WithTop.coe_lt_coe.mp hstop
          have q0 := hp.trans_lt hq
          refine etaOf_anti (mul_pos hk (hazSize_pos hp hq hb)) ?_
          rw [haz_level hb hk hP hp hq]
          have h1 := ratio_one hP q0.le (WithTop.coe_le_coe.mp c3) hb
          have h2 : 0 ≤ (row.aliveAt / q) ^ b := by positivity
          have h3 : 0 ≤ (q / P) ^ b := by positivity
          calc _ ≤ k * P ^ b / b * (q / P) ^ b * 1 := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
            _ ≤ k * P ^ b / b * 1 * 1 := by gcongr
            _ ≤ _ := by linarith
    · exact gain
    · exact gain
  linarith

/-- The case `w < ω`: with the hazard at `T` held. -/
lemma row_second {row : Row} (h : row.Legal) {ω T : ℝ} (hw : k * P ^ b / b ≤ ω) (hm : row.l < row.aliveAt → row.aliveAt ≤ P) (hPT : P ≤ T)
    (hq : ∀ q : ℝ, row.goneBy = q → q ≤ T) (hr : ∀ r : ℝ, row.r = r → r ≤ T) :
    row.alongLine (-log T) b k ≤ row.n * (row.liveCost B ω P T + row.winCost B fun q => if q ≤ P then etaOf ω else 0) := by
  have live := live_row hb hB hBb hk hP h hw hm hPT
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have w0 : 0 < k * P ^ b / b := by positivity
  have hp := hl.trans hls
  have rest : row.exact * (-log T + log row.aliveAt) + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (-log T + ageMean row.aliveAt q b)) row.goneBy -
      onEnd (fun r => etaOf (k * hazSize row.l r b) * (-log T + ageMean row.l r b)) row.r ≤ row.winCost B fun q => if q ≤ P then etaOf ω else 0 := by
    by_cases c : row.r = ⊤
    · unfold Row.winCost
      rw [c, gEnd_top, gEnd_top, sub_zero]
      rcases hkind with ⟨h1, h2, h3⟩ | ⟨h1, -⟩
      · rw [h1, h2, gEnd_top]
        have := log_le_log (hl.trans_lt h3) ((hm h3).trans hPT)
        linarith
      · rw [h1, zero_mul, zero_add]
        generalize row.goneBy = q at *
        induction q with
        | top => rw [gEnd_top]
        | coe q =>
          rw [gEnd_coe]
          have pq := WithTop.coe_lt_coe.mp hstop
          have := log_le_log (hp.trans_lt pq) (hq q rfl)
          exact mul_nonpos_of_nonneg_of_nonpos (etaOf_pos (mul_pos hk (hazSize_pos hp pq hb))).le (by linarith [(ageMean_in hb hp pq).1])
    · obtain ⟨r, er⟩ := WithTop.ne_top_iff_exists.mp c
      refine win_row hb hB hBb hk h _ er.symm (hr r er.symm) fun q eq hqr => ?_
      have pq : row.aliveAt < q := WithTop.coe_lt_coe.mp (eq ▸ hstop)
      have q0 := hp.trans_lt pq
      have z := mul_pos hk (hazSize_pos hp pq hb)
      show (if q ≤ P then etaOf ω else 0) ≤ _
      split_ifs with c2
      · refine etaOf_anti z ?_
        rw [haz_level hb hk hP hp pq]
        have h1 := ratio_one hP q0.le c2 hb
        have h2 : 0 ≤ (row.aliveAt / q) ^ b := by positivity
        have h3 : 0 ≤ (q / P) ^ b := by positivity
        calc _ ≤ k * P ^ b / b * (q / P) ^ b * 1 := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
          _ ≤ k * P ^ b / b * 1 * 1 := by gcongr
          _ ≤ _ := by linarith
      · exact (etaOf_pos z).le
  unfold Row.alongLine
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  linarith

end OneRow

/-! ## The theorem -/

/-- **Theorem 16.** Where the hypothesis holds at `B`, both slopes are 0 at no shape from `B` on, at any rate. -/
theorem no_flat_large {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {P T g B : ℝ} (hE : EndsAt rows P T g) (hS : SteepEnough rows P T g B) {b k : ℝ} (hBb : B ≤ b) (hk : 0 < k) :
    ¬FlatAt rows b k := by
  classical
  rintro ⟨h0, h1⟩
  have hB := hS.pos
  have hb := hB.trans_le hBb
  have hP : 0 < P := by
    obtain ⟨row, hr, c, e⟩ := hE.there
    rw [← e]; exact (h row hr).2.1.trans_lt c
  have w0 : 0 < k * P ^ b / b := by positivity
  -- the hazard at `P`
  have shareP : ∀ row ∈ rows, row.l < row.aliveAt ∧ row.aliveAt = P → 0 < 1 - (row.l / P) ^ B := fun row hr c => by
    have : (row.l / P) ^ B < 1 := rpow_lt_one (div_nonneg (h row hr).2.1 hP.le) ((div_lt_one hP).mpr (c.2 ▸ c.1)) hB
    linarith
  have den : 0 < sumRows rows fun row => if row.l < row.aliveAt ∧ row.aliveAt = P then row.n * (1 - (row.l / P) ^ B) else 0 := by
    obtain ⟨row, hr, c⟩ := hE.there
    refine sumRows_pos (fun row hr => ?_) ⟨row, hr, by rw [ite_eq_left c]; exact mul_pos (h row hr).1 (shareP row hr c)⟩
    split_ifs with c
    · exact (mul_pos (h row hr).1 (shareP row hr c)).le
    · exact le_rfl
  have hw : k * P ^ b / b ≤ levelMost rows P B := by
    unfold levelMost
    rw [le_div_iff₀ den]
    refine le_trans ?_ (lived_most h hb hk h0)
    have e : k * P ^ b / b * (sumRows rows fun row => if row.l < row.aliveAt ∧ row.aliveAt = P then row.n * (1 - (row.l / P) ^ B) else 0) =
        sumRows rows fun row => k * P ^ b / b * (if row.l < row.aliveAt ∧ row.aliveAt = P then row.n * (1 - (row.l / P) ^ B) else 0) := by
      unfold sumRows; rw [List.sum_map_mul_left]
    rw [e]
    refine sumRows_le fun row hr => ?_
    have hn : 0 < row.n := (h row hr).1
    split_ifs with c
    · rw [haz_level hb hk hP (h row hr).2.1 c.1, c.2, div_self hP.ne', one_rpow, mul_one]
      have := ratio_anti hP (h row hr).2.1 (c.2 ▸ c.1.le) hB hBb
      calc _ = row.n * (k * P ^ b / b * (1 - (row.l / P) ^ B)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith) w0.le) hn.le
    · rw [mul_zero]; exact mul_nonneg hn.le (lived_nonneg (h row hr) hb hk)
  by_cases c : (∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → q ≤ P) ∨ exp (-(b * g / 2)) ≤ k * P ^ b / b
  · have s := sumRows_le fun row hr => row_first hb hB hBb hk hP (h row hr) hw (hE.most row hr) (hS.after row hr) hE.gap fun q hq hPq =>
      ⟨hE.far row hr q hq hPq, c.resolve_left fun hc => absurd (hc row hr q hq) (not_le.mpr hPq)⟩
    rw [h1] at s
    linarith [hS.a]
  · push Not at c
    obtain ⟨c1, c2⟩ := c
    have hω : k * P ^ b / b ≤ exp (-(B * g / 2)) := c2.le.trans (exp_le_exp.mpr (by nlinarith [hE.gap]))
    rcases hS.b with hb1 | hb2 | hb3
    · obtain ⟨row, hr, q, hq, hPq⟩ := c1
      exact absurd (hb1 row hr q hq) (not_le.mpr hPq)
    · have s := sumRows_le fun row hr => row_rate hb hk hP (h row hr) hω (hE.most row hr)
      rw [h0] at s; linarith
    · have s := sumRows_le fun row hr => row_second hb hB hBb hk hP (h row hr) hω (hE.most row hr) hE.last (hE.lastBy row hr) (hE.lastWin row hr)
      rw [h1] at s; linarith

/-- So every peak has a shape below `B`. -/
theorem no_peak_large {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {P T g B : ℝ} (hE : EndsAt rows P T g) (hS : SteepEnough rows P T g B) {alpha beta : ℝ} (hp : IsPeak rows alpha beta) : beta < B := by
  by_contra hcon
  exact no_flat_large h hE hS (not_lt.mp hcon) (mul_pos hp.2.1 (rpow_pos_of_pos hp.1 _)) (peak_flatAt h hp)

/-! ## There is such a shape -/

/-- A row that the age `P` does not explain: known to have failed by an age before `P`, and before the end of its window. -/
def Row.Away (P : ℝ) (row : Row) : Prop :=
  (row.exact = 1 ∧ row.aliveAt < P ∧ (row.aliveAt : WithTop ℝ) < row.r) ∨ (row.exact = 0 ∧ ∃ q : ℝ, row.goneBy = q ∧ q < P ∧ (q : WithTop ℝ) < row.r)

lemma ratio_lim {P x : ℝ} (hx : 0 ≤ x) (hxP : x < P) : Tendsto (fun B : ℝ => (x / P) ^ B) atTop (𝓝 0) := by
  have hP := hx.trans_lt hxP
  exact tendsto_rpow_atTop_of_base_lt_one _ (by linarith [div_nonneg hx hP.le]) ((div_lt_one hP).mpr hxP)

lemma one_lim : Tendsto (fun B : ℝ => 1 / B) atTop (𝓝 0) := by
  simpa only [one_div] using tendsto_inv_atTop_zero (𝕜 := ℝ)

lemma exp_lim {c : ℝ} (hc : 0 < c) : Tendsto (fun B : ℝ => exp (-(B * c))) atTop (𝓝 0) :=
  tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hc)

lemma eta_lim {z : ℝ → ℝ} (h : Tendsto z atTop (𝓝 0)) (h0 : ∀ᶠ B in atTop, 0 < z B) : Tendsto (fun B => etaOf (z B)) atTop (𝓝 1) := by
  have l : Tendsto (fun B => 1 - z B / 2) atTop (𝓝 1) := by simpa using (h.div_const 2).const_sub 1
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' l tendsto_const_nhds (h0.mono fun B hB => eta_half hB) (h0.mono fun B hB => etaLe hB)

lemma tail_lim {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : Tendsto (fun B => tailOf B p q) atTop (𝓝 0) := by
  unfold tailOf
  split_ifs with h
  · exact tendsto_const_nhds
  · have hl : 0 < log q - log p := sub_pos.mpr (log_lt_log (lt_of_le_of_ne hp (Ne.symm h)) hpq)
    exact tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ (-1) (tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const hl)))

lemma rho_lim {e : ℝ → ℝ} {ε d : ℝ} (he : Tendsto e atTop (𝓝 ε)) (hd : 0 < d) : Tendsto (fun B => rhoOf B (e B) d) atTop (𝓝 (-(ε * d))) := by
  have l : Tendsto (fun B => -(e B * (d - 1 / B))) atTop (𝓝 (-(ε * (d - 0)))) := (he.mul (one_lim.const_sub d)).neg
  rw [sub_zero] at l
  refine l.congr' ((one_lim.eventually (gt_mem_nhds hd)).mono fun B hB => ?_)
  show _ = rhoOf B (e B) d
  unfold rhoOf; rw [ite_eq_left (le_of_lt hB)]

lemma live_lim {row : Row} (h : row.Legal) {P t W : ℝ} {w : ℝ → ℝ} (hw : Tendsto w atTop (𝓝 W)) (hm : row.l < row.aliveAt → row.aliveAt ≤ P) (hW : W = 0 ∨ t = P) :
    Tendsto (fun B => row.liveCost B (w B) P t) atTop (𝓝 0) := by
  unfold Row.liveCost
  split_ifs with c
  · have p0 := h.2.1.trans_lt c
    have hP := p0.trans_le (hm c)
    have l3 : Tendsto (fun B : ℝ => log t - log row.aliveAt + 1 / B) atTop (𝓝 (log t - log row.aliveAt + 0)) := one_lim.const_add _
    rcases (hm c).eq_or_lt with e | lt
    · have l2 : Tendsto (fun B : ℝ => (row.aliveAt / P) ^ B) atTop (𝓝 1) := by
        rw [e, div_self hP.ne']; simp only [one_rpow]; exact tendsto_const_nhds
      have l := (hw.mul l2).mul l3
      have z : W * 1 * (log t - log row.aliveAt + 0) = 0 := by
        rcases hW with hW | hW
        · rw [hW]; ring
        · rw [hW, e]; ring
      rwa [z] at l
    · have l := (hw.mul (ratio_lim p0.le lt)).mul l3
      rwa [mul_zero, zero_mul] at l
  · exact tendsto_const_nhds

lemma win_lim {row : Row} (h : row.Legal) {P : ℝ} {e : ℝ → ℝ → ℝ} (he : ∀ q : ℝ, row.goneBy = q → (q : WithTop ℝ) < row.r → ∃ ε, 0 ≤ ε ∧ (q < P → 0 < ε) ∧ Tendsto (fun B => e B q) atTop (𝓝 ε)) :
    ∃ c, c ≤ 0 ∧ (row.r ≠ ⊤ → row.Away P → c < 0) ∧ Tendsto (fun B => row.winCost B (e B)) atTop (𝓝 c) := by
  have hpr := aliveAt_le_r h
  obtain ⟨-, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have hp := hl.trans hls
  unfold Row.winCost Row.Away
  generalize row.r = r at *
  induction r with
  | top => exact ⟨0, le_rfl, fun hc => absurd rfl hc, by simp only [gEnd_top]; exact tendsto_const_nhds⟩
  | coe r =>
    simp only [gEnd_coe]
    rcases hkind with ⟨h1, -, h3⟩ | ⟨h1, h2⟩
    · simp only [h1, ite_true]
      have p0 := hl.trans_lt h3
      have pr : row.aliveAt ≤ r := WithTop.coe_le_coe.mp hpr
      refine ⟨0 - (log r - log row.aliveAt), by linarith [log_le_log p0 pr], fun _ ha => ?_, one_lim.sub_const _⟩
      rcases ha with ⟨-, -, ha⟩ | ⟨ha, -⟩
      · linarith [log_lt_log p0 (WithTop.coe_lt_coe.mp ha)]
      · exact absurd ha one_ne_zero
    · simp only [h1, zero_ne_one, ite_false]
      generalize row.goneBy = q at *
      induction q with
      | top => exact absurd h2 (not_le.mpr (WithTop.coe_lt_top r))
      | coe q =>
        simp only [gEnd_coe]
        have pq := WithTop.coe_lt_coe.mp hstop
        by_cases c : q = r
        · subst c
          simp only [ite_true]
          refine ⟨0, le_rfl, fun _ ha => ?_, tail_lim hp pq⟩
          rcases ha with ⟨ha, -⟩ | ⟨-, q', e1, -, e2⟩
          · exact absurd ha (by simp)
          · rw [← e1] at e2; exact absurd e2 (lt_irrefl _)
        · have qr := lt_of_le_of_ne (WithTop.coe_le_coe.mp h2) c
          have d := sub_pos.mpr (log_lt_log (hp.trans_lt pq) qr)
          obtain ⟨ε, e0, e1, e2⟩ := he q rfl (WithTop.coe_lt_coe.mpr qr)
          simp only [c, ite_false]
          refine ⟨-(ε * (log r - log q)), by nlinarith, fun _ ha => ?_, rho_lim e2 d⟩
          rcases ha with ⟨ha, -⟩ | ⟨-, q', e3, e4, -⟩
          · exact absurd ha (by simp)
          · have := WithTop.coe_inj.mp e3
            subst this
            have := mul_pos (e1 e4) d
            linarith

/-- The numbers of (a), as `B` grows. -/
lemma gone_lim {row : Row} (h : row.Legal) {P g W : ℝ} (hP : 0 < P) (hg0 : 0 < g) (hg : ∀ q : ℝ, row.goneBy = q → P < q → g ≤ log q - log P) {w : ℝ → ℝ} (hw : Tendsto w atTop (𝓝 W)) (hW : 0 < W)
    (hm : row.l < row.aliveAt → row.aliveAt ≤ P) : ∃ c, c ≤ 0 ∧ (row.Away P → c < 0) ∧ Tendsto (fun B => row.goneCost B (w B) P g) atTop (𝓝 c) := by
  have w0 : ∀ᶠ B in atTop, 0 < w B := hw.eventually (lt_mem_nhds hW)
  obtain ⟨-, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have hp := hl.trans hls
  have eta1 : ∀ q : ℝ, row.goneBy = q → q < P → Tendsto (fun B => etaOf (w B * (q / P) ^ B)) atTop (𝓝 1) := fun q eq hqP => by
    have q0 : 0 < q := hp.trans_lt (WithTop.coe_lt_coe.mp (eq ▸ hstop))
    refine eta_lim ?_ (w0.mono fun B hB => mul_pos hB (rpow_pos_of_pos (div_pos q0 hP) _))
    simpa using hw.mul (ratio_lim q0.le hqP)
  by_cases c1 : row.r ≤ (P : WithTop ℝ)
  · obtain ⟨c, h1, h2, h3⟩ := win_lim h (P := P) (e := fun B q => etaOf (w B * (q / P) ^ B)) fun q eq hq =>
      ⟨1, zero_le_one, fun _ => one_pos, eta1 q eq (WithTop.coe_lt_coe.mp (hq.trans_le c1))⟩
    refine ⟨c, h1, h2 (ne_of_lt (c1.trans_lt (WithTop.coe_lt_top P))), ?_⟩
    unfold Row.goneCost; simp only [c1, ite_true]; exact h3
  · unfold Row.goneCost Row.Away
    simp only [c1, ite_false]
    rcases hkind with ⟨h1, -, h3⟩ | ⟨h1, -⟩
    · simp only [h1, ite_true]
      have p0 := hl.trans_lt h3
      refine ⟨-(log P - log row.aliveAt), by linarith [log_le_log p0 (hm h3)], fun ha => ?_, tendsto_const_nhds⟩
      rcases ha with ⟨-, ha, -⟩ | ⟨ha, -⟩
      · linarith [log_lt_log p0 ha]
      · exact absurd ha one_ne_zero
    · simp only [h1, zero_ne_one, ite_false]
      generalize row.goneBy = q at *
      induction q with
      | top =>
        refine ⟨0, le_rfl, fun ha => ?_, by simp only [gEnd_top]; exact tendsto_const_nhds⟩
        rcases ha with ⟨ha, -⟩ | ⟨-, q, e, -⟩
        · exact absurd ha (by simp)
        · exact absurd e.symm WithTop.coe_ne_top
      | coe q =>
        simp only [gEnd_coe]
        have pq := WithTop.coe_lt_coe.mp hstop
        have q0 := hp.trans_lt pq
        by_cases c3 : P < q
        · simp only [c3, ite_true]
          refine ⟨0, le_rfl, fun ha => ?_, ?_⟩
          · rcases ha with ⟨ha, -⟩ | ⟨-, q', e, e2, -⟩
            · exact absurd ha (by simp)
            · rw [← WithTop.coe_inj.mp e] at e2; exact absurd e2 (not_lt.mpr c3.le)
          · have d : 0 < log q - log P - g / 2 := by linarith [hg q rfl c3]
            have l1 : Tendsto (fun B : ℝ => exp (B * (log q - log P - g / 2))) atTop atTop := tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const d)
            have l2 : Tendsto (fun B : ℝ => 1 - (row.aliveAt / q) ^ B) atTop (𝓝 (1 - 0)) := (ratio_lim hp pq).const_sub 1
            have l3 := (tendsto_neg_atTop_atBot.comp (l1.atTop_mul_pos (by norm_num) l2)).atBot_div_const (show (0:ℝ) < 2 by norm_num)
            have l4 := (tendsto_exp_atBot.comp l3).const_mul (log q - log P)
            rw [mul_zero] at l4
            exact l4
        · simp only [c3, ite_false]
          rcases (not_lt.mp c3).eq_or_lt with e | lt
          · refine ⟨0, le_rfl, fun ha => ?_, by rw [e]; simp only [sub_self, mul_zero, neg_zero]; exact tendsto_const_nhds⟩
            rcases ha with ⟨ha, -⟩ | ⟨-, q', e1, e2, -⟩
            · exact absurd ha (by simp)
            · rw [← WithTop.coe_inj.mp e1] at e2; exact absurd e2 (not_lt.mpr e.ge)
          · have d := log_lt_log q0 lt
            exact ⟨-(1 * (log P - log q)), by linarith, fun _ => by linarith, ((eta1 q rfl lt).mul_const _).neg⟩

/-- The numbers of the first half of (b), as `B` grows. -/
lemma rate_lim {row : Row} {P : ℝ} {ω : ℝ → ℝ} (hω : Tendsto ω atTop (𝓝 0)) (h0 : ∀ᶠ B in atTop, 0 < ω B) :
    ∃ c, c ≤ 0 ∧ (row.r = ⊤ → row.Away P → c < 0) ∧ Tendsto (fun B => -row.rateLeast (ω B) P) atTop (𝓝 c) := by
  have l1 : Tendsto (fun B => if row.l < row.aliveAt then ω B else 0) atTop (𝓝 0) := by
    split_ifs
    · exact hω
    · exact tendsto_const_nhds
  have l2 := eta_lim hω h0
  unfold Row.rateLeast Row.Away
  by_cases c1 : row.r = ⊤
  · simp only [c1, ite_true]
    by_cases c2 : row.exact = 1
    · simp only [c2, ite_true]
      exact ⟨-(1 - 0), by norm_num, fun _ _ => by norm_num, (l1.const_sub 1).neg⟩
    · simp only [c2, ite_false]
      by_cases c3 : row.goneBy ≤ (P : WithTop ℝ)
      · simp only [c3, ite_true]
        exact ⟨-(1 - 0), by norm_num, fun _ _ => by norm_num, (l2.sub l1).neg⟩
      · simp only [c3, ite_false]
        refine ⟨-(0 - 0), by norm_num, fun _ ha => ?_, (l1.const_sub 0).neg⟩
        rcases ha with ⟨ha, -⟩ | ⟨-, q, e, e2, -⟩
        · exact absurd ha (by simp)
        · exact absurd (by rw [e]; exact WithTop.coe_le_coe.mpr e2.le) c3
  · simp only [c1, ite_false]
    exact ⟨-(0 - 0), by norm_num, fun h => absurd h id, (l1.const_sub 0).neg⟩

/-- Numbers with limits of at most 0, one of them below 0, add up to less than 0 in the end. -/
lemma sum_below {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {F : Row → ℝ → ℝ} {A : Row → Prop} (hF : ∀ row ∈ rows, ∃ c, c ≤ 0 ∧ (A row → c < 0) ∧ Tendsto (F row) atTop (𝓝 c))
    (hA : ∃ row ∈ rows, A row) : ∀ᶠ B in atTop, (sumRows rows fun row => row.n * F row B) < 0 := by
  have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → ∃ c, c ≤ 0 ∧ ((∃ row ∈ l, A row) → c < 0) ∧ Tendsto (fun B => sumRows l fun row => row.n * F row B) atTop (𝓝 c) := fun l => by
    induction l with
    | nil => exact fun _ => ⟨0, le_rfl, fun ⟨_, hr, _⟩ => absurd hr List.not_mem_nil, by simp only [sumRows, List.map_nil, List.sum_nil]; exact tendsto_const_nhds⟩
    | cons r rs ih =>
      intro hl
      obtain ⟨c, c1, c2, c3⟩ := ih fun row hr => hl row (List.mem_cons_of_mem _ hr)
      obtain ⟨d, d1, d2, d3⟩ := hF r (hl r List.mem_cons_self)
      have hn : 0 < r.n := (h r (hl r List.mem_cons_self)).1
      refine ⟨r.n * d + c, by nlinarith, fun ⟨row, hr, ha⟩ => ?_, ?_⟩
      · rcases List.mem_cons.mp hr with rfl | hr
        · have := d2 ha; nlinarith
        · have := c2 ⟨row, hr, ha⟩; nlinarith
      · simp only [sumRows, List.map_cons, List.sum_cons]
        exact (d3.const_mul r.n).add c3
  obtain ⟨c, -, c2, c3⟩ := key rows fun _ h => h
  exact c3.eventually (gt_mem_nhds (c2 hA))

lemma rows_eventually {p : Row → ℝ → Prop} (l : List Row) (h : ∀ row ∈ l, ∀ᶠ B in atTop, p row B) : ∀ᶠ B in atTop, ∀ row ∈ l, p row B := by
  induction l with
  | nil => exact Eventually.of_forall fun B row hr => absurd hr List.not_mem_nil
  | cons r rs ih =>
    filter_upwards [h r List.mem_cons_self, ih fun row hr => h row (List.mem_cons_of_mem _ hr)] with B h1 h2 row hr
    rcases List.mem_cons.mp hr with rfl | hr
    · exact h1
    · exact h2 row hr

/-- **There is such a `B`**: if some row is not explained by the age `P`, the hypothesis of Theorem 16 holds at every shape from some shape on. -/
theorem steep_in_the_end {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {P T g : ℝ} (hE : EndsAt rows P T g) (hA : ∃ row ∈ rows, row.Away P) : ∀ᶠ B in atTop, SteepEnough rows P T g B := by
  classical
  have hP : 0 < P := by
    obtain ⟨row, hr, c, e⟩ := hE.there
    rw [← e]; exact (h row hr).2.1.trans_lt c
  -- the bound of the hazard at `P`
  have den := tendsto_sumRows (U := atTop) (rows := rows) (F := fun row (B : ℝ) => if row.l < row.aliveAt ∧ row.aliveAt = P then row.n * (1 - (row.l / P) ^ B) else 0)
    (c := fun row => if row.l < row.aliveAt ∧ row.aliveAt = P then row.n * (1 - 0) else 0) fun row hr => by
      split_ifs with c
      · exact ((ratio_lim (h row hr).2.1 (c.2 ▸ c.1)).const_sub 1).const_mul _
      · exact tendsto_const_nhds
  have den0 : 0 < sumRows rows fun row => if row.l < row.aliveAt ∧ row.aliveAt = P then row.n * (1 - 0) else 0 := by
    obtain ⟨row, hr, c⟩ := hE.there
    have hn : ∀ row ∈ rows, 0 < row.n * (1 - 0) := fun row hr => by have := (h row hr).1; linarith
    refine sumRows_pos (fun row hr => ?_) ⟨row, hr, by rw [ite_eq_left c]; exact hn row hr⟩
    split_ifs
    · exact (hn row hr).le
    · exact le_rfl
  have hN : 0 < goneWeight rows := by
    obtain ⟨row, hr, ha⟩ := hA
    have g : row.Gone := by
      rcases ha with ⟨h1, -⟩ | ⟨-, q, e, -⟩
      · exact Or.inl h1
      · exact Or.inr (by rw [e]; exact WithTop.coe_ne_top)
    refine sumRows_pos (fun row hr => ?_) ⟨row, hr, by rw [ite_eq_left g]; exact (h row hr).1⟩
    split_ifs
    · exact (h row hr).1.le
    · exact le_rfl
  have hw : Tendsto (levelMost rows P) atTop (𝓝 _) := tendsto_const_nhds.div den den0.ne'
  have hW := div_pos hN den0
  have hω : Tendsto (fun B : ℝ => exp (-(B * g / 2))) atTop (𝓝 0) := by
    simpa only [mul_div_assoc] using exp_lim (half_pos hE.gap)
  have ω0 : ∀ᶠ B : ℝ in atTop, 0 < exp (-(B * g / 2)) := Eventually.of_forall fun B => exp_pos _
  have after : ∀ᶠ B in atTop, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → P < r → 1 < B * (log r - log P) := rows_eventually rows fun row _ => by
    generalize row.r = r
    induction r with
    | top => exact Eventually.of_forall fun B r e => absurd e.symm WithTop.coe_ne_top
    | coe r =>
      by_cases c : P < r
      · filter_upwards [(tendsto_id.atTop_mul_const (sub_pos.mpr (log_lt_log hP c))).eventually_gt_atTop 1] with B hB r' e _
        rw [← WithTop.coe_inj.mp e]; exact hB
      · exact Eventually.of_forall fun B r' e hr => absurd (WithTop.coe_inj.mp e ▸ hr) c
  have a := sum_below h (F := fun row B => row.liveCost B (levelMost rows P B) P P + row.goneCost B (levelMost rows P B) P g) (A := fun row => row.Away P) (fun row hr => by
    obtain ⟨c, c1, c2, c3⟩ := gone_lim (h row hr) hP hE.gap (hE.far row hr) hw hW (hE.most row hr)
    have l := (live_lim (h row hr) hw (hE.most row hr) (Or.inr rfl)).add c3
    exact ⟨0 + c, by linarith, fun ha => by linarith [c2 ha], l⟩) hA
  have b : ∀ᶠ B in atTop, 0 < (sumRows rows fun row => row.n * row.rateLeast (exp (-(B * g / 2))) P) ∨
      (sumRows rows fun row => row.n * (row.liveCost B (exp (-(B * g / 2))) P T + row.winCost B fun q => if q ≤ P then etaOf (exp (-(B * g / 2))) else 0)) < 0 := by
    obtain ⟨row, hr, ha⟩ := hA
    by_cases c : row.r = ⊤
    · refine (sum_below h (F := fun row B => -row.rateLeast (exp (-(B * g / 2))) P) (A := fun row => row.r = ⊤ ∧ row.Away P) (fun row _ => ?_) ⟨row, hr, c, ha⟩).mono fun B hB => Or.inl ?_
      · obtain ⟨c, c1, c2, c3⟩ := rate_lim (row := row) (P := P) hω ω0
        exact ⟨c, c1, fun h => c2 h.1 h.2, c3⟩
      · have e : (sumRows rows fun row => row.n * -row.rateLeast (exp (-(B * g / 2))) P) = -sumRows rows fun row => row.n * row.rateLeast (exp (-(B * g / 2))) P := by
          rw [← sumRows_neg]; exact sumRows_congr fun row _ => by ring
        rw [e] at hB; linarith
    · refine (sum_below h (F := fun row B => row.liveCost B (exp (-(B * g / 2))) P T + row.winCost B fun q => if q ≤ P then etaOf (exp (-(B * g / 2))) else 0) (A := fun row => row.r ≠ ⊤ ∧ row.Away P)
        (fun row hr => ?_) ⟨row, hr, c, ha⟩).mono fun B hB => Or.inr hB
      obtain ⟨c, c1, c2, c3⟩ := win_lim (h row hr) (P := P) (e := fun B q => if q ≤ P then etaOf (exp (-(B * g / 2))) else 0) fun q _ _ => by
        by_cases c : q ≤ P
        · simp only [c, ite_true]
          exact ⟨1, zero_le_one, fun _ => one_pos, eta_lim hω ω0⟩
        · simp only [c, ite_false]
          exact ⟨0, le_rfl, fun hc => absurd hc.le c, tendsto_const_nhds⟩
      have l := (live_lim (t := T) (h row hr) hω (hE.most row hr) (Or.inl rfl)).add c3
      exact ⟨0 + c, by linarith, fun ha => by linarith [c2 ha.1 ha.2], l⟩
  filter_upwards [eventually_gt_atTop 0, after, a, b] with B h1 h2 h3 h4
  exact ⟨h1, h2, h3, Or.inr h4⟩

/-- The ages `P` and `T` and the gap `g` are there as soon as some unit was seen to run for a while. -/
lemma ends_there {rows : List Row} (h : ∃ row ∈ rows, row.l < row.aliveAt) (hL : ∀ row ∈ rows, row.Legal) : ∃ P T g, EndsAt rows P T g := by
  have top : ∀ l : List Row, (∃ row ∈ l, row.l < row.aliveAt) → ∃ P, (∀ row ∈ l, row.l < row.aliveAt → row.aliveAt ≤ P) ∧ ∃ row ∈ l, row.l < row.aliveAt ∧ row.aliveAt = P := fun l => by
    induction l with
    | nil => exact fun ⟨_, hr, _⟩ => absurd hr List.not_mem_nil
    | cons r rs ih =>
      intro hl
      by_cases c : ∃ row ∈ rs, row.l < row.aliveAt
      · obtain ⟨P, h1, row, hr, h2, h3⟩ := ih c
        by_cases d : row.aliveAt < r.aliveAt ∧ r.l < r.aliveAt
        · refine ⟨r.aliveAt, fun s hs hs' => ?_, r, List.mem_cons_self, d.2, rfl⟩
          rcases List.mem_cons.mp hs with rfl | hs
          · exact le_rfl
          · exact (h1 s hs hs').trans (h3 ▸ d.1.le)
        · refine ⟨P, fun s hs hs' => ?_, row, List.mem_cons_of_mem _ hr, h2, h3⟩
          rcases List.mem_cons.mp hs with rfl | hs
          · by_contra hc; exact d ⟨h3 ▸ not_le.mp hc, hs'⟩
          · exact h1 s hs hs'
      · obtain ⟨row, hr, h1⟩ := hl
        rcases List.mem_cons.mp hr with rfl | hr
        · refine ⟨row.aliveAt, fun s hs hs' => ?_, row, List.mem_cons_self, h1, rfl⟩
          rcases List.mem_cons.mp hs with rfl | hs
          · exact le_rfl
          · exact absurd ⟨s, hs, hs'⟩ c
        · exact absurd ⟨row, hr, h1⟩ c
  obtain ⟨P, p1, p2⟩ := top rows h
  have bound : ∀ f : Row → WithTop ℝ, ∀ᶠ T : ℝ in atTop, ∀ row ∈ rows, ∀ q : ℝ, f row = q → q ≤ T := fun f => rows_eventually rows fun row _ => by
    generalize f row = q
    induction q with
    | top => exact Eventually.of_forall fun B r e => absurd e.symm WithTop.coe_ne_top
    | coe q => exact (eventually_ge_atTop q).mono fun T hT q' e => by rw [← WithTop.coe_inj.mp e]; exact hT
  have hP : 0 < P := by
    obtain ⟨row, hr, c, e⟩ := p2
    rw [← e]; exact (hL row hr).2.1.trans_lt c
  have near : ∀ᶠ M : ℝ in atTop, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → P < q → 1 / M ≤ log q - log P := rows_eventually rows fun row _ => by
    generalize row.goneBy = q
    induction q with
    | top => exact Eventually.of_forall fun B r e => absurd e.symm WithTop.coe_ne_top
    | coe q =>
      by_cases c : P < q
      · filter_upwards [one_lim.eventually (gt_mem_nhds (sub_pos.mpr (log_lt_log hP c)))] with M hM q' e _
        rw [← WithTop.coe_inj.mp e]; exact hM.le
      · exact Eventually.of_forall fun B r' e hr => absurd (WithTop.coe_inj.mp e ▸ hr) c
  obtain ⟨T, t1, t2, t3⟩ := ((bound Row.goneBy).and ((bound Row.r).and (eventually_ge_atTop P))).exists
  obtain ⟨M, m1, m2⟩ := (near.and (eventually_gt_atTop 0)).exists
  exact ⟨P, T, 1 / M, p1, p2, t3, t1, t2, one_div_pos.mpr m2, m1⟩

/-- **The end at large shapes, in one sentence**: if no one age explains every row, there is a shape from which on both slopes are 0 nowhere, and every peak is below it. -/
theorem large_end_there {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {P : ℝ} (hP : ∀ row ∈ rows, row.l < row.aliveAt → row.aliveAt ≤ P) (hP' : ∃ row ∈ rows, row.l < row.aliveAt ∧ row.aliveAt = P) (hA : ∃ row ∈ rows, row.Away P) :
    ∃ B, 0 < B ∧ (∀ b k, B ≤ b → 0 < k → ¬FlatAt rows b k) ∧ ∀ alpha beta, IsPeak rows alpha beta → beta < B := by
  obtain ⟨P', T, g, hE⟩ := ends_there (by obtain ⟨row, hr, h1, -⟩ := hP'; exact ⟨row, hr, h1⟩) h
  have e : P' = P := by
    obtain ⟨r1, h1, h2, h3⟩ := hP'
    obtain ⟨r2, h4, h5, h6⟩ := hE.there
    exact le_antisymm (h6 ▸ hP r2 h4 h5) (h3 ▸ hE.most r1 h1 h2)
  subst e
  obtain ⟨B, hB⟩ := (steep_in_the_end h hE hA).exists
  exact ⟨B, hB.pos, fun b k hb hk => no_flat_large h hE hB hb hk, fun alpha beta hp => no_peak_large h hE hB hp⟩

end Surpyval

#print axioms Surpyval.no_peak_large
#print axioms Surpyval.large_end_there
