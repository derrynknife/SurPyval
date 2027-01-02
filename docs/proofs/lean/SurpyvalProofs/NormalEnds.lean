import SurpyvalProofs.NormalRegression
import SurpyvalProofs.NormalHazard

/-!
# A ceiling for a normal law at small spreads

Theorem 14 of `docs/proofs/counting_peaks.rst`: a bound of the log-likelihood at all spreads from one down, for rows of every kind in every window (`LineRow.logLik`), at every mean.

* `normal_ceiling_from_worse_rows`, part (a): without a failure at a known age, other rows (`LineRow.worse`) are at least as likely at the spread `s0` as these rows are at any smaller one.
* `normal_ceiling_small_spreads`, part (b): with failures at known ages, two closed bounds.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The mirror image -/

/-- The row with all numbers turned round 0. -/
noncomputable def LineRow.flip (row : LineRow) : LineRow where
  seen := match row.seen with
    | .at y => .at (-y)
    | .within a b => .within (-b) (-a)
  l := -row.r
  r := -row.l
  n := row.n

lemma std_flip (m sigma : ℝ) (e : EReal) : std (-m) sigma (-e) = -std m sigma e := by
  induction e with
  | bot => rfl
  | top => rfl
  | coe x => rw [← EReal.coe_neg, std_coe, std_coe, ← EReal.coe_neg]; congr 1; ring

lemma chance_flip (m sigma : ℝ) (a b : EReal) : normalChance (-m) sigma (-b) (-a) = normalChance m sigma a b := by
  unfold normalChance; rw [std_flip, std_flip, areaE_neg, areaE_neg]; ring

lemma LineRow.logLik_flip (row : LineRow) (m sigma : ℝ) : row.flip.logLik (-m) sigma = row.logLik m sigma := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    simp only [LineRow.logLik, LineRow.flip, chance_flip]
    rw [show normalDens (-m) sigma (-y) = normalDens m sigma y by
      unfold normalDens; rw [show (-y - -m) / sigma = -((y - m) / sigma) by ring, bell_neg]]
  | within a b => simp only [LineRow.logLik, LineRow.flip, chance_flip]

lemma LineRow.flip_flip (row : LineRow) : row.flip.flip = row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [LineRow.flip]

/-! ## The area up to an end -/

lemma areaE_nonneg (a : EReal) : 0 ≤ areaE a := by
  have := areaE_strictMono.monotone (bot_le (a := a)); rwa [areaE_bot] at this

lemma areaE_le (a : EReal) : areaE a ≤ allArea := by
  have := areaE_strictMono.monotone (le_top (a := a)); rwa [areaE_top] at this

lemma area_eq_tail (z : ℝ) : area z = tailN (-z) := by unfold tailN; rw [area_neg]; ring

/-- What is known of a unit in its window is at most as likely as that it is below the end of the range, given that it is below that of the window. -/
lemma share_le_early {m sigma : ℝ} (hs : 0 < sigma) {l a b r : EReal} (h1 : l ≤ a) (h2 : a < b) (h3 : b ≤ r) :
    log (normalChance m sigma a b) - log (normalChance m sigma l r) ≤ log (areaE (std m sigma b)) - log (areaE (std m sigma r)) := by
  have mono := areaE_strictMono.comp (std_strictMono (m := m) hs)
  have p1 := normalChance_pos (m := m) hs h2
  have p2 := normalChance_pos (m := m) hs ((h1.trans_lt h2).trans_le h3)
  have e1 : areaE (std m sigma l) ≤ areaE (std m sigma a) := mono.monotone h1
  have e2 : areaE (std m sigma a) < areaE (std m sigma b) := mono h2
  have e3 : areaE (std m sigma b) ≤ areaE (std m sigma r) := mono.monotone h3
  have e0 := areaE_nonneg (std m sigma l)
  have pb : 0 < areaE (std m sigma b) := by linarith
  have pr : 0 < areaE (std m sigma r) := by linarith
  rw [← log_div p1.ne' p2.ne', ← log_div pb.ne' pr.ne']
  refine log_le_log (div_pos p1 p2) ?_
  unfold normalChance
  rw [div_div_div_cancel_right₀ allArea_pos.ne', div_le_div_iff₀ (by linarith) pr]
  nlinarith

/-- The share of the area up to `z` that lies below `z - w` rises with `z`. -/
lemma share_rises {w z z' : ℝ} (hw : 0 ≤ w) (h : z ≤ z') : log (area (z - w)) - log (area z) ≤ log (area (z' - w)) - log (area z') := by
  have d : ∀ x, HasDerivAt (fun z => log (area (z - w)) - log (area z)) (hazN (-(x - w)) - hazN (-x)) x := fun x => by
    have h1 : HasDerivAt (fun z => area (z - w)) (bell (x - w)) x :=
      (hasDeriv_area (x - w)).comp_sub_const x w
    refine ((h1.log (area_pos _).ne').sub ((hasDeriv_area x).log (area_pos x).ne')).congr_deriv ?_
    unfold hazN; rw [← area_eq_tail, ← area_eq_tail, bell_neg, bell_neg]
  exact monotone_of_deriv_nonneg (fun x => (d x).differentiableAt) (fun x => by
    rw [(d x).deriv]; exact sub_nonneg.mpr (hazN_mono.monotone (by linarith))) h

lemma area_mono : Monotone area := area_strictMono.monotone

/-- With the place of `tau` held, the share of an early row falls with the spread. -/
lemma early_share {m m' s s0 tau q : ℝ} {r : EReal} (hs : 0 < s) (hss : s ≤ s0) (hq : q ≤ tau) (hqr : (q : EReal) < r) (e : (tau - m') / s0 = (tau - m) / s) :
    log (areaE (std m s q)) - log (areaE (std m s r)) ≤ log (areaE (std m' s0 q)) - log (areaE (std m' s0 r)) := by
  have hs0 : 0 < s0 := hs.trans_le hss
  have inv : 1 / s0 ≤ 1 / s := one_div_le_one_div_of_le hs hss
  have pl : ∀ x : ℝ, (x - m) / s = (tau - m) / s + 1 / s * (x - tau) ∧ (x - m') / s0 = (tau - m) / s + 1 / s0 * (x - tau) := fun x =>
    ⟨by ring, by rw [← e]; ring⟩
  have down : ∀ x : ℝ, x ≤ tau → (x - m) / s ≤ (x - m') / s0 := fun x hx => by rw [(pl x).1, (pl x).2]; nlinarith
  have up : ∀ x : ℝ, tau ≤ x → (x - m') / s0 ≤ (x - m) / s := fun x hx => by rw [(pl x).1, (pl x).2]; nlinarith
  have l1 := log_le_log (area_pos _) (area_mono (down q hq))
  simp only [std_coe, areaE_coe]
  induction r with
  | bot => exact absurd hqr not_lt_bot
  | top => simp only [std_top, areaE_top]; linarith
  | coe r =>
    have hqr : q < r := EReal.coe_lt_coe_iff.mp hqr
    simp only [std_coe, areaE_coe]
    rcases le_total tau r with h | h
    · linarith [log_le_log (area_pos _) (area_mono (up r h))]
    · have k := share_rises (w := 1 / s * (r - q)) (mul_nonneg (by positivity) (by linarith)) (down r h)
      have e1 : (r - m) / s - 1 / s * (r - q) = (q - m) / s := by ring
      rw [e1] at k
      have k2 : (r - m') / s0 - 1 / s * (r - q) ≤ (q - m') / s0 := by
        have : (q - m') / s0 = (r - m') / s0 - 1 / s0 * (r - q) := by ring
        rw [this]; nlinarith
      linarith [log_le_log (area_pos _) (area_mono k2)]

/-! ## Worse rows -/

/-- Ends before its window does, and by `tau`: of the unit only this is kept, that it is below the end of the range, seen below that of the window. -/
def LineRow.Early (tau : ℝ) (row : LineRow) : Prop := match row.seen with
  | .at _ => False
  | .within _ b => b < row.r ∧ b ≤ tau

/-- Any other that starts at `tau` or later, and after its window does. -/
def LineRow.Late (tau : ℝ) (row : LineRow) : Prop := match row.seen with
  | .at _ => False
  | .within a _ => row.l < a ∧ tau ≤ a

/-- **The worse rows of Theorem 14 (a).** -/
noncomputable def LineRow.worse (tau : ℝ) (row : LineRow) : Option LineRow := by
  classical exact match row.seen with
    | .at _ => some row
    | .within a b => if row.Early tau then some ⟨.within ⊥ b, ⊥, row.r, row.n⟩ else if row.Late tau then some ⟨.within a ⊤, row.l, ⊤, row.n⟩ else none

/-- A range in its window is not more than certain. -/
lemma LineRow.logLik_nonpos {row : LineRow} (h : row.Legal) (hr : ∀ y, row.seen ≠ .at y) (m : ℝ) {sigma : ℝ} (hs : 0 < sigma) : row.logLik m sigma ≤ 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  cases seen with
  | «at» y => exact absurd rfl (hr y)
  | within a b =>
    have mono := (areaE_strictMono.comp (std_strictMono (m := m) hs)).monotone
    refine mul_nonpos_of_nonneg_of_nonpos (le_of_lt hn) (sub_nonpos.mpr (log_le_log (normalChance_pos hs h.2.1) ?_))
    exact div_le_div_of_nonneg_right (sub_le_sub (mono h.2.2) (mono h.1)) allArea_pos.le

lemma early_row {l a b r : EReal} {n m m' s s0 tau : ℝ} (hn : 0 < n) (h1 : l ≤ a) (h2 : a < b) (h3 : b < r) (hb : b ≤ tau) (hs : 0 < s) (hss : s ≤ s0)
    (e : (tau - m') / s0 = (tau - m) / s) : (LineRow.mk (.within a b) l r n).logLik m s ≤ (LineRow.mk (.within ⊥ b) ⊥ r n).logLik m' s0 := by
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have hs0 := hs.trans_le hss
  have k := share_le_early (m := m) hs h1 h2 h3.le
  have hA := allArea_pos
  induction b with
  | bot => exact absurd h2 not_lt_bot
  | top => exact absurd h3 not_top_lt
  | coe b =>
    have k2 := early_share hs hss (EReal.coe_le_coe_iff.mp hb) h3 e
    have pos : ∀ {x : EReal}, ⊥ < x → 0 < areaE (std m' s0 x) := fun {x} hx => by
      have := areaE_strictMono (std_strictMono (m := m') hs0 hx); rwa [std_bot, areaE_bot] at this
    have p1 := pos (EReal.bot_lt_coe b)
    have p2 := pos ((EReal.bot_lt_coe b).trans h3)
    refine (k.trans k2).trans (le_of_eq ?_)
    unfold normalChance
    simp only [std_bot, areaE_bot, sub_zero]
    rw [log_div p1.ne' hA.ne', log_div p2.ne' hA.ne']; ring

lemma late_row {l a b r : EReal} {n m m' s s0 tau : ℝ} (hn : 0 < n) (h1 : l < a) (h2 : a < b) (h3 : b ≤ r) (ha : tau ≤ a) (hs : 0 < s) (hss : s ≤ s0)
    (e : (tau - m') / s0 = (tau - m) / s) : (LineRow.mk (.within a b) l r n).logLik m s ≤ (LineRow.mk (.within a ⊤) l ⊤ n).logLik m' s0 := by
  rw [← LineRow.logLik_flip, ← LineRow.logLik_flip (LineRow.mk (.within a ⊤) l ⊤ n)]
  have := early_row (tau := -tau) hn (EReal.neg_le_neg_iff.mpr h3) (EReal.neg_lt_neg_iff.mpr h2) (EReal.neg_lt_neg_iff.mpr h1)
    (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr ha) hs hss (m := -m) (m' := -m') (by
      rw [show (-tau - -m') / s0 = -((tau - m') / s0) by ring, e]; ring)
  simpa [LineRow.flip] using this

/-- **Theorem 14 (a).** No failure is at a known age. If no normal law with the spread `s0` is above `v` on the worse rows, then none with a spread up to `s0` is above `v` on these. -/
theorem normal_ceiling_from_worse_rows {rows : List LineRow} (h : ∀ row ∈ rows, row.Legal) (h0 : ∀ row ∈ rows, ∀ y, row.seen ≠ .at y) {tau s0 v : ℝ}
    (hv : ∀ m, ((rows.filterMap (LineRow.worse tau)).map fun row => row.logLik m s0).sum ≤ v) :
    ∀ s, 0 < s → s ≤ s0 → ∀ m, (rows.map fun row => row.logLik m s).sum ≤ v := by
  intro s hs hss m
  have hs0 := hs.trans_le hss
  have e : (tau - (tau - s0 * ((tau - m) / s))) / s0 = (tau - m) / s := by field_simp; ring
  refine le_trans ?_ (hv (tau - s0 * ((tau - m) / s)))
  clear hv
  induction rows with
  | nil => simp
  | cons row rows ih =>
    have h2 := ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) (fun r hr => h0 r (List.mem_cons_of_mem _ hr))
    have hl := h row List.mem_cons_self
    have hx := h0 row List.mem_cons_self
    have h1 : row.logLik m s ≤ ((row.worse tau).map fun w => w.logLik (tau - s0 * ((tau - m) / s)) s0).getD 0 := by
      have low := LineRow.logLik_nonpos hl hx m hs
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | «at» y => exact absurd rfl (hx y)
      | within a b =>
        obtain ⟨hn, q1, q2, q3⟩ := hl
        unfold LineRow.worse
        simp only
        split_ifs with c1 c2
        · exact early_row hn q1 q2 c1.1 c1.2 hs hss e
        · exact late_row hn c2.1 q2 q3 c2.2 hs hss e
        · exact low
    rw [List.filterMap_cons]
    cases hw : row.worse tau with
    | none => rw [hw] at h1; simp only [Option.map_none, Option.getD_none] at h1; simp only [List.map_cons, List.sum_cons]; linarith
    | some w => rw [hw] at h1; simp only [Option.map_some, Option.getD_some] at h1; simp only [List.map_cons, List.sum_cons]; linarith

lemma normal_worse_legal {rows : List LineRow} (h : ∀ row ∈ rows, row.Legal) {tau : ℝ} : ∀ w ∈ rows.filterMap (LineRow.worse tau), w.Legal := by
  intro w hw
  obtain ⟨row, hr, e⟩ := List.mem_filterMap.mp hw
  have hl := h row hr
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => obtain rfl := Option.some.inj e; exact hl
  | within a b =>
    obtain ⟨hn, q1, q2, q3⟩ := hl
    unfold LineRow.worse at e
    simp only at e
    split_ifs at e with c1 c2
    · obtain rfl := Option.some.inj e
      exact ⟨hn, le_rfl, bot_le.trans_lt q2, q3⟩
    · obtain rfl := Option.some.inj e
      exact ⟨hn, q1, q2.trans_le le_top, le_rfl⟩

/-! ## Small spreads, with failures at known ages -/

/-- Where what is known of the unit ends. -/
noncomputable def LineRow.stops (row : LineRow) : EReal := match row.seen with
  | .at y => y
  | .within _ b => b

/-- Where it starts. -/
noncomputable def LineRow.starts (row : LineRow) : EReal := match row.seen with
  | .at y => y
  | .within a _ => a

/-- 1 for a failure at a known age, 0 for a range. -/
def LineRow.known (row : LineRow) : ℝ := match row.seen with
  | .at _ => 1
  | .within _ _ => 0

/-- The rows that end at `q`, before their windows do. -/
def LineRow.EndsAt (q : ℝ) (row : LineRow) : Prop := row.stops = q ∧ (q : EReal) < row.r

/-- The rows that start at `p`, after their windows do. -/
def LineRow.StartsAt (p : ℝ) (row : LineRow) : Prop := row.starts = p ∧ row.l < p

/-- What a row adds at most: one of those looked at, which has the room `d` to the end of its window or half of `G`, or another, with `near` as the distance of a known age from the ends of its window. -/
noncomputable def sideOn (K G d near known : ℝ) (on : Prop) [Decidable on] : ℝ :=
  if on then known * log (K * G / 2) + (known * (-log (exp (K * G / 2 * d) - 1)) + (1 - known) * -(K * G / 2 * d)) else known * (1 / 2 + log (max √K (1 / near)))

/-- The condition under which that falls in `K`: the first is at most the second. -/
noncomputable def riseOn (known : ℝ) (on : Prop) [Decidable on] : ℝ := if on then known else known / 2
noncomputable def fallOn (K G d : ℝ) (on : Prop) [Decidable on] : ℝ := if on then K * G / 2 * d else 0

lemma area_grows {x w lam : ℝ} (hl : 0 < lam) (hw : 0 ≤ w) (h : lam ≤ -x - w / 2) : bell x * ((exp (lam * w) - 1) / lam) ≤ area (x + w) - area x := by
  have d : ∀ t : ℝ, HasDerivAt (fun t => area (x + t) - bell x * ((exp (lam * t) - 1) / lam)) (bell (x + t) - bell x * exp (lam * t)) t := fun t => by
    have h1 : HasDerivAt (fun t => area (x + t)) (bell (x + t)) t :=
      ((hasDeriv_area (x + t)).comp t ((hasDerivAt_id t).const_add x)).congr_deriv (mul_one _)
    have h2 : HasDerivAt (fun t : ℝ => bell x * ((exp (lam * t) - 1) / lam)) (bell x * exp (lam * t)) t := by
      refine (((((hasDerivAt_id t).const_mul lam).exp.sub_const 1).div_const lam).const_mul (bell x)).congr_deriv ?_
      simp only [id]; field_simp
    exact h1.sub h2
  have m : MonotoneOn (fun t => area (x + t) - bell x * ((exp (lam * t) - 1) / lam)) (Icc 0 w) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).differentiableAt.differentiableWithinAt) ?_
    rw [interior_Icc]
    intro t ht
    rw [(d t).deriv, sub_nonneg]
    unfold bell
    rw [← exp_add]
    refine exp_le_exp.mpr ?_
    nlinarith [ht.1, ht.2]
  have := m ⟨le_rfl, hw⟩ ⟨hw, le_rfl⟩ hw
  simp only [mul_zero, exp_zero, sub_self, zero_div, add_zero, sub_zero] at this
  linarith

lemma log_area_grows {x w lam : ℝ} (hw : 0 ≤ w) (h : lam ≤ -x - w) : lam * w ≤ log (area (x + w)) - log (area x) := by
  have d : ∀ t : ℝ, HasDerivAt (fun t => log (area (x + t)) - lam * t) (hazN (-(x + t)) - lam) t := fun t => by
    have h1 : HasDerivAt (fun t => area (x + t)) (bell (x + t)) t :=
      ((hasDeriv_area (x + t)).comp t ((hasDerivAt_id t).const_add x)).congr_deriv (mul_one _)
    refine ((h1.log (area_pos _).ne').sub ((hasDerivAt_id t).const_mul lam)).congr_deriv ?_
    unfold hazN; rw [← area_eq_tail, bell_neg, mul_one]
  have m : MonotoneOn (fun t => log (area (x + t)) - lam * t) (Icc 0 w) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).differentiableAt.differentiableWithinAt) ?_
    rw [interior_Icc]
    intro t ht
    rw [(d t).deriv, sub_nonneg]
    linarith [lt_hazN (-(x + t)), ht.2]
  have := m ⟨le_rfl, hw⟩ ⟨hw, le_rfl⟩ hw
  simp only [mul_zero, sub_zero, add_zero] at this
  linarith

lemma area_beside {z t : ℝ} (ht : 0 ≤ t) (ht1 : t ≤ 1) (hz : 0 ≤ z) : t * (bell z * exp (-(1 / 2))) ≤ area z - area (z - t) := by
  have d : ∀ u : ℝ, HasDerivAt (fun u => -area (z - u) - u * (bell z * exp (-(1 / 2)))) (bell (z - u) - bell z * exp (-(1 / 2))) u := fun u => by
    have h1 : HasDerivAt (fun u => area (z - u)) (-bell (z - u)) u :=
      ((hasDeriv_area (z - u)).comp u ((hasDerivAt_id u).const_sub z)).congr_deriv (by ring)
    exact (h1.neg.sub ((hasDerivAt_id u).mul_const _)).congr_deriv (by ring)
  have m : MonotoneOn (fun u => -area (z - u) - u * (bell z * exp (-(1 / 2)))) (Icc 0 t) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).differentiableAt.differentiableWithinAt) ?_
    rw [interior_Icc]
    intro u hu
    rw [(d u).deriv, sub_nonneg]
    unfold bell
    rw [← exp_add]
    refine exp_le_exp.mpr ?_
    nlinarith [hu.1, hu.2]
  have := m ⟨le_rfl, ht⟩ ⟨ht, le_rfl⟩ ht
  simp only [zero_mul, sub_zero] at this
  linarith

/-- A density over the chance of its window, with the ends of the window at least `t` spreads away, `t ≤ 1` (Lemma 3 of `truncated.rst` and its mirror image). -/
lemma beside_window {z t : ℝ} {A B : ℝ} (ht : 0 < t) (ht1 : t ≤ 1) (hA : A ≤ area (z - t)) (hB : area (z + t) ≤ B) : t * (bell z * exp (-(1 / 2))) ≤ B - A := by
  have m1 := area_mono (show z ≤ z + t by linarith)
  have m2 := area_mono (show z - t ≤ z by linarith)
  rcases le_total 0 z with h | h
  · linarith [area_beside ht.le ht1 h]
  · have k := area_beside ht.le ht1 (neg_nonneg.mpr h)
    rw [bell_neg, show -z - t = -(z + t) by ring, area_neg, area_neg] at k
    linarith

section OneRow

variable {q G d m s : ℝ} {l r : EReal}

/-- A failure at `q`, the mean at least `G` further on. -/
lemma known_on (hs : 0 < s) (hG : 0 < G) (hd : 0 < d) (hdG : d ≤ G / 2) (hm : q + G ≤ m) (hl : l < q) (hr : ((q + d : ℝ) : EReal) ≤ r) :
    log (normalDens m s q) - log (normalChance m s l r) ≤ log (1 / s ^ 2 * G / 2) - log (exp (1 / s ^ 2 * G / 2 * d) - 1) := by
  have mono := (areaE_strictMono.comp (std_strictMono (m := m) hs)).monotone
  have hA := allArea_pos
  have hlr : l < r := hl.trans (lt_of_lt_of_le (EReal.coe_lt_coe_iff.mpr (by linarith)) hr)
  have lam : 0 < G / 2 / s := by positivity
  have far : G ≤ m - q := by linarith
  have g := area_grows (x := (q - m) / s) (w := d / s) lam (by positivity) (by
    rw [show -((q - m) / s) - d / s / 2 = (m - q - d / 2) / s by ring]
    exact div_le_div_of_nonneg_right (by linarith) hs.le)
  have e1 : (q - m) / s + d / s = (q + d - m) / s := by ring
  rw [e1] at g
  have u := mono hr
  have v := mono hl.le
  simp only [Function.comp, std_coe, areaE_coe] at u v
  have big : 0 < exp (G / 2 / s * (d / s)) - 1 := by
    have : 0 < G / 2 / s * (d / s) := by positivity
    linarith [add_one_lt_exp this.ne']
  have eq : G / 2 / s * (d / s) = 1 / s ^ 2 * G / 2 * d := by field_simp
  have b0 := bell_pos ((q - m) / s)
  rw [← log_div (normalDens_pos hs q).ne' (normalChance_pos hs hlr).ne', ← log_div (by positivity) (by rw [← eq]; exact big.ne')]
  refine log_le_log (div_pos (normalDens_pos hs q) (normalChance_pos hs hlr)) ?_
  rw [← eq, div_le_div_iff₀ (normalChance_pos hs hlr) big]
  have k : bell ((q - m) / s) * ((exp (G / 2 / s * (d / s)) - 1) / (G / 2 / s)) ≤ areaE (std m s r) - areaE (std m s l) := by linarith
  have k' := mul_le_mul_of_nonneg_left k (show 0 ≤ G / 2 / s ^ 2 / allArea by positivity)
  unfold normalDens normalChance
  refine le_trans (le_of_eq ?_) (k'.trans (le_of_eq ?_)) <;> field_simp

/-- A range that ends at `q`. -/
lemma range_on (hs : 0 < s) (hG : 0 < G) (hd : 0 < d) (hdG : d ≤ G / 2) (hm : q + G ≤ m) {a : EReal} (h1 : l ≤ a) (h2 : a < q) (hr : ((q + d : ℝ) : EReal) ≤ r) :
    log (normalChance m s a q) - log (normalChance m s l r) ≤ -(1 / s ^ 2 * G / 2 * d) := by
  have mono := (areaE_strictMono.comp (std_strictMono (m := m) hs)).monotone
  have qr : (q : EReal) ≤ r := le_trans (EReal.coe_le_coe_iff.mpr (by linarith)) hr
  have k := share_le_early (m := m) hs h1 h2 qr
  have g := log_area_grows (x := (q - m) / s) (w := d / s) (lam := G / 2 / s) (by positivity) (by
    rw [show -((q - m) / s) - d / s = (m - q - d) / s by ring]
    exact div_le_div_of_nonneg_right (by linarith) hs.le)
  have e1 : (q - m) / s + d / s = (q + d - m) / s := by ring
  have eq : G / 2 / s * (d / s) = 1 / s ^ 2 * G / 2 * d := by field_simp
  rw [e1, eq] at g
  have u := mono hr
  simp only [Function.comp, std_coe, areaE_coe] at u k
  linarith [log_le_log (area_pos _) u]

/-- Any other failure at a known age. -/
lemma known_off (hs : 0 < s) {y : ℝ} (hd : 0 < d) (hl : l ≤ ((y - d : ℝ) : EReal)) (hr : ((y + d : ℝ) : EReal) ≤ r) :
    log (normalDens m s y) - log (normalChance m s l r) ≤ 1 / 2 + log (max √(1 / s ^ 2) (1 / d)) := by
  have mono := (areaE_strictMono.comp (std_strictMono (m := m) hs)).monotone
  have hA := allArea_pos
  have hlr : l < r := hl.trans_lt (lt_of_lt_of_le (EReal.coe_lt_coe_iff.mpr (by linarith)) hr)
  have rt : √(1 / s ^ 2) = 1 / s := by rw [sqrt_div zero_le_one, sqrt_one, sqrt_sq hs.le]
  rw [rt]
  set t := min 1 (d / s) with ht
  have t0 : 0 < t := lt_min one_pos (by positivity)
  have ts : t * s ≤ d := by
    have : t ≤ d / s := min_le_right _ _
    rwa [le_div_iff₀ hs] at this
  have u := mono hr
  have v := mono hl
  simp only [Function.comp, std_coe, areaE_coe] at u v
  have k := beside_window (z := (y - m) / s) t0 (min_le_left _ _) (A := areaE (std m s l)) (B := areaE (std m s r))
    (v.trans (area_mono (by rw [show (y - d - m) / s = (y - m) / s - d / s by ring]; linarith [min_le_right 1 (d / s)])))
    ((area_mono (by rw [show (y + d - m) / s = (y - m) / s + d / s by ring]; linarith [min_le_right 1 (d / s)])).trans u)
  have mx : 1 / (t * s) ≤ max (1 / s) (1 / d) := by
    rcases min_choice 1 (d / s) with e | e
    · rw [ht, e, one_mul]; exact le_max_left _ _
    · rw [ht, e, div_mul_cancel₀ _ hs.ne']; exact le_max_right _ _
  have m0 : 0 < max (1 / s) (1 / d) := lt_max_of_lt_left (by positivity)
  have e2 : 1 / 2 + log (max (1 / s) (1 / d)) = log (exp (1 / 2) * max (1 / s) (1 / d)) := by rw [log_mul (exp_pos _).ne' m0.ne', log_exp]
  rw [e2, ← log_div (normalDens_pos hs y).ne' (normalChance_pos hs hlr).ne']
  refine log_le_log (div_pos (normalDens_pos hs y) (normalChance_pos hs hlr)) ?_
  refine le_trans ?_ (mul_le_mul_of_nonneg_left mx (exp_pos _).le)
  rw [div_le_iff₀ (normalChance_pos hs hlr)]
  have k' := mul_le_mul_of_nonneg_left k (show 0 ≤ exp (1 / 2) * (1 / (t * s)) / allArea by positivity)
  have e3 : exp (1 / 2 : ℝ) * exp (-(1 / 2)) = 1 := by rw [← exp_add]; norm_num
  unfold normalDens normalChance
  refine le_trans (le_of_eq ?_) (k'.trans (le_of_eq (by ring)))
  have : exp (1 / 2) * (1 / (t * s)) / allArea * (t * (bell ((y - m) / s) * exp (-(1 / 2)))) =
      exp (1 / 2 : ℝ) * exp (-(1 / 2)) * (bell ((y - m) / s) / (s * allArea)) := by field_simp
  rw [this, e3, one_mul]

end OneRow

/-- **How a term falls in `K`.** -/
lemma side_falls {K r G d near known : ℝ} (hK : 0 < K) (hr : 1 ≤ r) (hG : 0 < G) (hd : 0 < d) (hn : known = 0 ∨ known = 1 ∧ 0 < near) (on : Prop) [Decidable on] :
    sideOn (r * K) G d near known on ≤ sideOn K G d near known on + (r - 1) * (riseOn known on - fallOn K G d on) := by
  have lr : log r ≤ r - 1 := log_le_sub_one_of_pos (by linarith)
  have lr0 : 0 ≤ log r := log_nonneg hr
  have r0 : 0 < r := by linarith
  unfold sideOn riseOn fallOn
  split_ifs
  · have z0 : 0 < K * G / 2 * d := by positivity
    have ez : r * K * G / 2 * d = r * (K * G / 2 * d) := by ring
    have el : r * K * G / 2 = r * (K * G / 2) := by ring
    rw [ez, el, log_mul r0.ne' (by positivity)]
    generalize K * G / 2 * d = z at z0 ⊢
    rcases hn with rfl | ⟨rfl, -⟩
    · linarith
    · have big : 0 < exp z - 1 := by linarith [add_one_lt_exp z0.ne']
      have k : exp ((r - 1) * z) * (exp z - 1) ≤ exp (r * z) - 1 := by
        have : exp ((r - 1) * z) * exp z = exp (r * z) := by rw [← exp_add]; congr 1; ring
        have h1 : 1 ≤ exp ((r - 1) * z) := one_le_exp (mul_nonneg (by linarith) z0.le)
        nlinarith
      have := log_le_log (mul_pos (exp_pos _) big) k
      rw [log_mul (exp_pos _).ne' big.ne', log_exp] at this
      linarith
  · rcases hn with rfl | ⟨rfl, hn⟩
    · simp
    · have m0 : 0 < max √K (1 / near) := lt_max_of_lt_left (sqrt_pos.mpr hK)
      have k : max √(r * K) (1 / near) ≤ √r * max √K (1 / near) := by
        have s1 : 1 ≤ √r := one_le_sqrt.mpr hr
        refine max_le ?_ ?_
        · rw [sqrt_mul r0.le]; exact mul_le_mul_of_nonneg_left (le_max_left _ _) (sqrt_nonneg _)
        · exact (le_max_right _ _).trans (le_mul_of_one_le_left m0.le s1)
      have := log_le_log (lt_max_of_lt_left (sqrt_pos.mpr (by positivity))) k
      rw [log_mul (by positivity) m0.ne', log_sqrt r0.le] at this
      linarith

/-- What is asked for of the numbers `room` and `near` of a row, on the side of `q`. -/
def LineRow.Rooms (q G room near : ℝ) (row : LineRow) : Prop :=
  0 < room ∧ room ≤ G / 2 ∧ (row.EndsAt q → ((q + room : ℝ) : EReal) ≤ row.r) ∧
    ∀ y, row.seen = .at y → 0 < near ∧ row.l ≤ ((y - near : ℝ) : EReal) ∧ ((y + near : ℝ) : EReal) ≤ row.r

lemma sum_map_minus {α : Type*} (rows : List α) (u v : α → ℝ) : (rows.map fun x => u x - v x).sum = (rows.map u).sum - (rows.map v).sum := by
  induction rows with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; ring

open Classical in
/-- One side: the mean is at least `G` after `q`. -/
lemma side_ends {rows : List LineRow} (h : ∀ row ∈ rows, row.Legal) {q G K : ℝ} (hG : 0 < G) (hK : 0 < K) {room near : LineRow → ℝ}
    (hroom : ∀ row ∈ rows, row.Rooms q G (room row) (near row))
    (hf : (rows.map fun row => row.n * riseOn row.known (row.EndsAt q)).sum ≤ (rows.map fun row => row.n * fallOn K G (room row) (row.EndsAt q)).sum)
    {m s : ℝ} (hs : 0 < s) (hk : K ≤ 1 / s ^ 2) (hm : q + G ≤ m) :
    (rows.map fun row => row.logLik m s).sum ≤ (rows.map fun row => row.n * sideOn K G (room row) (near row) row.known (row.EndsAt q)).sum := by
  set r := 1 / s ^ 2 / K with hr
  have r1 : 1 ≤ r := (one_le_div hK).mpr hk
  have rK : r * K = 1 / s ^ 2 := div_mul_cancel₀ _ hK.ne'
  have each : ∀ row ∈ rows, row.logLik m s ≤ row.n * sideOn K G (room row) (near row) row.known (row.EndsAt q) +
      (r - 1) * (row.n * riseOn row.known (row.EndsAt q) - row.n * fallOn K G (room row) (row.EndsAt q)) := fun row hrow => by
    have hl := h row hrow
    obtain ⟨d0, dG, dr, dn⟩ := hroom row hrow
    have kn : row.known = 0 ∨ row.known = 1 ∧ 0 < near row := by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | «at» y => exact Or.inr ⟨rfl, (dn y rfl).1⟩
      | within a b => exact Or.inl rfl
    have fall := side_falls (r := r) hK r1 hG d0 kn (row.EndsAt q)
    have n0 : 0 < row.n := hl.1
    have now : row.logLik m s ≤ row.n * sideOn (r * K) G (room row) (near row) row.known (row.EndsAt q) := by
      rw [rK]
      have low := fun hr => LineRow.logLik_nonpos hl hr m hs
      generalize room row = d at *
      generalize near row = c at *
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | «at» y =>
        refine mul_le_mul_of_nonneg_left ?_ n0.le
        unfold sideOn
        split_ifs with on
        · have e : y = q := EReal.coe_eq_coe_iff.mp on.1
          subst e
          refine (known_on hs hG d0 dG hm hl.2.1 (dr on)).trans (le_of_eq ?_)
          simp only [LineRow.known]; ring
        · obtain ⟨c0, c1, c2⟩ := dn y rfl
          refine (known_off hs c0 c1 c2).trans (le_of_eq ?_)
          simp only [LineRow.known]; ring
      | within a b =>
        unfold sideOn
        split_ifs with on
        · refine mul_le_mul_of_nonneg_left ?_ n0.le
          have e : b = q := on.1
          subst e
          refine (range_on hs hG d0 dG hm hl.2.1 hl.2.2.1 (dr on)).trans (le_of_eq ?_)
          simp only [LineRow.known]; ring
        · refine (low fun y hy => by simp at hy).trans (le_of_eq ?_)
          simp only [LineRow.known]; ring
    have := mul_le_mul_of_nonneg_left fall n0.le
    linarith
  have sum := List.sum_le_sum each
  rw [List.sum_map_add, List.sum_map_mul_left, sum_map_minus] at sum
  have : (r - 1) * ((rows.map fun row => row.n * riseOn row.known (row.EndsAt q)).sum - (rows.map fun row => row.n * fallOn K G (room row) (row.EndsAt q)).sum) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
  linarith

lemma LineRow.flip_legal {row : LineRow} (h : row.Legal) (hi : ∀ y, row.seen = .at y → (y : EReal) < row.r) : row.flip.Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    refine ⟨h.1, ?_, ?_⟩
    · exact (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr (hi y rfl) : -r < ((-y : ℝ) : EReal))
    · exact (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr h.2.1.le : ((-y : ℝ) : EReal) ≤ -l)
  | within a b => exact ⟨h.1, EReal.neg_le_neg_iff.mpr h.2.2.2, EReal.neg_lt_neg_iff.mpr h.2.2.1, EReal.neg_le_neg_iff.mpr h.2.1⟩

lemma LineRow.flip_ends {row : LineRow} {p : ℝ} : row.flip.EndsAt (-p) ↔ row.StartsAt p := by
  obtain ⟨seen, l, r, n⟩ := row
  unfold LineRow.EndsAt LineRow.StartsAt
  rw [EReal.coe_neg]
  have e2 : -(p : EReal) < (LineRow.mk seen l r n).flip.r ↔ l < p := EReal.neg_lt_neg_iff
  rw [e2]
  refine and_congr_left fun _ => ?_
  cases seen with
  | «at» y =>
    show ((-y : ℝ) : EReal) = -(p : EReal) ↔ (y : EReal) = p
    rw [EReal.coe_neg, neg_inj]
  | within a b => exact neg_inj

lemma LineRow.flip_known (row : LineRow) : row.flip.known = row.known := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> rfl

open Classical in
/-- **Theorem 14 (b).** Failures at known ages lie inside their windows. The rows that end at `q` before their windows do are one set, those that start at `p > q` after theirs do the other; `G = (p - q) / 2`. Each row has a `room`, at most `G / 2`, such that its window goes on for that much after `q`
(or before `p`), and each known age is at least `near` from both ends of its window. If for each of the two sets the weighted `K G room / 2` in the set add up to at least the weight of its known ages and half that of the others, no normal law with a spread up to `s0`, `K = 1 / s0 ^ 2`, is above the larger of the two sums. -/
theorem normal_ceiling_small_spreads {rows : List LineRow} (h : ∀ row ∈ rows, row.Legal) {q p s0 : ℝ} (hqp : q < p) (hs0 : 0 < s0) {room near : LineRow → ℝ}
    (hroom : ∀ row ∈ rows, 0 < room row ∧ room row ≤ (p - q) / 2 / 2 ∧ (row.EndsAt q → ((q + room row : ℝ) : EReal) ≤ row.r) ∧
      (row.StartsAt p → row.l ≤ ((p - room row : ℝ) : EReal)) ∧
      ∀ y, row.seen = .at y → 0 < near row ∧ row.l ≤ ((y - near row : ℝ) : EReal) ∧ ((y + near row : ℝ) : EReal) ≤ row.r)
    (hE : (rows.map fun row => row.n * riseOn row.known (row.EndsAt q)).sum ≤
      (rows.map fun row => row.n * fallOn (1 / s0 ^ 2) ((p - q) / 2) (room row) (row.EndsAt q)).sum)
    (hF : (rows.map fun row => row.n * riseOn row.known (row.StartsAt p)).sum ≤
      (rows.map fun row => row.n * fallOn (1 / s0 ^ 2) ((p - q) / 2) (room row) (row.StartsAt p)).sum) :
    ∀ s, 0 < s → s ≤ s0 → ∀ m, (rows.map fun row => row.logLik m s).sum ≤
      max (rows.map fun row => row.n * sideOn (1 / s0 ^ 2) ((p - q) / 2) (room row) (near row) row.known (row.EndsAt q)).sum
        (rows.map fun row => row.n * sideOn (1 / s0 ^ 2) ((p - q) / 2) (room row) (near row) row.known (row.StartsAt p)).sum := by
  intro s hs hss m
  have hG : 0 < (p - q) / 2 := by linarith
  have hK : 0 < 1 / s0 ^ 2 := by positivity
  have hk : 1 / s0 ^ 2 ≤ 1 / s ^ 2 := one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ hs.le hss 2)
  rcases le_total ((q + p) / 2) m with hm | hm
  · refine le_max_of_le_left (side_ends h hG hK (fun row hr => ?_) hE hs hk (by linarith))
    obtain ⟨a, b, c, -, d⟩ := hroom row hr
    exact ⟨a, b, c, d⟩
  · refine le_max_of_le_right ?_
    have k := side_ends (rows := rows.map LineRow.flip) (q := -p) (G := (p - q) / 2) (K := 1 / s0 ^ 2) (room := fun row => room row.flip) (near := fun row => near row.flip)
      (m := -m) (s := s) (fun row hr => by
        obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hr
        refine LineRow.flip_legal (h w hw) fun y hy => ?_
        obtain ⟨c0, -, c2⟩ := (hroom w hw).2.2.2.2 y hy
        exact lt_of_lt_of_le (EReal.coe_lt_coe_iff.mpr (by linarith)) c2) hG hK (fun row hr => by
        obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hr
        obtain ⟨a, b, -, c, d⟩ := hroom w hw
        rw [LineRow.flip_flip]
        refine ⟨a, b, fun on => ?_, fun y hy => ?_⟩
        · rw [show -p + room w = -(p - room w) by ring, EReal.coe_neg]
          exact EReal.neg_le_neg_iff.mpr (c (LineRow.flip_ends.mp on))
        · have hy' : w.seen = .at (-y) := by
            obtain ⟨seen, l, r, n⟩ := w
            cases seen with
            | «at» x => have : -x = y := by simpa [LineRow.flip] using hy
                        subst this; simp
            | within a b => simp [LineRow.flip] at hy
          obtain ⟨c0, c1, c2⟩ := d (-y) hy'
          refine ⟨c0, ?_, ?_⟩
          · rw [show y - near w = -(-y + near w) by ring, EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr c2
          · rw [show y + near w = -(-y - near w) by ring, EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr c1)
      (by simpa only [List.map_map, Function.comp_def, LineRow.flip_flip, LineRow.flip_known, LineRow.flip_ends, show ∀ w : LineRow, w.flip.n = w.n from fun _ => rfl] using hF)
      hs hk (by linarith)
    simpa only [List.map_map, Function.comp_def, LineRow.flip_flip, LineRow.flip_known, LineRow.flip_ends, show ∀ w : LineRow, w.flip.n = w.n from fun _ => rfl,
      LineRow.logLik_flip] using k

end Surpyval

#print axioms Surpyval.normal_ceiling_from_worse_rows
#print axioms Surpyval.normal_ceiling_small_spreads
