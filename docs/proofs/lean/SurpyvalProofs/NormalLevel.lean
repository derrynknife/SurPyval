import SurpyvalProofs.NormalEnds

/-!
# A ceiling for a normal law at large spreads

Theorem 15 of `docs/proofs/counting_peaks.rst`.

* `normal_ceiling_large_spreads`, part (b): for ages from 0 to 1 a sum of one number for each row (`LineRow.level`), which depends on the mean over the spread only, bounds the log-likelihood at every spread from `1 / t` up.
* `normal_drop`: rows without a known age may be left out of a ceiling. With `normal_ceiling_over_strip` (`NormalStrip.lean`) on a strip from `1 / sigma ^ 2 = 0` on, that is part (a).
-/

open Real Set Filter Topology

namespace Surpyval

/-- Rows without a known age may be left out: each adds at most 0. -/
theorem normal_drop {rows : List LineRow} (h : ∀ row ∈ rows, row.Legal) (drop : LineRow → Bool) (h0 : ∀ row ∈ rows, drop row → ∀ y, row.seen ≠ .at y) (m : ℝ) {s : ℝ}
    (hs : 0 < s) : (rows.map fun row => row.logLik m s).sum ≤ ((rows.filter fun row => !drop row).map fun row => row.logLik m s).sum := by
  induction rows with
  | nil => simp
  | cons row rows ih =>
    have h2 := ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) (fun r hr => h0 r (List.mem_cons_of_mem _ hr))
    rw [List.filter_cons]
    by_cases c : drop row
    · have := LineRow.logLik_nonpos (h row List.mem_cons_self) (h0 row List.mem_cons_self c) m hs
      simp only [c, Bool.not_true, Bool.false_eq_true, ite_false, List.map_cons, List.sum_cons]; linarith
    · simp only [c, Bool.not_false, ite_true, List.map_cons, List.sum_cons]; linarith

lemma area_le_of_bell {x y C : ℝ} (hxy : x ≤ y) (h : ∀ u ∈ Icc x y, bell u ≤ C) : area y - area x ≤ C * (y - x) := by
  have m : MonotoneOn (fun u => C * u - area u) (Icc x y) := by
    have d : ∀ u, HasDerivAt (fun u => C * u - area u) (C * 1 - bell u) u := fun u => ((hasDerivAt_id u).const_mul C).sub (hasDeriv_area u)
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun u _ => (d u).continuousAt.continuousWithinAt) (fun u _ => (d u).differentiableAt.differentiableWithinAt) fun u hu => ?_
    rw [(d u).deriv]; linarith [h u (interior_subset hu)]
  have := m ⟨le_rfl, hxy⟩ ⟨hxy, le_rfl⟩ hxy
  simp only at this; linarith

lemma area_ge_of_bell {x y C : ℝ} (hxy : x ≤ y) (h : ∀ u ∈ Icc x y, C ≤ bell u) : C * (y - x) ≤ area y - area x := by
  have m : MonotoneOn (fun u => area u - C * u) (Icc x y) := by
    have d : ∀ u, HasDerivAt (fun u => area u - C * u) (bell u - C * 1) u := fun u => (hasDeriv_area u).sub ((hasDerivAt_id u).const_mul C)
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun u _ => (d u).continuousAt.continuousWithinAt) (fun u _ => (d u).differentiableAt.differentiableWithinAt) fun u hu => ?_
    rw [(d u).deriv]; linarith [h u (interior_subset hu)]
  have := m ⟨le_rfl, hxy⟩ ⟨hxy, le_rfl⟩ hxy
  simp only at this; linarith

/-! ## The number for a row -/

/-- How far 0 is from the places `[-c, t - c]`. -/
noncomputable def away (t c : ℝ) : ℝ := max (max (-c) (c - t)) 0

open Classical in
/-- **What a row adds at most** (Theorem 15 (b)), for `c` the mean over the spread, at every spread from `1 / t` up. `area _ / allArea` is the chance of a standard normal, `hazN` its hazard, and `1 / allArea` its density at 0. For a window shut at both ends
there is one number for `|c| ≤ Z` and another beyond. -/
noncomputable def LineRow.level (t Z c : ℝ) (row : LineRow) : ℝ :=
  if row.l = ⊥ then
    if row.r = ⊤ then
      match row.seen with
      | .at _ => log (t * (1 / allArea)) - away t c ^ 2 / 2
      | .within a b => if a = ⊥ then log (areaE (std (c / t) (1 / t) b) / allArea) else if b = ⊤ then log (area c / allArea) else
          log (t * (b.toReal - a.toReal) * (1 / allArea)) - away t c ^ 2 / 2
    else
      match row.seen with
      | .at _ => log (t * hazN c)
      | .within a _ => if a = ⊥ then 0 else log (t * (row.r.toReal - a.toReal) * hazN c)
  else
    if row.r = ⊤ then
      match row.seen with
      | .at _ => log (t * hazN (t - c))
      | .within _ b => if b = ⊤ then 0 else log (t * (b.toReal - row.l.toReal) * hazN (t - c))
    else
      match row.seen with
      | .at _ => if |c| ≤ Z then log (1 / (row.r.toReal - row.l.toReal)) + (t * Z + t ^ 2) * (row.r.toReal - row.l.toReal) else log (1 / (row.r.toReal - row.l.toReal) + t * |c| + t ^ 2)
      | .within a b => if |c| ≤ Z then log ((b.toReal - a.toReal) / (row.r.toReal - row.l.toReal)) + (t * Z + t ^ 2) * (row.r.toReal - row.l.toReal) else 0

/-- The ends that are there are from 0 to 1. -/
def LineRow.InUnit (row : LineRow) : Prop := ∀ x : ℝ, (x : EReal) = row.l ∨ (x : EReal) = row.r ∨ (x : EReal) = row.starts ∨ (x : EReal) = row.stops → x ∈ Icc 0 1

section OneRow

variable {t c m s : ℝ}

/-- The places. -/
lemma place_eq (m s x : ℝ) : (x - m) / s = 1 / s * x - m / s := by ring

lemma bell_away {u x : ℝ} (hu : 0 ≤ u) (hut : u ≤ t) (hx : x ∈ Icc (0:ℝ) 1) (c : ℝ) : bell (u * x - c) ≤ exp (-(away t c ^ 2 / 2)) := by
  unfold bell
  refine exp_le_exp.mpr ?_
  have h1 : 0 ≤ u * x := mul_nonneg hu hx.1
  have h2 : u * x ≤ t := (mul_le_of_le_one_right hu hx.2).trans hut
  have k : away t c ≤ |u * x - c| := by
    unfold away
    refine max_le (max_le ?_ ?_) (abs_nonneg _)
    · exact le_trans (by linarith) (le_abs_self _)
    · exact le_trans (by linarith) (neg_le_abs _)
  have := pow_le_pow_left₀ (le_max_right _ _ : 0 ≤ away t c) k 2
  rw [sq_abs] at this
  change away t c ^ 2 ≤ _ at this
  linarith

/-- How fast the density can change with the age. -/
lemma bell_moves {u x y : ℝ} (hu : 0 ≤ u) (hut : u ≤ t) (hx : x ∈ Icc (0:ℝ) 1) (hy : y ∈ Icc (0:ℝ) 1) (c : ℝ) :
    bell (u * x - c) ≤ exp ((t * |c| + t ^ 2) * |x - y|) * bell (u * y - c) := by
  unfold bell
  rw [← exp_add]
  refine exp_le_exp.mpr ?_
  have e : -(u * x - c) ^ 2 / 2 - -(u * y - c) ^ 2 / 2 = (x - y) * (u * (c - u * ((x + y) / 2))) := by ring
  have b1 : |c - u * ((x + y) / 2)| ≤ |c| + t := by
    refine (abs_sub _ _).trans (add_le_add le_rfl ?_)
    have h0 : 0 ≤ (x + y) / 2 := by linarith [hx.1, hy.1]
    rw [abs_of_nonneg (mul_nonneg hu h0)]
    exact (mul_le_of_le_one_right hu (by linarith [hx.2, hy.2])).trans hut
  have b2 : |u * (c - u * ((x + y) / 2))| ≤ t * |c| + t ^ 2 := by
    rw [abs_mul, abs_of_nonneg hu]
    calc u * |c - u * ((x + y) / 2)| ≤ t * (|c| + t) := mul_le_mul hut b1 (abs_nonneg _) (hu.trans hut)
      _ = _ := by ring
  have : (x - y) * (u * (c - u * ((x + y) / 2))) ≤ (t * |c| + t ^ 2) * |x - y| := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right b2 (abs_nonneg _)
  linarith

lemma one_sub_exp_ge {x : ℝ} (hx : 0 ≤ x) : x / (1 + x) ≤ 1 - exp (-x) := by
  have h : exp (-x) ≤ 1 / (1 + x) := by
    rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by linarith) (by linarith [add_one_le_exp x])
  have : x / (1 + x) = 1 - 1 / (1 + x) := by field_simp; ring
  linarith

/-- The area on one side of a place, if the bell falls away from it no faster than by the rate `v`. -/
lemma area_side {z f v D : ℝ} (hv : 0 < v) (hD : 0 ≤ D) (hf : 0 ≤ f) (h : ∀ d ∈ Icc 0 D, f * exp (-(v * d)) ≤ bell (z + d)) : f * (D / (1 + v * D)) ≤ area (z + D) - area z := by
  have d : ∀ d : ℝ, HasDerivAt (fun d => area (z + d) - f * ((1 - exp (-(v * d))) / v)) (bell (z + d) - f * exp (-(v * d))) d := fun d => by
    have h1 : HasDerivAt (fun d => area (z + d)) (bell (z + d)) d := (hasDeriv_area (z + d)).comp_const_add z d
    have h2 : HasDerivAt (fun d : ℝ => f * ((1 - exp (-(v * d))) / v)) (f * exp (-(v * d))) d := by
      refine (((((hasDerivAt_id d).const_mul v).neg.exp.const_sub 1).div_const v).const_mul f).congr_deriv ?_
      simp only [id, Pi.neg_apply]; field_simp
    exact h1.sub h2
  have m : MonotoneOn (fun d => area (z + d) - f * ((1 - exp (-(v * d))) / v)) (Icc 0 D) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun u _ => (d u).continuousAt.continuousWithinAt) (fun u _ => (d u).differentiableAt.differentiableWithinAt) fun u hu => ?_
    rw [(d u).deriv]; linarith [h u (interior_subset hu)]
  have k := m ⟨le_rfl, hD⟩ ⟨hD, le_rfl⟩ hD
  simp only [mul_zero, neg_zero, exp_zero, sub_self, zero_div, add_zero, sub_zero] at k
  have q := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (one_sub_exp_ge (mul_nonneg hv.le hD)) hv.le) hf
  have e : v * D / (1 + v * D) / v = D / (1 + v * D) := by field_simp
  rw [e] at q; linarith

/-- A shut window, a known age, anywhere. -/
lemma shut_known {u l r y : ℝ} (hu : 0 < u) (hut : u ≤ t) (hl : 0 ≤ l) (hr : r ≤ 1) (hly : l ≤ y) (hyr : y ≤ r) (hlr : l < r) (c : ℝ) :
    u * bell (u * y - c) ≤ (1 / (r - l) + t * |c| + t ^ 2) * (area (u * r - c) - area (u * l - c)) := by
  have ht : 0 < t := hu.trans_le hut
  set v := t * |c| + t ^ 2 with hv
  have v0 : 0 < v := by positivity
  have hy : y ∈ Icc (0:ℝ) 1 := ⟨hl.trans hly, hyr.trans hr⟩
  have B0 := bell_pos (u * y - c)
  -- on the scale of the places the rate is `v / u`
  have right := area_side (z := u * y - c) (f := bell (u * y - c)) (v := v / u) (D := u * (r - y)) (by positivity) (mul_nonneg hu.le (by linarith)) B0.le fun d hd => by
    have hx : y + d / u ∈ Icc (0:ℝ) 1 := by
      have h1 : d / u ≤ r - y := by rw [div_le_iff₀ hu]; linarith [hd.2]
      exact ⟨by linarith [hy.1, div_nonneg hd.1 hu.le], by linarith⟩
    have k := bell_moves hu.le hut hy hx c
    rw [show y - (y + d / u) = -(d / u) by ring, abs_neg, abs_of_nonneg (div_nonneg hd.1 hu.le), show u * (y + d / u) - c = u * y - c + d by field_simp; ring] at k
    rw [show v / u * d = v * (d / u) by ring, exp_neg]
    rw [← div_eq_mul_inv, div_le_iff₀ (exp_pos _)]; linarith
  have left := area_side (z := -(u * y - c)) (f := bell (u * y - c)) (v := v / u) (D := u * (y - l)) (by positivity) (mul_nonneg hu.le (by linarith)) B0.le fun d hd => by
    have hx : y - d / u ∈ Icc (0:ℝ) 1 := by
      have h1 : d / u ≤ y - l := by rw [div_le_iff₀ hu]; linarith [hd.2]
      exact ⟨by linarith, by linarith [hy.2, div_nonneg hd.1 hu.le]⟩
    have k := bell_moves hu.le hut hy hx c
    rw [show y - (y - d / u) = d / u by ring, abs_of_nonneg (div_nonneg hd.1 hu.le), show u * (y - d / u) - c = -(-(u * y - c) + d) by field_simp; ring, bell_neg (-(u * y - c) + d)] at k
    rw [show v / u * d = v * (d / u) by ring, exp_neg]
    rw [← div_eq_mul_inv, div_le_iff₀ (exp_pos _)]; linarith
  rw [show u * y - c + u * (r - y) = u * r - c by ring, show v / u * (u * (r - y)) = v * (r - y) by field_simp] at right
  rw [show -(u * y - c) + u * (y - l) = -(u * l - c) by ring, area_neg, area_neg, show v / u * (u * (y - l)) = v * (y - l) by field_simp] at left
  have a0 : 0 ≤ r - y := by linarith
  have b0 : 0 ≤ y - l := by linarith
  have L0 : 0 < r - l := by linarith
  have mono : ∀ x : ℝ, 0 ≤ x → x ≤ r - l → x / (1 + v * (r - l)) ≤ x / (1 + v * x) := fun x h0 h1 =>
    div_le_div_of_nonneg_left h0 (by positivity) (by nlinarith)
  have s1 := mono _ a0 (by linarith)
  have s2 := mono _ b0 (by linarith)
  have total : u * bell (u * y - c) * ((r - l) / (1 + v * (r - l))) ≤ area (u * r - c) - area (u * l - c) := by
    have e1 : bell (u * y - c) * (u * (r - y) / (1 + v * (r - y))) = u * bell (u * y - c) * ((r - y) / (1 + v * (r - y))) := by ring
    have e2 : bell (u * y - c) * (u * (y - l) / (1 + v * (y - l))) = u * bell (u * y - c) * ((y - l) / (1 + v * (y - l))) := by ring
    rw [e1] at right
    rw [e2] at left
    have p := mul_pos hu B0
    have q1 := mul_le_mul_of_nonneg_left s1 p.le
    have q2 := mul_le_mul_of_nonneg_left s2 p.le
    have e3 : (r - l) / (1 + v * (r - l)) = (r - y) / (1 + v * (r - l)) + (y - l) / (1 + v * (r - l)) := by rw [← add_div]; congr 1; ring
    rw [e3, mul_add]; linarith
  have e : (1 / (r - l) + t * |c| + t ^ 2) = (1 + v * (r - l)) / (r - l) := by rw [hv]; field_simp; ring
  have den : 0 < 1 + v * (r - l) := by positivity
  rw [e]
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left total (by positivity))
  field_simp

/-- A shut window, near: the density and the area of a range against the area of the window. -/
lemma shut_near {u l r x C : ℝ} (hu : 0 < u) (hut : u ≤ t) (hl : 0 ≤ l) (hr : r ≤ 1) (hlr : l < r) (hx : x ∈ Icc l r) (hC : t * |c| + t ^ 2 ≤ C) :
    u * (r - l) * bell (u * x - c) ≤ exp (C * (r - l)) * (area (u * r - c) - area (u * l - c)) := by
  have hx' : x ∈ Icc (0:ℝ) 1 := ⟨hl.trans hx.1, hx.2.trans hr⟩
  have g := area_ge_of_bell (x := u * l - c) (y := u * r - c) (C := bell (u * x - c) / exp (C * (r - l))) (by nlinarith) fun z hz => by
    have hy : (z + c) / u ∈ Icc l r := ⟨by rw [le_div_iff₀ hu]; linarith [hz.1], by rw [div_le_iff₀ hu]; linarith [hz.2]⟩
    have k := bell_moves hu.le hut hx' ⟨hl.trans hy.1, hy.2.trans hr⟩ c
    rw [show u * ((z + c) / u) - c = z by field_simp; ring] at k
    rw [div_le_iff₀ (exp_pos _), mul_comm (bell z)]
    refine k.trans (mul_le_mul_of_nonneg_right (exp_le_exp.mpr ?_) (bell_pos _).le)
    have : |x - (z + c) / u| ≤ r - l := abs_le.mpr ⟨by linarith [hx.1, hy.2], by linarith [hx.2, hy.1]⟩
    have n0 : 0 ≤ t * |c| + t ^ 2 := add_nonneg (mul_nonneg (hu.le.trans hut) (abs_nonneg _)) (sq_nonneg _)
    exact mul_le_mul hC this (abs_nonneg _) (n0.trans hC)
  rw [show u * r - c - (u * l - c) = u * (r - l) by ring, div_mul_eq_mul_div, div_le_iff₀ (exp_pos _)] at g
  linarith

end OneRow

/-! ## Each kind of row -/

section Kinds

variable {t m s : ℝ}

lemma area_at (m s x : ℝ) : areaE (std m s x) = area (1 / s * x - m / s) := by rw [std_coe, areaE_coe, place_eq]

lemma tail_at (z : ℝ) : allArea - area z = area (-z) := by rw [area_neg]

/-- The log of a quotient of two chances, or of a density and a chance. -/
lemma log_quot {A B C : ℝ} (hA : 0 < A) (hB : 0 < B) (h : A ≤ C * B) : log A - log B ≤ log C := by
  rw [← log_div hA.ne' hB.ne']
  exact log_le_log (div_pos hA hB) ((div_le_iff₀ hB).mpr h)

lemma dens_at (hs : 0 < s) (y : ℝ) : normalDens m s y = 1 / s * bell (1 / s * y - m / s) / allArea := by
  unfold normalDens; rw [place_eq]; field_simp

/-- Without a window. -/
lemma amid_known (hs : 0 < s) (hst : 1 / s ≤ t) {y : ℝ} (hy : y ∈ Icc (0:ℝ) 1) : log (normalDens m s y) ≤ log (t * (1 / allArea)) - away t (m / s) ^ 2 / 2 := by
  have hu : 0 < 1 / s := by positivity
  have hA := allArea_pos
  have ht := hu.trans_le hst
  have e : log (t * (1 / allArea)) - away t (m / s) ^ 2 / 2 = log (t * (1 / allArea) * exp (-(away t (m / s) ^ 2 / 2))) := by
    rw [log_mul (by positivity) (exp_pos _).ne', log_exp]; ring
  rw [e]
  refine log_le_log (normalDens_pos hs y) ?_
  rw [dens_at hs]
  have k := mul_le_mul hst (bell_away hu.le hst hy (m / s)) (bell_pos _).le ht.le
  exact (div_le_div_of_nonneg_right k hA.le).trans (le_of_eq (by ring))

lemma amid_range (hs : 0 < s) (hst : 1 / s ≤ t) {a b : ℝ} (hab : a < b) (ha : a ∈ Icc (0:ℝ) 1) (hb : b ∈ Icc (0:ℝ) 1) :
    log (normalChance m s a b) ≤ log (t * (b - a) * (1 / allArea)) - away t (m / s) ^ 2 / 2 := by
  have hu : 0 < 1 / s := by positivity
  have hA := allArea_pos
  have ht := hu.trans_le hst
  have w : 0 < b - a := by linarith
  have e : log (t * (b - a) * (1 / allArea)) - away t (m / s) ^ 2 / 2 = log (t * (b - a) * (1 / allArea) * exp (-(away t (m / s) ^ 2 / 2))) := by
    rw [log_mul (by positivity) (exp_pos _).ne', log_exp]; ring
  rw [e]
  refine log_le_log (normalChance_pos hs (EReal.coe_lt_coe_iff.mpr hab)) ?_
  unfold normalChance
  rw [area_at, area_at]
  have k := area_le_of_bell (x := 1 / s * a - m / s) (y := 1 / s * b - m / s) (C := exp (-(away t (m / s) ^ 2 / 2))) (by nlinarith) fun z hz => by
    have hx : (z + m / s) / (1 / s) ∈ Icc (0:ℝ) 1 := by
      constructor
      · rw [le_div_iff₀ hu]; nlinarith [hz.1, ha.1]
      · rw [div_le_iff₀ hu]; nlinarith [hz.2, hb.2]
    have := bell_away hu.le hst hx (m / s)
    rwa [mul_div_cancel₀ _ hu.ne', add_sub_cancel_right] at this
  have k2 := mul_le_mul_of_nonneg_right hst (mul_nonneg (exp_pos (-(away t (m / s) ^ 2 / 2))).le w.le)
  have k3 : area (1 / s * b - m / s) - area (1 / s * a - m / s) ≤ t * (exp (-(away t (m / s) ^ 2 / 2)) * (b - a)) := by linarith
  exact (div_le_div_of_nonneg_right k3 hA.le).trans (le_of_eq (by ring))

/-- After the start of a window without an end. -/
lemma after_known (hs : 0 < s) (hst : 1 / s ≤ t) {l y : ℝ} (hy : y ∈ Icc (0:ℝ) 1) (hly : l < y) :
    log (normalDens m s y) - log (normalChance m s l ⊤) ≤ log (t * hazN (t - m / s)) := by
  have hu : 0 < 1 / s := by positivity
  have hA := allArea_pos
  refine log_quot (normalDens_pos hs y) (normalChance_pos hs (EReal.coe_lt_top l)) ?_
  rw [dens_at hs]
  unfold normalChance
  rw [area_at, std_top, areaE_top]
  set z := 1 / s * y - m / s with hz
  have m1 : area (1 / s * l - m / s) ≤ area z := area_mono (by rw [hz]; nlinarith)
  have h1 : bell z = hazN z * (allArea - area z) := by unfold hazN tailN; rw [div_mul_cancel₀ _ (sub_pos.mpr (area_lt_all z)).ne']
  have h2 : hazN z ≤ hazN (t - m / s) := hazN_mono.monotone (by
    have : 1 / s * y ≤ t := (mul_le_of_le_one_right hu.le hy.2).trans hst
    rw [hz]; linarith)
  have T0 : 0 < allArea - area z := sub_pos.mpr (area_lt_all z)
  have k1 : bell z ≤ hazN (t - m / s) * (allArea - area (1 / s * l - m / s)) := by
    rw [h1]; exact mul_le_mul h2 (by linarith) T0.le (hazN_pos _).le
  have k2 := mul_le_mul hst k1 (bell_pos z).le (hu.le.trans hst)
  exact (div_le_div_of_nonneg_right k2 hA.le).trans (le_of_eq (by ring))

lemma after_range (hs : 0 < s) (hst : 1 / s ≤ t) {l a q : ℝ} (hq : q ∈ Icc (0:ℝ) 1) (hla : l ≤ a) (haq : a < q) :
    log (normalChance m s a q) - log (normalChance m s l ⊤) ≤ log (t * (q - l) * hazN (t - m / s)) := by
  have hu : 0 < 1 / s := by positivity
  have hA := allArea_pos
  refine log_quot (normalChance_pos hs (EReal.coe_lt_coe_iff.mpr haq)) (normalChance_pos hs (EReal.coe_lt_top l)) ?_
  unfold normalChance
  rw [area_at, area_at, area_at, std_top, areaE_top]
  have ma : area (1 / s * l - m / s) ≤ area (1 / s * a - m / s) := area_mono (by nlinarith)
  have T0 : 0 < allArea - area (1 / s * l - m / s) := sub_pos.mpr (area_lt_all _)
  have k := area_le_of_bell (x := 1 / s * l - m / s) (y := 1 / s * q - m / s) (C := hazN (t - m / s) * (allArea - area (1 / s * l - m / s))) (by nlinarith) fun z hz => by
    have h1 : bell z = hazN z * (allArea - area z) := by unfold hazN tailN; rw [div_mul_cancel₀ _ (sub_pos.mpr (area_lt_all z)).ne']
    have h2 : hazN z ≤ hazN (t - m / s) := hazN_mono.monotone (by
      have : 1 / s * q ≤ t := (mul_le_of_le_one_right hu.le hq.2).trans hst
      linarith [hz.2])
    rw [h1]
    exact mul_le_mul h2 (by linarith [area_mono hz.1]) (sub_pos.mpr (area_lt_all z)).le (hazN_pos _).le
  have w : 0 ≤ q - l := by linarith
  have k2 := mul_le_mul_of_nonneg_right hst (mul_nonneg (mul_nonneg (hazN_pos (t - m / s)).le T0.le) w)
  have k3 : area (1 / s * q - m / s) - area (1 / s * a - m / s) ≤ t * (hazN (t - m / s) * (allArea - area (1 / s * l - m / s)) * (q - l)) := by linarith
  exact (div_le_div_of_nonneg_right k3 hA.le).trans (le_of_eq (by ring))

/-- Before the end of a window without a start. -/
lemma before_known (hs : 0 < s) (hst : 1 / s ≤ t) {y r : ℝ} (hy : y ∈ Icc (0:ℝ) 1) (hyr : y ≤ r) :
    log (normalDens m s y) - log (normalChance m s ⊥ r) ≤ log (t * hazN (m / s)) := by
  have hu : 0 < 1 / s := by positivity
  have hA := allArea_pos
  refine log_quot (normalDens_pos hs y) (normalChance_pos hs (EReal.bot_lt_coe r)) ?_
  rw [dens_at hs]
  unfold normalChance
  rw [area_at, std_bot, areaE_bot, sub_zero]
  set z := 1 / s * y - m / s with hz
  have m1 : area z ≤ area (1 / s * r - m / s) := area_mono (by rw [hz]; nlinarith)
  have h1 : bell z = hazN (-z) * area z := by unfold hazN; rw [← area_eq_tail, bell_neg, div_mul_cancel₀ _ (area_pos z).ne']
  have h2 : hazN (-z) ≤ hazN (m / s) := hazN_mono.monotone (by rw [hz]; linarith [mul_nonneg hu.le hy.1])
  have k1 : bell z ≤ hazN (m / s) * area (1 / s * r - m / s) := by
    rw [h1]; exact mul_le_mul h2 m1 (area_pos z).le (hazN_pos _).le
  have k2 := mul_le_mul hst k1 (bell_pos z).le (hu.le.trans hst)
  exact (div_le_div_of_nonneg_right k2 hA.le).trans (le_of_eq (by ring))

lemma before_range (hs : 0 < s) (hst : 1 / s ≤ t) {p b r : ℝ} (hp : p ∈ Icc (0:ℝ) 1) (hpb : p < b) (hbr : b ≤ r) :
    log (normalChance m s p b) - log (normalChance m s ⊥ r) ≤ log (t * (r - p) * hazN (m / s)) := by
  have hu : 0 < 1 / s := by positivity
  have hA := allArea_pos
  refine log_quot (normalChance_pos hs (EReal.coe_lt_coe_iff.mpr hpb)) (normalChance_pos hs (EReal.bot_lt_coe r)) ?_
  unfold normalChance
  rw [area_at, area_at, area_at, std_bot, areaE_bot, sub_zero]
  have mb : area (1 / s * b - m / s) ≤ area (1 / s * r - m / s) := area_mono (by nlinarith)
  have T0 := area_pos (1 / s * r - m / s)
  have k := area_le_of_bell (x := 1 / s * p - m / s) (y := 1 / s * r - m / s) (C := hazN (m / s) * area (1 / s * r - m / s)) (by nlinarith) fun z hz => by
    have h1 : bell z = hazN (-z) * area z := by unfold hazN; rw [← area_eq_tail, bell_neg, div_mul_cancel₀ _ (area_pos z).ne']
    have h2 : hazN (-z) ≤ hazN (m / s) := hazN_mono.monotone (by linarith [hz.1, mul_nonneg hu.le hp.1])
    rw [h1]
    exact mul_le_mul h2 (area_mono hz.2) (area_pos z).le (hazN_pos _).le
  have w : 0 ≤ r - p := by linarith
  have k2 := mul_le_mul_of_nonneg_right hst (mul_nonneg (mul_nonneg (hazN_pos (m / s)).le T0.le) w)
  have k3 : area (1 / s * b - m / s) - area (1 / s * p - m / s) ≤ t * (hazN (m / s) * area (1 / s * r - m / s) * (r - p)) := by linarith
  exact (div_le_div_of_nonneg_right k3 hA.le).trans (le_of_eq (by ring))

lemma log_share {w L C : ℝ} (hw : 0 < w) (hL : 0 < L) : log (w / L) + C * L = log (w / L * exp (C * L)) := by
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp]

/-- A window shut at both ends. -/
lemma shut_known_near (hs : 0 < s) (hst : 1 / s ≤ t) {l r y Z : ℝ} (hl : 0 ≤ l) (hr : r ≤ 1) (hly : l < y) (hyr : y ≤ r) (hc : |m / s| ≤ Z) :
    log (normalDens m s y) - log (normalChance m s l r) ≤ log (1 / (r - l)) + (t * Z + t ^ 2) * (r - l) := by
  have hu : 0 < 1 / s := by positivity
  have hA := allArea_pos
  have L0 : 0 < r - l := by linarith
  rw [log_share one_pos L0]
  refine log_quot (normalDens_pos hs y) (normalChance_pos hs (EReal.coe_lt_coe_iff.mpr (by linarith))) ?_
  rw [dens_at hs]
  unfold normalChance
  rw [area_at, area_at]
  have k := shut_near (c := m / s) (C := t * Z + t ^ 2) hu hst hl hr (by linarith) (x := y) ⟨hly.le, hyr⟩ (by nlinarith [mul_le_mul_of_nonneg_left hc (hu.le.trans hst)])
  have k' := mul_le_mul_of_nonneg_left k (show 0 ≤ 1 / (r - l) / allArea by positivity)
  refine le_trans (le_of_eq ?_) (k'.trans (le_of_eq (by ring)))
  field_simp

lemma shut_known_far (hs : 0 < s) (hst : 1 / s ≤ t) {l r y : ℝ} (hl : 0 ≤ l) (hr : r ≤ 1) (hly : l < y) (hyr : y ≤ r) :
    log (normalDens m s y) - log (normalChance m s l r) ≤ log (1 / (r - l) + t * |m / s| + t ^ 2) := by
  refine log_quot (normalDens_pos hs y) (normalChance_pos hs (EReal.coe_lt_coe_iff.mpr (by linarith))) ?_
  rw [dens_at hs]
  unfold normalChance
  rw [area_at, area_at]
  have k := shut_known (by positivity) hst hl hr hly.le hyr (by linarith) (m / s)
  exact (div_le_div_of_nonneg_right k allArea_pos.le).trans (le_of_eq (by ring))

lemma shut_range_near (hs : 0 < s) (hst : 1 / s ≤ t) {l a b r Z : ℝ} (hl : 0 ≤ l) (hr : r ≤ 1) (hla : l ≤ a) (hab : a < b) (hbr : b ≤ r) (hc : |m / s| ≤ Z) :
    log (normalChance m s a b) - log (normalChance m s l r) ≤ log ((b - a) / (r - l)) + (t * Z + t ^ 2) * (r - l) := by
  have hu : 0 < 1 / s := by positivity
  have hA := allArea_pos
  have L0 : 0 < r - l := by linarith
  have w0 : 0 < b - a := by linarith
  rw [log_share w0 L0]
  refine log_quot (normalChance_pos hs (EReal.coe_lt_coe_iff.mpr hab)) (normalChance_pos hs (EReal.coe_lt_coe_iff.mpr (by linarith))) ?_
  unfold normalChance
  rw [area_at, area_at, area_at, area_at]
  set W := area (1 / s * r - m / s) - area (1 / s * l - m / s) with hW
  have k := area_le_of_bell (x := 1 / s * a - m / s) (y := 1 / s * b - m / s) (C := exp ((t * Z + t ^ 2) * (r - l)) * W / (1 / s * (r - l))) (by nlinarith) fun z hz => by
    have hy : (z + m / s) / (1 / s) ∈ Icc l r := by
      constructor
      · rw [le_div_iff₀ hu]; nlinarith [hz.1]
      · rw [div_le_iff₀ hu]; nlinarith [hz.2]
    have k := shut_near (c := m / s) (C := t * Z + t ^ 2) hu hst hl hr (by linarith) hy (by nlinarith [mul_le_mul_of_nonneg_left hc (hu.le.trans hst)])
    rw [mul_div_cancel₀ _ hu.ne', add_sub_cancel_right] at k
    rw [le_div_iff₀ (by positivity)]; linarith
  refine (div_le_div_of_nonneg_right k hA.le).trans (le_of_eq ?_)
  field_simp; ring

end Kinds

/-- One row. -/
lemma row_level {row : LineRow} (h : row.Legal) (hu : row.InUnit) {t m s : ℝ} (hs : 0 < s) (hst : 1 / s ≤ t) (Z : ℝ) :
    row.logLik m s ≤ row.n * row.level t Z (m / s) := by
  have hA := allArea_pos
  have u0 : 0 < 1 / s := by positivity
  have t0 : 0 < t := u0.trans_le hst
  have low := fun hr => LineRow.logLik_nonpos h hr m hs
  have w := LineRow.window h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn' : 0 < n := hn
  have hl : ∀ x : ℝ, (x : EReal) = l → x ∈ Icc (0:ℝ) 1 := fun x hx => hu x (Or.inl hx)
  have hr : ∀ x : ℝ, (x : EReal) = r → x ∈ Icc (0:ℝ) 1 := fun x hx => hu x (Or.inr (Or.inl hx))
  -- without a window the window is certain
  have all : log (normalChance m s ⊥ ⊤) = 0 := by rw [normalChance_all, log_one]
  cases seen with
  | «at» y =>
    have hy : y ∈ Icc (0:ℝ) 1 := hu y (Or.inr (Or.inr (Or.inl rfl)))
    refine mul_le_mul_of_nonneg_left ?_ hn'.le
    show log (normalDens m s y) - log (normalChance m s l r) ≤ _
    induction l with
    | top => exact absurd w not_top_lt
    | bot =>
      induction r with
      | bot => exact absurd w (lt_irrefl _)
      | top => simp only [LineRow.level, ite_true]; rw [all, sub_zero]; exact amid_known hs hst hy
      | coe r =>
        simp only [LineRow.level, ite_true, EReal.coe_ne_top, ite_false]
        exact before_known hs hst hy (EReal.coe_le_coe_iff.mp h.2)
    | coe l =>
      have h1 : l < y := EReal.coe_lt_coe_iff.mp h.1
      induction r with
      | bot => exact absurd w not_lt_bot
      | top => simp only [LineRow.level, EReal.coe_ne_bot, ite_false, ite_true]; exact after_known hs hst hy h1
      | coe r =>
        have h2 : y ≤ r := EReal.coe_le_coe_iff.mp h.2
        simp only [LineRow.level, EReal.coe_ne_bot, EReal.coe_ne_top, ite_false, EReal.toReal_coe]
        split_ifs with hc
        · exact shut_known_near hs hst (hl l rfl).1 (hr r rfl).2 h1 h2 hc
        · exact shut_known_far hs hst (hl l rfl).1 (hr r rfl).2 h1 h2
  | within a b =>
    obtain ⟨h1, h2, h3⟩ := h
    have low : n * (log (normalChance m s a b) - log (normalChance m s l r)) ≤ n * 0 := by rw [mul_zero]; exact low fun y hy => by simp at hy
    have ha : ∀ x : ℝ, (x : EReal) = a → x ∈ Icc (0:ℝ) 1 := fun x hx => hu x (Or.inr (Or.inr (Or.inl hx)))
    have hb : ∀ x : ℝ, (x : EReal) = b → x ∈ Icc (0:ℝ) 1 := fun x hx => hu x (Or.inr (Or.inr (Or.inr hx)))
    show n * (log (normalChance m s a b) - log (normalChance m s l r)) ≤ _
    induction l with
    | top => exact absurd w not_top_lt
    | bot =>
      induction r with
      | bot => exact absurd w (lt_irrefl _)
      | top =>
        simp only [LineRow.level, ite_true]
        refine mul_le_mul_of_nonneg_left ?_ hn'.le
        rw [all, sub_zero]
        induction a with
        | top => exact absurd h2 not_top_lt
        | bot =>
          simp only [ite_true]
          refine log_le_log (normalChance_pos hs h2) ?_
          unfold normalChance
          rw [std_bot, areaE_bot, sub_zero]
          refine div_le_div_of_nonneg_right ?_ hA.le
          induction b with
          | bot => exact absurd h2 (lt_irrefl _)
          | top => simp
          | coe b =>
            rw [std_coe, std_coe, areaE_coe, areaE_coe]
            refine area_mono ?_
            have : (b - m / s / t) / (1 / t) = t * b - m / s := by field_simp
            rw [this, place_eq]
            linarith [mul_le_mul_of_nonneg_right hst (hb b rfl).1]
        | coe a =>
          simp only [EReal.coe_ne_bot, ite_false]
          induction b with
          | bot => exact absurd h2 not_lt_bot
          | top =>
            simp only [ite_true]
            refine log_le_log (normalChance_pos hs h2) ?_
            unfold normalChance
            rw [std_top, areaE_top, area_at, tail_at]
            exact div_le_div_of_nonneg_right (area_mono (by linarith [mul_nonneg u0.le (ha a rfl).1])) hA.le
          | coe b =>
            simp only [EReal.coe_ne_top, ite_false, EReal.toReal_coe]
            exact amid_range hs hst (EReal.coe_lt_coe_iff.mp h2) (ha a rfl) (hb b rfl)
      | coe r =>
        simp only [LineRow.level, ite_true, EReal.coe_ne_top, ite_false, EReal.toReal_coe]
        split_ifs with ca
        · exact low
        · refine mul_le_mul_of_nonneg_left ?_ hn'.le
          induction a with
          | top => exact absurd h2 not_top_lt
          | bot => exact absurd rfl ca
          | coe a =>
            induction b with
            | bot => exact absurd h2 not_lt_bot
            | top => exact absurd (h3.trans_lt (EReal.coe_lt_top r)) (lt_irrefl _)
            | coe b => exact before_range hs hst (ha a rfl) (EReal.coe_lt_coe_iff.mp h2) (EReal.coe_le_coe_iff.mp h3)
    | coe l =>
      induction a with
      | top => exact absurd h2 not_top_lt
      | bot => exact absurd (lt_of_lt_of_le (EReal.bot_lt_coe l) h1) (lt_irrefl _)
      | coe a =>
        have la : l ≤ a := EReal.coe_le_coe_iff.mp h1
        induction r with
        | bot => exact absurd w not_lt_bot
        | top =>
          simp only [LineRow.level, EReal.coe_ne_bot, ite_false, ite_true, EReal.toReal_coe]
          split_ifs with cb
          · exact low
          · refine mul_le_mul_of_nonneg_left ?_ hn'.le
            induction b with
            | bot => exact absurd h2 not_lt_bot
            | top => exact absurd rfl cb
            | coe b => exact after_range hs hst (hb b rfl) la (EReal.coe_lt_coe_iff.mp h2)
        | coe r =>
          simp only [LineRow.level, EReal.coe_ne_bot, EReal.coe_ne_top, ite_false, EReal.toReal_coe]
          split_ifs with hc
          · refine mul_le_mul_of_nonneg_left ?_ hn'.le
            induction b with
            | bot => exact absurd h2 not_lt_bot
            | top => exact absurd (h3.trans_lt (EReal.coe_lt_top r)) (lt_irrefl _)
            | coe b => exact shut_range_near hs hst (hl l rfl).1 (hr r rfl).2 la (EReal.coe_lt_coe_iff.mp h2) (EReal.coe_le_coe_iff.mp h3) hc
          · exact low

/-- **Theorem 15 (b).** The ends that are there lie from 0 to 1. If the sum of the numbers `LineRow.level` is at most `v` at every place `c`, then no normal law with a spread from `1 / t` up is above `v`, whatever its mean. -/
theorem normal_ceiling_large_spreads {rows : List LineRow} (h : ∀ row ∈ rows, row.Legal) (hu : ∀ row ∈ rows, row.InUnit) {t Z v : ℝ}
    (hv : ∀ c, (rows.map fun row => row.n * row.level t Z c).sum ≤ v) {s : ℝ} (hs : 0 < s) (hst : 1 / s ≤ t) (m : ℝ) :
    (rows.map fun row => row.logLik m s).sum ≤ v :=
  (List.sum_le_sum fun row hrow => row_level (h row hrow) (hu row hrow) hs hst Z).trans (hv (m / s))

end Surpyval

#print axioms Surpyval.normal_ceiling_large_spreads
#print axioms Surpyval.normal_drop
