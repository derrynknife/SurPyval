import SurpyvalProofs.UnitsCount

/-!
# The 200 units at steep shapes

For shapes from 2.8 on, the cumulative hazards at the ages 150, 250 and 600 are so large that the units found failed by then, or seen up to then, add next to nothing to the slopes. `far_slope` and its companions leave them out, to within `1 / 10 ^ 8`.
What stays are numbers that interval arithmetic can work with. And the two ends: `steep_end` (no flat point for a shape from 5.5 on) and `small_end` (none up to 1/100).
-/

open Real Set Filter Topology

set_option linter.unusedVariables false

namespace Surpyval

/-- `units1` and `units2` without the ages 150, 250 and 600. -/
noncomputable def nears1 (z2 z5 z10 z30 d2 d5 d10 d30 : ℝ) : ℝ :=
  -84 * d5 - 30 * d10 + 102 * d2 + 2 * (cutOne z5 * d5) + 24 * (cutOne z10 * d10) - 20 * (cutOne z30 * d30)
noncomputable def nears2 (z2 z5 z10 z30 c2 c5 c10 c30 d2 d5 d10 d30 e2 e5 e10 e30 : ℝ) : ℝ :=
  -84 * e5 - 30 * e10 + 102 * e2 + 2 * (cutOne z5 * e5 - cutTwo z5 * c5 * d5) + 24 * (cutOne z10 * e10 - cutTwo z10 * c10 * d10) -
    20 * (cutOne z30 * e30 - cutTwo z30 * c30 * d30)

noncomputable def nearSlope (p c b : ℝ) : ℝ :=
  nears1 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) * onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b)
noncomputable def nearRate (p c b : ℝ) : ℝ :=
  nears1 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
noncomputable def nearBend (p c b : ℝ) : ℝ :=
  nears2 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) * onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) * onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b)
    ((p + log 2) ^ 2 * onStrip p c (log 2) b) ((p + log 5) ^ 2 * onStrip p c (log 5) b) ((p + log 10) ^ 2 * onStrip p c (log 10) b) ((p + log 30) ^ 2 * onStrip p c (log 30) b)
noncomputable def nearMoves (p c b : ℝ) : ℝ :=
  nears2 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) * onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) * onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b)
noncomputable def nearBends (p c b : ℝ) : ℝ :=
  nears2 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30) b)

/-- Where that is so. -/
def Steep (p c b : ℝ) : Prop := 0 < b ∧ -10 ≤ p ∧ p ≤ 3 ∧ 50 ≤ onStrip p c (log 150) b ∧ onStrip p c (log 5) b ≤ 1

/-- A large hazard. -/
lemma cut_large {z : ℝ} (hz : 40 ≤ z) : 0 < cutOne z ∧ cutOne z * z ≤ 1 / 10 ^ 13 ∧ 0 < cutTwo z ∧ cutTwo z * z ^ 2 ≤ 1 / 10 ^ 13 := by
  have z0 : 0 < z := by linarith
  have h0 := cut_pos z0
  have e0 := exp_pos (-z)
  have e40 : exp (-z) ≤ 1 / 10 ^ 17 := by
    refine (exp_le_exp.mpr (neg_le_neg hz)).trans ?_
    dyadic_interval [prec := 80]
  have half : 1 / 2 ≤ 1 - exp (-z) := by linarith [show (1:ℝ) / 10 ^ 17 ≤ 1 / 2 by norm_num]
  -- `z ^ 2 e ^ (- z)` at most as at 40
  have sq : z ^ 2 * exp (-z) ≤ 1600 / 10 ^ 17 := by
    have a : z / 40 ≤ exp (z / 40 - 1) := by linarith [add_one_le_exp (z / 40 - 1)]
    have b : (z / 40) ^ 2 ≤ exp (z - 40) := by
      calc (z / 40) ^ 2 ≤ exp (z / 40 - 1) ^ 2 := pow_le_pow_left₀ (by positivity) a 2
        _ = exp (2 * (z / 40 - 1)) := by rw [← exp_natCast_mul]; norm_num
        _ ≤ _ := exp_le_exp.mpr (by linarith)
    have c : exp (z - 40) * exp (-z) = exp (-40) := by rw [← exp_add]; congr 1; ring
    have d : exp (-40 : ℝ) ≤ 1 / 10 ^ 17 := by dyadic_interval [prec := 80]
    have := mul_le_mul_of_nonneg_right b e0.le
    rw [c] at this
    nlinarith
  have one : z * exp (-z) ≤ 1600 / 10 ^ 17 := by nlinarith
  refine ⟨div_pos e0 h0, ?_, div_pos e0 (by positivity), ?_⟩
  · unfold cutOne
    rw [div_mul_eq_mul_div, div_le_iff₀ h0]
    nlinarith
  · unfold cutTwo
    have : (1:ℝ) / 4 ≤ (1 - exp (-z)) ^ 2 := by nlinarith
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith

lemma far_logs {p : ℝ} (h1 : -10 ≤ p) (h2 : p ≤ 3) : |p + log 5| ≤ 10 ∧ |p + log 150| ≤ 10 ∧ |p + log 250| ≤ 10 ∧ |p + log 600| ≤ 10 := by
  have l5 : log 5 ∈ Icc (1:ℝ) 7 := by dyadic_interval [prec := 60]
  have l150 : log 150 ∈ Icc (1:ℝ) 7 := by dyadic_interval [prec := 60]
  have l250 : log 250 ∈ Icc (1:ℝ) 7 := by dyadic_interval [prec := 60]
  have l600 : log 600 ∈ Icc (1:ℝ) 7 := by dyadic_interval [prec := 60]
  refine ⟨abs_le.mpr ⟨?_, ?_⟩, abs_le.mpr ⟨?_, ?_⟩, abs_le.mpr ⟨?_, ?_⟩, abs_le.mpr ⟨?_, ?_⟩⟩ <;> linarith [l5.1, l5.2, l150.1, l150.2, l250.1, l250.2, l600.1, l600.2]

/-- One term of `units1` and of `units2` at a large hazard. -/
lemma far_term {z c d e M : ℝ} (hz : 40 ≤ z) (hM : 0 ≤ M) (hc : |c| ≤ M * z) (hd : |d| ≤ M * z) (he : |e| ≤ M ^ 2 * z) :
    |cutOne z * d| ≤ M * (1 / 10 ^ 13) ∧ |cutOne z * e - cutTwo z * c * d| ≤ 2 * M ^ 2 * (1 / 10 ^ 13) := by
  obtain ⟨a1, a2, a3, a4⟩ := cut_large hz
  have z0 : 0 < z := by linarith
  constructor
  · rw [abs_mul, abs_of_pos a1]
    calc cutOne z * |d| ≤ cutOne z * (M * z) := mul_le_mul_of_nonneg_left hd a1.le
      _ = M * (cutOne z * z) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left a2 hM
  · have b1 : |cutOne z * e| ≤ M ^ 2 * (1 / 10 ^ 13) := by
      rw [abs_mul, abs_of_pos a1]
      calc cutOne z * |e| ≤ cutOne z * (M ^ 2 * z) := mul_le_mul_of_nonneg_left he a1.le
        _ = M ^ 2 * (cutOne z * z) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left a2 (sq_nonneg M)
    have b2 : |cutTwo z * c * d| ≤ M ^ 2 * (1 / 10 ^ 13) := by
      rw [abs_mul, abs_mul, abs_of_pos a3, mul_assoc]
      calc cutTwo z * (|c| * |d|) ≤ cutTwo z * ((M * z) * (M * z)) :=
            mul_le_mul_of_nonneg_left (mul_le_mul hc hd (abs_nonneg _) (by positivity)) a3.le
        _ = M ^ 2 * (cutTwo z * z ^ 2) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left a4 (sq_nonneg M)
    exact (abs_sub _ _).trans (by linarith)

section Far

variable {p c b : ℝ} (h : Steep p c b)
include h

/-- The three hazards that are left out: any slopes `r` at most 10 in size. -/
lemma far_terms {r r' : ℝ → ℝ} (hr : ∀ y ∈ ({log 5, log 150, log 250, log 600} : Set ℝ), |r y| ≤ 10 ∧ |r' y| ≤ 10) :
    |60 * (cutOne (onStrip p c (log 150) b) * (r (log 150) * onStrip p c (log 150) b)) - 78 * (cutOne (onStrip p c (log 600) b) * (r (log 600) * onStrip p c (log 600) b)) +
      19 * (cutOne (onStrip p c (log 250) b - onStrip p c (log 5) b) * (r (log 250) * onStrip p c (log 250) b - r (log 5) * onStrip p c (log 5) b))| ≤ 1 / 10 ^ 8 ∧
    |60 * (cutOne (onStrip p c (log 150) b) * (r (log 150) * r' (log 150) * onStrip p c (log 150) b) - cutTwo (onStrip p c (log 150) b) * (r (log 150) * onStrip p c (log 150) b) * (r' (log 150) * onStrip p c (log 150) b)) -
      78 * (cutOne (onStrip p c (log 600) b) * (r (log 600) * r' (log 600) * onStrip p c (log 600) b) - cutTwo (onStrip p c (log 600) b) * (r (log 600) * onStrip p c (log 600) b) * (r' (log 600) * onStrip p c (log 600) b)) +
      19 * (cutOne (onStrip p c (log 250) b - onStrip p c (log 5) b) * (r (log 250) * r' (log 250) * onStrip p c (log 250) b - r (log 5) * r' (log 5) * onStrip p c (log 5) b) -
        cutTwo (onStrip p c (log 250) b - onStrip p c (log 5) b) * (r (log 250) * onStrip p c (log 250) b - r (log 5) * onStrip p c (log 5) b) *
          (r' (log 250) * onStrip p c (log 250) b - r' (log 5) * onStrip p c (log 5) b))| ≤ 1 / 10 ^ 8 := by
  obtain ⟨hb, -, -, h150, h5⟩ := h
  have m1 := onStrip_lt (p := p) (c := c) hb (log_lt_log (by norm_num) (show (150:ℝ) < 250 by norm_num))
  have m2 := onStrip_lt (p := p) (c := c) hb (log_lt_log (by norm_num) (show (250:ℝ) < 600 by norm_num))
  have p5 := onStrip_pos p c (log 5) b
  obtain ⟨a5, a5'⟩ := hr (log 5) (by simp)
  obtain ⟨a150, a150'⟩ := hr (log 150) (by simp)
  obtain ⟨a250, a250'⟩ := hr (log 250) (by simp)
  obtain ⟨a600, a600'⟩ := hr (log 600) (by simp)
  generalize onStrip p c (log 5) b = z5 at *
  generalize onStrip p c (log 150) b = z150 at *
  generalize onStrip p c (log 250) b = z250 at *
  generalize onStrip p c (log 600) b = z600 at *
  generalize r (log 5) = r5 at *
  generalize r (log 150) = r150 at *
  generalize r (log 250) = r250 at *
  generalize r (log 600) = r600 at *
  generalize r' (log 5) = q5 at *
  generalize r' (log 150) = q150 at *
  generalize r' (log 250) = q250 at *
  generalize r' (log 600) = q600 at *
  have one : ∀ {a z : ℝ}, 0 ≤ z → |a| ≤ 10 → |a * z| ≤ 10 * z := fun hz ha => by rw [abs_mul, abs_of_nonneg hz]; exact mul_le_mul_of_nonneg_right ha hz
  have two : ∀ {a a' z : ℝ}, 0 ≤ z → |a| ≤ 10 → |a'| ≤ 10 → |a * a' * z| ≤ 10 ^ 2 * z := fun hz ha ha' => by
    rw [abs_mul, abs_mul, abs_of_nonneg hz]
    exact mul_le_mul_of_nonneg_right ((mul_le_mul ha ha' (abs_nonneg _) (by norm_num)).trans (by norm_num)) hz
  obtain ⟨t1, t2⟩ := far_term (z := z150) (M := 10) (by linarith) (by norm_num) (one (by linarith) a150) (one (by linarith) a150) (two (by linarith) a150 a150')
  have t2' := (far_term (z := z150) (M := 10) (by linarith) (by norm_num) (one (by linarith) a150) (one (by linarith) a150') (two (by linarith) a150 a150')).2
  obtain ⟨u1, -⟩ := far_term (z := z600) (M := 10) (by linarith) (by norm_num) (one (by linarith) a600) (one (by linarith) a600) (two (by linarith) a600 a600')
  have u2' := (far_term (z := z600) (M := 10) (by linarith) (by norm_num) (one (by linarith) a600) (one (by linarith) a600') (two (by linarith) a600 a600')).2
  -- the range from 5 to 250
  have w : z250 + z5 ≤ 2 * (z250 - z5) := by linarith
  have g1 : ∀ {a a' : ℝ}, |a| ≤ 10 → |a'| ≤ 10 → |a * z250 - a' * z5| ≤ 20 * (z250 - z5) := fun ha ha' => by
    have := abs_sub (_ * z250) (_ * z5) |>.trans (add_le_add (one (by linarith : 0 ≤ z250) ha) (one p5.le ha'))
    linarith
  have g2 : |r250 * q250 * z250 - r5 * q5 * z5| ≤ 20 ^ 2 * (z250 - z5) := by
    have := (abs_sub (r250 * q250 * z250) (r5 * q5 * z5)).trans (add_le_add (two (by linarith) a250 a250') (two p5.le a5 a5'))
    linarith
  obtain ⟨v1, -⟩ := far_term (z := z250 - z5) (M := 20) (by linarith) (by norm_num) (g1 a250 a5) (g1 a250 a5) g2
  have v2 := (far_term (z := z250 - z5) (M := 20) (by linarith) (by norm_num) (g1 a250 a5) (g1 a250' a5') g2).2
  rw [abs_le] at t1 t2' u1 u2' v1 v2
  constructor <;> rw [abs_le] <;> constructor <;> norm_num at * <;> linarith [t1.1, t1.2, t2'.1, t2'.2, u1.1, u1.2, u2'.1, u2'.2, v1.1, v1.2, v2.1, v2.2]

lemma far_slope : |lineSlope p c b - nearSlope p c b| ≤ 1 / 10 ^ 8 := by
  obtain ⟨l1, l2, l3, l4⟩ := far_logs h.2.1 h.2.2.1
  have k := (far_terms h (r := fun y => p + y) (r' := fun y => p + y) (by rintro y (rfl | rfl | rfl | rfl) <;> exact ⟨‹_›, ‹_›⟩)).1
  convert k using 2
  unfold lineSlope nearSlope units1 nears1; ring

lemma far_rate : |rateSlopeOn p c b - nearRate p c b| ≤ 1 / 10 ^ 8 := by
  have k := (far_terms h (r := fun _ => 1) (r' := fun _ => 1) (by intro y _; norm_num)).1
  convert k using 2
  unfold rateSlopeOn nearRate units1 nears1; ring

lemma far_bend : |lineBend p c b - nearBend p c b| ≤ 1 / 10 ^ 8 := by
  obtain ⟨l1, l2, l3, l4⟩ := far_logs h.2.1 h.2.2.1
  have k := (far_terms h (r := fun y => p + y) (r' := fun y => p + y) (by rintro y (rfl | rfl | rfl | rfl) <;> exact ⟨‹_›, ‹_›⟩)).2
  convert k using 2
  unfold lineBend nearBend units2 nears2; ring

lemma far_moves : |rateSlopeMoves p c b - nearMoves p c b| ≤ 1 / 10 ^ 8 := by
  obtain ⟨l1, l2, l3, l4⟩ := far_logs h.2.1 h.2.2.1
  have k := (far_terms h (r := fun y => p + y) (r' := fun _ => 1) (by rintro y (rfl | rfl | rfl | rfl) <;> exact ⟨‹_›, by norm_num⟩)).2
  convert k using 2
  unfold rateSlopeMoves nearMoves units2 nears2; ring

lemma far_bends : |rateBends p c b - nearBends p c b| ≤ 1 / 10 ^ 8 := by
  have k := (far_terms h (r := fun _ => 1) (r' := fun _ => 1) (by intro y _; norm_num)).2
  convert k using 2
  unfold rateBends nearBends units2 nears2; ring

end Far

/-! What the strips ask for, from the numbers that stay. -/

section Use

variable {p c b x k : ℝ} (h : Steep p c b)
include h

lemma use_rate_ge (n : x + 1 / 10 ^ 8 ≤ nearRate p c b) : x ≤ rateSlopeOn p c b := by linarith [(abs_le.mp (far_rate h)).1]
lemma use_rate_le (n : nearRate p c b ≤ x - 1 / 10 ^ 8) : rateSlopeOn p c b ≤ x := by linarith [(abs_le.mp (far_rate h)).2]
lemma use_slope_ge (n : x + 1 / 10 ^ 8 ≤ nearSlope p c b) : x ≤ lineSlope p c b := by linarith [(abs_le.mp (far_slope h)).1]
lemma use_slope_le (n : nearSlope p c b ≤ x - 1 / 10 ^ 8) : lineSlope p c b ≤ x := by linarith [(abs_le.mp (far_slope h)).2]
lemma use_bend (n : nearBend p c b ∈ Icc (-k + 1 / 10 ^ 8) (k - 1 / 10 ^ 8)) : lineBend p c b ∈ Icc (-k) k := by
  have := abs_le.mp (far_bend h); exact ⟨by linarith [n.1], by linarith [n.2]⟩
lemma use_moves (n : nearMoves p c b ∈ Icc (-k + 1 / 10 ^ 8) (k - 1 / 10 ^ 8)) : rateSlopeMoves p c b ∈ Icc (-k) k := by
  have := abs_le.mp (far_moves h); exact ⟨by linarith [n.1], by linarith [n.2]⟩
lemma use_bend_le (n : nearBend p c b ≤ x - 1 / 10 ^ 8) : lineBend p c b ≤ x := by linarith [(abs_le.mp (far_bend h)).2]
lemma use_bends_le (n : nearBends p c b ≤ x - 1 / 10 ^ 8) : rateBends p c b ≤ x := by linarith [(abs_le.mp (far_bends h)).2]

end Use

/-- Strictly concave, from three numbers. -/
lemma dips {A E C a e m : ℝ} (hA : 0 < A) (hE : 0 < E) (h1 : a ≤ -A) (h2 : e ≤ -E) (h3 : m ∈ Icc (-C) C) (h4 : C ^ 2 < A * E) : a < 0 ∧ m ^ 2 < a * e := by
  refine ⟨by linarith, ?_⟩
  have h5 : m ^ 2 ≤ C ^ 2 := by rw [← sq_abs m]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_le.mpr h3) 2
  nlinarith

/-! ## The two ends -/

lemma cut_eta (z : ℝ) : cutOne z * z = etaOf z := by
  unfold cutOne etaOf
  have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  by_cases h : z = 0
  · rw [h]; simp
  · have h1 : exp z - 1 ≠ 0 := by
      intro h2
      have : exp z = 1 := by linarith
      exact h (by simpa using this)
    have h2 : 1 - exp (-z) ≠ 0 := by
      intro h3
      have : exp (-z) = 1 := by linarith
      exact h (by have : -z = 0 := by simpa using this
                  linarith)
    rw [div_mul_eq_mul_div, div_eq_div_iff h2 h1]; linear_combination z * e

lemma eta_le_one {z : ℝ} (hz : 0 < z) : etaOf z ≤ 1 := (etaOf_lt_one hz).le

lemma eta_ge {z : ℝ} (hz : 0 < z) : 1 - z ≤ etaOf z := by
  unfold etaOf
  rw [le_div_iff₀ (expm1_pos hz)]
  have e : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  nlinarith [add_one_le_exp (-z), exp_pos z]

/-- It falls at a rate of at most 1. -/
lemma eta_step {u v : ℝ} (hu : 0 < u) (huv : u ≤ v) : etaOf u ≤ etaOf v + (v - u) := by
  have m : MonotoneOn (fun z => etaOf z + z) (Icc u v) := by
    have d : ∀ z, 0 < z → HasDerivAt (fun z => etaOf z + z) (etaOf z * (1 - z - etaOf z) / z + 1) z := fun z hz => (hasDeriv_etaOf hz).add (hasDerivAt_id z)
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun z hz => (d z (hu.trans_le hz.1)).continuousAt.continuousWithinAt)
      (fun z hz => (d z (hu.trans_le (interior_subset hz).1)).differentiableAt.differentiableWithinAt) fun z hz => ?_
    have hz : 0 < z := hu.trans_le (interior_subset hz).1
    rw [(d z hz).deriv]
    have h1 := etaOf_pos hz
    have h2 := eta_le_one hz
    rw [div_add_one hz.ne']
    refine div_nonneg ?_ hz.le
    nlinarith [mul_nonneg h1.le (sub_nonneg.mpr h2), mul_nonneg (sub_nonneg.mpr h2) hz.le]
  have := m ⟨le_rfl, huv⟩ ⟨huv, le_rfl⟩ huv
  simp only at this; linarith

/-- The two slopes at the line `p = 0`, by `etaOf`. -/
lemma slopes_eta (T b : ℝ) : rateSlopeOn 0 T b = -84 * onStrip 0 T (log 5) b - 30 * onStrip 0 T (log 10) b + 102 * onStrip 0 T (log 2) b + 2 * etaOf (onStrip 0 T (log 5) b) +
      24 * etaOf (onStrip 0 T (log 10) b) - 20 * etaOf (onStrip 0 T (log 30) b) + 60 * etaOf (onStrip 0 T (log 150) b) - 78 * etaOf (onStrip 0 T (log 600) b) +
      19 * etaOf (onStrip 0 T (log 250) b - onStrip 0 T (log 5) b) ∧
    lineSlope 0 T b = -84 * (log 5 * onStrip 0 T (log 5) b) - 30 * (log 10 * onStrip 0 T (log 10) b) + 102 * (log 2 * onStrip 0 T (log 2) b) + 2 * (log 5 * etaOf (onStrip 0 T (log 5) b)) +
      24 * (log 10 * etaOf (onStrip 0 T (log 10) b)) - 20 * (log 30 * etaOf (onStrip 0 T (log 30) b)) + 60 * (log 150 * etaOf (onStrip 0 T (log 150) b)) -
      78 * (log 600 * etaOf (onStrip 0 T (log 600) b)) +
      19 * (cutOne (onStrip 0 T (log 250) b - onStrip 0 T (log 5) b) * (log 250 * onStrip 0 T (log 250) b - log 5 * onStrip 0 T (log 5) b)) := by
  simp only [← cut_eta]
  unfold rateSlopeOn lineSlope units1
  constructor <;> ring

/-- From one age to another. -/
lemma onStrip_ratio (T x y b : ℝ) : onStrip 0 T y b = onStrip 0 T x b * exp (b * (y - x)) := by
  unfold onStrip; rw [← exp_add]; congr 1; ring

/-- **No flat point for a shape from 5.5 on.** -/
theorem steep_end {b T : ℝ} (hb : 11 / 2 ≤ b) : ¬Flat b T := by
  rintro ⟨hA, hS⟩
  have hb0 : 0 < b := by linarith
  have far : Steep 0 T b → |lineSlope 0 T b - nearSlope 0 T b| ≤ 1 / 10 ^ 8 ∧ |rateSlopeOn 0 T b - nearRate 0 T b| ≤ 1 / 10 ^ 8 := fun h => ⟨far_slope h, far_rate h⟩
  have hS' := hS
  rw [(slopes_eta T b).1] at hS'
  have pos := fun y => onStrip_pos 0 T y b
  have lt := fun x y (h : x < y) => onStrip_lt (p := 0) (c := T) hb0 h
  have n5 : onStrip 0 T (log 5) b ≤ onStrip 0 T (log 10) b * (1 / 45) := by
    rw [onStrip_ratio T (log 10)]
    refine mul_le_mul_of_nonneg_left ?_ (pos _).le
    have l : log 5 - log 10 ≤ -(69 / 100) := by dyadic_interval [prec := 60]
    have : b * (log 5 - log 10) ≤ 11 / 2 * (log 5 - log 10) := by nlinarith
    refine (exp_le_exp.mpr this).trans ?_
    dyadic_interval [prec := 60]
  have n2 : onStrip 0 T (log 2) b ≤ onStrip 0 T (log 5) b * (1 / 100) := by
    rw [onStrip_ratio T (log 5)]
    refine mul_le_mul_of_nonneg_left ?_ (pos _).le
    have l : log 2 - log 5 ≤ -(91 / 100) := by dyadic_interval [prec := 60]
    have : b * (log 2 - log 5) ≤ 11 / 2 * (log 2 - log 5) := by nlinarith
    refine (exp_le_exp.mpr this).trans ?_
    dyadic_interval [prec := 60]
  have n150 : onStrip 0 T (log 10) b * 1000 ≤ onStrip 0 T (log 150) b := by
    rw [onStrip_ratio T (log 10) (log 150)]
    refine mul_le_mul_of_nonneg_left ?_ (pos _).le
    have l : 27 / 10 ≤ log 150 - log 10 := by dyadic_interval [prec := 60]
    have : 11 / 2 * (log 150 - log 10) ≤ b * (log 150 - log 10) := by nlinarith
    refine le_trans ?_ (exp_le_exp.mpr this)
    dyadic_interval [prec := 60]
  have m1 := lt _ _ (log_lt_log (by norm_num) (show (10:ℝ) < 30 by norm_num))
  have m2 := lt _ _ (log_lt_log (by norm_num) (show (30:ℝ) < 150 by norm_num))
  have m3 := lt _ _ (log_lt_log (by norm_num) (show (150:ℝ) < 250 by norm_num))
  have m4 := lt _ _ (log_lt_log (by norm_num) (show (250:ℝ) < 600 by norm_num))
  have p2 := pos (log 2)
  have p5 := pos (log 5)
  have p10 := pos (log 10)
  have p30 := pos (log 30)
  have p150 := pos (log 150)
  have p250 := pos (log 250)
  have p600 := pos (log 600)
  have pD : 0 < onStrip 0 T (log 250) b - onStrip 0 T (log 5) b := by linarith
  have near1 : nearRate 0 T b = -84 * onStrip 0 T (log 5) b - 30 * onStrip 0 T (log 10) b + 102 * onStrip 0 T (log 2) b + 2 * etaOf (onStrip 0 T (log 5) b) +
      24 * etaOf (onStrip 0 T (log 10) b) - 20 * etaOf (onStrip 0 T (log 30) b) := by
    simp only [← cut_eta]; unfold nearRate nears1; ring
  have near2 : nearSlope 0 T b = -84 * (log 5 * onStrip 0 T (log 5) b) - 30 * (log 10 * onStrip 0 T (log 10) b) + 102 * (log 2 * onStrip 0 T (log 2) b) +
      2 * (log 5 * etaOf (onStrip 0 T (log 5) b)) + 24 * (log 10 * etaOf (onStrip 0 T (log 10) b)) - 20 * (log 30 * etaOf (onStrip 0 T (log 30) b)) := by
    simp only [← cut_eta]; unfold nearSlope nears1; ring
  have e5 := eta_ge p5
  have e5' := eta_le_one p5
  have e10 := eta_ge p10
  have e10' := eta_le_one p10
  have e30 := etaOf_pos p30
  have e30' := eta_le_one p30
  have e150 := eta_le_one p150
  have e600 := etaOf_pos p600
  have eD := eta_le_one pD
  have a1 := etaOf_anti p150 (m3.trans m4).le
  have a2 := etaOf_anti pD (show onStrip 0 T (log 250) b - onStrip 0 T (log 5) b ≤ onStrip 0 T (log 600) b by linarith)
  unfold Steep at far
  rw [near1, near2, hA, hS] at far
  generalize onStrip 0 T (log 2) b = z2 at *
  generalize onStrip 0 T (log 5) b = z5 at *
  generalize onStrip 0 T (log 10) b = z10 at *
  generalize onStrip 0 T (log 30) b = z30 at *
  generalize onStrip 0 T (log 150) b = z150 at *
  generalize onStrip 0 T (log 250) b = z250 at *
  generalize onStrip 0 T (log 600) b = z600 at *
  have w1 : 1 / 20 ≤ z10 := by
    by_contra hc
    push Not at hc
    linarith
  have w2 : z10 ≤ 7 / 2 := by linarith
  obtain ⟨f1, f2⟩ := far ⟨hb0, by norm_num, by norm_num, by linarith, by linarith⟩
  rw [abs_le] at f1 f2
  have w3 : z10 ≤ 87 / 100 := by norm_num at f2; linarith [f2.1, f2.2]
  -- the slope with the hazard at the age 10 held
  have l1 : log 10 = log 5 + log 2 := by rw [← log_mul (by norm_num) (by norm_num)]; norm_num
  have l3 : log 30 = log 10 + log 3 := by rw [← log_mul (by norm_num) (by norm_num)]; norm_num
  have l2 : log 2 ∈ Icc (69 / 100 : ℝ) (70 / 100) := by dyadic_interval [prec := 60]
  have l5 : log 5 ∈ Icc (160 / 100 : ℝ) (161 / 100) := by dyadic_interval [prec := 60]
  have l3' : log 3 ∈ Icc (109 / 100 : ℝ) (110 / 100) := by dyadic_interval [prec := 60]
  rw [l3, l1] at f1
  have k0 : z5 ≤ 87 / 4500 := by linarith
  have k1 : log 2 * (86 * z5 - 2) ≤ 69 / 100 * (86 * z5 - 2) := mul_le_mul_of_nonpos_right l2.1 (by linarith)
  have k2 : 0 ≤ log 5 * z2 := mul_nonneg (by linarith [l5.1]) p2.le
  have k3 : 0 ≤ log 3 * etaOf z30 := mul_nonneg (by linarith [l3'.1]) e30.le
  have k4 : log 2 * (1 - z5) ≤ log 2 * etaOf z5 := mul_le_mul_of_nonneg_left e5 (by linarith [l2.1])
  -- `F` is next to 0, by both
  set R := -84 * z5 - 30 * z10 + 102 * z2 + 2 * etaOf z5 + 24 * etaOf z10 - 20 * etaOf z30 with hR
  have r1 : |R| ≤ 1 / 10 ^ 8 := abs_le.mpr ⟨by linarith [f2.2], by linarith [f2.1]⟩
  have r2 : |(log 5 + log 2) * R| ≤ 3 * (1 / 10 ^ 8) := by
    rw [abs_mul]; refine mul_le_mul ?_ r1 (abs_nonneg _) (by norm_num)
    rw [abs_of_pos (by linarith [l2.1, l5.1])]; linarith [l2.2, l5.2]
  rw [abs_le] at r2
  have form : -84 * (log 5 * z5) - 30 * ((log 5 + log 2) * z10) + 102 * (log 2 * z2) + 2 * (log 5 * etaOf z5) + 24 * ((log 5 + log 2) * etaOf z10) -
      20 * ((log 5 + log 2 + log 3) * etaOf z30) - (log 5 + log 2) * R = 84 * (log 2 * z5) - 102 * (log 5 * z2) - 2 * (log 2 * etaOf z5) - 20 * (log 3 * etaOf z30) := by
    rw [hR]; ring
  norm_num at f1 r2
  linarith [f1.1, f1.2, r2.1, r2.2]

/-- **No flat point for a shape up to 1/100.** -/
theorem small_end {b T : ℝ} (hb0 : 0 < b) (hb : b ≤ 1 / 100) : ¬Flat b T := by
  rintro ⟨hA, hS⟩
  rw [(slopes_eta T b).1] at hS
  rw [(slopes_eta T b).2] at hA
  have pos := fun y => onStrip_pos 0 T y b
  have lt := fun x y (h : x < y) => onStrip_lt (p := 0) (c := T) hb0 h
  have n600 : onStrip 0 T (log 600) b ≤ onStrip 0 T (log 5) b * (21 / 20) := by
    rw [onStrip_ratio T (log 5)]
    refine mul_le_mul_of_nonneg_left ?_ (pos _).le
    have l : 4 ≤ log 600 - log 5 := by dyadic_interval [prec := 60]
    have : b * (log 600 - log 5) ≤ 1 / 100 * (log 600 - log 5) := by nlinarith
    refine (exp_le_exp.mpr this).trans ?_
    dyadic_interval [prec := 60]
  have m0 := lt _ _ (log_lt_log (by norm_num) (show (2:ℝ) < 5 by norm_num))
  have m05 := lt _ _ (log_lt_log (by norm_num) (show (5:ℝ) < 10 by norm_num))
  have m1 := lt _ _ (log_lt_log (by norm_num) (show (10:ℝ) < 30 by norm_num))
  have m2 := lt _ _ (log_lt_log (by norm_num) (show (30:ℝ) < 150 by norm_num))
  have m3 := lt _ _ (log_lt_log (by norm_num) (show (150:ℝ) < 250 by norm_num))
  have m4 := lt _ _ (log_lt_log (by norm_num) (show (250:ℝ) < 600 by norm_num))
  -- a range that is a small part of all ages
  have hD : onStrip 0 T (log 250) b - onStrip 0 T (log 5) b ≤ b * (log 250 - log 5) * onStrip 0 T (log 250) b := by
    have e := onStrip_ratio T (log 250) (log 5) b
    have := add_one_le_exp (b * (log 5 - log 250))
    have p := pos (log 250)
    nlinarith
  have p2 := pos (log 2)
  have p5 := pos (log 5)
  have p10 := pos (log 10)
  have p30 := pos (log 30)
  have p150 := pos (log 150)
  have p250 := pos (log 250)
  have p600 := pos (log 600)
  generalize onStrip 0 T (log 2) b = z2 at *
  generalize onStrip 0 T (log 5) b = z5 at *
  generalize onStrip 0 T (log 10) b = z10 at *
  generalize onStrip 0 T (log 30) b = z30 at *
  generalize onStrip 0 T (log 150) b = z150 at *
  generalize onStrip 0 T (log 250) b = z250 at *
  generalize onStrip 0 T (log 600) b = z600 at *
  have pD : 0 < z250 - z5 := by linarith
  have s5 := eta_step p5 (show z5 ≤ z600 by linarith)
  have s10 := eta_step p10 (show z10 ≤ z600 by linarith)
  have s150 := eta_step p150 (show z150 ≤ z600 by linarith)
  have s30 := etaOf_anti p30 (show z30 ≤ z600 by linarith)
  have q600 := etaOf_pos p600
  have qD := eta_le_one pD
  have w : z5 ≤ 5 / 2 := by linarith
  have gD := eta_ge pD
  have cD : 0 < cutOne (z250 - z5) := by
    unfold cutOne; exact div_pos (exp_pos _) (cut_pos pD)
  have l2 : 0 < log 2 := log_pos (by norm_num)
  have l5 : log 5 ∈ Icc (160 / 100 : ℝ) (162 / 100) := by dyadic_interval [prec := 60]
  have l10 : log 10 ∈ Icc (230 / 100 : ℝ) (231 / 100) := by dyadic_interval [prec := 60]
  have l30 : log 30 ∈ Icc (340 / 100 : ℝ) (341 / 100) := by dyadic_interval [prec := 60]
  have l150 : 0 < log 150 := log_pos (by norm_num)
  have l600 : log 600 ∈ Icc (639 / 100 : ℝ) (640 / 100) := by dyadic_interval [prec := 60]
  -- `b` times the slope in the shape
  have last : etaOf (z250 - z5) ≤ b * (cutOne (z250 - z5) * (log 250 * z250 - log 5 * z5)) := by
    rw [← cut_eta]
    have : z250 - z5 ≤ b * (log 250 * z250 - log 5 * z5) := by
      have : 0 ≤ b * (log 5 * (z250 - z5)) := mul_nonneg hb0.le (mul_nonneg (by linarith [l5.1]) pD.le)
      nlinarith
    calc cutOne (z250 - z5) * (z250 - z5) ≤ cutOne (z250 - z5) * (b * (log 250 * z250 - log 5 * z5)) := mul_le_mul_of_nonneg_left this cD.le
      _ = _ := by ring
  have small : ∀ {l u z m : ℝ}, 0 ≤ l → l ≤ u → 0 ≤ z → z ≤ m → b * (l * z) ≤ 1 / 100 * (u * m) := fun h1 h2 h3 h4 =>
    mul_le_mul hb (mul_le_mul h2 h4 h3 (h1.trans h2)) (mul_nonneg h1 h3) (by norm_num)
  have t5 := small (by linarith [l5.1]) l5.2 p5.le w
  have t10 := small (by linarith [l10.1]) l10.2 p10.le (show z10 ≤ 21 / 8 by linarith)
  have t30 := small (by linarith [l30.1]) l30.2 (etaOf_pos p30).le (eta_le_one p30)
  have t600 := small (by linarith [l600.1]) l600.2 q600.le (eta_le_one p600)
  have u2 : 0 ≤ b * (log 2 * z2) := mul_nonneg hb0.le (mul_nonneg l2.le p2.le)
  have u5 : 0 ≤ b * (log 5 * etaOf z5) := mul_nonneg hb0.le (mul_nonneg (by linarith [l5.1]) (etaOf_pos p5).le)
  have u10 : 0 ≤ b * (log 10 * etaOf z10) := mul_nonneg hb0.le (mul_nonneg (by linarith [l10.1]) (etaOf_pos p10).le)
  have u150 : 0 ≤ b * (log 150 * etaOf z150) := mul_nonneg hb0.le (mul_nonneg l150.le (etaOf_pos p150).le)
  have all := congrArg (b * ·) hA
  simp only [mul_zero] at all
  have : b * (-84 * (log 5 * z5) - 30 * (log 10 * z10) + 102 * (log 2 * z2) + 2 * (log 5 * etaOf z5) + 24 * (log 10 * etaOf z10) - 20 * (log 30 * etaOf z30) +
      60 * (log 150 * etaOf z150) - 78 * (log 600 * etaOf z600) + 19 * (cutOne (z250 - z5) * (log 250 * z250 - log 5 * z5))) =
      -84 * (b * (log 5 * z5)) - 30 * (b * (log 10 * z10)) + 102 * (b * (log 2 * z2)) + 2 * (b * (log 5 * etaOf z5)) + 24 * (b * (log 10 * etaOf z10)) - 20 * (b * (log 30 * etaOf z30)) +
      60 * (b * (log 150 * etaOf z150)) - 78 * (b * (log 600 * etaOf z600)) + 19 * (b * (cutOne (z250 - z5) * (log 250 * z250 - log 5 * z5))) := by ring
  rw [this] at all
  linarith

end Surpyval

#print axioms Surpyval.steep_end
#print axioms Surpyval.small_end
#print axioms Surpyval.far_bends
