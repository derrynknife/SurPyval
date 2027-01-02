import SurpyvalProofs.UnitsStrip

/-!
# The best answer of the 200 units

The 200 units of `ThreePeaks.lean` have three peaks. This file proves which is the best answer: a Weibull
with a shape between 89/100 and 92/100 (`best_of_200`). A search can only say that it found no better
one; here no Weibull is left out.

* A shape up to 1/40 (`units200_low`) and one from 3 (`units200_high`): by hand, with a few numbers.
* From 1/40 to 89/100 and from 92/100 to 3: 61 strips, each by `units_strip` (`UnitsStrip.lean`) with
  its own numbers. A program chose the numbers. Nothing of it is believed: `dyadic_interval` and
  `norm_num` check each number, and Lean's kernel their work.

No other file imports this one, and `SurpyvalProofs.lean` doesn't name it, because it takes minutes and
5 GB: build it by its name, `SurpyvalProofs.BestOf200`.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## Shapes up to 1/40 -/

/-- The twelve rows of a range in a window: a small shape makes the range a small part of the window. -/
lemma low_range {b y A S : ℝ} (hb0 : 0 < b) (hb : b ≤ 1 / 40) (hy : 0 < y) (hA : A = 50 ^ b * y)
    (hS : A < S) :
    0 < exp (-y) - exp (-A) ∧ exp (-y) - exp (-A) ≤ (50 ^ b - 1) * y * exp (-y) ∧
      exp (-y) - exp (-A) ≤ (50 ^ b - 1) * (1 - exp (-S)) := by
  have h1 : 1 < (50:ℝ) ^ b := one_lt_rpow (by norm_num) hb0
  have hyA : y < A := by rw [hA]; nlinarith
  have e : exp (-A) = exp (-y) * exp (-((50 ^ b - 1) * y)) := by rw [← exp_add, hA]; ring_nf
  have a1 := add_one_le_exp (-((50 ^ b - 1) * y))
  have a2 : exp (-y) - exp (-A) ≤ (50 ^ b - 1) * y * exp (-y) := by
    rw [e]; nlinarith [exp_pos (-y)]
  refine ⟨sub_pos.mpr (exp_lt_exp.mpr (by linarith)), a2, a2.trans ?_⟩
  have a3 : y * exp (-y) ≤ 1 - exp (-y) := by
    have h := add_one_le_exp y
    have : exp y * exp (-y) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (-y)]
  have a4 : exp (-S) ≤ exp (-y) := exp_le_exp.mpr (by linarith)
  have : 0 ≤ (50:ℝ) ^ b - 1 := by linarith
  calc (50 ^ b - 1) * y * exp (-y) = (50 ^ b - 1) * (y * exp (-y)) := by ring
    _ ≤ (50 ^ b - 1) * (1 - exp (-S)) := by gcongr; linarith

/-- The tangent of the log. -/
lemma log_tangent {x c : ℝ} (hx : 0 < x) (hc : 0 < c) : log x ≤ x / c - 1 + log c := by
  have h := log_le_sub_one_of_pos (div_pos hx hc)
  rw [log_div hx.ne' hc.ne'] at h
  linarith

lemma units200_low {b lam : ℝ} (hb0 : 0 < b) (hb : b ≤ 1 / 40) (hl : 0 < lam) :
    rateLik units200 b lam ≤ -43 := by
  have mono : ∀ x y : ℝ, 0 < x → x < y → x ^ b * lam < y ^ b * lam := by
    intro x y hx hxy
    have := rpow_lt_rpow hx.le hxy hb0
    gcongr
  rw [rateLik_units200 hb0 hl]
  have m2 := mono 5 10 (by norm_num) (by norm_num)
  have m3 := mono 10 30 (by norm_num) (by norm_num)
  have m4 := mono 30 150 (by norm_num) (by norm_num)
  have m5 := mono 150 250 (by norm_num) (by norm_num)
  have m6 := mono 250 600 (by norm_num) (by norm_num)
  have p5 : 0 < (5:ℝ) ^ b * lam := by positivity
  have lt1 : ∀ x : ℝ, 0 < x → exp (-x) < 1 := fun x hx => by rw [exp_lt_one_iff]; linarith
  have q5 := lt1 _ p5
  have q600 := exp_lt_exp.mpr (neg_lt_neg m6)
  have q250 := exp_lt_exp.mpr (neg_lt_neg m5)
  have q150 := exp_lt_exp.mpr (neg_lt_neg m4)
  have q30 := exp_lt_exp.mpr (neg_lt_neg m3)
  have q10 := exp_lt_exp.mpr (neg_lt_neg m2)
  have l1 := log_le_log (show 0 < 1 - exp (-(5 ^ b * lam)) by linarith)
    (show 1 - exp (-(5 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have l2 := log_le_log (show 0 < 1 - exp (-(10 ^ b * lam)) by linarith)
    (show 1 - exp (-(10 ^ b * lam)) ≤ 1 - exp (-(30 ^ b * lam)) by linarith)
  have l3 := log_le_log (show 0 < 1 - exp (-(10 ^ b * lam)) by linarith)
    (show 1 - exp (-(10 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have l4 := log_le_log (show 0 < 1 - exp (-(150 ^ b * lam)) by linarith)
    (show 1 - exp (-(150 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  -- the ranges from 5 to 250
  have e250 : (250:ℝ) ^ b * lam = 50 ^ b * (5 ^ b * lam) := by
    rw [show (250:ℝ) = 50 * 5 by norm_num, mul_rpow (by norm_num) (by norm_num)]; ring
  obtain ⟨r0, r1, r2⟩ := low_range hb0 hb p5 e250 m6
  have w1 : 1 < (50:ℝ) ^ b := one_lt_rpow (by norm_num) hb0
  have w0 : 0 < (50:ℝ) ^ b - 1 := by linarith
  have s600 : 0 < 1 - exp (-(600 ^ b * lam)) := by linarith
  have k1 := log_le_log r0 r1
  rw [log_mul (mul_pos w0 p5).ne' (exp_pos _).ne', log_exp] at k1
  have k2 := log_le_log r0 r2
  rw [log_mul w0.ne' s600.ne'] at k2
  have hbI : b ∈ Icc (0:ℝ) (1 / 40) := ⟨hb0.le, hb⟩
  have k3 : log ((50:ℝ) ^ b - 1) ≤ -(227 / 100) := by
    have h : (50:ℝ) ^ b - 1 ≤ 1029 / 10000 := by
      have h1 : (50:ℝ) ^ b ≤ 50 ^ (1 / 40 : ℝ) := rpow_le_rpow_of_exponent_le (by norm_num) hb
      have h2 : (50:ℝ) ^ (1 / 40 : ℝ) - 1 ≤ 1029 / 10000 := by
        rw [power_eq (show (0:ℝ) < 50 by norm_num)]; dyadic_interval [prec := 60]
      linarith
    refine (log_le_log w0 h).trans ?_
    dyadic_interval [prec := 60]
  have k4 := log_tangent (mul_pos w0 p5) (show (0:ℝ) < 2706 / 10000 by norm_num)
  have k5 : log ((2706:ℝ) / 10000) ≤ -(1307 / 1000) := by dyadic_interval [prec := 60]
  -- the units still running weigh more than the tangent
  have t1 : (2:ℝ) ^ b = 5 ^ b * exp (-(b * log (5 / 2))) := by
    rw [log_div (by norm_num) (by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
      power_eq (show (0:ℝ) < 2 by norm_num), ← exp_add]; ring_nf
  have t2 : (10:ℝ) ^ b = 5 ^ b * exp (b * log 2) := by
    rw [show (10:ℝ) = 5 * 2 by norm_num, mul_rpow (by norm_num) (by norm_num),
      power_eq (show (0:ℝ) < 2 by norm_num)]
  have t3 : (50:ℝ) ^ b - 1 ≤ b * (log 50 * exp (b * log 50)) := by
    rw [power_eq (show (0:ℝ) < 50 by norm_num)]
    have h := add_one_le_exp (-(b * log 50))
    have h' : exp (b * log 50) * exp (-(b * log 50)) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (b * log 50)]
  have t4 : b * (log (5 / 2) * exp (-(b * log (5 / 2)))) ≤ 1 - exp (-(b * log (5 / 2))) := by
    have h := add_one_le_exp (b * log (5 / 2))
    have h' : exp (b * log (5 / 2)) * exp (-(b * log (5 / 2))) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (-(b * log (5 / 2)))]
  have t5 : b * log 2 ≤ exp (b * log 2) - 1 := by linarith [add_one_le_exp (b * log 2)]
  have t6 : 7 * (log 50 * exp (b * log 50)) / (2706 / 10000) ≤
      102 * (log (5 / 2) * exp (-(b * log (5 / 2)))) + 30 * log 2 := by
    dyadic_interval [prec := 60]
  have t7 : 7 * ((50:ℝ) ^ b - 1) / (2706 / 10000) ≤
      102 * (1 - exp (-(b * log (5 / 2)))) + 30 * (exp (b * log 2) - 1) := by
    have := mul_le_mul_of_nonneg_left t6 hb0.le
    calc 7 * ((50:ℝ) ^ b - 1) / (2706 / 10000)
        ≤ 7 * (b * (log 50 * exp (b * log 50))) / (2706 / 10000) := by gcongr
      _ = b * (7 * (log 50 * exp (b * log 50)) / (2706 / 10000)) := by ring
      _ ≤ _ := by linarith
  have t8 := mul_le_mul_of_nonneg_right t7 p5.le
  have t9 : (102 * (1 - exp (-(b * log (5 / 2)))) + 30 * (exp (b * log 2) - 1)) * (5 ^ b * lam) =
      102 * (5 ^ b * lam - 2 ^ b * lam) + 30 * (10 ^ b * lam - 5 ^ b * lam) := by
    rw [t1, t2]; ring
  rw [t9] at t8
  have t10 : 7 * ((50:ℝ) ^ b - 1) / (2706 / 10000) * (5 ^ b * lam) =
    7 * ((50 ^ b - 1) * (5 ^ b * lam) / (2706 / 10000)) := by ring
  rw [t10] at t8
  unfold eight
  linarith

/-! ## Shapes from 3 -/

/-- What stays of the 200 units for a great shape. -/
noncomputable def fewer : List Row :=
  [⟨.failedBy 5, 0, (30 : ℝ), 2⟩, ⟨.failedBy 10, 0, (30 : ℝ), 24⟩, ⟨.running 10, 2, ⊤, 30⟩]

lemma fewer_legal : ∀ row ∈ fewer, row.Legal := by
  intro row h
  simp only [fewer, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_le_coe.mpr (by norm_num)⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_le_coe.mpr (by norm_num)⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_lt_top _⟩

/-- At the shape 3, in the hazard `z` at the age 10. -/
noncomputable def fewerAt (z : ℝ) : ℝ :=
  2 * (log (1 - exp (-(z / 8))) - log (1 - exp (-(27 * z)))) +
    24 * (log (1 - exp (-z)) - log (1 - exp (-(27 * z)))) - 30 * (z - z / 125)

lemma fewer_eq {lam : ℝ} (hl : 0 < lam) : rateLik fewer 3 lam = fewerAt (1000 * lam) := by
  have s : ∀ x : ℝ, 0 ≤ x → surv (scaleAt 3 lam) 3 x = exp (-(x ^ (3:ℝ) * lam)) :=
    fun x hx => surv_scaleAt (by norm_num) hl hx
  simp only [rateLik, logLik, fewer, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Row.logLik, Row.seenChance, Row.windowChance, between, surv_zero (show (0:ℝ) < 3 by norm_num),
    s 2 (by norm_num), s 5 (by norm_num), s 10 (by norm_num), s 30 (by norm_num), log_exp, fewerAt]
  norm_num
  ring_nf

lemma fewerAt_low {z : ℝ} (hz : 0 < z) : fewerAt z < -(421 / 10) := by
  have hc := sample_concave_rate fewer_legal (show (0:ℝ) < 3 by norm_num)
  have h := concave_ceiling (f := rateLik fewer 3) (M := -(421 / 10)) hc (h := 1 / 40000)
    (p := 16 / 25000) (by norm_num) (by norm_num)
    (by rw [fewer_eq (by norm_num), fewer_eq (by norm_num)]; unfold fewerAt; dyadic_interval [prec := 60])
    (by rw [fewer_eq (by norm_num), fewer_eq (by norm_num)]; unfold fewerAt; dyadic_interval [prec := 60])
    (by rw [fewer_eq (by norm_num), fewer_eq (by norm_num)]; unfold fewerAt; dyadic_interval [prec := 60])
    (by rw [fewer_eq (by norm_num), fewer_eq (by norm_num)]; unfold fewerAt; dyadic_interval [prec := 60])
    (z / 1000) (by positivity)
  rwa [fewer_eq (by positivity), show 1000 * (z / 1000) = z by ring] at h

lemma units200_high {b lam : ℝ} (hb : 3 ≤ b) (hl : 0 < lam) : rateLik units200 b lam < -(421 / 10) := by
  have hb0 : 0 < b := by linarith
  have mono : ∀ x y : ℝ, 0 < x → x < y → x ^ b * lam < y ^ b * lam := by
    intro x y hx hxy
    have := rpow_lt_rpow hx.le hxy hb0
    gcongr
  rw [rateLik_units200 hb0 hl]
  have pz : 0 < (10:ℝ) ^ b * lam := by positivity
  have low := fewerAt_low pz
  set z := (10:ℝ) ^ b * lam with hz
  have m2 := mono 5 10 (by norm_num) (by norm_num)
  have m1 := mono 2 5 (by norm_num) (by norm_num)
  have m3 := mono 10 30 (by norm_num) (by norm_num)
  have m4 := mono 30 150 (by norm_num) (by norm_num)
  have m5 := mono 150 250 (by norm_num) (by norm_num)
  have m6 := mono 250 600 (by norm_num) (by norm_num)
  have p5 : 0 < (5:ℝ) ^ b * lam := by positivity
  have c5 : (5:ℝ) ^ b * lam ≤ z / 8 := by
    have h : (2:ℝ) ^ (3:ℝ) ≤ 2 ^ b := rpow_le_rpow_of_exponent_le (by norm_num) hb
    have e : z = 2 ^ b * (5 ^ b * lam) := by
      rw [hz, show (10:ℝ) = 2 * 5 by norm_num, mul_rpow (by norm_num) (by norm_num)]; ring
    norm_num at h
    nlinarith
  have c2 : (2:ℝ) ^ b * lam ≤ z / 125 := by
    have h : (5:ℝ) ^ (3:ℝ) ≤ 5 ^ b := rpow_le_rpow_of_exponent_le (by norm_num) hb
    have p2 : 0 < (2:ℝ) ^ b * lam := by positivity
    have e : z = 5 ^ b * (2 ^ b * lam) := by
      rw [hz, show (10:ℝ) = 5 * 2 by norm_num, mul_rpow (by norm_num) (by norm_num)]; ring
    norm_num at h
    nlinarith
  have c30 : 27 * z ≤ (30:ℝ) ^ b * lam := by
    have h : (3:ℝ) ^ (3:ℝ) ≤ 3 ^ b := rpow_le_rpow_of_exponent_le (by norm_num) hb
    have e : (30:ℝ) ^ b * lam = 3 ^ b * z := by
      rw [hz, show (30:ℝ) = 3 * 10 by norm_num, mul_rpow (by norm_num) (by norm_num)]; ring
    norm_num at h
    nlinarith
  have lt1 : ∀ x : ℝ, 0 < x → exp (-x) < 1 := fun x hx => by rw [exp_lt_one_iff]; linarith
  have q5 := lt1 _ p5
  have q600 := exp_lt_exp.mpr (neg_lt_neg m6)
  have q250 := exp_lt_exp.mpr (neg_lt_neg m5)
  have q150 := exp_lt_exp.mpr (neg_lt_neg m4)
  have q30 := exp_lt_exp.mpr (neg_lt_neg m3)
  have q10 := exp_lt_exp.mpr (neg_lt_neg m2)
  have w27 := lt1 _ (show 0 < 27 * z by positivity)
  have d5 := exp_le_exp.mpr (neg_le_neg c5)
  have d30 := exp_le_exp.mpr (neg_le_neg c30)
  have l1 := log_le_log (show 0 < 1 - exp (-(5 ^ b * lam)) by linarith)
    (show 1 - exp (-(5 ^ b * lam)) ≤ 1 - exp (-(z / 8)) by linarith)
  have l2 := log_le_log (show 0 < 1 - exp (-(27 * z)) by linarith)
    (show 1 - exp (-(27 * z)) ≤ 1 - exp (-(30 ^ b * lam)) by linarith)
  have l3 := log_le_log (show 0 < 1 - exp (-(27 * z)) by linarith)
    (show 1 - exp (-(27 * z)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have l4 := log_le_log (show 0 < 1 - exp (-(150 ^ b * lam)) by linarith)
    (show 1 - exp (-(150 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have pd : 0 < exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam)) := by linarith
  have l5 := log_le_log pd
    (show exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have l7 := log_le_log pd (show exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam)) ≤
    exp (-(5 ^ b * lam)) by linarith [exp_pos (-(250 ^ b * lam))])
  rw [log_exp] at l7
  unfold fewerAt at low
  unfold eight
  linarith

/-! ## The strips -/

set_option hygiene false in
/-- An inequality between numbers, by interval arithmetic. -/
macro "at_middle" : tactic => `(tactic|
  (simp only [lineValue, lineSlope, rateSlopeOn, units0, units1, onStrip, cutLog, cutOne]
   dyadic_interval [prec := 60]))

set_option hygiene false in
/-- One for all shapes of a strip. -/
macro "on_strip" : tactic => `(tactic|
  (intro b hb
   simp only [lineBend, rateSlopeMoves, units2, onStrip, cutOne, cutTwo]
   dyadic_interval [prec := 60]))

set_option hygiene false in
macro "bends" : tactic => `(tactic| (simp only [bend]; dyadic_interval [prec := 60]))

lemma strip01 : ∀ b ∈ Icc ((1 / 40) : ℝ) (137 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-8903 / 1000)) (c := (-4183 / 100000)) (m := (131 / 5000)) (h := (3 / 2500)) (f := (1 / 5)) (w := (-2763669 / 50000))
    (d := 528) (K := (101 / 10000)) (s := (473 / 50000000)) (k := 424) (M := (381 / 100)) (a₅ := (785311 / 1000000)) (b₅ := (799181 / 1000000))
    (b₁₀ := (813151 / 1000000)) (a₃₀ := (206207 / 250000)) (b₁₅₀ := (217527 / 250000)) (b₂₅₀ := (881291 / 1000000)) (a₆₀₀ := (223847 / 250000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip02 : ∀ b ∈ Icc ((137 / 5000) : ℝ) (149 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-8657 / 1000)) (c := (-4857 / 100000)) (m := (143 / 5000)) (h := (3 / 2500)) (f := (1 / 10)) (w := (-5408059 / 100000))
    (d := 469) (K := (101 / 10000)) (s := (327 / 100000000)) (k := 335) (M := (748 / 125)) (a₅ := (38607 / 50000)) (b₅ := (392657 / 500000))
    (b₁₀ := (800371 / 1000000)) (a₃₀ := (814489 / 1000000)) (b₁₅₀ := (431009 / 500000)) (b₂₅₀ := (109271 / 125000)) (a₆₀₀ := (178109 / 200000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip03 : ∀ b ∈ Icc ((149 / 5000) : ℝ) (329 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-8389 / 1000)) (c := (-283 / 5000)) (m := (627 / 20000)) (h := (31 / 20000)) (f := (1 / 5)) (w := (-132181 / 2500))
    (d := 413) (K := (101 / 10000)) (s := (7 / 1250000)) (k := 349) (M := (3981 / 1000)) (a₅ := (756049 / 1000000)) (b₅ := (772109 / 1000000))
    (b₁₀ := (12316 / 15625)) (a₃₀ := (801957 / 1000000)) (b₁₅₀ := (85447 / 100000)) (b₂₅₀ := (867577 / 1000000)) (a₆₀₀ := (27657 / 31250)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip04 : ∀ b ∈ Icc ((329 / 10000) : ℝ) (363 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-8089 / 1000)) (c := (-6649 / 100000)) (m := (173 / 5000)) (h := (17 / 10000)) (f := (1 / 10)) (w := (-5162493 / 100000))
    (d := 358) (K := (101 / 10000)) (s := (3 / 200000)) (k := 294) (M := (6091 / 1000)) (a₅ := (18489 / 25000)) (b₅ := (189009 / 250000))
    (b₁₀ := (30939 / 40000)) (a₃₀ := (39463 / 50000)) (b₁₅₀ := (845551 / 1000000)) (b₂₅₀ := (429941 / 500000)) (a₆₀₀ := (879929 / 1000000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip05 : ∀ b ∈ Icc ((363 / 10000) : ℝ) (397 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-974 / 125)) (c := (-7727 / 100000)) (m := (19 / 500)) (h := (17 / 10000)) (f := (1 / 10)) (w := (-504919 / 10000))
    (d := 311) (K := (101 / 10000)) (s := (17 / 400000)) (k := 225) (M := (3083 / 500)) (a₅ := (724177 / 1000000)) (b₅ := (739563 / 1000000))
    (b₁₀ := (94801 / 125000)) (a₃₀ := (388783 / 500000)) (b₁₅₀ := (209187 / 250000)) (b₂₅₀ := (852409 / 1000000)) (a₆₀₀ := (437883 / 500000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip06 : ∀ b ∈ Icc ((397 / 10000) : ℝ) (441 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-934 / 125)) (c := (-2251 / 25000)) (m := (419 / 10000)) (h := (11 / 5000)) (f := (1 / 10)) (w := (-4936951 / 100000))
    (d := 267) (K := (101 / 10000)) (s := (343 / 10000000)) (k := 226) (M := (3111 / 500)) (a₅ := (705689 / 1000000)) (b₅ := (181033 / 250000))
    (b₁₀ := (148867 / 200000)) (a₃₀ := (11933 / 15625)) (b₁₅₀ := (414409 / 500000)) (b₂₅₀ := (422899 / 500000)) (a₆₀₀ := (108947 / 125000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip07 : ∀ b ∈ Icc ((441 / 10000) : ℝ) (489 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-7119 / 1000)) (c := (-2641 / 25000)) (m := (93 / 2000)) (h := (3 / 1250)) (f := (1 / 10)) (w := (-1206097 / 25000))
    (d := 225) (K := (101 / 10000)) (s := (111 / 10000000)) (k := 182) (M := (6307 / 1000)) (a₅ := (687249 / 1000000)) (b₅ := (176417 / 250000))
    (b₁₀ := (181893 / 250000)) (a₃₀ := (37509 / 50000)) (b₁₅₀ := (102483 / 125000)) (b₂₅₀ := (838543 / 1000000)) (a₆₀₀ := (217133 / 250000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip08 : ∀ b ∈ Icc ((489 / 10000) : ℝ) (537 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-847 / 125)) (c := (-153 / 1250)) (m := (513 / 10000)) (h := (3 / 1250)) (f := (1 / 20)) (w := (-189019 / 4000))
    (d := 190) (K := (101 / 10000)) (s := (151 / 5000000)) (k := 135) (M := (1469 / 200)) (a₅ := (670423 / 1000000)) (b₅ := (34363 / 50000))
    (b₁₀ := (710953 / 1000000)) (a₃₀ := (147627 / 200000)) (b₁₅₀ := (811619 / 1000000)) (b₂₅₀ := (208037 / 250000)) (a₆₀₀ := (216741 / 250000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip09 : ∀ b ∈ Icc ((537 / 10000) : ℝ) (599 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-6411 / 1000)) (c := (-3553 / 25000)) (m := (71 / 1250)) (h := (31 / 10000)) (f := (1 / 10)) (w := (-289433 / 6250))
    (d := 157) (K := (101 / 10000)) (s := (63 / 5000000)) (k := 128) (M := (6477 / 1000)) (a₅ := (650681 / 1000000)) (b₅ := (134069 / 200000))
    (b₁₀ := (695767 / 1000000)) (a₃₀ := (362201 / 500000)) (b₁₅₀ := (402337 / 500000)) (b₂₅₀ := (827053 / 1000000)) (a₆₀₀ := (173357 / 200000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip10 : ∀ b ∈ Icc ((599 / 10000) : ℝ) (17 / 250), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-2987 / 500)) (c := (-1053 / 6250)) (m := (1279 / 20000)) (h := (81 / 20000)) (f := (1 / 10)) (w := (-1132981 / 25000))
    (d := 123) (K := (101 / 10000)) (s := (319 / 10000000)) (k := 114) (M := (6559 / 1000)) (a₅ := (156991 / 250000)) (b₅ := (162641 / 250000))
    (b₁₀ := (10596 / 15625)) (a₃₀ := (177333 / 250000)) (b₁₅₀ := (797571 / 1000000)) (b₂₅₀ := (822353 / 1000000)) (a₆₀₀ := (433313 / 500000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip11 : ∀ b ∈ Icc ((17 / 250) : ℝ) (157 / 2000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-273 / 50)) (c := (-20369 / 100000)) (m := (293 / 4000)) (h := (21 / 4000)) (f := (1 / 10)) (w := (-4434411 / 100000))
    (d := (446 / 5)) (K := (101 / 10000)) (s := (169 / 5000000)) (k := (474 / 5)) (M := (6661 / 1000)) (a₅ := (301463 / 500000)) (b₅ := (125561 / 200000))
    (b₁₀ := (82263 / 125000)) (a₃₀ := (693983 / 1000000)) (b₁₅₀ := (12362 / 15625)) (b₂₅₀ := (409831 / 500000)) (a₆₀₀ := (1391 / 1600)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip12 : ∀ b ∈ Icc ((157 / 2000) : ℝ) (921 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-609 / 125)) (c := (-25023 / 100000)) (m := (853 / 10000)) (h := (17 / 2500)) (f := (1 / 5)) (w := (-2173513 / 50000))
    (d := (579 / 10)) (K := (101 / 10000)) (s := (139 / 25000000)) (k := (967 / 10)) (M := (621 / 125)) (a₅ := (288269 / 500000)) (b₅ := (301349 / 500000))
    (b₁₀ := (1591 / 2500)) (a₃₀ := (679979 / 1000000)) (b₁₅₀ := (197157 / 250000)) (b₂₅₀ := (413309 / 500000)) (a₆₀₀ := (175527 / 200000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip13 : ∀ b ∈ Icc ((921 / 10000) : ℝ) (1071 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-4263 / 1000)) (c := (-15321 / 50000)) (m := (249 / 2500)) (h := (3 / 400)) (f := (1 / 5)) (w := (-4284117 / 100000))
    (d := (319 / 10)) (K := (101 / 10000)) (s := (109 / 5000000)) (k := (453 / 5)) (M := (5027 / 1000)) (a₅ := (110797 / 200000)) (b₅ := (288241 / 500000))
    (b₁₀ := (153621 / 250000)) (a₃₀ := (335589 / 500000)) (b₁₅₀ := (398721 / 500000)) (b₂₅₀ := (168457 / 200000)) (a₆₀₀ := (13999 / 15625)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip14 : ∀ b ∈ Icc ((1071 / 10000) : ℝ) (1221 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-3711 / 1000)) (c := (-1142 / 3125)) (m := (573 / 5000)) (h := (3 / 400)) (f := (1 / 5)) (w := (-850303 / 20000))
    (d := (129 / 10)) (K := (101 / 10000)) (s := (143 / 5000000)) (k := (863 / 10)) (M := (203 / 40)) (a₅ := (536847 / 1000000)) (b₅ := (277021 / 500000))
    (b₁₀ := (596737 / 1000000)) (a₃₀ := (668133 / 1000000)) (b₁₅₀ := (813221 / 1000000)) (b₂₅₀ := (432779 / 500000)) (a₆₀₀ := (925169 / 1000000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip15 : ∀ b ∈ Icc ((1221 / 10000) : ℝ) (681 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-3247 / 1000)) (c := (-4219 / 10000)) (m := (2583 / 20000)) (h := (141 / 20000)) (f := (1 / 5)) (w := (-1060723 / 25000))
    (d := (113 / 500)) (K := (101 / 10000)) (s := (307 / 10000000)) (k := (419 / 5)) (M := (5117 / 1000)) (a₅ := (104939 / 200000)) (b₅ := (536953 / 1000000))
    (b₁₀ := (73047 / 125000)) (a₃₀ := (334131 / 500000)) (b₁₅₀ := (833859 / 1000000)) (b₂₅₀ := (44697 / 50000)) (a₆₀₀ := (15053 / 15625)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip16 : ∀ b ∈ Icc ((681 / 5000) : ℝ) (1503 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-2859 / 1000)) (c := (-11867 / 25000)) (m := (573 / 4000)) (h := (141 / 20000)) (f := (1 / 5)) (w := (-4249951 / 100000))
    (d := (93 / 10)) (K := (101 / 10000)) (s := (201 / 10000000)) (k := (899 / 10)) (M := (2563 / 500)) (a₅ := (103113 / 200000)) (b₅ := (131183 / 250000))
    (b₁₀ := (576683 / 1000000)) (a₃₀ := (669761 / 1000000)) (b₁₅₀ := (2149 / 2500)) (b₂₅₀ := (464099 / 500000)) (a₆₀₀ := (100721 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip17 : ∀ b ∈ Icc ((1503 / 10000) : ℝ) (409 / 2500), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-317 / 125)) (c := (-5231 / 10000)) (m := (3139 / 20000)) (h := (133 / 20000)) (f := (1 / 10)) (w := (-853449 / 20000))
    (d := (157 / 10)) (K := (101 / 10000)) (s := (127 / 10000000)) (k := (183 / 2)) (M := (7467 / 1000)) (a₅ := (127329 / 250000)) (b₅ := (515633 / 1000000))
    (b₁₀ := (572249 / 1000000)) (a₃₀ := (674987 / 1000000)) (b₁₅₀ := (222119 / 250000)) (b₂₅₀ := (965917 / 1000000)) (a₆₀₀ := (52943 / 50000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip18 : ∀ b ∈ Icc ((409 / 2500) : ℝ) (1769 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-2273 / 1000)) (c := (-56607 / 100000)) (m := (681 / 4000)) (h := (133 / 20000)) (f := (1 / 5)) (w := (-4291023 / 100000))
    (d := 20) (K := 138) (s := (31 / 1000000)) (k := 98) (M := (1289 / 250)) (a₅ := (504869 / 1000000)) (b₅ := (254673 / 500000))
    (b₁₀ := (570733 / 1000000)) (a₃₀ := (682837 / 1000000)) (b₁₅₀ := (460737 / 500000)) (b₂₅₀ := (100863 / 100000)) (a₆₀₀ := (6967 / 6250)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip19 : ∀ b ∈ Icc ((1769 / 10000) : ℝ) (947 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-413 / 200)) (c := (-30139 / 50000)) (m := (3663 / 20000)) (h := (1 / 160)) (f := (1 / 10)) (w := (-4318613 / 100000))
    (d := (114 / 5)) (K := 244) (s := (431 / 10000000)) (k := (486 / 5)) (M := (1977 / 250)) (a₅ := (100409 / 200000)) (b₅ := (252457 / 500000))
    (b₁₀ := (572479 / 1000000)) (a₃₀ := (34661 / 50000)) (b₁₅₀ := (956117 / 1000000)) (b₂₅₀ := (4213 / 4000)) (a₆₀₀ := (58883 / 50000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip20 : ∀ b ∈ Icc ((947 / 5000) : ℝ) (2019 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-953 / 500)) (c := (-12657 / 20000)) (m := (3913 / 20000)) (h := (1 / 160)) (f := (1 / 10)) (w := (-4348083 / 100000))
    (d := (122 / 5)) (K := 346) (s := (233 / 5000000)) (k := 101) (M := (8159 / 1000)) (a₅ := (50021 / 100000)) (b₅ := (502069 / 1000000))
    (b₁₀ := (575349 / 1000000)) (a₃₀ := (704927 / 1000000)) (b₁₅₀ := (198799 / 200000)) (b₂₅₀ := (110199 / 100000)) (a₆₀₀ := (4973 / 4000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip21 : ∀ b ∈ Icc ((2019 / 10000) : ℝ) (267 / 1250), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-224 / 125)) (c := (-3279 / 5000)) (m := (831 / 4000)) (h := (117 / 20000)) (f := (1 / 10)) (w := (-2189019 / 50000))
    (d := (251 / 10)) (K := 396) (s := (219 / 5000000)) (k := (484 / 5)) (M := (4247 / 500)) (a₅ := (62397 / 125000)) (b₅ := (100049 / 200000))
    (b₁₀ := (115767 / 200000)) (a₃₀ := (359137 / 500000)) (b₁₅₀ := (103221 / 100000)) (b₂₅₀ := (57561 / 50000)) (a₆₀₀ := (16439 / 12500)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip22 : ∀ b ∈ Icc ((267 / 1250) : ℝ) (2253 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-859 / 500)) (c := (-33579 / 50000)) (m := (4389 / 20000)) (h := (117 / 20000)) (f := (1 / 10)) (w := (-4407479 / 100000))
    (d := (126 / 5)) (K := 453) (s := (169 / 2500000)) (k := (488 / 5)) (M := (4411 / 500)) (a₅ := (99711 / 200000)) (b₅ := (499191 / 1000000))
    (b₁₀ := (582823 / 1000000)) (a₃₀ := (91493 / 125000)) (b₁₅₀ := (53639 / 50000)) (b₂₅₀ := (120363 / 100000)) (a₆₀₀ := (34699 / 25000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip23 : ∀ b ∈ Icc ((2253 / 10000) : ℝ) (1191 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-837 / 500)) (c := (-34073 / 50000)) (m := (927 / 4000)) (h := (129 / 20000)) (f := (1 / 10)) (w := (-2219087 / 50000))
    (d := (247 / 10)) (K := 540) (s := (653 / 10000000)) (k := 108) (M := (913 / 100)) (a₅ := (498157 / 1000000)) (b₅ := (249287 / 500000))
    (b₁₀ := (146897 / 250000)) (a₃₀ := (746527 / 1000000)) (b₁₅₀ := (28 / 25)) (b₂₅₀ := (31623 / 25000)) (a₆₀₀ := (146611 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip24 : ∀ b ∈ Icc ((1191 / 5000) : ℝ) (2511 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-208 / 125)) (c := (-68381 / 100000)) (m := (4893 / 20000)) (h := (129 / 20000)) (f := (1 / 10)) (w := (-4469377 / 100000))
    (d := (237 / 10)) (K := 565) (s := (413 / 10000000)) (k := 105) (M := (4801 / 500)) (a₅ := (248911 / 500000)) (b₅ := (19927 / 40000))
    (b₁₀ := (592467 / 1000000)) (a₃₀ := (763371 / 1000000)) (b₁₅₀ := (23389 / 20000)) (b₂₅₀ := (2659 / 2000)) (a₆₀₀ := (77913 / 50000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip25 : ∀ b ∈ Icc ((2511 / 10000) : ℝ) (1327 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-211 / 125)) (c := (-33887 / 50000)) (m := (1033 / 4000)) (h := (143 / 20000)) (f := (1 / 10)) (w := (-2250249 / 50000))
    (d := (221 / 10)) (K := 621) (s := (269 / 100000000)) (k := 112) (M := (201 / 20)) (a₅ := (99457 / 200000)) (b₅ := (248923 / 500000))
    (b₁₀ := (597723 / 1000000)) (a₃₀ := (156141 / 200000)) (b₁₅₀ := (122641 / 100000)) (b₂₅₀ := (4389 / 3125)) (a₆₀₀ := (41411 / 25000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip26 : ∀ b ∈ Icc ((1327 / 5000) : ℝ) (2797 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-218 / 125)) (c := (-16571 / 25000)) (m := (5451 / 20000)) (h := (143 / 20000)) (f := (1 / 10)) (w := (-4530637 / 100000))
    (d := (201 / 10)) (K := 611) (s := (223 / 50000000)) (k := 106) (M := (1073 / 100)) (a₅ := (496347 / 1000000)) (b₅ := (99461 / 200000))
    (b₁₀ := (30127 / 50000)) (a₃₀ := (400049 / 500000)) (b₁₅₀ := (128511 / 100000)) (b₂₅₀ := (148249 / 100000)) (a₆₀₀ := (44297 / 25000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip27 : ∀ b ∈ Icc ((2797 / 10000) : ℝ) (591 / 2000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-183 / 100)) (c := (-63873 / 100000)) (m := (719 / 2500)) (h := (79 / 10000)) (f := (1 / 10)) (w := (-911791 / 20000))
    (d := (88 / 5)) (K := 630) (s := (837 / 10000000)) (k := 109) (M := (569 / 50)) (a₅ := (61831 / 125000)) (b₅ := (496377 / 1000000))
    (b₁₀ := (607089 / 1000000)) (a₃₀ := (819331 / 1000000)) (b₁₅₀ := (67571 / 50000)) (b₂₅₀ := (157161 / 100000)) (a₆₀₀ := (18939 / 10000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip28 : ∀ b ∈ Icc ((591 / 2000) : ℝ) (3113 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1943 / 1000)) (c := (-60531 / 100000)) (m := (1517 / 5000)) (h := (79 / 10000)) (f := (1 / 10)) (w := (-916899 / 20000))
    (d := (74 / 5)) (K := 589) (s := (687 / 10000000)) (k := (496 / 5)) (M := (617 / 50)) (a₅ := (246031 / 500000)) (b₅ := (61833 / 125000))
    (b₁₀ := (305283 / 500000)) (a₃₀ := (839949 / 1000000)) (b₁₅₀ := (141857 / 100000)) (b₂₅₀ := (41577 / 25000)) (a₆₀₀ := (203567 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip29 : ∀ b ∈ Icc ((3113 / 10000) : ℝ) (3287 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-2077 / 1000)) (c := (-56353 / 100000)) (m := (8 / 25)) (h := (87 / 10000)) (f := (1 / 10)) (w := (-4606407 / 100000))
    (d := (117 / 10)) (K := 576) (s := (51 / 1250000)) (k := (492 / 5)) (M := (663 / 50)) (a₅ := (488107 / 1000000)) (b₅ := (492097 / 1000000))
    (b₁₀ := (613007 / 1000000)) (a₃₀ := (429791 / 500000)) (b₁₅₀ := (9331 / 6250)) (b₂₅₀ := (176591 / 100000)) (a₆₀₀ := (109211 / 50000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip30 : ∀ b ∈ Icc ((3287 / 10000) : ℝ) (3461 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1113 / 500)) (c := (-25727 / 50000)) (m := (1687 / 5000)) (h := (87 / 10000)) (f := (1 / 20)) (w := (-288989 / 6250))
    (d := (839 / 100)) (K := 517) (s := (23 / 250000)) (k := (436 / 5)) (M := (1811 / 100)) (a₅ := (241453 / 500000)) (b₅ := (122029 / 250000))
    (b₁₀ := (613833 / 1000000)) (a₃₀ := (87963 / 100000)) (b₁₅₀ := (15671 / 10000)) (b₂₅₀ := (23377 / 12500)) (a₆₀₀ := (235477 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip31 : ∀ b ∈ Icc ((3461 / 10000) : ℝ) (3687 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-12 / 5)) (c := (-4541 / 10000)) (m := (1787 / 5000)) (h := (113 / 10000)) (f := (1 / 10)) (w := (-4636887 / 100000))
    (d := (118 / 25)) (K := 533) (s := (97 / 2000000)) (k := (493 / 5)) (M := (309 / 20)) (a₅ := (237229 / 500000)) (b₅ := (483013 / 1000000))
    (b₁₀ := (613967 / 1000000)) (a₃₀ := (448999 / 500000)) (b₁₅₀ := (16627 / 10000)) (b₂₅₀ := (200729 / 100000)) (a₆₀₀ := (253257 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip32 : ∀ b ∈ Icc ((3687 / 10000) : ℝ) (3937 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1301 / 500)) (c := (-37953 / 100000)) (m := (953 / 2500)) (h := (1 / 80)) (f := (1 / 10)) (w := (-464317 / 10000))
    (d := (79 / 125)) (K := 472) (s := (73 / 1000000)) (k := (458 / 5)) (M := (1713 / 100)) (a₅ := (57859 / 125000)) (b₅ := (59313 / 125000))
    (b₁₀ := (306337 / 500000)) (a₃₀ := (459317 / 500000)) (b₁₅₀ := (88303 / 50000)) (b₂₅₀ := (215947 / 100000)) (a₆₀₀ := (11089 / 4000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip33 : ∀ b ∈ Icc ((3937 / 10000) : ℝ) (4187 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-14 / 5)) (c := (-30161 / 100000)) (m := (2031 / 5000)) (h := (1 / 80)) (f := (1 / 20)) (w := (-4639853 / 100000))
    (d := (321 / 100)) (K := 382) (s := (259 / 100000000)) (k := (761 / 10)) (M := (2387 / 100)) (a₅ := (112321 / 250000)) (b₅ := (462859 / 1000000))
    (b₁₀ := (121617 / 200000)) (a₃₀ := (468571 / 500000)) (b₁₅₀ := (37327 / 20000)) (b₂₅₀ := (28893 / 12500)) (a₆₀₀ := (76201 / 25000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip34 : ∀ b ∈ Icc ((4187 / 10000) : ℝ) (282 / 625), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-751 / 250)) (c := (-5397 / 25000)) (m := (8699 / 20000)) (h := (13 / 800)) (f := (1 / 10)) (w := (-4625139 / 100000))
    (d := (173 / 25)) (K := 352) (s := (89 / 2000000)) (k := (811 / 10)) (M := (523 / 25)) (a₅ := (429511 / 1000000)) (b₅ := (449427 / 1000000))
    (b₁₀ := (15019 / 25000)) (a₃₀ := (475817 / 500000)) (b₁₅₀ := (7971 / 4000)) (b₂₅₀ := (250929 / 100000)) (a₆₀₀ := (83397 / 25000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip35 : ∀ b ∈ Icc ((282 / 625) : ℝ) (2467 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-323 / 100)) (c := (-11351 / 100000)) (m := (4723 / 10000)) (h := (211 / 10000)) (f := (1 / 10)) (w := (-918419 / 20000))
    (d := (53 / 5)) (K := 300) (s := (67 / 12500000)) (k := (827 / 10)) (M := (2297 / 100)) (a₅ := (401279 / 1000000)) (b₅ := (107421 / 250000))
    (b₁₀ := (293727 / 500000)) (a₃₀ := (964383 / 1000000)) (b₁₅₀ := (6716 / 3125)) (b₂₅₀ := (69129 / 25000)) (a₆₀₀ := (186313 / 50000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip36 : ∀ b ∈ Icc ((2467 / 5000) : ℝ) (5401 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-3443 / 1000)) (c := (-21 / 2500)) (m := (2067 / 4000)) (h := (467 / 20000)) (f := (1 / 10)) (w := (-1134629 / 25000))
    (d := (133 / 10)) (K := 211) (s := (171 / 1000000)) (k := (701 / 10)) (M := (261 / 10)) (a₅ := (73671 / 200000)) (b₅ := (401287 / 1000000))
    (b₁₀ := (141229 / 250000)) (a₃₀ := (121187 / 125000)) (b₁₅₀ := (231239 / 100000)) (b₂₅₀ := (304707 / 100000)) (a₆₀₀ := (212957 / 50000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip37 : ∀ b ∈ Icc ((5401 / 10000) : ℝ) (1467 / 2500), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-361 / 100)) (c := (4079 / 50000)) (m := (11269 / 20000)) (h := (467 / 20000)) (f := (1 / 20)) (w := (-1118333 / 25000))
    (d := (29 / 2)) (K := 129) (s := (81 / 500000)) (k := (273 / 5)) (M := (857 / 25)) (a₅ := (335427 / 1000000)) (b₅ := (368277 / 1000000))
    (b₁₀ := (535501 / 1000000)) (a₃₀ := (23997 / 25000)) (b₁₅₀ := (246817 / 100000)) (b₂₅₀ := (66617 / 20000)) (a₆₀₀ := (61101 / 12500)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip38 : ∀ b ∈ Icc ((1467 / 2500) : ℝ) (259 / 400), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-3739 / 1000)) (c := (15747 / 100000)) (m := (12343 / 20000)) (h := (607 / 20000)) (f := (1 / 10)) (w := (-1099081 / 25000))
    (d := (141 / 10)) (K := (947 / 10)) (s := (67 / 500000)) (k := (282 / 5)) (M := (3051 / 100)) (a₅ := (29481 / 100000)) (b₅ := (335493 / 1000000))
    (b₁₀ := (12597 / 25000)) (a₃₀ := (47029 / 50000)) (b₁₅₀ := (133337 / 50000)) (b₂₅₀ := (371217 / 100000)) (a₆₀₀ := (556859 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip39 : ∀ b ∈ Icc ((259 / 400) : ℝ) (454 / 625), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-383 / 100)) (c := (21633 / 100000)) (m := (13739 / 20000)) (h := (789 / 20000)) (f := (1 / 10)) (w := (-215277 / 5000))
    (d := (59 / 5)) (K := (653 / 10)) (s := (221 / 10000000)) (k := (288 / 5)) (M := (3063 / 100)) (a₅ := (49483 / 200000)) (b₅ := (294793 / 1000000))
    (b₁₀ := (461779 / 1000000)) (a₃₀ := (909233 / 1000000)) (b₁₅₀ := (292691 / 100000)) (b₂₅₀ := (424189 / 100000)) (a₆₀₀ := (654313 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip40 : ∀ b ∈ Icc ((454 / 625) : ℝ) (1017 / 1250), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-3851 / 1000)) (c := (5777 / 25000)) (m := (77 / 100)) (h := (109 / 2500)) (f := (1 / 10)) (w := (-4224879 / 100000))
    (d := (189 / 25)) (K := (321 / 10)) (s := (111 / 1000000)) (k := (251 / 5)) (M := (147 / 5)) (a₅ := (25423 / 125000)) (b₅ := (247291 / 1000000))
    (b₁₀ := (81829 / 200000)) (a₃₀ := (43691 / 50000)) (b₁₅₀ := (40459 / 12500)) (b₂₅₀ := (245229 / 50000)) (a₆₀₀ := (800801 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip41 : ∀ b ∈ Icc ((1017 / 1250) : ℝ) (542 / 625), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-763 / 200)) (c := (4037 / 20000)) (m := (2101 / 2500)) (h := (67 / 2500)) (f := (3 / 100)) (w := (-1046389 / 25000))
    (d := (181 / 50)) (K := (101 / 10000)) (s := (69 / 1250000)) (k := (259 / 10)) (M := (639 / 20)) (a₅ := (90359 / 500000)) (b₅ := (101699 / 500000))
    (b₁₀ := (35749 / 100000)) (a₃₀ := (854703 / 1000000)) (b₁₅₀ := (69023 / 20000)) (b₂₅₀ := (268733 / 50000)) (a₆₀₀ := (999921 / 100000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip42 : ∀ b ∈ Icc ((542 / 625) : ℝ) (89 / 100), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-189 / 50)) (c := (4293 / 25000)) (m := (4393 / 5000)) (h := (57 / 5000)) (f := (1 / 200)) (w := (-2087927 / 50000))
    (d := (149 / 100)) (K := (101 / 10000)) (s := (577 / 10000000)) (k := (103 / 10)) (M := (3207 / 100)) (a₅ := (17203 / 100000)) (b₅ := (4519 / 25000))
    (b₁₀ := (329727 / 1000000)) (a₃₀ := (847541 / 1000000)) (b₁₅₀ := (177507 / 50000)) (b₂₅₀ := (559359 / 100000)) (a₆₀₀ := (114859 / 10000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip43 : ∀ b ∈ Icc ((23 / 25) : ℝ) (47 / 50), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1859 / 500)) (c := (2889 / 25000)) (m := (93 / 100)) (h := (1 / 100)) (f := (1 / 200)) (w := (-2087711 / 50000))
    (d := (129 / 100)) (K := (101 / 10000)) (s := (139 / 1000000)) (k := (813 / 100)) (M := (577 / 20)) (a₅ := (30933 / 200000)) (b₅ := (10083 / 62500))
    (b₁₀ := (76313 / 250000)) (a₃₀ := (166681 / 200000)) (b₁₅₀ := (189173 / 50000)) (b₂₅₀ := (611543 / 100000)) (a₆₀₀ := (65997 / 5000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip44 : ∀ b ∈ Icc ((47 / 50) : ℝ) (483 / 500), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-921 / 250)) (c := (4177 / 50000)) (m := (953 / 1000)) (h := (13 / 1000)) (f := (1 / 200)) (w := (-835951 / 20000))
    (d := (62 / 25)) (K := (101 / 10000)) (s := (129 / 10000000)) (k := (51 / 5)) (M := (2717 / 100)) (a₅ := (29307 / 200000)) (b₅ := (154657 / 1000000))
    (b₁₀ := (148357 / 500000)) (a₃₀ := (3309 / 4000)) (b₁₅₀ := (979 / 250)) (b₂₅₀ := (641429 / 100000)) (a₆₀₀ := (557 / 40)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip45 : ∀ b ∈ Icc ((483 / 500) : ℝ) (4999 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1817 / 500)) (c := (439 / 12500)) (m := (9829 / 10000)) (h := (169 / 10000)) (f := (1 / 100)) (w := (-837879 / 20000))
    (d := (397 / 100)) (K := (101 / 10000)) (s := (271 / 5000000)) (k := (25 / 2)) (M := (2477 / 100)) (a₅ := (68413 / 500000)) (b₅ := (146519 / 1000000))
    (b₁₀ := (71553 / 250000)) (a₃₀ := (820667 / 1000000)) (b₁₅₀ := (410203 / 100000)) (b₂₅₀ := (341801 / 50000)) (a₆₀₀ := (149409 / 10000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip46 : ∀ b ∈ Icc ((4999 / 5000) : ℝ) (10437 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-889 / 250)) (c := (-539 / 12500)) (m := (4087 / 4000)) (h := (439 / 20000)) (f := (1 / 50)) (w := (-4208373 / 100000))
    (d := (29 / 5)) (K := (101 / 10000)) (s := (897 / 10000000)) (k := 15) (M := (108 / 5)) (a₅ := (31397 / 250000)) (b₅ := (136793 / 1000000))
    (b₁₀ := (273547 / 1000000)) (a₃₀ := (814901 / 1000000)) (b₁₅₀ := (437141 / 100000)) (b₂₅₀ := (372507 / 50000)) (a₆₀₀ := (163993 / 10000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip47 : ∀ b ∈ Icc ((10437 / 10000) : ℝ) (688 / 625), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1713 / 500)) (c := (-8969 / 50000)) (m := (4289 / 4000)) (h := (571 / 20000)) (f := (3 / 100)) (w := (-169727 / 4000))
    (d := (797 / 100)) (K := (101 / 10000)) (s := (219 / 10000000)) (k := (88 / 5)) (M := (357 / 20)) (a₅ := (28287 / 250000)) (b₅ := (31379 / 250000))
    (b₁₀ := (4043 / 15625)) (a₃₀ := (203319 / 250000)) (b₁₅₀ := (239131 / 50000)) (b₂₅₀ := (419611 / 50000)) (a₆₀₀ := (46417 / 2500)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip48 : ∀ b ∈ Icc ((688 / 625) : ℝ) (47 / 40), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1591 / 500)) (c := (-44959 / 100000)) (m := (11379 / 10000)) (h := (371 / 10000)) (f := (1 / 10)) (w := (-2151787 / 50000))
    (d := (52 / 5)) (K := (101 / 10000)) (s := (73 / 2000000)) (k := (199 / 10)) (M := (1209 / 100)) (a₅ := (25131 / 250000)) (b₅ := (112967 / 1000000))
    (b₁₀ := (242283 / 1000000)) (a₃₀ := (202991 / 250000)) (b₁₅₀ := (3418 / 625)) (b₂₅₀ := (498349 / 50000)) (a₆₀₀ := (219639 / 10000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip49 : ∀ b ∈ Icc ((47 / 40) : ℝ) (2543 / 2000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-663 / 250)) (c := (-107747 / 100000)) (m := (4893 / 4000)) (h := (193 / 4000)) (f := (2 / 5)) (w := (-4402271 / 100000))
    (d := (63 / 5)) (K := (499 / 50)) (s := (297 / 10000000)) (k := (241 / 10)) (M := (6581 / 1000)) (a₅ := (904381 / 10000000)) (b₅ := (100011 / 1000000))
    (b₁₀ := (225817 / 1000000)) (a₃₀ := (164211 / 200000)) (b₁₅₀ := (136629 / 20000)) (b₂₅₀ := (32699 / 2500)) (a₆₀₀ := (55477 / 2000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip50 : ∀ b ∈ Icc ((2543 / 2000) : ℝ) (2697 / 2000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-181 / 100)) (c := (-214529 / 100000)) (m := (131 / 100)) (h := (77 / 2000)) (f := (1 / 5)) (w := (-1128869 / 25000))
    (d := (133 / 10)) (K := 38) (s := (21 / 500000)) (k := (229 / 10)) (M := (1711 / 250)) (a₅ := (223251 / 2500000)) (b₅ := (181381 / 2000000))
    (b₁₀ := (113701 / 500000)) (a₃₀ := (442537 / 500000)) (b₁₅₀ := (438251 / 50000)) (b₂₅₀ := (174549 / 10000)) (a₆₀₀ := (99811 / 2500)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip51 : ∀ b ∈ Icc ((2697 / 2000) : ℝ) (2851 / 2000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-251 / 200)) (c := (-5781 / 2000)) (m := (1387 / 1000)) (h := (77 / 2000)) (f := (2 / 5)) (w := (-4614439 / 100000))
    (d := (123 / 10)) (K := (149 / 2)) (s := (383 / 10000000)) (k := (283 / 10)) (M := (6353 / 1000)) (a₅ := (895873 / 10000000)) (b₅ := (460331 / 5000000))
    (b₁₀ := (247297 / 1000000)) (a₃₀ := (20073 / 20000)) (b₁₅₀ := (117419 / 10000)) (b₂₅₀ := (243211 / 10000)) (a₆₀₀ := (570193 / 10000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip52 : ∀ b ∈ Icc ((2851 / 2000) : ℝ) (7489 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-227 / 200)) (c := (-305979 / 100000)) (m := (29233 / 20000)) (h := (723 / 20000)) (f := (2 / 5)) (w := (-940069 / 20000))
    (d := (107 / 10)) (K := (402 / 5)) (s := (83 / 2500000)) (k := (287 / 10)) (M := (6537 / 1000)) (a₅ := (92229 / 1000000)) (b₅ := (477239 / 5000000))
    (b₁₀ := (67389 / 250000)) (a₃₀ := (11861 / 10000)) (b₁₅₀ := (38917 / 2500)) (b₂₅₀ := (41821 / 1250)) (a₆₀₀ := (848673 / 10000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip53 : ∀ b ∈ Icc ((7489 / 5000) : ℝ) (15701 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-577 / 500)) (c := (-60619 / 20000)) (m := (30679 / 20000)) (h := (723 / 20000)) (f := (1 / 5)) (w := (-190853 / 4000))
    (d := (224 / 25)) (K := (777 / 10)) (s := (673 / 100000000)) (k := (136 / 5)) (M := (7711 / 1000)) (a₅ := (23871 / 250000)) (b₅ := (986807 / 10000000))
    (b₁₀ := (18313 / 62500)) (a₃₀ := (6989 / 5000)) (b₁₅₀ := (12863 / 625)) (b₂₅₀ := (458971 / 10000)) (a₆₀₀ := (124201 / 1000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip54 : ∀ b ∈ Icc ((15701 / 10000) : ℝ) (33 / 20), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1227 / 1000)) (c := (-72899 / 25000)) (m := (32201 / 20000)) (h := (799 / 20000)) (f := (1 / 5)) (w := (-2416199 / 50000))
    (d := (178 / 25)) (K := (747 / 10)) (s := (531 / 10000000)) (k := (267 / 10)) (M := (4179 / 500)) (a₅ := (246793 / 2500000)) (b₅ := (101781 / 1000000))
    (b₁₀ := (159711 / 500000)) (a₃₀ := (329 / 200)) (b₁₅₀ := (139279 / 5000)) (b₂₅₀ := (647091 / 10000)) (a₆₀₀ := (45379 / 250)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip55 : ∀ b ∈ Icc ((33 / 20) : ℝ) (17299 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1341 / 1000)) (c := (-272767 / 100000)) (m := (33799 / 20000)) (h := (799 / 20000)) (f := (1 / 5)) (w := (-2440833 / 50000))
    (d := (263 / 50)) (K := (619 / 10)) (s := (21 / 5000000)) (k := 22) (M := (1161 / 125)) (a₅ := (101799 / 1000000)) (b₅ := (104007 / 1000000))
    (b₁₀ := (86249 / 250000)) (a₃₀ := (195747 / 100000)) (b₁₅₀ := (186769 / 5000)) (b₂₅₀ := (903879 / 10000)) (a₆₀₀ := (274407 / 1000)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip56 : ∀ b ∈ Icc ((17299 / 10000) : ℝ) (9169 / 5000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-373 / 250)) (c := (-49309 / 20000)) (m := (35637 / 20000)) (h := (1039 / 20000)) (f := (1 / 5)) (w := (-4920813 / 100000))
    (d := (333 / 100)) (K := (563 / 10)) (s := (11 / 1000000)) (k := (111 / 5)) (M := (1043 / 100)) (a₅ := (104111 / 1000000)) (b₅ := (10539 / 100000))
    (b₁₀ := (46961 / 125000)) (a₃₀ := (46201 / 20000)) (b₁₅₀ := (538943 / 10000)) (b₂₅₀ := (137521 / 1000)) (a₆₀₀ := (51426 / 125)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip57 : ∀ b ∈ Icc ((9169 / 5000) : ℝ) (19689 / 10000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-841 / 500)) (c := (-211579 / 100000)) (m := (38027 / 20000)) (h := (1351 / 20000)) (f := (1 / 5)) (w := (-989543 / 20000))
    (d := (129 / 100)) (K := (221 / 5)) (s := (11 / 625000)) (k := (98 / 5)) (M := (1221 / 100)) (a₅ := (10449 / 100000)) (b₅ := (105521 / 1000000))
    (b₁₀ := (8181 / 20000)) (a₃₀ := (141019 / 50000)) (b₁₅₀ := (846023 / 10000)) (b₂₅₀ := (231303 / 1000)) (a₆₀₀ := (85713 / 125)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip58 : ∀ b ∈ Icc ((19689 / 10000) : ℝ) (4289 / 2000), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-1881 / 1000)) (c := (-172283 / 100000)) (m := (20567 / 10000)) (h := (439 / 5000)) (f := (1 / 10)) (w := (-4952349 / 100000))
    (d := (133 / 250)) (K := (143 / 5)) (s := (377 / 5000000)) (k := (74 / 5)) (M := (412 / 25)) (a₅ := (62337 / 625000)) (b₅ := (104611 / 1000000))
    (b₁₀ := (110247 / 250000)) (a₃₀ := (178093 / 50000)) (b₁₅₀ := (73371 / 500)) (b₂₅₀ := (219421 / 500)) (a₆₀₀ := 1298) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip59 : ∀ b ∈ Icc ((4289 / 2000) : ℝ) (1483 / 625), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-2043 / 1000)) (c := (-17187 / 12500)) (m := (45173 / 20000)) (h := (2283 / 20000)) (f := (1 / 10)) (w := (-2463911 / 50000))
    (d := (43 / 25)) (K := (73 / 5)) (s := (13 / 125000)) (k := (941 / 100)) (M := (999 / 50)) (a₅ := (903813 / 10000000)) (b₅ := (199571 / 2000000))
    (b₁₀ := (14629 / 31250)) (a₃₀ := (58173 / 12500)) (b₁₅₀ := (36133 / 125)) (b₂₅₀ := (194279 / 200)) (a₆₀₀ := (71748 / 25)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip60 : ∀ b ∈ Icc ((1483 / 625) : ℝ) (3337 / 1250), ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-2139 / 1000)) (c := (-28693 / 25000)) (m := (6303 / 2500)) (h := (371 / 2500)) (f := (1 / 20)) (w := (-2437957 / 50000))
    (d := (21 / 10)) (K := (501 / 100)) (s := (81 / 1250000)) (k := (489 / 100)) (M := (237 / 10)) (a₅ := (154387 / 2000000)) (b₅ := (22583 / 250000))
    (b₁₀ := (491147 / 1000000)) (a₃₀ := (79277 / 12500)) (b₁₅₀ := (677493 / 1000)) (b₂₅₀ := (264943 / 100)) (a₆₀₀ := (155007 / 20)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

lemma strip61 : ∀ b ∈ Icc ((3337 / 1250) : ℝ) 3, ∀ lam, 0 < lam → rateLik units200 b lam ≤ (-417391 / 10000) := by
  have h := units_strip (p := (-2173 / 1000)) (c := (-10577 / 10000)) (m := (7087 / 2500)) (h := (413 / 2500)) (f := (1 / 50)) (w := (-2406309 / 50000))
    (d := (19 / 10)) (K := (49 / 125)) (s := (253 / 100000000)) (k := (207 / 100)) (M := (1263 / 50)) (a₅ := (64031 / 1000000)) (b₅ := (771361 / 10000000))
    (b₁₀ := (2049 / 4000)) (a₃₀ := (921741 / 100000)) (b₁₅₀ := (34577 / 20)) (b₂₅₀ := (80039 / 10)) (a₆₀₀ := (54811 / 2)) (v := (-417391 / 10000))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by at_middle) (by at_middle) (by on_strip) (by at_middle) (by on_strip) (by on_strip)
    (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by on_strip) (by bends) (by norm_num)
    (by norm_num)
  norm_num at h ⊢
  exact h

/-- The strips below the peak. -/
lemma strips_below {b lam : ℝ} (h0 : (1 / 40) ≤ b) (h1 : b ≤ (89 / 100)) (hl : 0 < lam) :
    rateLik units200 b lam ≤ (-417391 / 10000) := by
  rcases le_total b (137 / 5000) with h | h0
  · exact strip01 b ⟨h0, h⟩ lam hl
  rcases le_total b (149 / 5000) with h | h0
  · exact strip02 b ⟨h0, h⟩ lam hl
  rcases le_total b (329 / 10000) with h | h0
  · exact strip03 b ⟨h0, h⟩ lam hl
  rcases le_total b (363 / 10000) with h | h0
  · exact strip04 b ⟨h0, h⟩ lam hl
  rcases le_total b (397 / 10000) with h | h0
  · exact strip05 b ⟨h0, h⟩ lam hl
  rcases le_total b (441 / 10000) with h | h0
  · exact strip06 b ⟨h0, h⟩ lam hl
  rcases le_total b (489 / 10000) with h | h0
  · exact strip07 b ⟨h0, h⟩ lam hl
  rcases le_total b (537 / 10000) with h | h0
  · exact strip08 b ⟨h0, h⟩ lam hl
  rcases le_total b (599 / 10000) with h | h0
  · exact strip09 b ⟨h0, h⟩ lam hl
  rcases le_total b (17 / 250) with h | h0
  · exact strip10 b ⟨h0, h⟩ lam hl
  rcases le_total b (157 / 2000) with h | h0
  · exact strip11 b ⟨h0, h⟩ lam hl
  rcases le_total b (921 / 10000) with h | h0
  · exact strip12 b ⟨h0, h⟩ lam hl
  rcases le_total b (1071 / 10000) with h | h0
  · exact strip13 b ⟨h0, h⟩ lam hl
  rcases le_total b (1221 / 10000) with h | h0
  · exact strip14 b ⟨h0, h⟩ lam hl
  rcases le_total b (681 / 5000) with h | h0
  · exact strip15 b ⟨h0, h⟩ lam hl
  rcases le_total b (1503 / 10000) with h | h0
  · exact strip16 b ⟨h0, h⟩ lam hl
  rcases le_total b (409 / 2500) with h | h0
  · exact strip17 b ⟨h0, h⟩ lam hl
  rcases le_total b (1769 / 10000) with h | h0
  · exact strip18 b ⟨h0, h⟩ lam hl
  rcases le_total b (947 / 5000) with h | h0
  · exact strip19 b ⟨h0, h⟩ lam hl
  rcases le_total b (2019 / 10000) with h | h0
  · exact strip20 b ⟨h0, h⟩ lam hl
  rcases le_total b (267 / 1250) with h | h0
  · exact strip21 b ⟨h0, h⟩ lam hl
  rcases le_total b (2253 / 10000) with h | h0
  · exact strip22 b ⟨h0, h⟩ lam hl
  rcases le_total b (1191 / 5000) with h | h0
  · exact strip23 b ⟨h0, h⟩ lam hl
  rcases le_total b (2511 / 10000) with h | h0
  · exact strip24 b ⟨h0, h⟩ lam hl
  rcases le_total b (1327 / 5000) with h | h0
  · exact strip25 b ⟨h0, h⟩ lam hl
  rcases le_total b (2797 / 10000) with h | h0
  · exact strip26 b ⟨h0, h⟩ lam hl
  rcases le_total b (591 / 2000) with h | h0
  · exact strip27 b ⟨h0, h⟩ lam hl
  rcases le_total b (3113 / 10000) with h | h0
  · exact strip28 b ⟨h0, h⟩ lam hl
  rcases le_total b (3287 / 10000) with h | h0
  · exact strip29 b ⟨h0, h⟩ lam hl
  rcases le_total b (3461 / 10000) with h | h0
  · exact strip30 b ⟨h0, h⟩ lam hl
  rcases le_total b (3687 / 10000) with h | h0
  · exact strip31 b ⟨h0, h⟩ lam hl
  rcases le_total b (3937 / 10000) with h | h0
  · exact strip32 b ⟨h0, h⟩ lam hl
  rcases le_total b (4187 / 10000) with h | h0
  · exact strip33 b ⟨h0, h⟩ lam hl
  rcases le_total b (282 / 625) with h | h0
  · exact strip34 b ⟨h0, h⟩ lam hl
  rcases le_total b (2467 / 5000) with h | h0
  · exact strip35 b ⟨h0, h⟩ lam hl
  rcases le_total b (5401 / 10000) with h | h0
  · exact strip36 b ⟨h0, h⟩ lam hl
  rcases le_total b (1467 / 2500) with h | h0
  · exact strip37 b ⟨h0, h⟩ lam hl
  rcases le_total b (259 / 400) with h | h0
  · exact strip38 b ⟨h0, h⟩ lam hl
  rcases le_total b (454 / 625) with h | h0
  · exact strip39 b ⟨h0, h⟩ lam hl
  rcases le_total b (1017 / 1250) with h | h0
  · exact strip40 b ⟨h0, h⟩ lam hl
  rcases le_total b (542 / 625) with h | h0
  · exact strip41 b ⟨h0, h⟩ lam hl
  exact strip42 b ⟨h0, h1⟩ lam hl

/-- The strips above the peak. -/
lemma strips_above {b lam : ℝ} (h0 : (23 / 25) ≤ b) (h1 : b ≤ 3) (hl : 0 < lam) :
    rateLik units200 b lam ≤ (-417391 / 10000) := by
  rcases le_total b (47 / 50) with h | h0
  · exact strip43 b ⟨h0, h⟩ lam hl
  rcases le_total b (483 / 500) with h | h0
  · exact strip44 b ⟨h0, h⟩ lam hl
  rcases le_total b (4999 / 5000) with h | h0
  · exact strip45 b ⟨h0, h⟩ lam hl
  rcases le_total b (10437 / 10000) with h | h0
  · exact strip46 b ⟨h0, h⟩ lam hl
  rcases le_total b (688 / 625) with h | h0
  · exact strip47 b ⟨h0, h⟩ lam hl
  rcases le_total b (47 / 40) with h | h0
  · exact strip48 b ⟨h0, h⟩ lam hl
  rcases le_total b (2543 / 2000) with h | h0
  · exact strip49 b ⟨h0, h⟩ lam hl
  rcases le_total b (2697 / 2000) with h | h0
  · exact strip50 b ⟨h0, h⟩ lam hl
  rcases le_total b (2851 / 2000) with h | h0
  · exact strip51 b ⟨h0, h⟩ lam hl
  rcases le_total b (7489 / 5000) with h | h0
  · exact strip52 b ⟨h0, h⟩ lam hl
  rcases le_total b (15701 / 10000) with h | h0
  · exact strip53 b ⟨h0, h⟩ lam hl
  rcases le_total b (33 / 20) with h | h0
  · exact strip54 b ⟨h0, h⟩ lam hl
  rcases le_total b (17299 / 10000) with h | h0
  · exact strip55 b ⟨h0, h⟩ lam hl
  rcases le_total b (9169 / 5000) with h | h0
  · exact strip56 b ⟨h0, h⟩ lam hl
  rcases le_total b (19689 / 10000) with h | h0
  · exact strip57 b ⟨h0, h⟩ lam hl
  rcases le_total b (4289 / 2000) with h | h0
  · exact strip58 b ⟨h0, h⟩ lam hl
  rcases le_total b (1483 / 625) with h | h0
  · exact strip59 b ⟨h0, h⟩ lam hl
  rcases le_total b (3337 / 1250) with h | h0
  · exact strip60 b ⟨h0, h⟩ lam hl
  exact strip61 b ⟨h0, h1⟩ lam hl

/-! ## The peak near 0.906 -/

/-- A Weibull near the peak. -/
lemma units200_near : -(41739 / 1000) < rateLik units200 (3623 / 4000) (387115 / 10000000) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [power_eq (show (0:ℝ) < 2 by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
    power_eq (show (0:ℝ) < 10 by norm_num), power_eq (show (0:ℝ) < 30 by norm_num),
    power_eq (show (0:ℝ) < 150 by norm_num), power_eq (show (0:ℝ) < 250 by norm_num),
    power_eq (show (0:ℝ) < 600 by norm_num)]
  unfold eight; dyadic_interval [prec := 60]

/-- Every shape outside 89/100 to 92/100 is lower than the Weibull near the peak. -/
lemma units200_outside {b lam : ℝ} (hb : 0 < b) (h : b ≤ 89 / 100 ∨ 92 / 100 ≤ b) (hl : 0 < lam) :
    rateLik units200 b lam ≤ -(417391 / 10000) := by
  rcases h with h | h
  · rcases le_total b (1 / 40) with h1 | h1
    · exact (units200_low hb h1 hl).trans (by norm_num)
    · exact (strips_below h1 h hl).trans (by norm_num)
  · rcases le_total b 3 with h1 | h1
    · exact (strips_above (by linarith) h1 hl).trans (by norm_num)
    · exact (units200_high h1 hl).le.trans (by norm_num)

/-- **The best of all.** These 200 units have a best answer. Every best answer has a shape between 89/100
and 92/100, and one of them is a peak. So neither of the other two peaks of `three_peaks` is a best answer. -/
theorem best_of_200 :
    (∃ alpha beta, IsBest units200 alpha beta ∧ IsPeak units200 alpha beta) ∧
      ∀ alpha beta, IsBest units200 alpha beta → 89 / 100 < beta ∧ beta < 92 / 100 := by
  have near := units200_near
  have out : ∀ b lam : ℝ, 0 < b → (b ≤ 89 / 100 ∨ 92 / 100 ≤ b) → 0 < lam →
      rateLik units200 b lam < rateLik units200 (3623 / 4000) (387115 / 10000000) := fun b lam hb h hl =>
    (units200_outside hb h hl).trans_lt (lt_trans (by norm_num) near)
  constructor
  · obtain ⟨b, hb, lam, hl, hp, hmax⟩ :=
      (concave2_rateLik units200_legal units200_curved units200_best).exists_highest_peak
        (e₀ := 89 / 100) (e₁ := 92 / 100) (b := 3623 / 4000) (a := 387115 / 10000000)
        (by norm_num) (by norm_num) (by norm_num) (by norm_num)
        (fun lam hl => out _ _ (by norm_num) (Or.inl le_rfl) hl)
        (fun lam hl => out _ _ (by norm_num) (Or.inr le_rfl) hl)
    have hb0 : 0 < b := lt_trans (by norm_num) hb.1
    refine ⟨scaleAt b lam, b, ⟨scaleAt_pos hl, hb0, fun a b' ha hb' => ?_⟩, isPeak_of_rate hp⟩
    have e : logLik units200 a b' = rateLik units200 b' (a ^ (-b')) := by
      rw [rateLik, scaleAt_rate ha hb']
    have hr : 0 < a ^ (-b') := rpow_pos_of_pos ha _
    change _ ≤ rateLik units200 b lam
    rw [e]
    by_cases h1 : 89 / 100 ≤ b'
    · by_cases h2 : b' ≤ 92 / 100
      · exact hmax b' ⟨h1, h2⟩ _ hr
      · exact (out _ _ hb' (Or.inr (not_le.mp h2).le) hr).le.trans
          (hmax _ ⟨by norm_num, by norm_num⟩ _ (by norm_num))
    · exact (out _ _ hb' (Or.inl (not_le.mp h1).le) hr).le.trans
        (hmax _ ⟨by norm_num, by norm_num⟩ _ (by norm_num))
  · rintro alpha beta ⟨ha, hb, hbest⟩
    have h1 : rateLik units200 (3623 / 4000) (387115 / 10000000) ≤ logLik units200 alpha beta :=
      hbest _ _ (scaleAt_pos (by norm_num)) (by norm_num)
    have e : logLik units200 alpha beta = rateLik units200 beta (alpha ^ (-beta)) := by
      rw [rateLik, scaleAt_rate ha hb]
    rw [e] at h1
    by_contra hcon
    refine absurd (out beta _ hb ?_ (rpow_pos_of_pos ha _)) (not_lt.mpr h1)
    by_contra h2
    rw [not_or, not_le, not_le] at h2
    exact hcon h2

end Surpyval

#print axioms Surpyval.best_of_200
