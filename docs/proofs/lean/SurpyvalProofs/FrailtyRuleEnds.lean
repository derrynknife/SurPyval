import SurpyvalProofs.FrailtyRuleExact

/-!
# The trapezoid rule for a lognormal frailty: where the sum is cut off

The text after Lemma 4 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyRuleExact

namespace Surpyval.FrailtyRuleEnds

/-- How far the log of the integrand has fallen at the distance `t` from its highest point. -/
noncomputable def fall (ν ω t : ℝ) : ℝ := ω * (exp t - 1 - t) + ν * t ^ 2 / 2

lemma f_fall {D : ℕ} {H ν w₀ : ℝ} (hw : D - H * exp w₀ = ν * w₀) (j : ℕ) (t : ℝ) :
    f (D + j) H ν (w₀ + t) = f (D + j) H ν w₀ * exp (j * t - fall ν (H * exp w₀) t) := by
  unfold f fall
  rw [← exp_add]; congr 1
  rw [exp_add]; push_cast
  linear_combination t * hw

lemma gap_nonneg (t : ℝ) : 0 ≤ exp t - 1 - t := by linarith [add_one_le_exp t]

lemma gap_ge {t : ℝ} (ht : 0 ≤ t) : t ^ 2 / 2 ≤ exp t - 1 - t := by linarith [quadratic_le_exp_of_nonneg ht]

lemma gap_le {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) : exp t - 1 - t ≤ 0.72 * t ^ 2 := by
  have h := Real.exp_bound' h0 h1 (n := 4) (by norm_num)
  norm_num [Finset.sum_range_succ, Nat.factorial] at h
  have a : t ^ 3 ≤ t ^ 2 := pow_le_pow_of_le_one h0 h1 (by norm_num)
  have b : t ^ 4 ≤ t ^ 2 := pow_le_pow_of_le_one h0 h1 (by norm_num)
  nlinarith [sq_nonneg t]

lemma fall_convex {ν ω : ℝ} (hν : 0 ≤ ν) (hω : 0 ≤ ω) (j : ℝ) : ConvexOn ℝ univ fun t => fall ν ω t - j * t := by
  have h1 : ConvexOn ℝ univ fun t : ℝ => exp t := convexOn_exp
  have h2 : ConvexOn ℝ univ fun t : ℝ => t ^ 2 := (even_two).convexOn_pow
  have h3 : ConvexOn ℝ univ fun t : ℝ => -(ω + j) * t - ω :=
    ⟨convex_univ, fun x _ y _ a b _ _ hab => le_of_eq (by simp only [smul_eq_mul]; linear_combination ω * hab)⟩
  have := ((h1.smul hω).add (h2.smul (by positivity : 0 ≤ ν / 2))).add h3
  refine this.congr fun t _ => ?_
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; unfold fall; ring

lemma log_ten : log 10 ≤ 2.34 := by
  have : (10 : ℝ) = 2 ^ 3 * (5 / 4) := by norm_num
  rw [this, log_mul (by norm_num) (by norm_num), log_pow]
  have a := log_two_lt_d9
  have b := log_le_sub_one_of_pos (show (0 : ℝ) < 5 / 4 by norm_num)
  push_cast; linarith

lemma log_room_of {X ω : ℝ} (hX : 1 ≤ X) (h : X⁻¹ ≤ ω) : log (1 + 100 / ω) ≤ log 1000 + log X := by
  have X0 : 0 < X := by linarith
  have hω : 0 < ω := (inv_pos.mpr X0).trans_le h
  rw [← log_mul (by norm_num) X0.ne']
  refine log_le_log (by positivity) ?_
  have : 100 / ω ≤ 100 * X := by
    rw [div_le_iff₀ hω]
    have := mul_le_mul_of_nonneg_left h X0.le
    rw [mul_inv_cancel₀ X0.ne'] at this
    linarith
  linarith

lemma log_room {ω : ℝ} (h : 10 ^ (-300 : ℤ) ≤ ω) : log (1 + 100 / ω) ≤ 800 := by
  have e : ((10 : ℝ) ^ (-300 : ℤ)) = (10 ^ 300)⁻¹ := by rw [zpow_neg]; rfl
  rw [e] at h
  refine (log_room_of (one_le_pow₀ (by norm_num)) h).trans ?_
  clear h e
  have e3 : log 1000 = 3 * log 10 := by
    rw [show (1000 : ℝ) = 10 ^ 3 by norm_num, log_pow]; norm_num
  rw [log_pow, e3]
  have := log_ten
  push_cast; linarith

/-- *The right end*: where `K T² / 2 = 45 + 2 T`, or at `3 + log (1 + 100 / ω)` with `ω ≥ 10^-300` or `ν ≥ 0.01`, the
integrand has fallen by at least `45 + 2 T`. -/
lemma right_end {ν ω T : ℝ} (hν : 0 < ν) (hω : 0 < ω) (hT : 0 < T)
    (h : (ν + ω) * T ^ 2 / 2 = 45 + 2 * T ∨
      (T = 3 + log (1 + 100 / ω) ∧ (10 ^ (-300 : ℤ) ≤ ω ∨ 0.01 ≤ ν))) : 45 + 2 * T ≤ fall ν ω T := by
  rcases h with h | ⟨h, h'⟩
  · rw [← h]; unfold fall
    have := mul_le_mul_of_nonneg_left (gap_ge hT.le) hω.le
    linarith
  · -- `ω exp T = e³ (ω + 100)`
    have p : 0 < 1 + 100 / ω := by positivity
    have e : ω * exp T = exp 3 * (ω + 100) := by rw [h, exp_add, exp_log p]; field_simp
    have e3 : (20 : ℝ) < exp 3 := by
      have h1 := exp_one_gt_d9
      have : exp 3 = exp 1 ^ 3 := by rw [← exp_natCast_mul]; norm_num
      rw [this]
      have : (2.718 : ℝ) ^ 3 < exp 1 ^ 3 := pow_lt_pow_left₀ (by linarith) (by norm_num) (by norm_num)
      norm_num at this ⊢; linarith
    have l1 : ω * log (1 + 100 / ω) ≤ 100 := by
      have := log_le_sub_one_of_pos p
      calc _ ≤ ω * (100 / ω) := mul_le_mul_of_nonneg_left (by linarith) hω.le
        _ = 100 := by field_simp
    have big : 1900 ≤ ω * (exp T - 1 - T) := by
      have : ω * (exp T - 1 - T) = exp 3 * (ω + 100) - 4 * ω - ω * log (1 + 100 / ω) := by
        rw [mul_sub, mul_sub, e, h]; ring
      rw [this]; nlinarith
    unfold fall
    rcases le_or_gt T 900 with h9 | h9
    · have : 0 ≤ ν * T ^ 2 / 2 := by positivity
      linarith
    · rcases h' with h' | h'
      · -- then `T` is no more than 900
        exfalso
        have := log_room h'
        linarith
      · nlinarith

/-- *The left end*, at `t = -9.5 / √ν`: past it the integrand is below `exp (-45)` times an exponential. -/
lemma left_end {ν ω s : ℝ} (hν : 0 < ν) (hω : 0 < ω) (hs : 0 ≤ s) :
    45 + 9.5 * √ν * s ≤ fall ν ω (-(9.5 / √ν + s)) := by
  have sq : √ν ^ 2 = ν := sq_sqrt hν.le
  have s0 := sqrt_pos.mpr hν
  have e : ν * (-(9.5 / √ν + s)) ^ 2 / 2 = 9.5 ^ 2 / 2 + 9.5 * √ν * s + ν * s ^ 2 / 2 := by
    have : ν * (-(9.5 / √ν + s)) ^ 2 = √ν ^ 2 * (9.5 / √ν + s) ^ 2 := by rw [sq]; ring
    rw [this]
    have : √ν ^ 2 * (9.5 / √ν + s) ^ 2 = (9.5 + √ν * s) ^ 2 := by field_simp
    rw [this]
    linear_combination (s ^ 2 / 2) * sq
  unfold fall
  rw [e]
  have := mul_nonneg hω.le (gap_nonneg (-(9.5 / √ν + s)))
  have : 0 ≤ ν * s ^ 2 / 2 := by positivity
  norm_num at *
  linarith

/-- The integral from its highest value: at least `0.76 / max 1 √K` of it. -/
lemma integral_ge {D : ℕ} {H ν w₀ : ℝ} (hH : 0 < H) (hν : 0 < ν) (hw : D - H * exp w₀ = ν * w₀) (j : ℕ) :
    f (D + j) H ν w₀ * (0.76 / max 1 √(ν + H * exp w₀)) ≤ ∫ w, f (D + j) H ν w := by
  obtain ⟨ω, hω⟩ : ∃ ω, ω = H * exp w₀ := ⟨_, rfl⟩
  have ω0 : 0 < ω := by rw [hω]; positivity
  obtain ⟨m, hm⟩ : ∃ m, m = max 1 √(ν + ω) := ⟨_, rfl⟩
  have m1 : 1 ≤ m := by rw [hm]; exact le_max_left _ _
  have m0 : 0 < m := by linarith
  have mK : ν + ω ≤ m ^ 2 := by
    rw [← sq_sqrt (show 0 ≤ ν + ω by positivity), hm]
    exact pow_le_pow_left₀ (sqrt_nonneg _) (le_max_right _ _) 2
  rw [← hω, ← hm, ← integral_add_left_eq_self _ w₀]
  have int : Integrable fun t => f (D + j) H ν (w₀ + t) := (f_integrable hH hν).comp_add_left w₀
  have p0 : 0 < f (D + j) H ν w₀ := exp_pos _
  have e : ∫ t in (0 : ℝ)..1 / m, f (D + j) H ν w₀ * (1 - 0.72 * m ^ 2 * t ^ 2) = f (D + j) H ν w₀ * (0.76 / m) := by
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub (by simp)
      (by apply Continuous.intervalIntegrable; fun_prop), intervalIntegral.integral_const_mul, integral_pow]
    simp; left; field_simp; norm_num
  rw [← e, intervalIntegral.integral_of_le (by positivity)]
  refine (setIntegral_mono_on ?_ int.integrableOn measurableSet_Ioc fun t ht => ?_).trans
    (setIntegral_le_integral int (ae_of_all _ fun t => (exp_pos _).le))
  · exact ((by fun_prop : Continuous fun t => f (D + j) H ν w₀ * (1 - 0.72 * m ^ 2 * t ^ 2)).integrableOn_Icc).mono_set
      Ioc_subset_Icc_self
  · rw [f_fall hw j, ← hω]
    refine mul_le_mul_of_nonneg_left ?_ p0.le
    have t1 : t ≤ 1 := ht.2.trans (by rw [div_le_one m0]; exact m1)
    have g := mul_le_mul_of_nonneg_left (gap_le ht.1.le t1) ω0.le
    have h1 : fall ν ω t ≤ 0.72 * m ^ 2 * t ^ 2 := by
      unfold fall
      have := mul_le_mul_of_nonneg_right mK (sq_nonneg t)
      have := mul_nonneg hν.le (sq_nonneg t)
      linarith
    have h2 := add_one_le_exp (j * t - fall ν ω t)
    have h3 : 0 ≤ (j : ℝ) * t := mul_nonneg (Nat.cast_nonneg _) ht.1.le
    linarith

/-- A sum with the step `h` of values below an exponential, and the integral. -/
lemma sum_below {g : ℝ → ℝ} {E b h a : ℝ} (hE : 0 ≤ E) (hb : 0 < b) (hh : 0 < h) (ha : 0 ≤ a) (h0 : ∀ s, 0 ≤ s → 0 ≤ g s)
    (hg : ∀ s, 0 ≤ s → g s ≤ E * exp (-(b * s))) :
    (Summable fun k : ℕ => g (a + k * h)) ∧ h * ∑' k : ℕ, g (a + k * h) ≤ E * (h + 1 / b) := by
  have bh : 0 < b * h := by positivity
  have r1 : exp (-(b * h)) < 1 := exp_lt_one_iff.mpr (by linarith)
  have term (k : ℕ) : g (a + k * h) ≤ E * exp (-(b * h)) ^ k := by
    refine (hg _ (by positivity)).trans ?_
    rw [← exp_natCast_mul]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) hE
    have := mul_nonneg hb.le ha
    have e : -(b * (a + k * h)) = -(b * a) + k * -(b * h) := by ring
    linarith
  have geo := (hasSum_geometric_of_lt_one (exp_pos (-(b * h))).le r1).mul_left E
  have sm := Summable.of_nonneg_of_le (fun k : ℕ => h0 (a + k * h) (by positivity)) term geo.summable
  refine ⟨sm, ?_⟩
  have h1 := (sm.tsum_le_tsum term geo.summable).trans_eq geo.tsum_eq
  have h2 : (1 - exp (-(b * h)))⁻¹ ≤ 1 + 1 / (b * h) := by
    have k1 := add_one_le_exp (b * h)
    rw [inv_le_comm₀ (by linarith) (by positivity)]
    have : (1 + 1 / (b * h))⁻¹ = b * h / (b * h + 1) := by field_simp
    rw [this, exp_neg, le_sub_iff_add_le, ← le_sub_iff_add_le']
    have : 1 - b * h / (b * h + 1) = (b * h + 1)⁻¹ := by field_simp; ring
    rw [this]; gcongr
  calc _ ≤ h * (E * (1 + 1 / (b * h))) := by gcongr; exact h1.trans (by gcongr)
    _ = _ := by field_simp

/-- **The ends** after Lemma 4 of `frailty.rst`. With `w₀` the highest point, `ω = H exp w₀`, `K = ν + ω`, a step
`h ≤ 0.12` and the powers `j = 0, 1, 2`, for `D`, `D + 1` and `D + 2` failures: what the sum loses past the right end `T`
is at most `exp (-45) max 1 √K (T / 21 + 0.25)` of the integral, and past the left one, at `9.5 / √ν`, at most
`exp (-45) max 1 √K (0.22 / √ν + 0.25)`: the two of the page, and at most `0.5 exp (-45) max 1 √K` for the steps at the
ends. (The first points past the ends are `a` and `a'` further.) -/
theorem ends_exact {D : ℕ} {H ν w₀ : ℝ} (hH : 0 < H) (hν : 0 < ν) (hw : ∀ w, f D H ν w ≤ f D H ν w₀) {T h a a' : ℝ}
    (hT : 0 < T) (hend : (ν + H * exp w₀) * T ^ 2 / 2 = 45 + 2 * T ∨
      (T = 3 + log (1 + 100 / (H * exp w₀)) ∧ (10 ^ (-300 : ℤ) ≤ H * exp w₀ ∨ 0.01 ≤ ν)))
    (hh : 0 < h) (h12 : h ≤ 0.12) (ha : 0 ≤ a) (ha' : 0 ≤ a') {j : ℕ} (hj : j ≤ 2) :
    ((Summable fun k : ℕ => f (D + j) H ν (w₀ + (T + (a + k * h)))) ∧
      h * ∑' k : ℕ, f (D + j) H ν (w₀ + (T + (a + k * h))) ≤
        exp (-45) * max 1 √(ν + H * exp w₀) * (T / 21 + 0.25) * ∫ w, f (D + j) H ν w) ∧
    (Summable fun k : ℕ => f (D + j) H ν (w₀ + -(9.5 / √ν + (a' + k * h)))) ∧
      h * ∑' k : ℕ, f (D + j) H ν (w₀ + -(9.5 / √ν + (a' + k * h))) ≤
        exp (-45) * max 1 √(ν + H * exp w₀) * (0.22 / √ν + 0.25) * ∫ w, f (D + j) H ν w := by
  have flat := flat_at_top hw
  have low := integral_ge hH hν flat j
  obtain ⟨ω, hω⟩ : ∃ ω, ω = H * exp w₀ := ⟨_, rfl⟩
  have ω0 : 0 < ω := by rw [hω]; positivity
  rw [← hω] at hend low ⊢
  obtain ⟨m, hm⟩ : ∃ m, m = max 1 √(ν + ω) := ⟨_, rfl⟩
  have m0 : 0 < m := by rw [hm]; exact one_pos.trans_le (le_max_left _ _)
  rw [← hm] at low ⊢
  have p0 : 0 < f (D + j) H ν w₀ := exp_pos _
  obtain ⟨I, hI⟩ : ∃ I, I = ∫ w, f (D + j) H ν w := ⟨_, rfl⟩
  rw [← hI] at low ⊢
  have top : f (D + j) H ν w₀ ≤ m * I / 0.76 := by
    rw [le_div_iff₀ (by norm_num)]
    calc f (D + j) H ν w₀ * 0.76 = m * (f (D + j) H ν w₀ * (0.76 / m)) := by field_simp
      _ ≤ m * I := mul_le_mul_of_nonneg_left low m0.le
  have s0 := sqrt_pos.mpr hν
  have hj2 : (j : ℝ) ≤ 2 := by exact_mod_cast hj
  have E0 : 0 ≤ f (D + j) H ν w₀ * exp (-45) := by positivity
  -- past an end, by an exponential
  have finish {b X c : ℝ} (hb : 0 < b) (hX : X ≤ f (D + j) H ν w₀ * exp (-45) * (h + 1 / b)) (hc : 1 / b / 0.76 ≤ c) :
      X ≤ exp (-45) * m * (c + 0.25) * I := by
    have I0 : 0 ≤ m * I := by linarith [mul_nonneg p0.le (show (0 : ℝ) ≤ 0.76 by norm_num), (le_div_iff₀ (by norm_num)).mp top]
    calc X ≤ _ := hX
      _ = exp (-45) * (f (D + j) H ν w₀ * h + f (D + j) H ν w₀ * (1 / b)) := by ring
      _ ≤ exp (-45) * (m * I * 0.25 + m * I * c) := by
          refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (exp_pos _).le
          · calc _ ≤ m * I / 0.76 * 0.12 := mul_le_mul top h12 hh.le (by positivity)
              _ ≤ _ := by rw [div_mul_eq_mul_div, div_le_iff₀ (by norm_num)]; nlinarith
          · calc _ ≤ m * I / 0.76 * (1 / b) := mul_le_mul_of_nonneg_right top (by positivity)
              _ = m * I * (1 / b / 0.76) := by ring
              _ ≤ _ := mul_le_mul_of_nonneg_left hc I0
      _ = _ := by ring
  constructor
  · have right := right_end hν ω0 hT hend
    have below (s : ℝ) (hs : 0 ≤ s) : f (D + j) H ν (w₀ + (T + s)) ≤ f (D + j) H ν w₀ * exp (-45) * exp (-(45 / T * s)) := by
      rw [f_fall flat j, ← hω, mul_assoc, ← exp_add]
      refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) p0.le
      have p : 0 < T + s := by linarith
      have c := (fall_convex hν.le ω0.le 2).2 (mem_univ (T + s)) (mem_univ 0) (show 0 ≤ T / (T + s) by positivity)
        (show 0 ≤ s / (T + s) by positivity) (by field_simp)
      simp only [smul_eq_mul, mul_zero, add_zero] at c
      have z : fall ν ω 0 = 0 := by simp [fall]
      have e : T / (T + s) * (T + s) = T := by field_simp
      rw [z, e, sub_zero, mul_zero, add_zero] at c
      have c2 : 45 * (T + s) ≤ T * (fall ν ω (T + s) - 2 * (T + s)) := by
        have := mul_le_mul_of_nonneg_left c p.le
        have e2 : (T + s) * (T / (T + s) * (fall ν ω (T + s) - 2 * (T + s))) = T * (fall ν ω (T + s) - 2 * (T + s)) := by
          field_simp
        rw [e2] at this
        nlinarith
      have c3 : 45 + 45 / T * s ≤ fall ν ω (T + s) - 2 * (T + s) := by
        refine le_of_mul_le_mul_left (le_of_eq_of_le ?_ c2) hT
        field_simp
      have := mul_le_mul_of_nonneg_right hj2 p.le
      linarith
    obtain ⟨s1, s2⟩ := sum_below E0 (by positivity : 0 < 45 / T) hh ha (fun s _ => (exp_pos _).le) below
    refine ⟨s1, finish (by positivity) s2 ?_⟩
    rw [one_div_div, div_div, div_le_div_iff₀ (by norm_num) (by norm_num)]
    nlinarith
  · have below (s : ℝ) (hs : 0 ≤ s) : f (D + j) H ν (w₀ + -(9.5 / √ν + s)) ≤
        f (D + j) H ν w₀ * exp (-45) * exp (-(9.5 * √ν * s)) := by
      rw [f_fall flat j, ← hω, mul_assoc, ← exp_add]
      refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) p0.le
      have := left_end hν ω0 hs
      have : 0 ≤ (j : ℝ) * (9.5 / √ν + s) := by positivity
      linarith
    obtain ⟨s1, s2⟩ := sum_below E0 (by positivity : 0 < 9.5 * √ν) hh ha' (fun s _ => (exp_pos _).le) below
    refine ⟨s1, finish (by positivity) s2 ?_⟩
    rw [div_div, div_le_div_iff₀ (by positivity) s0]
    nlinarith

#print axioms ends_exact

end Surpyval.FrailtyRuleEnds
