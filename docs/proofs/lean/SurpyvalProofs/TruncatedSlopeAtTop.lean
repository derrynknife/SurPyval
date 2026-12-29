import SurpyvalProofs.TruncatedMoments

/-!
# The slope at the top of the flat laws

**Lemma E2** of `docs/proofs/truncated.rst`: `slope_at_top`. Every row is an exact failure, with an entry of its own or in a window. `T k` is the slope in `b²` from the flat law `k`, `S` the sum of the sizes of its terms at `k₀`, where the climb of Lemma E1 ended.
Then `T` at the top is within `5.4 κ S` of `T k₀`.
-/

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.TruncatedSlopeAtTop

open TruncatedClimbEnd TruncatedClimbRows TruncatedMoments

/-- What an exact failure at the age `s` was seen through: only an entry, counted as the page does for late entry alone; or a window that is shut, open to the right, or open to the left. -/
inductive Seen where
  | entry (l : ℝ)
  | shut (l r : ℝ)
  | right (l : ℝ)
  | left (r : ℝ)

/-- The ages make sense. -/
def Seen.Fits (s : ℝ) : Seen → Prop
  | .entry l => 0 ≤ l ∧ l ≤ s
  | .shut l r => 0 ≤ l ∧ l < r
  | .right l => 0 ≤ l
  | .left _ => True

variable {p : ℕ}

/-- The row of the flat law: `-η s` less the log of the integral of `exp (-η v)` over the window. -/
noncomputable def termOf (n s : ℝ) (x : Fin p → ℝ) : Seen → Term p
  | .entry l => lognormalKnown n (s - l) x
  | .shut l r => shutTerm n s l r x
  | .right l => lognormalKnown n (s - l) x
  | .left r => leftTerm n s r x

/-- The page's number `c`. -/
noncomputable def numberOf (η : ℝ) : Seen → ℝ
  | .entry _ => 2 / |η|
  | .shut l r => r - l
  | .right _ => 2 / |η|
  | .left _ => 2 / |η|

/-- `E v²` under the law `exp (-η v)` in the window. -/
noncomputable def second (η : ℝ) : Seen → ℝ
  | .entry l => (∫ y in Ioi l, y ^ 2 * exp (-(η * y))) / ∫ y in Ioi l, exp (-(η * y))
  | .shut l r => (∫ y in Ioo l r, y ^ 2 * exp (-(η * y))) / ∫ y in Ioo l r, exp (-(η * y))
  | .right l => (∫ y in Ioi l, y ^ 2 * exp (-(η * y))) / ∫ y in Ioi l, exp (-(η * y))
  | .left r => (∫ y in Iio r, y ^ 2 * exp (-(η * y))) / ∫ y in Iio r, exp (-(η * y))

/-- What a row adds to `T`, but for its weight. -/
noncomputable def pushOf (s η : ℝ) : Seen → ℝ
  | .entry l => s / η + 1 / η ^ 2 - (s ^ 2 - l ^ 2) / 2 - (s - l) / η
  | w => (second η w - s ^ 2) / 2

/-- The sizes of its terms. -/
noncomputable def sizeOf (s η : ℝ) : Seen → ℝ
  | .entry l => s / η + 1 / η ^ 2 + (s ^ 2 - l ^ 2) / 2 + (s - l) / η
  | w => (second η w + s ^ 2) / 2

/-! ## The second moments -/

lemma second_right {η : ℝ} (hη : 0 < η) (l : ℝ) : second η (.right l) = l ^ 2 + 2 * l / η + 2 / η ^ 2 := by
  have e0 : ∫ y in Ioi l, exp (-(η * y)) = exp (-(η * l)) / η := by
    have := integral_exp_mul_Ioi (a := -η) (by linarith) l
    rw [show (fun y : ℝ => exp (-(η * y))) = fun y => exp (-η * y) from funext fun y => by ring_nf, this, neg_div_neg_eq]; ring_nf
  have d : ∀ y : ℝ, HasDerivAt (fun y => -(y ^ 2 / η + 2 * y / η ^ 2 + 2 / η ^ 3) * exp (-(η * y))) (y ^ 2 * exp (-(η * y))) y := fun y => by
    have h1 : HasDerivAt (fun y : ℝ => -(η * y)) (-η) y := ((hasDerivAt_id y).const_mul η).neg.congr_deriv (by ring)
    have h2 : HasDerivAt (fun y : ℝ => y ^ 2 / η + 2 * y / η ^ 2 + 2 / η ^ 3) (2 * y / η + 2 / η ^ 2) y := by
      have := ((((hasDerivAt_pow 2 y).div_const η).add (((hasDerivAt_id y).const_mul 2).div_const (η ^ 2))).add_const (2 / η ^ 3))
      exact this.congr_deriv (by simp)
    refine (h2.neg.mul h1.exp).congr_deriv ?_
    simp only [Pi.neg_apply]; field_simp; ring
  have lim : Tendsto (fun y => -(y ^ 2 / η + 2 * y / η ^ 2 + 2 / η ^ 3) * exp (-(η * y))) atTop (𝓝 0) := by
    have k : ∀ m : ℕ, Tendsto (fun y : ℝ => y ^ m * exp (-(η * y))) atTop (𝓝 0) := fun m => by
      have := tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (m : ℝ) η hη
      refine this.congr fun y => ?_
      rw [rpow_natCast]; ring_nf
    have := (((k 2).const_mul (1 / η)).add ((k 1).const_mul (2 / η ^ 2))).add ((k 0).const_mul (2 / η ^ 3))
    have := this.neg
    simp only [mul_zero, add_zero, neg_zero] at this
    exact this.congr fun y => by ring
  have e2 := integral_Ioi_of_hasDerivAt_of_nonneg' (a := l) (fun y _ => d y) (fun y _ => mul_nonneg (sq_nonneg y) (exp_pos _).le) lim
  simp only [second]
  rw [e0, e2]
  have := (exp_pos (-(η * l))).ne'
  field_simp; ring

lemma second_left {η : ℝ} (hη : η < 0) (r : ℝ) : second η (.left r) = (r + 1 / η) ^ 2 + 1 / η ^ 2 := by
  -- the mirror image of a window from `-r` on
  have m : ∀ f : ℝ → ℝ, ∫ y in Iio r, f y = ∫ y in Ioi (-r), f (-y) := fun f => by
    rw [← integral_Iic_eq_integral_Iio]; have := integral_comp_neg_Ioi (-r) f; rw [neg_neg] at this; exact this.symm
  have h := second_right (η := -η) (by linarith) (-r)
  simp only [second] at h ⊢
  rw [m, m]
  have a : (fun y : ℝ => (-y) ^ 2 * exp (-(η * -y))) = fun y => y ^ 2 * exp (-(-η * y)) := by funext y; ring_nf
  have b : (fun y : ℝ => exp (-(η * -y))) = fun y => exp (-(-η * y)) := by funext y; ring_nf
  rw [a, b, h]
  have := hη.ne
  field_simp; ring

/-- In a window that is shut, by the moments. -/
lemma second_shut {l r : ℝ} (h : l < r) (η : ℝ) : second η (.shut l r) = mom η l r 2 / mom η l r 0 := by
  have e : ∀ f : ℝ → ℝ, ∫ y in Ioo l r, f y = ∫ y in l..r, f y := fun f => by rw [intervalIntegral.integral_of_le h.le, integral_Ioc_eq_integral_Ioo]
  simp only [second, e, mom, pow_zero, one_mul]

lemma tilt_mom {l r : ℝ} (h : l < r) (η : ℝ) (k : ℕ) : tiltInt (volume.restrict (Ioo l r)) (fun y => -y) k η = (-1) ^ k * mom η l r k := by
  unfold tiltInt mom
  rw [intervalIntegral.integral_of_le h.le, integral_Ioc_eq_integral_Ioo, ← integral_const_mul]
  congr 1; funext y
  rw [show η * -y = -(η * y) by ring, neg_pow]; ring

/-! ## One row -/

/-- With `|R'| ≤ 3.17 √V R` along a step with `|δ| √V ≤ 0.035`, `R` moves by at most `3.57 |δ| √V R`. -/
lemma step_moves {R R' : ℝ → ℝ} {η δ v : ℝ} (hv : 0 ≤ v) (hρ : |δ| * v ≤ 0.035) (hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt R (R' (η + t * δ)) (η + t * δ)) (hb : ∀ t ∈ Icc (0 : ℝ) 1, |R' (η + t * δ)| ≤ 3.17 * v * R (η + t * δ)) (h0 : 0 ≤ R η) :
    |R (η + δ) - R η| ≤ 3.57 * (|δ| * v) * R η := by
  have a := keep_of_slope hd hb
  have b := keep_of_slope (g := R) (g' := R') (η := η + δ) (δ := -δ) (c := 3.17 * v) (fun t ht => by
      have := hd (1 - t) ⟨by linarith [ht.2], by linarith [ht.1]⟩; rwa [show η + (1 - t) * δ = η + δ + t * -δ by ring] at this) (fun t ht => by
      have := hb (1 - t) ⟨by linarith [ht.2], by linarith [ht.1]⟩; rwa [show η + (1 - t) * δ = η + δ + t * -δ by ring] at this)
  rw [abs_neg, add_neg_cancel_right] at b
  set y := 3.17 * v * |δ| with hy
  have y0 : 0 ≤ y := by positivity
  have y1 : y ≤ 0.111 := by have : y = 3.17 * (|δ| * v) := by rw [hy]; ring
                            linarith
  have e1 : 1 - y ≤ exp (-y) := by have := add_one_le_exp (-y); linarith
  have low : R η - y * R η ≤ R (η + δ) := by have := mul_le_mul_of_nonneg_right e1 h0; linarith
  have R1 : 0 ≤ R (η + δ) := (mul_nonneg (exp_pos _).le h0).trans a
  have high : R (η + δ) ≤ R η + 1.125 * y * R η := by
    have h1 := mul_le_mul_of_nonneg_right e1 R1
    have h2 : (1 - y) * R (η + δ) ≤ R η := h1.trans b
    have h3 : (1 - y) * (1 + 1.125 * y) ≥ 1 := by nlinarith
    have h4 : 0 < 1 - y := by linarith
    have h5 : (1 - y) * R (η + δ) ≤ (1 - y) * ((1 + 1.125 * y) * R η) := by nlinarith [mul_le_mul_of_nonneg_right h3 h0]
    have := le_of_mul_le_mul_left h5 h4; linarith
  have e : y * R η = 3.17 * (|δ| * v * R η) := by rw [hy]; ring
  have n : 0 ≤ |δ| * v * R η := by positivity
  rw [abs_le]; constructor <;> nlinarith

/-- An age at a rate that is less off than `0.035` of itself. -/
lemma rate_way {η δ t : ℝ} (hη : 0 < η) (h : |δ| * (1 / η) ≤ 0.035) (ht : t ∈ Icc (0 : ℝ) 1) : 0.965 * η ≤ η + t * δ := by
  rw [mul_one_div, div_le_iff₀ hη] at h
  have h1 := neg_abs_le (t * δ)
  rw [abs_mul, abs_of_nonneg ht.1] at h1
  have := mul_le_of_le_one_left (abs_nonneg δ) ht.2
  linarith

/-- `C + l / η + 1 / η²`, which an entry or a window open to the right gives. -/
lemma right_moves {l C η δ : ℝ} (hl : 0 ≤ l) (hC : 0 ≤ C) (hη : 0 < η) (h : |δ| * (1 / η) ≤ 0.035) : |(C + l / (η + δ) + 1 / (η + δ) ^ 2) - (C + l / η + 1 / η ^ 2)| ≤ 3.57 * (|δ| * (1 / η)) * (C + l / η + 1 / η ^ 2) := by
  refine step_moves (R := fun η => C + l / η + 1 / η ^ 2) (R' := fun η => -(l / η ^ 2 + 2 / η ^ 3)) (by positivity) h (fun t ht => ?_) (fun t ht => ?_) (by positivity)
  all_goals have w := rate_way hη h ht
            set z := η + t * δ
            have z0 : 0 < z := by linarith
  · have a := (hasDerivAt_inv z0.ne').const_mul l
    have b := (hasDerivAt_pow 2 z).inv (by positivity)
    have := (a.const_add C).add b
    refine (this.congr_deriv ?_).congr_of_eventuallyEq (.of_forall fun y => ?_)
    · simp; field_simp; ring
    · simp [div_eq_mul_inv]
  · rw [abs_neg, abs_of_nonneg (by positivity)]
    have k : 1 / z ≤ 1.04 * (1 / η) := by rw [mul_one_div, div_le_div_iff₀ z0 hη]; linarith
    have R0 : 0 ≤ C + l / z + 1 / z ^ 2 := by positivity
    calc l / z ^ 2 + 2 / z ^ 3 ≤ 2 * (1 / z) * (C + l / z + 1 / z ^ 2) := by
          have : 2 * (1 / z) * (C + l / z + 1 / z ^ 2) - (l / z ^ 2 + 2 / z ^ 3) = 2 * C / z + l / z ^ 2 := by field_simp; ring
          have : 0 ≤ 2 * C / z + l / z ^ 2 := by positivity
          linarith
      _ ≤ 2 * (1.04 * (1 / η)) * (C + l / z + 1 / z ^ 2) := by gcongr
      _ ≤ 3.17 * (1 / η) * (C + l / z + 1 / z ^ 2) := by
          have : 0 ≤ 1 / η * (C + l / z + 1 / z ^ 2) := by positivity
          linarith

lemma left_moves {r η δ : ℝ} (hη : η < 0) (h : |δ| * (1 / |η|) ≤ 0.035) :
    |((r + 1 / (η + δ)) ^ 2 + 1 / (η + δ) ^ 2) / 2 - ((r + 1 / η) ^ 2 + 1 / η ^ 2) / 2| ≤ 3.57 * (|δ| * (1 / |η|)) * (((r + 1 / η) ^ 2 + 1 / η ^ 2) / 2) := by
  refine step_moves (R := fun η => ((r + 1 / η) ^ 2 + 1 / η ^ 2) / 2) (R' := fun η => -(1 / η ^ 2 * (r + 2 / η))) (by positivity) h (fun t ht => ?_) (fun t ht => ?_) (by positivity)
  all_goals have h' : |(-δ)| * (1 / -η) ≤ 0.035 := by rw [abs_neg]; rwa [abs_of_neg hη] at h
            have w := rate_way (η := -η) (δ := -δ) (by linarith) h' ht
            set z := η + t * δ with hz
            have z0 : z < 0 := by simp only [hz]; linarith
  · have a := (hasDerivAt_inv z0.ne).const_add r
    have b := (hasDerivAt_pow 2 z).inv (by have := z0.ne; positivity)
    have := ((a.pow 2).add b).div_const 2
    refine (this.congr_deriv ?_).congr_of_eventuallyEq (.of_forall fun y => ?_)
    · have := z0.ne; simp; field_simp; ring
    · simp [div_eq_mul_inv]
  · have k : 1 / |z| ≤ 1.04 * (1 / |η|) := by
      rw [abs_of_neg z0, abs_of_neg hη, mul_one_div, div_le_div_iff₀ (by linarith) (by linarith)]; simp only [hz] at *; linarith
    set R := ((r + 1 / z) ^ 2 + 1 / z ^ 2) / 2 with hR
    have R0 : 0 ≤ R := by positivity
    set y := 1 / |z| with hy
    have y0 : 0 ≤ y := by positivity
    have ey : 1 / z ^ 2 = y ^ 2 := by rw [hy, div_pow, one_pow, sq_abs]
    -- `y |r + 2 / z| ≤ 2 √2 R`
    have key : y * |r + 2 / z| ≤ 2.829 * R := by
      have a1 : y ^ 2 ≤ 2 * R := by rw [← ey, hR]; have := sq_nonneg (r + 1 / z); linarith
      have a2 : (r + 2 / z) ^ 2 ≤ 4 * R := by
        have : 4 * R - (r + 2 / z) ^ 2 = r ^ 2 := by rw [hR]; have := z0.ne; field_simp; ring
        nlinarith [sq_nonneg r]
      refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
      rw [mul_pow, sq_abs]
      calc y ^ 2 * (r + 2 / z) ^ 2 ≤ 2 * R * (4 * R) := by gcongr
        _ ≤ (2.829 * R) ^ 2 := by nlinarith [sq_nonneg R]
    rw [abs_neg, abs_mul, ey, abs_of_nonneg (sq_nonneg y)]
    calc y ^ 2 * |r + 2 / z| = y * (y * |r + 2 / z|) := by ring
      _ ≤ 1.04 * (1 / |η|) * (2.829 * R) := by gcongr
      _ ≤ 3.17 * (1 / |η|) * R := by have : 0 ≤ 1 / |η| * R := by positivity
                                     linarith

/-- The variance of `v` in a window that is shut, by the moments. -/
lemma var_mom {l r : ℝ} (h : l < r) (η : ℝ) (hp : 0 < mom η l r 0) : tiltVar (volume.restrict (Ioo l r)) (fun y => -y) η = (mom η l r 2 * mom η l r 0 - mom η l r 1 ^ 2) / mom η l r 0 ^ 2 := by
  obtain ⟨h1, h2, h3, h4⟩ := shut_facts h
  have hb := bounded_all h1 h2 h3 η
  rw [tiltVar_eq hb (tiltInt_pos hb (measure_ne_zero h4)), tiltMean, tilt_mom h, tilt_mom h, tilt_mom h]
  field_simp

lemma shut_moves {l r η δ : ℝ} (hl : 0 ≤ l) (hlr : l < r) (hδ : (r - l) * |δ| ≤ log 2) (h : |δ| * √(tiltVar (volume.restrict (Ioo l r)) (fun y => -y) η) ≤ 0.035) :
    |second (η + δ) (.shut l r) / 2 - second η (.shut l r) / 2| ≤ 3.57 * (|δ| * √(tiltVar (volume.restrict (Ioo l r)) (fun y => -y) η)) * (second η (.shut l r) / 2) := by
  obtain ⟨h1, h2, h3, h4⟩ := shut_facts hlr
  have hb := fun η => bounded_all h1 h2 h3 η
  have hp := fun η => tiltInt_pos (hb η) (measure_ne_zero h4)
  have p := fun η k => mom_pos (η := η) hl hlr k
  set V := tiltVar (volume.restrict (Ioo l r)) (fun y => -y) with hV
  have V0 : ∀ η, 0 < V η := fun η => tiltVar_pos (hb η) (hp η) h4
  -- the moments have the next ones for slopes
  have dm : ∀ k η, HasDerivAt (fun η => mom η l r k) (-mom η l r (k + 1)) η := fun k η => by
    have := hasDeriv_tiltInt (hb η) k
    rw [tilt_mom hlr] at this
    have e : (fun η => mom η l r k) = fun η => (-1) ^ k * tiltInt (volume.restrict (Ioo l r)) (fun y => -y) k η := funext fun η => by rw [tilt_mom hlr, ← mul_assoc, ← mul_pow]; simp
    rw [e]
    refine (this.const_mul ((-1) ^ k)).congr_deriv ?_
    rw [← mul_assoc, ← pow_add, show k + (k + 1) = 2 * k + 1 by ring, pow_succ, pow_mul]; simp
  -- on the way the variance at most doubles
  have two : ∀ t ∈ Icc (0 : ℝ) 1, V (η + t * δ) ≤ 2 * V η := fun t ht => by
    obtain ⟨-, k⟩ := shut_window_keeps hlr 1 0 (0 : Fin 0 → ℝ) (η + t * δ)
    have a : (r - l) * |-(t * δ)| ≤ log 2 := by
      rw [abs_neg, abs_mul, abs_of_nonneg ht.1]
      have := mul_le_of_le_one_left (abs_nonneg δ) ht.2
      exact (mul_le_mul_of_nonneg_left this (by linarith)).trans hδ
    have b := (k _ a).2
    simp only [shutTerm, add_neg_cancel_right, abs_neg] at b
    rw [← hV, abs_of_pos (V0 _), abs_of_pos (V0 _)] at b
    have c : 1 / 2 ≤ exp (-((r - l) * |t * δ|)) := by
      rw [abs_neg] at a
      calc (1 : ℝ) / 2 = exp (-log 2) := by rw [exp_neg, exp_log two_pos]; norm_num
        _ ≤ _ := exp_le_exp.mpr (by linarith)
    have := mul_le_mul_of_nonneg_right c (V0 (η + t * δ)).le
    linarith
  refine step_moves (R := fun η => second η (.shut l r) / 2) (R' := fun η => -(mom η l r 3 * mom η l r 0 - mom η l r 2 * mom η l r 1) / mom η l r 0 ^ 2 / 2) (sqrt_nonneg _) h (fun t _ => ?_) (fun t ht => ?_) ?_
  · have e : (fun η => second η (.shut l r) / 2) = fun η => mom η l r 2 / mom η l r 0 / 2 := funext fun η => by rw [second_shut hlr]
    rw [e]
    refine (((dm 2 _).div (dm 0 _) (p _ 0).ne').div_const 2).congr_deriv ?_
    ring
  · set z := η + t * δ
    have m0 := p z 0; have m2 := p z 2
    have c := cov_bound (η := z) hl hlr
    set C := mom z l r 3 * mom z l r 0 - mom z l r 2 * mom z l r 1 with hC
    rw [second_shut hlr]
    have v := var_mom hlr z m0
    rw [← hV] at v
    -- the square of what is asked
    have key : |-C / mom z l r 0 ^ 2 / 2| ≤ √10 * √(V η) * (mom z l r 2 / mom z l r 0 / 2) := by
      refine abs_le_of_sq_le_sq ?_ (by positivity)
      rw [mul_pow, mul_pow, sq_sqrt (by norm_num), sq_sqrt (V0 η).le]
      have a : (-C / mom z l r 0 ^ 2 / 2) ^ 2 = C ^ 2 / mom z l r 0 ^ 4 / 4 := by field_simp; norm_num
      have b : C ^ 2 ≤ 5 * (V z * mom z l r 0 ^ 2) * mom z l r 2 ^ 2 := by rw [v, div_mul_cancel₀ _ (by positivity)]; exact c
      rw [a]
      calc C ^ 2 / mom z l r 0 ^ 4 / 4 ≤ 5 * (V z * mom z l r 0 ^ 2) * mom z l r 2 ^ 2 / mom z l r 0 ^ 4 / 4 := by gcongr
        _ ≤ 5 * (2 * V η * mom z l r 0 ^ 2) * mom z l r 2 ^ 2 / mom z l r 0 ^ 4 / 4 := by have := two t ht; gcongr
        _ = _ := by field_simp; ring
    refine key.trans ?_
    have : √10 ≤ 3.17 := by rw [sqrt_le_left (by norm_num)]; norm_num
    have : 0 ≤ mom z l r 2 / mom z l r 0 / 2 := by positivity
    gcongr
  · rw [second_shut hlr]; have := p η 2; have := p η 0; positivity

/-! ## Lemma E2 -/

/-- One row: its weight, its age at failure, what it was seen through, and its covariates. -/
structure Row (p : ℕ) where
  n : ℝ
  s : ℝ
  seen : Seen
  x : Fin p → ℝ

/-- The row's part of the flat laws' log-likelihood. -/
noncomputable def Row.term (row : Row p) : Term p := termOf row.n row.s row.x row.seen

@[simp] lemma row_x (row : Row p) : row.term.x = row.x := by unfold Row.term; cases row.seen <;> rfl
@[simp] lemma row_n (row : Row p) : row.term.n = row.n := by unfold Row.term; cases row.seen <;> rfl

lemma row_fair {row : Row p} (hn : 0 < row.n) (hf : row.seen.Fits row.s) : row.term.Fair := by
  unfold Row.term
  cases e : row.seen with
  | entry l => exact lognormal_known_fair hn _ _
  | shut l r => rw [e] at hf; exact shut_term_fair hf.2 hn _ _
  | right l => exact lognormal_known_fair hn _ _
  | left r => exact left_term_fair hn _ _ _

lemma row_keeps {row : Row p} (hf : row.seen.Fits row.s) {η : ℝ} (h : η ∈ row.term.on) : Keeps row.term η (numberOf η row.seen) := by
  unfold Row.term at *
  cases e : row.seen with
  | entry l => rw [e] at h; simp only [termOf, numberOf]; rw [abs_of_pos (show 0 < η from h)]; exact lognormal_known_keeps _ _ _ h
  | shut l r => rw [e] at hf; exact shut_window_keeps hf.2 _ _ _ _
  | right l => rw [e] at h; simp only [termOf, numberOf]; rw [abs_of_pos (show 0 < η from h)]; exact lognormal_known_keeps _ _ _ h
  | left r => rw [e] at h; exact (open_left _ _ _ _ h).2

/-- **One row of Lemma E2.** What it adds to `T` moves by at most `3.57 |δ| √|φ''|` of the sizes of its terms. -/
lemma push_moves {row : Row p} (hf : row.seen.Fits row.s) {η δ : ℝ} (h : η ∈ row.term.on) (h1 : numberOf η row.seen * |δ| ≤ log 2) (h2 : |δ| * √|row.term.φ'' η| ≤ 0.035) :
    |pushOf row.s (η + δ) row.seen - pushOf row.s η row.seen| ≤ 3.57 * (|δ| * √|row.term.φ'' η|) * sizeOf row.s η row.seen ∧ 0 ≤ sizeOf row.s η row.seen := by
  have way := ((row_keeps hf h).2 δ h1).1
  obtain ⟨n, s, seen, x⟩ := row
  have root : ∀ η : ℝ, √|(-(η ^ 2)⁻¹)| = 1 / |η| := fun η => by rw [abs_neg, abs_of_nonneg (by positivity), sqrt_inv, sqrt_sq_eq_abs, one_div]
  have grow : ∀ {a b c S : ℝ}, 0 ≤ c → b ≤ S → a ≤ 3.57 * c * b → a ≤ 3.57 * c * S := fun hc hS h => h.trans (by gcongr)
  cases seen with
  | entry l =>
    obtain ⟨hl, hls⟩ : 0 ≤ l ∧ l ≤ s := hf
    have hη : 0 < η := h
    have hη' : 0 < η + δ := way
    simp only [Row.term, termOf, lognormalKnown] at h2 ⊢
    rw [root, abs_of_pos hη] at h2 ⊢
    have m := right_moves (C := 0) hl le_rfl hη h2
    have sq : 0 ≤ (s ^ 2 - l ^ 2) / 2 := by nlinarith
    have q : 0 ≤ (s - l) / η := div_nonneg (by linarith) hη.le
    have b : l / η ≤ s / η := by gcongr
    have c : 0 ≤ l / η := by positivity
    have d : 0 ≤ 1 / η ^ 2 := by positivity
    simp only [pushOf, sizeOf]
    refine ⟨?_, by linarith⟩
    have e : s / (η + δ) + 1 / (η + δ) ^ 2 - (s ^ 2 - l ^ 2) / 2 - (s - l) / (η + δ) - (s / η + 1 / η ^ 2 - (s ^ 2 - l ^ 2) / 2 - (s - l) / η) = (0 + l / (η + δ) + 1 / (η + δ) ^ 2) - (0 + l / η + 1 / η ^ 2) := by
      rw [sub_div, sub_div]; ring
    rw [e]; exact grow (by positivity) (by linarith) m
  | right l =>
    have hl : 0 ≤ l := hf
    have hη : 0 < η := h
    have hη' : 0 < η + δ := way
    simp only [Row.term, termOf, lognormalKnown] at h2 ⊢
    rw [root, abs_of_pos hη] at h2 ⊢
    have m := right_moves (C := l ^ 2 / 2) hl (by positivity) hη h2
    simp only [pushOf, sizeOf]
    rw [second_right hη, second_right hη']
    refine ⟨?_, by positivity⟩
    have e : ((l ^ 2 + 2 * l / (η + δ) + 2 / (η + δ) ^ 2 - s ^ 2) / 2 - (l ^ 2 + 2 * l / η + 2 / η ^ 2 - s ^ 2) / 2) = (l ^ 2 / 2 + l / (η + δ) + 1 / (η + δ) ^ 2) - (l ^ 2 / 2 + l / η + 1 / η ^ 2) := by ring
    rw [e]; exact grow (by positivity) (by have := sq_nonneg s; have : (l ^ 2 + 2 * l / η + 2 / η ^ 2 + s ^ 2) / 2 = l ^ 2 / 2 + l / η + 1 / η ^ 2 + s ^ 2 / 2 := by ring
                                           linarith) m
  | left r =>
    have hη : η < 0 := h
    have hη' : η + δ < 0 := way
    simp only [Row.term, termOf, leftTerm] at h2 ⊢
    rw [root] at h2 ⊢
    have m := left_moves (r := r) hη h2
    simp only [pushOf, sizeOf]
    rw [second_left hη, second_left hη']
    refine ⟨?_, by positivity⟩
    rw [show ∀ a b : ℝ, (a - s ^ 2) / 2 - (b - s ^ 2) / 2 = a / 2 - b / 2 from fun a b => by ring]
    exact grow (by positivity) (by have := sq_nonneg s; linarith) m
  | shut l r =>
    obtain ⟨hl, hlr⟩ : 0 ≤ l ∧ l < r := hf
    obtain ⟨g1, g2, g3, g4⟩ := shut_facts hlr
    have V0 := tiltVar_pos (bounded_all g1 g2 g3 η) (tiltInt_pos (bounded_all g1 g2 g3 η) (measure_ne_zero g4)) g4
    simp only [Row.term, termOf, shutTerm, numberOf] at h1 h2 ⊢
    rw [abs_neg, abs_of_pos V0] at h2 ⊢
    have m := shut_moves hl hlr h1 h2
    have pos : 0 ≤ second η (.shut l r) := by rw [second_shut hlr]; have := mom_pos (η := η) hl hlr 2; have := mom_pos (η := η) hl hlr 0; positivity
    simp only [pushOf, sizeOf]
    refine ⟨?_, by positivity⟩
    rw [show ∀ a b : ℝ, (a - s ^ 2) / 2 - (b - s ^ 2) / 2 = a / 2 - b / 2 from fun a b => by ring]
    exact grow (by positivity) (by have := sq_nonneg s; linarith) m

variable {ι : Type*} [Fintype ι] (rows : ι → Row p)

/-- `T k`, the slope in `b²` from the flat law `k`. -/
noncomputable def pushAt (k : Fin p → ℝ) : ℝ := ∑ i, (rows i).n * pushOf (rows i).s ((rows i).x ⬝ᵥ k) (rows i).seen

/-- `S`, the sizes of its terms. -/
noncomputable def sizeAt (k : Fin p → ℝ) : ℝ := ∑ i, (rows i).n * sizeOf (rows i).s ((rows i).x ⬝ᵥ k) (rows i).seen

variable {rows}

/-- **Lemma E2** of truncated.rst. Every row is an exact failure, of a weight of at least `n₀`, `n₀ ≤ 1`. The climb of the flat laws' log-likelihood ended at `k₀`, with what Lemma E1 asks and its numbers `c i`; `κ = λ / √n₀ ≤ 1 / 40`. For the top `k` then `|T k - T k₀| ≤ 5.4 κ S`,
and so `T k₀ < -5.4 κ S` proves `T k < 0`. -/
theorem slope_at_top (hn : ∀ i, 0 < (rows i).n) (hf : ∀ i, (rows i).seen.Fits (rows i).s) {n₀ : ℝ} (h0 : 0 < n₀) (_h1 : n₀ ≤ 1) (hn₀ : ∀ i, n₀ ≤ (rows i).n) {k₀ : Fin p → ℝ} (hk₀ : k₀ ∈ Range fun i => (rows i).term)
    (hB : IsUnit (bendAt (fun i => (rows i).term) k₀).det) (hA : ∀ i, pull (fun i => (rows i).term) k₀ * (numberOf ((rows i).x ⬝ᵥ k₀) (rows i).seen * lever (fun i => (rows i).term) k₀ i) ≤ 1 / 2)
    {κ : ℝ} (hκ : κ = pull (fun i => (rows i).term) k₀ / √n₀) (hκ' : κ ≤ 1 / 40) {k : Fin p → ℝ} (hk : k ∈ Range fun i => (rows i).term) (hb : ∀ y ∈ Range fun i => (rows i).term, height (fun i => (rows i).term) y ≤ height (fun i => (rows i).term) k) :
    |pushAt rows k - pushAt rows k₀| ≤ 5.4 * κ * sizeAt rows k₀ ∧ (pushAt rows k₀ < -(5.4 * κ * sizeAt rows k₀) → pushAt rows k < 0) := by
  set T : ι → Term p := fun i => (rows i).term with hT
  have fair : ∀ i, (T i).Fair := fun i => row_fair (hn i) (hf i)
  have xT : ∀ i, (T i).x = (rows i).x := fun i => row_x _
  have nT : ∀ i, (T i).n = (rows i).n := fun i => row_n _
  have on : ∀ i, (rows i).x ⬝ᵥ k₀ ∈ (rows i).term.on := fun i => by have := hk₀ i; rwa [row_x] at this
  have holds : Holds T k₀ fun i => numberOf ((rows i).x ⬝ᵥ k₀) (rows i).seen := fun i => by have := row_keeps (hf i) (on i); rw [xT]; exact this
  obtain ⟨-, near, -⟩ := climb_end fair hB holds hA hk₀
  obtain ⟨n1, n2⟩ := near k hk hb
  set d := k - k₀ with hd
  set l := pull T k₀ with hl
  have l0 : 0 ≤ l := sqrt_nonneg _
  have r0 : 0 < √n₀ := sqrt_pos.mpr h0
  have κ0 : 0 ≤ κ := hκ ▸ div_nonneg l0 r0.le
  have ek : ∀ i, (rows i).x ⬝ᵥ k = (rows i).x ⬝ᵥ k₀ + (rows i).x ⬝ᵥ d := fun i => by rw [← dotProduct_add, hd, add_sub_cancel]
  -- `ρ i = |δ i| √|φ''|`
  set ρ : ι → ℝ := fun i => |(rows i).x ⬝ᵥ d| * √|(rows i).term.φ'' ((rows i).x ⬝ᵥ k₀)| with hρ
  have ρ0 : ∀ i, 0 ≤ ρ i := fun i => by positivity
  have u : ∑ i, (rows i).n * ρ i ^ 2 = away T k₀ d ^ 2 := by
    rw [away, sq_sqrt (form_nonneg fair k₀ d), bend_form]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [hρ]
    rw [mul_pow, sq_abs, sq_sqrt (abs_nonneg _), xT, nT]; ring
  have small : ∀ i, ρ i ≤ 0.035 := fun i => by
    have a : n₀ * ρ i ^ 2 ≤ away T k₀ d ^ 2 := by
      rw [← u]
      refine (mul_le_mul_of_nonneg_right (hn₀ i) (sq_nonneg _)).trans ?_
      exact Finset.single_le_sum (f := fun i => (rows i).n * ρ i ^ 2) (fun i _ => mul_nonneg (hn i).le (sq_nonneg _)) (Finset.mem_univ i)
    have b : (√n₀ * ρ i) ^ 2 ≤ away T k₀ d ^ 2 := by rw [mul_pow, sq_sqrt h0.le]; exact a
    have c := (abs_le_of_sq_le_sq' b (sqrt_nonneg _)).2
    have e : l = κ * √n₀ := by rw [hκ]; field_simp
    have : √n₀ * ρ i ≤ √n₀ * (1.39 * κ) := by rw [e] at n2; linarith
    have := le_of_mul_le_mul_left this r0
    linarith
  have move := fun i => push_moves (hf i) (on i) (by have := n1 i; rwa [xT] at this) (small i)
  set s : ι → ℝ := fun i => sizeOf (rows i).s ((rows i).x ⬝ᵥ k₀) (rows i).seen with hs
  have s0 : ∀ i, 0 ≤ s i := fun i => (move i).2
  have S : sizeAt rows k₀ = ∑ i, (rows i).n * s i := rfl
  have S0 : 0 ≤ sizeAt rows k₀ := Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (s0 i)
  -- Cauchy and Schwarz, and a sum of squares under the square of the sum
  have cs : ∑ i, (rows i).n * (ρ i * s i) ≤ 1.39 * κ * sizeAt rows k₀ := by
    have a := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => √(rows i).n * ρ i) fun i => √(rows i).n * s i
    have w : ∀ i, √(rows i).n * √(rows i).n = (rows i).n := fun i => mul_self_sqrt (hn i).le
    have e1 : ∑ i, (√(rows i).n * ρ i) * (√(rows i).n * s i) = ∑ i, (rows i).n * (ρ i * s i) := Finset.sum_congr rfl fun i _ => by linear_combination (ρ i * s i) * w i
    have e2 : ∑ i, (√(rows i).n * ρ i) ^ 2 = away T k₀ d ^ 2 := by rw [← u]; exact Finset.sum_congr rfl fun i _ => by linear_combination (ρ i ^ 2) * w i
    have e3 : n₀ * ∑ i, (√(rows i).n * s i) ^ 2 ≤ sizeAt rows k₀ ^ 2 := by
      rw [Finset.mul_sum, S, sq (∑ i, (rows i).n * s i), Finset.sum_mul]
      refine Finset.sum_le_sum fun i _ => ?_
      have one := Finset.single_le_sum (f := fun i => (rows i).n * s i) (fun i _ => mul_nonneg (hn i).le (s0 i)) (Finset.mem_univ i)
      have n0s : n₀ * s i ≤ ∑ i, (rows i).n * s i := (mul_le_mul_of_nonneg_right (hn₀ i) (s0 i)).trans one
      calc n₀ * (√(rows i).n * s i) ^ 2 = (rows i).n * s i * (n₀ * s i) := by linear_combination (n₀ * s i ^ 2) * w i
        _ ≤ _ := mul_le_mul_of_nonneg_left n0s (mul_nonneg (hn i).le (s0 i))
    rw [e1, e2] at a
    have b : (√n₀ * ∑ i, (rows i).n * (ρ i * s i)) ^ 2 ≤ (away T k₀ d * sizeAt rows k₀) ^ 2 := by
      rw [mul_pow, sq_sqrt h0.le, mul_pow]
      calc n₀ * (∑ i, (rows i).n * (ρ i * s i)) ^ 2 ≤ n₀ * (away T k₀ d ^ 2 * ∑ i, (√(rows i).n * s i) ^ 2) := mul_le_mul_of_nonneg_left a h0.le
        _ = away T k₀ d ^ 2 * (n₀ * ∑ i, (√(rows i).n * s i) ^ 2) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left e3 (sq_nonneg _)
    have c := (abs_le_of_sq_le_sq' b (mul_nonneg (sqrt_nonneg _) S0)).2
    have e : l = κ * √n₀ := by rw [hκ]; field_simp
    have f : √n₀ * ∑ i, (rows i).n * (ρ i * s i) ≤ √n₀ * (1.39 * κ * sizeAt rows k₀) := by
      have := mul_le_mul_of_nonneg_right n2 S0; rw [e] at this; linarith
    exact le_of_mul_le_mul_left f r0
  have main : |pushAt rows k - pushAt rows k₀| ≤ 5.4 * κ * sizeAt rows k₀ := by
    unfold pushAt
    rw [← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    have : ∀ i ∈ Finset.univ, |(rows i).n * pushOf (rows i).s ((rows i).x ⬝ᵥ k) (rows i).seen - (rows i).n * pushOf (rows i).s ((rows i).x ⬝ᵥ k₀) (rows i).seen| ≤ 3.57 * ((rows i).n * (ρ i * s i)) := fun i _ => by
      rw [← mul_sub, abs_mul, abs_of_pos (hn i), ek]
      have := mul_le_mul_of_nonneg_left (move i).1 (hn i).le
      refine this.trans (le_of_eq ?_); simp only [hρ, hs]; ring
    refine (Finset.sum_le_sum this).trans ?_
    rw [← Finset.mul_sum]
    have : 0 ≤ κ * sizeAt rows k₀ := mul_nonneg κ0 S0
    linarith
  exact ⟨main, fun h => by have := (abs_le.mp main).2; linarith⟩

end Surpyval.TruncatedSlopeAtTop

#print axioms Surpyval.TruncatedSlopeAtTop.slope_at_top
