import Mathlib

/-!
# Bounds in whole numbers, for the kernel
-/

namespace Surpyval.GeneralIntervals

open MeasureTheory intervalIntegral

/-- `a / 2 ^ p` is not above `x`. -/
def Lo (p a : ℕ) (x : ℝ) : Prop := (a : ℝ) ≤ x * 2 ^ p

/-- `a / 2 ^ p` is not below `x`. -/
def Hi (p a : ℕ) (x : ℝ) : Prop := x * 2 ^ p ≤ a

/-! ### The functions `e^{-y}`, `(1 - e^{-y}) / y`, `2 (e^{-y} - 1 + y) / y²` and on -/

/-- `g 0 y = e^{-y}`, and `g j y` is the mean of `e^{-y (1 - s)}` for `s` with the density `j s^(j - 1)` on `(0, 1)`. -/
noncomputable def g (j : ℕ) (y : ℝ) : ℝ :=
  if j = 0 then Real.exp (-y) else ∫ s in (0 : ℝ)..1, j * s ^ (j - 1) * Real.exp (-(y * (1 - s)))

theorem g_zero (y : ℝ) : g 0 y = Real.exp (-y) := by simp [g]

theorem g_succ (j : ℕ) (y : ℝ) :
    g (j + 1) y = ∫ s in (0 : ℝ)..1, ((j : ℝ) + 1) * s ^ j * Real.exp (-(y * (1 - s))) := by
  simp [g]

/-- `g j = 1 - y / (j + 1) g (j + 1)`. -/
theorem g_step (j : ℕ) (y : ℝ) : g j y = 1 - y / (j + 1) * g (j + 1) y := by
  have hj : ((j : ℝ) + 1) ≠ 0 := by positivity
  have hd : ∀ s ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun s => Real.exp (-(y * (1 - s))))
      (y * Real.exp (-(y * (1 - s)))) s := by
    intro s _
    have h : HasDerivAt (fun s : ℝ => -(y * (1 - s))) y s := by
      have := ((hasDerivAt_id s).const_mul y).sub_const y
      simp only [id_eq, mul_one] at this
      refine this.congr_of_eventuallyEq (Filter.Eventually.of_forall fun u => ?_)
      ring
    simpa [mul_comm] using h.exp
  rcases Nat.eq_zero_or_pos j with rfl | h0
  · rw [g_zero, g_succ]
    have := integral_eq_sub_of_hasDerivAt hd (by apply Continuous.intervalIntegrable; fun_prop)
    simp only [Nat.cast_zero, zero_add, pow_zero, one_mul, mul_one, div_one]
    rw [← intervalIntegral.integral_const_mul, this]
    simp
  · obtain ⟨i, rfl⟩ : ∃ i, j = i + 1 := ⟨j - 1, by omega⟩
    rw [g_succ, g_succ]
    have hu : ∀ s ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun s : ℝ => s ^ (i + 1))
        (((i : ℝ) + 1) * s ^ i) s := by
      intro s _
      simpa using hasDerivAt_pow (i + 1) s
    have h := integral_mul_deriv_eq_deriv_mul hu hd
      (by apply Continuous.intervalIntegrable; fun_prop)
      (by apply Continuous.intervalIntegrable; fun_prop)
    rw [show y / (((i + 1 : ℕ) : ℝ) + 1) * ∫ s in (0 : ℝ)..1, (((i + 1 : ℕ) : ℝ) + 1) * s ^ (i + 1)
        * Real.exp (-(y * (1 - s))) = ∫ s in (0 : ℝ)..1, s ^ (i + 1) * (y * Real.exp (-(y * (1 - s)))) by
      rw [← intervalIntegral.integral_const_mul]
      refine integral_congr fun s _ => ?_
      field_simp, h]
    simp

theorem g_nonneg (j : ℕ) (y : ℝ) : 0 ≤ g j y := by
  cases j with
  | zero => rw [g_zero]; positivity
  | succ j =>
    rw [g_succ]
    exact integral_nonneg zero_le_one fun s hs => by have := hs.1; positivity

theorem g_le_one (j : ℕ) {y : ℝ} (hy : 0 ≤ y) : g j y ≤ 1 := by
  rw [g_step]
  have := g_nonneg (j + 1) y
  have : 0 ≤ y / (j + 1) * g (j + 1) y := by positivity
  linarith

theorem g_one_mul (y : ℝ) : y * g 1 y = 1 - Real.exp (-y) := by
  have := g_step 0 y; rw [g_zero] at this; simp at this; linarith

theorem g_two_mul (y : ℝ) : y ^ 2 * g 2 y = 2 * (Real.exp (-y) - 1 + y) := by
  have h := g_step 1 y; have h' := g_one_mul y
  norm_num at h
  rw [h] at h'; nlinarith

/-- From `y` to `2 y`. -/
theorem g_zero_double (y : ℝ) : g 0 (2 * y) = g 0 y * g 0 y := by
  rw [g_zero, g_zero, ← Real.exp_add]; congr 1; ring

theorem g_one_double (y : ℝ) : g 1 (2 * y) = g 1 y * (1 + g 0 y) / 2 := by
  rcases eq_or_ne y 0 with rfl | hy
  · have := g_step 0 0; have h1 := g_step 1 0; simp at this h1; simp [this, h1]
  · have h := g_one_mul (2 * y); have h' := g_one_mul y
    rw [← g_zero] at h h'; rw [g_zero_double] at h
    have : y * (g 1 (2 * y) - g 1 y * (1 + g 0 y) / 2) = 0 := by linear_combination h / 2 - (1 + g 0 y) / 2 * h'
    rcases mul_eq_zero.mp this with h | h
    · exact absurd h hy
    · linarith

theorem g_two_double (y : ℝ) : g 2 (2 * y) = (g 1 y * g 1 y + g 2 y) / 2 := by
  rcases eq_or_ne y 0 with rfl | hy
  · have h1 := g_step 1 0; have h2 := g_step 2 0; simp at h1 h2; simp [h1, h2]
  · have h := g_two_mul (2 * y); have h' := g_two_mul y; have h1 := g_one_mul y
    rw [← g_zero] at h h' h1; rw [g_zero_double] at h
    have : y ^ 2 * (g 2 (2 * y) - (g 1 y * g 1 y + g 2 y) / 2) = 0 := by
      have e : g 0 y = 1 - y * g 1 y := by linarith
      rw [e] at h h'
      linear_combination h / 4 - h' / 2
    rcases mul_eq_zero.mp this with h | h
    · exact absurd h (by positivity)
    · linarith

/-! ### Whole numbers -/

theorem Lo.zero {p : ℕ} {x : ℝ} (h : 0 ≤ x) : Lo p 0 x := by simp only [Lo, Nat.cast_zero]; positivity

theorem lo_one (p : ℕ) : Lo p (2 ^ p) 1 := by simp [Lo]

theorem hi_one (p : ℕ) : Hi p (2 ^ p) 1 := by simp [Hi]

theorem Lo.mono {p a : ℕ} {x y : ℝ} (h : Lo p a x) (hxy : x ≤ y) : Lo p a y :=
  le_trans h (by gcongr)

theorem Hi.mono {p a : ℕ} {x y : ℝ} (h : Hi p a x) (hxy : y ≤ x) : Hi p a y :=
  le_trans (by gcongr) h

theorem Lo.le {p a b : ℕ} {x : ℝ} (h : Lo p a x) (hab : b ≤ a) : Lo p b x :=
  le_trans (by exact_mod_cast hab) h

theorem Hi.le {p a b : ℕ} {x : ℝ} (h : Hi p a x) (hab : a ≤ b) : Hi p b x :=
  le_trans h (by exact_mod_cast hab)

/-- What a check gives: the lower end of `y` is above the upper end of `x`. -/
theorem lt_of_hi_lo {p a b : ℕ} {x y : ℝ} (hx : Hi p a x) (hy : Lo p b y)
    (h : Nat.ble (Nat.succ a) b = true) : x < y := by
  have h' : (a : ℝ) < b := by exact_mod_cast Nat.le_of_ble_eq_true h
  exact lt_of_mul_lt_mul_right ((lt_of_le_of_lt hx h').trans_le hy) (by positivity)

theorem Lo.add {p a b : ℕ} {x y : ℝ} (hx : Lo p a x) (hy : Lo p b y) : Lo p (Nat.add a b) (x + y) := by
  simp only [Lo, Nat.add_eq] at *; push_cast; linarith

theorem Hi.add {p a b : ℕ} {x y : ℝ} (hx : Hi p a x) (hy : Hi p b y) : Hi p (Nat.add a b) (x + y) := by
  simp only [Hi, Nat.add_eq] at *; push_cast; linarith

/-- (Below 0 the lower end is 0: so the difference has to be known not to be below 0.) -/
theorem Lo.sub {p a b : ℕ} {x y : ℝ} (hx : Lo p a x) (hy : Hi p b y) (h : y ≤ x) :
    Lo p (Nat.sub a b) (x - y) := by
  simp only [Lo, Hi, Nat.sub_eq] at *
  rcases le_total a b with hab | hab
  · rw [Nat.sub_eq_zero_of_le hab, Nat.cast_zero]
    exact mul_nonneg (by linarith) (by positivity)
  · rw [Nat.cast_sub hab]; linarith

theorem Hi.sub {p a b : ℕ} {x y : ℝ} (hx : Hi p a x) (hy : Lo p b y) : Hi p (Nat.sub a b) (x - y) := by
  simp only [Lo, Hi, Nat.sub_eq] at *
  have : (a : ℝ) ≤ (a - b : ℕ) + b := by exact_mod_cast le_tsub_add
  linarith

theorem shift_le (p n : ℕ) : ((Nat.shiftRight n p : ℕ) : ℝ) * 2 ^ p ≤ n := by
  have : Nat.shiftRight n p = n / 2 ^ p := Nat.shiftRight_eq_div_pow n p
  rw [this]; exact_mod_cast Nat.div_mul_le_self n (2 ^ p)

theorem le_shift (p n : ℕ) : (n : ℝ) ≤ ((Nat.succ (Nat.shiftRight n p) : ℕ) : ℝ) * 2 ^ p := by
  have : Nat.shiftRight n p = n / 2 ^ p := Nat.shiftRight_eq_div_pow n p
  rw [this]
  have := (Nat.lt_mul_div_succ n (show 0 < 2 ^ p by positivity)).le
  rw [mul_comm] at this
  exact_mod_cast this

theorem Lo.mul {p a b : ℕ} {x y : ℝ} (hx : Lo p a x) (hy : Lo p b y) (h0 : 0 ≤ x) :
    Lo p (Nat.shiftRight (Nat.mul a b) p) (x * y) := by
  have h := shift_le p (Nat.mul a b)
  simp only [Lo, Nat.mul_eq] at *
  push_cast at h
  have : (a : ℝ) * b ≤ (x * 2 ^ p) * (y * 2 ^ p) := by
    apply mul_le_mul hx hy <;> positivity
  refine le_of_mul_le_mul_right (h.trans (this.trans (le_of_eq (by ring)))) (show (0 : ℝ) < 2 ^ p by positivity)

theorem Hi.mul {p a b : ℕ} {x y : ℝ} (hx : Hi p a x) (hy : Hi p b y) (h0 : 0 ≤ y) :
    Hi p (Nat.succ (Nat.shiftRight (Nat.mul a b) p)) (x * y) := by
  have h := le_shift p (Nat.mul a b)
  simp only [Hi, Nat.mul_eq] at *
  rw [Nat.cast_mul] at h
  have : (x * 2 ^ p) * (y * 2 ^ p) ≤ (a : ℝ) * b := by
    apply mul_le_mul hx hy <;> positivity
  exact le_of_mul_le_mul_right ((le_of_eq (by ring)).trans (this.trans h)) (show (0 : ℝ) < 2 ^ p by positivity)

theorem div_def' (a b : ℕ) : Nat.div a b = a / b := rfl

theorem Lo.divNat {p a n : ℕ} {x : ℝ} (hx : Lo p a x) (hn : 0 < n) : Lo p (Nat.div a n) (x / n) := by
  simp only [Lo, div_def'] at *
  have h : ((a / n : ℕ) : ℝ) ≤ (a : ℝ) / n := Nat.cast_div_le
  have : (a : ℝ) / n ≤ x * 2 ^ p / n := by gcongr
  exact h.trans (this.trans (le_of_eq (by ring)))

theorem Hi.divNat {p a n : ℕ} {x : ℝ} (hx : Hi p a x) (hn : 0 < n) : Hi p (Nat.succ (Nat.div a n)) (x / n) := by
  simp only [Hi, div_def'] at *
  have h : (a : ℝ) / n ≤ ((a / n : ℕ) : ℝ) + 1 := (Nat.lt_floor_add_one ((a : ℝ) / n)).le.trans (by rw [Nat.floor_div_eq_div])
  have : x * 2 ^ p / n ≤ (a : ℝ) / n := by gcongr
  push_cast
  exact (le_of_eq (by ring)).trans (this.trans h)

/-- A quotient: `x / y` with `y > 0`. -/
theorem Lo.div {p a b : ℕ} {x y : ℝ} (hx : Lo p a x) (hy : Hi p b y) (h0 : 0 < y) :
    Lo p (Nat.div (Nat.shiftLeft a p) b) (x / y) := by
  have e : Nat.shiftLeft a p = a * 2 ^ p := Nat.shiftLeft_eq a p
  simp only [Lo, Hi, div_def', e] at *
  have hb : (0 : ℝ) < b := lt_of_lt_of_le (by positivity) hy
  have h : ((a * 2 ^ p / b : ℕ) : ℝ) ≤ ((a * 2 ^ p : ℕ) : ℝ) / b := Nat.cast_div_le
  refine h.trans ?_
  push_cast
  rw [div_le_iff₀ hb, div_mul_eq_mul_div, div_mul_eq_mul_div, le_div_iff₀ h0]
  calc (a : ℝ) * 2 ^ p * y = a * (y * 2 ^ p) := by ring
    _ ≤ (x * 2 ^ p) * b := by apply mul_le_mul hx hy <;> first | positivity | exact le_trans (Nat.cast_nonneg a) hx

theorem Hi.div {p a b : ℕ} {x y : ℝ} (hx : Hi p a x) (hy : Lo p b y) (hb : Nat.ble 1 b = true) :
    Hi p (Nat.succ (Nat.div (Nat.shiftLeft a p) b)) (x / y) := by
  have e : Nat.shiftLeft a p = a * 2 ^ p := Nat.shiftLeft_eq a p
  have hb' : (0 : ℝ) < b := by exact_mod_cast Nat.le_of_ble_eq_true hb
  simp only [Lo, Hi, div_def', e] at *
  have h0 : 0 < y := by
    by_contra h
    have : y * 2 ^ p ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp h) (by positivity)
    linarith
  have h : ((a * 2 ^ p : ℕ) : ℝ) / b ≤ ((a * 2 ^ p / b : ℕ) : ℝ) + 1 :=
    (Nat.lt_floor_add_one (((a * 2 ^ p : ℕ) : ℝ) / b)).le.trans (by rw [Nat.floor_div_eq_div])
  push_cast at h ⊢
  refine le_trans ?_ h
  rw [le_div_iff₀ hb', div_mul_eq_mul_div, div_mul_eq_mul_div, div_le_iff₀ h0]
  calc x * 2 ^ p * b ≤ a * (y * 2 ^ p) := by apply mul_le_mul hx hy <;> positivity
    _ = _ := by ring

/-- A product over a whole number, with one rounding. -/
theorem Hi.mulDiv {p a b n : ℕ} {x y : ℝ} (hx : Hi p a x) (hy : Hi p b y) (h0 : 0 ≤ y) (hn : 0 < n) :
    Hi p (Nat.succ (Nat.div (Nat.shiftRight (Nat.mul a b) p) n)) (x * y / n) := by
  have e : Nat.div (Nat.shiftRight (Nat.mul a b) p) n = a * b / (2 ^ p * n) := by
    have : Nat.shiftRight (Nat.mul a b) p = a * b / 2 ^ p := Nat.shiftRight_eq_div_pow _ p
    rw [this, div_def', Nat.div_div_eq_div_mul]
  have h := (Nat.lt_mul_div_succ (a * b) (show 0 < 2 ^ p * n by positivity)).le
  have h' : (a : ℝ) * b ≤ 2 ^ p * n * (((a * b / (2 ^ p * n) : ℕ) : ℝ) + 1) := by exact_mod_cast h
  have h2 : (x * 2 ^ p) * (y * 2 ^ p) ≤ (a : ℝ) * b := by
    apply mul_le_mul hx hy <;> positivity
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [e, Hi, Nat.cast_succ, div_mul_eq_mul_div, div_le_iff₀ hn']
  refine le_of_mul_le_mul_right ?_ (show (0 : ℝ) < 2 ^ p by positivity)
  calc _ = (x * 2 ^ p) * (y * 2 ^ p) := by ring
    _ ≤ _ := h2.trans h'
    _ = _ := by ring

/-! ### Bounds of `g` at `a / 2 ^ p`, up to about 1 -/

/-- From the tail: `n` steps of `g j = 1 - y / (j + 1) g (j + 1)`, upwards or downwards by turns. -/
def gb (p a n : ℕ) : Bool → ℕ → ℕ :=
  Nat.rec (fun b _ => cond b (Nat.pow 2 p) 0)
    (fun _ ih b j => cond b
      (Nat.sub (Nat.pow 2 p) (Nat.div (Nat.shiftRight (Nat.mul a (ih false (Nat.succ j))) p) (Nat.succ j)))
      (Nat.sub (Nat.pow 2 p) (Nat.succ (Nat.div (Nat.shiftRight (Nat.mul a (ih true (Nat.succ j))) p) (Nat.succ j))))) n

theorem gb_spec {p a : ℕ} {y : ℝ} (hy : y * 2 ^ p = a) (n : ℕ) :
    ∀ j, Hi p (gb p a n true j) (g j y) ∧ Lo p (gb p a n false j) (g j y) := by
  have hy0 : 0 ≤ y := by
    have : 0 ≤ y * 2 ^ p := by rw [hy]; positivity
    exact nonneg_of_mul_nonneg_left this (by positivity)
  induction n with
  | zero => exact fun j => ⟨(hi_one p).mono (g_le_one j hy0), Lo.zero (g_nonneg j y)⟩
  | succ n ih =>
    intro j
    obtain ⟨h1, h2⟩ := ih (j + 1)
    have e : g j y = 1 - y * g (j + 1) y / ((j + 1 : ℕ) : ℝ) := by rw [g_step]; push_cast; ring
    constructor
    · rw [e]
      exact (hi_one p).sub ((Lo.mul (le_of_eq hy.symm) h2 hy0).divNat (Nat.succ_pos j))
    · rw [e]
      exact (lo_one p).sub (Hi.mulDiv (le_of_eq hy) h1 (g_nonneg _ _) (Nat.succ_pos j))
        (by rw [← sub_nonneg, ← e]; exact g_nonneg j y)

/-! ### Doubling, for larger `y` -/

/-- `g j` falls. -/
theorem g_anti (j : ℕ) {x y : ℝ} (h : x ≤ y) : g j y ≤ g j x := by
  cases j with
  | zero => rw [g_zero, g_zero]; gcongr
  | succ j =>
    rw [g_succ, g_succ]
    refine integral_mono_on zero_le_one (by apply Continuous.intervalIntegrable; fun_prop)
      (by apply Continuous.intervalIntegrable; fun_prop) fun s hs => ?_
    have h1 : 0 ≤ 1 - s := by linarith [hs.2]
    have h2 := hs.1
    gcongr

/-- `k` doublings of lower bounds of `g 0`, `g 1` and `g 2`, handed to `f`. -/
def dblLo (p : ℕ) : ℕ → (ℕ → ℕ → ℕ → ℕ) → ℕ → ℕ → ℕ → ℕ := fun k f =>
  Nat.rec (fun u v w => f u v w)
    (fun _ ih u v w => ih (Nat.shiftRight (Nat.mul u u) p)
      (Nat.shiftRight (Nat.mul v (Nat.add (Nat.pow 2 p) u)) (Nat.succ p))
      (Nat.div (Nat.add (Nat.shiftRight (Nat.mul v v) p) w) 2)) k

/-- `k` doublings of upper bounds. -/
def dblHi (p : ℕ) : ℕ → (ℕ → ℕ → ℕ → ℕ) → ℕ → ℕ → ℕ → ℕ := fun k f =>
  Nat.rec (fun u v w => f u v w)
    (fun _ ih u v w => ih (Nat.succ (Nat.shiftRight (Nat.mul u u) p))
      (Nat.succ (Nat.shiftRight (Nat.mul v (Nat.add (Nat.pow 2 p) u)) (Nat.succ p)))
      (Nat.succ (Nat.div (Nat.add (Nat.succ (Nat.shiftRight (Nat.mul v v) p)) w) 2))) k

theorem shift_succ (p n : ℕ) : Nat.shiftRight n (Nat.succ p) = Nat.div (Nat.shiftRight n p) 2 := by
  have e (q : ℕ) : Nat.shiftRight n q = n / 2 ^ q := Nat.shiftRight_eq_div_pow n q
  rw [e, e, div_def', Nat.div_div_eq_div_mul, pow_succ]

theorem dblLo_spec {p : ℕ} (k : ℕ) (f : ℕ → ℕ → ℕ → ℕ) : ∀ {u v w : ℕ} {y : ℝ}, Lo p u (g 0 y) →
    Lo p v (g 1 y) → Lo p w (g 2 y) → ∃ u' v' w', Lo p u' (g 0 (2 ^ k * y)) ∧
      Lo p v' (g 1 (2 ^ k * y)) ∧ Lo p w' (g 2 (2 ^ k * y)) ∧ dblLo p k f u v w = f u' v' w' := by
  induction k with
  | zero => intro u v w y hu hv hw; exact ⟨u, v, w, by simpa, by simpa, by simpa, rfl⟩
  | succ k ih =>
    intro u v w y hu hv hw
    have e : (2 : ℝ) ^ (k + 1) * y = 2 ^ k * (2 * y) := by ring
    rw [e]
    refine ih (y := 2 * y) ?_ ?_ ?_
    · rw [g_zero_double]; exact hu.mul hu (g_nonneg _ _)
    · rw [g_one_double, shift_succ]
      exact (hv.mul ((lo_one p).add hu) (g_nonneg _ _)).divNat two_pos
    · rw [g_two_double]
      exact ((hv.mul hv (g_nonneg _ _)).add hw).divNat two_pos

theorem dblHi_spec {p : ℕ} (k : ℕ) (f : ℕ → ℕ → ℕ → ℕ) : ∀ {u v w : ℕ} {y : ℝ}, Hi p u (g 0 y) →
    Hi p v (g 1 y) → Hi p w (g 2 y) → ∃ u' v' w', Hi p u' (g 0 (2 ^ k * y)) ∧
      Hi p v' (g 1 (2 ^ k * y)) ∧ Hi p w' (g 2 (2 ^ k * y)) ∧ dblHi p k f u v w = f u' v' w' := by
  induction k with
  | zero => intro u v w y hu hv hw; exact ⟨u, v, w, by simpa, by simpa, by simpa, rfl⟩
  | succ k ih =>
    intro u v w y hu hv hw
    have e : (2 : ℝ) ^ (k + 1) * y = 2 ^ k * (2 * y) := by ring
    rw [e]
    refine ih (y := 2 * y) ?_ ?_ ?_
    · rw [g_zero_double]; exact hu.mul hu (g_nonneg _ _)
    · rw [g_one_double, shift_succ]
      have := g_nonneg 0 y
      exact Hi.mulDiv hv ((hi_one p).add hu) (by linarith) two_pos
    · rw [g_two_double]
      exact ((hv.mul hv (g_nonneg _ _)).add hw).divNat two_pos

/-- `f` of lower bounds of `g 0`, `g 1`, `g 2` at `2 ^ k a / 2 ^ p`. -/
def gLo (p n k a : ℕ) (f : ℕ → ℕ → ℕ → ℕ) : ℕ :=
  dblLo p k f (gb p a n false 0) (gb p a n false 1) (gb p a n false 2)

def gHi (p n k a : ℕ) (f : ℕ → ℕ → ℕ → ℕ) : ℕ :=
  dblHi p k f (gb p a n true 0) (gb p a n true 1) (gb p a n true 2)

theorem gLo_spec {p k a : ℕ} {x : ℝ} (hx : x * 2 ^ p = 2 ^ k * a) (n : ℕ) (f : ℕ → ℕ → ℕ → ℕ) :
    ∃ u v w, Lo p u (g 0 x) ∧ Lo p v (g 1 x) ∧ Lo p w (g 2 x) ∧ gLo p n k a f = f u v w := by
  have hy : (x / 2 ^ k) * 2 ^ p = a := by field_simp; linarith
  have h := gb_spec hy n
  have := dblLo_spec k f (h 0).2 (h 1).2 (h 2).2
  rwa [mul_div_cancel₀ _ (by positivity : (2 : ℝ) ^ k ≠ 0)] at this

theorem gHi_spec {p k a : ℕ} {x : ℝ} (hx : x * 2 ^ p = 2 ^ k * a) (n : ℕ) (f : ℕ → ℕ → ℕ → ℕ) :
    ∃ u v w, Hi p u (g 0 x) ∧ Hi p v (g 1 x) ∧ Hi p w (g 2 x) ∧ gHi p n k a f = f u v w := by
  have hy : (x / 2 ^ k) * 2 ^ p = a := by field_simp; linarith
  have h := gb_spec hy n
  have := dblHi_spec k f (h 0).1 (h 1).1 (h 2).1
  rwa [mul_div_cancel₀ _ (by positivity : (2 : ℝ) ^ k ≠ 0)] at this

/-! ### The logarithm of a number from 1 on -/

/-- `h j z` is the sum of `z ^ i / (2 (i + j) + 1)`. -/
noncomputable def h (j : ℕ) (z : ℝ) : ℝ := ∑' i : ℕ, z ^ i / (2 * (i + j) + 1)

theorem h_summable (j : ℕ) {z : ℝ} (h0 : 0 ≤ z) (h1 : z < 1) :
    Summable fun i : ℕ => z ^ i / (2 * (i + j) + 1) := by
  refine Summable.of_nonneg_of_le (fun i => by positivity) (fun i => ?_) (summable_geometric_of_lt_one h0 h1)
  exact div_le_self (by positivity) (by
    have : (0 : ℝ) ≤ i := by positivity
    have : (0 : ℝ) ≤ j := by positivity
    linarith)

theorem h_nonneg (j : ℕ) {z : ℝ} (h0 : 0 ≤ z) : 0 ≤ h j z := tsum_nonneg fun i => by positivity

theorem h_le_two (j : ℕ) {z : ℝ} (h0 : 0 ≤ z) (h1 : z ≤ 1 / 2) : h j z ≤ 2 := by
  have h1' : z < 1 := by linarith
  refine (Summable.tsum_le_tsum (fun i => div_le_self (by positivity) ?_) (h_summable j h0 h1')
    (summable_geometric_of_lt_one h0 h1')).trans ?_
  · have : (0 : ℝ) ≤ i := by positivity
    have : (0 : ℝ) ≤ j := by positivity
    linarith
  · rw [tsum_geometric_of_lt_one h0 h1', inv_le_comm₀ (by linarith) two_pos]; linarith

theorem h_step (j : ℕ) {z : ℝ} (h0 : 0 ≤ z) (h1 : z < 1) :
    h j z = 1 / ((2 * j + 1 : ℕ) : ℝ) + z * h (j + 1) z := by
  rw [h, (h_summable j h0 h1).tsum_eq_zero_add, h, ← tsum_mul_left]
  congr 1
  · simp
  · refine tsum_congr fun i => ?_
    push_cast; rw [pow_succ]; ring_nf

theorem h_mono (j : ℕ) {z w : ℝ} (h0 : 0 ≤ z) (hzw : z ≤ w) (h1 : w < 1) : h j z ≤ h j w :=
  Summable.tsum_le_tsum (fun i => by gcongr) (h_summable j h0 (by linarith)) (h_summable j (by linarith) h1)

/-- `log y = 2 u h 0 (u²)` with `u = (y - 1) / (y + 1)`. -/
theorem log_eq_h {y : ℝ} (hy : 1 ≤ y) :
    Real.log y = 2 * (((y - 1) / (y + 1)) * h 0 (((y - 1) / (y + 1)) * ((y - 1) / (y + 1)))) := by
  set u := (y - 1) / (y + 1) with hu
  have hp : 0 < y + 1 := by linarith
  have h0 : 0 ≤ u := div_nonneg (by linarith) hp.le
  have h1 : u < 1 := by rw [hu, div_lt_one hp]; linarith
  have hs := Real.hasSum_log_sub_log_of_abs_lt_one (x := u) (by rwa [abs_of_nonneg h0])
  have e : Real.log y = Real.log (1 + u) - Real.log (1 - u) := by
    rw [← Real.log_div (by linarith) (by linarith)]
    congr 1; rw [eq_div_iff (by linarith), hu]; field_simp; ring
  rw [e, ← hs.tsum_eq, h, ← tsum_mul_left, ← tsum_mul_left]
  refine tsum_congr fun i => ?_
  push_cast; rw [← pow_two, ← pow_mul, pow_succ]; ring

/-- `n` steps of `h j = 1 / (2 j + 1) + z h (j + 1)`, downwards and upwards. -/
def hLo (p a n : ℕ) : ℕ → ℕ :=
  Nat.rec (fun _ => 0) (fun _ ih j => Nat.add (Nat.div (Nat.pow 2 p) (Nat.succ (Nat.mul 2 j)))
    (Nat.shiftRight (Nat.mul a (ih (Nat.succ j))) p)) n

def hHi (p a n : ℕ) : ℕ → ℕ :=
  Nat.rec (fun _ => Nat.pow 2 (Nat.succ p))
    (fun _ ih j => Nat.add (Nat.succ (Nat.div (Nat.pow 2 p) (Nat.succ (Nat.mul 2 j))))
      (Nat.succ (Nat.shiftRight (Nat.mul a (ih (Nat.succ j))) p))) n

theorem hLo_spec {p a : ℕ} {z : ℝ} (hz : Lo p a z) (h0 : 0 ≤ z) (h1 : z < 1) (n : ℕ) :
    ∀ j, Lo p (hLo p a n j) (h j z) := by
  induction n with
  | zero => exact fun j => Lo.zero (h_nonneg j h0)
  | succ n ih =>
    intro j; rw [h_step j h0 h1]
    exact ((lo_one p).divNat (Nat.succ_pos _)).add (hz.mul (ih (j + 1)) h0)

theorem hHi_spec {p a : ℕ} {z : ℝ} (hz : Hi p a z) (h0 : 0 ≤ z) (h1 : z ≤ 1 / 2) (n : ℕ) :
    ∀ j, Hi p (hHi p a n j) (h j z) := by
  induction n with
  | zero =>
    refine fun j => Hi.mono ?_ (h_le_two j h0 h1)
    show (2 : ℝ) * 2 ^ p ≤ ((2 ^ (p + 1) : ℕ) : ℝ)
    push_cast; exact le_of_eq (by ring)
  | succ n ih =>
    intro j; rw [h_step j h0 (by linarith)]
    exact ((hi_one p).divNat (Nat.succ_pos _)).add (hz.mul (ih (j + 1)) (h_nonneg _ h0))

/-- A lower bound of `log y` from one of `y`. -/
def logLo (p n a : ℕ) : ℕ :=
  (fun u => Nat.mul 2 (Nat.shiftRight (Nat.mul u (hLo p (Nat.shiftRight (Nat.mul u u) p) n 0)) p))
    (Nat.div (Nat.shiftLeft (Nat.sub a (Nat.pow 2 p)) p) (Nat.add a (Nat.pow 2 p)))

/-- An upper bound of `log y` from one of `y`, for `y` up to 3. -/
def logHi (p n a : ℕ) : ℕ :=
  (fun u => Nat.mul 2 (Nat.succ (Nat.shiftRight (Nat.mul u
    (hHi p (Nat.succ (Nat.shiftRight (Nat.mul u u) p)) n 0)) p)))
    (Nat.succ (Nat.div (Nat.shiftLeft (Nat.sub a (Nat.pow 2 p)) p) (Nat.add a (Nat.pow 2 p))))

theorem Lo.two {p a : ℕ} {x : ℝ} (h : Lo p a x) : Lo p (Nat.mul 2 a) (2 * x) := by
  simp only [Lo, Nat.mul_eq] at *; push_cast; linarith

theorem Hi.two {p a : ℕ} {x : ℝ} (h : Hi p a x) : Hi p (Nat.mul 2 a) (2 * x) := by
  simp only [Hi, Nat.mul_eq] at *; push_cast; linarith

/-- (A number exactly `a / 2 ^ p`; for an interval by `Real.log_le_log`.) -/
theorem log_spec {p a : ℕ} {y : ℝ} (hy : y * 2 ^ p = a) (h1 : 1 ≤ y) (n : ℕ) :
    Lo p (logLo p n a) (Real.log y) ∧ (y ≤ 3 → Hi p (logHi p n a) (Real.log y)) := by
  have hp : 0 < y + 1 := by linarith
  have h0 : 0 ≤ (y - 1) / (y + 1) := div_nonneg (by linarith) hp.le
  have hlt : (y - 1) / (y + 1) < 1 := by rw [div_lt_one hp]; linarith
  have lo : Lo p a y := le_of_eq hy.symm
  have hi : Hi p a y := le_of_eq hy
  rw [log_eq_h h1]
  constructor
  · have hu := (lo.sub (hi_one p) h1).div (hi.add (hi_one p)) hp
    exact (hu.mul (hLo_spec (hu.mul hu h0) (by positivity) (by nlinarith) n 0) h0).two
  · intro h3
    have hb : Nat.ble 1 (Nat.add a (Nat.pow 2 p)) = true :=
      Nat.ble_eq_true_of_le (le_trans (Nat.one_le_two_pow) (Nat.le_add_left _ _))
    have hu := (hi.sub (lo_one p)).div (lo.add (lo_one p)) hb
    have hh : (y - 1) / (y + 1) ≤ 1 / 2 := by rw [div_le_iff₀ hp]; linarith
    exact (hu.mul (hHi_spec (hu.mul hu h0) (by positivity) (by nlinarith) n 0) (h_nonneg _ (by positivity))).two

/-! ### Covering a box -/

/-- Boxes are cut until the check holds: `cut` gives the halves of a box, at most `n` cuts deep. -/
def cover {β : Type} (check : β → Bool) (cut : β → Bool → β) : ℕ → β → Bool :=
  Nat.rec check (fun _ ih b => cond (check b) true (cond (ih (cut b false)) (ih (cut b true)) false))

/-- What holds on every box that passes the check holds on a box that is covered. -/
theorem cover_spec {α β : Type} {check : β → Bool} {cut : β → Bool → β} {inBox : β → α → Prop} {G : α → Prop}
    (hcut : ∀ b x, inBox b x → inBox (cut b false) x ∨ inBox (cut b true) x)
    (hcheck : ∀ b, check b = true → ∀ x, inBox b x → G x) (n : ℕ) :
    ∀ b, cover check cut n b = true → ∀ x, inBox b x → G x := by
  induction n with
  | zero => exact hcheck
  | succ n ih =>
    intro b hb x hx
    change cond (check b) true (cond (cover check cut n (cut b false)) (cover check cut n (cut b true)) false)
      = true at hb
    cases hc : check b with
    | true => exact hcheck b hc x hx
    | false =>
      rw [hc] at hb
      cases h1 : cover check cut n (cut b false) with
      | false => rw [h1] at hb; exact absurd hb (by simp)
      | true =>
        rw [h1] at hb
        rcases hcut b x hx with h | h
        · exact ih _ h1 x h
        · exact ih _ hb x h

/-- All numbers below `n` pass. -/
def allBelow (n : ℕ) (f : ℕ → Bool) : Bool := Nat.rec true (fun k ih => cond (f k) ih false) n

theorem allBelow_spec {n : ℕ} {f : ℕ → Bool} (hf : allBelow n f = true) : ∀ k < n, f k = true := by
  induction n with
  | zero => intro k hk; omega
  | succ n ih =>
    change cond (f n) (allBelow n f) false = true at hf
    cases hn : f n with
    | false => rw [hn] at hf; exact absurd hf (by simp)
    | true =>
      rw [hn] at hf
      intro k hk
      rcases Nat.lt_succ_iff_lt_or_eq.mp hk with h | rfl
      · exact ih hf k h
      · exact hn

end Surpyval.GeneralIntervals
