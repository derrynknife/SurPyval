import Mathlib

/-!
# The variance of a count known to be in a range

**Lemma 3** of `docs/proofs/counts.rst`. `f` is a mass function on consecutive whole numbers whose ratios `f (y + 1) / f y` do not rise (`FallingRatio`), with a finite variance. `varOn f A` is the variance of the count given that it is in `A`.

* `var_le`: for `A` a set of consecutive numbers of positive chance, from `a` to `b` or from `a` on, the variance given `A` is at most the variance.
* `var_lt`: where the ratio falls strictly and `A` leaves out a number with a mass above 0, it is less.
-/

open Finset Filter Topology

namespace Surpyval.CountsVariances

/-- Masses on consecutive whole numbers, whose ratios do not rise. -/
structure FallingRatio (f : ℕ → ℝ) : Prop where
  nonneg : ∀ y, 0 ≤ f y
  consecutive : ∀ x y z, x ≤ y → y ≤ z → 0 < f x → 0 < f z → 0 < f y
  falls : ∀ y, f y * f (y + 2) ≤ f (y + 1) ^ 2

/-- The ratio falls strictly wherever there is one. -/
def Strictly (f : ℕ → ℝ) : Prop := ∀ y, 0 < f (y + 1) → f y * f (y + 2) < f (y + 1) ^ 2

/-! ## Two pairs of numbers with the same sum -/

variable {f g : ℕ → ℝ}

/-- The ratio of two neighbours further on is no larger. -/
lemma ratio_far (h : FallingRatio f) (x : ℕ) : ∀ k, f x * f (x + k + 1) ≤ f (x + 1) * f (x + k) := by
  intro k
  induction k with
  | zero => simp [mul_comm]
  | succ k ih =>
    have h1 := h.falls (x + k)
    have n := h.nonneg
    rcases (n (x + k + 2)).lt_or_eq with h2 | h2
    swap
    · rw [show x + (k + 1) + 1 = x + k + 2 by ring, ← h2, mul_zero]; exact mul_nonneg (n _) (n _)
    rcases (n x).lt_or_eq with h3 | h3
    swap
    · rw [← h3, zero_mul]; exact mul_nonneg (n _) (n _)
    have p1 : 0 < f (x + k) := h.consecutive x (x + k) (x + k + 2) (by omega) (by omega) h3 h2
    have p2 : 0 < f (x + k + 1) := h.consecutive x (x + k + 1) (x + k + 2) (by omega) (by omega) h3 h2
    rw [show x + (k + 1) + 1 = x + k + 2 by ring, show x + (k + 1) = x + k + 1 by ring]
    have h4 : f x * f (x + k + 2) * (f (x + k) * f (x + k + 1)) ≤ f (x + 1) * f (x + k + 1) * (f (x + k) * f (x + k + 1)) := by
      calc f x * f (x + k + 2) * (f (x + k) * f (x + k + 1)) = (f x * f (x + k + 1)) * (f (x + k) * f (x + k + 2)) := by ring
        _ ≤ (f (x + 1) * f (x + k)) * f (x + k + 1) ^ 2 := mul_le_mul ih h1 (mul_nonneg (n _) (n _)) (mul_nonneg (n _) (n _))
        _ = _ := by ring
    exact le_of_mul_le_mul_right h4 (mul_pos p1 p2)

/-- Of two pairs with the same sum the inner one has the larger product. -/
lemma inner_pair (h : FallingRatio f) (x j k : ℕ) : f x * f (x + j + k) ≤ f (x + j) * f (x + k) := by
  induction j generalizing x with
  | zero => simp
  | succ j ih =>
    have n := h.nonneg
    have h1 := ratio_far h x (j + k)
    have h2 := ih (x + 1)
    rcases (n (x + (j + 1) + k)).lt_or_eq with h3 | h3
    swap
    · rw [← h3, mul_zero]; exact mul_nonneg (n _) (n _)
    rcases (n x).lt_or_eq with h4 | h4
    swap
    · rw [← h4, zero_mul]; exact mul_nonneg (n _) (n _)
    have p1 : 0 < f (x + 1) := h.consecutive x _ (x + (j + 1) + k) (by omega) (by omega) h4 h3
    have h5 := ratio_far h x k
    -- `f x / f (x + 1) ≤ f (x + k) / f (x + k + 1)`
    rw [show x + 1 + j + k = x + (j + 1) + k by ring, show x + 1 + j = x + (j + 1) by ring, show x + 1 + k = x + k + 1 by ring] at h2
    have h6 : f x * f (x + (j + 1) + k) * f (x + 1) ≤ f (x + (j + 1)) * f (x + k) * f (x + 1) := by
      calc f x * f (x + (j + 1) + k) * f (x + 1) = f x * (f (x + 1) * f (x + (j + 1) + k)) := by ring
        _ ≤ f x * (f (x + (j + 1)) * f (x + k + 1)) := mul_le_mul_of_nonneg_left h2 (n _)
        _ = f (x + (j + 1)) * (f x * f (x + k + 1)) := by ring
        _ ≤ f (x + (j + 1)) * (f (x + 1) * f (x + k)) := mul_le_mul_of_nonneg_left h5 (n _)
        _ = _ := by ring
    exact le_of_mul_le_mul_right h6 p1

/-! ## One number taken away at an end -/

/-- What is used of the masses `g`, counted from the end: the inner of two pairs has the larger product. -/
def Inner (g : ℕ → ℝ) : Prop := (∀ i, 0 ≤ g i) ∧ ∀ i j k, g i * g (i + j + k) ≤ g (i + j) * g (i + k)

section Core

variable {N : ℕ}

/-- The mass beyond `j`. -/
def tail (g : ℕ → ℝ) (N j : ℕ) : ℝ := ∑ i ∈ Icc (j + 1) N, g i

lemma tail_shift (h0 : ∀ i, N < i → g i = 0) (j k : ℕ) : tail g N (j + k) = ∑ i ∈ Icc (j + 1) N, g (i + k) := by
  unfold tail
  have e : ∑ i ∈ Icc (j + 1) N, g (i + k) = ∑ i ∈ Icc (j + 1 + k) (N + k), g i := by
    rw [← Finset.sum_image (s := Icc (j + 1) N) (g := fun i => i + k) (f := g) (fun a _ b _ h => by simpa using h)]
    congr 1
    ext i; simp only [mem_image, mem_Icc]
    constructor
    · rintro ⟨a, ha, rfl⟩; omega
    · intro hi; exact ⟨i - k, by omega, by omega⟩
  rw [e, show j + 1 + k = j + k + 1 by ring]
  refine sum_subset (fun i hi => by simp only [mem_Icc] at hi ⊢; omega) fun i hi hn => h0 i ?_
  simp only [mem_Icc] at hi hn; omega

/-- The mass beyond `j + k`, given that beyond 0, is at most the product of those beyond `j` and `k`. -/
lemma tail_mul (hg : Inner g) (h0 : ∀ i, N < i → g i = 0) (j k : ℕ) (hj : j ≤ N) : tail g N 0 * tail g N (j + k) ≤ tail g N j * tail g N k := by
  have e1 : tail g N k = ∑ l ∈ Icc 1 N, g (l + k) := by simpa using tail_shift h0 0 k
  rw [tail_shift h0 j k, e1, ← sub_nonneg]
  have split : ∀ F : ℕ → ℝ, ∑ l ∈ Icc 1 N, F l = ∑ l ∈ Icc 1 j, F l + ∑ l ∈ Icc (j + 1) N, F l := by
    intro F
    rw [← sum_union (disjoint_left.2 fun x hx hx' => by simp only [mem_Icc] at hx hx'; omega)]
    congr 1; ext i; simp only [mem_union, mem_Icc]; omega
  have e2 : tail g N j * ∑ l ∈ Icc 1 N, g (l + k) - tail g N 0 * ∑ i ∈ Icc (j + 1) N, g (i + k)
      = ∑ i ∈ Icc (j + 1) N, ∑ l ∈ Icc 1 j, (g i * g (l + k) - g l * g (i + k)) := by
    have z : ∑ i ∈ Icc (j + 1) N, ∑ l ∈ Icc (j + 1) N, (g i * g (l + k) - g l * g (i + k)) = 0 := by
      simp only [sum_sub_distrib]
      rw [sub_eq_zero, sum_comm]
    unfold tail
    rw [show (0 + 1 : ℕ) = 1 from rfl, split g, split fun l => g (l + k)]
    simp only [sum_sub_distrib] at z ⊢
    simp only [← mul_sum, ← sum_mul] at z ⊢
    linarith
  rw [e2]
  refine sum_nonneg fun i hi => sum_nonneg fun l hl => sub_nonneg.2 ?_
  simp only [mem_Icc] at hi hl
  have := hg.2 l (i - l) k
  rwa [show l + (i - l) + k = i + k by omega, show l + (i - l) = i by omega] at this

/-- The sums of the masses, and with the distance and its square as weights. -/
def mass (g : ℕ → ℝ) (N : ℕ) : ℝ := ∑ i ∈ Icc 1 N, g i
/-- See `mass`. -/
def first (g : ℕ → ℝ) (N : ℕ) : ℝ := ∑ i ∈ Icc 1 N, (i : ℝ) * g i
/-- See `mass`. -/
def second (g : ℕ → ℝ) (N : ℕ) : ℝ := ∑ i ∈ Icc 1 N, (i : ℝ) ^ 2 * g i

lemma sum_tails : ∑ j ∈ range N, tail g N j = first g N := by
  unfold tail first
  rw [sum_comm' (t' := Icc 1 N) (s' := fun i => range i) (by intro x y; simp only [mem_range, mem_Icc]; omega)]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_const, card_range, nsmul_eq_mul]

lemma sum_down (i : ℕ) : ∑ j ∈ range i, ((i : ℝ) - j) = (i:ℝ) * (i + 1) / 2 := by
  induction i with
  | zero => simp
  | succ i ih =>
    have e : ∑ j ∈ range i, (((i + 1 : ℕ) : ℝ) - j) = ∑ j ∈ range i, ((i : ℝ) - j) + i := by
      have : ∀ j ∈ range i, (((i + 1 : ℕ) : ℝ) - j) = ((i : ℝ) - j) + 1 := fun j _ => by push_cast; ring
      rw [sum_congr rfl this, sum_add_distrib]; simp
    rw [sum_range_succ, e, ih]; push_cast; ring

lemma sum_double_tails : ∑ j ∈ range N, ∑ k ∈ range N, tail g N (j + k) = (second g N + first g N) / 2 := by
  have inner : ∀ j ∈ range N, ∑ k ∈ range N, tail g N (j + k) = ∑ i ∈ Icc (j + 1) N, ((i:ℝ) - j) * g i := by
    intro j hj
    unfold tail
    have trim : ∑ k ∈ range N, ∑ i ∈ Icc (j + k + 1) N, g i = ∑ i ∈ Icc (j + 1) N, ∑ k ∈ range (i - j), g i := by
      refine sum_comm' ?_
      intro x y; simp only [mem_range, mem_Icc]; omega
    rw [trim]
    refine sum_congr rfl fun i hi => ?_
    simp only [mem_Icc] at hi
    rw [sum_const, card_range, nsmul_eq_mul, Nat.cast_sub (by omega)]
  rw [sum_congr rfl inner, sum_comm' (t' := Icc 1 N) (s' := fun i => range i) (by intro x y; simp only [mem_range, mem_Icc]; omega)]
  unfold second first
  rw [← sum_add_distrib, sum_div]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_mul, sum_down]; ring

/-- The mean of `W (W + 1) / 2` is at most the square of the mean. -/
lemma second_le (hg : Inner g) (h0 : ∀ i, N < i → g i = 0) : mass g N * (second g N + first g N) ≤ 2 * first g N ^ 2 := by
  have h1 : mass g N * ∑ j ∈ range N, ∑ k ∈ range N, tail g N (j + k) ≤ first g N ^ 2 := by
    rw [sq, ← sum_tails, mul_sum, sum_mul]
    refine sum_le_sum fun j hj => ?_
    rw [mul_sum, mul_sum]
    exact sum_le_sum fun k _ => tail_mul hg h0 j k (mem_range.1 hj).le
  rw [sum_double_tails] at h1
  linarith

/-- The chance of the number taken away times the mean distance is at most 1, and less by the fall of the first ratio. -/
lemma first_le (hg : Inner g) (h0 : ∀ i, N < i → g i = 0) (hN : 1 ≤ N) : g 0 * first g N + (g 1 ^ 2 - g 0 * g 2) ≤ mass g N * (mass g N + g 0) := by
  have e1 : g 0 * first g N = ∑ j ∈ range N, ∑ i ∈ Icc 1 N, g 0 * g (i + j) := by
    rw [← sum_tails, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    have := tail_shift h0 0 j
    simp only [zero_add] at this
    rw [this, mul_sum]
  have e2 : mass g N * (mass g N + g 0) = ∑ j ∈ range (N + 1), ∑ i ∈ Icc 1 N, g j * g i := by
    have : ∑ j ∈ range (N + 1), g j = mass g N + g 0 := by
      unfold mass
      rw [Finset.sum_range_succ', ← Finset.sum_image (s := range N) (g := fun i => i + 1) (f := g) (fun a _ b _ h => by simpa using h)]
      congr 2; ext i; simp only [mem_image, mem_range, mem_Icc]
      constructor
      · rintro ⟨a, ha, rfl⟩; omega
      · intro hi; exact ⟨i - 1, by omega, by omega⟩
    rw [← this]; simp only [← mul_sum, ← sum_mul]; unfold mass; ring
  rw [e1, e2]
  have term : ∀ j i, 0 ≤ g j * g i - g 0 * g (i + j) := by
    intro j i
    have := hg.2 0 j i
    simp only [zero_add] at this
    rw [show i + j = j + i by ring]; linarith
  -- every other pair is right as well
  have rest : ∑ j ∈ range N, ∑ i ∈ Icc 1 N, g j * g i ≤ ∑ j ∈ range (N + 1), ∑ i ∈ Icc 1 N, g j * g i := by
    rw [sum_range_succ]
    have : 0 ≤ ∑ i ∈ Icc 1 N, g N * g i := sum_nonneg fun i _ => mul_nonneg (hg.1 _) (hg.1 _)
    linarith
  rcases Nat.lt_or_ge 1 N with hN1 | hN1
  · have : g 1 * g 1 - g 0 * g (1 + 1) ≤ ∑ j ∈ range N, ∑ i ∈ Icc 1 N, (g j * g i - g 0 * g (i + j)) := by
      refine le_trans ?_ (single_le_sum (f := fun j => ∑ i ∈ Icc 1 N, (g j * g i - g 0 * g (i + j))) (fun j _ => sum_nonneg fun i _ => term j i) (mem_range.2 hN1))
      exact single_le_sum (f := fun i => g 1 * g i - g 0 * g (i + 1)) (fun i _ => term 1 i) (mem_Icc.2 ⟨le_rfl, hN⟩)
    simp only [sum_sub_distrib] at this
    have e3 : g (1 + 1) = g 2 := rfl
    rw [e3] at this
    nlinarith
  · obtain rfl : N = 1 := le_antisymm hN1 hN
    have z : g 2 = 0 := h0 2 (by norm_num)
    simp [sum_range_succ, z]; nlinarith [hg.1 0, hg.1 1]

/-- The variance of the distance, the number at the end left out. -/
noncomputable def varOut (g : ℕ → ℝ) (N : ℕ) : ℝ := second g N / mass g N - (first g N / mass g N) ^ 2

/-- The variance with that number in. (Its distance is 0.) -/
noncomputable def varIn (g : ℕ → ℝ) (N : ℕ) : ℝ := second g N / (mass g N + g 0) - (first g N / (mass g N + g 0)) ^ 2

/-- One number at an end taken away makes the variance no larger, and smaller by at least the last term. -/
lemma var_step (hg : Inner g) (h0 : ∀ i, N < i → g i = 0) (hN : 1 ≤ N) (hF : 0 < mass g N) :
    varOut g N + g 0 * (g 1 ^ 2 - g 0 * g 2) / (mass g N + g 0) ^ 3 ≤ varIn g N := by
  have h1 := second_le hg h0
  have h2 := first_le hg h0 hN
  have m0 := hg.1 0
  have h3 : mass g N ≤ first g N := by
    unfold mass first
    refine sum_le_sum fun i hi => ?_
    have : (1:ℝ) ≤ i := by exact_mod_cast (mem_Icc.1 hi).1
    exact le_mul_of_one_le_left (hg.1 i) this
  set F := mass g N
  set D := first g N
  set T := second g N
  set m := g 0
  have hκ : 0 ≤ g 1 ^ 2 - m * g 2 := by have := hg.2 0 1 1; simp only [zero_add] at this; nlinarith
  set κ := g 1 ^ 2 - m * g 2
  have hFm : 0 < F + m := by linarith
  -- the difference in full
  have e : varIn g N - varOut g N = m * ((F + m) * (2 * D ^ 2 - F * (T + D)) + D * (F * (F + m) - m * D)) / (F ^ 2 * (F + m) ^ 2) := by
    change T / (F + m) - (D / (F + m)) ^ 2 - (T / F - (D / F) ^ 2) = _
    field_simp; ring
  have h4 : m * κ / (F + m) ^ 3 ≤ m * ((F + m) * (2 * D ^ 2 - F * (T + D)) + D * (F * (F + m) - m * D)) / (F ^ 2 * (F + m) ^ 2) := by
    have h5 : D * κ ≤ (F + m) * (2 * D ^ 2 - F * (T + D)) + D * (F * (F + m) - m * D) := by
      have a1 : 0 ≤ (F + m) * (2 * D ^ 2 - F * (T + D)) := mul_nonneg hFm.le (by linarith)
      have a2 : D * κ ≤ D * (F * (F + m) - m * D) := mul_le_mul_of_nonneg_left (by linarith) (by linarith)
      linarith
    have h6 : m * (F * κ) / (F ^ 2 * (F + m) ^ 2) ≤ m * ((F + m) * (2 * D ^ 2 - F * (T + D)) + D * (F * (F + m) - m * D)) / (F ^ 2 * (F + m) ^ 2) := by
      refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (le_trans ?_ h5) m0) (by positivity)
      exact mul_le_mul_of_nonneg_right h3 hκ
    refine le_trans ?_ h6
    have h7 : m * (F * κ) / (F ^ 2 * (F + m) ^ 2) = m * κ / (F * (F + m) ^ 2) := by field_simp
    rw [h7]
    refine div_le_div_of_nonneg_left (mul_nonneg m0 hκ) (by positivity) ?_
    calc F * (F + m) ^ 2 ≤ (F + m) * (F + m) ^ 2 := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
      _ = (F + m) ^ 3 := by ring
  linarith

end Core

/-! ## The variance given a finite range -/

/-- The moments of the count in a finite range. -/
def mom (f : ℕ → ℝ) (k a b : ℕ) : ℝ := ∑ y ∈ Icc a b, (y : ℝ) ^ k * f y

/-- The variance given that the count is from `a` to `b`. -/
noncomputable def varIcc (f : ℕ → ℝ) (a b : ℕ) : ℝ := mom f 2 a b / mom f 0 a b - (mom f 1 a b / mom f 0 a b) ^ 2

lemma mom_zero (f : ℕ → ℝ) (a b : ℕ) : mom f 0 a b = ∑ y ∈ Icc a b, f y := by simp [mom]

/-- The least that a number taken away takes from the variance. -/
noncomputable def drop (f : ℕ → ℝ) (p q r a b : ℕ) : ℝ := f p * (f q ^ 2 - f p * f r) / mom f 0 a b ^ 3

lemma shift_sums {F T0 T1 T2 p : ℝ} (hF : F ≠ 0) (e0 : F = T0) (s : ℝ) (hs : s ^ 2 = 1) :
    (p ^ 2 * T0 + 2 * p * s * T1 + T2) / F - ((p * T0 + s * T1) / F) ^ 2 = T2 / F - (T1 / F) ^ 2 := by
  subst e0
  field_simp
  have : (p * F + s * T1) ^ 2 = p ^ 2 * F ^ 2 + 2 * p * s * F * T1 + s ^ 2 * T1 ^ 2 := by ring
  rw [this, hs]; ring

/-- The number below the range taken in. -/
lemma var_low (h : FallingRatio f) {a b : ℕ} (hab : a + 1 ≤ b) (hF : 0 < mom f 0 (a + 1) b) : varIcc f (a + 1) b + drop f a (a + 1) (a + 2) a b * (if a + 2 ≤ b then 1 else 0) ≤ varIcc f a b := by
  set N := b - a with hN
  set g : ℕ → ℝ := fun w => if w ≤ N then f (a + w) else 0 with hg
  have g0 : ∀ i, N < i → g i = 0 := fun i hi => by simp [hg, not_le.2 hi]
  have gin : Inner g := by
    refine ⟨fun i => by simp only [hg]; split_ifs; exacts [h.nonneg _, le_rfl], fun i j k => ?_⟩
    by_cases h1 : i + j + k ≤ N
    · simp only [hg, show i ≤ N by omega, h1, show i + j ≤ N by omega, show i + k ≤ N by omega, ite_true]
      have := inner_pair h (a + i) j k
      convert this using 2 <;> congr 1 <;> ring
    · rw [g0 (i + j + k) (by omega), mul_zero]
      refine mul_nonneg ?_ ?_ <;> (simp only [hg]; split_ifs; exacts [h.nonneg _, le_rfl])
  -- sums over `y = a + w`
  have re : ∀ F : ℕ → ℝ, ∑ y ∈ Icc (a + 1) b, F y = ∑ w ∈ Icc 1 N, F (a + w) := by
    intro F
    rw [← Finset.sum_image (s := Icc 1 N) (g := fun i => a + i) (f := F) (fun x _ y _ h => by simpa using h)]
    congr 1; ext i; simp only [mem_image, mem_Icc]
    constructor
    · intro hi; exact ⟨i - a, by omega, by omega⟩
    · rintro ⟨x, hx, rfl⟩; omega
  have gv : ∀ w ∈ Icc 1 N, f (a + w) = g w := fun w hw => by simp [hg, (mem_Icc.1 hw).2]
  have s0 : mom f 0 (a + 1) b = mass g N := by rw [mom_zero, re]; exact sum_congr rfl gv
  have s1 : mom f 1 (a + 1) b = a * mass g N + 1 * first g N := by
    unfold mom mass first; rw [re, mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun w hw => ?_
    rw [gv w hw]; push_cast; ring
  have s2 : mom f 2 (a + 1) b = (a:ℝ) ^ 2 * mass g N + 2 * a * 1 * first g N + second g N := by
    unfold mom mass first second; rw [re, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun w hw => ?_
    rw [gv w hw]; push_cast; ring
  have more : ∀ k, mom f k a b = mom f k (a + 1) b + (a:ℝ) ^ k * f a := by
    intro k; unfold mom
    have : Icc a b = insert a (Icc (a + 1) b) := by ext i; simp only [mem_insert, mem_Icc]; omega
    rw [this, sum_insert (by simp), add_comm]
  have ga : g 0 = f a := by simp [hg]
  have hm := gin.1 0
  rw [s0] at hF
  have t0 : mom f 0 a b = mass g N + g 0 := by rw [more, s0, ga]; simp
  have step := var_step gin g0 (by omega) hF
  have v1 : varIcc f (a + 1) b = varOut g N := by
    unfold varIcc varOut; rw [s0, s1, s2]; exact shift_sums hF.ne' rfl 1 (by norm_num)
  have v2 : varIcc f a b = varIn g N := by
    have hF' : mass g N + g 0 ≠ 0 := by linarith
    have t1 : mom f 1 a b = a * (mass g N + g 0) + 1 * first g N := by rw [more, s1, ga]; ring
    have t2 : mom f 2 a b = (a:ℝ) ^ 2 * (mass g N + g 0) + 2 * a * 1 * first g N + second g N := by rw [more, s2, ga]; ring
    unfold varIcc varIn; rw [t0, t1, t2]; exact shift_sums hF' rfl 1 (by norm_num)
  rw [v1, v2]
  by_cases h2 : a + 2 ≤ b
  · simp only [h2, ite_true, mul_one]
    unfold drop
    have g1 : g 1 = f (a + 1) := by simp only [hg, show 1 ≤ N by omega, ite_true]
    have g2 : g 2 = f (a + 2) := by simp only [hg, show 2 ≤ N by omega, ite_true]
    rw [t0, ← ga, ← g1, ← g2]; exact step
  · simp only [h2, ite_false, mul_zero, add_zero]
    refine le_trans (le_add_of_nonneg_right (div_nonneg (mul_nonneg hm ?_) (by positivity))) step
    have := gin.2 0 1 1; simp only [zero_add] at this; nlinarith

/-- The number above the range taken in. -/
lemma var_high (h : FallingRatio f) {a b : ℕ} (hab : a ≤ b) (hF : 0 < mom f 0 a b) :
    varIcc f a b + (if a + 1 ≤ b then f (b + 1) * (f b ^ 2 - f (b + 1) * f (b - 1)) / mom f 0 a (b + 1) ^ 3 else f (b + 1) * f b ^ 2 / mom f 0 a (b + 1) ^ 3) ≤ varIcc f a (b + 1) := by
  set N := b + 1 - a with hN
  set g : ℕ → ℝ := fun w => if w ≤ N then f (b + 1 - w) else 0 with hg
  have g0 : ∀ i, N < i → g i = 0 := fun i hi => by simp [hg, not_le.2 hi]
  have gin : Inner g := by
    refine ⟨fun i => by simp only [hg]; split_ifs; exacts [h.nonneg _, le_rfl], fun i j k => ?_⟩
    by_cases h1 : i + j + k ≤ N
    · simp only [hg, show i ≤ N by omega, h1, show i + j ≤ N by omega, show i + k ≤ N by omega, ite_true]
      have := inner_pair h (b + 1 - (i + j + k)) k j
      rw [show b + 1 - (i + j + k) + k + j = b + 1 - i by omega, show b + 1 - (i + j + k) + k = b + 1 - (i + j) by omega, show b + 1 - (i + j + k) + j = b + 1 - (i + k) by omega] at this
      linarith
    · rw [g0 (i + j + k) (by omega), mul_zero]
      refine mul_nonneg ?_ ?_ <;> (simp only [hg]; split_ifs; exacts [h.nonneg _, le_rfl])
  have re : ∀ F : ℕ → ℝ, ∑ y ∈ Icc a b, F y = ∑ w ∈ Icc 1 N, F (b + 1 - w) := by
    intro F
    rw [← Finset.sum_image (s := Icc 1 N) (g := fun i => b + 1 - i) (f := F) (fun x hx y hy h => by simp only [coe_Icc, Set.mem_Icc] at hx hy; simp only at h; omega)]
    congr 1; ext i; simp only [mem_image, mem_Icc]
    constructor
    · intro hi; exact ⟨b + 1 - i, by omega, by omega⟩
    · rintro ⟨x, hx, rfl⟩; omega
  have gv : ∀ w ∈ Icc 1 N, f (b + 1 - w) = g w := fun w hw => by simp [hg, (mem_Icc.1 hw).2]
  have cast : ∀ w ∈ Icc 1 N, ((b + 1 - w : ℕ) : ℝ) = (b + 1 : ℝ) - w := fun w hw => by
    rw [Nat.cast_sub (by have := (mem_Icc.1 hw).2; omega)]; push_cast; ring
  have s0 : mom f 0 a b = mass g N := by rw [mom_zero, re]; exact sum_congr rfl gv
  have s1 : mom f 1 a b = (b + 1 : ℝ) * mass g N + (-1) * first g N := by
    unfold mom mass first; rw [re, mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun w hw => ?_
    rw [gv w hw, cast w hw]; ring
  have s2 : mom f 2 a b = (b + 1 : ℝ) ^ 2 * mass g N + 2 * (b + 1) * (-1) * first g N + second g N := by
    unfold mom mass first second; rw [re, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun w hw => ?_
    rw [gv w hw, cast w hw]; ring
  have more : ∀ k, mom f k a (b + 1) = mom f k a b + ((b:ℝ) + 1) ^ k * f (b + 1) := by
    intro k; unfold mom
    have : Icc a (b + 1) = insert (b + 1) (Icc a b) := by ext i; simp only [mem_insert, mem_Icc]; omega
    rw [this, sum_insert (by simp), add_comm]; push_cast; ring
  have ga : g 0 = f (b + 1) := by simp [hg]
  rw [s0] at hF
  have hm := gin.1 0
  have t0 : mom f 0 a (b + 1) = mass g N + g 0 := by rw [more, s0, ga]; simp
  have step := var_step gin g0 (by omega) hF
  have v1 : varIcc f a b = varOut g N := by
    unfold varIcc varOut; rw [s0, s1, s2]; exact shift_sums hF.ne' rfl (-1) (by norm_num)
  have v2 : varIcc f a (b + 1) = varIn g N := by
    have hF' : mass g N + g 0 ≠ 0 := by linarith
    have t1 : mom f 1 a (b + 1) = (b + 1 : ℝ) * (mass g N + g 0) + (-1) * first g N := by rw [more, s1, ga]; ring
    have t2 : mom f 2 a (b + 1) = (b + 1 : ℝ) ^ 2 * (mass g N + g 0) + 2 * (b + 1) * (-1) * first g N + second g N := by rw [more, s2, ga]; ring
    unfold varIcc varIn; rw [t0, t1, t2]; exact shift_sums hF' rfl (-1) (by norm_num)
  have g1 : g 1 = f b := by simp only [hg, show 1 ≤ N by omega, ite_true]; congr 1
  rw [v1, v2]
  refine le_trans (le_of_eq ?_) step
  congr 1
  split_ifs with h2
  · have g2 : g 2 = f (b - 1) := by simp only [hg, show 2 ≤ N by omega, ite_true]; congr 1
    rw [t0, ga, g1, g2]
  · have g2 : g 2 = 0 := g0 2 (by omega)
    rw [t0, ga, g1, g2, mul_zero, sub_zero]

/-! ## Any range -/

lemma mom_nonneg (h : FallingRatio f) (k a b : ℕ) : 0 ≤ mom f k a b := sum_nonneg fun _ _ => mul_nonneg (by positivity) (h.nonneg _)

lemma mom_mono (h : FallingRatio f) (k : ℕ) {a a' b b' : ℕ} (ha : a' ≤ a) (hb : b ≤ b') : mom f k a b ≤ mom f k a' b' :=
  sum_le_sum_of_subset_of_nonneg (Icc_subset_Icc ha hb) fun _ _ _ => mul_nonneg (by positivity) (h.nonneg _)

lemma drop_nonneg (h : FallingRatio f) (a b : ℕ) : 0 ≤ drop f a (a + 1) (a + 2) a b :=
  div_nonneg (mul_nonneg (h.nonneg _) (sub_nonneg.2 (h.falls a))) (pow_nonneg (mom_nonneg h 0 a b) 3)

lemma var_lower (h : FallingRatio f) {a b : ℕ} (hF : 0 < mom f 0 a b) (hab : a ≤ b) : ∀ d ≤ a, varIcc f a b ≤ varIcc f (a - d) b := by
  intro d
  induction d with
  | zero => intro _; exact le_rfl
  | succ d ih =>
    intro hd
    refine (ih (by omega)).trans ?_
    have e : a - d = (a - (d + 1)) + 1 := by omega
    rw [e]
    have := var_low h (a := a - (d + 1)) (b := b) (by omega) (hF.trans_le (mom_mono h 0 (by omega) le_rfl))
    refine le_trans (le_add_of_nonneg_right (mul_nonneg (drop_nonneg h _ _) ?_)) this
    split_ifs <;> norm_num

lemma var_upper (h : FallingRatio f) {a b : ℕ} (hF : 0 < mom f 0 a b) (hab : a ≤ b) : ∀ d, varIcc f a b ≤ varIcc f a (b + d) := by
  intro d
  induction d with
  | zero => exact le_rfl
  | succ d ih =>
    refine ih.trans (le_trans (le_add_of_nonneg_right ?_) (var_high h (a := a) (b := b + d) (by omega) (hF.trans_le (mom_mono h 0 le_rfl (by omega)))))
    have hd : 0 ≤ mom f 0 a (b + d + 1) ^ 3 := pow_nonneg (mom_nonneg h _ _ _) 3
    split_ifs with h2
    · refine div_nonneg (mul_nonneg (h.nonneg _) (sub_nonneg.2 ?_)) hd
      have := h.falls (b + d - 1)
      rw [show b + d - 1 + 2 = b + d + 1 by omega, show b + d - 1 + 1 = b + d by omega] at this
      linarith
    · exact div_nonneg (mul_nonneg (h.nonneg _) (sq_nonneg _)) hd

/-- A finite range in a wider one. -/
lemma var_wider (h : FallingRatio f) {a b B : ℕ} (hF : 0 < mom f 0 a b) (hab : a ≤ b) (hB : b ≤ B) : varIcc f a b ≤ varIcc f 0 B := by
  have h1 := var_upper h hF hab (B - b)
  rw [show b + (B - b) = B by omega] at h1
  have h2 := var_lower h (hF.trans_le (mom_mono h 0 le_rfl hB)) (hab.trans hB) a le_rfl
  rw [Nat.sub_self] at h2
  exact h1.trans h2

/-- The moments of the count in `A`. -/
noncomputable def momOn (f : ℕ → ℝ) (A : Set ℕ) (k : ℕ) : ℝ := ∑' y, A.indicator (fun y => (y : ℝ) ^ k * f y) y

/-- The variance of the count, given that it is in `A`. -/
noncomputable def varOn (f : ℕ → ℝ) (A : Set ℕ) : ℝ := momOn f A 2 / momOn f A 0 - (momOn f A 1 / momOn f A 0) ^ 2

/-- Consecutive numbers: from `a` to `b`, or from `a` on. -/
def Range (A : Set ℕ) : Prop := (∃ a b, A = Set.Icc a b) ∨ ∃ a, A = Set.Ici a

lemma momOn_Icc (f : ℕ → ℝ) (a b k : ℕ) : momOn f (Set.Icc a b) k = mom f k a b := by
  unfold momOn mom
  rw [tsum_eq_sum (s := Icc a b) fun y hy => Set.indicator_of_notMem (by simpa using hy) _]
  exact sum_congr rfl fun y hy => Set.indicator_of_mem (by simpa using hy) _

lemma moments_summable (h : FallingRatio f) (h2 : Summable fun y : ℕ => (y : ℝ) ^ 2 * f y) (k : ℕ) (hk : k ≤ 2) : Summable fun y : ℕ => (y : ℝ) ^ k * f y := by
  refine (summable_nat_add_iff 1).1 (((summable_nat_add_iff 1).2 h2).of_nonneg_of_le (fun y => mul_nonneg (by positivity) (h.nonneg _)) fun y => ?_)
  refine mul_le_mul_of_nonneg_right (pow_le_pow_right₀ ?_ hk) (h.nonneg _)
  push_cast; linarith [(Nat.cast_nonneg y : (0:ℝ) ≤ y)]

lemma mom_tendsto (h : FallingRatio f) (h2 : Summable fun y : ℕ => (y : ℝ) ^ 2 * f y) (a k : ℕ) (hk : k ≤ 2) : Tendsto (fun B => mom f k a B) atTop (𝓝 (momOn f (Set.Ici a) k)) := by
  have hs := ((moments_summable h h2 k hk).indicator (Set.Ici a)).hasSum.tendsto_sum_nat
  refine ((tendsto_add_atTop_iff_nat 1).2 hs).congr fun B => ?_
  unfold mom
  rw [← sum_subset (s₁ := Icc a B) (s₂ := range (B + 1)) (fun i hi => by simp only [mem_Icc, mem_range] at hi ⊢; omega) fun i hi hn => Set.indicator_of_notMem (by
    simp only [mem_Icc, mem_range, Set.mem_Ici] at hi hn ⊢; omega) _]
  exact sum_congr rfl fun y hy => Set.indicator_of_mem (by simpa using (mem_Icc.1 hy).1) _

lemma var_tendsto (h : FallingRatio f) (h2 : Summable fun y : ℕ => (y : ℝ) ^ 2 * f y) (a : ℕ) (hF : momOn f (Set.Ici a) 0 ≠ 0) :
    Tendsto (fun B => varIcc f a B) atTop (𝓝 (varOn f (Set.Ici a))) :=
  ((mom_tendsto h h2 a 2 le_rfl).div (mom_tendsto h h2 a 0 (by norm_num)) hF).sub (((mom_tendsto h h2 a 1 (by norm_num)).div (mom_tendsto h h2 a 0 (by norm_num)) hF).pow 2)

lemma univ_eq : (Set.univ : Set ℕ) = Set.Ici 0 := by ext; simp

lemma momOn_mono (h : FallingRatio f) (h2 : Summable fun y : ℕ => (y : ℝ) ^ 2 * f y) {A A' : Set ℕ} (hA : A ⊆ A') : momOn f A 0 ≤ momOn f A' 0 := by
  have hs := moments_summable h h2 0 (by norm_num)
  refine (hs.indicator A).tsum_le_tsum (fun y => ?_) (hs.indicator A')
  exact Set.indicator_le_indicator_of_subset hA (fun y => mul_nonneg (by positivity) (h.nonneg y)) y

/-- **Lemma 3** of counts.rst. Given that a count is in a range of consecutive numbers its variance is at most what it was, for masses whose ratios do not rise. -/
theorem var_le (h : FallingRatio f) (h2 : Summable fun y : ℕ => (y : ℝ) ^ 2 * f y) {A : Set ℕ} (hA : Range A) (hP : 0 < momOn f A 0) : varOn f A ≤ varOn f Set.univ := by
  have hall : 0 < momOn f (Set.Ici 0) 0 := hP.trans_le (momOn_mono h h2 (by intro x _; simp))
  rw [univ_eq]
  have lim := var_tendsto h h2 0 hall.ne'
  rcases hA with ⟨a, b, rfl⟩ | ⟨a, rfl⟩
  · have hF : 0 < mom f 0 a b := by rwa [← momOn_Icc]
    have hab : a ≤ b := by
      by_contra hn
      rw [mom, Icc_eq_empty hn, sum_empty] at hF; exact lt_irrefl _ hF
    have e : varOn f (Set.Icc a b) = varIcc f a b := by unfold varOn varIcc; simp only [momOn_Icc]
    rw [e]
    refine ge_of_tendsto lim ?_
    filter_upwards [eventually_ge_atTop b] with B hB using var_wider h hF hab hB
  · have lim' := var_tendsto h h2 a hP.ne'
    refine le_of_tendsto_of_tendsto lim' lim ?_
    filter_upwards [(mom_tendsto h h2 a 0 (by norm_num)).eventually (lt_mem_nhds hP), eventually_ge_atTop a] with B h3 h4
    exact var_wider h h3 h4 le_rfl

/-- **Lemma 3** of counts.rst, strictly. Where the ratio falls strictly and the range leaves out a number with a mass above 0, the variance is strictly less. -/
theorem var_lt (h : FallingRatio f) (hs : Strictly f) (h2 : Summable fun y : ℕ => (y : ℝ) ^ 2 * f y) {A : Set ℕ} (hA : Range A) (hP : 0 < momOn f A 0)
    (hout : ∃ y, y ∉ A ∧ 0 < f y) : varOn f A < varOn f Set.univ := by
  have hall : 0 < momOn f (Set.Ici 0) 0 := hP.trans_le (momOn_mono h h2 (by intro x _; simp))
  rw [univ_eq]
  have lim := var_tendsto h h2 0 hall.ne'
  obtain ⟨y, hyA, hy⟩ := hout
  -- some number in `A` has a mass
  obtain ⟨z, hzA, hz⟩ : ∃ z ∈ A, 0 < f z := by
    by_contra hn
    push Not at hn
    have : momOn f A 0 = 0 := by
      unfold momOn
      refine (tsum_congr fun x => ?_).trans tsum_zero
      by_cases hx : x ∈ A
      · rw [Set.indicator_of_mem hx, le_antisymm (hn x hx) (h.nonneg x), mul_zero]
      · exact Set.indicator_of_notMem hx _
    rw [this] at hP; exact lt_irrefl _ hP
  have total : ∀ a B, mom f 0 a B ≤ momOn f (Set.Ici 0) 0 := by
    intro a B
    rw [← momOn_Icc]; exact momOn_mono h h2 (by intro x _; simp)
  -- a number below left out
  have below : ∀ a, y < a → a ≤ z → ∃ d > 0, ∀ B, a + 1 ≤ B → 0 < mom f 0 a B → varIcc f a B + d ≤ varIcc f 0 B := by
    intro a h3 h4
    obtain ⟨c, rfl⟩ : ∃ c, a = c + 1 := ⟨a - 1, by omega⟩
    have p0 : 0 < f c := h.consecutive y c z (by omega) (by omega) hy hz
    have p1 : 0 < f (c + 1) := h.consecutive y (c + 1) z (by omega) h4 hy hz
    have p2 : 0 < f (c + 1) ^ 2 - f c * f (c + 2) := sub_pos.2 (hs c p1)
    refine ⟨f c * (f (c + 1) ^ 2 - f c * f (c + 2)) / momOn f (Set.Ici 0) 0 ^ 3, by positivity, fun B h5 h6 => ?_⟩
    have k1 := var_low h (a := c) (b := B) (by omega) h6
    simp only [show c + 2 ≤ B by omega, ite_true, mul_one] at k1
    have m1 : 0 < mom f 0 c B := h6.trans_le (mom_mono h 0 (by omega) le_rfl)
    have k2 := var_lower h m1 (by omega) c le_rfl
    rw [Nat.sub_self] at k2
    have k3 : f c * (f (c + 1) ^ 2 - f c * f (c + 2)) / momOn f (Set.Ici 0) 0 ^ 3 ≤ drop f c (c + 1) (c + 2) c B :=
      div_le_div_of_nonneg_left (by positivity) (by positivity) (pow_le_pow_left₀ m1.le (total c B) 3)
    linarith
  rcases hA with ⟨a, b, rfl⟩ | ⟨a, rfl⟩
  · have hF : 0 < mom f 0 a b := by rwa [← momOn_Icc]
    have hab : a ≤ b := hzA.1.trans hzA.2
    have e : varOn f (Set.Icc a b) = varIcc f a b := by unfold varOn varIcc; simp only [momOn_Icc]
    rw [e]
    rcases lt_or_ge y a with h3 | h3
    · obtain ⟨d, hd, hB⟩ := below a h3 hzA.1
      have : varIcc f a b + d ≤ varOn f (Set.Ici 0) := by
        refine ge_of_tendsto lim ?_
        filter_upwards [eventually_ge_atTop (b + 1)] with B h4
        have k1 := var_upper h hF hab (B - b)
        rw [show b + (B - b) = B by omega] at k1
        have := hB B (by omega) (hF.trans_le (mom_mono h 0 le_rfl (by omega)))
        linarith
      linarith
    · have h4 : b < y := by
        by_contra hn; exact hyA ⟨h3, not_lt.1 hn⟩
      have p0 : 0 < f (b + 1) := h.consecutive z (b + 1) y (by have := hzA.2; omega) h4 hz hy
      have p1 : 0 < f b := h.consecutive z b y hzA.2 h4.le hz hy
      have k1 := var_high h hab hF
      have m1 : 0 < mom f 0 a (b + 1) := hF.trans_le (mom_mono h 0 le_rfl (by omega))
      have gap : 0 < (if a + 1 ≤ b then f (b + 1) * (f b ^ 2 - f (b + 1) * f (b - 1)) / mom f 0 a (b + 1) ^ 3 else f (b + 1) * f b ^ 2 / mom f 0 a (b + 1) ^ 3) := by
        split_ifs with h5
        · have := hs (b - 1) (by rw [show b - 1 + 1 = b by omega]; exact p1)
          rw [show b - 1 + 2 = b + 1 by omega, show b - 1 + 1 = b by omega] at this
          have : 0 < f b ^ 2 - f (b + 1) * f (b - 1) := by linarith
          positivity
        · positivity
      have : varIcc f a (b + 1) ≤ varOn f (Set.Ici 0) := by
        refine ge_of_tendsto lim ?_
        filter_upwards [eventually_ge_atTop (b + 1)] with B h4 using var_wider h m1 (by omega) h4
      linarith
  · have hya : y < a := by
      by_contra hn; exact hyA (not_lt.1 hn)
    obtain ⟨d, hd, hB⟩ := below a hya hzA
    have lim' := var_tendsto h h2 a hP.ne'
    have : varOn f (Set.Ici a) + d ≤ varOn f (Set.Ici 0) := by
      refine le_of_tendsto_of_tendsto (lim'.add_const d) lim ?_
      filter_upwards [(mom_tendsto h h2 a 0 (by norm_num)).eventually (lt_mem_nhds hP), eventually_ge_atTop (a + 1)] with B h3 h4 using hB B h4 h3
    linarith

end Surpyval.CountsVariances

#print axioms Surpyval.CountsVariances.var_le
#print axioms Surpyval.CountsVariances.var_lt
