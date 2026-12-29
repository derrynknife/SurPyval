import SurpyvalProofs.DirectCostModel

/-!
# The cost of a Weibull with nobody late

Theorem 1 of `docs/proofs/direct_method_its_cost.rst`: the method as a program with its price, that what it gives is as near the best shape as was asked, and how many looks and operations it takes.
-/

open Real Set Finset

namespace Surpyval.DirectCost

/-! ## The program -/

/-- What is known before the first look: the log ages less the mean one of the failures, the largest of them, the numbers of units (all, failures, those at the largest age). -/
structure Before (m : ℕ) where
  u : Fin m → ℝ
  M : ℝ
  N : ℝ
  r : ℝ
  nM : ℝ

/-- The sums, and one comparison for each row. Row `i` has the age `x i`, the count `n i`, and is a failure if `fails i`. -/
noncomputable def before {m : ℕ} (x n : Fin m → ℝ) (fails : Fin m → Bool) : Paid (Before m) := do
  let y ← keep fun i => logOf (x i)
  let N ← addUp m fun i => pure (n i)
  let r ← addUp m fun i => choose (fails i) (n i) 0
  let s ← addUp m fun i => do choose (fails i) (← times (n i) (y i)) 0
  let mean ← divide s r
  let u ← keep fun i => minus (y i) mean
  let M ← largest m u
  let nM ← addUp m fun i => do choose (← atMost M (u i)) (n i) 0
  pure ⟨u, M, N, r, nM⟩

/-- A look at the side of `b`: whether `sum n (b u - 1) exp (b u) ≤ 0`. -/
noncomputable def lookSide {m : ℕ} (n u : Fin m → ℝ) (b : ℝ) : Paid Bool := asLook do
  atMost (← addUp m fun i => do
    let v ← times b (u i)
    times (n i) (← times (← expOf v) (← minus v 1))) 0

/-- The place `j` of the grid, `j / (Q M)`. -/
noncomputable def placeOf (Q : ℕ) (M : ℝ) (j : ℕ) : Paid ℝ := do divide j (← times Q M)

/-- The place from which Newton's factors go on, by halving. -/
noncomputable def findPlace {m : ℕ} (n : Fin m → ℝ) (d : Before m) : Paid ℝ := do
  let nu ← divide d.N d.r
  let Q ← roundUp (← times 128 nu)
  let e ← expOf 1
  let B ← plus 1 (← logOf (← plus 1 (← divide (← minus d.N d.nM) (← times e d.nM))))
  let J ← roundUp (← times Q B)
  let j ← halve (fun j => do lookSide n d.u (← placeOf Q d.M j)) Q J
  placeOf Q d.M j

/-- One of Newton's factors: a look at the three sums, and then some operations on them. -/
noncomputable def newtonLook {m : ℕ} (n u : Fin m → ℝ) (b : ℝ) : Paid ℝ := asLook do
  let w ← keep fun i => do times (n i) (← expOf (← times b (u i)))
  let s0 ← addUp m fun i => pure (w i)
  let s1 ← addUp m fun i => times (w i) (u i)
  let s2 ← addUp m fun i => do times (w i) (← times (u i) (u i))
  let m1 ← divide (← times b s1) s0
  let m2 ← divide (← times (← times b b) s2) s0
  let slope ← minus (← plus 1 (← divide m2 m1)) m1
  times b (← expOf (← divide (← minus 0 (← logOf m1)) slope))

/-- `k` of them. -/
noncomputable def factors {m : ℕ} (n u : Fin m → ℝ) : ℕ → ℝ → Paid ℝ
  | 0, b => pure b
  | k + 1, b => do factors n u k (← newtonLook n u b)

/-- How many of them are enough for `ε`. -/
noncomputable def howMany (ε : ℝ) : Paid ℕ := do
  let a ← divide (← logOf (← divide 1 ε)) 2.43
  roundUp (← divide (← logOf (← larger 1 a)) (← logOf 2))

/-- **The whole method**: from the rows, as they come, to the shape. -/
noncomputable def solve {m : ℕ} (x n : Fin m → ℝ) (fails : Fin m → Bool) (ε : ℝ) : Paid ℝ := do
  let d ← before x n fails
  let b ← findPlace n d
  factors n d.u (← howMany ε) b

/-! ## What the parts give -/

section Parts

variable {m : ℕ} (x n u : Fin m → ℝ) (fails : Fin m → Bool)

/-- The failures. -/
def failed (fails : Fin m → Bool) : Finset (Fin m) := univ.filter fun i => fails i = true

/-- The letters of the page: `ν`, `n_M` and `B'`. -/
noncomputable def nuOf (n : Fin m → ℝ) (fails : Fin m → Bool) : ℝ := (∑ i, n i) / ∑ i ∈ failed fails, n i
noncomputable def topCount (n u : Fin m → ℝ) (M : ℝ) : ℝ := ∑ i, if M ≤ u i then n i else 0
noncomputable def endB (N nM : ℝ) : ℝ := 1 + log (1 + (N - nM) / (exp 1 * nM))

lemma before_spec : (before x n fails).val.u = centred (failed fails) n x ∧ (before x n fails).val.M = (largest m (centred (failed fails) n x)).val ∧
    (before x n fails).val.N = ∑ i, n i ∧ (before x n fails).val.r = ∑ i ∈ failed fails, n i ∧
    (before x n fails).val.nM = topCount n (centred (failed fails) n x) (largest m (centred (failed fails) n x)).val ∧
    (before x n fails).ops = 13 * m + 1 ∧ (before x n fails).looks = 0 := by
  have hu : (before x n fails).val.u = centred (failed fails) n x := by
    funext i
    simp [before, keep, addUp_val, choose, times, divide, minus, logOf, centred, meanLogX, failed, sum_filter]
  have hr : (before x n fails).val.r = ∑ i ∈ failed fails, n i := by simp [before, addUp_val, choose, failed, sum_filter]
  have hM : (before x n fails).val.M = (largest m (before x n fails).val.u).val := rfl
  have hnM : (before x n fails).val.nM = topCount n (before x n fails).val.u (before x n fails).val.M := by
    have k : (before x n fails).val.nM = ∑ i, if decide ((before x n fails).val.M ≤ (before x n fails).val.u i) = true then n i else 0 := by
      simp only [before, Paid.bind_val, Paid.pure_val, addUp_val, choose, atMost, one_val]; rfl
    rw [k]; exact sum_congr rfl fun i _ => by by_cases h : (before x n fails).val.M ≤ (before x n fails).val.u i <;> simp [h]
  refine ⟨hu, by rw [hM, hu], by simp [before, addUp_val], hr, by rw [hnM, hM, hu], ?_, ?_⟩
  · simp [before, addUp_ops, largest_ops, choose, times, divide, minus, logOf, atMost]; ring
  · simp [before, addUp_looks, largest_looks, choose, times, divide, minus, logOf, atMost]

/-- The two whole numbers of the grid, from what is known before. -/
noncomputable def gridQ (d : Before m) : ℕ := ⌈128 * (d.N / d.r)⌉₊
noncomputable def gridJ (d : Before m) : ℕ := ⌈(gridQ d : ℝ) * endB d.N d.nM⌉₊
/-- One try of the halving. -/
noncomputable def tryPlace (d : Before m) (j : ℕ) : Paid Bool := do lookSide n d.u (← placeOf (gridQ d) d.M j)

lemma findPlace_val (d : Before m) : (findPlace n d).val = (halve (tryPlace n d) (gridQ d) (gridJ d)).val / (gridQ d * d.M) := rfl

lemma findPlace_price (d : Before m) : (findPlace n d).ops = (halve (tryPlace n d) (gridQ d) (gridJ d)).ops + 14 ∧
    (findPlace n d).looks = (halve (tryPlace n d) (gridQ d) (gridJ d)).looks := by
  constructor
  · have : (findPlace n d).ops = 1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + (1 + ((halve (tryPlace n d) (gridQ d) (gridJ d)).ops + 2)))))))))))) := rfl
    omega
  · have : (findPlace n d).looks = 0 + (0 + (0 + (0 + (0 + (0 + (0 + (0 + (0 + (0 + (0 + (0 + ((halve (tryPlace n d) (gridQ d) (gridJ d)).looks + 0)))))))))))) := rfl
    omega

lemma lookSide_val (b : ℝ) : (lookSide n u b).val = true ↔ shapeP univ n u b ≤ 0 := by
  simp [lookSide, addUp_val, atMost, times, minus, expOf, shapeP]

lemma tryPlace_val (d : Before m) (j : ℕ) : (tryPlace n d j).val = true ↔ shapeP univ n d.u (j / (gridQ d * d.M)) ≤ 0 := lookSide_val n d.u _

lemma lookSide_price (b : ℝ) : (lookSide n u b).ops = 6 * m + 1 ∧ (lookSide n u b).looks = 1 := by
  constructor
  · simp [lookSide, addUp_ops, atMost, times, minus, expOf]; ring
  · simp [lookSide, addUp_looks, atMost, times, minus, expOf]

lemma tryPlace_price (d : Before m) (j : ℕ) : (tryPlace n d j).ops = 6 * m + 3 ∧ (tryPlace n d j).looks = 1 := by
  have h1 : (tryPlace n d j).ops = 2 + (lookSide n d.u (j / (gridQ d * d.M))).ops := rfl
  have h2 : (tryPlace n d j).looks = 0 + (lookSide n d.u (j / (gridQ d * d.M))).looks := rfl
  rw [h1, h2, (lookSide_price n d.u _).1, (lookSide_price n d.u _).2]
  exact ⟨by ring, rfl⟩

lemma newtonLook_price (b : ℝ) : (newtonLook n u b).ops = 9 * m + 13 ∧ (newtonLook n u b).looks = 1 := by
  constructor
  · simp [newtonLook, addUp_ops, times, minus, plus, divide, expOf, logOf]; ring
  · simp [newtonLook, addUp_looks, times, minus, plus, divide, expOf, logOf]

lemma newtonLook_val {b : ℝ} (h : 0 < mom univ n u 1 b) : (newtonLook n u b).val = b * newtonFactor univ n u b := by
  have e0 : ∑ i, n i * exp (b * u i) = powSum univ n u 0 b := by simp [powSum]
  have e1 : ∑ i, n i * exp (b * u i) * u i = powSum univ n u 1 b := by simp only [powSum]; exact sum_congr rfl fun i _ => by ring
  have e2 : ∑ i, n i * exp (b * u i) * (u i * u i) = powSum univ n u 2 b := by simp only [powSum]; exact sum_congr rfl fun i _ => by ring
  have k : (newtonLook n u b).val = b * exp ((0 - log (mom univ n u 1 b)) / slope1 univ n u b) := by
    simp only [newtonLook, asLook_val, Paid.bind_val, keep_val, addUp_val, times, minus, plus, divide, expOf, logOf, one_val, Paid.pure_val, e0, e1, e2, slope1, mom, pow_one, sq]
  rw [k]; unfold newtonFactor
  rw [← mom_one, rpow_def_of_pos (one_div_pos.mpr h), one_div (mom univ n u 1 b), log_inv]
  congr 2; ring

lemma factors_price : ∀ (k : ℕ) (b : ℝ), (factors n u k b).ops = k * (9 * m + 13) ∧ (factors n u k b).looks = k
  | 0, b => ⟨by simp [factors], rfl⟩
  | k + 1, b => by
    have e : factors n u (k + 1) b = (newtonLook n u b >>= factors n u k) := rfl
    obtain ⟨a1, a2⟩ := newtonLook_price n u b
    obtain ⟨a3, a4⟩ := factors_price k (newtonLook n u b).val
    rw [e, Paid.bind_ops, Paid.bind_looks, a1, a2, a3, a4]
    exact ⟨by ring, by ring⟩

lemma howMany_spec (ε : ℝ) : (howMany ε).val = ⌈logb 2 (max 1 (log (1 / ε) / 2.43))⌉₊ ∧ (howMany ε).ops = 9 ∧ (howMany ε).looks = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [howMany, Paid.bind_val, larger_val, divide, logOf, roundUp, one_val, logb]
  · simp [howMany, divide, logOf, roundUp, larger, choose, atMost]
  · simp [howMany, divide, logOf, roundUp, larger, choose, atMost]

end Parts

/-! ## What the method gives -/

section Method

variable {m : ℕ} {x n : Fin m → ℝ} {fails : Fin m → Bool} (hn : ∀ i, 0 < n i) (hD : ∃ i, fails i = true)

/-- `u i` of the page: the log age less the mean one of the failures. -/
noncomputable def logAge (x n : Fin m → ℝ) (fails : Fin m → Bool) : Fin m → ℝ := centred (failed fails) n x
/-- `M`, the largest (or 0, if none is above it). -/
noncomputable def topM (x n : Fin m → ℝ) (fails : Fin m → Bool) : ℝ := (largest m (logAge x n fails)).val
/-- `N`, `n_M`, and `B'`. -/
noncomputable def units (n : Fin m → ℝ) : ℝ := ∑ i, n i
noncomputable def topUnits (x n : Fin m → ℝ) (fails : Fin m → Bool) : ℝ := topCount n (logAge x n fails) (topM x n fails)
noncomputable def upperB (x n : Fin m → ℝ) (fails : Fin m → Bool) : ℝ := endB (units n) (topUnits x n fails)

variable (hM : ∃ i, 0 < logAge x n fails i)

include hM in
/-- `M` is the largest `u`, is above 0, and is that of a row. -/
lemma topM_spec : 0 < topM x n fails ∧ (∀ i, logAge x n fails i ≤ topM x n fails) ∧ ∃ j, logAge x n fails j = topM x n fails := by
  obtain ⟨h0, h1, h2⟩ := largest_val m (logAge x n fails)
  obtain ⟨i, hi⟩ := hM
  have pos : 0 < topM x n fails := hi.trans_le (h1 i)
  exact ⟨pos, h1, h2.resolve_left pos.ne'⟩

include hn hM in
lemma topUnits_pos : 0 < topUnits x n fails ∧ topUnits x n fails ≤ units n := by
  obtain ⟨-, -, j, hj⟩ := topM_spec hM
  constructor
  · refine sum_pos' (fun i _ => ?_) ⟨j, mem_univ j, by rw [ite_eq_left hj.ge]; exact hn j⟩
    split_ifs
    exacts [(hn i).le, le_rfl]
  · show (∑ i, if topM x n fails ≤ logAge x n fails i then n i else 0) ≤ ∑ i, n i
    refine sum_le_sum (f := fun i => if topM x n fails ≤ logAge x n fails i then n i else 0) (g := n) fun i _ => ?_
    split_ifs
    exacts [le_rfl, (hn i).le]

include hn hM in
lemma upperB_ge : 1 ≤ upperB x n fails := by
  obtain ⟨h1, h2⟩ := topUnits_pos hn hM
  have : 0 ≤ log (1 + (units n - topUnits x n fails) / (exp 1 * topUnits x n fails)) :=
    log_nonneg (by linarith [div_nonneg (sub_nonneg.mpr h2) (mul_pos (exp_pos 1) h1).le])
  unfold upperB endB; linarith

variable {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP univ n (logAge x n fails) bs = 0)

include hn hM hroot in
/-- **`b* M ≤ B'`**, all rows at the largest age counted together, whether they are one row or many. -/
lemma root_le_upperB : bs * topM x n fails ≤ upperB x n fails := by
  obtain ⟨c1, c2⟩ := topUnits_pos hn hM
  obtain ⟨m0, m1, m2⟩ := topM_spec hM
  set M := topM x n fails
  set u := logAge x n fails
  set nM := topUnits x n fails with hnM
  have key : nM * (exp (bs * M) * (bs * M - 1)) ≤ units n - nM := by
    have e : ∑ i, (n i * (exp (bs * u i) * (bs * u i - 1)) + if M ≤ u i then 0 else n i) = units n - nM := by
      rw [sum_add_distrib, show ∑ i, n i * (exp (bs * u i) * (bs * u i - 1)) = 0 from hroot, zero_add, hnM, topUnits, topCount, units, ← sum_sub_distrib]
      exact sum_congr rfl fun i _ => by split_ifs <;> simp
    rw [← e, hnM, topUnits, topCount, sum_mul]
    refine sum_le_sum fun i _ => ?_
    split_ifs with h
    · rw [show u i = M from le_antisymm (m1 i) h]; linarith
    · have := term_low (S := univ) (n := n) (u := u) (fun i _ => hn i) (mem_univ i) bs
      linarith
  set y := bs * M - 1 with hy
  have e1 : exp (bs * M) = exp 1 * exp y := by rw [← exp_add]; congr 1; rw [hy]; ring
  have k1 : y * exp y ≤ (units n - nM) / (exp 1 * nM) := by
    rw [le_div_iff₀ (mul_pos (exp_pos 1) c1)]; rw [e1] at key; linarith
  have k2 : exp y ≤ 1 + y * exp y := by
    have a1 := add_one_le_exp (-y)
    have a2 : exp y * exp (-y) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos y]
  have k3 : y ≤ log (1 + (units n - nM) / (exp 1 * nM)) := by
    rw [le_log_iff_exp_le (by linarith [exp_pos y])]; linarith
  have : upperB x n fails = 1 + log (1 + (units n - nM) / (exp 1 * nM)) := rfl
  rw [this]; linarith

include hn hD in
lemma nuOf_ge : 1 ≤ nuOf n fails := by
  have hr : 0 < ∑ i ∈ failed fails, n i := sum_pos (fun i _ => hn i) (by obtain ⟨i, hi⟩ := hD; exact ⟨i, by simp [failed, hi]⟩)
  unfold nuOf
  rw [one_le_div hr]; exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => (hn i).le

include hn hD hM hbs hroot in
/-- `1 < b* M`, as the rows are not all at one age. -/
lemma one_lt_root : 1 < bs * topM x n fails := by
  obtain ⟨m0, m1, j0, m2⟩ := topM_spec hM
  have low : 1 / topM x n fails ≤ bs := by
    have := (running_bounds (S := univ) (n := n) (u := logAge x n fails) (fun i _ => hn i) (by obtain ⟨i, hi⟩ := hM; exact ⟨i, mem_univ i, hi⟩) hbs hroot (mem_univ j0)
      (fun i _ => by rw [m2]; exact m1 i)).1
    rwa [m2] at this
  set M := topM x n fails
  set u := logAge x n fails with hu'
  rcases (show 1 ≤ bs * M by rwa [div_le_iff₀ m0] at low).lt_or_eq with h | h
  · exact h
  · exfalso
    have hz := hroot
    unfold shapeP at hz
    have nonpos : ∀ i ∈ (univ : Finset (Fin m)), n i * (exp (bs * u i) * (bs * u i - 1)) ≤ 0 := fun i _ => by
      have : bs * u i ≤ 1 := by rw [h]; exact mul_le_mul_of_nonneg_left (m1 i) hbs.le
      exact mul_nonpos_of_nonneg_of_nonpos (hn i).le (mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (by linarith))
    have all := (sum_eq_zero_iff_of_nonpos nonpos).mp hz
    have each : ∀ i, u i = M := fun i => by
      have k := all i (mem_univ i)
      have : bs * u i - 1 = 0 := by simpa [(hn i).ne', (exp_pos _).ne'] using k
      have : bs * (u i - M) = 0 := by linarith
      rcases mul_eq_zero.mp this with h | h
      exacts [absurd h hbs.ne', by linarith]
    have hr : 0 < ∑ i ∈ failed fails, n i := sum_pos (fun i _ => hn i) (by obtain ⟨i, hi⟩ := hD; exact ⟨i, by simp [failed, hi]⟩)
    have c0 := centred_sum (S := failed fails) (n := n) (x := x) hr.ne'
    have : ∑ i ∈ failed fails, n i * centred (failed fails) n x i = (∑ i ∈ failed fails, n i) * M := by
      rw [sum_mul]; exact sum_congr rfl fun i _ => by rw [show centred (failed fails) n x i = M from each i]
    rw [this] at c0
    exact (mul_pos hr m0).ne' c0

/-- How many halvings the grid needs at most. -/
lemma width_number {nu B : ℝ} {Q J : ℕ} (h1 : 1 ≤ nu) (h2 : 1 ≤ B) (Q1 : 128 * nu ≤ Q) (Q2 : (Q:ℝ) ≤ 129 * nu) (J2 : (J:ℝ) < Q * B + 1) (hQJ : Q < J) :
    (Nat.clog 2 (J - Q) : ℝ) ≤ 9 + logb 2 nu + logb 2 B := by
  have w1 : (1:ℝ) ≤ ((J - Q : ℕ) : ℝ) := by exact_mod_cast (by omega : 1 ≤ J - Q)
  have w2 : ((J - Q : ℕ) : ℝ) ≤ 2 ^ 8 * (nu * B) := by
    rw [Nat.cast_sub hQJ.le]
    have a : (Q:ℝ) * B ≤ 129 * nu * B := mul_le_mul_of_nonneg_right Q2 (by linarith)
    have b : 0 < nu * B := mul_pos (by linarith) (by linarith)
    linarith
  have w3 : (Nat.clog 2 (J - Q) : ℝ) ≤ logb 2 ((J - Q : ℕ) : ℝ) + 1 := by
    have : Nat.clog 2 (J - Q) = ⌈logb 2 ((J - Q : ℕ) : ℝ)⌉₊ := (Real.natCeil_logb_natCast 2 _).symm
    rw [this]; exact (Nat.ceil_lt_add_one (logb_nonneg (by norm_num) w1)).le
  have w4 : logb 2 ((J - Q : ℕ) : ℝ) ≤ 8 + (logb 2 nu + logb 2 B) := by
    calc _ ≤ logb 2 (2 ^ 8 * (nu * B)) := logb_le_logb_of_le (by norm_num) (by linarith) w2
      _ = _ := by
        rw [logb_mul (by norm_num) (mul_pos (by linarith) (by linarith)).ne', logb_mul (by linarith) (by linarith), logb_pow, logb_self_eq_one (by norm_num)]; norm_num
  linarith

include hn hD hM hbs hroot in
/-- **The place.** The halving on the grid with `Q = ⌈128 ν⌉` ends at a place that is near enough for Newton's factors, after at most `9 + log2 ν + log2 B'` looks, each with `6 n + 1`
operations and four around it. -/
lemma findPlace_spec : let d := (before x n fails).val
    0 < (findPlace n d).val ∧ |log (findPlace n d).val - log bs| ≤ 1 / (120 * (nuOf n fails * (bs * topM x n fails))) ∧
      ((findPlace n d).looks : ℝ) ≤ 9 + logb 2 (nuOf n fails) + logb 2 (upperB x n fails) ∧
      (findPlace n d).ops = (6 * m + 5) * (findPlace n d).looks + 15 := by
  obtain ⟨hu, hdM, hdN, hdr, hdnM, -, -⟩ := before_spec x n fails
  intro d
  obtain ⟨m0, m1, j0, m2⟩ := topM_spec hM
  have nu1 := nuOf_ge hn hD
  have B1 := upperB_ge hn hM
  have hB := root_le_upperB hn hM hroot
  have hM' : ∃ i ∈ (univ : Finset (Fin m)), 0 < logAge x n fails i := by obtain ⟨i, hi⟩ := hM; exact ⟨i, mem_univ i, hi⟩
  have hne : ∃ i ∈ (univ : Finset (Fin m)), logAge x n fails i ≠ 0 := u_ne hM'
  have low : 1 / topM x n fails ≤ bs := by
    have := (running_bounds (S := univ) (n := n) (u := logAge x n fails) (fun i _ => hn i) hM' hbs hroot (mem_univ j0) (fun i _ => by rw [m2]; exact m1 i)).1
    rwa [m2] at this
  have du : d.u = logAge x n fails := hu
  have dM : d.M = topM x n fails := hdM
  have dnu : d.N / d.r = nuOf n fails := by rw [hdN, hdr]; rfl
  have nuE : nuOf n fails = (∑ i, n i) / ∑ i ∈ failed fails, n i := rfl
  have dB : endB d.N d.nM = upperB x n fails := by rw [hdN, hdnM]; rfl
  obtain ⟨p1, p2⟩ := findPlace_price n d
  have pv := findPlace_val n d
  have hQ : gridQ d = ⌈128 * nuOf n fails⌉₊ := by unfold gridQ; rw [dnu]
  have hJ : gridJ d = ⌈(gridQ d : ℝ) * upperB x n fails⌉₊ := by unfold gridJ; rw [dB]
  have t0 := fun j => tryPlace_val n d j
  rw [du, dM] at t0
  rw [p1, p2, pv, dM]
  clear_value d
  set M := topM x n fails
  set u := logAge x n fails with hu'
  set nu := nuOf n fails
  set B := upperB x n fails
  set Q := gridQ d
  set J := gridJ d
  have Q1 : 128 * nu ≤ Q := by rw [hQ]; exact Nat.le_ceil _
  have Q2 : (Q:ℝ) ≤ 129 * nu := by have := Nat.ceil_lt_add_one (show 0 ≤ 128 * nu by linarith); rw [← hQ] at this; linarith
  have J1 : (Q:ℝ) * B ≤ J := by rw [hJ]; exact Nat.le_ceil _
  have Q0 : (0:ℝ) < Q := by linarith
  have J2 : (J:ℝ) < Q * B + 1 := by rw [hJ]; exact Nat.ceil_lt_add_one (by positivity)
  -- the largest age is not the only one, so there is a grid
  have hBs : 1 < bs * M := one_lt_root hn hD hM hbs hroot
  have hB1 : 1 < B := hBs.trans_le hB
  have hQJ : Q < J := by exact_mod_cast (lt_mul_of_one_lt_right Q0 hB1).trans_le J1
  -- the tries
  have t1 : ∀ j, (tryPlace n d j).val = true ↔ shapeP univ n u (j / (Q * M)) ≤ 0 := t0
  have t2 := fun j => (tryPlace_price n d j).1
  have t3 := fun j => (tryPlace_price n d j).2
  have pl : ∀ j : ℕ, 0 ≤ (j:ℝ) / (Q * M) := fun j => by positivity
  have side : ∀ b, 0 ≤ b → (shapeP univ n u b ≤ 0 ↔ b ≤ bs) := fun b hb => by
    have mono := shapeP_mono (S := univ) (n := n) (u := u) (fun i _ => hn i) hne
    rw [← hroot]; exact mono.le_iff_le (mem_Ici.mpr hb) (mem_Ici.mpr hbs.le)
  have t4 : ∀ j, (tryPlace n d j).val ≠ true → bs ≤ (j:ℝ) / (Q * M) := fun j h => by
    rw [Ne, t1, side _ (pl j)] at h; exact (not_le.mp h).le
  have width : J - Q ≤ 2 ^ Nat.clog 2 (J - Q) := Nat.le_pow_clog (by norm_num) _
  have QM : 0 < (Q:ℝ) * M := mul_pos Q0 m0
  clear_value Q J M nu B
  obtain ⟨a1, -, a3, a4, a5, a6⟩ := halve_spec (above := fun j => bs ≤ (j:ℝ) / (Q * M)) t4 t2 t3 _ Q J width hQJ
    ((t1 Q).mpr ((side _ (pl Q)).mpr (by rw [show (Q:ℝ) / (Q * M) = 1 / M by field_simp]; exact low)))
    (show bs ≤ (J:ℝ) / (Q * M) by rw [le_div_iff₀ QM]; calc bs * (Q * M) = Q * (bs * M) := by ring
        _ ≤ Q * B := mul_le_mul_of_nonneg_left hB Q0.le
        _ ≤ J := J1)
  set j := (halve (tryPlace n d) Q J).val
  have j1 : (Q:ℝ) ≤ j := by exact_mod_cast a1
  have j2 : (0:ℝ) < j := Q0.trans_le j1
  have b1 : (j:ℝ) / (Q * M) ≤ bs := (side _ (pl j)).mp ((t1 j).mp a3)
  have b2 : bs ≤ (1 + 1 / (j:ℝ)) * (j / (Q * M)) := by
    refine a4.trans (le_of_eq ?_); push_cast; field_simp
  have hD' : (failed fails).Nonempty := by obtain ⟨i, hi⟩ := hD; exact ⟨i, by simp [failed, hi]⟩
  have hr : 0 < ∑ i ∈ failed fails, n i := sum_pos (fun i _ => hn i) hD'
  refine ⟨by positivity, ?_, ?_, by rw [a6]⟩
  · refine grid_near (S := univ) (D := failed fails) (n := n) (u := u) (fun i _ => hn i) (subset_univ _) hD' (mem_univ j0) (fun i _ => by rw [m2]; exact m1 i)
      (by rw [m2]; exact m0) hbs hroot (nu := nu) nuE (by rw [m2]) (by positivity) (i := j) ?_ b1 b2
    rw [m2, show 128 * nu * ((j:ℝ) / (Q * M) * M) = 128 * nu / Q * j by field_simp]
    exact mul_le_of_le_one_left j2.le ((div_le_one Q0).mpr Q1)
  · -- how many
    have w4 := width_number nu1 hB1.le Q1 Q2 J2 hQJ
    have w5 : ((halve (tryPlace n d) Q J).looks : ℝ) ≤ Nat.clog 2 (J - Q) := by exact_mod_cast a5
    linarith

lemma log_number : (2.43:ℝ) ≤ log (1 / 0.06) := by
  rw [le_log_iff_exp_le (by norm_num)]
  have h1 : exp 2.43 ≤ exp 2.5 := exp_le_exp.mpr (by norm_num)
  have h2 : exp 2.5 ^ 2 = exp 1 ^ 5 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
  have h3 : exp 1 ^ 5 ≤ 2.7182818286 ^ 5 := pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le 5
  have h4 : exp 2.5 ≤ 1 / 0.06 := by
    refine le_of_sq_le_sq ?_ (by norm_num)
    rw [h2]; refine h3.trans (by norm_num)
  linarith

include hn hD hM hbs hroot in
/-- **The factors.** From a place that is near enough, `k` of them leave at most `0.06 ^ (2 ^ k)` on the log scale. -/
lemma factors_spec : ∀ (k : ℕ) {b e : ℝ}, 0 < b → e ≤ 0.06 → |log b - log bs| ≤ e / (7.2 * (nuOf n fails * (bs * topM x n fails))) →
    0 < (factors n (logAge x n fails) k b).val ∧ |log (factors n (logAge x n fails) k b).val - log bs| ≤ e ^ 2 ^ k / (7.2 * (nuOf n fails * (bs * topM x n fails))) := by
  obtain ⟨m0, m1, j0, m2⟩ := topM_spec hM
  have hD' : (failed fails).Nonempty := by obtain ⟨i, hi⟩ := hD; exact ⟨i, by simp [failed, hi]⟩
  have hr : 0 < ∑ i ∈ failed fails, n i := sum_pos (fun i _ => hn i) hD'
  have near := fun {b : ℝ} => factors_near (S := univ) (D := failed fails) (n := n) (u := logAge x n fails) (fun i _ => hn i) (subset_univ _) hD' (centred_sum hr.ne') (mem_univ j0)
    (fun i _ => by rw [m2]; exact m1 i) (by rw [m2]; exact m0) hbs hroot (nu := nuOf n fails) (R := nuOf n fails * (bs * topM x n fails)) rfl (by rw [m2]) (b := b)
  have mom0 := fun {z : ℝ} => near_moments (S := univ) (D := failed fails) (n := n) (u := logAge x n fails) (fun i _ => hn i) (subset_univ _) hD' (centred_sum hr.ne') (mem_univ j0)
    (fun i _ => by rw [m2]; exact m1 i) (by rw [m2]; exact m0) hbs hroot (nu := nuOf n fails) (R := nuOf n fails * (bs * topM x n fails)) rfl (by rw [m2]) (x := z)
  have nu1 := nuOf_ge hn hD
  have R0 : 0 < nuOf n fails * (bs * topM x n fails) := mul_pos (by linarith) (mul_pos hbs m0)
  set R := nuOf n fails * (bs * topM x n fails)
  intro k
  induction k with
  | zero => intro b e hb _ h; exact ⟨hb, by simpa [factors] using h⟩
  | succ k ih =>
    intro b e hb he h
    have e0 : 0 ≤ e := by
      have := (abs_nonneg _).trans h
      rwa [le_div_iff₀ (by positivity), zero_mul] at this
    have h120 : |log b - log bs| ≤ 1 / (120 * R) := h.trans (by rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith)
    obtain ⟨⟨c1, c2⟩, -⟩ := near hb h120
    have hx : log b ∈ Set.Icc (log bs - 1 / (120 * R)) (log bs + 1 / (120 * R)) := by rw [abs_le] at h120; constructor <;> linarith
    have p1 : 0 < mom univ n (logAge x n fails) 1 b := by have := (mom0 hx).1; rw [exp_log hb] at this; linarith
    have ev : (factors n (logAge x n fails) (k + 1) b).val = (factors n (logAge x n fails) k (b * newtonFactor univ n (logAge x n fails) b)).val := by
      rw [← newtonLook_val n (logAge x n fails) p1]; rfl
    rw [ev, pow_succ' 2 k, pow_mul]
    refine ih c1 (by nlinarith) (c2.trans ?_)
    calc 7.2 * R * |log b - log bs| ^ 2 ≤ 7.2 * R * (e / (7.2 * R)) ^ 2 := by gcongr
      _ = _ := by field_simp

include hn hD hM hbs hroot in
/-- **Theorem 1, what the method gives**: `log b` within `ε` of the log of the best shape. -/
theorem solve_near {ε : ℝ} (hε : 0 < ε) : 0 < (solve x n fails ε).val ∧ |log ((solve x n fails ε).val / bs)| ≤ ε := by
  obtain ⟨m0, -, -⟩ := topM_spec hM
  have nu1 := nuOf_ge hn hD
  have hB := root_le_upperB hn hM hroot
  obtain ⟨b0, b1, -, -⟩ := findPlace_spec hn hD hM hbs hroot
  have low : 1 ≤ bs * topM x n fails := by
    obtain ⟨-, m1, j0, m2⟩ := topM_spec hM
    have := (running_bounds (S := univ) (n := n) (u := logAge x n fails) (fun i _ => hn i) (by obtain ⟨i, hi⟩ := hM; exact ⟨i, mem_univ i, hi⟩) hbs hroot (mem_univ j0)
      (fun i _ => by rw [m2]; exact m1 i)).1
    rwa [m2, div_le_iff₀ m0] at this
  have R1 : 1 ≤ nuOf n fails * (bs * topM x n fails) := one_le_mul_of_one_le_of_one_le nu1 low
  have ev : (solve x n fails ε).val = (factors n (before x n fails).val.u (howMany ε).val (findPlace n (before x n fails).val).val).val := rfl
  rw [show (before x n fails).val.u = logAge x n fails from (before_spec x n fails).1] at ev
  obtain ⟨c0, c1⟩ := factors_spec hn hD hM hbs hroot (howMany ε).val b0 (e := 0.06) le_rfl (b1.trans (by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; linarith))
  rw [ev, log_div c0.ne' hbs.ne']
  refine ⟨c0, c1.trans ?_⟩
  rw [(howMany_spec ε).1]
  set k := ⌈logb 2 (max 1 (log (1 / ε) / 2.43))⌉₊
  have k1 : log (1 / ε) / 2.43 ≤ 2 ^ k := by
    have a1 : logb 2 (max 1 (log (1 / ε) / 2.43)) ≤ k := Nat.le_ceil _
    rw [logb_le_iff_le_rpow (by norm_num) (by positivity), rpow_natCast] at a1
    exact (le_max_right _ _).trans a1
  have k2 : (0.06:ℝ) ^ 2 ^ k ≤ ε := by
    have a2 : (0.06:ℝ) ^ 2 ^ k = exp (-((2:ℝ) ^ k * log (1 / 0.06))) := by
      rw [← exp_log (show (0:ℝ) < 0.06 by norm_num), ← exp_natCast_mul, exp_log (by norm_num), one_div, log_inv]; push_cast; ring_nf
    have a3 : log (1 / ε) = -log ε := by rw [one_div, log_inv]
    rw [a2, ← le_log_iff_exp_le hε]
    rw [div_le_iff₀ (by norm_num)] at k1
    have := mul_le_mul_of_nonneg_left log_number (show (0:ℝ) ≤ 2 ^ k by positivity)
    linarith
  refine (div_le_self (by positivity) (by linarith)).trans k2

include hn hD hM hbs hroot in
/-- **Theorem 1, how many looks**: `p` for the place, at most `9 + log2 ν + log2 B'`, and then `⌈log2 max(1, log(1/ε) / 2.43)⌉`. And how many operations in all, `n` the number of rows: `13 n + 25` that belong to
no look, `6 n + 5` for each look for the place, and `9 n + 13` for each one after it. -/
theorem solve_price (ε : ℝ) : ∃ p : ℕ, (p:ℝ) ≤ 9 + logb 2 (nuOf n fails) + logb 2 (upperB x n fails) ∧
    (solve x n fails ε).looks = p + ⌈logb 2 (max 1 (log (1 / ε) / 2.43))⌉₊ ∧
    (solve x n fails ε).ops = 13 * m + 25 + (6 * m + 5) * p + (9 * m + 13) * ⌈logb 2 (max 1 (log (1 / ε) / 2.43))⌉₊ := by
  obtain ⟨-, -, b2, b3⟩ := findPlace_spec hn hD hM hbs hroot
  obtain ⟨-, -, -, -, -, o1, o2⟩ := before_spec x n fails
  obtain ⟨h1, h2, h3⟩ := howMany_spec ε
  refine ⟨(findPlace n (before x n fails).val).looks, b2, ?_, ?_⟩
  · have : (solve x n fails ε).looks = (before x n fails).looks + ((findPlace n (before x n fails).val).looks + ((howMany ε).looks +
        (factors n (before x n fails).val.u (howMany ε).val (findPlace n (before x n fails).val).val).looks)) := rfl
    rw [this, o2, h3, (factors_price n _ _ _).2, h1]; ring
  · have : (solve x n fails ε).ops = (before x n fails).ops + ((findPlace n (before x n fails).val).ops + ((howMany ε).ops +
        (factors n (before x n fails).val.u (howMany ε).val (findPlace n (before x n fails).val).val).ops)) := rfl
    rw [this, o1, h2, b3, (factors_price n _ _ _).1, h1]; ring

end Method

/-! ## Theorem 1, for the best shape of the data -/

section Best

variable {m : ℕ} {x n : Fin m → ℝ} {fails : Fin m → Bool} (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hD : ∃ i, fails i = true)

/-- The rows as the likelihood takes them: failures at `x i`, and units still running at `x i`, `n i` of each, all watched from the start. -/
noncomputable def startRows (x n : Fin m → ℝ) (fails : Fin m → Bool) : List Row := runningRows univ (failed fails) n x

variable {a bs : ℝ} (hbest : IsBest (startRows x n fails) a bs)

include hn hx hD hbest

/-- If there is a best shape, the largest age is above the mean one of the failures (`M > 0`), and the best shape is the root. -/
lemma best_root : (∃ i, 0 < logAge x n fails i) ∧ 0 < bs ∧ shapeP univ n (logAge x n fails) bs = 0 := by
  have hD' : (failed fails).Nonempty := by obtain ⟨i, hi⟩ := hD; exact ⟨i, by simp [failed, hi]⟩
  have hr : 0 < ∑ i ∈ failed fails, n i := sum_pos (fun i _ => hn i) hD'
  have hM : ∃ i, 0 < logAge x n fails i := by
    have none := (running_best_exists_iff (S := univ) (D := failed fails) (n := n) (x := x) (subset_univ _) hD' (fun i _ => hn i) (fun i _ => hx i)).mp ⟨a, bs, hbest⟩
    by_contra hcon
    push Not at hcon
    refine none ⟨exp (meanLogX (failed fails) n x), fun i hi => ?_, fun i _ => ?_⟩
    · have z := (sum_eq_zero_iff_of_nonpos (s := failed fails) (f := fun i => n i * centred (failed fails) n x i)
        (fun i _ => mul_nonpos_of_nonneg_of_nonpos (hn i).le (hcon i))).mp (centred_sum hr.ne') i hi
      have : centred (failed fails) n x i = 0 := (mul_eq_zero.mp z).resolve_left (hn i).ne'
      rw [← exp_log (hx i)]; congr 1; unfold centred at this; linarith
    · rw [← log_le_iff_le_exp (hx i)]
      have : centred (failed fails) n x i ≤ 0 := hcon i
      unfold centred at this; linarith
  obtain ⟨-, h1, h2, -⟩ := (running_best_iff (S := univ) (D := failed fails) (n := n) (x := x) (subset_univ _) hD' (fun i _ => hn i) (fun i _ => hx i)
    (by obtain ⟨i, hi⟩ := hM; exact ⟨i, mem_univ i, hi⟩) a bs).mp hbest
  exact ⟨hM, h1, h2⟩

/-- **Theorem 1.** Failures and units still running, all watched from the start, that have a best Weibull with the shape `b*`. The method gives a shape within `ε` of it on the log scale, with `p` looks for the place, at most
`9 + log2 ν + log2 B'`, and `⌈log2 max(1, log(1/ε) / 2.43)⌉` after it. This is what it costs in operations. -/
theorem theorem_one {ε : ℝ} (hε : 0 < ε) : |log ((solve x n fails ε).val / bs)| ≤ ε ∧ ∃ p : ℕ, (p:ℝ) ≤ 9 + logb 2 (nuOf n fails) + logb 2 (upperB x n fails) ∧
    (solve x n fails ε).looks = p + ⌈logb 2 (max 1 (log (1 / ε) / 2.43))⌉₊ ∧
    (solve x n fails ε).ops = 13 * m + 25 + (6 * m + 5) * p + (9 * m + 13) * ⌈logb 2 (max 1 (log (1 / ε) / 2.43))⌉₊ := by
  obtain ⟨hM, hbs, hroot⟩ := best_root hn hx hD hbest
  exact ⟨(solve_near hn hD hM hbs hroot hε).2, solve_price hn hD hM hbs hroot ε⟩

omit hD hbest hx in
/-- The second form of the limit: `B' ≤ 1 + log (N / n_M)` if `N / n_M ≥ 1.6`; and `B' ≤ 1 + log N` if the counts are at least 1. -/
theorem upperB_le (hM : ∃ i, 0 < logAge x n fails i) :
    (1.6 ≤ units n / topUnits x n fails → upperB x n fails ≤ 1 + log (units n / topUnits x n fails)) ∧
      ((∀ i, 1 ≤ n i) → upperB x n fails ≤ 1 + log (units n)) := by
  obtain ⟨c1, c2⟩ := topUnits_pos hn hM
  have he : (2.7:ℝ) ≤ exp 1 := by linarith [exp_one_gt_d9]
  have e : upperB x n fails = 1 + log (1 + (units n - topUnits x n fails) / (exp 1 * topUnits x n fails)) := rfl
  have q : (units n - topUnits x n fails) / (exp 1 * topUnits x n fails) = (units n / topUnits x n fails - 1) / exp 1 := by field_simp
  have q1 : 1 ≤ units n / topUnits x n fails := (one_le_div c1).mpr c2
  have q2 : (units n / topUnits x n fails - 1) / exp 1 ≤ units n / topUnits x n fails - 1 := div_le_self (by linarith) (by linarith)
  have q3 : 0 ≤ (units n / topUnits x n fails - 1) / exp 1 := div_nonneg (by linarith) (exp_pos 1).le
  have main : upperB x n fails ≤ 1 + log (units n / topUnits x n fails) := by
    rw [e, q]; linarith [log_le_log (by linarith) (by linarith : 1 + (units n / topUnits x n fails - 1) / exp 1 ≤ units n / topUnits x n fails)]
  refine ⟨fun _ => main, fun h1 => main.trans ?_⟩
  have t1 : 1 ≤ topUnits x n fails := by
    obtain ⟨-, -, j, hj⟩ := topM_spec hM
    refine (h1 j).trans ?_
    have := single_le_sum (f := fun i => if topM x n fails ≤ logAge x n fails i then n i else 0) (s := univ) (fun i _ => by split_ifs; exacts [(hn i).le, le_rfl]) (mem_univ j)
    simpa [topUnits, topCount, hj] using this
  have t2 : units n / topUnits x n fails ≤ units n := div_le_self (c1.le.trans c2) t1
  linarith [log_le_log (by linarith) t2]

/-- **The work of Theorem 1**: at most a constant times `n (1 + log ν + log log N + log log (1/ε))`, `n` the number of rows, for counts of at least 1, `N ≥ 3` and `ε ≤ 1/16`. The constant is the same for all data. -/
theorem work {ε : ℝ} (hε : 0 < ε) (hε' : ε ≤ 1 / 16) (h1 : ∀ i, 1 ≤ n i) (hN : 3 ≤ units n) :
    ((solve x n fails ε).ops : ℝ) ≤ 170 * (m * (1 + log (nuOf n fails) + log (log (units n)) + log (log (1 / ε)))) := by
  obtain ⟨hM, hbs, hroot⟩ := best_root hn hx hD hbest
  obtain ⟨p, hp, -, hops⟩ := solve_price hn hD hM hbs hroot ε
  have nu1 := nuOf_ge hn hD
  have B1 := upperB_ge hn hM
  have B2 := (upperB_le hn hM).2 h1
  have m1 : (1:ℝ) ≤ m := by
    obtain ⟨i, -⟩ := hD
    exact_mod_cast (Nat.one_le_iff_ne_zero.mpr fun h => by subst h; exact i.elim0)
  have l2 : (0.6931:ℝ) < log 2 := by linarith [log_two_gt_d9]
  have logN : 1 ≤ log (units n) := by
    rw [le_log_iff_exp_le (by linarith)]; linarith [exp_one_lt_d9]
  have logE : exp 1 ≤ log (1 / ε) := by
    have a1 : log 16 ≤ log (1 / ε) := log_le_log (by norm_num) (by rw [le_div_iff₀ hε]; linarith)
    have a2 : log 16 = 4 * log 2 := by rw [show (16:ℝ) = 2 ^ 4 by norm_num, log_pow]; norm_num
    linarith [log_two_gt_d9, exp_one_lt_d9]
  have E1 : 1 ≤ log (log (1 / ε)) := by rw [le_log_iff_exp_le ((exp_pos 1).trans_le logE)]; exact logE
  have E0 : 1 ≤ log (1 / ε) := by linarith [exp_one_gt_d9]
  have LN0 : 0 ≤ log (log (units n)) := log_nonneg logN
  have Lnu : 0 ≤ log (nuOf n fails) := log_nonneg nu1
  have small : ∀ y : ℝ, 0 ≤ y → logb 2 (exp y) ≤ 1.45 * y := fun y hy => by
    unfold logb; rw [log_exp, div_le_iff₀ (by linarith)]; nlinarith
  have b1 : logb 2 (nuOf n fails) ≤ 1.45 * log (nuOf n fails) := by have := small _ Lnu; rwa [exp_log (by linarith)] at this
  have b2 : logb 2 (upperB x n fails) ≤ 1 + 1.45 * log (log (units n)) := by
    calc _ ≤ logb 2 (2 * log (units n)) := logb_le_logb_of_le (by norm_num) (by linarith) (by linarith)
      _ = 1 + logb 2 (log (units n)) := by rw [logb_mul (by norm_num) (by linarith), logb_self_eq_one (by norm_num)]
      _ ≤ _ := by have := small _ LN0; rw [exp_log (by linarith)] at this; linarith
  have b3 : (⌈logb 2 (max 1 (log (1 / ε) / 2.43))⌉₊ : ℝ) ≤ 1 + 1.45 * log (log (1 / ε)) := by
    refine (Nat.ceil_lt_add_one (logb_nonneg (by norm_num) (le_max_left _ _))).le.trans ?_
    have : logb 2 (max 1 (log (1 / ε) / 2.43)) ≤ logb 2 (log (1 / ε)) :=
      logb_le_logb_of_le (by norm_num) (by positivity) (max_le E0 (div_le_self (by linarith) (by norm_num)))
    have k := small _ (by linarith : 0 ≤ log (log (1 / ε)))
    rw [exp_log (by linarith)] at k; linarith
  set K : ℕ := ⌈logb 2 (max 1 (log (1 / ε) / 2.43))⌉₊
  rw [hops]; push_cast
  have c1 : (6 * (m:ℝ) + 5) * p ≤ 11 * m * p := by nlinarith [Nat.cast_nonneg (α := ℝ) p]
  have c2 : (9 * (m:ℝ) + 13) * K ≤ 22 * m * K := by nlinarith [Nat.cast_nonneg (α := ℝ) K]
  have c3 : (p:ℝ) ≤ 10 + 1.45 * log (nuOf n fails) + 1.45 * log (log (units n)) := by linarith
  have c4 : 38 + 11 * (p:ℝ) + 22 * K ≤ 170 * (1 + log (nuOf n fails) + log (log (units n)) + log (log (1 / ε))) := by linarith
  have c5 := mul_le_mul_of_nonneg_left c4 (by linarith : (0:ℝ) ≤ m)
  linarith

/-- **The same for a complete sample**: at most a constant times `n (log log N + log log (1/ε))`. -/
theorem work_complete {ε : ℝ} (hε : 0 < ε) (hε' : ε ≤ 1 / 16) (h1 : ∀ i, 1 ≤ n i) (hN : 3 ≤ units n) (hall : ∀ i, fails i = true) :
    ((solve x n fails ε).ops : ℝ) ≤ 340 * (m * (log (log (units n)) + log (log (1 / ε)))) := by
  have k := work hn hx hD hbest hε hε' h1 hN
  have hr : 0 < ∑ i, n i := by have : units n = ∑ i, n i := rfl; linarith
  have nu : nuOf n fails = 1 := by
    have : failed fails = Finset.univ := by ext i; simp [failed, hall i]
    unfold nuOf; rw [this, div_self hr.ne']
  rw [nu, log_one] at k
  have logN : 1 ≤ log (units n) := by rw [le_log_iff_exp_le (by linarith)]; linarith [exp_one_lt_d9]
  have logE : exp 1 ≤ log (1 / ε) := by
    have a1 : log 16 ≤ log (1 / ε) := log_le_log (by norm_num) (by rw [le_div_iff₀ hε]; linarith)
    have a2 : log 16 = 4 * log 2 := by rw [show (16:ℝ) = 2 ^ 4 by norm_num, log_pow]; norm_num
    linarith [log_two_gt_d9, exp_one_lt_d9]
  have E1 : 1 ≤ log (log (1 / ε)) := by rw [le_log_iff_exp_le ((exp_pos 1).trans_le logE)]; exact logE
  have LN0 : 0 ≤ log (log (units n)) := log_nonneg logN
  refine k.trans ?_
  have : (m:ℝ) * (1 + 0 + log (log (units n)) + log (log (1 / ε))) ≤ m * (2 * (log (log (units n)) + log (log (1 / ε)))) :=
    mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg m)
  linarith

end Best

/-- **The example**: a million complete failures take at most 12 looks to the place, and 4 more for `ε = 10^(-16)`. -/
theorem example_million {m : ℕ} {x n : Fin m → ℝ} {fails : Fin m → Bool} (h1 : ∀ i, n i = 1) (hm : m = 10 ^ 6) (hx : ∀ i, 0 < x i) 
    (hall : ∀ i, fails i = true) {a bs : ℝ} (hbest : IsBest (startRows x n fails) a bs) : ∃ p : ℕ, p ≤ 12 ∧ (solve x n fails (10 ^ (-16 : ℤ))).looks = p + 4 := by
  have hn : ∀ i, 0 < n i := fun i => by rw [h1]; exact one_pos
  have hD : ∃ i, fails i = true := ⟨⟨0, by rw [hm]; norm_num⟩, hall _⟩
  obtain ⟨hM, hbs, hroot⟩ := best_root hn hx hD hbest
  obtain ⟨p, hp, hl, -⟩ := solve_price hn hD hM hbs hroot (10 ^ (-16 : ℤ))
  have hU : units n = 10 ^ 6 := by simp [units, h1, hm]; norm_num
  have nu : nuOf n fails = 1 := by
    have : failed fails = Finset.univ := by ext i; simp [failed, hall i]
    have hr : 0 < ∑ i, n i := by have : units n = ∑ i, n i := rfl; rw [← this, hU]; norm_num
    unfold nuOf; rw [this, div_self hr.ne']
  have B2 := (upperB_le hn hM).2 fun i => (h1 i).ge
  have B1 := upperB_ge hn hM
  have e1 : (2.718:ℝ) ≤ exp 1 := by linarith [exp_one_gt_d9]
  have hlog : log (10 ^ 6 : ℝ) < 15 := by
    rw [log_lt_iff_lt_exp (by norm_num), show (15:ℝ) = (15:ℕ) * 1 by norm_num, exp_natCast_mul]
    exact lt_of_lt_of_le (by norm_num) (pow_le_pow_left₀ (by norm_num) e1 15)
  have hB : logb 2 (upperB x n fails) < 4 := by
    rw [logb_lt_iff_lt_rpow (by norm_num) (by linarith)]
    rw [hU] at B2; norm_num at B2 hlog ⊢; linarith
  rw [nu, logb_one] at hp
  refine ⟨p, ?_, ?_⟩
  · have : (p:ℝ) < 13 := by linarith
    have : p < 13 := by exact_mod_cast this
    omega
  · rw [hl]; congr 1
    have e2 : log (1 / (10:ℝ) ^ (-16 : ℤ)) = 16 * log 10 := by rw [zpow_neg, one_div, inv_inv, show ((10:ℝ) ^ (16:ℤ)) = 10 ^ (16:ℕ) by norm_cast, log_pow]; norm_num
    have l1 : 2 < log 10 := by
      rw [lt_log_iff_exp_lt (by norm_num), show (2:ℝ) = (2:ℕ) * 1 by norm_num, exp_natCast_mul]
      exact (pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le 2).trans_lt (by norm_num)
    have l2 : log 10 < 2.4 := by
      rw [log_lt_iff_lt_exp (by norm_num)]
      have : exp (2.4:ℝ) ^ 5 = exp 1 ^ 12 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
      refine lt_of_pow_lt_pow_left₀ 5 (exp_pos _).le ?_
      rw [this]
      exact lt_of_lt_of_le (by norm_num) (pow_le_pow_left₀ (by norm_num) e1 12)
    rw [e2, max_eq_right (by rw [le_div_iff₀ (by norm_num)]; linarith), Nat.ceil_eq_iff (by norm_num)]
    constructor
    · rw [lt_logb_iff_rpow_lt (by norm_num) (by positivity), lt_div_iff₀ (by norm_num)]; norm_num; linarith
    · rw [logb_le_iff_le_rpow (by norm_num) (by positivity), div_le_iff₀ (by norm_num)]; norm_num; linarith

end Surpyval.DirectCost

#print axioms Surpyval.DirectCost.theorem_one
#print axioms Surpyval.DirectCost.upperB_le
#print axioms Surpyval.DirectCost.work
#print axioms Surpyval.DirectCost.work_complete
#print axioms Surpyval.DirectCost.example_million
