import SurpyvalProofs.DirectLooksPasses
import SurpyvalProofs.DirectLooksInverse

/-!
# The Weibull shape as a sum

Theorem 4 of `docs/proofs/weibull_direct_looks.rst`. At a place `b = l / (Q M)` of the grid, `Q ≥ 64 N / r`, with `G(b) ≤ 0 ≤ G(b')` at the next place `b'`, the best shape is
`b (1 + X + a_2 X² + a_3 X³ + ...)`. `X` and the `a_l` come from the means `M_l` of `(b u) ^ l` under the weights `n exp (b u)` (`placeMean`, `placeX`, `placeC`), and what is left after `L` terms with
`X` is at most `0.21 * 0.19 ^ (L + 1)`, for all data (`series_shape`).
-/

open Real Set Filter Topology Finset

namespace Surpyval.DirectLooksSeries

open DirectLooksPasses DirectLooksInverse

/-! ## One root near 0 -/

/-- Within `ρ` a power series with small coefficients from the second on takes no value twice. -/
lemma psi_inj {c : ℕ → ℝ} {η ρ : ℝ} (hρ : 0 < ρ) (hη : η < 1) (hd : ∀ K, ∑ l ∈ Ico 2 K, l * |c l| * ρ ^ l ≤ η * ρ) {x y z : ℝ} (hy : |y| ≤ ρ) (hz : |z| ≤ ρ)
    (h1 : HasSum (fun l => PowerSeries.coeff l (psiSeries c) * y ^ l) x) (h2 : HasSum (fun l => PowerSeries.coeff l (psiSeries c) * z ^ l) x) : y = z := by
  have h := (hasSum_nat_add_iff' 2).mpr (h1.sub h2)
  simp only [sum_range_succ, range_zero, sum_empty, psi_zero, psi_one, pow_one, zero_mul, sub_self, one_mul, zero_add, zero_sub] at h
  have hb : ∀ K, ‖∑ l ∈ range K, (PowerSeries.coeff (l + 2) (psiSeries c) * y ^ (l + 2) - PowerSeries.coeff (l + 2) (psiSeries c) * z ^ (l + 2))‖ ≤ η * |y - z| := by
    intro K
    refine (norm_sum_le _ _).trans ?_
    have : ∀ l ∈ range K, ‖PowerSeries.coeff (l + 2) (psiSeries c) * y ^ (l + 2) - PowerSeries.coeff (l + 2) (psiSeries c) * z ^ (l + 2)‖ ≤
        ((l + 2 : ℕ) * |c (l + 2)| * ρ ^ (l + 2)) * (|y - z| / ρ) := fun l _ => by
      rw [psi_two c _ (by omega), ← mul_sub, norm_mul, norm_eq_abs, norm_eq_abs]
      have k1 := abs_pow_sub_pow_le y z (l + 2)
      have k2 : max |y| |z| ^ (l + 2 - 1) ≤ ρ ^ (l + 1) := pow_le_pow_left₀ (le_max_of_le_left (abs_nonneg _)) (max_le hy hz) _
      calc _ ≤ |c (l + 2)| * (|y - z| * (l + 2 : ℕ) * ρ ^ (l + 1)) := by
            refine mul_le_mul_of_nonneg_left (k1.trans ?_) (abs_nonneg _)
            exact mul_le_mul_of_nonneg_left k2 (by positivity)
        _ = _ := by rw [pow_succ ρ (l + 1)]; field_simp
    refine (sum_le_sum this).trans ?_
    rw [← sum_mul]
    have e := hd (K + 2)
    rw [sum_Ico_eq_sum_range] at e
    simp only [Nat.add_sub_cancel, Nat.add_comm 2] at e
    calc _ ≤ η * ρ * (|y - z| / ρ) := mul_le_mul_of_nonneg_right e (by positivity)
      _ = _ := by field_simp
  have lim := h.tendsto_sum_nat.norm
  have := le_of_tendsto' lim hb
  rw [norm_neg, norm_eq_abs] at this
  by_contra hne
  have p : 0 < |y - z| := abs_pos.mpr (sub_ne_zero.mpr hne)
  nlinarith

/-! ## The sums at a place -/

variable {ι : Type*}

/-- `M_l`: the mean of `(b u) ^ l` under the weights `n exp (b u)`. -/
noncomputable def placeMean (S : Finset ι) (n u : ι → ℝ) (b : ℝ) (l : ℕ) : ℝ := passSum S n u b l / passSum S n u b 0

/-- `X = (1 - M_1) / M_2`. -/
noncomputable def placeX (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := (1 - placeMean S n u b 1) / placeMean S n u b 2

/-- `c_l = (M_(l+1) / (l-1)! + M_l / (l-2)!) / (l M_2)`, for `l ≥ 2`. -/
noncomputable def placeC (S : Finset ι) (n u : ι → ℝ) (b : ℝ) (l : ℕ) : ℝ :=
  1 / (l * placeMean S n u b 2) * (placeMean S n u b (l + 1) / (l - 1).factorial + placeMean S n u b l / (l - 2).factorial)

/-- One unit's coefficients. -/
noncomputable def unitC (v : ℝ) (l : ℕ) : ℝ := if l = 0 then 0 else if l = 1 then v ^ 2 else 1 / l * (v ^ (l + 1) / (l - 1).factorial + v ^ l / (l - 2).factorial)

lemma unit_series (v δ : ℝ) : HasSum (fun l => unitC v l * δ ^ l) (((1 + δ) * v - 1) * exp (δ * v) - (v - 1)) := by
  have e : HasSum (fun l : ℕ => (δ * v) ^ l / l.factorial) (exp (δ * v)) := by
    rw [exp_eq_exp_ℝ]; exact NormedSpace.expSeries_div_hasSum_exp (δ * v)
  have a1 := e.mul_left (v - 1)
  have a2 : HasSum (fun l : ℕ => if l = 0 then 0 else δ * v * ((δ * v) ^ (l - 1) / (l - 1).factorial)) (δ * v * exp (δ * v)) := by
    rw [← hasSum_nat_add_iff' 1]
    simpa using e.mul_left (δ * v)
  have a3 : HasSum (fun l : ℕ => if l = 0 then v - 1 else 0) (v - 1) := hasSum_ite_eq 0 (v - 1)
  convert (a1.add a2).sub a3 using 1
  · funext l
    rcases l with _ | _ | l
    · simp [unitC]
    · simp [unitC]; ring
    · unfold unitC
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
      rw [show l + 1 + 1 - 1 = l + 1 by omega, show l + 1 + 1 - 2 = l by omega, Nat.factorial_succ (l + 1), Nat.factorial_succ l]
      have : (l.factorial : ℝ) ≠ 0 := by positivity
      have : (l:ℝ) + 1 ≠ 0 := by positivity
      have : (l:ℝ) + 1 + 1 ≠ 0 := by positivity
      push_cast
      rw [mul_pow, mul_pow]
      field_simp; ring
  · ring

/-- The first coefficients from the second on, `l` times each, at `ρ`. -/
lemma unit_sizes (v ρ : ℝ) (hρ : 0 ≤ ρ) (K : ℕ) :
    ∑ l ∈ Ico 2 K, (|v| ^ (l + 1) / (l - 1).factorial + |v| ^ l / (l - 2).factorial) * ρ ^ l ≤ ρ * (v ^ 2 * ((1 + ρ) * exp (ρ * |v|) - 1)) := by
  have hx : 0 ≤ ρ * |v| := by positivity
  rw [sum_Ico_eq_sum_range]
  have t1 : ∑ m ∈ range (K - 2), (ρ * |v|) ^ m / m.factorial ≤ exp (ρ * |v|) := sum_le_exp_of_nonneg hx _
  have t2 : ∑ m ∈ range (K - 2), (ρ * |v|) ^ (m + 1) / (m + 1).factorial ≤ exp (ρ * |v|) - 1 := by
    have := sum_le_exp_of_nonneg hx (K - 2 + 1)
    rw [sum_range_succ'] at this
    simp at this ⊢; linarith
  calc _ = ρ * (v ^ 2 * (∑ m ∈ range (K - 2), (ρ * |v|) ^ (m + 1) / (m + 1).factorial + ρ * ∑ m ∈ range (K - 2), (ρ * |v|) ^ m / m.factorial)) := by
        rw [mul_sum, ← sum_add_distrib, mul_sum, mul_sum]
        refine sum_congr rfl fun m _ => ?_
        rw [show 2 + m - 1 = m + 1 by omega, show 2 + m - 2 = m by omega, ← sq_abs v]; ring
    _ ≤ ρ * (v ^ 2 * ((exp (ρ * |v|) - 1) + ρ * exp (ρ * |v|))) := by gcongr
    _ = _ := by ring

/-- `s² exp (-(5/6) s) + s³ exp (-(5/6) s)` is at most 3.11. -/
lemma tail_parts {s : ℝ} (hs : 0 ≤ s) : s ^ 2 * exp (-(5 / 6 * s)) + s ^ 3 * exp (-(5 / 6 * s)) ≤ 3.11 := by
  have h2 := pow_exp_le (a := 2) (by norm_num) (s := 5 / 6 * s) (by positivity)
  have h3 := pow_exp_le (a := 3) (by norm_num) (s := 5 / 6 * s) (by positivity)
  norm_num at h2 h3 ⊢
  nlinarith

/-- What a unit adds to the slope of what is not linear. -/
lemma unit_bend {v ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1 / 6) (hv : ρ * v ≤ 1 / 6) :
    exp v * (v ^ 2 * ((1 + ρ) * exp (ρ * |v|) - 1)) ≤ 0.379 * (exp v * v ^ 2) + 3.11 * ρ := by
  rcases le_total 0 v with hv0 | hv0
  · rw [abs_of_nonneg hv0]
    have : exp (ρ * v) ≤ 1.1814 := by
      refine (exp_le_exp.mpr hv).trans ?_
      have := Real.exp_bound' (x := 1 / 6) (by norm_num) (by norm_num) (n := 4) (by norm_num)
      refine this.trans ?_
      norm_num [sum_range_succ, Nat.factorial]
    have k : (1 + ρ) * exp (ρ * v) - 1 ≤ 0.379 := by nlinarith [exp_pos (ρ * v)]
    have := mul_le_mul_of_nonneg_left k (by positivity : 0 ≤ exp v * v ^ 2)
    nlinarith
  · obtain ⟨s, rfl⟩ : ∃ s, v = -s := ⟨-v, by ring⟩
    have hs : 0 ≤ s := by linarith
    rw [abs_neg, abs_of_nonneg hs]
    have k : (1 + ρ) * exp (ρ * s) - 1 ≤ ρ * (1 + s) * exp (ρ * s) := by
      have := one_sub_le_exp_neg (ρ * s)
      have e : exp (-(ρ * s)) * exp (ρ * s) = 1 := by rw [← exp_add]; simp
      nlinarith [exp_pos (ρ * s)]
    have k2 : exp (-s) * exp (ρ * s) ≤ exp (-(5 / 6 * s)) := by
      rw [← exp_add]; exact exp_le_exp.mpr (by nlinarith)
    calc _ ≤ exp (-s) * ((-s) ^ 2 * (ρ * (1 + s) * exp (ρ * s))) := by gcongr
      _ = ρ * ((s ^ 2 + s ^ 3) * (exp (-s) * exp (ρ * s))) := by ring
      _ ≤ ρ * ((s ^ 2 + s ^ 3) * exp (-(5 / 6 * s))) := by gcongr
      _ ≤ ρ * 3.11 := by
          refine mul_le_mul_of_nonneg_left ?_ h0
          rw [add_mul]; exact tail_parts hs
      _ ≤ _ := by have : 0 ≤ exp (-s) * (-s) ^ 2 := by positivity
                  linarith

/-- How far one unit's part goes in a small step. -/
lemma unit_step {v δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1 / 64) (hv : δ * v ≤ 1 / 64) : ((1 + δ) * v - 1) * exp (δ * v) - (v - 1) ≤ 1.032 * δ * v ^ 2 := by
  have ex : exp (δ * v) ≤ 1.0158 := by
    refine (exp_le_exp.mpr hv).trans ?_
    have := Real.exp_bound' (x := 1 / 64) (by norm_num) (by norm_num) (n := 3) (by norm_num)
    refine this.trans ?_
    norm_num [sum_range_succ, Nat.factorial]
  have e0 := exp_pos (δ * v)
  have l1 := add_one_le_exp (δ * v)
  have e1 : exp (δ * v) - 1 ≤ δ * v * exp (δ * v) := by
    have := one_sub_le_exp_neg (δ * v)
    have e : exp (-(δ * v)) * exp (δ * v) = 1 := by rw [← exp_add]; simp
    nlinarith
  -- `(v - 1) (e - 1) + δ v e`
  have split : ((1 + δ) * v - 1) * exp (δ * v) - (v - 1) = v * (exp (δ * v) - 1) + (δ * v * exp (δ * v) - (exp (δ * v) - 1)) := by ring
  rw [split]
  have p1 : v * (exp (δ * v) - 1) ≤ 1.0158 * δ * v ^ 2 := by
    rcases le_total 0 v with hv0 | hv0
    · have := mul_le_mul_of_nonneg_left e1 hv0
      have t : v * (δ * v * exp (δ * v)) ≤ v * (δ * v * 1.0158) := by gcongr
      nlinarith
    · have := mul_le_mul_of_nonpos_left l1 hv0
      have : 0 ≤ δ * v ^ 2 := by positivity
      nlinarith
  have p2 : δ * v * exp (δ * v) - (exp (δ * v) - 1) ≤ 1.0158 * δ ^ 2 * v ^ 2 := by
    have t : δ * v * exp (δ * v) - (exp (δ * v) - 1) ≤ δ * v * (exp (δ * v) - 1) := by nlinarith
    refine t.trans ?_
    rcases le_total 0 v with hv0 | hv0
    · have t0 : 0 ≤ δ * v := mul_nonneg h0 hv0
      calc _ ≤ δ * v * (δ * v * exp (δ * v)) := mul_le_mul_of_nonneg_left e1 t0
        _ ≤ δ * v * (δ * v * 1.0158) := by gcongr
        _ = _ := by ring
    · have t0 : δ * v ≤ 0 := mul_nonpos_of_nonneg_of_nonpos h0 hv0
      have := mul_le_mul_of_nonpos_left l1 t0
      nlinarith [mul_nonneg (mul_nonneg h0 h0) (sq_nonneg v)]
  have p3 : 1.0158 * δ ^ 2 * v ^ 2 ≤ 1.0158 * (1 / 64) * δ * v ^ 2 := by
    have : 0 ≤ δ * v ^ 2 * (1 / 64 - δ) := mul_nonneg (by positivity) (by linarith)
    nlinarith
  have : 0 ≤ δ * v ^ 2 := by positivity
  linarith

/-- The square of a unit's `v`, where `v ≤ V` and `V ≥ 1`. -/
lemma unit_square {v V : ℝ} (hV : 1 ≤ V) (hv : v ≤ V) : exp v * v ^ 2 ≤ V * (exp v * v) + 0.911 * V := by
  rcases le_total 0 v with hv0 | hv0
  · have : v ^ 2 ≤ V * v := by nlinarith
    have := mul_le_mul_of_nonneg_left this (exp_pos v).le
    nlinarith
  · obtain ⟨s, rfl⟩ : ∃ s, v = -s := ⟨-v, by ring⟩
    have hs : 0 ≤ s := by linarith
    have h1 := pow_exp_le (a := 1) (by norm_num) hs
    have h2 := pow_exp_le (a := 2) (by norm_num) hs
    norm_num at h1 h2
    nlinarith

/-! ## Theorem 4 -/

lemma passSum_shape (S : Finset ι) (n u : ι → ℝ) (b δ : ℝ) :
    ∑ i ∈ S, n i * exp (b * u i) * (((1 + δ) * (b * u i) - 1) * exp (δ * (b * u i)) - (b * u i - 1)) =
      shapeP S n u ((1 + δ) * b) + (passSum S n u b 0 - passSum S n u b 1) := by
  unfold shapeP passSum
  rw [← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [show (1 + δ) * b * u i = b * u i + δ * (b * u i) by ring, exp_add]; ring

lemma placeC_eq (S : Finset ι) (n u : ι → ℝ) {b : ℝ} (h0 : 0 < passSum S n u b 0) (h2 : 0 < passSum S n u b 2) (l : ℕ) :
    ∑ i ∈ S, n i * exp (b * u i) * unitC (b * u i) l = passSum S n u b 2 * PowerSeries.coeff l (psiSeries (placeC S n u b)) := by
  rcases Nat.lt_or_ge l 2 with hl | hl
  · interval_cases l
    · rw [psi_zero]; simp [unitC]
    · rw [psi_one, mul_one]; simp [unitC, passSum]
  · rw [psi_two _ _ hl, placeC, placeMean, placeMean, placeMean]
    have hl0 : (l:ℝ) ≠ 0 := by positivity
    have e : ∀ i, n i * exp (b * u i) * unitC (b * u i) l =
        1 / l * (n i * exp (b * u i) * (b * u i) ^ (l + 1) / (l - 1).factorial + n i * exp (b * u i) * (b * u i) ^ l / (l - 2).factorial) := fun i => by
      rw [unitC, ite_eq_right (by omega), ite_eq_right (by omega)]; ring
    rw [sum_congr rfl fun i _ => e i, ← mul_sum, sum_add_distrib, ← sum_div, ← sum_div]
    change 1 / (l:ℝ) * (passSum S n u b (l + 1) / _ + passSum S n u b l / _) = _
    field_simp

section Four

variable {S D : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hDS : D ⊆ S) (h0 : ∑ i ∈ D, n i * u i = 0) (hD : D.Nonempty) {j : ι} (hj : j ∈ S) (hmax : ∀ i ∈ S, u i ≤ u j)
  (hu : 0 < u j) {bs : ℝ} (hbs : 0 < bs) (hroot : looksG S n u bs = 0) {Q : ℕ} (hQ : 64 * ((∑ i ∈ S, n i) / ∑ i ∈ D, n i) ≤ Q) {l : ℕ} (hl : Q ≤ l)
  (hl1 : looksG S n u (l / (Q * u j)) ≤ 0) (hl2 : 0 ≤ looksG S n u ((l + 1 : ℕ) / (Q * u j)))

include hn hDS h0 hD hj hmax hu hbs hroot hQ hl hl1 hl2

set_option maxHeartbeats 1000000 in
/-- **Theorem 4** of weibull_direct_looks.rst. For failures at known ages and units still running, the greatest age above the mean of the failures: take a grid `l / (Q M)` with a whole number `Q ≥ 64 N / r`, and
the place `l ≥ Q` on it where `G` changes its sign. The best shape is `b (1 + X + a_2 X² + a_3 X³ + ...)`, with the numbers `a_l` of the inverse of the power series `δ + c_2 δ² + c_3 δ³ + ...`. The sum
converges, always, and after `L` terms with `X` it is off by at most `0.21 * 0.19 ^ (L + 1)`, in parts of `b`. -/
theorem series_shape {a : PowerSeries ℝ} (ha : IsInverse (placeC S n u (l / (Q * u j))) a) :
    HasSum (fun k => l / (Q * u j) * (PowerSeries.coeff k a * placeX S n u (l / (Q * u j)) ^ k)) (bs - l / (Q * u j)) ∧
      ∀ L : ℕ, |bs / (l / (Q * u j)) - (1 + ∑ k ∈ range (L + 1), PowerSeries.coeff k a * placeX S n u (l / (Q * u j)) ^ k)| ≤ 0.21 * 0.19 ^ (L + 1) := by
  have hM : ∃ i ∈ S, 0 < u i := ⟨j, hj, hu⟩
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have hrN : ∑ i ∈ D, n i ≤ ∑ i ∈ S, n i := sum_le_sum_of_subset_of_nonneg hDS fun i hi _ => (hn i hi).le
  obtain ⟨r, hr'⟩ : ∃ r, r = ∑ i ∈ D, n i := ⟨_, rfl⟩
  obtain ⟨N, hN'⟩ : ∃ N, N = ∑ i ∈ S, n i := ⟨_, rfl⟩
  rw [← hr', ← hN'] at hQ hrN
  rw [← hr'] at hr
  have hN : 0 < N := hr.trans_le hrN
  obtain ⟨ν, hν⟩ : ∃ ν, ν = N / r := ⟨_, rfl⟩
  rw [← hν] at hQ
  have hν1 : 1 ≤ ν := by rw [hν, one_le_div hr]; exact hrN
  have hNr : N = ν * r := by rw [hν]; field_simp
  have hQ0 : (0:ℝ) < Q := by linarith
  have hlQ : (Q:ℝ) ≤ l := by exact_mod_cast hl
  have hl0 : (0:ℝ) < l := by linarith
  obtain ⟨b, hb⟩ : ∃ b, b = (l:ℝ) / (Q * u j) := ⟨_, rfl⟩
  have hbn : ((l + 1 : ℕ) : ℝ) / (Q * u j) = b * (1 + 1 / l) := by rw [hb]; push_cast; field_simp
  rw [hbn] at hl2
  rw [← hb] at hl1 ha ⊢
  have hb0 : 0 < b := by rw [hb]; positivity
  obtain ⟨V, hV⟩ : ∃ V, V = b * u j := ⟨_, rfl⟩
  have hVl : V = l / Q := by rw [hV, hb]; field_simp
  have hV1 : 1 ≤ V := by rw [hVl, one_le_div hQ0]; exact hlQ
  have hvV : ∀ i ∈ S, b * u i ≤ V := fun i hi => by rw [hV]; exact mul_le_mul_of_nonneg_left (hmax i hi) hb0.le
  -- the distance to the best shape
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = bs / b - 1 := ⟨_, rfl⟩
  have hbsδ : bs = (1 + δ) * b := by rw [hδ]; field_simp; ring
  have hδ0 : 0 ≤ δ := by
    rw [hδ, sub_nonneg, one_le_div hb0]; exact (looksG_side hn hM hbs hroot hb0).1 hl1
  have hδl : δ ≤ 1 / l := by
    have := (looksG_side hn hM hbs hroot (by positivity)).2 hl2
    rw [hδ, sub_le_iff_le_add, div_le_iff₀ hb0]; linarith
  have hδV : δ * (64 * ν * V) ≤ 1 := by
    have : 64 * ν * V ≤ l := by
      rw [hVl]; calc _ ≤ (Q:ℝ) * (l / Q) := by gcongr
        _ = l := by field_simp
    calc _ ≤ 1 / (l:ℝ) * l := by gcongr
      _ = 1 := by field_simp
  have hνV : 1 ≤ ν * V := one_le_mul_of_one_le_of_one_le hν1 hV1
  have hδ1 : δ ≤ 1 / 64 := by clear * - hδV hνV hδ0; nlinarith
  -- the sums
  obtain ⟨T, hT⟩ : ∃ T, T = passSum S n u b := ⟨_, rfl⟩
  have hTe : T 0 = expSum S n u b := by rw [hT]; simp [passSum, expSum]
  have hT0 : r ≤ T 0 := by rw [hTe, hr']; exact failures_le hn hDS h0 b
  have hTp : 0 < T 0 := hr.trans_le hT0
  have w : ∀ i ∈ S, 0 < n i * exp (b * u i) := fun i hi => mul_pos (hn i hi) (exp_pos _)
  have hT1 : T 1 ≤ T 0 := by
    have e : shapeP S n u b = T 1 - T 0 := by rw [hT]; unfold shapeP passSum; rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
    have := looksG_shapeP hn hM hb0
    have := mul_nonpos_of_nonneg_of_nonpos (mul_pos hb0 (sum_pos' hn hM b)).le hl1
    linarith
  have hT2 : T 2 ≤ V * T 1 + 0.911 * V * N := by
    rw [hT, hN']; unfold passSum
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun i hi => ?_
    have := mul_le_mul_of_nonneg_left (unit_square hV1 (hvV i hi)) (hn i hi).le
    rw [pow_one]; linarith
  have hroot' : shapeP S n u ((1 + δ) * b) = 0 := by rw [← hbsδ]; exact (looksG_zero hn hM hbs).mp hroot
  have hgap : T 0 - T 1 ≤ 1.032 * δ * T 2 := by
    have e := passSum_shape S n u b δ
    rw [hroot', zero_add, ← hT] at e
    rw [← e, hT]; unfold passSum
    rw [mul_sum]
    refine sum_le_sum fun i hi => ?_
    have hvi : δ * (b * u i) ≤ 1 / 64 := by
      have : δ * (b * u i) ≤ δ * V := mul_le_mul_of_nonneg_left (hvV i hi) hδ0
      have : δ * V ≤ δ * (ν * V) := mul_le_mul_of_nonneg_left (by clear * - hν1 hV1; nlinarith) hδ0
      linarith
    have := mul_le_mul_of_nonneg_left (unit_step hδ0 hδ1 hvi) (w i hi).le
    linarith
  have hT2' : T 2 ≤ 1.911 * (ν * V) * T 0 := by
    have a1 : V * T 1 ≤ V * T 0 := mul_le_mul_of_nonneg_left hT1 (by linarith)
    have a2 : V * T 0 ≤ ν * (V * T 0) := le_mul_of_one_le_left (by positivity) hν1
    have a3 : V * N ≤ V * (ν * T 0) := by rw [hNr]; gcongr
    linarith
  have hgap' : T 0 - T 1 ≤ 0.031 * T 0 := by
    have g1 : 1.032 * δ * T 2 ≤ 1.032 * δ * (1.911 * (ν * V) * T 0) := mul_le_mul_of_nonneg_left hT2' (by positivity)
    have g2 := mul_le_mul_of_nonneg_right hδV hTp.le
    clear * - g1 g2 hgap hTp
    nlinarith
  have hT2l : 0.93 * T 0 ≤ T 2 := by
    have : 0 ≤ T 2 - 2 * T 1 + T 0 := by
      have : T 2 - 2 * T 1 + T 0 = ∑ i ∈ S, n i * exp (b * u i) * (b * u i - 1) ^ 2 := by
        rw [hT]; unfold passSum; rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
        exact sum_congr rfl fun i _ => by ring
      rw [this]; exact sum_nonneg fun i hi => mul_nonneg (w i hi).le (sq_nonneg _)
    linarith
  have hT2p : 0 < T 2 := by linarith
  -- the radius
  obtain ⟨ρ, hρ⟩ : ∃ ρ, ρ = 1 / (6 * (ν * V)) := ⟨_, rfl⟩
  have hνV0 : 0 < ν * V := by linarith
  have hρ0 : 0 < ρ := by rw [hρ]; positivity
  have hρe : ρ * (ν * V) = 1 / 6 := by rw [hρ]; field_simp
  have hρ1 : ρ ≤ 1 / 6 := by clear * - hρe hνV hρ0; nlinarith
  have hρN : ρ * N ≤ T 0 / 6 := by
    have : ρ * N * V = r / 6 := by rw [hNr]; linear_combination r * hρe
    have : ρ * N ≤ ρ * N * V := le_mul_of_one_le_right (by positivity) hV1
    linarith
  obtain ⟨c, hc⟩ : ∃ c, c = placeC S n u b := ⟨_, rfl⟩
  have hd : ∀ K, ∑ k ∈ Finset.Ico 2 K, k * |c k| * ρ ^ k ≤ 0.95 * ρ := by
    intro K
    have t1 : ∀ k ∈ Finset.Ico 2 K, k * |c k| * ρ ^ k * T 2 ≤
        ∑ i ∈ S, n i * exp (b * u i) * ((|b * u i| ^ (k + 1) / (k - 1).factorial + |b * u i| ^ k / (k - 2).factorial) * ρ ^ k) := by
      intro k hk
      have hk2 := (Finset.mem_Ico.mp hk).1
      have hk0 : (0:ℝ) < k := by exact_mod_cast (by omega : 0 < k)
      have e := placeC_eq S n u (b := b) (by rw [← hT]; exact hTp) (by rw [← hT]; exact hT2p) k
      rw [psi_two _ _ hk2, ← hc, ← hT] at e
      have : k * |c k| * ρ ^ k * T 2 = |k * ρ ^ k * ∑ i ∈ S, n i * exp (b * u i) * unitC (b * u i) k| := by
        rw [e, abs_mul, abs_mul, abs_of_pos hk0, abs_of_pos (pow_pos hρ0 k), abs_mul, abs_of_pos hT2p]; ring
      rw [this, mul_sum]
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
      rw [abs_mul, abs_mul, abs_mul, abs_of_pos hk0, abs_of_pos (pow_pos hρ0 k), abs_of_pos (w i hi), unitC, ite_eq_right (by omega), ite_eq_right (by omega), abs_mul,
        abs_of_pos (one_div_pos.mpr hk0)]
      have tri : |(b * u i) ^ (k + 1) / (k - 1).factorial + (b * u i) ^ k / (k - 2).factorial| ≤
          |b * u i| ^ (k + 1) / (k - 1).factorial + |b * u i| ^ k / (k - 2).factorial := by
        refine (abs_add_le _ _).trans (le_of_eq ?_)
        rw [abs_div, abs_div, abs_pow, abs_pow, Nat.abs_cast, Nat.abs_cast]
      calc _ = n i * exp (b * u i) * (|(b * u i) ^ (k + 1) / (k - 1).factorial + (b * u i) ^ k / (k - 2).factorial| * ρ ^ k) := by field_simp
        _ ≤ _ := by have := w i hi; gcongr
    have t2 : (∑ k ∈ Finset.Ico 2 K, k * |c k| * ρ ^ k) * T 2 ≤ ρ * (0.379 * T 2 + 3.11 * ρ * N) := by
      rw [sum_mul]
      refine (sum_le_sum t1).trans ?_
      rw [sum_comm]
      calc _ ≤ ∑ i ∈ S, n i * (ρ * (0.379 * (exp (b * u i) * (b * u i) ^ 2) + 3.11 * ρ)) := by
            refine sum_le_sum fun i hi => ?_
            rw [← mul_sum, mul_assoc]
            refine mul_le_mul_of_nonneg_left ?_ (hn i hi).le
            have a1 := mul_le_mul_of_nonneg_left (unit_sizes (b * u i) ρ hρ0.le K) (exp_pos (b * u i)).le
            have hvi : ρ * (b * u i) ≤ 1 / 6 := by
              have : ρ * (b * u i) ≤ ρ * V := mul_le_mul_of_nonneg_left (hvV i hi) hρ0.le
              have : ρ * V ≤ ρ * (ν * V) := mul_le_mul_of_nonneg_left (by clear * - hν1 hV1; nlinarith) hρ0.le
              linarith
            have a2 := mul_le_mul_of_nonneg_left (unit_bend hρ0.le hρ1 hvi) hρ0.le
            linarith
        _ = _ := by
            rw [hT, hN']; unfold passSum
            rw [mul_sum, mul_sum, ← sum_add_distrib, mul_sum]
            exact sum_congr rfl fun i _ => by ring
    have t3 : ρ * (0.379 * T 2 + 3.11 * ρ * N) ≤ 0.95 * ρ * T 2 := by clear * - hρN hT2l hTp hρ0; nlinarith
    exact le_of_mul_le_mul_right (t2.trans t3) hT2p
  have hhalf : ∀ K, ∑ k ∈ Finset.Ico 2 K, |c k| * ρ ^ k ≤ 0.475 * ρ := fun K => by
    have : ∑ k ∈ Finset.Ico 2 K, |c k| * ρ ^ k ≤ ∑ k ∈ Finset.Ico 2 K, k * |c k| * ρ ^ k / 2 := sum_le_sum fun k hk => by
      have k1 : (2:ℝ) ≤ k := by exact_mod_cast (Finset.mem_Ico.mp hk).1
      have k2 : 0 ≤ |c k| * ρ ^ k := by positivity
      clear * - k1 k2
      nlinarith
    rw [← sum_div] at this
    linarith [hd K]
  -- `X` and the best shape
  obtain ⟨x, hx⟩ : ∃ x, x = placeX S n u b := ⟨_, rfl⟩
  have hxT : x * T 2 = T 0 - T 1 := by
    rw [hx, placeX, placeMean, placeMean, ← hT]; field_simp
  have hx0 : 0 ≤ x := by by_contra h; clear * - h hxT hT1 hT2p; nlinarith [not_le.mp h]
  have hxs : x ≤ 0.19 * ((1 - 0.475) * ρ) := by
    have a1 : x ≤ 1.032 * δ := by
      by_contra h; clear * - h hxT hgap hT2p; nlinarith [not_le.mp h]
    have a2 : δ ≤ 6 / 64 * ρ := by
      rw [hρ]; rw [show 6 / 64 * (1 / (6 * (ν * V))) = 1 / (64 * ν * V) by field_simp]
      rw [le_div_iff₀ (by positivity)]; exact hδV
    linarith
  have hsum : HasSum (fun k => PowerSeries.coeff k (psiSeries c) * δ ^ k) x := by
    have h := hasSum_sum (s := S) fun i _ => (unit_series (b * u i) δ).mul_left (n i * exp (b * u i))
    rw [passSum_shape, hroot', zero_add, ← hT, ← hxT] at h
    have h' := h.div_const (T 2)
    rw [mul_div_cancel_right₀ _ hT2p.ne'] at h'
    refine h'.congr_fun fun k => ?_
    have e := placeC_eq S n u (b := b) (by rw [← hT]; exact hTp) (by rw [← hT]; exact hT2p) k
    rw [← hc, ← hT] at e
    rw [eq_div_iff hT2p.ne', mul_right_comm, mul_comm _ (T 2), ← e, sum_mul]
    exact sum_congr rfl fun i _ => by ring
  rw [← hc] at ha
  rw [← hx]
  have hxa : |x| ≤ 0.19 * ((1 - 0.475) * ρ) := by rw [abs_of_nonneg hx0]; exact hxs
  obtain ⟨y, hy1, hy2, hy3⟩ := inverse_converges ha hρ0 (by norm_num) hhalf (x := x) (hxa.trans (by clear * - hρ0; nlinarith))
  have hδρ : |δ| ≤ ρ := by
    rw [abs_of_nonneg hδ0, hρ, le_div_iff₀ (by positivity)]; clear * - hδV hδ0 hνV0; nlinarith [mul_nonneg hδ0 hνV0.le]
  have hyδ : y = δ := psi_inj hρ0 (by norm_num) hd hy1 hδρ hy3 hsum
  rw [hyδ] at hy2
  constructor
  · have := hy2.mul_left b
    rwa [show b * δ = bs - b by rw [hbsδ]; ring] at this
  · intro L
    have := inverse_left ha hρ0 (by norm_num) hhalf (by norm_num) (by norm_num) hxa hy2 L
    rw [show bs / b - (1 + ∑ k ∈ range (L + 1), PowerSeries.coeff k a * x ^ k) = δ - ∑ k ∈ range (L + 1), PowerSeries.coeff k a * x ^ k by rw [hδ]; ring]
    refine this.trans ?_
    have p : (0:ℝ) < 0.19 ^ (L + 1) := by positivity
    rw [div_le_iff₀ (by norm_num)]
    clear * - p hρ1
    nlinarith

end Four

/-- With 20 terms that is below `2e-16`. -/
theorem twenty_terms : (0.21 : ℝ) * 0.19 ^ (20 + 1) < 2e-16 := by norm_num

end Surpyval.DirectLooksSeries

#print axioms Surpyval.DirectLooksSeries.series_shape
#print axioms Surpyval.DirectLooksSeries.twenty_terms
