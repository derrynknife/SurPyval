import Mathlib

/-!
# The inverse of a power series, with the bound of its terms

For Theorem 4 of `docs/proofs/weibull_direct_looks.rst`. `psiSeries c` is `δ + c_2 δ² + c_3 δ³ + ...`, and its inverse is the power series `a` without a constant term with `psi(a(x)) = x`, power by
power (`PowerSeries.subst`; `inverse_exists` and `inverse_first` give it and its first terms). If the sum of the `|c_l| ρ^l`, `l ≥ 2`, is at most `κ ρ` with `κ < 1`, then the sum of the
`|a_l| R^l` with `R = (1 - κ) ρ` is at most `ρ`, and for `|x| ≤ R` the sum of the `a_l x^l` is a number `y` in `[-ρ, ρ]` with `psi(y) = x` (`inverse_converges`). The page gets this from the theorem of
Rouché and Cauchy's bound. Here it is by comparison with a series whose terms are not below 0, and stays real.
-/

open Filter Topology Finset PowerSeries

namespace Surpyval.DirectLooksInverse

/-- `δ + c_2 δ² + c_3 δ³ + ...`. The numbers `c 0` and `c 1` are not used. -/
noncomputable def psiSeries (c : ℕ → ℝ) : PowerSeries ℝ := PowerSeries.mk fun l => if l = 0 then 0 else if l = 1 then 1 else c l

lemma psi_zero (c : ℕ → ℝ) : coeff 0 (psiSeries c) = 0 := by simp [psiSeries]
lemma psi_one (c : ℕ → ℝ) : coeff 1 (psiSeries c) = 1 := by simp [psiSeries]
lemma psi_two (c : ℕ → ℝ) (l : ℕ) (hl : 2 ≤ l) : coeff l (psiSeries c) = c l := by
  rw [psiSeries, coeff_mk, ite_eq_right (by omega), ite_eq_right (by omega)]

/-- `a` is the inverse of the power series: it has no constant term, and put into it gives `x`. -/
def IsInverse (c : ℕ → ℝ) (a : PowerSeries ℝ) : Prop := constantCoeff a = 0 ∧ (psiSeries c).subst a = (X : PowerSeries ℝ)

/-- There is an inverse. -/
theorem inverse_exists (c : ℕ → ℝ) : ∃ a, IsInverse c a := by
  have h0 : constantCoeff (psiSeries c) = 0 := by simpa using psi_zero c
  let _ : Invertible (coeff 1 (psiSeries c)) := by rw [psi_one]; exact invertibleOne
  refine ⟨substInv (psiSeries c), ?_, subst_substInv_right _ h0⟩
  simp [substInv, substInvFun, ← coeff_zero_eq_constantCoeff_apply]

/-- The powers of a series without a constant term begin late. -/
lemma coeff_pow_late {a : PowerSeries ℝ} (h0 : constantCoeff a = 0) {n d : ℕ} (h : n < d) : coeff n (a ^ d) = 0 := by
  obtain ⟨b, rfl⟩ := X_dvd_iff.mpr h0
  rw [mul_pow, coeff_X_pow_mul', ite_eq_right (by omega)]

section Inverse

variable {c : ℕ → ℝ} {a : PowerSeries ℝ} (ha : IsInverse c a)

include ha

lemma inverse_sum (n : ℕ) : ∑ d ∈ range (n + 1), coeff d (psiSeries c) * coeff n (a ^ d) = if n = 1 then 1 else 0 := by
  have h := congrArg (coeff n) ha.2
  rw [coeff_subst' (HasSubst.of_constantCoeff_zero' ha.1), coeff_X] at h
  rw [← h, finsum_eq_sum_of_support_subset]
  · rfl
  · intro d hd
    rw [Function.mem_support] at hd
    simp only [coe_range, Set.mem_Iio]
    by_contra hc
    exact hd (by rw [coeff_pow_late ha.1 (by omega), smul_zero])

/-- Each coefficient of the inverse from those before it. -/
lemma inverse_next (n : ℕ) : coeff n a = (if n = 1 then 1 else 0) - ∑ d ∈ Ico 2 (n + 1), c d * coeff n (a ^ d) := by
  have h := inverse_sum ha n
  rcases Nat.lt_or_ge n 1 with h1 | h1
  · obtain rfl : n = 0 := by omega
    simpa using ha.1
  · rw [range_eq_Ico, sum_eq_sum_Ico_succ_bot (by omega), sum_eq_sum_Ico_succ_bot (by omega), psi_zero, psi_one, pow_one] at h
    rw [← h, sum_congr rfl fun d hd => by rw [psi_two c d (mem_Ico.mp hd).1]]
    ring

/-- The first coefficients: `1`, `-c_2`, `2 c_2² - c_3`. -/
theorem inverse_first : coeff 0 a = 0 ∧ coeff 1 a = 1 ∧ coeff 2 a = -c 2 ∧ coeff 3 a = 2 * c 2 ^ 2 - c 3 := by
  have h0 : coeff 0 a = 0 := by simpa using ha.1
  have h1 : coeff 1 a = 1 := by simpa using inverse_next ha 1
  have sq2 : coeff 2 (a ^ 2) = 1 := by
    rw [pow_two, coeff_mul]; simp [Finset.Nat.antidiagonal_succ, h0, h1]
  have h2 : coeff 2 a = -c 2 := by
    have := inverse_next ha 2
    rw [show Ico 2 (2 + 1) = {2} from rfl, sum_singleton, sq2] at this
    simpa using this
  have sq3 : coeff 3 (a ^ 2) = -2 * c 2 := by
    rw [pow_two, coeff_mul]; simp [Finset.Nat.antidiagonal_succ, h0, h1, h2]; ring
  have cu3 : coeff 3 (a ^ 3) = 1 := by
    rw [pow_succ, coeff_mul]
    have sq1 : coeff 1 (a ^ 2) = 0 := coeff_pow_late ha.1 (by norm_num)
    have h0' : constantCoeff a = 0 := ha.1
    simp [Finset.Nat.antidiagonal_succ, h0', h1, sq1, sq2]
  refine ⟨h0, h1, h2, ?_⟩
  have := inverse_next ha 3
  rw [show Ico 2 (3 + 1) = {2, 3} from rfl, sum_pair (by norm_num), sq3, cu3] at this
  rw [this]; norm_num; ring

end Inverse

/-! ## Comparison with terms not below 0 -/

/-- The first `K` terms at `r`. -/
noncomputable def firstTerms (P : PowerSeries ℝ) (r : ℝ) (K : ℕ) : ℝ := ∑ n ∈ range K, coeff n P * r ^ n

/-- The series of the sizes. -/
noncomputable def sizes (a : PowerSeries ℝ) : PowerSeries ℝ := PowerSeries.mk fun n => |coeff n a|

lemma pow_nonneg_coeff {P : PowerSeries ℝ} (hP : ∀ n, 0 ≤ coeff n P) (d n : ℕ) : 0 ≤ coeff n (P ^ d) := by
  induction d generalizing n with
  | zero => rw [pow_zero, coeff_one]; split_ifs <;> norm_num
  | succ d ih => rw [pow_succ, coeff_mul]; exact sum_nonneg fun p _ => mul_nonneg (ih _) (hP _)

lemma first_mono {P : PowerSeries ℝ} (hP : ∀ n, 0 ≤ coeff n P) {r : ℝ} (hr : 0 ≤ r) : Monotone (firstTerms P r) := fun _ _ h =>
  sum_le_sum_of_subset_of_nonneg (range_mono h) fun n _ _ => mul_nonneg (hP n) (pow_nonneg hr n)

lemma first_mul {P Q : PowerSeries ℝ} (hP : ∀ n, 0 ≤ coeff n P) (hQ : ∀ n, 0 ≤ coeff n Q) {r : ℝ} (hr : 0 ≤ r) (K : ℕ) :
    firstTerms (P * Q) r K ≤ firstTerms P r K * firstTerms Q r K := by
  unfold firstTerms
  rw [sum_mul_sum, ← sum_product']
  have e : ∑ n ∈ range K, coeff n (P * Q) * r ^ n = ∑ p ∈ (range K).sigma (fun n => antidiagonal n), coeff p.2.1 P * r ^ p.2.1 * (coeff p.2.2 Q * r ^ p.2.2) := by
    rw [sum_sigma]
    refine sum_congr rfl fun n _ => ?_
    rw [coeff_mul, sum_mul]
    refine sum_congr rfl fun p hp => ?_
    rw [← HasAntidiagonal.mem_antidiagonal.mp hp, pow_add]; ring
  rw [e]
  have inj : Set.InjOn (fun p : (_ : ℕ) × (ℕ × ℕ) => p.2) ((range K).sigma fun n => antidiagonal n) := by
    rintro ⟨n, p⟩ hp ⟨m, q⟩ hq h
    simp only [coe_sigma, Set.mem_sigma_iff, mem_coe, HasAntidiagonal.mem_antidiagonal] at hp hq h
    subst h
    rw [← hp.2, ← hq.2]
  rw [← sum_image (f := fun q : ℕ × ℕ => coeff q.1 P * r ^ q.1 * (coeff q.2 Q * r ^ q.2)) inj]
  refine sum_le_sum_of_subset_of_nonneg ?_ fun q _ _ => mul_nonneg (mul_nonneg (hP _) (pow_nonneg hr _)) (mul_nonneg (hQ _) (pow_nonneg hr _))
  intro q hq
  obtain ⟨⟨n, p⟩, hp, rfl⟩ := mem_image.mp hq
  simp only [mem_sigma, mem_range, HasAntidiagonal.mem_antidiagonal] at hp
  simp only [mem_product, mem_range]; omega

lemma first_pow {P : PowerSeries ℝ} (hP : ∀ n, 0 ≤ coeff n P) {r : ℝ} (hr : 0 ≤ r) (K d : ℕ) (hK : 0 < K) :
    firstTerms (P ^ d) r K ≤ firstTerms P r K ^ d := by
  induction d with
  | zero =>
    rw [pow_zero, pow_zero, firstTerms, sum_eq_single 0]
    · simp
    · intro n _ hn; simp [coeff_one, hn]
    · intro h; exact absurd (mem_range.mpr hK) h
  | succ d ih =>
    rw [pow_succ, pow_succ]
    refine (first_mul (pow_nonneg_coeff hP d) hP hr K).trans (mul_le_mul_of_nonneg_right ih ?_)
    exact sum_nonneg fun n _ => mul_nonneg (hP n) (pow_nonneg hr n)

lemma first_shift (P : PowerSeries ℝ) (r : ℝ) (d K : ℕ) : firstTerms (X ^ d * P) r (d + K) = r ^ d * firstTerms P r K := by
  unfold firstTerms
  rw [sum_range_add, sum_eq_zero, zero_add, mul_sum]
  · refine sum_congr rfl fun n _ => ?_
    rw [coeff_X_pow_mul', ite_eq_left (by omega), Nat.add_sub_cancel_left, pow_add]; ring
  · intro n hn
    rw [coeff_X_pow_mul', ite_eq_right (by have := mem_range.mp hn; omega), zero_mul]

/-- In a power from the second on, the first `K + 1` terms need `K` of the series. -/
lemma first_pow_late {P : PowerSeries ℝ} (hP : ∀ n, 0 ≤ coeff n P) (h0 : constantCoeff P = 0) {r : ℝ} (hr : 0 ≤ r) (K d : ℕ) (hd : 2 ≤ d) :
    firstTerms (P ^ d) r (K + 1) ≤ firstTerms P r K ^ d := by
  obtain ⟨Q, rfl⟩ := X_dvd_iff.mpr h0
  have hQ : ∀ n, 0 ≤ coeff n Q := fun n => by have := hP (n + 1); rwa [coeff_succ_X_mul] at this
  rcases Nat.lt_or_ge K d with h | h
  · have : firstTerms ((X * Q) ^ d) r (K + 1) = 0 := sum_eq_zero fun n hn => by
      have := mem_range.mp hn
      rw [coeff_pow_late (by simp) (by omega), zero_mul]
    rw [this]
    exact pow_nonneg (sum_nonneg fun n _ => mul_nonneg (hP n) (pow_nonneg hr n)) d
  · obtain ⟨m, rfl⟩ : ∃ m, K = d + m := ⟨K - d, by omega⟩
    rw [mul_pow, add_assoc, first_shift]
    have e : firstTerms (X * Q) r (d + m) = r * firstTerms Q r (d + m - 1) := by
      have := first_shift Q r 1 (d + m - 1)
      rwa [pow_one, pow_one, show 1 + (d + m - 1) = d + m by omega] at this
    rw [e, mul_pow]
    refine mul_le_mul_of_nonneg_left ((first_pow hQ hr _ d (by omega)).trans ?_) (pow_nonneg hr d)
    exact pow_le_pow_left₀ (sum_nonneg fun n _ => mul_nonneg (hQ n) (pow_nonneg hr n)) (first_mono hQ hr (by omega)) d

lemma coeff_pow_abs (a : PowerSeries ℝ) (d n : ℕ) : |coeff n (a ^ d)| ≤ coeff n (sizes a ^ d) := by
  induction d generalizing n with
  | zero => rw [pow_zero, pow_zero, coeff_one]; split_ifs <;> norm_num
  | succ d ih =>
    rw [pow_succ, pow_succ, coeff_mul, coeff_mul]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun p _ => ?_)
    rw [abs_mul]
    exact mul_le_mul (ih _) (by simp [sizes]) (abs_nonneg _) ((abs_nonneg _).trans (ih _))

section Converges

variable {c : ℕ → ℝ} {a : PowerSeries ℝ} (ha : IsInverse c a) {κ ρ : ℝ} (hρ : 0 < ρ) (hκ : κ < 1) (hc : ∀ K, ∑ l ∈ Ico 2 K, |c l| * ρ ^ l ≤ κ * ρ)

include ha hρ hκ hc

lemma sizes_first (K : ℕ) : firstTerms (sizes a) ((1 - κ) * ρ) K ≤ ρ := by
  have hP : ∀ n, 0 ≤ coeff n (sizes a) := fun n => by simp [sizes]
  have h0 : constantCoeff (sizes a) = 0 := by
    rw [← coeff_zero_eq_constantCoeff_apply]; simp [sizes, ha.1]
  have hR : 0 ≤ (1 - κ) * ρ := mul_nonneg (by linarith) hρ.le
  set R := (1 - κ) * ρ with hRd
  induction K with
  | zero => simpa [firstTerms] using hρ.le
  | succ K ih =>
    have pos : 0 ≤ firstTerms (sizes a) R K := sum_nonneg fun n _ => mul_nonneg (hP n) (pow_nonneg hR n)
    have step : ∀ n ∈ range (K + 1), coeff n (sizes a) * R ^ n ≤ (if n = 1 then R else 0) + ∑ d ∈ Ico 2 (K + 1), |c d| * (coeff n (sizes a ^ d) * R ^ n) := by
      intro n hn
      have hn' := mem_range.mp hn
      have t1 : coeff n (sizes a) ≤ (if n = 1 then 1 else 0) + ∑ d ∈ Ico 2 (K + 1), |c d| * coeff n (sizes a ^ d) := by
        rw [sizes, coeff_mk, inverse_next ha n]
        refine (abs_sub _ _).trans (add_le_add (by split_ifs <;> norm_num) ((abs_sum_le_sum_abs _ _).trans ?_))
        refine (sum_le_sum fun d _ => ?_).trans (sum_le_sum_of_subset_of_nonneg (Ico_subset_Ico le_rfl (by omega : n + 1 ≤ K + 1))
          fun d _ _ => mul_nonneg (abs_nonneg _) (pow_nonneg_coeff hP d n))
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (coeff_pow_abs a d n) (abs_nonneg _)
      refine (mul_le_mul_of_nonneg_right t1 (pow_nonneg hR n)).trans (le_of_eq ?_)
      rw [add_mul, sum_mul]
      congr 1
      · split_ifs with h
        · rw [h]; ring
        · ring
      · exact sum_congr rfl fun d _ => by ring
    calc firstTerms (sizes a) R (K + 1) ≤ ∑ n ∈ range (K + 1), ((if n = 1 then R else 0) + ∑ d ∈ Ico 2 (K + 1), |c d| * (coeff n (sizes a ^ d) * R ^ n)) := sum_le_sum step
      _ = ∑ n ∈ range (K + 1), (if n = 1 then R else 0) + ∑ d ∈ Ico 2 (K + 1), |c d| * firstTerms (sizes a ^ d) R (K + 1) := by
          rw [sum_add_distrib, sum_comm]; simp only [firstTerms, mul_sum]
      _ ≤ R + ∑ d ∈ Ico 2 (K + 1), |c d| * ρ ^ d := by
          refine add_le_add ?_ (sum_le_sum fun d hd => mul_le_mul_of_nonneg_left ?_ (abs_nonneg _))
          · rw [sum_ite_eq']; split_ifs <;> linarith
          · exact (first_pow_late hP h0 hR K d (mem_Ico.mp hd).1).trans (pow_le_pow_left₀ pos ih d)
      _ ≤ R + κ * ρ := by linarith [hc (K + 1)]
      _ = ρ := by rw [hRd]; ring

/-- Each coefficient is at most `ρ / R ^ l`, as by Cauchy's bound. -/
theorem inverse_coeff (l : ℕ) : |coeff l a| * ((1 - κ) * ρ) ^ l ≤ ρ := by
  have hR : 0 ≤ (1 - κ) * ρ := mul_nonneg (by linarith) hρ.le
  refine le_trans ?_ (sizes_first ha hρ hκ hc (l + 1))
  have := single_le_sum (f := fun n => coeff n (sizes a) * ((1 - κ) * ρ) ^ n) (fun n _ => mul_nonneg (by simp [sizes]) (pow_nonneg hR n)) (self_mem_range_succ l)
  simpa [sizes, firstTerms] using this

variable {x : ℝ} (hx : |x| ≤ (1 - κ) * ρ)

include hx

lemma power_sizes (d K : ℕ) : ∑ n ∈ range K, |coeff n (a ^ d) * x ^ n| ≤ ρ ^ d := by
  have hP : ∀ n, 0 ≤ coeff n (sizes a) := fun n => by simp [sizes]
  have hR : 0 ≤ (1 - κ) * ρ := mul_nonneg (by linarith) hρ.le
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simpa using pow_nonneg hρ.le d
  calc _ ≤ firstTerms (sizes a ^ d) ((1 - κ) * ρ) K := sum_le_sum fun n _ => by
        rw [abs_mul, abs_pow]
        exact mul_le_mul (coeff_pow_abs a d n) (pow_le_pow_left₀ (abs_nonneg _) hx n) (by positivity) (pow_nonneg_coeff hP d n)
    _ ≤ _ := (first_pow hP hR K d hK).trans (pow_le_pow_left₀ (sum_nonneg fun n _ => mul_nonneg (hP n) (pow_nonneg hR n)) (sizes_first ha hρ hκ hc K) d)

lemma power_summable (d : ℕ) : Summable fun n => ‖coeff n (a ^ d) * x ^ n‖ :=
  summable_of_sum_range_le (fun _ => norm_nonneg _) (power_sizes ha hρ hκ hc hx d)

lemma power_sum (d : ℕ) : ∑' n, coeff n (a ^ d) * x ^ n = (∑' n, coeff n a * x ^ n) ^ d := by
  induction d with
  | zero =>
    rw [pow_zero, pow_zero, tsum_eq_single 0]
    · simp
    · intro n hn; simp [coeff_one, hn]
  | succ d ih =>
    have h1 := power_summable ha hρ hκ hc hx d
    have h2 := power_summable ha hρ hκ hc hx 1
    rw [pow_one] at h2
    rw [pow_succ (∑' n, coeff n a * x ^ n), ← ih, tsum_mul_tsum_eq_tsum_sum_antidiagonal_of_summable_norm h1 h2]
    refine tsum_congr fun n => ?_
    rw [pow_succ, coeff_mul, sum_mul]
    refine sum_congr rfl fun p hp => ?_
    rw [← HasAntidiagonal.mem_antidiagonal.mp hp, pow_add]; ring

/-- **The inverse converges.** For `|x| ≤ (1 - κ) ρ` the sum of the `a_l x^l` is a number `y` of size `ρ` at most, and `y + c_2 y² + ... = x`. -/
theorem inverse_converges : ∃ y, |y| ≤ ρ ∧ HasSum (fun l => coeff l a * x ^ l) y ∧ HasSum (fun l => coeff l (psiSeries c) * y ^ l) x := by
  have s1 := power_summable ha hρ hκ hc hx 1
  rw [pow_one] at s1
  set y := ∑' n, coeff n a * x ^ n with hy
  have hyρ : |y| ≤ ρ := by
    refine (norm_tsum_le_tsum_norm s1).trans (s1.tsum_le_of_sum_range_le fun K => ?_)
    have := power_sizes ha hρ hκ hc hx 1 K
    simpa using this
  have cs : ∀ K, ∑ d ∈ range K, |coeff d (psiSeries c)| * ρ ^ d ≤ ρ + κ * ρ := fun K => by
    calc _ ≤ ∑ d ∈ range (K + 2), |coeff d (psiSeries c)| * ρ ^ d := sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) fun d _ _ => by positivity
      _ = ρ + ∑ d ∈ Ico 2 (K + 2), |c d| * ρ ^ d := by
          rw [range_eq_Ico, sum_eq_sum_Ico_succ_bot (by omega), sum_eq_sum_Ico_succ_bot (by omega), psi_zero, psi_one]
          rw [sum_congr rfl fun d hd => by rw [psi_two c d (mem_Ico.mp hd).1]]
          simp
      _ ≤ _ := by linarith [hc (K + 2)]
  have double : Summable fun p : ℕ × ℕ => coeff p.1 (psiSeries c) * (coeff p.2 (a ^ p.1) * x ^ p.2) := by
    refine Summable.of_norm ((summable_prod_of_nonneg fun _ => norm_nonneg _).mpr ⟨fun d => ?_, ?_⟩)
    · simp only [norm_mul]
      have := (power_summable ha hρ hκ hc hx d).mul_left ‖coeff d (psiSeries c)‖
      simpa only [norm_mul] using this
    · refine Summable.of_nonneg_of_le (fun d => tsum_nonneg fun _ => norm_nonneg _) (fun d => ?_) (summable_of_sum_range_le (fun d => by positivity) cs)
      have e : ∀ n, ‖coeff d (psiSeries c) * (coeff n (a ^ d) * x ^ n)‖ = |coeff d (psiSeries c)| * ‖coeff n (a ^ d) * x ^ n‖ := fun n => norm_mul _ _
      simp only [e]
      rw [tsum_mul_left]
      exact mul_le_mul_of_nonneg_left ((power_summable ha hρ hκ hc hx d).tsum_le_of_sum_range_le (power_sizes ha hρ hκ hc hx d)) (abs_nonneg _)
  refine ⟨y, hyρ, (Summable.of_norm s1).hasSum, ?_⟩
  have row : ∀ d, ∑' n, coeff d (psiSeries c) * (coeff n (a ^ d) * x ^ n) = coeff d (psiSeries c) * y ^ d := fun d => by
    rw [tsum_mul_left, power_sum ha hρ hκ hc hx d]
  have h1 := double.hasSum.prod_fiberwise fun d => (double.prod_factor d).hasSum
  simp only [row] at h1
  convert h1 using 1
  rw [double.tsum_prod, double.tsum_comm.symm]
  have col : ∀ n, ∑' d, coeff d (psiSeries c) * (coeff n (a ^ d) * x ^ n) = if n = 1 then x else 0 := fun n => by
    rw [tsum_eq_sum (s := range (n + 1)) fun d hd => by
      rw [coeff_pow_late ha.1 (by simpa using hd), zero_mul, mul_zero]]
    have := congrArg (· * x ^ n) (inverse_sum ha n)
    simp only [sum_mul] at this
    rw [sum_congr rfl fun d _ => (mul_assoc _ _ _).symm, this]
    split_ifs with h
    · rw [h]; ring
    · ring
  simp only [col]
  rw [tsum_ite_eq]

end Converges

/-- What is left of the sum after `L` terms with `x`, if `x` is `θ` times the radius. -/
theorem inverse_left {c : ℕ → ℝ} {a : PowerSeries ℝ} (ha : IsInverse c a) {κ ρ : ℝ} (hρ : 0 < ρ) (hκ : κ < 1) (hc : ∀ K, ∑ l ∈ Ico 2 K, |c l| * ρ ^ l ≤ κ * ρ)
    {θ x y : ℝ} (hθ0 : 0 ≤ θ) (hθ : θ < 1) (hx : |x| ≤ θ * ((1 - κ) * ρ)) (hy : HasSum (fun l => coeff l a * x ^ l) y) (L : ℕ) :
    |y - ∑ l ∈ range (L + 1), coeff l a * x ^ l| ≤ ρ * θ ^ (L + 1) / (1 - θ) := by
  have h := (hasSum_nat_add_iff' (L + 1)).mpr hy
  have g : HasSum (fun l : ℕ => ρ * θ ^ (L + 1) * θ ^ l) (ρ * θ ^ (L + 1) * (1 - θ)⁻¹) := (hasSum_geometric_of_lt_one hθ0 hθ).mul_left _
  rw [div_eq_mul_inv, ← h.tsum_eq, ← Real.norm_eq_abs]
  refine tsum_of_norm_bounded g fun l => ?_
  rw [Real.norm_eq_abs, abs_mul, abs_pow]
  calc _ ≤ |coeff (l + (L + 1)) a| * (θ * ((1 - κ) * ρ)) ^ (l + (L + 1)) := by gcongr
    _ = |coeff (l + (L + 1)) a| * ((1 - κ) * ρ) ^ (l + (L + 1)) * θ ^ (l + (L + 1)) := by rw [mul_pow]; ring
    _ ≤ ρ * θ ^ (l + (L + 1)) := by gcongr; exact inverse_coeff ha hρ hκ hc _
    _ = _ := by rw [pow_add]; ring

end Surpyval.DirectLooksInverse

#print axioms Surpyval.DirectLooksInverse.inverse_exists
#print axioms Surpyval.DirectLooksInverse.inverse_first
#print axioms Surpyval.DirectLooksInverse.inverse_coeff
#print axioms Surpyval.DirectLooksInverse.inverse_converges
#print axioms Surpyval.DirectLooksInverse.inverse_left
