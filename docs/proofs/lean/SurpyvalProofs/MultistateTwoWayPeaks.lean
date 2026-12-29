import SurpyvalProofs.MultistateTwoWay

/-!
# Two states, each left for the other: no limit to the number of peaks

Theorem 11 of `docs/proofs/multistate.rst`, the first statement.
-/

open Real Set Filter Topology

namespace Surpyval.MultistateTwoWay

/-- A *peak*: near it all other rates are less likely. -/
def IsPeak {γ : Type*} [Fintype γ] (g : γ → Gaps) (lam mu : ℝ) : Prop :=
  0 < lam ∧ 0 < mu ∧ ∀ᶠ r : ℝ × ℝ in 𝓝 (lam, mu), r ≠ (lam, mu) → lik g r.1 r.2 < lik g lam mu

/-- Data that do not change if the names of the two states are exchanged. -/
def Same {γ : Type*} (g : γ → Gaps) : Prop := ∀ j, (g j).n11 = (g j).n22 ∧ (g j).n12 = (g j).n21

variable {γ : Type*} [Fintype γ]

/-- For such data the share one half is the best at any total, and the only one where some unit moved. -/
lemma same_half {g : γ → Gaps} (hg : ∀ j, (g j).Legal) (hs : Same g) {j₀ : γ} (hj : 0 < (g j₀).n12) {y : ℝ} (hy : y ∈ Ico (0 : ℝ) 1)
    {pi : ℝ} (hp : pi ∈ Icc (0 : ℝ) 1) :
    likAt g y pi ≤ likAt g y (1 / 2) ∧ (0 < y → pi ≠ 1 / 2 → likAt g y pi < likAt g y (1 / 2)) := by
  have hyI : y ∈ Icc (0 : ℝ) 1 := ⟨hy.1, hy.2.le⟩
  have hF : ∀ j, 0 < 1 - y ^ (g j).t ∧ 1 - y ^ (g j).t ≤ 1 := fun j =>
    ⟨by linarith [rpow_lt_one hy.1 hy.2 (hg j).1], by linarith [rpow_nonneg hy.1 (g j).t]⟩
  have form : ∀ j, ∀ p ∈ Icc (0 : ℝ) 1, (g j).chance y p
      = ((1 - p * (1 - y ^ (g j).t)) * (1 - (1 - p) * (1 - y ^ (g j).t))) ^ (g j).n11
        * ((p * (1 - y ^ (g j).t)) * ((1 - p) * (1 - y ^ (g j).t))) ^ (g j).n12 := fun j p hp => by
    obtain ⟨f0, f1⟩ := hF j
    set F := 1 - y ^ (g j).t
    have a1 : 0 ≤ 1 - p * F := by nlinarith [hp.1, hp.2, mul_nonneg hp.1 f0.le]
    have a2 : 0 ≤ 1 - (1 - p) * F := by nlinarith [hp.1, hp.2, mul_nonneg hp.1 f0.le]
    have a3 : 0 ≤ 1 - p := by linarith [hp.2]
    rw [mul_rpow a1 a2, mul_rpow (mul_nonneg hp.1 f0.le) (mul_nonneg a3 f0.le), Gaps.chance, (hs j).1.symm, (hs j).2.symm]
    ring
  have half : (1 / 2 : ℝ) ∈ Icc (0 : ℝ) 1 := by constructor <;> norm_num
  have sq : 0 ≤ (pi - 1 / 2) ^ 2 := sq_nonneg _
  have base : ∀ j, 0 ≤ (1 - pi * (1 - y ^ (g j).t)) * (1 - (1 - pi) * (1 - y ^ (g j).t)) ∧
      (1 - pi * (1 - y ^ (g j).t)) * (1 - (1 - pi) * (1 - y ^ (g j).t))
        ≤ (1 - 1 / 2 * (1 - y ^ (g j).t)) * (1 - (1 - 1 / 2) * (1 - y ^ (g j).t)) ∧
      0 ≤ (pi * (1 - y ^ (g j).t)) * ((1 - pi) * (1 - y ^ (g j).t)) ∧
      (pi * (1 - y ^ (g j).t)) * ((1 - pi) * (1 - y ^ (g j).t))
        ≤ (1 / 2 * (1 - y ^ (g j).t)) * ((1 - 1 / 2) * (1 - y ^ (g j).t)) := fun j => by
    obtain ⟨f0, f1⟩ := hF j
    set F := 1 - y ^ (g j).t
    have a1 : 0 ≤ 1 - pi * F := by nlinarith [hp.1, hp.2, mul_nonneg hp.1 f0.le]
    have a2 : 0 ≤ 1 - (1 - pi) * F := by nlinarith [hp.1, hp.2, mul_nonneg hp.1 f0.le]
    have a3 : 0 ≤ 1 - pi := by linarith [hp.2]
    have a4 := mul_nonneg sq (sq_nonneg F)
    exact ⟨mul_nonneg a1 a2, by nlinarith, mul_nonneg (mul_nonneg hp.1 f0.le) (mul_nonneg a3 f0.le), by nlinarith⟩
  have fac : ∀ j, (g j).chance y pi ≤ (g j).chance y (1 / 2) := fun j => by
    obtain ⟨b1, b2, b3, b4⟩ := base j
    rw [form j pi hp, form j _ half]
    exact mul_le_mul (rpow_le_rpow b1 b2 (hg j).2.1) (rpow_le_rpow b3 b4 (hg j).2.2.1) (rpow_nonneg b3 _)
      (rpow_nonneg (b1.trans b2) _)
  refine ⟨Finset.prod_le_prod₀ (fun j _ => chance_nonneg (hg j) hyI hp) fun j _ => fac j, fun hy0 hne => ?_⟩
  have hpos : ∀ j, 0 < (g j).chance y (1 / 2) := fun j => by
    obtain ⟨f0, f1⟩ := hF j
    have : 1 - y ^ (g j).t < 1 := by linarith [rpow_pos_of_pos hy0 (g j).t]
    rw [form j _ half]
    refine mul_pos (rpow_pos_of_pos (mul_pos ?_ ?_) _) (rpow_pos_of_pos (mul_pos ?_ ?_) _) <;> nlinarith
  classical
  rw [likAt, likAt, ← Finset.mul_prod_erase _ _ (Finset.mem_univ j₀),
    ← Finset.mul_prod_erase _ (fun j => (g j).chance y (1 / 2)) (Finset.mem_univ j₀)]
  refine mul_lt_mul_of_lt_of_le_of_nonneg_of_pos ?_ (Finset.prod_le_prod₀ (fun j _ => chance_nonneg (hg j) hyI hp) fun j _ => fac j)
    (chance_nonneg (hg j₀) hyI hp) (Finset.prod_pos fun j _ => hpos j)
  obtain ⟨b1, b2, b3, b4⟩ := base j₀
  obtain ⟨f0, f1⟩ := hF j₀
  have hsq : 0 < (pi - 1 / 2) ^ 2 := by
    have : pi - 1 / 2 ≠ 0 := sub_ne_zero.mpr hne
    positivity
  have b5 : (pi * (1 - y ^ (g j₀).t)) * ((1 - pi) * (1 - y ^ (g j₀).t))
      < (1 / 2 * (1 - y ^ (g j₀).t)) * ((1 - 1 / 2) * (1 - y ^ (g j₀).t)) := by
    nlinarith [mul_pos hsq (pow_pos f0 2)]
  rw [form j₀ pi hp, form j₀ _ half]
  refine mul_lt_mul_of_le_of_lt_of_nonneg_of_pos (rpow_le_rpow b1 b2 (hg j₀).2.1) (rpow_lt_rpow b3 b5 hj) (rpow_nonneg b3 _) ?_
  refine rpow_pos_of_pos (mul_pos ?_ ?_) _ <;> nlinarith [rpow_pos_of_pos hy0 (g j₀).t]

/-- Along equal rates a peak of the likelihood is a peak. -/
lemma peak_of_line {g : γ → Gaps} (hg : ∀ j, (g j).Legal) (hs : Same g) {j₀ : γ} (hj : 0 < (g j₀).n12) {m : ℝ} (hm : 0 < m)
    (h : ∀ᶠ s in 𝓝 m, s ≠ m → likAt g (exp (-s)) (1 / 2) < likAt g (exp (-m)) (1 / 2)) : IsPeak g (m / 2) (m / 2) := by
  refine ⟨by linarith, by linarith, ?_⟩
  have e : lik g (m / 2) (m / 2) = likAt g (exp (-m)) (1 / 2) := by
    rw [lik, add_halves]; congr 1; field_simp
  have hc : Tendsto (fun r : ℝ × ℝ => r.1 + r.2) (𝓝 (m / 2, m / 2)) (𝓝 m) := by
    have : Continuous fun r : ℝ × ℝ => r.1 + r.2 := by fun_prop
    simpa using this.tendsto (m / 2, m / 2)
  have h1 : ∀ᶠ r : ℝ × ℝ in 𝓝 (m / 2, m / 2), 0 < r.1 := (continuous_fst.tendsto _).eventually (lt_mem_nhds (by simpa using hm))
  have h2 : ∀ᶠ r : ℝ × ℝ in 𝓝 (m / 2, m / 2), 0 < r.2 := (continuous_snd.tendsto _).eventually (lt_mem_nhds (by simpa using hm))
  filter_upwards [hc.eventually h, h1, h2] with r hr r1 r2 hne
  have hsum : 0 < r.1 + r.2 := add_pos r1 r2
  have hy : exp (-(r.1 + r.2)) ∈ Ico (0 : ℝ) 1 := ⟨(exp_pos _).le, exp_lt_one_iff.mpr (by linarith)⟩
  have hp : r.1 / (r.1 + r.2) ∈ Icc (0 : ℝ) 1 := ⟨by positivity, by rw [div_le_one hsum]; linarith⟩
  obtain ⟨k1, k2⟩ := same_half hg hs hj hy hp
  rw [e, lik]
  by_cases hsm : r.1 + r.2 = m
  · have hne' : r.1 / (r.1 + r.2) ≠ 1 / 2 := fun h => hne (by
      rw [div_eq_div_iff hsum.ne' two_ne_zero] at h
      ext <;> simp <;> linarith)
    rw [← hsm]; exact k2 (exp_pos _) hne'
  · exact lt_of_le_of_lt k1 (hr hsm)

/-! ## The data with many peaks -/

/-- Four units stay in each state over each of the gaps `R^j`, `R = 10^4`, and over the first one moves each way. -/
noncomputable def manyGaps (J : ℕ) (j : Fin (J + 1)) : Gaps where
  t := 10000 ^ (j : ℕ)
  n11 := 4
  n12 := if j = 0 then 1 else 0
  n21 := if j = 0 then 1 else 0
  n22 := 4

lemma manyGaps_legal (J : ℕ) (j : Fin (J + 1)) : (manyGaps J j).Legal := by
  refine ⟨by simp only [manyGaps]; positivity, by norm_num [manyGaps], ?_, ?_, by norm_num [manyGaps]⟩ <;>
    (simp only [manyGaps]; split_ifs <;> norm_num)

/-- The log of the likelihood along equal rates. -/
noncomputable def line (J : ℕ) (s : ℝ) : ℝ :=
  2 * log ((1 - exp (-s)) / 2) + 8 * ∑ j ∈ Finset.range (J + 1), log ((1 + exp (-(s * 10000 ^ j))) / 2)

lemma line_eq (J : ℕ) {s : ℝ} (hs : 0 < s) : likAt (manyGaps J) (exp (-s)) (1 / 2) = exp (line J s) := by
  have h1 : 0 < (1 - exp (-s)) / 2 := by
    have : exp (-s) < 1 := exp_lt_one_iff.mpr (by linarith)
    linarith
  have h2 : ∀ j : ℕ, 0 < (1 + exp (-(s * 10000 ^ j))) / 2 := fun j => by positivity
  have hc : ∀ j : Fin (J + 1), (manyGaps J j).chance (exp (-s)) (1 / 2)
      = (if j = 0 then exp (2 * log ((1 - exp (-s)) / 2)) else 1) * exp (8 * log ((1 + exp (-(s * 10000 ^ (j : ℕ)))) / 2)) := fun j => by
    have e8 : exp (8 * log ((1 + exp (-(s * 10000 ^ (j : ℕ)))) / 2)) = ((1 + exp (-(s * 10000 ^ (j : ℕ)))) / 2) ^ (8 : ℝ) := by
      rw [rpow_def_of_pos (h2 j), mul_comm]
    have e4 : ((1 + exp (-(s * 10000 ^ (j : ℕ)))) / 2) ^ (8 : ℝ)
        = ((1 + exp (-(s * 10000 ^ (j : ℕ)))) / 2) ^ (4 : ℝ) * ((1 + exp (-(s * 10000 ^ (j : ℕ)))) / 2) ^ (4 : ℝ) := by
      rw [← rpow_add (h2 j)]; norm_num
    have e2 : exp (2 * log ((1 - exp (-s)) / 2)) = (1 - exp (-s)) / 2 * ((1 - exp (-s)) / 2) := by
      rw [two_mul, exp_add, exp_log h1]
    have a : 1 - 1 / 2 * (1 - exp (-(s * 10000 ^ (j : ℕ)))) = (1 + exp (-(s * 10000 ^ (j : ℕ)))) / 2 := by ring
    have b : 1 - (1 - 1 / 2) * (1 - exp (-(s * 10000 ^ (j : ℕ)))) = (1 + exp (-(s * 10000 ^ (j : ℕ)))) / 2 := by ring
    rw [Gaps.chance, power_of_exp, e8, e4]
    change (1 - 1 / 2 * (1 - exp (-(s * 10000 ^ (j : ℕ))))) ^ (4 : ℝ) * (1 / 2 * (1 - exp (-(s * 10000 ^ (j : ℕ))))) ^ (if j = 0 then (1 : ℝ) else 0)
      * ((1 - 1 / 2) * (1 - exp (-(s * 10000 ^ (j : ℕ))))) ^ (if j = 0 then (1 : ℝ) else 0)
      * (1 - (1 - 1 / 2) * (1 - exp (-(s * 10000 ^ (j : ℕ))))) ^ (4 : ℝ) = _
    rw [a, b]
    split_ifs with h
    · subst h
      rw [e2, rpow_one, rpow_one]; simp; ring
    · rw [rpow_zero, rpow_zero]; ring
  rw [likAt, Finset.prod_congr rfl fun j _ => hc j, Finset.prod_mul_distrib, ← exp_sum, Finset.prod_ite_eq' Finset.univ (0 : Fin (J + 1)),
    ite_eq_left (Finset.mem_univ _), ← exp_add, line, Finset.mul_sum, ← Fin.sum_univ_eq_sum_range (fun j => 8 * log ((1 + exp (-(s * 10000 ^ j))) / 2))]

/-- `s` times its slope. -/
noncomputable def slope (J : ℕ) (s : ℝ) : ℝ :=
  2 * s / (exp s - 1) - 8 * ∑ j ∈ Finset.range (J + 1), s * 10000 ^ j / (1 + exp (s * 10000 ^ j))

lemma line_deriv (J : ℕ) {s : ℝ} (hs : 0 < s) : HasDerivAt (line J) (slope J s / s) s := by
  have hE : 1 < exp s := one_lt_exp_iff.mpr hs
  have hexp : ∀ c : ℝ, HasDerivAt (fun s : ℝ => exp (-(s * c))) (-(c * exp (-(s * c)))) s := fun c => by
    have h : HasDerivAt (fun s : ℝ => -(s * c)) (-c) s := by simpa using ((hasDerivAt_id s).mul_const c).fun_neg
    exact h.exp.congr_deriv (by ring)
  have h1 : HasDerivAt (fun s : ℝ => log ((1 - exp (-s)) / 2)) (1 / (exp s - 1)) s := by
    have h2 : HasDerivAt (fun s : ℝ => (1 - exp (-s)) / 2) (exp (-s) / 2) s := by
      have := ((hexp 1).const_sub 1).div_const 2
      simpa using this
    have h3 : 0 < (1 - exp (-s)) / 2 := by
      have : exp (-s) < 1 := exp_lt_one_iff.mpr (by linarith)
      linarith
    refine (h2.log h3.ne').congr_deriv ?_
    rw [exp_neg]
    have h4 : exp s - 1 ≠ 0 := by linarith
    have h5 := (exp_pos s).ne'
    field_simp
  have h2 : ∀ j ∈ Finset.range (J + 1), HasDerivAt (fun s : ℝ => log ((1 + exp (-(s * 10000 ^ j))) / 2))
      (-(10000 ^ j / (1 + exp (s * 10000 ^ j)))) s := fun j _ => by
    have h3 : HasDerivAt (fun s : ℝ => (1 + exp (-(s * 10000 ^ j))) / 2) (-(10000 ^ j * exp (-(s * 10000 ^ j))) / 2) s :=
      ((hexp (10000 ^ j)).const_add 1).div_const 2
    refine (h3.log (by positivity)).congr_deriv ?_
    rw [exp_neg]
    have h5 := (exp_pos (s * 10000 ^ j)).ne'
    field_simp
    ring
  refine ((h1.const_mul 2).add ((HasDerivAt.fun_sum h2).const_mul 8)).congr_deriv ?_
  rw [slope, sub_div, Finset.sum_neg_distrib, mul_neg, ← sub_eq_add_neg, Finset.mul_sum, Finset.mul_sum, Finset.sum_div]
  congr 1
  · field_simp
  · exact Finset.sum_congr rfl fun j _ => by field_simp

/-- It falls at `R^{-i}`: the term of the gap `R^i` alone takes off more than 2. -/
lemma slope_neg (J : ℕ) {i : ℕ} (hi : i ≤ J) : slope J (10000 ^ i)⁻¹ < 0 := by
  set s : ℝ := (10000 ^ i)⁻¹
  have hs : 0 < s := by positivity
  have h1 : 2 * s / (exp s - 1) < 2 := by
    have := add_one_lt_exp hs.ne'
    rw [div_lt_iff₀ (by linarith)]; linarith
  have h2 : 2 < 8 * (s * 10000 ^ i / (1 + exp (s * 10000 ^ i))) := by
    have e : s * 10000 ^ i = 1 := by simp [s]
    rw [e, mul_div_assoc', lt_div_iff₀ (by positivity)]
    linarith [exp_one_lt_d9]
  have h3 := Finset.single_le_sum (f := fun j => s * 10000 ^ j / (1 + exp (s * 10000 ^ j))) (fun j _ => by positivity)
    (Finset.mem_range.mpr (Nat.lt_succ_of_le hi))
  unfold slope
  linarith

/-- It rises at `R^{-i - 1/2}`: less than 1 is taken off. -/
lemma slope_pos (J : ℕ) {i : ℕ} (hi : i ≤ J) : 0 < slope J (100 * 10000 ^ i)⁻¹ := by
  set s : ℝ := (100 * 10000 ^ i)⁻¹
  have hs : 0 < s := by positivity
  have hs1 : s ≤ 1 / 100 := by
    have : (1 : ℝ) ≤ 10000 ^ i := one_le_pow₀ (by norm_num)
    rw [one_div]; exact inv_anti₀ (by norm_num) (by linarith)
  have h1 : 1.98 ≤ 2 * s / (exp s - 1) := by
    have h2 : exp s * (1 - s) ≤ 1 := by
      have := add_one_le_exp (-s)
      have h3 : exp s * exp (-s) = 1 := by rw [← exp_add]; simp
      nlinarith [exp_pos s]
    have h4 := add_one_lt_exp hs.ne'
    rw [le_div_iff₀ (by linarith)]
    nlinarith
  -- each term is small, and the more so the further `j` is from `i`
  have hterm : ∀ j : ℕ, s * 10000 ^ j / (1 + exp (s * 10000 ^ j)) ≤ if j ≤ i then 0.01 * (1 / 2) ^ (i - j) else 0.02 * (1 / 2) ^ (j - (i + 1)) :=
    fun j => by
      split_ifs with h
      · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
        have e : s * 10000 ^ j = 1 / 100 * (1 / 10000) ^ k := by
          simp only [s]; rw [pow_add, one_div_pow]; field_simp
        have h2 : s * 10000 ^ j / (1 + exp (s * 10000 ^ j)) ≤ s * 10000 ^ j :=
          div_le_self (by positivity) (by linarith [exp_pos (s * 10000 ^ j)])
        rw [Nat.add_sub_cancel_left]
        refine h2.trans ?_
        rw [e]
        have : ((1 : ℝ) / 10000) ^ k ≤ (1 / 2) ^ k := pow_le_pow_left₀ (by norm_num) (by norm_num) k
        linarith
      · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le (not_le.mp h : i + 1 ≤ j)
        have e : s * 10000 ^ (i + 1 + k) = 100 * 10000 ^ k := by
          simp only [s]; rw [pow_add, pow_add]; field_simp; ring
        rw [e, Nat.add_sub_cancel_left]
        set z : ℝ := 100 * 10000 ^ k
        have hz : 0 < z := by positivity
        have h2 : z / (1 + exp z) ≤ 2 / z := by
          rw [div_le_div_iff₀ (by positivity) hz]
          have := quadratic_le_exp_of_nonneg hz.le
          nlinarith
        refine h2.trans ?_
        have h3 : 2 / z = 0.02 * (1 / 10000) ^ k := by
          simp only [z]; rw [one_div_pow]; field_simp; norm_num
        rw [h3]
        have : ((1 : ℝ) / 10000) ^ k ≤ (1 / 2) ^ k := pow_le_pow_left₀ (by norm_num) (by norm_num) k
        linarith
  have hgeo : ∀ n : ℕ, ∑ k ∈ Finset.range n, ((1 : ℝ) / 2) ^ k ≤ 2 := fun n => by
    have := geom_sum_eq (by norm_num : (1 / 2 : ℝ) ≠ 1) n
    rw [this]
    have : (0 : ℝ) < (1 / 2) ^ n := by positivity
    rw [div_le_iff_of_neg (by norm_num)]; linarith
  have hsum : ∑ j ∈ Finset.range (J + 1), s * 10000 ^ j / (1 + exp (s * 10000 ^ j)) ≤ 0.06 := by
    refine (Finset.sum_le_sum fun j _ => hterm j).trans ?_
    obtain ⟨n, hn⟩ := Nat.exists_eq_add_of_le (Nat.succ_le_succ hi)
    rw [show J + 1 = (i + 1) + n from hn, Finset.sum_range_add]
    have a : ∑ j ∈ Finset.range (i + 1), (if j ≤ i then (0.01 : ℝ) * (1 / 2) ^ (i - j) else 0.02 * (1 / 2) ^ (j - (i + 1)))
        = 0.01 * ∑ k ∈ Finset.range (i + 1), (1 / 2) ^ k := by
      rw [← Finset.sum_range_reflect, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j hj => ?_
      have hj := Finset.mem_range.mp hj
      rw [ite_eq_left (by omega)]
      congr 2; omega
    have b : ∑ x ∈ Finset.range n, (if i + 1 + x ≤ i then (0.01 : ℝ) * (1 / 2) ^ (i - (i + 1 + x)) else 0.02 * (1 / 2) ^ (i + 1 + x - (i + 1)))
        = 0.02 * ∑ k ∈ Finset.range n, (1 / 2) ^ k := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [ite_eq_right (by omega)]
      congr 2; omega
    rw [a, b]
    linarith [hgeo (i + 1), hgeo n]
  unfold slope
  linarith

lemma line_analytic (J : ℕ) {s : ℝ} (hs : 0 < s) : AnalyticAt ℝ (line J) s := by
  have h0 : AnalyticAt ℝ (fun s : ℝ => log ((1 - exp (-s)) / 2)) s := by
    refine AnalyticAt.log (by fun_prop) ?_
    have : exp (-s) < 1 := exp_lt_one_iff.mpr (by linarith)
    linarith
  have h1 : AnalyticAt ℝ (fun s : ℝ => ∑ j ∈ Finset.range (J + 1), log ((1 + exp (-(s * 10000 ^ j))) / 2)) s :=
    Finset.analyticAt_fun_sum _ fun j _ => AnalyticAt.log (by fun_prop) (by positivity)
  exact (analyticAt_const.mul h0).add (analyticAt_const.mul h1)

/-- Between a place where it rises and a later one where it falls there is a peak. -/
lemma line_peak (J : ℕ) {a b : ℝ} (ha : 0 < a) (hab : a < b) (h1 : 0 < slope J a) (h2 : slope J b < 0) :
    ∃ m ∈ Ioo a b, ∀ᶠ s in 𝓝 m, s ≠ m → line J s < line J m := by
  have hb : 0 < b := ha.trans hab
  have hcont : ContinuousOn (line J) (Icc a b) := fun s hs =>
    (line_deriv J (lt_of_lt_of_le ha hs.1)).continuousAt.continuousWithinAt
  obtain ⟨m, hm, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hab.le) hcont
  have hmax := isMaxOn_iff.mp hmax
  -- not at the ends
  have hma : m ≠ a := by
    rintro rfl
    have hd := (line_deriv J ha).tendsto_slope_zero_right.eventually (lt_mem_nhds (div_pos h1 ha))
    have h3 : ∀ᶠ t : ℝ in 𝓝[>] 0, t < b - m := nhdsWithin_le_nhds (Iio_mem_nhds (by linarith))
    obtain ⟨t, ⟨ht0, ht1⟩, ht⟩ := ((eventually_mem_nhdsWithin.and h3).and hd).exists
    have ht0 : 0 < t := ht0
    rw [smul_eq_mul] at ht
    have := (mul_pos_iff_of_pos_left (inv_pos.mpr ht0)).mp ht
    linarith [hmax (m + t) ⟨by linarith, by linarith⟩]
  have hmb : m ≠ b := by
    rintro rfl
    have hd := (line_deriv J hb).tendsto_slope_zero_left.eventually (gt_mem_nhds (div_neg_of_neg_of_pos h2 hb))
    have h3 : ∀ᶠ t : ℝ in 𝓝[<] 0, a - m < t := nhdsWithin_le_nhds (Ioi_mem_nhds (by linarith))
    obtain ⟨t, ⟨ht0, ht1⟩, ht⟩ := ((eventually_mem_nhdsWithin.and h3).and hd).exists
    have ht0 : t < 0 := ht0
    rw [smul_eq_mul] at ht
    have : 0 < line J (m + t) - line J m := by
      by_contra hc
      push Not at hc
      linarith [mul_nonneg_of_nonpos_of_nonpos (inv_lt_zero.mpr ht0).le hc]
    linarith [hmax (m + t) ⟨by linarith, by linarith⟩]
  have hmI : m ∈ Ioo a b := ⟨lt_of_le_of_ne hm.1 (Ne.symm hma), lt_of_le_of_ne hm.2 hmb⟩
  refine ⟨m, hmI, ?_⟩
  have hm0 : 0 < m := ha.trans hmI.1
  have hle : ∀ᶠ s in 𝓝 m, line J s ≤ line J m := by
    filter_upwards [Ioo_mem_nhds hmI.1 hmI.2] with s hs using hmax s ⟨hs.1.le, hs.2.le⟩
  rcases (line_analytic J hm0).eventually_eq_or_eventually_ne (analyticAt_const (v := line J m)) with h | h
  · -- then it would not change at all
    exfalso
    have hall := AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq (f := line J) (g := fun _ => line J m) (U := Ioi 0)
      (fun s hs => line_analytic J hs) (fun _ _ => analyticAt_const) isPreconnected_Ioi (mem_Ioi.mpr hm0) h
    have hd : HasDerivAt (line J) 0 a := (hasDerivAt_const a (line J m)).congr_of_eventuallyEq (by
      filter_upwards [lt_mem_nhds ha] with s hs using hall hs)
    exact (div_pos h1 ha).ne' ((line_deriv J ha).unique hd)
  · rw [eventually_nhdsWithin_iff] at h
    filter_upwards [hle, h] with s h1 h2 hne using lt_of_le_of_ne h1 (h2 hne)

/-- **Theorem 11** of multistate.rst, the first statement: for every `J` there are visits of two states, of `J + 1` lengths of gap, with best rates and
at least `J + 1` peaks: `J + 1` pairs of rates, each with a neighbourhood in which all others are less likely. -/
theorem two_way_many_peaks (J : ℕ) : ∃ g : Fin (J + 1) → Gaps, (∀ j, (g j).Legal) ∧ (∀ i j, (g i).t = (g j).t → i = j) ∧
    (∃ lam mu, IsBest g lam mu) ∧ ∃ P : Finset (ℝ × ℝ), P.card = J + 1 ∧ ∀ p ∈ P, IsPeak g p.1 p.2 := by
  have hsame : Same (manyGaps J) := fun j => ⟨rfl, rfl⟩
  have hinj : ∀ i j, (manyGaps J i).t = (manyGaps J j).t → i = j := fun i j h =>
    Fin.ext (pow_right_injective₀ (by norm_num : (0 : ℝ) < 10000) (by norm_num) h)
  have hmove : 0 < (manyGaps J 0).n12 := by simp [manyGaps]
  refine ⟨manyGaps J, manyGaps_legal J, hinj, ?_, ?_⟩
  · -- the share of the ends is one half, and `c = 8 - 2` for the shortest gap
    have h1 : endShare (manyGaps J) = 1 / 2 := by
      have e : endFirst (manyGaps J) = endSecond (manyGaps J) := Finset.sum_congr rfl fun j _ => by simp only [manyGaps]; ring
      have h0 : 0 < endSecond (manyGaps J) := Finset.sum_pos (fun j _ => by
        simp only [manyGaps]; split_ifs <;> norm_num) Finset.univ_nonempty
      rw [endShare, e]; field_simp; norm_num
    refine two_way_best_of_shortest (manyGaps_legal J) (by rw [h1]; norm_num) (by rw [h1]; norm_num) (j₀ := 0) (fun j hj => ?_) ?_
    · simp only [manyGaps, Fin.val_zero, pow_zero]
      exact one_lt_pow₀ (by norm_num) (fun h => hj (Fin.ext h))
    · rw [h1]; norm_num [Gaps.odds, manyGaps]
  · have hpk : ∀ i : Fin (J + 1), ∃ m ∈ Ioo ((100 * 10000 ^ (i : ℕ) : ℝ)⁻¹) ((10000 ^ (i : ℕ) : ℝ)⁻¹),
        ∀ᶠ s in 𝓝 m, s ≠ m → line J s < line J m := fun i => by
      have hi : (i : ℕ) ≤ J := Nat.lt_succ_iff.mp i.2
      refine line_peak J (by positivity) ?_ (slope_pos J hi) (slope_neg J hi)
      have : (0 : ℝ) < 10000 ^ (i : ℕ) := by positivity
      exact inv_strictAnti₀ this (by linarith)
    choose m hm hpeak using hpk
    have hmpos : ∀ i, 0 < m i := fun i => lt_trans (by positivity) (hm i).1
    -- they are in intervals that do not meet
    have hlt : ∀ i j : Fin (J + 1), i < j → m j < m i := fun i j hij => by
      refine (hm j).2.trans (lt_of_le_of_lt ?_ (hm i).1)
      refine inv_anti₀ (by positivity) ?_
      have h1 : (10000 : ℝ) ^ ((i : ℕ) + 1) ≤ 10000 ^ (j : ℕ) := pow_le_pow_right₀ (by norm_num) hij
      rw [pow_succ] at h1
      have : (0 : ℝ) < 10000 ^ (i : ℕ) := by positivity
      linarith
    have hmi : Function.Injective m := fun i j h => by
      rcases lt_trichotomy i j with h' | h' | h'
      · exact absurd h (hlt i j h').ne'
      · exact h'
      · exact absurd h (hlt j i h').ne
    refine ⟨Finset.univ.image fun i => (m i / 2, m i / 2), ?_, fun p hp => ?_⟩
    · rw [Finset.card_image_of_injective _ fun i j h => hmi (by simpa using congrArg Prod.fst h)]; simp
    · obtain ⟨i, -, rfl⟩ := Finset.mem_image.mp hp
      refine peak_of_line (manyGaps_legal J) hsame hmove (hmpos i) ?_
      filter_upwards [hpeak i, lt_mem_nhds (hmpos i)] with s hs hs0 hne
      rw [line_eq J hs0, line_eq J (hmpos i)]
      exact exp_lt_exp.mpr (hs hne)

end Surpyval.MultistateTwoWay

#print axioms Surpyval.MultistateTwoWay.two_way_many_peaks
