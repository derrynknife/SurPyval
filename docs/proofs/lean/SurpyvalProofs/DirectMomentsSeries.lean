import Mathlib
import SurpyvalProofs.DirectMomentsCurve

/-!
# How the Weibull's curve is worked out

`docs/proofs/direct_moments_and_spacings.rst`: `G` as the log of a product whose factors are all above 1, and Lemma 3, its sum by powers with
the values of the zeta function.
-/

open Real Set Filter Topology

namespace Surpyval.DirectMomentsSeries

open Surpyval.DirectMomentsCurve

/-- The log of the factor for `n + 1`. -/
noncomputable def f (t : ℝ) (n : ℕ) : ℝ := 2 * log (1 + t / (n + 1)) - log (1 + 2 * t / (n + 1))

lemma f_eq {t : ℝ} (ht : 0 ≤ t) (n : ℕ) : f t n = log (1 + t ^ 2 / ((n + 1) * (n + 1 + 2 * t))) := by
  have hn : (0 : ℝ) < n + 1 := by positivity
  have h1 : 0 < 1 + t / (n + 1) := by positivity
  have h2 : 0 < 1 + 2 * t / (n + 1) := by positivity
  rw [f, show (2 : ℝ) * log (1 + t / (n + 1)) = log ((1 + t / (n + 1)) ^ 2) by rw [log_pow]; norm_num,
    ← log_div (by positivity) h2.ne']
  congr 1
  field_simp
  ring

lemma f_nonneg {t : ℝ} (ht : 0 ≤ t) (n : ℕ) : 0 ≤ f t n := by
  rw [f_eq ht]; exact log_nonneg (le_add_of_nonneg_right (by positivity))

lemma hasSum_f {t : ℝ} (ht : 0 ≤ t) : HasSum (f t) (G t) := by
  rw [hasSum_iff_tendsto_nat_of_nonneg (f_nonneg ht), ← tendsto_add_atTop_iff_nat 1]
  have h1 := BohrMollerup.tendsto_log_gamma (by positivity : 0 < 1 + 2 * t)
  have h2 := (BohrMollerup.tendsto_log_gamma (by positivity : 0 < 1 + t)).const_mul 2
  have h3 : Tendsto (fun n : ℕ => log ((n : ℝ) / (n + 1))) atTop (𝓝 0) := by
    have := tendsto_natCast_div_add_atTop (1 : ℝ)
    simpa using this.log one_ne_zero
  have h := (h1.sub h2).add h3
  rw [add_zero] at h
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with N hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hf : ∑ m ∈ Finset.range (N + 1), log ((m : ℝ) + 1) = log (N.factorial : ℝ) + log ((N : ℝ) + 1) := by
    rw [← log_mul (by positivity) (by positivity), ← log_prod (fun m _ => by positivity)]
    congr 1
    have := Finset.prod_range_add_one_eq_factorial (N + 1)
    rw [Nat.factorial_succ] at this
    have h' : ((∏ x ∈ Finset.range (N + 1), (x + 1) : ℕ) : ℝ) = (((N + 1) * N.factorial : ℕ) : ℝ) := by rw [this]
    push_cast at h'
    linarith
  have hs : ∀ m : ℕ, f t m = 2 * log (1 + t + m) - log (1 + 2 * t + m) - log ((m : ℝ) + 1) := fun m => by
    have hm : (0 : ℝ) < m + 1 := by positivity
    rw [f, show 1 + t / ((m : ℝ) + 1) = (1 + t + m) / (m + 1) by field_simp; ring,
      show 1 + 2 * t / ((m : ℝ) + 1) = (1 + 2 * t + m) / (m + 1) by field_simp; ring,
      log_div (by positivity) hm.ne', log_div (by positivity) hm.ne']
    ring
  simp only [hs, Finset.sum_sub_distrib, hf, BohrMollerup.logGammaSeq, ← Finset.mul_sum]
  rw [log_div hN'.ne' (by positivity)]
  ring

/-- What direct_moments_and_spacings.rst has as a product: every factor is above 1 and rises with `t`. -/
theorem weibull_moment_product {t : ℝ} (ht : 0 ≤ t) :
    HasProd (fun n : ℕ => 1 + t ^ 2 / (((n : ℝ) + 1) * (n + 1 + 2 * t))) (Gamma (1 + 2 * t) / Gamma (1 + t) ^ 2) := by
  have h := (hasSum_f ht).rexp
  have e : rexp ∘ f t = fun n : ℕ => 1 + t ^ 2 / (((n : ℝ) + 1) * (n + 1 + 2 * t)) := by
    funext n
    rw [Function.comp_apply, f_eq ht, exp_log (by positivity)]
  have g1 := Gamma_pos_of_pos (by positivity : 0 < 1 + 2 * t)
  have g2 := Gamma_pos_of_pos (by positivity : 0 < 1 + t)
  rw [e, G, exp_sub, exp_log g1, show 2 * log (Gamma (1 + t)) = log (Gamma (1 + t) ^ 2) by rw [log_pow]; norm_num,
    exp_log (by positivity)] at h
  exact h

/-! ## The sum by powers -/

/-- `ζ(k) - 1`. -/
noncomputable def z (k : ℕ) : ℝ := (riemannZeta k).re - 1

lemma hasSum_z {k : ℕ} (hk : 2 ≤ k) : HasSum (fun n : ℕ => 1 / ((n : ℝ) + 2) ^ k) (z k) := by
  have hs : Summable fun n : ℕ => 1 / (n : ℝ) ^ k := Real.summable_one_div_nat_pow.2 hk
  have e : (riemannZeta k).re = ∑' n : ℕ, 1 / (n : ℝ) ^ k := by
    have : (∑' n : ℕ, 1 / (n : ℂ) ^ k) = ((∑' n : ℕ, 1 / (n : ℝ) ^ k : ℝ) : ℂ) := by push_cast; rfl
    rw [zeta_nat_eq_tsum_of_gt_one hk, this, Complex.ofReal_re]
  have h := (hasSum_nat_add_iff' 2).2 hs.hasSum
  rw [← e] at h
  have h0 : (0 : ℝ) ^ k = 0 := zero_pow (by omega)
  simpa [Finset.sum_range_succ, h0, z] using h

lemma z_nonneg {k : ℕ} (hk : 2 ≤ k) : 0 ≤ z k := (hasSum_z hk).nonneg fun n => by positivity

lemma z_le {k : ℕ} (hk : 2 ≤ k) : z k ≤ 4 * (2 / 3) * (1 / 2) ^ k := by
  have h2 : z 2 ≤ 2 / 3 := by
    have : z 2 = π ^ 2 / 6 - 1 := by
      have h := (hasSum_nat_add_iff' 2).2 hasSum_zeta_two
      have := (hasSum_z le_rfl).unique (by simpa [Finset.sum_range_succ] using h)
      simpa using this
    rw [this]; nlinarith [pi_lt_d2, pi_pos]
  obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le hk
  have h := hasSum_le (fun n : ℕ => ?_) (hasSum_z hk) ((hasSum_z le_rfl).mul_left ((1 / 2) ^ j))
  · calc z (2 + j) ≤ (1 / 2) ^ j * z 2 := h
      _ ≤ (1 / 2) ^ j * (2 / 3) := by gcongr
      _ = _ := by rw [pow_add]; ring
  · have hn : (2 : ℝ) ≤ n + 2 := by linarith [n.cast_nonneg (α := ℝ)]
    rw [pow_add, one_div_pow, ← one_div_mul_one_div, mul_comm]
    gcongr

/-- The term of the page for the power `k`. -/
noncomputable def term (t : ℝ) (k : ℕ) : ℝ := (-1) ^ k * z k * ((2 ^ k - 2) / k) * t ^ k

lemma term_le {t : ℝ} (ht : 0 ≤ t) {k : ℕ} (hk : 2 ≤ k) : |term t k| ≤ 2 * t ^ k := by
  have hk' : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have h4 : (4 : ℝ) ≤ 2 ^ k := by
    calc (4 : ℝ) = 2 ^ 2 := by norm_num
      _ ≤ 2 ^ k := pow_le_pow_right₀ (by norm_num) hk
  have hz := z_nonneg hk
  have h1 : 0 ≤ ((2 : ℝ) ^ k - 2) / k := div_nonneg (by linarith) (by linarith)
  have : |term t k| = z k * ((2 ^ k - 2) / k) * t ^ k := by
    rw [term, abs_mul, abs_mul, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_of_nonneg hz,
      abs_of_nonneg h1, abs_of_nonneg (pow_nonneg ht k)]
  rw [this]
  gcongr
  calc z k * ((2 ^ k - 2) / k) ≤ 4 * (2 / 3) * (1 / 2) ^ k * (2 ^ k / 2) := by
        gcongr
        · exact z_le hk
        · linarith
    _ = 4 / 3 * ((1 / 2) ^ k * 2 ^ k) := by ring
    _ ≤ 2 := by rw [← mul_pow]; norm_num

/-- One factor by powers, for `n ≥ 2`. -/
lemma hasSum_row {t : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) (n : ℕ) :
    HasSum (fun j : ℕ => (-1) ^ (j + 2) * ((2 ^ (j + 2) - 2) / ((j + 2 : ℕ) : ℝ)) * t ^ (j + 2) * (1 / ((n : ℝ) + 2) ^ (j + 2)))
      (f t (n + 1)) := by
  have hn : (0 : ℝ) < n + 2 := by positivity
  have hn2 : (2 : ℝ) ≤ n + 2 := by linarith [n.cast_nonneg (α := ℝ)]
  have a1 : |-(t / (n + 2))| < 1 := by
    rw [abs_neg, abs_of_nonneg (by positivity), div_lt_one hn]; linarith
  have a2 : |-(2 * t / (n + 2))| < 1 := by
    rw [abs_neg, abs_of_nonneg (by positivity), div_lt_one hn]; linarith
  have h := (hasSum_pow_div_log_of_abs_lt_one a2).sub ((hasSum_pow_div_log_of_abs_lt_one a1).mul_left 2)
  have h' := (hasSum_nat_add_iff' 1).2 h
  have e : -log (1 - -(2 * t / (n + 2))) - 2 * -log (1 - -(t / ((n : ℝ) + 2))) = f t (n + 1) := by
    rw [f]; push_cast
    rw [sub_neg_eq_add, sub_neg_eq_add, show (n : ℝ) + 1 + 1 = n + 2 by ring]; ring
  rw [e] at h'
  have h0 : ∑ i ∈ Finset.range 1, ((-(2 * t / ((n : ℝ) + 2))) ^ (i + 1) / ((i : ℝ) + 1) -
      2 * ((-(t / ((n : ℝ) + 2))) ^ (i + 1) / ((i : ℝ) + 1))) = 0 := by simp; ring
  rw [h0, sub_zero] at h'
  refine h'.congr_fun fun j => ?_
  have hj : ((j : ℝ) + 2) ≠ 0 := by positivity
  rw [neg_pow (2 * t / _), neg_pow (t / _), div_pow, div_pow, mul_pow, show j + 1 + 1 = j + 2 by ring]
  push_cast
  rw [show (j : ℝ) + 1 + 1 = j + 2 by ring]
  field_simp

/-- The term for the factor `n + 2` and the power `j + 2`. -/
noncomputable def F (t : ℝ) (q : ℕ × ℕ) : ℝ :=
  (-1) ^ (q.2 + 2) * ((2 ^ (q.2 + 2) - 2) / ((q.2 + 2 : ℕ) : ℝ)) * t ^ (q.2 + 2) * (1 / ((q.1 : ℝ) + 2) ^ (q.2 + 2))

lemma hasSum_col (t : ℝ) (j : ℕ) : HasSum (fun n => F t (n, j)) (term t (j + 2)) := by
  have h := (hasSum_z (k := j + 2) (by omega)).mul_left
    ((-1) ^ (j + 2) * ((2 ^ (j + 2) - 2) / ((j + 2 : ℕ) : ℝ)) * t ^ (j + 2))
  rw [show (-1) ^ (j + 2) * ((2 ^ (j + 2) - 2) / ((j + 2 : ℕ) : ℝ)) * t ^ (j + 2) * z (j + 2) = term t (j + 2) by
    rw [term]; ring] at h
  exact h

lemma share_nonneg (j : ℕ) : (0 : ℝ) ≤ (2 ^ (j + 2) - 2) / ((j + 2 : ℕ) : ℝ) := by
  refine div_nonneg ?_ (by positivity)
  have : (2 : ℝ) ^ 1 ≤ 2 ^ (j + 2) := pow_le_pow_right₀ (by norm_num) (by omega)
  linarith

lemma norm_F {t : ℝ} (ht : 0 ≤ t) (n j : ℕ) : ‖F t (n, j)‖ =
    (2 ^ (j + 2) - 2) / ((j + 2 : ℕ) : ℝ) * t ^ (j + 2) * (1 / ((n : ℝ) + 2) ^ (j + 2)) := by
  have h0 : 0 ≤ 1 / ((n : ℝ) + 2) ^ (j + 2) := by positivity
  rw [F, norm_eq_abs, abs_mul, abs_mul, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul,
    abs_of_nonneg (share_nonneg j), abs_of_nonneg (pow_nonneg ht _), abs_of_nonneg h0]

lemma tsum_norm_F {t : ℝ} (ht : 0 ≤ t) (j : ℕ) : ∑' n, ‖F t (n, j)‖ ≤ 2 * t ^ (j + 2) := by
  rw [tsum_congr fun n => norm_F ht n j, ((hasSum_z (k := j + 2) (by omega)).mul_left _).tsum_eq]
  refine le_trans (le_of_eq ?_) (term_le ht (k := j + 2) (by omega))
  rw [term, abs_mul, abs_mul, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_of_nonneg (share_nonneg j),
    abs_of_nonneg (pow_nonneg ht _), abs_of_nonneg (z_nonneg (by omega))]
  ring

/-- The sizes of all the terms have a finite sum. -/
lemma summable_swap {t : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) : Summable fun q : ℕ × ℕ => F t q.swap := by
  have hg : Summable fun j : ℕ => 2 * t ^ (j + 2) :=
    ((summable_geometric_of_lt_one ht ht1).mul_left (2 * t ^ 2)).congr fun j => by rw [pow_add]; ring
  refine Summable.of_norm ((summable_prod_of_nonneg fun q => norm_nonneg _).2
    ⟨fun j => (hasSum_col t j).summable.norm, ?_⟩)
  exact .of_nonneg_of_le (fun j => tsum_nonneg fun n => norm_nonneg _) (tsum_norm_F ht) hg

lemma hasSum_term {t : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) :
    HasSum (fun j => term t (j + 2)) (G t - log (1 + t ^ 2 / (1 + 2 * t))) := by
  have hs := summable_swap ht ht1
  have hF : Summable (F t) := (Equiv.prodComm ℕ ℕ).summable_iff.1 hs
  have h1 := (hasSum_nat_add_iff' 1).2 (hasSum_f ht)
  have e0 : ∑ i ∈ Finset.range 1, f t i = log (1 + t ^ 2 / (1 + 2 * t)) := by
    rw [Finset.sum_range_one, f_eq ht]; simp
  rw [e0] at h1
  have h2 : ∑' q, F t q = G t - log (1 + t ^ 2 / (1 + 2 * t)) :=
    (hF.hasSum.prod_fiberwise (g := fun n => f t (n + 1)) (hasSum_row ht ht1)).unique h1
  have h3 : ∑' q : ℕ × ℕ, F t q.swap = ∑' q, F t q := (Equiv.prodComm ℕ ℕ).tsum_eq (F t)
  rw [← h2, ← h3]
  exact hs.hasSum.prod_fiberwise (g := fun j => term t (j + 2)) (hasSum_col t)

lemma rest_le {t : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) {K : ℕ} (hK : 1 ≤ K) :
    |G t - log (1 + t ^ 2 / (1 + 2 * t)) - ∑ k ∈ Finset.Icc 2 K, term t k| ≤ 2 * t ^ (K + 1) / (1 - t) := by
  have e : ∑ k ∈ Finset.Icc 2 K, term t k = ∑ j ∈ Finset.range (K - 1), term t (j + 2) := by
    rw [Finset.range_eq_Ico, Finset.sum_Ico_add' (fun k => term t k) 0 (K - 1) 2]
    refine Finset.sum_congr ?_ fun k _ => rfl
    ext k; simp only [Finset.mem_Icc, Finset.mem_Ico]; omega
  have hr := (hasSum_nat_add_iff' (K - 1)).2 (hasSum_term ht ht1)
  have hg : HasSum (fun j : ℕ => 2 * t ^ (K + 1) * t ^ j) (2 * t ^ (K + 1) * (1 - t)⁻¹) :=
    (hasSum_geometric_of_lt_one ht ht1).mul_left _
  have hb : ∀ j, ‖term t (j + (K - 1) + 2)‖ ≤ 2 * t ^ (K + 1) * t ^ j := fun j => by
    refine (term_le ht (by omega)).trans (le_of_eq ?_)
    rw [show j + (K - 1) + 2 = (K + 1) + j by omega, pow_add]; ring
  have h := hr.norm_le_of_bounded hg hb
  rw [e]
  rwa [norm_eq_abs, ← div_eq_mul_inv] at h

/-- **Lemma 3** of direct_moments_and_spacings.rst. For `0 ≤ t < 1` the curve is the log of its first factor and this sum over the powers
`k = j + 2` from 2 on; and after the term `K` the rest is at most `2 t^(K + 1) / (1 - t)` in size. -/
theorem weibull_moment_series {t : ℝ} (ht : 0 ≤ t) (ht1 : t < 1) :
    HasSum (fun j : ℕ => (-1) ^ (j + 2) * ((riemannZeta ((j + 2 : ℕ) : ℂ)).re - 1) *
      ((2 ^ (j + 2) - 2) / ((j + 2 : ℕ) : ℝ)) * t ^ (j + 2)) (G t - log (1 + t ^ 2 / (1 + 2 * t))) ∧
    ∀ K : ℕ, 1 ≤ K → |G t - log (1 + t ^ 2 / (1 + 2 * t)) - ∑ k ∈ Finset.Icc (2 : ℕ) K,
      (-1) ^ k * ((riemannZeta (k : ℂ)).re - 1) * ((2 ^ k - 2) / (k : ℝ)) * t ^ k| ≤ 2 * t ^ (K + 1) / (1 - t) :=
  ⟨hasSum_term ht ht1, fun _ hK => rest_le ht ht1 hK⟩

end Surpyval.DirectMomentsSeries

#print axioms Surpyval.DirectMomentsSeries.weibull_moment_product
#print axioms Surpyval.DirectMomentsSeries.weibull_moment_series
