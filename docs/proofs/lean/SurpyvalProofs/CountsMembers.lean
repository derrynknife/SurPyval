import SurpyvalProofs.CountsLaws
import SurpyvalProofs.CountsPoisson

/-!
# The members of the NegativeBinomial and the BetaGeometric, and their ways to `N_w`

For Theorems 2, 3, 6 and 7 of `docs/proofs/counts.rst`.

* `negBin_law`, `betaGeo_law`: every count has a chance above 0, and they add up to 1. The parameters are `r > 0`, `0 < p < 1`; and `0 < pi < 1`, `theta > 0`.
* `chance_before_negBin`, `chance_before_betaGeo`: the chance to fail within the first `x` trials.
* `negBin_to_neverOr`, `betaGeo_to_neverOr`: along `p → 0` with `p ^ r = 1 - w`, and along `theta → ∞` with `pi = 1 - w`, the chance of every count tends to that under `N_w`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsMembers

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws

/-- The parameters of the NegativeBinomial, `(r, p)`. -/
def NegSet : Set (ℝ × ℝ) := {x | 0 < x.1 ∧ 0 < x.2 ∧ x.2 < 1}

/-- The parameters of the BetaGeometric, `(pi, theta)`. -/
def BetaSet : Set (ℝ × ℝ) := {x | 0 < x.1 ∧ x.1 < 1 ∧ 0 < x.2}

lemma negBin_law {r p : ℝ} (hr : 0 < r) (h0 : 0 < p) (h1 : p < 1) : Law (negBin r p) := by
  have := Climber.law (negBin_climber hr) (log ((1 - p) / p))
  rwa [atOdds_log h0 h1] at this

/-! ## The BetaGeometric -/

variable {pi theta : ℝ}

lemma one_sub_passes (ht : 0 ≤ theta) (j : ℕ) : 1 - passes pi theta j = pi / (1 + j * theta) := by
  have : 0 < 1 + (j:ℝ) * theta := by positivity
  unfold passes; field_simp; ring

lemma passes_pos (h1 : pi < 1) (ht : 0 ≤ theta) (j : ℕ) : 0 < passes pi theta j := by
  have : 0 ≤ (j:ℝ) * theta := by positivity
  exact div_pos (by linarith) (by linarith)

lemma passes_lt_one (h0 : 0 < pi) (ht : 0 ≤ theta) (j : ℕ) : passes pi theta j < 1 := by
  have : 0 < 1 - passes pi theta j := by rw [one_sub_passes ht]; positivity
  linarith

/-- The chance to fail within the first `x` trials. -/
lemma sum_betaGeo (pi theta : ℝ) (x : ℕ) : ∑ y ∈ Finset.range x, betaGeo pi theta y = 1 - ∏ j ∈ Finset.range x, passes pi theta j := by
  induction x with
  | zero => simp
  | succ x ih => rw [Finset.sum_range_succ, ih, Finset.prod_range_succ, betaGeo]; ring

lemma harmonic_far (ht : 0 < theta) : Tendsto (fun x : ℕ => ∑ j ∈ Finset.range x, 1 / (1 + (j:ℝ) * theta)) atTop atTop := by
  have h1 : ¬Summable fun j : ℕ => 1 / (1 + (j:ℝ) * theta) := by
    intro h
    have hc : 0 < 1 + theta := by positivity
    have h2 : Summable fun j : ℕ => 1 / ((j:ℝ) + 1) := by
      refine Summable.of_nonneg_of_le (fun j => by positivity) (fun j => ?_) (h.mul_left (1 + theta))
      rw [mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
      have : 0 ≤ (j:ℝ) := by positivity
      nlinarith
    exact Real.not_summable_one_div_natCast ((summable_nat_add_iff 1).1 (by simpa using h2))
  exact (not_summable_iff_tendsto_nat_atTop_of_nonneg fun j => by positivity).1 h1

lemma never_passes_all (h0 : 0 < pi) (h1 : pi < 1) (ht : 0 < theta) : Tendsto (fun x : ℕ => ∏ j ∈ Finset.range x, passes pi theta j) atTop (𝓝 0) := by
  have h2 : Tendsto (fun x : ℕ => exp (-(pi * ∑ j ∈ Finset.range x, 1 / (1 + (j:ℝ) * theta)))) atTop (𝓝 0) :=
    tendsto_exp_neg_atTop_nhds_zero.comp ((harmonic_far ht).const_mul_atTop h0)
  refine squeeze_zero (fun x => Finset.prod_nonneg fun j _ => (passes_pos h1 ht.le j).le) (fun x => ?_) h2
  rw [Finset.mul_sum, ← Finset.sum_neg_distrib, exp_sum]
  refine Finset.prod_le_prod₀ (fun j _ => (passes_pos h1 ht.le j).le) fun j _ => ?_
  have := one_sub_passes (pi := pi) ht.le j
  have h3 := add_one_le_exp (-(pi * (1 / (1 + (j:ℝ) * theta))))
  rw [mul_one_div] at h3 ⊢
  linarith

lemma betaGeo_pos (h0 : 0 < pi) (h1 : pi < 1) (ht : 0 ≤ theta) (y : ℕ) : 0 < betaGeo pi theta y :=
  mul_pos (Finset.prod_pos fun j _ => passes_pos h1 ht j) (sub_pos.2 (passes_lt_one h0 ht y))

lemma betaGeo_law (h0 : 0 < pi) (h1 : pi < 1) (ht : 0 < theta) : Law (betaGeo pi theta) where
  pos := betaGeo_pos h0 h1 ht.le
  one := by
    rw [hasSum_iff_tendsto_nat_of_nonneg fun y => (betaGeo_pos h0 h1 ht.le y).le]
    simp only [sum_betaGeo]
    simpa using (never_passes_all h0 h1 ht).const_sub 1

/-! ## The ways to `N_w` -/

/-- Along `p → 0` with `p ^ r = 1 - w` the NegativeBinomial tends to `N_w`. -/
lemma negBin_to_neverOr {w : ℝ} (h0 : 0 < w) (h1 : w < 1) :
    (∀ᶠ p in 𝓝[>] (0:ℝ), (log (1 - w) / log p, p) ∈ NegSet) ∧ ∀ y, Tendsto (fun p => negBin (log (1 - w) / log p) p y) (𝓝[>] 0) (𝓝 (neverOr w y)) := by
  have lw : log (1 - w) < 0 := log_neg (by linarith) (by linarith)
  have small : ∀ᶠ p in 𝓝[>] (0:ℝ), p ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT one_pos
  have hr : Tendsto (fun p => log (1 - w) / log p) (𝓝[>] 0) (𝓝 0) := by
    have h := (tendsto_inv_atBot_zero.comp tendsto_log_nhdsGT_zero).const_mul (log (1 - w))
    rw [mul_zero] at h
    exact h
  have hp : Tendsto (fun p : ℝ => p) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  refine ⟨small.mono fun p hp => ⟨div_pos_of_neg_of_neg lw (log_neg hp.1 hp.2), hp.1, hp.2⟩, fun y => ?_⟩
  have front : ∀ᶠ p in 𝓝[>] (0:ℝ), (1 - w) * ∏ j ∈ Finset.range y, ((log (1 - w) / log p + j) * (1 - p) / (j + 1)) = negBin (log (1 - w) / log p) p y := by
    filter_upwards [small] with p hp
    have : p ^ (log (1 - w) / log p) = 1 - w := by
      rw [rpow_def_of_pos hp.1, mul_div_cancel₀ _ (log_neg hp.1 hp.2).ne, exp_log (by linarith)]
    rw [negBin, this]
  refine Tendsto.congr' front ?_
  have h2 : Tendsto (fun p => (1 - w) * ∏ j ∈ Finset.range y, ((log (1 - w) / log p + j) * (1 - p) / (j + 1))) (𝓝[>] 0) (𝓝 ((1 - w) * ∏ j ∈ Finset.range y, ((0 + (j:ℝ)) * (1 - 0) / (j + 1)))) :=
    (tendsto_finsetProd _ fun j _ => ((hr.add_const _).mul (hp.const_sub 1)).div_const _).const_mul _
  convert h2 using 2
  cases y with
  | zero => simp [neverOr]
  | succ y => rw [Finset.prod_range_succ']; simp [neverOr]

/-- Along `theta → ∞` with `pi = 1 - w` the BetaGeometric tends to `N_w`. -/
lemma betaGeo_to_neverOr (w : ℝ) (y : ℕ) : Tendsto (fun theta => betaGeo (1 - w) theta y) atTop (𝓝 (neverOr w y)) := by
  have h1 : ∀ j : ℕ, Tendsto (fun theta => passes (1 - w) theta j) atTop (𝓝 (if j = 0 then w else 1)) := by
    intro j
    rcases Nat.eq_zero_or_pos j with rfl | hj
    · simp [passes]
    · have hj' : (0:ℝ) < j := by exact_mod_cast hj
      have h2 : Tendsto (fun theta : ℝ => 1 + (j:ℝ) * theta) atTop atTop := tendsto_atTop_add_const_left _ _ (tendsto_id.const_mul_atTop hj')
      have h3 := ((tendsto_inv_atTop_zero.comp h2).const_mul (1 - w)).const_sub 1
      rw [mul_zero, sub_zero] at h3
      rw [ite_eq_right hj.ne']
      refine h3.congr' ?_
      filter_upwards [eventually_ge_atTop 0] with t ht
      have := one_sub_passes (pi := 1 - w) ht j
      simp only [Function.comp]
      rw [← div_eq_mul_inv, ← this]; ring
  have h2 := (tendsto_finsetProd (Finset.range y) fun j _ => h1 j).mul ((h1 y).const_sub 1)
  have e : neverOr w y = (∏ c ∈ Finset.range y, if c = 0 then w else 1) * (1 - if y = 0 then w else 1) := by
    cases y <;> simp [neverOr]
  rw [e]; exact h2

end Surpyval.CountsMembers
