import SurpyvalProofs.DirectMomentsRoots
import SurpyvalProofs.DirectMomentsOthers

/-!
# A fit by moments, without an offset

Theorem 4 of other_measures.rst: the equations of the mean and the variance of a sample have exactly one solution. That
each family has one member with a mean `m` and a variance `v` is Theorem 7 of direct_moments_and_spacings.rst; here are
the moments that a sample can have.
-/

open Real MeasureTheory Set ProbabilityTheory
open Surpyval.DirectMomentsWeibull (units mean var)
open Surpyval.DirectMomentsLaws Surpyval.DirectMomentsOne Surpyval.DirectMomentsOthers Surpyval.DirectMomentsRoots
open Surpyval.DirectSpacingsFit

namespace Surpyval.OtherMeasuresMoments

variable {ι : Type*} {S : Finset ι} {n x : ι → ℝ}

/-- Two units of the sample have different ages. -/
def Differ (S : Finset ι) (x : ι → ℝ) : Prop := ∃ i ∈ S, ∃ j ∈ S, x i ≠ x j

lemma units_pos (hn : ∀ i ∈ S, 0 < n i) (hS : S.Nonempty) : 0 < units S n := Finset.sum_pos hn hS

lemma mean_pos (hn : ∀ i ∈ S, 0 < n i) (hS : S.Nonempty) (hx : ∀ i ∈ S, 0 < x i) : 0 < mean S n x :=
  div_pos (Finset.sum_pos (fun i hi => mul_pos (hn i hi) (hx i hi)) hS) (units_pos hn hS)

lemma Differ.nonempty (h : Differ S x) : S.Nonempty := by obtain ⟨i, hi, -⟩ := h; exact ⟨i, hi⟩

/-- A sample whose ages are not all the same has a variance above 0. -/
lemma var_pos (hn : ∀ i ∈ S, 0 < n i) (h : Differ S x) : 0 < var S n x := by
  refine div_pos ?_ (units_pos hn h.nonempty)
  obtain ⟨i, hi, j, hj, hne⟩ := h
  have t : ∀ k ∈ S, 0 ≤ n k * (x k - mean S n x) ^ 2 := fun k hk => mul_nonneg (hn k hk).le (sq_nonneg _)
  by_cases hm : x i = mean S n x
  · exact Finset.sum_pos' t ⟨j, hj, mul_pos (hn j hj) (by have : x j - mean S n x ≠ 0 := fun e => hne (by linarith); positivity)⟩
  · exact Finset.sum_pos' t ⟨i, hi, mul_pos (hn i hi) (by have : x i - mean S n x ≠ 0 := sub_ne_zero.2 hm; positivity)⟩

/-- The variance is the mean of the squares less the square of the mean. -/
lemma var_eq (hn : ∀ i ∈ S, 0 < n i) (hS : S.Nonempty) : var S n x = (∑ i ∈ S, n i * x i ^ 2) / units S n - mean S n x ^ 2 := by
  have hN := units_pos hn hS
  have e : ∑ i ∈ S, n i * (x i - mean S n x) ^ 2 = ∑ i ∈ S, n i * x i ^ 2 - 2 * mean S n x * ∑ i ∈ S, n i * x i + mean S n x ^ 2 * units S n := by
    rw [units, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have m : ∑ i ∈ S, n i * x i = mean S n x * units S n := by unfold mean; field_simp
  rw [var, e, m]; field_simp; ring

/-- Ages inside (0, 1) have a mean inside (0, 1) and a variance below `m (1 - m)`. -/
lemma unit_ages (hn : ∀ i ∈ S, 0 < n i) (hS : S.Nonempty) (hx : ∀ i ∈ S, 0 < x i ∧ x i < 1) :
    0 < mean S n x ∧ mean S n x < 1 ∧ var S n x < mean S n x * (1 - mean S n x) := by
  have hN := units_pos hn hS
  refine ⟨mean_pos hn hS fun i hi => (hx i hi).1, ?_, ?_⟩
  · rw [mean, div_lt_one hN, units]
    exact Finset.sum_lt_sum_of_nonempty hS fun i hi => by nlinarith [hn i hi, (hx i hi).2]
  · rw [var_eq hn hS]
    have : (∑ i ∈ S, n i * x i ^ 2) / units S n < mean S n x := by
      rw [mean, div_lt_div_iff_of_pos_right hN]
      exact Finset.sum_lt_sum_of_nonempty hS fun i hi => by
        obtain ⟨h0, h1⟩ := hx i hi
        have := mul_pos (hn i hi) (mul_pos h0 (sub_pos.2 h1))
        nlinarith
    nlinarith

/-- One member with these two moments, among those of the family. -/
def Solved {T : Type*} (P : T → Measure ℝ) (ok : T → Prop) (m v : ℝ) : Prop := ∃! t, ok t ∧ Moments (P t) m v

lemma solved_iff {T : Type*} {P : T → Measure ℝ} {ok : T → Prop} {pairs : ℝ → ℝ → Prop} {found : ℝ → ℝ → T}
    (h : OneMember P ok pairs found) {m v : ℝ} (hv : 0 < v) : Solved P ok m v ↔ pairs m v := by
  obtain ⟨h1, h2⟩ := h m v hv
  constructor
  · rintro ⟨t, ht, -⟩; exact h1.1 ⟨t, ht⟩
  · intro hp
    obtain ⟨a, b, c⟩ := h2 hp
    exact ⟨found m v, ⟨a, b⟩, fun t ht => c t ht.1 ht.2⟩

/-- **Theorem 4** of other_measures.rst, 1. A Normal, Logistic, Gumbel, GumbelLEV and Uniform: any ages that are not all the same have one
member with their mean and their variance. -/
theorem moments_place_spread (hn : ∀ i ∈ S, 0 < n i) (h : Differ S x) :
    Solved (fun t : ℝ × ℝ => law DirectSpacingsFit.Normal t.1 t.2) (fun t => 0 < t.2) (mean S n x) (var S n x) ∧
    Solved (fun t : ℝ × ℝ => law Logistic t.1 t.2) (fun t => 0 < t.2) (mean S n x) (var S n x) ∧
    Solved (fun t : ℝ × ℝ => law Gumbel t.1 t.2) (fun t => 0 < t.2) (mean S n x) (var S n x) ∧
    Solved (fun t : ℝ × ℝ => law GumbelLEV t.1 t.2) (fun t => 0 < t.2) (mean S n x) (var S n x) ∧
    Solved (fun t : ℝ × ℝ => dens (Ioc t.1 t.2) fun _ => 1 / (t.2 - t.1)) (fun t => t.1 < t.2) (mean S n x) (var S n x) := by
  have hv := var_pos hn h
  exact ⟨(solved_iff normal_one_member hv).2 trivial, (solved_iff logistic_one_member hv).2 trivial, (solved_iff gumbel_one_member hv).2 trivial,
    (solved_iff gumbel_lev_one_member hv).2 trivial, (solved_iff uniform_one_member hv).2 trivial⟩

/-- **Theorem 4** of other_measures.rst, 2 and 3. A Gamma, InverseGaussian, Weibull and LogLogistic: any ages above 0 that are not all the same. -/
theorem moments_life (hn : ∀ i ∈ S, 0 < n i) (hx : ∀ i ∈ S, 0 < x i) (h : Differ S x) :
    Solved (fun t : ℝ × ℝ => dens (Ioi 0) (gammaDf t.1 t.2)) (fun t => 0 < t.1 ∧ 0 < t.2) (mean S n x) (var S n x) ∧
    Solved (fun t : ℝ × ℝ => dens (Ioi 0) (inverseGaussianDf t.1 t.2)) (fun t => 0 < t.1 ∧ 0 < t.2) (mean S n x) (var S n x) ∧
    Solved (fun t : ℝ × ℝ => law Weibull (log t.1) (1 / t.2)) (fun t => 0 < t.1 ∧ 0 < t.2) (mean S n x) (var S n x) ∧
    Solved (fun t : ℝ × ℝ => law LogLogistic (log t.1) (1 / t.2)) (fun t => 0 < t.1 ∧ 0 < t.2) (mean S n x) (var S n x) := by
  have hv := var_pos hn h
  have hm := mean_pos hn h.nonempty hx
  exact ⟨(solved_iff gamma_one_member hv).2 hm, (solved_iff inverse_gaussian_one_member hv).2 hm, (solved_iff weibull_one_member hv).2 hm,
    (solved_iff loglogistic_one_member hv).2 hm⟩

/-- **Theorem 4** of other_measures.rst, 2, for the LogNormal, whose equations are of the log of the age: one member's log has the mean and the variance of the logs. -/
theorem moments_lognormal (hn : ∀ i ∈ S, 0 < n i) (hx : ∀ i ∈ S, 0 < x i) (h : Differ S x) :
    Solved (fun t : ℝ × ℝ => (law LogNormal t.1 t.2).map log) (fun t => 0 < t.2) (mean S n fun i => log (x i)) (var S n fun i => log (x i)) := by
  have hv : 0 < var S n fun i => log (x i) := by
    obtain ⟨i, hi, j, hj, hne⟩ := h
    exact var_pos hn ⟨i, hi, j, hj, fun e => hne (log_injOn_pos (hx i hi) (hx j hj) e)⟩
  have e : (fun t : ℝ × ℝ => (law LogNormal t.1 t.2).map log) = fun t : ℝ × ℝ => law DirectSpacingsFit.Normal t.1 t.2 := by
    funext t
    unfold law
    rw [Measure.map_map measurable_log (by simp only [LogNormal, if_true]; fun_prop)]
    simp only [LogNormal, DirectSpacingsFit.Normal, if_true, Bool.false_eq_true, if_false]
    congr 1
    funext w
    simp only [Function.comp, log_exp]
  rw [e]
  exact (solved_iff normal_one_member hv).2 trivial

/-- **Theorem 4** of other_measures.rst, 2, for the Beta: any ages inside (0, 1) that are not all the same. -/
theorem moments_beta (hn : ∀ i ∈ S, 0 < n i) (hx : ∀ i ∈ S, 0 < x i ∧ x i < 1) (h : Differ S x) :
    Solved (fun t : ℝ × ℝ => dens (Ioo 0 1) (betaDf t.1 t.2)) (fun t => 0 < t.1 ∧ 0 < t.2) (mean S n x) (var S n x) :=
  (solved_iff beta_one_member (var_pos hn h)).2 (unit_ages hn h.nonempty hx)

/-- **Theorem 4** of other_measures.rst for the BirnbaumSaunders: one solution if the variance is below 5 times the square of the mean, and none otherwise; and with six
units or fewer it always is. -/
theorem moments_birnbaum_saunders (hn : ∀ i ∈ S, 1 ≤ n i) (hx : ∀ i ∈ S, 0 < x i) (h : Differ S x) :
    (Solved (fun t : ℝ × ℝ => birnbaumSaunders t.1 t.2) (fun t => 0 < t.1 ∧ 0 < t.2) (mean S n x) (var S n x) ↔ var S n x < 5 * mean S n x ^ 2) ∧
    ((∃ t : ℝ × ℝ, (0 < t.1 ∧ 0 < t.2) ∧ Moments (birnbaumSaunders t.1 t.2) (mean S n x) (var S n x)) ↔ var S n x < 5 * mean S n x ^ 2) ∧
    (units S n ≤ 6 → var S n x < 5 * mean S n x ^ 2) := by
  have hn0 : ∀ i ∈ S, 0 < n i := fun i hi => one_pos.trans_le (hn i hi)
  have hv := var_pos hn0 h
  have hm := mean_pos hn0 h.nonempty hx
  have e : (0 < mean S n x ∧ var S n x / mean S n x ^ 2 < 5) ↔ var S n x < 5 * mean S n x ^ 2 := by
    rw [div_lt_iff₀ (by positivity)]; exact ⟨fun h => h.2, fun h => ⟨hm, h⟩⟩
  refine ⟨(solved_iff birnbaum_saunders_one_member hv).trans e, (birnbaum_saunders_one_member _ _ hv).1.trans e, fun h6 => ?_⟩
  have hN : 2 ≤ units S n := by
    classical
    obtain ⟨i, hi, j, hj, hne⟩ := h
    have hij : i ≠ j := fun e => hne (by rw [e])
    have : ∑ k ∈ ({i, j} : Finset ι), n k ≤ ∑ k ∈ S, n k :=
      Finset.sum_le_sum_of_subset_of_nonneg (by intro k hk; rcases Finset.mem_insert.1 hk with rfl | hk; exacts [hi, Finset.mem_singleton.1 hk ▸ hj])
        fun k hk _ => (hn0 k hk).le
    rw [Finset.sum_pair hij] at this
    have a := hn i hi; have b := hn j hj
    unfold units; linarith
  have := (DirectMomentsWeibull.sample_moments_bound S n x hn hN hx).1
  rw [div_lt_iff₀ (by positivity)] at this
  nlinarith [sq_nonneg (mean S n x)]

/-- **Theorem 4** of other_measures.rst for the Exponential and the Rayleigh: on any ages above 0, also if they are all the same, one member has their mean. -/
theorem moments_one_number (hn : ∀ i ∈ S, 0 < n i) (hS : S.Nonempty) (hx : ∀ i ∈ S, 0 < x i) :
    (∃! b, 0 < b ∧ ∫ y, y ∂(dens (Ioi 0) (exponentialDf b)) = mean S n x) ∧ ∃! s, 0 < s ∧ ∫ y, y ∂(rayleigh s) = mean S n x := by
  have hm := mean_pos hn hS hx
  constructor
  · have e : ∀ b, 0 < b → ∫ y, y ∂(dens (Ioi 0) (exponentialDf b)) = 1 / b := fun b hb => by
      have : exponentialDf b = gammaDf 1 b := by funext x; simp [exponentialDf, gammaDf]
      rw [this]; exact (gamma_moments one_pos hb).mean
    refine ⟨1 / mean S n x, ⟨by positivity, by rw [e _ (by positivity), one_div_one_div]⟩, ?_⟩
    rintro b ⟨hb, h⟩
    rw [e b hb] at h; rw [← h, one_div_one_div]
  · have e : ∀ s, 0 < s → ∫ y, y ∂(rayleigh s) = √(π / 2) * s := fun s hs => by
      have h := (weibull_moments (alpha := √2 * s) (beta := 2) (by positivity) two_pos).mean
      rw [rayleigh, h]
      have g1 : Gamma (1 + 1 / 2) = √π / 2 := by
        rw [add_comm, Gamma_add_one (by norm_num), Gamma_one_half_eq]; ring
      rw [g1, sqrt_div pi_pos.le]
      have : √2 * √2 = 2 := mul_self_sqrt two_pos.le
      have p2 : 0 < √2 := by positivity
      field_simp; nlinarith
    have hq : 0 < √(π / 2) := sqrt_pos.2 (by have := pi_pos; positivity)
    refine ⟨mean S n x / √(π / 2), ⟨by positivity, by rw [e _ (by positivity)]; field_simp⟩, ?_⟩
    rintro s ⟨hs, h⟩
    rw [e s hs] at h; rw [← h]; field_simp

end Surpyval.OtherMeasuresMoments

#print axioms Surpyval.OtherMeasuresMoments.moments_place_spread
#print axioms Surpyval.OtherMeasuresMoments.moments_life
#print axioms Surpyval.OtherMeasuresMoments.moments_lognormal
#print axioms Surpyval.OtherMeasuresMoments.moments_beta
#print axioms Surpyval.OtherMeasuresMoments.moments_birnbaum_saunders
#print axioms Surpyval.OtherMeasuresMoments.moments_one_number
