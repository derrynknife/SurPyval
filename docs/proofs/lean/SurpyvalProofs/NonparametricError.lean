import SurpyvalProofs.NonparametricErrorLimit
import SurpyvalProofs.NonparametricFollowed
import SurpyvalProofs.KaplanMeier

/-!
# The squared error where every unit is followed to its failure

Theorem 42 of `docs/proofs/nonparametric.rst`, for `n` independent lives with the same continuous distribution: Fleming and
Harrington's estimate and Kaplan and Meier's, their mean squared errors over the whole curve and, with many units, at one age, and the
best estimate that depends on the number left alone.
-/

open MeasureTheory ProbabilityTheory Set Filter Topology Real

namespace Surpyval.NonparametricError

open Surpyval.NP NonparametricSample NonparametricFollowed NonparametricErrorSums NonparametricErrorFH NonparametricErrorLimit

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {μ : Measure ℝ} {n : ℕ} {X : Fin n → Ω → ℝ}

/-- How many units are left after the age `t`. -/
noncomputable def leftAt (x : Fin n → ℝ) (t : ℝ) : ℕ := (within (Ioi t) x).card

/-! ## What the estimates are -/

section Estimates

variable {x : Fin n → ℝ}

lemma rowsOf_legal (x : Fin n → ℝ) (j : Fin n) : (rowsOf x j).Legal := ⟨one_pos, bot_le, fun _ => WithBot.bot_lt_coe _⟩

/-- The first units to fail, until `t`: those before place `n - leftAt x t` in the order. -/
lemma ith_le_iff (x : Fin n → ℝ) (t : ℝ) (k : Fin n) : ith x k ≤ t ↔ (k : ℕ) < n - leftAt x t := by
  classical
  -- `t` is at least the age of `k` exactly if at most `n - k - 1` are left
  have mono : Monotone (ith x) := Tuple.monotone_sort x
  have e : leftAt x t = (Finset.univ.filter fun k => t < ith x k).card := by
    refine (Finset.card_bij (fun k _ => Tuple.sort x k) (fun k hk => ?_) (fun a _ b _ h => (Tuple.sort x).injective h) fun j hj => ?_).symm
    · have := (Finset.mem_filter.1 hk).2; exact Finset.mem_filter.2 ⟨Finset.mem_univ _, this⟩
    · refine ⟨(Tuple.sort x).symm j, Finset.mem_filter.2 ⟨Finset.mem_univ _, ?_⟩, by simp⟩
      have := (Finset.mem_filter.1 hj).2; simpa [ith] using this
  have hk := k.2
  constructor
  · intro h
    have : (Finset.univ.filter fun k => t < ith x k) ⊆ Finset.Ioi k := fun l hl => by
      rw [Finset.mem_Ioi]; by_contra hlk
      exact absurd ((Finset.mem_filter.1 hl).2) (not_lt.2 ((mono (not_lt.1 hlk)).trans h))
    have := Finset.card_le_card this
    rw [← e, Fin.card_Ioi] at this; omega
  · intro h
    by_contra hno
    have : Finset.Ici k ⊆ Finset.univ.filter fun k => t < ith x k := fun l hl =>
      Finset.mem_filter.2 ⟨Finset.mem_univ l, (not_le.1 hno).trans_le (mono (Finset.mem_Ici.1 hl))⟩
    have := Finset.card_le_card this
    rw [← e, Fin.card_Ici] at this; omega

lemma leftAt_le (x : Fin n → ℝ) (t : ℝ) : leftAt x t ≤ n := (Finset.card_le_univ _).trans (by rw [Fintype.card_fin])

/-- With all ages different: the failure ages until `t` are those of the first `n - leftAt x t` units. -/
lemma failTimes_until (hx : Function.Injective x) (t : ℝ) (g : ℝ → ℝ) (f : ℕ → ℝ) (hg : ∀ k : Fin n, g (ith x k) = f k) :
    (∑ s ∈ (failTimes (rowsOf x)).filter (· ≤ t), g s = ∑ k ∈ Finset.range (n - leftAt x t), f k) ∧
      ∏ s ∈ (failTimes (rowsOf x)).filter (· ≤ t), g s = ∏ k ∈ Finset.range (n - leftAt x t), f k := by
  classical
  have mono : StrictMono (ith x) := (Tuple.monotone_sort x).strictMono_of_injective (hx.comp (Tuple.sort x).injective)
  have e : (failTimes (rowsOf x)).filter (· ≤ t) = (Finset.univ.filter fun k : Fin n => (k : ℕ) < n - leftAt x t).image (ith x) := by
    ext s
    simp only [Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨hs, hst⟩
      obtain ⟨j, rfl⟩ : ∃ j, x j = s := by simpa [failTimes, rowsOf] using hs
      have : ith x ((Tuple.sort x).symm j) = x j := by simp [ith]
      exact ⟨(Tuple.sort x).symm j, (ith_le_iff x t _).1 (by rw [this]; exact hst), this⟩
    · rintro ⟨k, hk, rfl⟩
      exact ⟨by simp [failTimes, rowsOf, ith], (ith_le_iff x t k).2 hk⟩
  have inj : ∀ a ∈ (Finset.univ.filter fun k : Fin n => (k : ℕ) < n - leftAt x t), ∀ b ∈ (Finset.univ.filter fun k : Fin n => (k : ℕ) < n - leftAt x t), ith x a = ith x b → a = b :=
    fun a _ b _ h => mono.injective h
  have bij : ∀ k ∈ Finset.range (n - leftAt x t), ∃ l : Fin n, l ∈ (Finset.univ.filter fun k : Fin n => (k : ℕ) < n - leftAt x t) ∧ (l : ℕ) = k := fun k hk => by
    have := Finset.mem_range.1 hk
    exact ⟨⟨k, by omega⟩, Finset.mem_filter.2 ⟨Finset.mem_univ _, this⟩, rfl⟩
  rw [e, Finset.sum_image inj, Finset.prod_image inj]
  constructor
  · exact Finset.sum_bij (fun (k : Fin n) _ => (k : ℕ)) (fun k hk => Finset.mem_range.2 (Finset.mem_filter.1 hk).2) (fun a _ b _ h => Fin.ext h)
      (fun k hk => by obtain ⟨l, h1, h2⟩ := bij k hk; exact ⟨l, h1, h2⟩) fun k _ => hg k
  · exact Finset.prod_bij (fun (k : Fin n) _ => (k : ℕ)) (fun k hk => Finset.mem_range.2 (Finset.mem_filter.1 hk).2) (fun a _ b _ h => Fin.ext h)
      (fun k hk => by obtain ⟨l, h1, h2⟩ := bij k hk; exact ⟨l, h1, h2⟩) fun k _ => hg k

/-- "At an age at which `k` of the units are left" Kaplan and Meier's estimate is `k / n` ... -/
theorem kaplan_meier_left (h0 : 0 < n) (hx : Function.Injective x) (t : ℝ) : kaplanMeier (rowsOf x) t = (leftAt x t : ℝ) / n := by
  obtain ⟨-, h⟩ := failTimes_until hx t (fun s => 1 - kmShare (rowsOf x) s) (fun k => 1 - 1 / ((n : ℝ) - k)) fun k => by
    rw [kmShare, deaths_ith hx, atRisk_ith hx]
  rw [kaplanMeier, curve, h]
  have hL := leftAt_le x t
  have n0 : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 h0).ne'
  have s : ∀ m : ℕ, m ≤ n → ∏ k ∈ Finset.range m, (1 - 1 / ((n : ℝ) - k)) = (n - m) / n := fun m hm => by
    induction m with
    | zero => simp [n0]
    | succ m ih =>
      have hlt : (m : ℝ) < n := Nat.cast_lt.2 (by omega)
      have : (n : ℝ) - m ≠ 0 := by linarith
      rw [Finset.prod_range_succ, ih (by omega)]; push_cast; field_simp; ring
  rw [s _ (Nat.sub_le _ _), Nat.cast_sub hL]; ring

/-- ... and Fleming and Harrington's `c_k = exp (H_k - H_n)`. -/
theorem fleming_harrington_left (hx : Function.Injective x) (t : ℝ) : flemingHarrington (rowsOf x) (fun _ => 1) t = left n (leftAt x t) := by
  obtain ⟨h, -⟩ := failTimes_until hx t (fun s => ∑ l ∈ Finset.range 1, 1 / (atRisk (rowsOf x) s - (l : ℝ))) (fun k => 1 / ((n : ℝ) - k)) fun k => by
    rw [Finset.sum_range_one, atRisk_ith hx]; simp
  rw [flemingHarrington, h, left]
  congr 1
  have hL := leftAt_le x t
  have s : ∀ m : ℕ, m ≤ n → ∑ k ∈ Finset.range m, 1 / ((n : ℝ) - k) = harm n - harm (n - m) := fun m hm => by
    induction m with
    | zero => simp
    | succ m ih =>
      have e : n - m = (n - (m + 1)) + 1 := by omega
      rw [Finset.sum_range_succ, ih (by omega), e, show harm (n - (m + 1) + 1) = harm (n - (m + 1)) + 1 / (((n - (m + 1) : ℕ) : ℝ) + 1) from Finset.sum_range_succ _ _, Nat.cast_sub hm]
      push_cast; rw [show (n : ℝ) - (m + 1) + 1 = n - m by ring]; ring
  rw [s _ (Nat.sub_le _ _), Nat.sub_sub_self hL]; ring

end Estimates

/-! ## The mean over the lives -/

lemma measurable_leftAt (hX : ∀ j, Measurable (X j)) : Measurable fun q : Ω × ℝ => leftAt (fun j => X j q.1) q.2 := by
  classical
  have e : (fun q : Ω × ℝ => leftAt (fun j => X j q.1) q.2) = fun q => ∑ j : Fin n, if q.2 < X j q.1 then 1 else 0 := by
    funext q; rw [leftAt, within, Finset.card_filter]; rfl
  rw [e]
  exact Finset.measurable_fun_sum _ fun j _ => Measurable.ite (measurableSet_lt measurable_snd ((hX j).comp measurable_fst)) measurable_const measurable_const

/-- At one age: the mean over the number left, which is binomial. -/
lemma mean_at (h : Lives P μ X) (a : ℕ → ℝ) (t : ℝ) : ∫ ω, (a (leftAt (fun j => X j ω) t) - rel μ t) ^ 2 ∂P = mean n (rel μ t) fun k => (a k - rel μ t) ^ 2 :=
  (mean_count h measurableSet_Ioi fun k => (a k - rel μ t) ^ 2).2

/-- **What the integral is**: the mean over the lives of the squared error of an estimate that says `a k` while `k` units are left, over the
whole curve, is `meanError n a`. -/
lemma mean_integral (h : Lives P μ X) (a : ℕ → ℝ) : ∫ ω, ∫ t, (a (leftAt (fun j => X j ω) t) - rel μ t) ^ 2 ∂μ ∂P = meanError n a := by
  have hP := h.prob; have hμ := h.law_prob
  have c := rel_continuous hμ h.smooth
  -- bounded, so the two means can change places
  obtain ⟨B, hB⟩ : ∃ B, ∀ k ≤ n, |a k| ≤ B := ⟨∑ k ∈ Finset.range (n + 1), |a k|, fun k hk => Finset.single_le_sum (f := fun k => |a k|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 (by omega))⟩
  have meas : Measurable fun q : Ω × ℝ => (a (leftAt (fun j => X j q.1) q.2) - rel μ q.2) ^ 2 :=
    (((measurable_from_top (f := a)).comp (measurable_leftAt h.measurable)).sub (c.measurable.comp measurable_snd)).pow_const 2
  have int : Integrable (fun q : Ω × ℝ => (a (leftAt (fun j => X j q.1) q.2) - rel μ q.2) ^ 2) (P.prod μ) := by
    refine Integrable.of_bound meas.aestronglyMeasurable ((B + 1) ^ 2) (Eventually.of_forall fun q => ?_)
    rw [norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← sq_abs]
    refine pow_le_pow_left₀ (abs_nonneg _) ?_ 2
    have h1 := hB _ (leftAt_le (fun j => X j q.1) q.2)
    have h2 := rel_mem hμ q.2
    refine (abs_sub _ _).trans (add_le_add h1 ?_)
    rw [abs_of_nonneg h2.1]; exact h2.2
  rw [integral_integral_swap (f := fun ω t => (a (leftAt (fun j => X j ω) t) - rel μ t) ^ 2) int]
  simp only [mean_at h a]
  -- the reliability at a random age is uniform
  have cont : Continuous fun s : ℝ => mean n s fun k => (a k - s) ^ 2 := by
    unfold mean; exact continuous_finsetSum _ fun k _ => (continuous_binom n k).mul (by fun_prop)
  have := integral_map (μ := μ) c.aemeasurable (f := fun s => mean n s fun k => (a k - s) ^ 2) cont.aestronglyMeasurable
  rw [← this, rel_uniform hμ h.smooth, meanError, intervalIntegral.integral_of_le zero_le_one, integral_Icc_eq_integral_Ioc]; rfl

/-! ## Theorem 42 -/

/-- **Theorem 42 (a)** of nonparametric.rst. Over the whole curve, for every number of units, the mean of the integral of the squared error
is `1 / (6 n)` for Kaplan and Meier's estimate, and less for Fleming and Harrington's, by more than `0.82 / (6 n (2 n + 1))`. -/
theorem fleming_harrington_error (h : Lives P μ X) (hn : 0 < n) :
    ∫ ω, ∫ t, (kaplanMeier (rowsOf fun j => X j ω) t - rel μ t) ^ 2 ∂μ ∂P = 1 / (6 * n) ∧
      ∫ ω, ∫ t, (flemingHarrington (rowsOf fun j => X j ω) (fun _ => 1) t - rel μ t) ^ 2 ∂μ ∂P < 1 / (6 * n) - 0.82 / (6 * n * (2 * n + 1)) := by
  have e1 : ∫ ω, ∫ t, (kaplanMeier (rowsOf fun j => X j ω) t - rel μ t) ^ 2 ∂μ ∂P = meanError n fun k => (k : ℝ) / n := by
    rw [← mean_integral h]
    refine integral_congr_ae ?_
    filter_upwards [ae_injective h] with ω hω
    simp only [kaplan_meier_left hn hω]
  have e2 : ∫ ω, ∫ t, (flemingHarrington (rowsOf fun j => X j ω) (fun _ => 1) t - rel μ t) ^ 2 ∂μ ∂P = meanError n (left n) := by
    rw [← mean_integral h]
    refine integral_congr_ae ?_
    filter_upwards [ae_injective h] with ω hω
    simp only [fleming_harrington_left hω]
  rw [e1, e2]; exact ⟨meanError_km hn, meanError_fh hn⟩

/-- **Theorem 42 (b)** of nonparametric.rst. At an age with the reliability `0 < s < 1`, with more and more units (each number of units with
lives of its own): `n^2` times the mean squared error of Fleming and Harrington's estimate less that of Kaplan and Meier's goes to
`(1 - s) (1 - 5 s) / 4`. -/
theorem error_difference_limit {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)} {X : ∀ n, Fin n → Ω n → ℝ} (h : ∀ n, Lives (P n) μ (X n)) {t : ℝ}
    (h0 : 0 < rel μ t) (h1 : rel μ t < 1) :
    Tendsto (fun n : ℕ => (n : ℝ) ^ 2 * (∫ ω, (flemingHarrington (rowsOf fun j => X n j ω) (fun _ => 1) t - rel μ t) ^ 2 ∂(P n) -
      ∫ ω, (kaplanMeier (rowsOf fun j => X n j ω) t - rel μ t) ^ 2 ∂(P n))) atTop (𝓝 (1 / 4 * (1 - rel μ t) * (1 - 5 * rel μ t))) := by
  refine (error_limit h0 h1).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have e1 : ∫ ω, (kaplanMeier (rowsOf fun j => X n j ω) t - rel μ t) ^ 2 ∂(P n) = mean n (rel μ t) fun k => ((k : ℝ) / n - rel μ t) ^ 2 := by
    rw [← mean_at (h n) fun k => (k : ℝ) / n]
    refine integral_congr_ae ?_
    filter_upwards [ae_injective (h n)] with ω hω
    simp only [kaplan_meier_left hn hω]
  have e2 : ∫ ω, (flemingHarrington (rowsOf fun j => X n j ω) (fun _ => 1) t - rel μ t) ^ 2 ∂(P n) = mean n (rel μ t) fun k => (left n k - rel μ t) ^ 2 := by
    rw [← mean_at (h n) (left n)]
    refine integral_congr_ae ?_
    filter_upwards [ae_injective (h n)] with ω hω
    simp only [fleming_harrington_left hω]
  rw [e1, e2]

/-- **Theorem 42 (c)** of nonparametric.rst. Of all estimates that depend on the number left, `k`, alone, `(k + 1) / (n + 2)` has the smallest
mean of the integral in (a), `1 / (6 (n + 2))`; and it is the only one. -/
theorem best_by_number_left (h : Lives P μ X) (a : ℕ → ℝ) :
    ∫ ω, ∫ t, ((((leftAt (fun j => X j ω) t : ℕ) : ℝ) + 1) / ((n : ℝ) + 2) - rel μ t) ^ 2 ∂μ ∂P = 1 / (6 * ((n : ℝ) + 2)) ∧
      1 / (6 * ((n : ℝ) + 2)) ≤ ∫ ω, ∫ t, (a (leftAt (fun j => X j ω) t) - rel μ t) ^ 2 ∂μ ∂P ∧
        (∫ ω, ∫ t, (a (leftAt (fun j => X j ω) t) - rel μ t) ^ 2 ∂μ ∂P = 1 / (6 * ((n : ℝ) + 2)) → ∀ k ≤ n, a k = (k + 1) / (n + 2)) := by
  rw [mean_integral h a]
  obtain ⟨h1, h2, h3⟩ := meanError_least n a
  exact ⟨(mean_integral h (middle n)).trans h1, h2, h3⟩

#print axioms fleming_harrington_error
#print axioms error_difference_limit
#print axioms best_by_number_left

end Surpyval.NonparametricError
