import SurpyvalProofs.TwoLawsLeast
import SurpyvalProofs.TwoLawsNormal

/-!
# The coefficients from the logs, in large samples

A part of Theorem 5 of `docs/proofs/regressions_by_moments_two_laws.rst`, for any law of `T`: from the logs `√N`
times the error goes to a normal law with the variance matrix `kappa C⁻¹`, `kappa` the variance of `log T`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample Surpyval.TwoLawsMeans
open Surpyval.TwoLawsNormal Surpyval.TwoLawsLeast

namespace Surpyval.TwoLawsLogsNormal

/-- `theta` makes the sum of the squares of the logs least over the first `N` units. -/
def LeastFirst {p : ℕ} (x : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) (theta : Fin (p + 1) → ℝ) : Prop :=
  IsLeast (fun _ : Fin N => (1 : ℝ)) (fun k : Fin N => x k) (fun k : Fin N => z k) theta

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {Pr : Measure Ω} [IsProbabilityMeasure Pr]
  {P' : Measure Ω'} [IsProbabilityMeasure P'] {p : ℕ} {T : ℕ → Ω → ℝ} {Z : ℕ → Ω → Fin p → ℝ}

/-- The system of the logs, for the error `d`: the mean of `u u'` times `d` is the mean of `e u`. -/
lemma system (gam : Fin p → ℝ) (t0 : ℝ) {ω : Ω} (hT : ∀ k, 0 < T k ω) {N : ℕ} {theta : Fin (p + 1) → ℝ}
    (hs : LeastFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N theta) (i : Fin (p + 1)) :
    (bendOf (fun _ => 1) (fun k => Z k ω) N *ᵥ (theta - Fin.cons t0 gam)) i =
      meanOf (fun k => (log (T k ω) - t0) * withOne (Z k ω) i) N := by
  set d := theta - (Fin.cons t0 gam : Fin (p + 1) → ℝ) with hd
  have h1 := (least_iff (fun _ => one_pos) theta).mp hs i
  have h2 : ∀ k : ℕ, log (ageAt gam T Z k ω) - withOne (Z k ω) ⬝ᵥ theta =
      (log (T k ω) - t0) - withOne (Z k ω) ⬝ᵥ d := by
    intro k
    have h3 : withOne (Z k ω) ⬝ᵥ (Fin.cons t0 gam : Fin (p + 1) → ℝ) = t0 + gam ⬝ᵥ Z k ω := by
      simp [withOne, dotProduct, Fin.sum_univ_succ, mul_comm]
    rw [ageAt, log_mul (exp_pos _).ne' (hT k).ne', log_exp, hd, dotProduct_sub, h3]; ring
  simp only [eta, one_mul] at h1
  rw [Fin.sum_univ_eq_sum_range
    (fun k => (log (ageAt gam T Z k ω) - withOne (Z k ω) ⬝ᵥ theta) * withOne (Z k ω) i) N] at h1
  simp only [h2, sub_mul (log _ - t0)] at h1
  have h4 : meanOf (fun k => withOne (Z k ω) ⬝ᵥ d * withOne (Z k ω) i) N =
      (bendOf (fun _ => 1) (fun k => Z k ω) N *ᵥ d) i := by
    have h5 : ∀ k, withOne (Z k ω) ⬝ᵥ d * withOne (Z k ω) i =
        ∑ j, d j * (1 * withOne (Z k ω) i * withOne (Z k ω) j) := by
      intro k; simp only [dotProduct, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    simp only [h5]; rw [meanOf_sum, mulVec, dotProduct]
    exact Finset.sum_congr rfl fun j _ => by rw [meanOf_mul, bendOf]; ring
  rw [← h4, meanOf, meanOf]
  rw [Finset.sum_sub_distrib] at h1
  congr 1; linarith

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, from the logs, for any law of `T` whose log has a
variance: `√N` times the error of the coefficients goes in law to a normal one with the mean 0 and the variance
matrix `kappa C⁻¹`, `kappa` the variance of `log T`. -/
theorem two_laws_logs_normal (h : RandomSample Pr T Z) (gam : Fin p → ℝ)
    (h2 : MemLp (fun ω => log (T 0 ω)) 2 Pr) {hat : ℕ → Ω → Fin (p + 1) → ℝ}
    (hmeas : ∀ N, AEMeasurable (hat N) Pr)
    (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop,
      LeastFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (hat N ω))
    {Y : Ω' → EuclideanSpace ℝ (Fin p)}
    (hY : HasLaw Y (multivariateGaussian 0 (Var[fun ω => log (T 0 ω); Pr] • (spreadOf Pr Z)⁻¹)) P') :
    TendstoInDistribution (fun (N : ℕ) ω => √N • WithLp.toLp 2 fun j => hat N ω (Fin.succ j) - gam j)
      atTop Y (fun _ => Pr) P' := by
  set t0 := ∫ ω, log (T 0 ω) ∂Pr with ht0
  have hi : Integrable (fun ω => log (T 0 ω)) Pr := h2.integrable (by norm_num)
  have hem : Measurable fun t : ℝ => log t - t0 := measurable_log.sub_const _
  have he2 : MemLp (fun ω => log (T 0 ω) - t0) 2 Pr := h2.sub (memLp_const _)
  have he0 : ∫ ω, (log (T 0 ω) - t0) ∂Pr = 0 := by
    rw [integral_sub hi (integrable_const _)]; simp [ht0]
  have hk : ∫ ω, (log (T 0 ω) - t0) ^ 2 ∂Pr = Var[fun ω => log (T 0 ω); Pr] :=
    (variance_eq_integral h2.aemeasurable).symm
  have hpos' := all_units h (q := fun y => 0 < y.2) (measurableSet_lt measurable_const measurable_snd) h.pos
  -- the law of large numbers for the matrix
  have hmat : ∀ᵐ ω ∂Pr, ∀ i j, Tendsto (fun N => bendOf (fun _ => 1) (fun k => Z k ω) N i j) atTop
      (𝓝 (second Pr Z i j)) := by
    refine ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => ?_
    have h3 := large_numbers h (f := fun y => withOne y.1 i * withOne y.1 j)
      (((measurable_one i).comp measurable_fst).mul ((measurable_one j).comp measurable_fst)) (prod_int h i j)
    filter_upwards [h3] with ω hω
    have h4 : (fun N => bendOf (fun _ => 1) (fun k => Z k ω) N i j) =
        meanOf fun k => withOne (Z k ω) i * withOne (Z k ω) j := by
      funext N; simp only [bendOf, one_mul]
    rw [h4]; exact hω
  have key := error_goes_normal h hem he2 he0 hk (d := fun N ω => hat N ω - Fin.cons t0 gam)
    (fun N => (hmeas N).sub_const _) ?_ hY
  · refine key.congr (fun N => ?_) (Eventually.of_forall fun _ => rfl)
    exact Eventually.of_forall fun ω => by simp
  filter_upwards [hs, hmat, hpos'] with ω hsω hA hT
  set c : ℕ → ℝ := fun N => ∑ i, ∑ j,
    |bendOf (fun _ => 1) (fun k => Z k ω) N i j - second Pr Z i j| with hc
  have hc0 : Tendsto c atTop (𝓝 0) := by
    have h3 : ∀ i j, Tendsto (fun N => |bendOf (fun _ => 1) (fun k => Z k ω) N i j - second Pr Z i j|)
        atTop (𝓝 0) := fun i j => by simpa using ((hA i j).sub_const (second Pr Z i j)).abs
    have := tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) =>
      tendsto_finsetSum Finset.univ fun j (_ : j ∈ Finset.univ) => h3 i j
    simpa using this
  have hcle : ∀ N i j, |bendOf (fun _ => 1) (fun k => Z k ω) N i j - second Pr Z i j| ≤ c N := fun N i j =>
    (Finset.single_le_sum (f := fun j => |bendOf (fun _ => 1) (fun k => Z k ω) N i j - second Pr Z i j|)
      (fun _ _ => abs_nonneg _) (Finset.mem_univ j)).trans
      (Finset.single_le_sum (f := fun i => ∑ j, |bendOf (fun _ => 1) (fun k => Z k ω) N i j -
        second Pr Z i j|) (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ i))
  obtain ⟨l, hl, hbend⟩ := bends_at_last (second_posDef h) hA
  refine ⟨fun N => (p + 1) * c N * ((p + 1) / l), ?_, ?_⟩
  · simpa using (hc0.const_mul ((p : ℝ) + 1)).mul_const (((p : ℝ) + 1) / l)
  · filter_upwards [hsω, hbend] with N hN hbN i
    have hsys := system gam t0 hT hN
    set d := hat N ω - (Fin.cons t0 gam : Fin (p + 1) → ℝ) with hd
    set g : Fin (p + 1) → ℝ := fun i => meanOf (fun k => (log (T k ω) - t0) * withOne (Z k ω) i) N with hg
    have hsys' : bendOf (fun _ => 1) (fun k => Z k ω) N *ᵥ d = g := funext hsys
    set G := ∑ j, |g j| with hG
    -- the distance is held by the right side
    have h5 : ‖d‖ ≤ (p + 1) / l * G := by
      have h6 := hbN d
      rw [← bendOf_eq, hsys', dotProduct_comm] at h6
      have h7 := (le_abs_self _).trans (dot_le g d (M := G) fun i =>
        Finset.single_le_sum (f := fun j => |g j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i))
      rcases (norm_nonneg d).eq_or_lt with h0 | h0
      · rw [← h0]; have : 0 ≤ G := Finset.sum_nonneg fun _ _ => abs_nonneg _
        positivity
      · rw [div_mul_eq_mul_div, le_div_iff₀ hl]
        have h8 : ‖d‖ * (‖d‖ * l) ≤ ‖d‖ * ((p + 1) * G) := by linarith
        exact le_of_mul_le_mul_left h8 h0
    show |(second Pr Z *ᵥ d) i - g i| ≤ (p + 1) * c N * ((p + 1) / l) * G
    have h9 : (second Pr Z *ᵥ d) i - g i =
        -((bendOf (fun _ => 1) (fun k => Z k ω) N - second Pr Z) *ᵥ d) i := by
      rw [sub_mulVec, Pi.sub_apply, hsys']; ring
    rw [h9, abs_neg]
    have hc1 : 0 ≤ c N := (abs_nonneg _).trans (hcle N 0 0)
    calc _ ≤ (p + 1) * c N * ‖d‖ := dot_le
          (fun j => (bendOf (fun _ => 1) (fun k => Z k ω) N - second Pr Z) i j) d
          (fun j => by simpa using hcle N i j)
      _ ≤ (p + 1) * c N * ((p + 1) / l * G) := by gcongr
      _ = _ := by ring

end Surpyval.TwoLawsLogsNormal

#print axioms Surpyval.TwoLawsLogsNormal.two_laws_logs_normal
