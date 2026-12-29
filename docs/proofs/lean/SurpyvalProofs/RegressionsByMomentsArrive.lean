import SurpyvalProofs.RegressionsByMomentsNewton

/-!
# How many of Newton's steps the coefficients by moments take

The numbers of Theorem 3 (b) of `docs/proofs/regressions_by_moments.rst`, its part (c), and that the steps
come to the solution from any start.
-/

open Real Set Filter Topology Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsLength
open Surpyval.RegressionsByMomentsHowFar Surpyval.RegressionsByMomentsNewton

namespace Surpyval.RegressionsByMomentsArrive

/-! ## Numbers -/

lemma after_mono {s r : ℝ} (hs : 0 ≤ s) (h : s ≤ r) :
    exp s * (exp s - 1 - s) ≤ exp r * (exp r - 1 - r) := by
  have h1 : exp s ≤ exp r := exp_le_exp.mpr h
  have h2 : 0 ≤ exp s - 1 - s := by linarith [add_one_le_exp s]
  have h3 : exp s - 1 - s ≤ exp r - 1 - r := by
    have h4 : exp r = exp s * exp (r - s) := by rw [← exp_add]; ring_nf
    have h5 := add_one_le_exp (r - s)
    have h6 := one_le_exp hs
    nlinarith
  exact mul_le_mul h1 h3 h2 (exp_pos _).le

lemma exp_up {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    exp s ≤ 1 + s + s ^ 2 / 2 + s ^ 3 / 6 + s ^ 4 * 5 / 96 := by
  have h := exp_bound' h0 h1 (n := 4) (by norm_num)
  simp [Finset.sum_range_succ, Nat.factorial] at h
  linarith

lemma after_le {s r u : ℝ} (hs : 0 ≤ s) (h : s ≤ r) (hr : r ≤ 1)
    (hu : (1 + r + r ^ 2 / 2 + r ^ 3 / 6 + r ^ 4 * 5 / 96) *
      (r ^ 2 / 2 + r ^ 3 / 6 + r ^ 4 * 5 / 96) ≤ u) : exp s * (exp s - 1 - s) ≤ u := by
  have hr0 := hs.trans h
  have h1 := exp_up hr0 hr
  have h2 : 0 ≤ exp r - 1 - r := by linarith [add_one_le_exp r]
  refine (after_mono hs h).trans (le_trans ?_ hu)
  refine mul_le_mul h1 (by linarith) h2 (by positivity)

variable {ι : Type*} [Fintype ι] {p : ℕ} {n x : ι → ℝ} {z : ι → Fin p → ℝ}

lemma path_succ (start : Fin (p + 1) → ℝ) (k : ℕ) :
    path n x z start (k + 1) = next n x z (path n x z start k) := Function.iterate_succ_apply' _ _ _

/-- **Theorem 3 (b)** of regressions_by_moments.rst: from `s ≤ 1/4` the next `s` is at most `0.70 s²`. -/
theorem moments_off_square (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {theta : Fin (p + 1) → ℝ} (hs : off n x z theta ≤ 1 / 4) :
    off n x z (next n x z theta) ≤ 0.70 * off n x z theta ^ 2 := by
  rw [moments_step_whole hn hx hR (hs.trans (by norm_num))]
  refine (moments_off_next hn hx hR theta).trans ?_
  set s := off n x z theta
  have h0 : 0 ≤ s := off_nonneg theta
  have h1 := expGap_le (a := -s) (s := 1 / 4) (by rw [abs_neg, abs_of_nonneg h0]; exact hs)
  have h2 := exp_up (s := 1 / 4) (by norm_num) (by norm_num)
  have h3 : exp s ≤ exp (1 / 4) := exp_le_exp.mpr hs
  have h4 : exp s - 1 - s ≤ 16 * (exp (1 / 4) - 1 - 1 / 4) * s ^ 2 := by
    simp only [expGap, neg_neg, neg_sq] at h1; linarith
  have h5 : (0 : ℝ) ≤ exp (1 / 4) - 1 - 1 / 4 := by linarith [add_one_le_exp (1 / 4 : ℝ)]
  have h6 : exp (1 / 4) * (16 * (exp (1 / 4) - 1 - 1 / 4)) ≤ (0.70 : ℝ) := by
    norm_num at h2 ⊢; nlinarith
  calc exp s * (exp s - 1 - s)
      ≤ exp (1 / 4) * (16 * (exp (1 / 4) - 1 - 1 / 4) * s ^ 2) :=
        mul_le_mul h3 h4 (by linarith [add_one_le_exp s]) (exp_pos _).le
    _ = exp (1 / 4) * (16 * (exp (1 / 4) - 1 - 1 / 4)) * s ^ 2 := by ring
    _ ≤ _ := by gcongr

/-- **Theorem 3 (b)** of regressions_by_moments.rst, the numbers: from `s ≤ 1/4` the next five are at most
`0.044`, `1.1e-3`, `5.2e-7`, `1.9e-13` and `2.4e-26`. -/
theorem moments_off_numbers (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {start : Fin (p + 1) → ℝ} (hs : off n x z start ≤ 1 / 4) :
    off n x z (path n x z start 1) ≤ 0.044 ∧ off n x z (path n x z start 2) ≤ 1.1e-3 ∧
      off n x z (path n x z start 3) ≤ 5.2e-7 ∧ off n x z (path n x z start 4) ≤ 1.9e-13 ∧
      off n x z (path n x z start 5) ≤ 2.4e-26 := by
  have step : ∀ k {r u : ℝ}, off n x z (path n x z start k) ≤ r → r ≤ 1 →
      (1 + r + r ^ 2 / 2 + r ^ 3 / 6 + r ^ 4 * 5 / 96) *
        (r ^ 2 / 2 + r ^ 3 / 6 + r ^ 4 * 5 / 96) ≤ u → off n x z (path n x z start (k + 1)) ≤ u := by
    intro k r u h1 h2 h3
    rw [path_succ, moments_step_whole hn hx hR (h1.trans h2)]
    exact (moments_off_next hn hx hR _).trans (after_le (off_nonneg _) h1 h2 h3)
  have h1 : off n x z (path n x z start 1) ≤ 0.04374 := step 0 hs (by norm_num) (by norm_num)
  have h2 : off n x z (path n x z start 2) ≤ 0.0010145 := step 1 h1 (by norm_num) (by norm_num)
  have h3 : off n x z (path n x z start 3) ≤ 5.2e-7 := step 2 h2 (by norm_num) (by norm_num)
  have h4 : off n x z (path n x z start 4) ≤ 1.9e-13 := step 3 h3 (by norm_num) (by norm_num)
  have h5 : off n x z (path n x z start 5) ≤ 2.4e-26 := step 4 h4 (by norm_num) (by norm_num)
  exact ⟨h1.trans (by norm_num), h2.trans (by norm_num), h3, h4, h5⟩

/-! ## (c) -/

/-- `Q` never rises on the path. -/
lemma cost_path_le (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (start : Fin (p + 1) → ℝ) (k : ℕ) :
    momentCost n x z (path n x z start k) ≤ momentCost n x z start := by
  induction k with
  | zero => exact le_rfl
  | succ k ih =>
    rw [path_succ]
    refine le_trans ?_ ih
    have h := share_takes hn hx hR (path n x z start k)
    have h1 := share_pos (n := n) (x := x) (z := z) (path n x z start k)
    unfold TakesStep at h
    change momentCost n x z (next n x z _) ≤ _ at h
    have : 0 ≤ 1 / 4 * share n x z (path n x z start k) * lam n x z (path n x z start k) ^ 2 := by
      positivity
    linarith

/-- **Theorem 3 (c)** of regressions_by_moments.rst: there is a largest `K` where `Q` is not above its
value at the start. -/
theorem moments_wide_bounded (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (start : Fin (p + 1) → ℝ) :
    BddAbove (wide n x z '' {theta | momentCost n x z theta ≤ momentCost n x z start}) := by
  have hcomp : IsCompact {theta | momentCost n x z theta ≤ momentCost n x z start} := by
    refine Metric.isCompact_of_isClosed_isBounded
      (isClosed_le (continuous_momentCost n x z) continuous_const) ?_
    have h1 := (tendsto_momentCost hn hx hR).eventually (eventually_gt_atTop (momentCost n x z start))
    rw [← Metric.cobounded_eq_cocompact] at h1
    refine Bornology.isBounded_def.mpr ?_
    filter_upwards [h1] with theta h3 h4
    exact absurd h4 (not_le.mpr h3)
  -- at each row the width is at most `1 / √(n i r i)`
  have hcont : Continuous fun theta => ∑ i, √(1 / (n i * ratio x z theta i)) := by
    have := continuous_eta z
    have h1 : ∀ i, ∀ theta, n i * ratio x z theta i ≠ 0 := fun i theta =>
      (mul_pos (hn i) (ratio_pos hx z theta i)).ne'
    have h2 : ∀ i, Continuous fun theta => ratio x z theta i := by unfold ratio; fun_prop
    refine continuous_finsetSum _ fun i _ => ?_
    exact (continuous_const.div (continuous_const.mul (h2 i)) (h1 i)).sqrt
  obtain ⟨C, hC⟩ := (hcomp.image hcont).bddAbove
  refine ⟨C, ?_⟩
  rintro _ ⟨theta, htheta, rfl⟩
  refine le_trans ?_ (hC ⟨theta, htheta, rfl⟩)
  have h0 : ∀ i, 0 ≤ √(1 / (n i * ratio x z theta i)) := fun i => sqrt_nonneg _
  refine Real.iSup_le (fun i => ?_) (Finset.sum_nonneg fun i _ => h0 i)
  refine le_trans ?_ (Finset.single_le_sum (fun j _ => h0 j) (Finset.mem_univ i))
  refine sqrt_le_sqrt ?_
  have h3 := mul_pos (hn i) (ratio_pos hx z theta i)
  refine slopeSq_le (bend_posDef hn hx hR theta) (by positivity) fun v => ?_
  rw [stepSq_bend, one_div, ← div_eq_inv_mul, le_div_iff₀ h3, mul_comm]
  exact Finset.single_le_sum (f := fun i => n i * ratio x z theta i * eta z v i ^ 2)
    (fun j _ => by have := mul_pos (hn j) (ratio_pos hx z theta j); positivity) (Finset.mem_univ i)

/-- The largest `K` at a place where `Q` is not above its value at the start: the page's `K̄`. -/
noncomputable def widest (n x : ι → ℝ) (z : ι → Fin p → ℝ) (start : Fin (p + 1) → ℝ) : ℝ :=
  sSup (wide n x z '' {theta | momentCost n x z theta ≤ momentCost n x z start})

/-- **Theorem 3 (c)** of regressions_by_moments.rst: as long as `s` is above `1/4` there have been at most
`64 K̄² (Q(start) - Q(best))` steps. -/
theorem moments_steps_bound (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (start : Fin (p + 1) → ℝ) {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) {m : ℕ}
    (hm : ∀ j < m, 1 / 4 < off n x z (path n x z start j)) :
    m ≤ 64 * widest n x z start ^ 2 * (momentCost n x z start - momentCost n x z best) := by
  set Kbar := widest n x z start with hKbar
  have hK : ∀ k, wide n x z (path n x z start k) ≤ Kbar := fun k =>
    le_csSup (moments_wide_bounded hn hx hR start) ⟨_, cost_path_le hn hx hR start k, rfl⟩
  -- each step takes `Q` down by `1 / (64 K̄²)`
  have hdrop : ∀ j < m, 1 ≤ 64 * Kbar ^ 2 *
      (momentCost n x z (path n x z start j) - momentCost n x z (path n x z start (j + 1))) := by
    intro j hj
    set theta := path n x z start j
    have hs := hm j hj
    have h1 := share_takes hn hx hR theta
    unfold TakesStep at h1
    change momentCost n x z (next n x z theta) ≤ _ at h1
    rw [← path_succ] at h1
    have hlam := lam_nonneg (n := n) (x := x) (z := z) theta
    have hw := wide_nonneg (n := n) (x := x) (z := z) theta
    have hsdef : off n x z theta = wide n x z theta * lam n x z theta := rfl
    have h2 : 1 / 16 ≤ share n x z theta * (Kbar ^ 2 * lam n x z theta ^ 2) := by
      have h3 : off n x z theta ^ 2 ≤ Kbar ^ 2 * lam n x z theta ^ 2 := by
        rw [hsdef, mul_pow]; gcongr; exact hK j
      rcases moments_share_ge hn hx hR theta with h4 | h4
      · rw [h4, one_mul]; nlinarith
      · have h5 : 1 / 8 ≤ share n x z theta * off n x z theta ^ 2 := by
          rw [div_le_iff₀ (by linarith)] at h4
          nlinarith
        have h6 := share_pos (n := n) (x := x) (z := z) theta
        nlinarith [mul_le_mul_of_nonneg_left h3 h6.le]
    have h7 : 1 / 4 * share n x z theta * lam n x z theta ^ 2 ≤
        momentCost n x z theta - momentCost n x z (path n x z start (j + 1)) := by linarith
    nlinarith [mul_le_mul_of_nonneg_left h7 (sq_nonneg Kbar)]
  have hsum : ∀ k ≤ m, (k : ℝ) ≤ 64 * Kbar ^ 2 *
      (momentCost n x z start - momentCost n x z (path n x z start k)) := by
    intro k
    induction k with
    | zero => intro _; simp [path]
    | succ k ih =>
      intro hk
      have h1 := ih (by omega)
      have h2 := hdrop k (by omega)
      push_cast; linarith
  refine (hsum m le_rfl).trans ?_
  have := (moments_iff_lowest hn hx hR best).mp hb (path n x z start m)
  gcongr

/-- **Theorem 3 (c)** of regressions_by_moments.rst: `s ≤ 1/4` is reached. -/
theorem moments_reach (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (start : Fin (p + 1) → ℝ) {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) :
    ∃ m : ℕ, (m : ℝ) ≤ 64 * widest n x z start ^ 2 *
        (momentCost n x z start - momentCost n x z best) ∧
      off n x z (path n x z start m) ≤ 1 / 4 := by
  classical
  have hex : ∃ m : ℕ, off n x z (path n x z start m) ≤ 1 / 4 := by
    by_contra hcon; push Not at hcon
    obtain ⟨m, hm⟩ := exists_nat_gt
      (64 * widest n x z start ^ 2 * (momentCost n x z start - momentCost n x z best))
    exact absurd (moments_steps_bound hn hx hR start hb (m := m) fun j _ => hcon j) (not_le.mpr hm)
  refine ⟨Nat.find hex, ?_, Nat.find_spec hex⟩
  exact moments_steps_bound hn hx hR start hb fun j hj => not_le.mp (Nat.find_min hex hj)

/-- **Theorem 3** of regressions_by_moments.rst: Newton's steps, halved as said, come to the solution from
any start. -/
theorem moments_newton_arrives (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    (start : Fin (p + 1) → ℝ) {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) :
    Tendsto (path n x z start) atTop (𝓝 best) := by
  obtain ⟨m, -, hm⟩ := moments_reach hn hx hR start hb
  -- from there on `s` is at least halved by each step
  have hhalf : ∀ k, off n x z (path n x z start (m + k)) ≤ 1 / 4 * (1 / 2) ^ k := by
    intro k
    induction k with
    | zero => simpa using hm
    | succ k ih =>
      have h0 := off_nonneg (n := n) (x := x) (z := z) (path n x z start (m + k))
      have h1 : off n x z (path n x z start (m + k)) ≤ 1 / 4 :=
        ih.trans (mul_le_of_le_one_right (by norm_num) (pow_le_one₀ (by norm_num) (by norm_num)))
      have h2 := moments_off_square hn hx hR h1
      rw [← path_succ] at h2
      rw [← add_assoc, pow_succ]
      nlinarith
  have hoff : Tendsto (fun k => off n x z (path n x z start (m + k))) atTop (𝓝 0) := by
    refine squeeze_zero (fun k => off_nonneg _) hhalf ?_
    have := (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1 / 2 : ℝ)) (by norm_num)
      (by norm_num)).const_mul (1 / 4)
    simpa using this
  -- so every row comes to its own
  have hrows : ∀ i, Tendsto (fun k => eta z (best - path n x z start (m + k)) i) atTop (𝓝 0) := by
    intro i
    have h1 : Tendsto (fun k => -log (1 - off n x z (path n x z start (m + k)))) atTop (𝓝 0) := by
      have h2 := (hoff.const_sub 1)
      rw [sub_zero] at h2
      have h3 := ((continuousAt_log one_ne_zero).tendsto.comp h2).neg
      simpa using h3
    refine squeeze_zero_norm' ?_ h1
    filter_upwards [hoff.eventually (eventually_lt_nhds one_pos)] with k hk
    rw [eta_sub]
    exact moments_off_rows hn hx hR hb hk i
  -- and with them the coefficients
  let f : (Fin (p + 1) → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun theta i => eta z theta i
      map_add' := fun a b => funext fun i => eta_add z a b i
      map_smul' := fun t a => funext fun i => eta_smul z t a i }
  obtain ⟨K, hK, hanti⟩ := f.exists_antilipschitzWith
    (LinearMap.ker_eq_bot'.mpr fun v hv => hR v fun i => congrFun hv i)
  have h1 : Tendsto (fun k => f (best - path n x z start (m + k))) atTop (𝓝 0) :=
    tendsto_pi_nhds.mpr hrows
  have h2 : Tendsto (fun k => best - path n x z start (m + k)) atTop (𝓝 0) := by
    refine squeeze_zero_norm (a := fun k => K * ‖f (best - path n x z start (m + k))‖) (fun k => ?_) ?_
    · simpa using hanti.le_mul_dist (best - path n x z start (m + k)) 0
    · simpa using h1.norm.const_mul (K : ℝ)
  have h3 : Tendsto (fun k => path n x z start (k + m)) atTop (𝓝 best) := by
    have := h2.const_sub best
    simpa [add_comm] using this
  exact (tendsto_add_atTop_iff_nat m).mp h3

end Surpyval.RegressionsByMomentsArrive

#print axioms Surpyval.RegressionsByMomentsArrive.moments_off_square
#print axioms Surpyval.RegressionsByMomentsArrive.moments_off_numbers
#print axioms Surpyval.RegressionsByMomentsArrive.moments_wide_bounded
#print axioms Surpyval.RegressionsByMomentsArrive.moments_steps_bound
#print axioms Surpyval.RegressionsByMomentsArrive.moments_reach
#print axioms Surpyval.RegressionsByMomentsArrive.moments_newton_arrives
