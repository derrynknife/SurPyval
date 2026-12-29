import SurpyvalProofs.CountsRowBend
import SurpyvalProofs.CountsPoissonGeometric
import SurpyvalProofs.CountsMembers

/-!
# The NegativeBinomial by its mean `m` and `θ = 1 / r`, down to the Poisson at `θ = 0`

For part (i) of the proof of **Theorem 15a** of `docs/proofs/counts.rst`.

* `soft m θ` is the page's formula for the masses, with `∫ du / (1 + u θ)` over `0 ≤ u ≤ m` for `log (1 + m θ) / θ`. `soft_poisson`, `soft_negBin`: it is the Poisson at `θ = 0`, and the NegativeBinomial with `r = 1 / θ` and the mean `m` above.
* `soft_smooth`: the slope and the second derivative of its log in `θ`, the page's formula.
* `soft_mean`, `soft_two`, `soft_three`: the means of `y`, `y (y - 1)` and `y (y - 1) (y - 2)`.
-/

open Real Set Filter Topology MeasureTheory Interval

namespace Surpyval.CountsSoft

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws CountsMembers CountsRowBend

variable {m θ : ℝ}

/-! ## The integrals in `u` -/

/-- `∫ u ^ k / (1 + u θ) ^ n` over `0 ≤ u ≤ m`. -/
noncomputable def pull (k n : ℕ) (m θ : ℝ) : ℝ := ∫ u in (0:ℝ)..m, u ^ k / (1 + u * θ) ^ n

lemma cont_quot (k n : ℕ) {t : ℝ} {I : Set ℝ} (h : ∀ u ∈ I, 0 < 1 + u * t) : ContinuousOn (fun u : ℝ => u ^ k / (1 + u * t) ^ n) I := by
  have a : ContinuousOn (fun u : ℝ => u ^ k) I := (continuous_pow k).continuousOn
  have b : ContinuousOn (fun u : ℝ => (1 + u * t) ^ n) I := ((by fun_prop : Continuous fun u : ℝ => 1 + u * t).pow n).continuousOn
  exact a.div b fun u hu => (pow_pos (h u hu) n).ne'

lemma one_add_pos {M u θ : ℝ} (h0 : 0 ≤ u) (h1 : u ≤ M) (h : 0 < 1 + M * θ) : 0 < 1 + u * θ := by
  rcases le_or_gt 0 θ with h2 | h2
  · positivity
  · nlinarith

lemma pull_deriv (k n : ℕ) {M : ℝ} (h0 : 0 ≤ m) (hM : m ≤ M) (h : 0 < 1 + M * θ) : HasDerivAt (pull k n m) (-(n * pull (k + 1) (n + 1) m θ)) θ := by
  set c := min 1 ((1 + M * θ) / 2) with hc
  have c0 : 0 < c := lt_min one_pos (by linarith)
  have hs : {t : ℝ | (1 + M * θ) / 2 < 1 + M * t} ∈ 𝓝 θ := (isOpen_lt (by fun_prop) (by fun_prop)).mem_nhds (by simp only [mem_ofPred_eq]; linarith)
  have M0 : 0 ≤ M := h0.trans hM
  have low : ∀ t ∈ {t : ℝ | (1 + M * θ) / 2 < 1 + M * t}, ∀ u, 0 ≤ u → u ≤ m → c ≤ 1 + u * t := fun t ht u hu hum => by
    have ht : (1 + M * θ) / 2 < 1 + M * t := ht
    rcases le_or_gt 0 t with h2 | h2
    · exact (min_le_left _ _).trans (by have := mul_nonneg hu h2; linarith)
    · exact (min_le_right _ _).trans (by nlinarith)
  have memI : ∀ {u}, u ∈ Ι (0:ℝ) m → 0 ≤ u ∧ u ≤ m := fun {u} hu => by rw [uIoc_of_le h0] at hu; exact ⟨hu.1.le, hu.2⟩
  have cont : ∀ (k n : ℕ), ∀ t ∈ {t : ℝ | (1 + M * θ) / 2 < 1 + M * t}, ContinuousOn (fun u => u ^ k / (1 + u * t) ^ n) (Icc 0 m) := fun k n t ht =>
    cont_quot k n fun u hu => c0.trans_le (low t ht u hu.1 hu.2)
  have meas : ∀ (k n : ℕ), ∀ t ∈ {t : ℝ | (1 + M * θ) / 2 < 1 + M * t}, AEStronglyMeasurable (fun u => u ^ k / (1 + u * t) ^ n) (volume.restrict (Ι 0 m)) := fun k n t ht =>
    ((cont k n t ht).mono fun u hu => memI hu).aestronglyMeasurable measurableSet_uIoc
  have hd := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := 0) (b := m) (F := fun t u => u ^ k / (1 + u * t) ^ n) (F' := fun t u => -(n * (u ^ (k + 1) / (1 + u * t) ^ (n + 1)))) (x₀ := θ)
    (bound := fun _ => n * (m ^ (k + 1) / c ^ (n + 1))) hs (eventually_of_mem hs fun t ht => meas k n t ht) ((cont k n θ (mem_of_mem_nhds hs)).intervalIntegrable_of_Icc h0)
    (((meas (k + 1) (n + 1) θ (mem_of_mem_nhds hs)).const_mul (n:ℝ)).neg) (ae_of_all _ fun u hu t ht => ?_) (by simp) (ae_of_all _ fun u hu t ht => ?_)
  · have := hd.2
    rw [intervalIntegral.integral_neg, intervalIntegral.integral_const_mul] at this
    exact this
  · obtain ⟨u0, um⟩ := memI hu
    have p := low t ht u u0 um
    have p' := c0.trans_le p
    rw [norm_neg, norm_of_nonneg (by positivity)]
    refine mul_le_mul_of_nonneg_left (div_le_div₀ (by positivity) (pow_le_pow_left₀ u0 um _) (by positivity) (pow_le_pow_left₀ c0.le p _)) (Nat.cast_nonneg n)
  · obtain ⟨u0, um⟩ := memI hu
    have p' := c0.trans_le (low t ht u u0 um)
    have d1 : HasDerivAt (fun t => 1 + u * t) u t := by simpa using ((hasDerivAt_id t).const_mul u).const_add 1
    have := (hasDerivAt_const t (u ^ k)).div (d1.pow n) (pow_pos p' n).ne'
    refine this.congr_deriv ?_
    cases n with
    | zero => simp
    | succ n => simp only [Pi.pow_apply, Nat.add_sub_cancel]; push_cast; field_simp; ring

/-- It falls with `θ` and rises with `m`. -/
lemma pull_le (k n : ℕ) {m' θ' : ℝ} (h0 : 0 ≤ m) (hm : m ≤ m') (hθ : 0 ≤ θ') (h : θ' ≤ θ) : pull k n m θ ≤ pull k n m' θ' := by
  have cont : ∀ θ : ℝ, 0 ≤ θ → ∀ m : ℝ, ContinuousOn (fun u : ℝ => u ^ k / (1 + u * θ) ^ n) (Icc 0 m) := fun θ hθ m => cont_quot k n fun u hu => by have := hu.1; positivity
  have h1 : pull k n m θ ≤ pull k n m θ' := by
    refine intervalIntegral.integral_mono_on h0 ((cont θ (hθ.trans h) m).intervalIntegrable_of_Icc h0) ((cont θ' hθ m).intervalIntegrable_of_Icc h0) fun u hu => ?_
    have := hu.1
    refine div_le_div_of_nonneg_left (by positivity) (by positivity) (pow_le_pow_left₀ (by positivity) ?_ n)
    have := mul_le_mul_of_nonneg_left h hu.1; linarith
  refine h1.trans ?_
  refine intervalIntegral.integral_mono_interval le_rfl h0 hm ?_ ((cont θ' hθ m').intervalIntegrable_of_Icc (h0.trans hm))
  refine (ae_restrict_iff' measurableSet_Ioc).2 (ae_of_all _ fun u hu => ?_)
  have := hu.1; show 0 ≤ u ^ k / (1 + u * θ') ^ n; positivity

/-! ## The masses -/

/-- The masses, by the mean `m` and `θ = 1 / r`. -/
noncomputable def soft (m θ : ℝ) (y : ℕ) : ℝ := exp (∑ j ∈ Finset.range y, log (1 + j * θ) - log y.factorial + y * (log m - log (1 + m * θ)) - pull 0 1 m θ)

theorem soft_poisson (hm : 0 < m) : soft m 0 = poisson m := by
  ext y
  have e : pull 0 1 m 0 = m := by simp [pull]
  unfold soft poisson
  rw [e]
  have : ∑ j ∈ Finset.range y, log (1 + (j:ℝ) * 0) = 0 := Finset.sum_eq_zero fun j _ => by simp
  rw [this, mul_zero, add_zero, log_one, sub_zero, exp_sub, exp_add, zero_sub, exp_neg, exp_log (by positivity), ← log_pow, exp_log (by positivity), exp_neg]
  field_simp

lemma pull_log (h0 : 0 ≤ m) (hθ : 0 < θ) : pull 0 1 m θ = log (1 + m * θ) / θ := by
  have d : ∀ u ∈ uIcc 0 m, HasDerivAt (fun u => log (1 + u * θ) / θ) (u ^ 0 / (1 + u * θ) ^ 1) u := fun u hu => by
    rw [uIcc_of_le h0] at hu
    have p : 0 < 1 + u * θ := by have := hu.1; positivity
    have d1 : HasDerivAt (fun u => 1 + u * θ) θ u := by simpa using ((hasDerivAt_id u).mul_const θ).const_add 1
    refine ((d1.log p.ne').div_const θ).congr_deriv ?_
    field_simp
  have c : ContinuousOn (fun u => u ^ 0 / (1 + u * θ) ^ 1) (Icc 0 m) := cont_quot 0 1 fun u hu => by have := hu.1; positivity
  rw [pull, intervalIntegral.integral_eq_sub_of_hasDerivAt d (c.intervalIntegrable_of_Icc h0)]; simp

theorem soft_negBin (hm : 0 < m) (hθ : 0 < θ) : soft m θ = negBin (1 / θ) (1 / (1 + m * θ)) := by
  ext y
  have p : 0 < 1 + m * θ := by positivity
  have p1 : 1 / (1 + m * θ) < 1 := by rw [div_lt_one p]; have := mul_pos hm hθ; linarith
  have law := negBin_law (one_div_pos.2 hθ) (one_div_pos.2 p) p1
  have q : 1 - 1 / (1 + m * θ) = m * θ / (1 + m * θ) := by field_simp; ring
  rw [← exp_log (law.pos y), negBin_eq_front, log_mul (front_pos (one_div_pos.2 hθ) y).ne' (by rw [q]; positivity), log_mul (by positivity) (by rw [q]; positivity), log_rpow (by positivity), log_pow, q, log_div (mul_pos hm hθ).ne' p.ne', log_mul hm.ne' hθ.ne', one_div (1 + m * θ), log_inv, soft, pull_log hm.le hθ]
  congr 1
  have e : log (front (1 / θ) y) = ∑ j ∈ Finset.range y, log (1 + j * θ) - y * log θ - log y.factorial := by
    clear law
    induction y with
    | zero => simp [front]
    | succ y ih =>
      have h1 := (front_pos (one_div_pos.2 hθ) y).ne'
      have h2 : (1 / θ + y) / (y + 1) = (1 + y * θ) / (θ * (y + 1)) := by field_simp
      rw [front_succ, log_mul h1 (by positivity), ih, h2, log_div (by positivity) (by positivity), log_mul hθ.ne' (by positivity), Finset.sum_range_succ, Nat.factorial_succ]
      push_cast
      rw [log_mul (by positivity) (by positivity)]; ring
  rw [e]; field_simp; ring

theorem soft_law (hm : 0 < m) (hθ : 0 ≤ θ) : Law (soft m θ) := by
  rcases hθ.eq_or_lt with rfl | hθ
  · rw [soft_poisson hm]
    have := Climber.law poisson_climber (log m); rwa [exp_log hm] at this
  · rw [soft_negBin hm hθ]
    refine negBin_law (one_div_pos.2 hθ) (by positivity) ?_
    rw [div_lt_one (by positivity)]; have := mul_pos hm hθ; linarith

/-- The slope of the log mass in `θ`. -/
noncomputable def softSlope (m θ : ℝ) (y : ℕ) : ℝ := ∑ j ∈ Finset.range y, j / (1 + j * θ) - y * (m / (1 + m * θ)) + pull 1 2 m θ

/-- The page's second derivative of the log mass in `θ`. -/
noncomputable def softBend (m θ : ℝ) (y : ℕ) : ℝ := -∑ j ∈ Finset.range y, (j / (1 + j * θ)) ^ 2 + y * (m / (1 + m * θ)) ^ 2 - 2 * pull 2 3 m θ

theorem soft_smooth (hm : 0 < m) {θ₀ θ₁ : ℝ} (h0 : 0 ≤ θ₀) (b : ℕ) : Smooth (fun θ y => soft m θ y) (fun θ y => softSlope m θ y) (fun θ y => softBend m θ y) θ₀ θ₁ b := by
  set M : ℝ := m + b with hM
  have M0 : 0 < M := by positivity
  refine ⟨{θ | 0 < 1 + M * θ}, isOpen_lt (by fun_prop) (by fun_prop), fun θ hθ => ?_, fun θ hθ y hy => ⟨exp_pos _, ?_, ?_⟩⟩
  · have : 0 ≤ θ := h0.trans hθ.1
    show 0 < 1 + M * θ; positivity
  all_goals
    have hθ : 0 < 1 + M * θ := hθ
    have mM : m ≤ M := by rw [hM]; have : (0:ℝ) ≤ b := Nat.cast_nonneg b; linarith
    have pm := one_add_pos hm.le mM hθ
    have pj : ∀ j ∈ Finset.range y, 0 < 1 + (j:ℝ) * θ := fun j hj => one_add_pos (Nat.cast_nonneg j) (by
      have : (j:ℝ) ≤ b := by exact_mod_cast (Finset.mem_range.1 hj).le.trans hy
      rw [hM]; linarith) hθ
    have dl : ∀ c : ℝ, HasDerivAt (fun θ => 1 + c * θ) c θ := fun c => by simpa using ((hasDerivAt_id θ).const_mul c).const_add 1
  · simp only [soft, log_exp]
    have l3 : HasDerivAt (fun θ => ∑ j ∈ Finset.range y, log (1 + (j:ℝ) * θ)) (∑ j ∈ Finset.range y, j / (1 + j * θ)) θ := HasDerivAt.fun_sum fun j hj => (dl j).log (pj j hj).ne'
    have := ((l3.sub_const (log y.factorial)).add ((((dl m).log pm.ne').const_sub (log m)).const_mul (y:ℝ))).sub (pull_deriv 0 1 hm.le mM hθ)
    refine this.congr_deriv ?_
    simp only [softSlope, Nat.cast_one]; ring
  · have dq : ∀ c : ℝ, 0 < 1 + c * θ → HasDerivAt (fun θ => c / (1 + c * θ)) (-(c / (1 + c * θ)) ^ 2) θ := fun c hc => by
      refine ((hasDerivAt_const θ c).div (dl c) hc.ne').congr_deriv ?_
      field_simp; ring
    have l3 : HasDerivAt (fun θ => ∑ j ∈ Finset.range y, (j:ℝ) / (1 + j * θ)) (∑ j ∈ Finset.range y, -((j:ℝ) / (1 + j * θ)) ^ 2) θ := HasDerivAt.fun_sum fun j hj => dq j (pj j hj)
    have := (l3.sub ((dq m pm).const_mul (y:ℝ))).add (pull_deriv 1 2 hm.le mM hθ)
    refine this.congr_deriv ?_
    rw [softBend, Finset.sum_neg_distrib]; push_cast; ring

/-! ## Means -/

lemma front_shift {r : ℝ} (y : ℕ) : ((y:ℝ) + 1) * front r (y + 1) = r * front (r + 1) y := by
  induction y with
  | zero => simp [front]
  | succ y ih =>
    rw [front_succ, front_succ (r + 1)]
    have : (y:ℝ) + 1 ≠ 0 := by positivity
    have : (y:ℝ) + 1 + 1 ≠ 0 := by positivity
    push_cast
    field_simp
    linear_combination (r + (y + 1)) * ih

/-- `(y + 1) f(y + 1)` is `m` times the mass of `y` with a size that is larger by 1. -/
lemma soft_shift (hm : 0 < m) (hθ : 0 ≤ θ) (y : ℕ) : ((y:ℝ) + 1) * soft m θ (y + 1) = m * soft (m * (1 + θ)) (θ / (1 + θ)) y := by
  rcases hθ.eq_or_lt with rfl | hθ
  · simp only [add_zero, mul_one, div_one]
    rw [soft_poisson hm, poisson, poisson, Nat.factorial_succ]
    have : (y:ℝ) + 1 ≠ 0 := by positivity
    have : (y.factorial:ℝ) ≠ 0 := by positivity
    push_cast; field_simp; ring
  · have e1 : 1 / (θ / (1 + θ)) = 1 / θ + 1 := by field_simp
    have e2 : m * (1 + θ) * (θ / (1 + θ)) = m * θ := by field_simp
    have p : 0 < 1 + m * θ := by positivity
    rw [soft_negBin hm hθ, soft_negBin (by positivity) (by positivity), e1, e2, negBin_eq_front, negBin_eq_front, ← mul_assoc, front_shift, rpow_add_one (by positivity), pow_succ]
    have q : 1 - 1 / (1 + m * θ) = m * θ / (1 + m * θ) := by field_simp; ring
    rw [q]; field_simp

lemma hasSum_shift {g : ℕ → ℝ} {S : ℝ} (h0 : g 0 = 0) (h : HasSum (fun y => g (y + 1)) S) : HasSum g S := by
  refine (hasSum_nat_add_iff' 1).1 ?_
  simpa [h0] using h

theorem soft_mean (hm : 0 < m) (hθ : 0 ≤ θ) : HasSum (fun y : ℕ => (y:ℝ) * soft m θ y) m := by
  refine hasSum_shift (by simp) ?_
  have h := (soft_law (m := m * (1 + θ)) (θ := θ / (1 + θ)) (by positivity) (by positivity)).one.mul_left m
  rw [mul_one] at h
  refine h.congr_fun fun y => ?_
  rw [← soft_shift hm hθ]; push_cast; ring

theorem soft_two (hm : 0 < m) (hθ : 0 ≤ θ) : HasSum (fun y : ℕ => (y:ℝ) * (y - 1) * soft m θ y) (m ^ 2 * (1 + θ)) := by
  refine hasSum_shift (by simp) ?_
  have h := (soft_mean (m := m * (1 + θ)) (θ := θ / (1 + θ)) (by positivity) (by positivity)).mul_left m
  rw [show m * (m * (1 + θ)) = m ^ 2 * (1 + θ) by ring] at h
  refine h.congr_fun fun y => ?_
  have := soft_shift hm hθ y
  push_cast; linear_combination (y:ℝ) * this

theorem soft_three (hm : 0 < m) (hθ : 0 ≤ θ) : HasSum (fun y : ℕ => (y:ℝ) * (y - 1) * (y - 2) * soft m θ y) (m ^ 3 * (1 + θ) * (1 + 2 * θ)) := by
  refine hasSum_shift (by simp) ?_
  have h := (soft_two (m := m * (1 + θ)) (θ := θ / (1 + θ)) (by positivity) (by positivity)).mul_left m
  have e : m * ((m * (1 + θ)) ^ 2 * (1 + θ / (1 + θ))) = m ^ 3 * (1 + θ) * (1 + 2 * θ) := by field_simp; ring
  rw [e] at h
  refine h.congr_fun fun y => ?_
  have := soft_shift hm hθ y
  push_cast; linear_combination ((y:ℝ) * (y - 1)) * this

end Surpyval.CountsSoft
