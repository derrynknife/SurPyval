import SurpyvalProofs.SemiparametricMixedBounds

/-!
# Proportional odds with late entry: enough for a best answer

**Theorem 6** of `docs/proofs/semiparametric.rst`. The failure ages are the steps `0, …, m - 1`; `g j > 0` is the rise of the baseline odds in step `j`, and the odds after the first `k` steps are `G k`, the sum of those.

* `odds_late_exists`: **Theorem 6**.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricOddsLate

variable {p m : ℕ} {ι : Type*} [Fintype ι]

/-! ## The data and the likelihood -/

/-- `n` units with the covariates `z`: they entered after the first `start` failure ages, and failed at the age `step`, or were still running after the first `stop` ages. -/
inductive Last (m : ℕ) where
  | failed (step : Fin m)
  | running (stop : ℕ)

/-- How many of the failure ages the unit was seen at. -/
def Last.seen : Last m → ℕ
  | .failed k => k + 1
  | .running s => s

structure OddsRow (p m : ℕ) where
  start : ℕ
  last : Last m
  z : Fin p → ℝ
  n : ℝ

/-- The rows that make sense, and a failure at each of the ages. -/
structure Legal (D : ι → OddsRow p m) : Prop where
  n_pos : ∀ i, 0 < (D i).n
  order : ∀ i, match (D i).last with
    | .failed k => (D i).start ≤ k
    | .running s => (D i).start ≤ s
  each : ∀ k : Fin m, ∃ i, (D i).last = .failed k

/-- The coefficients and the rises of the baseline odds. -/
abbrev Par (p m : ℕ) := (Fin p → ℝ) × (Fin m → ℝ)

/-- The baseline odds of having failed after the first `k` ages. -/
def G (x : Par p m) (k : ℕ) : ℝ := ∑ j ∈ univ.filter fun j : Fin m => (j : ℕ) < k, x.2 j

/-- A row's part: with `e = exp (β ⬝ z)`, a failure at step `k`, entered after `r` steps, has `g k * e * (1 + G r * e) / (1 + G (k + 1) * e) ^ 2`, and a running unit `(1 + G r * e) / (1 + G s * e)`. -/
noncomputable def OddsRow.part (r : OddsRow p m) (x : Par p m) : ℝ :=
  match r.last with
  | .failed k => x.2 k * exp (x.1 ⬝ᵥ r.z) * (1 + G x r.start * exp (x.1 ⬝ᵥ r.z)) / (1 + G x (k + 1) * exp (x.1 ⬝ᵥ r.z)) ^ 2
  | .running s => (1 + G x r.start * exp (x.1 ⬝ᵥ r.z)) / (1 + G x s * exp (x.1 ⬝ᵥ r.z))

/-- The log-likelihood. -/
noncomputable def lateOdds (D : ι → OddsRow p m) (x : Par p m) : ℝ := ∑ i, (D i).n * log ((D i).part x)

/-- Every rise is above 0: without one a failure has the chance 0. -/
def Fine (x : Par p m) : Prop := ∀ j, 0 < x.2 j

/-- A best answer. -/
def BestOdds (D : ι → OddsRow p m) (x : Par p m) : Prop := Fine x ∧ ∀ y, Fine y → lateOdds D y ≤ lateOdds D x

/-! ## The parts -/

section Parts

variable {x : Par p m}

lemma G_nonneg (hx : Fine x) (k : ℕ) : 0 ≤ G x k := sum_nonneg fun j _ => (hx j).le

lemma G_mono (hx : Fine x) {k l : ℕ} (h : k ≤ l) : G x k ≤ G x l :=
  sum_le_sum_of_subset_of_nonneg (fun j hj => by simp only [mem_filter, mem_univ, true_and] at hj ⊢; omega) fun j _ _ => (hx j).le

lemma rise_le (hx : Fine x) (k : Fin m) : x.2 k ≤ G x (k + 1) :=
  single_le_sum (f := x.2) (fun j _ => (hx j).le) (mem_filter.2 ⟨mem_univ k, Nat.lt_succ_self _⟩)

lemma part_pos (hx : Fine x) (r : OddsRow p m) : 0 < r.part x := by
  have e := exp_pos (x.1 ⬝ᵥ r.z)
  have h : ∀ k, 0 < 1 + G x k * exp (x.1 ⬝ᵥ r.z) := fun k => by have := mul_nonneg (G_nonneg hx k) e.le; linarith
  unfold OddsRow.part
  rcases r.last with k | s
  · exact div_pos (mul_pos (mul_pos (hx k) e) (h _)) (pow_pos (h _) 2)
  · exact div_pos (h _) (h _)

/-- The part of a failure is at most `(1 + G k * e) / (1 + G (k + 1) * e)`, at most `g k * e`, and at most 1. -/
lemma failed_le (hx : Fine x) (r : OddsRow p m) {k : Fin m} (hr : r.last = .failed k) (hs : r.start ≤ k) :
    r.part x ≤ (1 + G x k * exp (x.1 ⬝ᵥ r.z)) / (1 + G x (k + 1) * exp (x.1 ⬝ᵥ r.z)) ∧ r.part x ≤ x.2 k * exp (x.1 ⬝ᵥ r.z) ∧ r.part x ≤ 1 := by
  set e := exp (x.1 ⬝ᵥ r.z) with he
  have e0 : 0 < e := exp_pos _
  have g0 := hx k
  have h1 := G_nonneg hx r.start
  have h2 := G_mono hx hs
  have h3 := rise_le hx k
  have h4 := G_mono hx (Nat.le_succ (k : ℕ))
  have a1 : G x r.start * e ≤ G x k * e := mul_le_mul_of_nonneg_right h2 e0.le
  have a2 : G x k * e ≤ G x (k + 1) * e := mul_le_mul_of_nonneg_right h4 e0.le
  have a3 : x.2 k * e ≤ G x (k + 1) * e := mul_le_mul_of_nonneg_right h3 e0.le
  have a0 : 0 ≤ G x r.start * e := mul_nonneg h1 e0.le
  have g1 : 0 < x.2 k * e := mul_pos g0 e0
  have e1 : r.part x = x.2 k * e * (1 + G x r.start * e) / (1 + G x (k + 1) * e) ^ 2 := by unfold OddsRow.part; rw [hr]
  have key : r.part x ≤ (1 + G x k * e) / (1 + G x (k + 1) * e) := by
    rw [e1, div_le_div_iff₀ (pow_pos (by linarith) 2) (by linarith)]
    have : x.2 k * e * (1 + G x r.start * e) ≤ (1 + G x k * e) * (1 + G x (k + 1) * e) := by
      rw [mul_comm (x.2 k * e)]; exact mul_le_mul (by linarith) (by linarith) g1.le (by linarith)
    calc _ ≤ (1 + G x k * e) * (1 + G x (k + 1) * e) * (1 + G x (k + 1) * e) := mul_le_mul_of_nonneg_right this (by linarith)
      _ = _ := by ring
  refine ⟨key, ?_, key.trans ((div_le_one (by linarith)).2 (by linarith))⟩
  rw [e1, div_le_iff₀ (pow_pos (by linarith) 2)]
  refine mul_le_mul_of_nonneg_left ?_ g1.le
  nlinarith

lemma running_le (hx : Fine x) (r : OddsRow p m) {s : ℕ} (hr : r.last = .running s) (hs : r.start ≤ s) : r.part x ≤ 1 := by
  have e0 := exp_pos (x.1 ⬝ᵥ r.z)
  unfold OddsRow.part; rw [hr]
  have h1 := mul_nonneg (G_nonneg hx s) e0.le
  exact (div_le_one (by linarith)).2 (by linarith [mul_le_mul_of_nonneg_right (G_mono hx hs) e0.le])

/-- The part of a unit that entered before the first failure is at most the chance to live past what it was seen at. -/
lemma early_le (hx : Fine x) (r : OddsRow p m) (h0 : r.start = 0) : r.part x ≤ 1 / (1 + G x r.last.seen * exp (x.1 ⬝ᵥ r.z)) := by
  have e0 := exp_pos (x.1 ⬝ᵥ r.z)
  have z0 : G x 0 = 0 := by simp [G]
  unfold OddsRow.part Last.seen
  rcases r.last with k | s
  · simp only [h0, z0, zero_mul, add_zero, mul_one]
    have h1 := mul_le_mul_of_nonneg_right (rise_le hx k) e0.le
    have h2 := mul_nonneg (G_nonneg hx (k + 1)) e0.le
    rw [div_le_div_iff₀ (pow_pos (by linarith) 2) (by linarith)]
    nlinarith
  · simp only [h0, z0, zero_mul, add_zero]; exact le_rfl

end Parts

/-- One number `e > 0` that no part is below, if the log-likelihood is at least `t`. -/
lemma least_part {D : ι → OddsRow p m} (hD : Legal D) (t : ℝ) : ∃ e, 0 < e ∧ ∀ x, Fine x → t ≤ lateOdds D x → ∀ i, e ≤ (D i).part x := by
  classical
  obtain ⟨e, h0, he⟩ : ∃ e : ℝ, 0 < e ∧ ∀ i, e ≤ exp (t / (D i).n) := by
    rcases isEmpty_or_nonempty ι with h | h
    · exact ⟨1, one_pos, fun i => (h.false i).elim⟩
    · obtain ⟨i, hi⟩ := Finite.exists_min fun i => exp (t / (D i).n)
      exact ⟨_, exp_pos _, hi⟩
  refine ⟨e, h0, fun x hx ht i => (he i).trans ?_⟩
  have le1 : ∀ k, (D k).part x ≤ 1 := fun k => by
    have ho := hD.order k
    rcases hl : (D k).last with j | s
    · rw [hl] at ho; exact (failed_le hx (D k) hl ho).2.2
    · rw [hl] at ho; exact running_le hx (D k) hl ho
  have neg : ∀ k, (D k).n * log ((D k).part x) ≤ 0 := fun k => mul_nonpos_of_nonneg_of_nonpos (hD.n_pos k).le (log_nonpos (part_pos hx _).le (le1 k))
  have h1 := add_sum_erase univ (fun k => (D k).n * log ((D k).part x)) (mem_univ i)
  have h2 : ∑ k ∈ univ.erase i, (D k).n * log ((D k).part x) ≤ 0 := sum_nonpos fun k _ => neg k
  have h3 : t ≤ ∑ k, (D k).n * log ((D k).part x) := ht
  rw [← le_log_iff_exp_le (part_pos hx _), div_le_iff₀' (hD.n_pos i)]
  linarith

/-- The log-likelihood is continuous where the rises are above 0. -/
lemma lik_cont (D : ι → OddsRow p m) : ContinuousOn (lateOdds D) {x | Fine x} := by
  have ce : ∀ z : Fin p → ℝ, Continuous fun x : Par p m => exp (x.1 ⬝ᵥ z) := fun z =>
    continuous_exp.comp (continuous_finsetSum _ fun k _ => Continuous.mul (by fun_prop) continuous_const)
  have cG : ∀ k, Continuous fun x : Par p m => G x k := fun k => continuous_finsetSum _ fun j _ => by fun_prop
  have cs : ∀ k (z : Fin p → ℝ), Continuous fun x : Par p m => 1 + G x k * exp (x.1 ⬝ᵥ z) := fun k z => continuous_const.add ((cG k).mul (ce z))
  have ne : ∀ x ∈ {x : Par p m | Fine x}, ∀ k (z : Fin p → ℝ), 1 + G x k * exp (x.1 ⬝ᵥ z) ≠ 0 := fun x hx k z => by
    have := mul_nonneg (G_nonneg hx k) (exp_pos (x.1 ⬝ᵥ z)).le; linarith
  refine continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (ContinuousOn.log ?_ fun x hx => (part_pos hx _).ne')
  unfold OddsRow.part
  rcases (D i).last with k | s
  · refine ContinuousOn.div (Continuous.continuousOn ?_) ((cs _ _).pow 2).continuousOn fun x hx => pow_ne_zero 2 (ne x hx _ _)
    exact ((show Continuous fun x : Par p m => x.2 k by fun_prop).mul (ce _)).mul (cs _ _)
  · exact (cs _ _).continuousOn.div (cs _ _).continuousOn fun x hx => ne x hx _ _

/-! ## The highest point -/

/-- **Theorem 6** of semiparametric.rst. For proportional odds with late entry there is a highest point if `d = 0` is the only direction with `d ⬝ (z i - z j) ≥ 0` for every failure `i` and every unit `j` that had entered before the first failure and was seen at the age of `i` or later. -/
theorem odds_late_exists {D : ι → OddsRow p m} (hD : Legal D)
    (h : ∀ d : Fin p → ℝ, (∀ i k, (D i).last = .failed k → ∀ j, (D j).start = 0 → (k : ℕ) + 1 ≤ (D j).last.seen → 0 ≤ d ⬝ᵥ ((D i).z - (D j).z)) → d = 0) :
    ∃ x, BestOdds D x := by
  classical
  set y : Par p m := (0, fun _ => 1)
  have hy : Fine y := fun j => one_pos
  obtain ⟨e, he, hpart⟩ := least_part hD (lateOdds D y)
  -- the coefficients
  set V : Finset (Fin p → ℝ) := (univ.filter fun ij : ι × ι => ∃ k, (D ij.1).last = .failed k ∧ (D ij.2).start = 0 ∧ (k : ℕ) + 1 ≤ (D ij.2).last.seen).image fun ij => (D ij.1).z - (D ij.2).z
  obtain ⟨B, hB⟩ := SemiparametricMixed.cone_bounded V (fun d hd => h d fun i k hk j hj hs => hd _ (mem_image.2 ⟨(i, j), mem_filter.2 ⟨mem_univ _, k, hk, hj, hs⟩, rfl⟩)) (-log (e * e))
  have bB : ∀ x, Fine x → lateOdds D y ≤ lateOdds D x → ‖x.1‖ ≤ B := fun x hx hyx => hB x.1 fun v hv => by
    obtain ⟨⟨i, j⟩, hij, rfl⟩ := mem_image.1 hv
    obtain ⟨k, hk, hj, hs⟩ := (mem_filter.1 hij).2
    simp only at hk hj hs ⊢
    have ho := hD.order i
    rw [hk] at ho
    set a := exp (x.1 ⬝ᵥ (D i).z) with ha
    set b := exp (x.1 ⬝ᵥ (D j).z) with hb
    have a0 : 0 < a := exp_pos _
    have b0 : 0 < b := exp_pos _
    have h1 : e ≤ x.2 k * a := (hpart x hx hyx i).trans (failed_le hx (D i) hk ho).2.1
    have h2 : e ≤ 1 / (1 + G x (D j).last.seen * b) := (hpart x hx hyx j).trans (early_le hx (D j) hj)
    have h3 := rise_le hx k
    have h4 := G_mono hx hs
    have h5 := G_nonneg hx (D j).last.seen
    rw [le_div_iff₀ (by positivity)] at h2
    have g0 : 0 < x.2 k := hx k
    -- `g * b ≤ 1 / e` and `e ≤ g * a`
    have h6 : e * (x.2 k * b) ≤ 1 := by
      have := mul_le_mul_of_nonneg_right (h3.trans h4) b0.le
      nlinarith [mul_le_mul_of_nonneg_left this he.le]
    have h7 : e * e * b ≤ a := by
      have h8 : x.2 k * (e * e * b) ≤ x.2 k * a := by nlinarith
      exact le_of_mul_le_mul_left h8 g0
    rw [neg_neg, dotProduct_sub, ← log_exp (x.1 ⬝ᵥ (D i).z - x.1 ⬝ᵥ (D j).z)]
    refine log_le_log (by positivity) ?_
    rw [exp_sub, le_div_iff₀ (exp_pos _)]; exact h7
  set M : ℝ := ∑ i, |B| * ∑ k, |(D i).z k|
  have hM : ∀ b : Fin p → ℝ, ‖b‖ ≤ B → ∀ i, |b ⬝ᵥ (D i).z| ≤ M := fun b hb i => by
    have s1 : |b ⬝ᵥ (D i).z| ≤ |B| * ∑ k, |(D i).z k| := by
      rw [mul_sum]
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (((norm_le_pi_norm b k).trans hb).trans (le_abs_self _)) (abs_nonneg _)
    exact s1.trans (single_le_sum (f := fun i => |B| * ∑ k, |(D i).z k|) (fun i _ => mul_nonneg (abs_nonneg _) (sum_nonneg fun _ _ => abs_nonneg _)) (mem_univ i))
  -- *the baseline*, one failure age after another
  set H : ℕ → ℝ := fun k => Nat.rec 0 (fun _ q => exp M * ((1 + q * exp M) / e)) k
  have H0 : ∀ k, 0 ≤ H k := fun k => by
    induction k with
    | zero => exact le_rfl
    | succ k ih => exact mul_nonneg (exp_pos _).le (div_nonneg (by have := mul_nonneg ih (exp_pos M).le; linarith) he.le)
  have bH : ∀ x, Fine x → lateOdds D y ≤ lateOdds D x → ∀ k ≤ m, G x k ≤ H k := fun x hx hyx k => by
    induction k with
    | zero => intro _; simp [G, H]
    | succ k ih =>
      intro hk
      obtain ⟨i, hi⟩ := hD.each ⟨k, hk⟩
      have ho := hD.order i
      rw [hi] at ho
      have h1 := (hpart x hx hyx i).trans (failed_le hx (D i) hi ho).1
      have h2 := abs_le.1 (hM x.1 (bB x hx hyx) i)
      have g1 := ih (by omega)
      have g0 := G_nonneg hx k
      have g2 := G_nonneg hx (k + 1)
      have e1 : exp (x.1 ⬝ᵥ (D i).z) ≤ exp M := exp_le_exp.2 h2.2
      have e2 : exp (-M) ≤ exp (x.1 ⬝ᵥ (D i).z) := exp_le_exp.2 h2.1
      have e0 := exp_pos (x.1 ⬝ᵥ (D i).z)
      simp only at h1
      have h3 : 1 + G x (k + 1) * exp (x.1 ⬝ᵥ (D i).z) ≤ (1 + H k * exp M) / e := by
        rw [le_div_iff₀ (by positivity)] at h1
        rw [le_div_iff₀ he]
        have := mul_le_mul g1 e1 e0.le (H0 k)
        linarith
      have h4 : G x (k + 1) * exp (-M) ≤ (1 + H k * exp M) / e := by linarith [mul_le_mul_of_nonneg_left e2 g2]
      change G x (k + 1) ≤ exp M * ((1 + H k * exp M) / e)
      calc G x (k + 1) = exp M * (G x (k + 1) * exp (-M)) := by rw [mul_left_comm, ← exp_add, add_neg_cancel, exp_zero, mul_one]
        _ ≤ _ := mul_le_mul_of_nonneg_left h4 (exp_pos _).le
  -- the compact set
  set K : Set (Par p m) := {x | ‖x.1‖ ≤ B ∧ ∀ j, e * exp (-M) ≤ x.2 j ∧ x.2 j ≤ H (j + 1)}
  have Kc : IsCompact K := by
    have : K = Metric.closedBall 0 B ×ˢ Set.univ.pi fun j : Fin m => Set.Icc (e * exp (-M)) (H (j + 1)) := by
      ext x; simp only [K, Set.mem_ofPred_eq, Set.mem_prod, Set.mem_pi, Metric.mem_closedBall, dist_zero_right, Set.mem_univ, true_implies, Set.mem_Icc]
    rw [this]; exact (isCompact_closedBall _ _).prod (isCompact_univ_pi fun j => isCompact_Icc)
  have KF : ∀ x ∈ K, Fine x := fun x hx j => (mul_pos he (exp_pos _)).trans_le (hx.2 j).1
  have inK : ∀ x, Fine x → lateOdds D y ≤ lateOdds D x → x ∈ K := fun x hx hyx => by
    refine ⟨bB x hx hyx, fun j => ⟨?_, (rise_le hx j).trans (bH x hx hyx _ j.2)⟩⟩
    obtain ⟨i, hi⟩ := hD.each j
    have ho := hD.order i
    rw [hi] at ho
    have h1 := (hpart x hx hyx i).trans (failed_le hx (D i) hi ho).2.1
    have h2 : exp (x.1 ⬝ᵥ (D i).z) ≤ exp M := exp_le_exp.2 (abs_le.1 (hM x.1 (bB x hx hyx) i)).2
    have h3 : e ≤ x.2 j * exp M := h1.trans (mul_le_mul_of_nonneg_left h2 (hx j).le)
    calc e * exp (-M) ≤ x.2 j * exp M * exp (-M) := mul_le_mul_of_nonneg_right h3 (exp_pos _).le
      _ = x.2 j := by rw [mul_assoc, ← exp_add, add_neg_cancel, exp_zero, mul_one]
  obtain ⟨x, hx, hmax⟩ := Kc.exists_isMaxOn ⟨y, inK y hy le_rfl⟩ ((lik_cont D).mono KF)
  refine ⟨x, KF x hx, fun v hv => ?_⟩
  by_cases hyv : lateOdds D y ≤ lateOdds D v
  · exact hmax (inK v hv hyv)
  · exact (not_le.1 hyv).le.trans (hmax (inK y hy le_rfl))

end Surpyval.SemiparametricOddsLate

#print axioms Surpyval.SemiparametricOddsLate.odds_late_exists
