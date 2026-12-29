import SurpyvalProofs.GeneralProverShares

/-!
# Where a power, and the shares of a sum, rise and fall

Lemma 3 of `docs/proofs/general_prover.rst`. The ranges of `t ^ p` and its derivatives in both arguments are made of `u ^ k * e ^ (p u)` with `u = log t` and `k` = 0, 1, 2 (`_power_log` of the package).

* `power_piece_one`, `power_piece_two`: where these rise and fall in `u`.
* `power_range_zero`, `power_range_one`, `power_range_two`: over `u₀ ≤ u ≤ u₁` and `0 < a₀ ≤ p ≤ a₁` they are between what the code gives; with `far` the lower end of `u` is minus infinity (`t` reaches 0), where they are 0. (For an exponent that can be 0 or less the code takes the product of the ranges of the factors.)
* `share_between`: a row's share of the sum of exponentials.
-/

open Set Real

namespace Surpyval.GeneralProver

/-- `u e ^ (p u)` falls down to `u = -1 / p` and rises from there. -/
theorem power_piece_one {p : ℝ} (hp : 0 < p) : AntitoneOn (fun u => u * exp (p * u)) (Iic (-1 / p)) ∧ MonotoneOn (fun u => u * exp (p * u)) (Ici (-1 / p)) := by
  have d : ∀ u : ℝ, HasDerivAt (fun u => u * exp (p * u)) (exp (p * u) * (1 + p * u)) u := fun u => by
    refine ((hasDerivAt_id u).mul (((hasDerivAt_id u).const_mul p).exp)).congr_deriv ?_
    simp only [id]; ring
  have c : Continuous fun u : ℝ => u * exp (p * u) := by fun_prop
  constructor
  · refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Iic _) c.continuousOn (fun u _ => (d u).hasDerivWithinAt) fun u hu => ?_
    rw [interior_Iic] at hu
    have hu : u < -1 / p := hu
    rw [lt_div_iff₀ hp] at hu
    exact mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (by linarith)
  · refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici _) c.continuousOn (fun u _ => (d u).hasDerivWithinAt) fun u hu => ?_
    rw [interior_Ici] at hu
    have hu : -1 / p < u := hu
    rw [div_lt_iff₀ hp] at hu
    exact mul_nonneg (exp_pos _).le (by linarith)

/-- `u ^ 2 e ^ (p u)` rises up to `u = -2 / p`, falls from there to 0, and rises above 0. -/
theorem power_piece_two {p : ℝ} (hp : 0 < p) : MonotoneOn (fun u => u ^ 2 * exp (p * u)) (Iic (-2 / p)) ∧ AntitoneOn (fun u => u ^ 2 * exp (p * u)) (Icc (-2 / p) 0) ∧ MonotoneOn (fun u => u ^ 2 * exp (p * u)) (Ici 0) := by
  have d : ∀ u : ℝ, HasDerivAt (fun u => u ^ 2 * exp (p * u)) (exp (p * u) * (u * (2 + p * u))) u := fun u => by
    refine ((hasDerivAt_pow 2 u).mul (((hasDerivAt_id u).const_mul p).exp)).congr_deriv ?_
    simp only [id]; push_cast; ring
  have c : Continuous fun u : ℝ => u ^ 2 * exp (p * u) := by fun_prop
  have neg : -2 / p < 0 := div_neg_of_neg_of_pos (by norm_num) hp
  refine ⟨?_, ?_, ?_⟩
  · refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Iic _) c.continuousOn (fun u _ => (d u).hasDerivWithinAt) fun u hu => ?_
    rw [interior_Iic] at hu
    have hu : u < -2 / p := hu
    have h := hu.trans neg
    rw [lt_div_iff₀ hp] at hu
    exact mul_nonneg (exp_pos _).le (mul_nonneg_of_nonpos_of_nonpos h.le (by linarith))
  · refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc _ _) c.continuousOn (fun u _ => (d u).hasDerivWithinAt) fun u hu => ?_
    rw [interior_Icc] at hu
    have h := hu.1
    rw [div_lt_iff₀ hp] at h
    exact mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (mul_nonpos_of_nonpos_of_nonneg hu.2.le (by linarith))
  · refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici _) c.continuousOn (fun u _ => (d u).hasDerivWithinAt) fun u hu => ?_
    rw [interior_Ici] at hu
    have hu : 0 < u := hu
    exact mul_nonneg (exp_pos _).le (by positivity)

variable {u u₀ u₁ p a₀ a₁ : ℝ}

/-- The exponent that makes `e ^ (p v)` the least: the largest for `v < 0`, else the smallest. -/
noncomputable def least (a₀ a₁ v : ℝ) : ℝ := if v < 0 then a₁ else a₀

/-- And the most. -/
noncomputable def most (a₀ a₁ v : ℝ) : ℝ := if v < 0 then a₀ else a₁

lemma least_le (h0 : a₀ ≤ p) (h1 : p ≤ a₁) (v : ℝ) : exp (least a₀ a₁ v * v) ≤ exp (p * v) := by
  refine exp_le_exp.mpr ?_
  unfold least; split_ifs with h
  · exact mul_le_mul_of_nonpos_right h1 h.le
  · exact mul_le_mul_of_nonneg_right h0 (not_lt.mp h)

lemma le_most (h0 : a₀ ≤ p) (h1 : p ≤ a₁) (v : ℝ) : exp (p * v) ≤ exp (most a₀ a₁ v * v) := by
  refine exp_le_exp.mpr ?_
  unfold most; split_ifs with h
  · exact mul_le_mul_of_nonpos_right h0 h.le
  · exact mul_le_mul_of_nonneg_right h1 (not_lt.mp h)

/-- **The range of** `t ^ p`. -/
theorem power_range_zero (ha : 0 < a₀) (h0 : a₀ ≤ p) (h1 : p ≤ a₁) (hu : u ≤ u₁) : (u₀ ≤ u → exp (least a₀ a₁ u₀ * u₀) ≤ exp (p * u)) ∧ exp (p * u) ≤ exp (most a₀ a₁ u₁ * u₁) ∧ 0 < exp (p * u) :=
  have hp := (ha.trans_le h0).le
  ⟨fun h => (least_le h0 h1 u₀).trans (exp_le_exp.mpr (mul_le_mul_of_nonneg_left h hp)), (exp_le_exp.mpr (mul_le_mul_of_nonneg_left hu hp)).trans (le_most h0 h1 u₁), exp_pos _⟩

/-- **The range of** `t ^ p log t`: it rises in `p`. The lowest point `-1 / (e a₀)` counts where `-1 / a₀` is in the range of `u`. -/
theorem power_range_one (ha : 0 < a₀) (h0 : a₀ ≤ p) (h1 : p ≤ a₁) (hu : u ≤ u₁) :
    (u₀ ≤ u → (u₀ ≤ -1 / a₀ ∧ -1 / a₀ ≤ u₁ ∧ -(1 / a₀ * exp (-1)) ≤ u * exp (p * u)) ∨ min (u₀ * exp (a₀ * u₀)) (u₁ * exp (a₀ * u₁)) ≤ u * exp (p * u)) ∧
    (u₀ ≤ u → u * exp (p * u) ≤ max (u₀ * exp (a₁ * u₀)) (u₁ * exp (a₁ * u₁))) ∧
    ((-1 / a₀ ≤ u₁ ∧ -(1 / a₀ * exp (-1)) ≤ u * exp (p * u)) ∨ u₁ * exp (a₀ * u₁) ≤ u * exp (p * u)) ∧ u * exp (p * u) ≤ max 0 (u₁ * exp (a₁ * u₁)) := by
  have hp := ha.trans_le h0
  have rise : ∀ a b : ℝ, a ≤ b → u * exp (a * u) ≤ u * exp (b * u) := fun a b hab => by
    rcases le_total 0 u with h | h
    · exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (mul_le_mul_of_nonneg_right hab h)) h
    · exact mul_le_mul_of_nonpos_left (exp_le_exp.mpr (mul_le_mul_of_nonpos_right hab h)) h
  have low := rise a₀ p h0
  have high := rise p a₁ h1
  obtain ⟨f, r⟩ := power_piece_one ha
  obtain ⟨f', r'⟩ := power_piece_one (hp.trans_le h1)
  have bottom : -(1 / a₀ * exp (-1)) = -1 / a₀ * exp (a₀ * (-1 / a₀)) := by rw [mul_div_cancel₀ _ ha.ne']; ring
  have least : -(1 / a₀ * exp (-1)) ≤ u * exp (a₀ * u) := by
    rw [bottom]
    rcases le_total u (-1 / a₀) with h | h
    · exact f h (mem_Iic.mpr le_rfl) h
    · exact r (mem_Ici.mpr le_rfl) h h
  refine ⟨fun hu0 => ?_, fun hu0 => ?_, ?_, ?_⟩
  · rcases le_total u₀ (-1 / a₀) with a | a
    · rcases le_total (-1 / a₀) u₁ with b | b
      · exact Or.inl ⟨a, b, least.trans low⟩
      · exact Or.inr ((min_le_right _ _).trans ((f (hu.trans b) b hu).trans low))
    · exact Or.inr ((min_le_left _ _).trans ((r a (a.trans hu0) hu0).trans low))
  · rcases le_total u (-1 / a₁) with a | a
    · exact high.trans ((f' (hu0.trans a) a hu0).trans (le_max_left _ _))
    · exact high.trans ((r' a (a.trans hu) hu).trans (le_max_right _ _))
  · rcases le_total (-1 / a₀) u₁ with b | b
    · exact Or.inl ⟨b, least.trans low⟩
    · exact Or.inr ((f (hu.trans b) b hu).trans low)
  · rcases le_total u 0 with h | h
    · exact (mul_nonpos_of_nonpos_of_nonneg h (exp_pos _).le).trans (le_max_left _ _)
    · have n : -1 / a₁ ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by norm_num) (hp.le.trans h1)
      exact high.trans ((r' (n.trans h) (n.trans (h.trans hu)) hu).trans (le_max_right _ _))

/-- **The range of** `t ^ p (log t) ^ 2`: it falls in `p` for `u < 0` and rises for `u > 0`. The highest point below 0, `(2 / a₀) ^ 2 e ^ (-2)`, counts where `-2 / a₀` is in the range of `u`. -/
theorem power_range_two (ha : 0 < a₀) (h0 : a₀ ≤ p) (h1 : p ≤ a₁) (hu : u ≤ u₁) :
    (u₀ ≤ u → ((u₀ ≤ 0 ∧ 0 ≤ u₁) ∨ min (u₀ ^ 2 * exp (least a₀ a₁ u₀ * u₀)) (u₁ ^ 2 * exp (least a₀ a₁ u₁ * u₁)) ≤ u ^ 2 * exp (p * u))) ∧
    (u₀ ≤ u → (u₀ ≤ -2 / a₀ ∧ -2 / a₀ ≤ u₁ ∧ u ^ 2 * exp (p * u) ≤ max ((2 / a₀) ^ 2 * exp (-2)) (u₁ ^ 2 * exp (most a₀ a₁ u₁ * u₁))) ∨ u ^ 2 * exp (p * u) ≤ max (u₀ ^ 2 * exp (most a₀ a₁ u₀ * u₀)) (u₁ ^ 2 * exp (most a₀ a₁ u₁ * u₁))) ∧
    ((-2 / a₀ ≤ u₁ ∧ u ^ 2 * exp (p * u) ≤ max ((2 / a₀) ^ 2 * exp (-2)) (u₁ ^ 2 * exp (most a₀ a₁ u₁ * u₁))) ∨ u ^ 2 * exp (p * u) ≤ u₁ ^ 2 * exp (most a₀ a₁ u₁ * u₁)) ∧ 0 ≤ u ^ 2 * exp (p * u) := by
  have hp := ha.trans_le h0
  have sq : ∀ v : ℝ, 0 ≤ v ^ 2 := fun v => sq_nonneg v
  obtain ⟨r, f, s⟩ := power_piece_two ha
  obtain ⟨r₁, f₁, s₁⟩ := power_piece_two (hp.trans_le h1)
  obtain ⟨-, -, sp⟩ := power_piece_two hp
  have n : -2 / a₀ < 0 := div_neg_of_neg_of_pos (by norm_num) ha
  have le' : ∀ v, v ^ 2 * exp (least a₀ a₁ v * v) ≤ v ^ 2 * exp (p * v) := fun v => mul_le_mul_of_nonneg_left (least_le h0 h1 v) (sq v)
  have most' : ∀ v, v ^ 2 * exp (p * v) ≤ v ^ 2 * exp (most a₀ a₁ v * v) := fun v => mul_le_mul_of_nonneg_left (le_most h0 h1 v) (sq v)
  have top : (2 / a₀) ^ 2 * exp (-2) = (-2 / a₀) ^ 2 * exp (a₀ * (-2 / a₀)) := by rw [mul_div_cancel₀ _ ha.ne']; ring
  have above : 0 ≤ u → u ^ 2 * exp (p * u) ≤ u₁ ^ 2 * exp (most a₀ a₁ u₁ * u₁) := fun h => (sp h (h.trans hu) hu).trans (most' u₁)
  have below : u < 0 → u ^ 2 * exp (p * u) ≤ u ^ 2 * exp (a₀ * u) := fun h => by have := most' u; rwa [most, ite_eq_left h] at this
  have under : u < 0 → u ^ 2 * exp (p * u) ≤ (2 / a₀) ^ 2 * exp (-2) := fun h => (below h).trans (by
    rw [top]
    rcases le_total u (-2 / a₀) with k | k
    · exact r k (mem_Iic.mpr le_rfl) k
    · exact f ⟨le_rfl, n.le⟩ ⟨k, h.le⟩ k)
  have up : -2 / a₀ ≤ u₁ → u ^ 2 * exp (p * u) ≤ max ((2 / a₀) ^ 2 * exp (-2)) (u₁ ^ 2 * exp (most a₀ a₁ u₁ * u₁)) := fun _ => by
    rcases lt_or_ge u 0 with h | h
    · exact (under h).trans (le_max_left _ _)
    · exact (above h).trans (le_max_right _ _)
  have early : u₁ ≤ -2 / a₀ → u ^ 2 * exp (p * u) ≤ u₁ ^ 2 * exp (most a₀ a₁ u₁ * u₁) := fun b => by
    have h1' : u₁ < 0 := b.trans_lt n
    have := (below (hu.trans_lt h1')).trans (r (hu.trans b) b hu)
    rwa [most, ite_eq_left h1']
  refine ⟨fun hu0 => ?_, fun hu0 => ?_, ?_, mul_nonneg (sq u) (exp_pos _).le⟩
  · rcases le_or_gt u₀ 0 with a | a
    · rcases le_or_gt 0 u₁ with b | b
      · exact Or.inl ⟨a, b⟩
      · refine Or.inr ?_
        have hn : u < 0 := hu.trans_lt b
        have k : u ^ 2 * exp (a₁ * u) ≤ u ^ 2 * exp (p * u) := by have := le' u; rwa [least, ite_eq_left hn] at this
        refine le_trans ?_ k
        have l0 : least a₀ a₁ u₀ = a₁ := ite_eq_left (hu0.trans_lt hn)
        have l1 : least a₀ a₁ u₁ = a₁ := ite_eq_left b
        rw [l0, l1]
        rcases le_total u (-2 / a₁) with h | h
        · exact (min_le_left _ _).trans (r₁ (hu0.trans h) h hu0)
        · exact (min_le_right _ _).trans (f₁ ⟨h, hn.le⟩ ⟨h.trans hu, b.le⟩ hu)
    · exact Or.inr ((min_le_left _ _).trans ((le' u₀).trans (sp a.le (a.le.trans hu0) hu0)))
  · rcases le_total (-2 / a₀) u₁ with b | b
    · rcases le_total u₀ (-2 / a₀) with a | a
      · exact Or.inl ⟨a, b, up b⟩
      · refine Or.inr ?_
        rcases lt_or_ge u 0 with h | h
        · have h0' : u₀ < 0 := hu0.trans_lt h
          have := (below h).trans (f ⟨a, h0'.le⟩ ⟨a.trans hu0, h.le⟩ hu0)
          rw [show most a₀ a₁ u₀ = a₀ from ite_eq_left h0']; exact this.trans (le_max_left _ _)
        · exact (above h).trans (le_max_right _ _)
    · exact Or.inr ((early b).trans (le_max_right _ _))
  · rcases le_total (-2 / a₀) u₁ with b | b
    · exact Or.inl ⟨b, up b⟩
    · exact Or.inr (early b)

/-- **A share of a sum** rises in its own row and falls in the others: with each `e q` between `l q ≥ 0` and `h q`. -/
theorem share_between {m : ℕ} {e l h : Fin m → ℝ} (l0 : ∀ q, 0 ≤ l q) (lo : ∀ q, l q ≤ e q) (hi : ∀ q, e q ≤ h q) (r : Fin m) :
    l r / (l r + ∑ q ∈ Finset.univ.erase r, h q) ≤ e r / ∑ q, e q ∧ e r / ∑ q, e q ≤ h r / (h r + ∑ q ∈ Finset.univ.erase r, l q) := by
  have key : ∀ {a b s t : ℝ}, 0 ≤ a → a ≤ b → 0 ≤ s → s ≤ t → a / (a + t) ≤ b / (b + s) := fun {a b s t} ha hab hs hst => by
    rcases ha.eq_or_lt with rfl | a0
    · rw [zero_div]; positivity
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    nlinarith [mul_le_mul hab hst hs (ha.trans hab)]
  have split : ∑ q, e q = e r + ∑ q ∈ Finset.univ.erase r, e q := (Finset.add_sum_erase _ _ (Finset.mem_univ r)).symm
  have e0 := fun q => (l0 q).trans (lo q)
  rw [split]
  exact ⟨key (l0 r) (lo r) (Finset.sum_nonneg fun q _ => e0 q) (Finset.sum_le_sum fun q _ => hi q), key (e0 r) (hi r) (Finset.sum_nonneg fun q _ => l0 q) (Finset.sum_le_sum fun q _ => lo q)⟩

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.power_piece_one
#print axioms Surpyval.GeneralProver.power_piece_two
#print axioms Surpyval.GeneralProver.power_range_zero
#print axioms Surpyval.GeneralProver.power_range_one
#print axioms Surpyval.GeneralProver.power_range_two
#print axioms Surpyval.GeneralProver.share_between
