import SurpyvalProofs.AdditiveWeibullFar

/-!
# A highest point over a closed range of shapes

The step that Theorems 5, 10 and 15 of `docs/proofs/additive_weibull.rst` share. `Range fam lo hi` says what is used of a family of baselines over the shapes from `lo` to `hi`:
the hazard and the cumulative hazard are `t` times functions `A`, `C` of the shape and the age that are continuous in the shape, and the hazard rises or falls. Where some
failure is in a balance, the log-likelihood then has a highest point over these shapes, every `t` and every coefficient: `best_on_range`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveWeibullShapes

open Surpyval.AdditiveDefinitions Surpyval.AdditiveWeibullData Surpyval.AdditiveWeibullFar

set_option linter.unusedSectionVars false

/-- A family of baselines over the shapes from `lo` to `hi`. -/
structure Range (fam : ℝ → ℝ → Base) (A C : ℝ → ℝ → ℝ) (lo hi : ℝ) : Prop where
  good : ∀ s ∈ Icc lo hi, ∀ t, 0 < t → Good (fam s t)
  mono : ∀ s ∈ Icc lo hi, ∀ t, 0 < t → AdditiveWeibullData.Rises (fam s t) ∨ AdditiveWeibullData.Falls (fam s t)
  haz : ∀ s ∈ Icc lo hi, ∀ t x, 0 < x → (fam s t).haz x = t * A s x
  cum : ∀ s ∈ Icc lo hi, ∀ t x, 0 ≤ x → (fam s t).cum x = t * C s x
  contA : ∀ x, 0 < x → ContinuousOn (fun s => A s x) (Icc lo hi)
  contC : ∀ x, 0 ≤ x → ContinuousOn (fun s => C s x) (Icc lo hi)

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {p : ℕ} {D : WatchData ι p} {fam : ℝ → ℝ → Base} {A C : ℝ → ℝ → ℝ} {lo hi : ℝ}

lemma half_pos_real {x : ℝ} (h : 0 < x) : 0 < x / 2 := by linarith

/-- Finitely many functions that are continuous on a closed range have one bound. -/
lemma common_bound {κ : Type*} [Fintype κ] {f : κ → ℝ → ℝ} (h : ∀ i, ContinuousOn (f i) (Icc lo hi)) : ∃ M, 1 ≤ M ∧ ∀ i, ∀ s ∈ Icc lo hi, f i s ≤ M := by
  have := fun i => isCompact_Icc.exists_bound_of_continuousOn (h i)
  choose M hM using this
  have h0 : ∀ i, M i ≤ ∑ j, |M j| := fun i => (le_abs_self _).trans (Finset.single_le_sum (f := fun j => |M j|) (fun j _ => abs_nonneg _) (Finset.mem_univ i))
  exact ⟨1 + ∑ j, |M j|, le_add_of_nonneg_right (Finset.sum_nonneg fun j _ => abs_nonneg _), fun i s hs =>
    (le_abs_self _).trans ((hM i s hs).trans ((h0 i).trans (by linarith)))⟩

/-- One that is above 0 all along is above a number above 0. -/
lemma positive_bound {f : ℝ → ℝ} (h : ContinuousOn f (Icc lo hi)) (h0 : ∀ s ∈ Icc lo hi, 0 < f s) : ∃ c, 0 < c ∧ ∀ s ∈ Icc lo hi, c ≤ f s := by
  rcases (Icc lo hi).eq_empty_or_nonempty with e | ne
  · exact ⟨1, one_pos, fun s hs => by rw [e] at hs; exact hs.elim⟩
  · obtain ⟨s, hs, hm⟩ := isCompact_Icc.exists_isMinOn ne h
    exact ⟨f s, h0 s hs, fun u hu => hm hu⟩

/-- `C₀ + N₁ log t + N₂ max (0, log (U t)) - c t` is below any level near 0 and far out. -/
lemma scale_bounds {C₀ N₁ N₂ U c M : ℝ} (h1 : 0 < N₁) (h2 : 0 ≤ N₂) (hU : 0 < U) (hc : 0 < c) :
    ∃ t₁ t₂, 0 < t₁ ∧ ∀ t, 0 < t → M ≤ C₀ + N₁ * log t + N₂ * max 0 (log (U * t)) - c * t → t₁ ≤ t ∧ t ≤ t₂ := by
  -- the logs are under `(c / 2) t` and a constant
  obtain ⟨K, hK0, hK⟩ : ∃ K, 0 ≤ K ∧ ∀ t, 0 < t → N₁ * log t + N₂ * max 0 (log (U * t)) ≤ c / 2 * t + K := by
    refine ⟨N₁ * |log (c / (4 * N₁))| + N₂ * |log (c / (4 * (N₂ + 1) * U))|, by positivity, fun t ht => ?_⟩
    have k1 : N₁ * log t ≤ c / 4 * t + N₁ * |log (c / (4 * N₁))| := by
      have a := log_le_sub_one_of_pos (show 0 < c / (4 * N₁) * t by positivity)
      rw [log_mul (by positivity) ht.ne'] at a
      have b := neg_abs_le (log (c / (4 * N₁)))
      have : N₁ * (c / (4 * N₁) * t) = c / 4 * t := by field_simp
      nlinarith
    have k2 : N₂ * max 0 (log (U * t)) ≤ c / 4 * t + N₂ * |log (c / (4 * (N₂ + 1) * U))| := by
      have a := log_le_sub_one_of_pos (show 0 < c / (4 * (N₂ + 1) * U) * (U * t) by positivity)
      rw [log_mul (by positivity) (by positivity)] at a
      have b := neg_abs_le (log (c / (4 * (N₂ + 1) * U)))
      have e : c / (4 * (N₂ + 1) * U) * (U * t) = c * t / (4 * (N₂ + 1)) := by field_simp
      have m : max 0 (log (U * t)) ≤ c * t / (4 * (N₂ + 1)) + |log (c / (4 * (N₂ + 1) * U))| :=
        max_le (by positivity) (by rw [e] at a; linarith)
      have := mul_le_mul_of_nonneg_left m h2
      have e2 : N₂ * (c * t / (4 * (N₂ + 1))) ≤ c / 4 * t := by
        have : N₂ * (c * t / (4 * (N₂ + 1))) = N₂ / (N₂ + 1) * (c / 4 * t) := by field_simp
        rw [this]
        exact mul_le_of_le_one_left (by positivity) ((div_le_one (by linarith)).2 (by linarith))
      linarith
    linarith
  set t₂ := 2 * (C₀ + K - M) / c with ht2
  have up : ∀ t, 0 < t → M ≤ C₀ + N₁ * log t + N₂ * max 0 (log (U * t)) - c * t → t ≤ t₂ := fun t ht h => by
    have := hK t ht
    rw [ht2, le_div_iff₀ hc]; linarith
  refine ⟨exp ((M - C₀ - N₂ * |log (U * max t₂ 1)|) / N₁), t₂, exp_pos _, fun t ht h => ⟨?_, up t ht h⟩⟩
  rw [← le_log_iff_exp_le ht, div_le_iff₀ h1]
  have l : max 0 (log (U * t)) ≤ |log (U * max t₂ 1)| := by
    refine max_le (abs_nonneg _) (le_trans (log_le_log (by positivity) ?_) (le_abs_self _))
    exact mul_le_mul_of_nonneg_left ((up t ht h).trans (le_max_left _ _)) hU.le
  nlinarith [mul_le_mul_of_nonneg_left l h2, mul_pos hc ht]

/-- The coefficients are bounded where what the units see of them is. -/
lemma coef_bound (hI : D.Independent) : ∃ K, 0 ≤ K ∧ ∀ (β : Fin p → ℝ) (R : ℝ), (∀ i, |β ⬝ᵥ D.z i| ≤ R) → 0 ≤ R → ‖β‖ ≤ K * R := by
  let L : (Fin p → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun β i => β ⬝ᵥ D.z i
      map_add' := fun a b => by funext i; simp [add_dotProduct]
      map_smul' := fun c a => by funext i; simp [smul_dotProduct] }
  have inj : Function.Injective L := (injective_iff_map_eq_zero L).2 fun β h => hI β fun i => congrFun h i
  obtain ⟨K, -, hK⟩ := (LinearMap.injective_iff_antilipschitz L).1 inj
  refine ⟨K, K.2, fun β R h hR => ?_⟩
  have := hK.le_mul_dist β 0
  rw [dist_zero_right, map_zero, dist_zero_right] at this
  exact this.trans (mul_le_mul_of_nonneg_left ((pi_norm_le_iff_of_nonneg hR).2 fun i => by rw [Real.norm_eq_abs]; exact h i) K.2)

/-- The likelihood, which is 0 where a failure's hazard is. -/
noncomputable def lik (D : WatchData ι p) (B : Base) (β : Fin p → ℝ) : ℝ := (∏ i ∈ D.failed, D.haz B β i ^ D.n i) * exp (-∑ i, D.n i * D.loss B β i)

lemma lik_eq {B : Base} {β : Fin p → ℝ} (h : ∀ i ∈ D.failed, 0 < D.haz B β i) : lik D B β = exp (D.logLik B β) := by
  rw [lik, WatchData.logLik, sub_eq_add_neg, exp_add, exp_sum]
  congr 1
  exact Finset.prod_congr rfl fun i hi => by rw [rpow_def_of_pos (h i hi), mul_comm]

variable (hR : Range fam A C lo hi)
include hR

lemma loss_nonneg (hD : D.Legal) {s t : ℝ} (hs : s ∈ Icc lo hi) (ht : 0 < t) {β : Fin p → ℝ} (h : D.InSupport (fam s t) β) (i : ι) : 0 ≤ D.loss (fam s t) β i := by
  have := (WatchData.additive_loss_nonneg hD (hR.good s hs t ht) h i).2
  rcases hR.mono s hs t ht with h | h
  · exact (this.1 h).1
  · exact (this.2 h).1

/-- One number `U` with every unit's hazard of the baseline, and what (b) asks, below `U t`. -/
lemma hazard_bound (hD : D.Legal) : ∃ U, 1 ≤ U ∧ ∀ s ∈ Icc lo hi, ∀ t, 0 < t → ∀ i, (fam s t).haz (D.x i) ≤ U * t ∧
    ∀ B : Finset ι, theta B i * D.time i * D.shift (fam s t) i ≤ U * t := by
  obtain ⟨M, hM1, hM⟩ := common_bound fun i => hR.contA (D.x i) (hD.x_pos i)
  set X := ∑ i, D.x i with hX
  have X0 : 0 ≤ X := Finset.sum_nonneg fun i _ => (hD.x_pos i).le
  refine ⟨M * (1 + X), by nlinarith, fun s hs t ht i => ?_⟩
  have h1 : (fam s t).haz (D.x i) ≤ M * t := by
    rw [hR.haz s hs t _ (hD.x_pos i), mul_comm M]; exact mul_le_mul_of_nonneg_left (hM i s hs) ht.le
  have M0 : 0 < M := by linarith
  refine ⟨h1.trans (by nlinarith [mul_nonneg (mul_pos M0 ht).le X0]), fun B => ?_⟩
  obtain ⟨a1, a2⟩ := theta_time_le hD B i
  have xi : D.x i ≤ X := Finset.single_le_sum (f := D.x) (fun j _ => (hD.x_pos j).le) (Finset.mem_univ i)
  have sh : D.shift (fam s t) i ≤ M * t := by
    rcases hR.mono s hs t ht with h | h
    · exact (WatchData.shift_rise hD (hR.good s hs t ht) h i).2.trans h1
    · exact (WatchData.shift_fall hD (hR.good s hs t ht) h i).trans (by positivity)
  calc _ ≤ theta B i * D.time i * (M * t) := mul_le_mul_of_nonneg_left sh a1.le
    _ ≤ X * (M * t) := mul_le_mul_of_nonneg_right (a2.trans xi) (by positivity)
    _ ≤ _ := by nlinarith [mul_pos M0 ht]

/-- Over these shapes the points above a level have `t` between two numbers above 0, and bounded coefficients. -/
lemma level_bounded (hD : D.Legal) (hI : D.Independent) {f : ι} (hf : f ∈ D.failed) {Bf : Finset ι} {v : ι → ℝ} (hb : Balance D Bf v) (hm : f ∈ Bf) (M : ℝ) :
    ∃ t₁ t₂ K, 0 < t₁ ∧ ∀ s ∈ Icc lo hi, ∀ t, 0 < t → ∀ β, D.Finite (fam s t) β → M ≤ D.logLik (fam s t) β → t₁ ≤ t ∧ t ≤ t₂ ∧ ‖β‖ ≤ K := by
  obtain ⟨U, U1, hU⟩ := hazard_bound hR hD
  have U0 : 0 < U := by linarith
  have hJ : ({f} : Finset ι) ⊆ D.failed := Finset.singleton_subset_iff.2 hf
  have vf := hb.pos f hm
  set V := ∑ i ∈ Bf, v i / v f with hV
  have V0 : 0 < V := Finset.sum_pos (fun i hi => div_pos (hb.pos i hi) vf) ⟨f, hm⟩
  -- what the balance loses
  obtain ⟨c, c0, hc⟩ : ∃ c, 0 < c ∧ ∀ s ∈ Icc lo hi, ∀ t, 0 < t → ∀ β, D.Finite (fam s t) β → c * t ≤ ∑ i ∈ Bf, half D Bf {f} i * D.loss (fam s t) β i := by
    have co : ContinuousOn (fun s => ∑ i ∈ Bf, v i / D.time i * (C s (D.x i) - C s (D.e i))) (Icc lo hi) :=
      continuousOn_finsetSum _ fun i _ => continuousOn_const.mul ((hR.contC _ (hD.x_pos i).le).sub (hR.contC _ (hD.e_nonneg i)))
    obtain ⟨c, c0, hc⟩ := positive_bound co fun s hs => Finset.sum_pos (fun i hi => mul_pos (div_pos (hb.pos i hi) (hD.time_pos i)) (by
      have := (hR.good s hs 1 one_pos).cum_lt (hD.e_nonneg i) (hD.e_lt i)
      rw [hR.cum s hs 1 _ (hD.x_pos i).le, hR.cum s hs 1 _ (hD.e_nonneg i)] at this
      linarith)) ⟨f, hm⟩
    have l := least_pos (J := {f}) hD hb ⟨f, hm⟩
    refine ⟨least D Bf {f} v ⟨f, hm⟩ * c, mul_pos l c0, fun s hs t ht β hβ => ?_⟩
    refine le_trans ?_ (balance_loss hD (loss_nonneg hR hD hs ht hβ.1) hb ⟨f, hm⟩)
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ l.le
    have e : ∑ i ∈ Bf, v i / D.time i * ((fam s t).cum (D.x i) - (fam s t).cum (D.e i)) = (∑ i ∈ Bf, v i / D.time i * (C s (D.x i) - C s (D.e i))) * t := by
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => by rw [hR.cum s hs t _ (hD.x_pos i).le, hR.cum s hs t _ (hD.e_nonneg i)]; ring
    rw [e]; exact mul_le_mul_of_nonneg_right (hc s hs) ht.le
  obtain ⟨t₁, t₂, t10, ht12⟩ := scale_bounds (C₀ := D.n f * log (V * U) - ∑ i ∈ D.failed \ {f}, D.n i * log (theta Bf i * D.time i)) (N₁ := D.n f)
    (N₂ := ∑ i ∈ D.failed \ {f}, D.n i) (U := U) (c := c) (M := M) (hD.n_pos f) (Finset.sum_nonneg fun i _ => (hD.n_pos i).le) U0 c0
  have scale : ∀ s ∈ Icc lo hi, ∀ t, 0 < t → ∀ β, D.Finite (fam s t) β → M ≤ D.logLik (fam s t) β → t₁ ≤ t ∧ t ≤ t₂ := fun s hs t ht β hβ hM => by
    refine ht12 t ht (hM.trans ?_)
    have P := parts hD hβ (loss_nonneg hR hD hs ht hβ.1) (B := Bf) hJ (a := fun _ => V * U) (u := t) (U := U * t) ht (by positivity) (fun g hg => by
      rw [Finset.mem_singleton.1 hg]
      refine ⟨by positivity, (haz_le hb hβ.1 hm).trans ?_⟩
      rw [hV, Finset.sum_mul, Finset.sum_mul]
      refine Finset.sum_le_sum fun i hi => ?_
      have := (hU s hs t ht i).1
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left this (div_pos (hb.pos i hi) vf).le) (fun i _ => (hU s hs t ht i).2 Bf) (hc s hs t ht β hβ)
    simp only [Finset.sum_singleton] at P
    linarith
  -- the coefficients: one unit at a time
  obtain ⟨K, K0, hK⟩ := coef_bound (D := D) hI
  set W := ∑ i ∈ D.failed, D.n i * |log (D.time i / 2)| + (∑ i ∈ D.failed, D.n i * |log (D.time i)|) + (∑ i ∈ D.failed, D.n i) * |log (U * t₂)| + |M| with hW
  have W0 : 0 ≤ W := by
    have h1 : ∀ g : ι → ℝ, (∀ i, 0 ≤ g i) → 0 ≤ ∑ i ∈ D.failed, D.n i * g i := fun g hg => Finset.sum_nonneg fun i _ => mul_nonneg (hD.n_pos i).le (hg i)
    have h2 : 0 ≤ ∑ i ∈ D.failed, D.n i := Finset.sum_nonneg fun i _ => (hD.n_pos i).le
    have := h1 (fun i => |log (D.time i / 2)|) fun i => abs_nonneg _
    have := h1 (fun i => |log (D.time i)|) fun i => abs_nonneg _
    positivity
  have n2 : ∀ i, 0 < D.n i / 2 * D.time i := fun i => mul_pos (half_pos_real (hD.n_pos i)) (hD.time_pos i)
  refine ⟨t₁, t₂, K * (|U * t₂| + ∑ i, W / (D.n i / 2 * D.time i)), t10, fun s hs t ht β hβ hM => ?_⟩
  obtain ⟨h1, h2⟩ := scale s hs t ht β hβ hM
  refine ⟨h1, h2, hK β _ (fun i => ?_) (add_nonneg (abs_nonneg _) (Finset.sum_nonneg fun i _ => div_nonneg W0 (n2 i).le))⟩
  have low : -(U * t₂) ≤ β ⬝ᵥ D.z i := by
    have a := (hβ.1 i).1
    have b := (hU s hs t ht i).1
    rw [WatchData.haz] at a
    nlinarith [mul_le_mul_of_nonneg_left h2 U0.le]
  have hG := loss_nonneg hR hD hs ht hβ.1
  have up : D.n i / 2 * D.time i * (β ⬝ᵥ D.z i) ≤ W := by
    have P := parts hD hβ hG (B := {i}) (Finset.empty_subset D.failed) (a := fun _ => 1) (u := 1) (U := U * t) one_pos (by positivity) (by simp)
      (fun j _ => (hU s hs t ht j).2 {i}) (le_refl _)
    simp only [Finset.sum_empty, Finset.sdiff_empty, zero_mul, zero_add, zero_sub, Finset.sum_singleton] at P
    have g : D.time i * (β ⬝ᵥ D.z i) ≤ D.loss (fam s t) β i := by
      have := (hR.good s hs t ht).cum_lt (hD.e_nonneg i) (hD.e_lt i)
      rw [WatchData.loss]; linarith
    have hh : D.n i / 2 * D.loss (fam s t) β i ≤ half D {i} ∅ i * D.loss (fam s t) β i := by
      refine mul_le_mul_of_nonneg_right ?_ (hG i)
      rw [half]; split_ifs
      · exact le_rfl
      · linarith [hD.n_pos i]
    have m : max 0 (log (U * t)) ≤ |log (U * t₂)| := by
      refine max_le (abs_nonneg _) ((log_le_log (by positivity) (mul_le_mul_of_nonneg_left h2 U0.le)).trans (le_abs_self _))
    have n1 : 0 ≤ ∑ i ∈ D.failed, D.n i := Finset.sum_nonneg fun i _ => (hD.n_pos i).le
    have lg : -∑ j ∈ D.failed, D.n j * log (theta {i} j * D.time j) ≤ ∑ j ∈ D.failed, D.n j * |log (D.time j / 2)| + ∑ j ∈ D.failed, D.n j * |log (D.time j)| := by
      rw [← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun j _ => ?_
      have nj := hD.n_pos j
      have a1 := neg_abs_le (log (D.time j / 2))
      have a2 := neg_abs_le (log (D.time j))
      have a3 := abs_nonneg (log (D.time j / 2))
      have a4 := abs_nonneg (log (D.time j))
      rw [theta]; split_ifs
      · rw [show 1 / 2 * D.time j = D.time j / 2 by ring]; nlinarith
      · rw [one_mul]; nlinarith
    have := mul_le_mul_of_nonneg_left m n1
    have := mul_le_mul_of_nonneg_left g (half_pos_real (hD.n_pos i)).le
    have := neg_abs_le M
    rw [hW]
    nlinarith
  have s0 : W / (D.n i / 2 * D.time i) ≤ ∑ i, W / (D.n i / 2 * D.time i) :=
    Finset.single_le_sum (f := fun i => W / (D.n i / 2 * D.time i)) (fun j _ => div_nonneg W0 (n2 j).le) (Finset.mem_univ i)
  have up' : β ⬝ᵥ D.z i ≤ W / (D.n i / 2 * D.time i) := (le_div_iff₀ (n2 i)).2 (by linarith)
  have := le_abs_self (U * t₂)
  have := div_nonneg W0 (n2 i).le
  have := abs_nonneg (U * t₂)
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- **A highest point over a closed range of shapes**, if some failure is in a balance, and some member with a shape of the range has a log-likelihood. -/
theorem best_on_range (hD : D.Legal) (hI : D.Independent) {f : ι} (hf : f ∈ D.failed) {Bf : Finset ι} {v : ι → ℝ} (hb : Balance D Bf v) (hm : f ∈ Bf)
    (hne : (Icc lo hi).Nonempty) :
    ∃ s ∈ Icc lo hi, ∃ t, 0 < t ∧ ∃ β, D.Finite (fam s t) β ∧ ∀ s' ∈ Icc lo hi, ∀ t', 0 < t' → ∀ β', D.Finite (fam s' t') β' →
      D.logLik (fam s' t') β' ≤ D.logLik (fam s t) β := by
  -- one member, with no coefficients
  obtain ⟨s₀, hs₀⟩ := hne
  have F0 : D.Finite (fam s₀ 1) 0 := by
    have g := hR.good s₀ hs₀ 1 one_pos
    refine ⟨fun i => ⟨?_, ?_, ?_⟩, fun i _ => ?_⟩
    · simpa [WatchData.haz] using (g.haz_pos _ (hD.x_pos i)).le
    · simpa [WatchData.cumAt] using g.cum_nonneg (hD.x_pos i).le
    · simpa [WatchData.cumAt] using g.cum_nonneg (hD.e_nonneg i)
    · simpa [WatchData.haz] using g.haz_pos _ (hD.x_pos i)
  set M := D.logLik (fam s₀ 1) 0 with hM
  obtain ⟨t₁, t₂, K, t10, hK⟩ := level_bounded hR hD hI hf hb hm M
  let Box : Set (ℝ × ℝ × (Fin p → ℝ)) := Icc lo hi ×ˢ (Icc t₁ t₂ ×ˢ Metric.closedBall 0 K)
  have cBox : IsCompact Box := isCompact_Icc.prod (isCompact_Icc.prod (isCompact_closedBall _ _))
  -- the hazards and the cumulative hazards are continuous on the box
  have cz : ∀ i, Continuous fun y : ℝ × ℝ × (Fin p → ℝ) => y.2.2 ⬝ᵥ D.z i := fun i =>
    (continuous_snd.comp continuous_snd).dotProduct continuous_const
  have ct : Continuous fun y : ℝ × ℝ × (Fin p → ℝ) => y.2.1 := continuous_fst.comp continuous_snd
  have ch : ∀ i, ContinuousOn (fun y : ℝ × ℝ × (Fin p → ℝ) => D.haz (fam y.1 y.2.1) y.2.2 i) Box := fun i => by
    have : ContinuousOn (fun y : ℝ × ℝ × (Fin p → ℝ) => y.2.1 * A y.1 (D.x i) + y.2.2 ⬝ᵥ D.z i) Box :=
      (ct.continuousOn.mul ((hR.contA _ (hD.x_pos i)).comp (s := Box) continuousOn_fst fun y (hy : y ∈ Box) => hy.1)).add (cz i).continuousOn
    exact this.congr fun y hy => by simp only [WatchData.haz, hR.haz _ hy.1 _ _ (hD.x_pos i)]
  have cc : ∀ x, 0 ≤ x → ContinuousOn (fun y : ℝ × ℝ × (Fin p → ℝ) => (fam y.1 y.2.1).cum x) Box := fun x hx => by
    have : ContinuousOn (fun y : ℝ × ℝ × (Fin p → ℝ) => y.2.1 * C y.1 x) Box :=
      ct.continuousOn.mul ((hR.contC _ hx).comp (s := Box) continuousOn_fst fun y (hy : y ∈ Box) => hy.1)
    exact this.congr fun y hy => by simp only [hR.cum _ hy.1 _ _ hx]
  have ca : ∀ i x, 0 ≤ x → ContinuousOn (fun y : ℝ × ℝ × (Fin p → ℝ) => D.cumAt (fam y.1 y.2.1) y.2.2 i x) Box := fun i x hx =>
    (cc x hx).add (continuous_const.mul (cz i)).continuousOn
  have cl : ∀ i, ContinuousOn (fun y : ℝ × ℝ × (Fin p → ℝ) => D.loss (fam y.1 y.2.1) y.2.2 i) Box := fun i =>
    ((cc _ (hD.x_pos i).le).sub (cc _ (hD.e_nonneg i))).add (continuous_const.mul (cz i)).continuousOn
  let Sup : Set (ℝ × ℝ × (Fin p → ℝ)) := Box ∩ {y | D.InSupport (fam y.1 y.2.1) y.2.2}
  have clS : IsClosed Sup := by
    have e : Sup = ⋂ i, (Box ∩ (fun y => D.haz (fam y.1 y.2.1) y.2.2 i) ⁻¹' Ici 0) ∩ ((Box ∩ (fun y => D.cumAt (fam y.1 y.2.1) y.2.2 i (D.x i)) ⁻¹' Ici 0) ∩
        (Box ∩ (fun y => D.cumAt (fam y.1 y.2.1) y.2.2 i (D.e i)) ⁻¹' Ici 0)) := by
      ext y
      simp only [Sup, mem_inter_iff, mem_setOf_eq, WatchData.InSupport, mem_iInter, mem_preimage, mem_Ici]
      exact ⟨fun h i => ⟨⟨h.1, (h.2 i).1⟩, ⟨h.1, (h.2 i).2.1⟩, h.1, (h.2 i).2.2⟩, fun h => ⟨(h f).1.1, fun i => ⟨(h i).1.2, (h i).2.1.2, (h i).2.2.2⟩⟩⟩
    rw [e]
    exact isClosed_iInter fun i => ((ch i).preimage_isClosed_of_isClosed cBox.isClosed isClosed_Ici).inter
      (((ca i _ (hD.x_pos i).le).preimage_isClosed_of_isClosed cBox.isClosed isClosed_Ici).inter
        ((ca i _ (hD.e_nonneg i)).preimage_isClosed_of_isClosed cBox.isClosed isClosed_Ici))
  have cS : IsCompact Sup := cBox.of_isClosed_subset clS inter_subset_left
  have inS : ∀ s ∈ Icc lo hi, ∀ t, 0 < t → ∀ β, D.Finite (fam s t) β → M ≤ D.logLik (fam s t) β → (s, t, β) ∈ Sup := fun s hs t ht β h1 h2 => by
    obtain ⟨a, b, c⟩ := hK s hs t ht β h1 h2
    exact ⟨⟨hs, ⟨a, b⟩, mem_closedBall_zero_iff.2 c⟩, h1.1⟩
  have cL : ContinuousOn (fun y : ℝ × ℝ × (Fin p → ℝ) => lik D (fam y.1 y.2.1) y.2.2) Sup := by
    refine ContinuousOn.mul (continuousOn_finsetProd _ fun i _ => ((ch i).mono inter_subset_left).rpow_const fun y _ => Or.inr (hD.n_pos i).le) ?_
    exact Real.continuous_exp.comp_continuousOn (continuousOn_finsetSum _ fun i _ => continuousOn_const.mul ((cl i).mono inter_subset_left)).neg
  obtain ⟨⟨s, t, β⟩, hy, hmax⟩ := cS.exists_isMaxOn ⟨_, inS s₀ hs₀ 1 one_pos 0 F0 le_rfl⟩ cL
  have t0 : 0 < t := t10.trans_le hy.1.2.1.1
  -- the likelihood is above 0 there, so that every failure's hazard is
  have big := hmax (inS s₀ hs₀ 1 one_pos 0 F0 le_rfl)
  simp only [mem_setOf_eq, lik_eq F0.2] at big
  have pos : ∀ i ∈ D.failed, 0 < D.haz (fam s t) β i := fun i hi => by
    refine (hy.2 i).1.lt_of_ne fun h0 => ?_
    have : lik D (fam s t) β = 0 := by
      rw [lik, Finset.prod_eq_zero hi, zero_mul]
      rw [← h0, zero_rpow (hD.n_pos i).ne']
    rw [this] at big
    exact absurd big (not_le.2 (exp_pos _))
  have Fy : D.Finite (fam s t) β := ⟨hy.2, pos⟩
  rw [lik_eq pos, exp_le_exp] at big
  refine ⟨s, hy.1.1, t, t0, β, Fy, fun s' hs' t' ht' β' h' => ?_⟩
  rcases le_total M (D.logLik (fam s' t') β') with h | h
  · have := hmax (inS s' hs' t' ht' β' h' h)
    simp only [mem_setOf_eq, lik_eq h'.2, lik_eq pos] at this
    exact exp_le_exp.1 this
  · exact h.trans big

end Surpyval.AdditiveWeibullShapes

#print axioms Surpyval.AdditiveWeibullShapes.best_on_range
