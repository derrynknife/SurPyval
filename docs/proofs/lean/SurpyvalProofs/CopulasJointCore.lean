import SurpyvalProofs.CopulasJointRows
import SurpyvalProofs.CopulasCovariates

/-!
# Steps 4 and 5 of Theorem 14: every way off

`docs/proofs/copulas.rst`, Theorem 14, for any copula with a bound on its density of the form of step 2.
The parameters are the two locations and scales and the number of the copula.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw
open CopulasGauss (Score)

/-- The parameters: location and scale of the first margin, of the second, and the copula's number. -/
abbrev Par := ℝ × ℝ × ℝ × ℝ × ℝ

/-- What a row says of a series, on the scale of the law: its place, or a range of places. -/
noncomputable def put (m s : ℝ) : Score → Score
  | .at y => .at ((y - m) / s)
  | .range a b => .range (std m s a) (std m s b)

/-- What a series that is seen adds for its margin: the log of its density. -/
noncomputable def ownLog (L : Law) (m s : ℝ) : Score → ℝ
  | .at y => log (L.φ ((y - m) / s)) - log s
  | .range _ _ => 0

/-- Both series are seen. -/
def SeenBoth : Score → Score → Prop
  | .at _, .at _ => True
  | _, _ => False

/-- The place of a series that is seen (0 for one that is not). -/
def spot : Score → ℝ
  | .at y => y
  | .range _ _ => 0

/-- A copula with one number `t` in `Θ`, on the places of a law `L`, with the bound of step 2. -/
structure Joint (L : Law) (d E : ℝ → ℝ → ℝ) where
  Θ : Set ℝ
  /-- how far `t` is from independence -/
  far : ℝ → ℝ
  /-- the likelihood of a row, without the densities of the margins -/
  lik : ℝ → Score → Score → ℝ
  some : Θ.Nonempty
  far_nonneg : ∀ t ∈ Θ, 0 ≤ far t
  near_compact : ∀ M, IsCompact {t | t ∈ Θ ∧ far t ≤ M}
  pos : ∀ t ∈ Θ, ∀ s q : Score, s.Legal → q.Legal → 0 < lik t s q
  le_one : ∀ t ∈ Θ, ∀ s q : Score, s.Legal → q.Legal → ¬SeenBoth s q → lik t s q ≤ 1
  cont : ∀ s q : Score, s.Legal → q.Legal → ContinuousOn
    (fun p : Par => lik p.2.2.2.2 (put p.1 p.2.1 s) (put p.2.2.1 p.2.2.2.1 q))
    {p | 0 < p.2.1 ∧ 0 < p.2.2.2.1 ∧ p.2.2.2.2 ∈ Θ}
  bound : ∃ C, ∃ k > 0, ∀ t ∈ Θ, ∀ z₁ z₂,
    log (lik t (.at z₁) (.at z₂)) ≤ C + log (1 + far t) - k * far t * d z₁ z₂ + E z₁ z₂
  three : StepThree L d E
  apart : ∃ c > 0, ∀ z₁ z₂, c * |L.F z₁ - L.F z₂| ≤ d z₁ z₂

namespace Joint

variable {L : Law} {d E : ℝ → ℝ → ℝ} (J : Joint L d E)

/-- The domain. -/
def Dom : Set Par := {p | 0 < p.2.1 ∧ 0 < p.2.2.2.1 ∧ p.2.2.2.2 ∈ J.Θ}

variable {I : Type*} [Fintype I]

/-- The log-likelihood of margins and copula together. -/
noncomputable def ell (one two : I → Score) (n : I → ℝ) (p : Par) : ℝ :=
  ∑ i, n i * (log (J.lik p.2.2.2.2 (put p.1 p.2.1 (one i)) (put p.2.2.1 p.2.2.2.1 (two i)))
    + ownLog L p.1 p.2.1 (one i) + ownLog L p.2.2.1 p.2.2.2.1 (two i))

end Joint

lemma put_legal {m s : ℝ} (hs : 0 < s) {q : Score} (h : q.Legal) : (put m s q).Legal := by
  cases q with
  | «at» y => trivial
  | range a b => exact std_strictMono hs h

/-! ## Numbers -/

/-- `max (0, log (1/x))`. -/
noncomputable def lift (x : ℝ) : ℝ := max 0 (-log x)

lemma lift_nonneg (x : ℝ) : 0 ≤ lift x := le_max_left _ _

lemma lift_eq {x : ℝ} (hx : 0 < x) : lift x = -log (min x 1) := by
  unfold lift
  rcases le_total x 1 with h | h
  · rw [min_eq_left h, max_eq_right (neg_nonneg.mpr (log_nonpos hx.le h))]
  · rw [min_eq_right h, log_one, neg_zero, max_eq_left (neg_nonpos.mpr (log_nonneg h))]

/-- `r log (1 + τ) - k τ d ≤ C + r max (0, log (1 / d))`: the highest value over `τ`. -/
lemma best_far {r k : ℝ} (hr : 0 ≤ r) (hk : 0 < k) : ∃ C, ∀ t ≥ 0, ∀ d > 0,
    r * log (1 + t) - k * t * d ≤ C + r * lift d := by
  -- `r log (1 + x) ≤ k x + C`
  have base : ∀ x ≥ 0, r * log (1 + x) ≤ k * x + (k + r * |log (k / (r + 1))|) := by
    intro x hx
    have a : 0 < k / (r + 1) := by positivity
    have := log_le_sub_one_of_pos (mul_pos a (show 0 < 1 + x by linarith))
    rw [log_mul a.ne' (by linarith : (1 : ℝ) + x ≠ 0)] at this
    have b : r * (k / (r + 1)) ≤ k := by
      rw [mul_div_assoc', div_le_iff₀ (by linarith)]; nlinarith
    have c := mul_le_mul_of_nonneg_left this hr
    have e := mul_le_mul_of_nonneg_left (neg_abs_le (log (k / (r + 1)))) hr
    nlinarith [mul_le_mul_of_nonneg_right b (show 0 ≤ 1 + x by linarith)]
  refine ⟨k + r * |log (k / (r + 1))|, fun t ht d hd => ?_⟩
  rcases le_total 1 d with h | h
  · have l : lift d = 0 := max_eq_left (neg_nonpos.mpr (log_nonneg h))
    rw [l, mul_zero, add_zero]
    have := base t ht
    nlinarith [mul_nonneg (mul_nonneg hk.le ht) (sub_nonneg.mpr h)]
  · have l : lift d = -log d := max_eq_right (neg_nonneg.mpr (log_nonpos hd.le h))
    rw [l]
    have a := base (t * d) (by positivity)
    have b : log (1 + t) ≤ log (1 + t * d) - log d := by
      rw [← log_div (by positivity) hd.ne']
      refine log_le_log (by linarith) ?_
      rw [le_div_iff₀ hd]; nlinarith
    have := mul_le_mul_of_nonneg_left b hr
    nlinarith

/-- The logs of `StepThree`: one bound for both cases. -/
lemma StepThree.logs {L : Law} {d E : ℝ → ℝ → ℝ} (h : StepThree L d E) :
    (∃ C, ∃ k > 0, ∀ z₁ z₂, log (weightOf L E z₁ z₂) ≤ C - k * (|z₁| + |z₂|)) ∧
    ∀ r ∈ Ico (0 : ℝ) 2, ∃ C, ∃ k > 0, ∀ z₁ z₂, z₁ ≠ z₂ → 0 < d z₁ z₂ ∧
      r * lift (d z₁ z₂) + log (weightOf L E z₁ z₂)
        ≤ C + r * lift |z₁ - z₂| - k * (|z₁| + |z₂|) := by
  obtain ⟨A, A0, B, B0, tail⟩ := side_tail L
  have wp : ∀ z₁ z₂, 0 < weightOf L E z₁ z₂ := fun z₁ z₂ =>
    mul_pos (mul_pos (L.φ_pos _) (L.φ_pos _)) (exp_pos _)
  have q : ∀ z₁ z₂, log (pairSide L z₁ z₂) ≤ 2 * log A - B * (|z₁| + |z₂|) := fun z₁ z₂ => by
    have one : ∀ z, log (side L z) ≤ log A - B * |z| := fun z => by
      have := log_le_log (side_pos L z) (tail z)
      rw [log_mul A0.ne' (exp_ne_zero _), log_exp] at this; linarith
    rw [pairSide, log_mul (side_pos L _).ne' (side_pos L _).ne']
    linarith [one z₁, one z₂]
  have first : ∃ C, ∃ k > 0, ∀ z₁ z₂, log (weightOf L E z₁ z₂) ≤ C - k * (|z₁| + |z₂|) := by
    obtain ⟨C, C0, k, k0, H⟩ := h.every
    refine ⟨log C + k * (2 * log A), k * B, by positivity, fun z₁ z₂ => ?_⟩
    have p := pairSide_pos L z₁ z₂
    have := log_le_log (wp z₁ z₂) (H z₁ z₂)
    rw [log_mul C0.ne' (rpow_pos_of_pos p _).ne', log_rpow p] at this
    have := mul_le_mul_of_nonneg_left (q z₁ z₂) k0.le
    linarith
  refine ⟨first, fun r hr => ?_⟩
  obtain ⟨C, k, k0, H⟩ := first
  obtain ⟨D, D0, j, j0, H'⟩ := h.apart r hr
  refine ⟨|C| + |log D + j * (2 * log A)|, min k (j * B), lt_min k0 (by positivity), fun z₁ z₂ hne => ?_⟩
  obtain ⟨dp, H'⟩ := H' z₁ z₂ hne
  refine ⟨dp, ?_⟩
  have S : 0 ≤ |z₁| + |z₂| := by positivity
  have p := pairSide_pos L z₁ z₂
  have z0 : 0 < |z₁ - z₂| := abs_pos.mpr (sub_ne_zero.mpr hne)
  have l0 := mul_nonneg hr.1 (lift_nonneg |z₁ - z₂|)
  have m1 := mul_le_mul_of_nonneg_right (min_le_left k (j * B)) S
  have m2 := mul_le_mul_of_nonneg_right (min_le_right k (j * B)) S
  rcases max_choice 0 (-log (d z₁ z₂)) with e | e
  · have l : lift (d z₁ z₂) = 0 := e
    rw [l, mul_zero, zero_add]
    linarith [H z₁ z₂, le_abs_self C, abs_nonneg (log D + j * (2 * log A))]
  · have l : lift (d z₁ z₂) = -log (d z₁ z₂) := e
    have M0 : 0 < min |z₁ - z₂| 1 := lt_min z0 one_pos
    have := log_le_log (mul_pos (rpow_pos_of_pos dp _) (wp z₁ z₂)) H'
    rw [log_mul (rpow_pos_of_pos dp _).ne' (wp z₁ z₂).ne', log_rpow dp,
      log_mul (mul_pos D0 (rpow_pos_of_pos M0 _)).ne' (rpow_pos_of_pos p _).ne',
      log_mul D0.ne' (rpow_pos_of_pos M0 _).ne', log_rpow M0, log_rpow p] at this
    have q' := mul_le_mul_of_nonneg_left (q z₁ z₂) j0.le
    rw [l, lift_eq z0]
    linarith [le_abs_self (log D + j * (2 * log A)), abs_nonneg C]

/-! ## Step 4: rows on and off a line -/

/-- The rows `Q` of some are on one line of the plane. -/
def OnLine {I : Type*} (x y : I → ℝ) (Q : Set I) : Prop :=
  ∃ a b c : ℝ, (a ≠ 0 ∨ b ≠ 0) ∧ ∀ i ∈ Q, a * x i + b * y i + c = 0

/-- A linear function is small, against its coefficients, on the rows of one line only. -/
lemma small_on_line {I : Type*} [Fintype I] (x y : I → ℝ) : ∃ e > 0, ∀ a b c : ℝ, (a ≠ 0 ∨ b ≠ 0) →
    ∀ Q : Set I, (∀ i ∈ Q, |a * x i + b * y i + c| < e * max |a| |b|) → OnLine x y Q := by
  classical
  let w : I → (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ := fun i =>
    { toFun := fun g => g.1 * x i + g.2.1 * y i + g.2.2
      map_add' := fun g h => by simp only [Prod.fst_add, Prod.snd_add]; ring
      map_smul' := fun s g => by simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul, RingHom.id_apply]; ring }
  -- one number for each set that is not on a line
  have one : ∀ Q : Set I, ∃ e > 0, ¬OnLine x y Q → ∀ g : ℝ × ℝ × ℝ, g ≠ 0 → ∃ i ∈ Q, e * ‖g‖ ≤ |w i g| := by
    intro Q
    by_cases h : OnLine x y Q
    · exact ⟨1, one_pos, fun k => absurd h k⟩
    · obtain ⟨e, e0, he⟩ := CopulasCovariates.some_large w Q fun g hg => by
        by_contra g0
        by_cases ab : g.1 ≠ 0 ∨ g.2.1 ≠ 0
        · exact h ⟨g.1, g.2.1, g.2.2, ab, fun i hi => hg i hi⟩
        · push Not at ab
          have c0 : g.2.2 ≠ 0 := fun k => g0 (Prod.ext ab.1 (Prod.ext ab.2 k))
          refine h ⟨1, 0, 0, Or.inl one_ne_zero, fun i hi => ?_⟩
          have := hg i hi
          change g.1 * x i + g.2.1 * y i + g.2.2 = 0 at this
          rw [ab.1, ab.2] at this
          exact absurd (by linarith) c0
      exact ⟨e, e0, fun _ => he⟩
  choose f f0 hf using one
  obtain ⟨Q₀, -, hQ₀⟩ := Finset.exists_min_image (Finset.univ : Finset (Set I)) f ⟨∅, Finset.mem_univ _⟩
  refine ⟨f Q₀, f0 Q₀, fun a b c ab Q small => ?_⟩
  by_contra h
  have g0 : ((a, b, c) : ℝ × ℝ × ℝ) ≠ 0 := by
    intro k
    rcases ab with ab | ab
    · exact ab (congrArg Prod.fst k)
    · exact ab (congrArg (fun q : ℝ × ℝ × ℝ => q.2.1) k)
  obtain ⟨i, hi, large⟩ := hf Q h (a, b, c) g0
  have s := small i hi
  change f Q * ‖((a, b, c) : ℝ × ℝ × ℝ)‖ ≤ |a * x i + b * y i + c| at large
  have n : max |a| |b| ≤ ‖((a, b, c) : ℝ × ℝ × ℝ)‖ := by
    refine max_le (norm_fst_le ((a, b, c) : ℝ × ℝ × ℝ)) ?_
    exact (norm_fst_le ((b, c) : ℝ × ℝ)).trans (norm_snd_le ((a, b, c) : ℝ × ℝ × ℝ))
  have m0 : 0 ≤ max |a| |b| := le_max_of_le_left (abs_nonneg _)
  have := hQ₀ Q (Finset.mem_univ _)
  have := mul_le_mul this n m0 (f0 Q).le
  linarith

end Surpyval.CopulasJoint
