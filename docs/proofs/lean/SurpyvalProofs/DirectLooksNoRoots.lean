import SurpyvalProofs.DirectLooksPasses
import Mathlib.NumberTheory.Transcendental.Lindemann.Basic

/-!
# No formula with roots for the Weibull shape

Theorem 1 of `docs/proofs/weibull_direct_looks.rst`, by the theorem of Lindemann and Weierstrass, which Mathlib has. `S` holds all units and `D` the failures among them, `n i` is a count, and `y i` the log of
the age. `overMean` is that log less its mean over the failures.
-/

open Real Finset

namespace Surpyval.DirectLooksNoRoots

open DirectLooksPasses

variable {ι : Type*}

/-- `u i`: the log age less the mean log age of the failures. -/
noncomputable def overMean (D : Finset ι) (n y : ι → ℝ) (i : ι) : ℝ := y i - (∑ k ∈ D, n k * y k) / ∑ k ∈ D, n k

/-- What is made of the numbers `y i` and algebraic constants with `+`, `-`, `*`, `/` and roots. (`-x` is `(-1) * x`, and `x / z` is `x * z⁻¹`; a root of the order `k` is any number whose power `k` is
the one under the root.) -/
inductive Made (S : Finset ι) (y : ι → ℝ) : ℂ → Prop
  | age {i : ι} (hi : i ∈ S) : Made S y (y i : ℂ)
  | const {z : ℂ} (hz : IsAlgebraic ℚ z) : Made S y z
  | add {z w : ℂ} : Made S y z → Made S y w → Made S y (z + w)
  | mul {z w : ℂ} : Made S y z → Made S y w → Made S y (z * w)
  | inv {z : ℂ} : Made S y z → Made S y z⁻¹
  | root {z : ℂ} {k : ℕ} (hk : 0 < k) : Made S y (z ^ k) → Made S y z

lemma algebraic_sum {κ : Type*} {T : Finset κ} {f : κ → ℝ} (h : ∀ i ∈ T, IsAlgebraic ℚ (f i)) : IsAlgebraic ℚ (∑ i ∈ T, f i) :=
  sum_induction f (IsAlgebraic ℚ) (fun _ _ h1 h2 => h1.add h2) isAlgebraic_zero h

/-- An expression of that kind is an algebraic number at algebraic log ages. -/
lemma made_algebraic {S : Finset ι} {y : ι → ℝ} (hy : ∀ i ∈ S, IsAlgebraic ℚ (y i)) {z : ℂ} (h : Made S y z) : IsAlgebraic ℚ z := by
  induction h with
  | age hi => exact (hy _ hi).algebraMap (A := ℂ)
  | const hz => exact hz
  | add _ _ h1 h2 => exact h1.add h2
  | mul _ _ h1 h2 => exact h1.mul h2
  | inv _ h1 => exact h1.inv
  | root hk _ h1 => exact h1.of_pow hk

section One

variable {S D : Finset ι} {n y : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hDS : D ⊆ S) (hD : D.Nonempty) (hna : ∀ i ∈ S, IsAlgebraic ℚ (n i)) (hy : ∀ i ∈ S, IsAlgebraic ℚ (y i))
  (hM : ∃ i ∈ S, 0 < overMean D n y i) {bs : ℝ} (hbs : 0 < bs) (hroot : looksG S n (overMean D n y) bs = 0)

include hn hDS hD hna hy hM hbs hroot

/-- **Theorem 1** of weibull_direct_looks.rst. If the log ages are algebraic numbers, for instance fractions, and so are the counts, the best shape is transcendental. -/
theorem looks_transcendental : Transcendental ℚ bs := by
  intro hb
  obtain ⟨u, hu⟩ : ∃ u, u = overMean D n y := ⟨_, rfl⟩
  rw [← hu] at hM hroot
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have hua : ∀ i ∈ S, IsAlgebraic ℚ (u i) := fun i hi => by
    rw [hu, overMean, div_eq_mul_inv]
    refine (hy i hi).sub (IsAlgebraic.mul ?_ (IsAlgebraic.inv ?_))
    · exact algebraic_sum fun k hk => (hna k (hDS hk)).mul (hy k (hDS hk))
    · exact algebraic_sum fun k hk => hna k (hDS hk)
  have hu0 : ∑ i ∈ D, n i * u i = 0 := by
    rw [hu]; unfold overMean
    simp only [mul_sub, sum_sub_distrib]
    rw [← sum_mul, mul_div_cancel₀ _ hr.ne', sub_self]
  -- some unit is not above the mean
  obtain ⟨k, hkD, hk0⟩ : ∃ k ∈ D, u k ≤ 0 := by
    by_contra hc
    push Not at hc
    exact (sum_pos (fun i hi => mul_pos (hn i (hDS hi)) (hc i hi)) hD).ne' hu0
  have eq1 := (looksG_zero hn hM hbs).mp hroot
  classical
  -- the units of an age together
  obtain ⟨T, hT⟩ : ∃ T, T = S.image u := ⟨_, rfl⟩
  obtain ⟨W, hW⟩ : ∃ W : ℝ → ℝ, W = fun v => ∑ i ∈ S with u i = v, n i := ⟨_, rfl⟩
  have eq2 : ∑ v ∈ T, W v * (bs * v - 1) * exp (bs * v) = 0 := by
    rw [← eq1, shapeP, hT, ← sum_fiberwise_of_maps_to (g := u) (t := S.image u) fun i hi => mem_image_of_mem u hi]
    refine sum_congr rfl fun v _ => ?_
    rw [hW]; simp only [sum_mul]
    exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]; ring
  have Ta : ∀ v ∈ T, IsAlgebraic ℚ v := fun v hv => by
    rw [hT] at hv; obtain ⟨i, hi, rfl⟩ := mem_image.mp hv; exact hua i hi
  have Wa : ∀ v, IsAlgebraic ℚ (W v * (bs * v - 1)) ∨ v ∉ T := fun v => by
    by_cases hv : v ∈ T
    · left
      refine IsAlgebraic.mul ?_ ((hb.mul (Ta v hv)).sub isAlgebraic_one)
      rw [hW]; exact algebraic_sum fun i hi => hna i (mem_filter.mp hi).1
    · right; exact hv
  have li := Complex.linearIndependent_exp (fun v : T => ((bs * v.1 : ℝ) : ℂ)) (fun v => ((hb.mul (Ta v.1 v.2)).algebraMap (A := ℂ))) (fun v w h => by
    have : bs * v.1 = bs * w.1 := by simpa using h
    exact Subtype.ext (mul_left_cancel₀ hbs.ne' this))
  have all := Fintype.linearIndependent_iff.mp li (fun v => ⟨((W v.1 * (bs * v.1 - 1) : ℝ) : ℂ), (((Wa v.1).resolve_right (not_not.mpr v.2)).algebraMap (A := ℂ)).isIntegral⟩) (by
    simp only [Algebra.smul_def]
    have := congrArg (fun x : ℝ => (x : ℂ)) eq2
    simp only [Complex.ofReal_zero, Complex.ofReal_sum] at this
    rw [← this, ← sum_coe_sort T]
    exact sum_congr rfl fun v _ => by push_cast; rfl)
  have hkS := hDS hkD
  have hkT : u k ∈ T := by rw [hT]; exact mem_image_of_mem u hkS
  have z := congrArg (fun x : integralClosure ℚ ℂ => (x : ℂ)) (all ⟨u k, hkT⟩)
  have z' : W (u k) * (bs * u k - 1) = 0 := by
    have : ((W (u k) * (bs * u k - 1) : ℝ) : ℂ) = 0 := z
    exact_mod_cast this
  have Wp : 0 < W (u k) := by
    rw [hW]; exact sum_pos (fun i hi => hn i (mem_filter.mp hi).1) ⟨k, mem_filter.mpr ⟨hkS, rfl⟩⟩
  have : bs * u k ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hbs.le hk0
  have : W (u k) * (bs * u k - 1) < 0 := mul_neg_of_pos_of_neg Wp (by linarith)
  linarith

/-- **Theorem 1** of weibull_direct_looks.rst, the second sentence: no expression in the log ages made with `+`, `-`, `*`, `/`, roots and algebraic constants gives the best shape on any such sample. -/
theorem looks_no_roots : ¬Made S y (bs : ℂ) := fun h =>
  looks_transcendental hn hDS hD hna hy hM hbs hroot ((isAlgebraic_algebraMap_iff (algebraMap ℝ ℂ).injective).mp (made_algebraic hy h))

end One

end Surpyval.DirectLooksNoRoots

#print axioms Surpyval.DirectLooksNoRoots.looks_transcendental
#print axioms Surpyval.DirectLooksNoRoots.looks_no_roots
