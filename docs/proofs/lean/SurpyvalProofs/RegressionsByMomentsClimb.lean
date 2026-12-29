import SurpyvalProofs.DirectSpacingsFit
import SurpyvalProofs.RegressionsByMomentsSpacings

/-!
# Newton's steps to the baseline by spacings

The last part of Theorem 5 of `docs/proofs/regressions_by_moments.rst`: the steps of
`direct_moments_and_spacings.rst` (`Surpyval.DirectSpacingsNewton.next`) in `a = mu / sigma = beta log alpha` and
`b = 1 / sigma = beta` reach the best baseline from any start. First for any of the seven families of that page, and any
ages that are not in order and have weights: `RegressionsByMomentsSpacings.lean` has the ages so.
-/

open Real Set Filter Topology Surpyval
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsShape Surpyval.RegressionsByMomentsSpacings
open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsNewton Surpyval.DirectSpacingsRows Surpyval.DirectSpacingsFit

namespace Surpyval.RegressionsByMomentsClimb

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The log of the product of the spacings of a sample, for the distribution function `F` and the density `f`. For a
Weibull it is `logSpacings`. -/
noncomputable def sampleMeasure (n y : ι → ℝ) (F f : ℝ → ℝ) : ℝ :=
  log (F ((ages y).min' (ages_nonempty y))) + ∑ q ∈ neighbours y, log (F q.2 - F q.1) +
    log (1 - F ((ages y).max' (ages_nonempty y))) + ∑ t ∈ ages y, (countAt n y t - 1) * log (f t)

/-- The same for a member of a family, at `a = mu / sigma` and `b = 1 / sigma`. -/
noncomputable def sampleAt (D : Family) (n y : ι → ℝ) (p : ℝ × ℝ) : ℝ :=
  sampleMeasure n y (D.ff (p.1 / p.2) (1 / p.2)) (D.df (p.1 / p.2) (1 / p.2))

section general
variable {n y : ι → ℝ} {D : Family}

/-- the made-up rows, and their weights -/
noncomputable def sampleRows (D : Family) (y : ι → ℝ) : (ages y) ⊕ (neighbours y) ⊕ Bool → Known
  | .inl t => .failedAt (D.line t.1)
  | .inr (.inl q) => .failedBetween (D.line q.1.1) (D.line q.1.2)
  | .inr (.inr false) => .failedBy (D.line ((ages y).min' (ages_nonempty y)))
  | .inr (.inr true) => .running (D.line ((ages y).max' (ages_nonempty y)))

noncomputable def sampleWeights (n y : ι → ℝ) : (ages y) ⊕ (neighbours y) ⊕ Bool → ℝ
  | .inl t => countAt n y t.1 - 1
  | .inr _ => 1

lemma sample_eq (hy : ∀ i, 0 < y i) {p : ℝ × ℝ} (hp : p ∈ Dom) :
    sampleAt D n y p = ell D.law (sampleWeights n y) (sampleRows D y) p +
      ∑ t ∈ ages y, (countAt n y t - 1) * log (D.dline t) := by
  have hb : 0 < p.2 := hp
  have e : ∀ x, D.ff (p.1 / p.2) (1 / p.2) x = D.law.F (p.2 * D.line x - p.1) := fun x => by
    unfold Family.ff; congr 1; field_simp
  have e' : ∀ t ∈ ages y, (countAt n y t - 1) * log (D.df (p.1 / p.2) (1 / p.2) t) =
      (countAt n y t - 1) * (log p.2 + D.law.h (p.2 * D.line t - p.1)) +
        (countAt n y t - 1) * log (D.dline t) := fun t ht => by
    have hd := dline_pos (D := D) (x := t) fun _ => ages_pos hy ht
    have hφ := D.law.phi_pos (p.2 * D.line t - p.1)
    rw [Family.df, show (D.line t - p.1 / p.2) / (1 / p.2) = p.2 * D.line t - p.1 by field_simp,
      div_div_eq_mul_div, div_one, log_mul (by positivity) hd.ne', log_mul hφ.ne' hb.ne', Law.phi, log_exp]
    ring
  have eS : ∀ w, 1 - D.law.F w = D.law.S w := fun w => by linarith [D.law.F_add_S w]
  rw [sampleAt, sampleMeasure, Finset.sum_congr rfl e', Finset.sum_add_distrib]
  simp only [e, eS]
  simp only [ell, Fintype.sum_sum_type, sampleRows, sampleWeights, Fintype.sum_bool, Known.val, one_mul]
  rw [← Finset.sum_coe_sort (ages y) fun t => (countAt n y t - 1) * (log p.2 + D.law.h (p.2 * D.line t - p.1)),
    ← Finset.sum_coe_sort (neighbours y) fun q =>
      log (D.law.F (p.2 * D.line q.2 - p.1) - D.law.F (p.2 * D.line q.1 - p.1))]
  ring

lemma sample_held (hn : ∀ i, 1 ≤ n i) (hy : ∀ i, 0 < y i) {i j : ι} (h : y i ≠ y j) :
    Held (sampleWeights n y) (sampleRows D y) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro (t | q | (_ | _))
    · trivial
    · obtain ⟨h1, h2, -⟩ := Finset.mem_filter.mp q.2
      exact line_lt (fun _ => ages_pos hy (Finset.mem_product.mp h1).1) h2
    · trivial
    · trivial
  · rintro (t | q | b)
    · exact sub_nonneg.mpr (one_le_countAt hn t.2)
    · exact zero_le_one
    · exact zero_le_one
  · obtain ⟨b, hb⟩ := some_neighbours h
    exact ⟨.inr (.inl ⟨_, hb⟩), one_pos, trivial⟩
  · exact ⟨.inr (.inr true), .inr (.inr false), _, _, rfl, rfl, one_pos, one_pos,
      line_lt (fun _ => ages_pos hy (min_mem y)) (min_lt_max h)⟩

/-- What Newton's steps need holds of the product of the spacings of any sample with two different ages. -/
lemma sample_hill (hn : ∀ i, 1 ≤ n i) (hy : ∀ i, 0 < y i) {i j : ι} (h : y i ≠ y j) :
    Hill (sampleAt D n y) Dom :=
  hill_congr (rows_hill (K := D.law) (sample_held hn hy h)) _ fun _ hp => sample_eq hy hp

end general

/-! ## The Weibull -/

section weibull
variable {n y : ι → ℝ}

/-- The log of the product of the spacings at `a = beta log alpha` and `b = beta`. -/
noncomputable def spacingsAt (n y : ι → ℝ) (p : ℝ × ℝ) : ℝ := logSpacings n y (exp (p.1 / p.2)) p.2

lemma spacingsAt_eq (hy : ∀ i, 0 < y i) {p : ℝ × ℝ} (hp : p ∈ Dom) :
    spacingsAt n y p = sampleAt Weibull n y p := by
  have hb : 0 < p.2 := hp
  have ha : 0 < exp (p.1 / p.2) := exp_pos _
  have hF : ∀ t ∈ ages y, Weibull.ff (p.1 / p.2) (1 / p.2) t = failed (exp (p.1 / p.2)) p.2 t := fun t ht => by
    have := weibull_ff (beta := p.2) ha (ages_pos hy ht)
    rwa [log_exp] at this
  have hf : ∀ t ∈ ages y, Weibull.df (p.1 / p.2) (1 / p.2) t = dens (exp (p.1 / p.2)) p.2 t := fun t ht => by
    have ht0 := ages_pos hy ht
    have h1 := power (beta := p.2) ha ht0
    rw [log_exp] at h1
    have h2 : Weibull.line t = log t := rfl
    have h3 : Weibull.dline t = 1 / t := rfl
    have h4 : ∀ w, Weibull.law.phi w = exp w * exp (-exp w) := fun w => by
      show exp (w - exp w) = _
      rw [← exp_add]; ring_nf
    rw [Family.df, h2, h3, h4, h1, dens, rpow_sub_one (by positivity)]
    field_simp
  rw [spacingsAt, sampleAt, logSpacings, sampleMeasure, hF _ (min_mem y), hF _ (max_mem y)]
  congr 1
  · congr 2
    refine Finset.sum_congr rfl fun q hq => ?_
    obtain ⟨h1, -⟩ := Finset.mem_filter.mp hq
    rw [hF _ (Finset.mem_product.mp h1).1, hF _ (Finset.mem_product.mp h1).2]
  · exact Finset.sum_congr rfl fun t ht => by rw [hf t ht]

variable {p : ℕ} {x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- **Theorem 5** of regressions_by_moments.rst: if the covariates do not explain every age, Newton's steps of the
page on moments and spacings, halved where they overshoot, reach the one best baseline from any start; and from some
step on they are whole, and square the distance but for a factor. The place is `(beta log alpha, beta)`. -/
theorem moments_spacings_steps (hn : ∀ i, 1 ≤ n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (h : ¬Explained x z) :
    ∃ top ∈ Dom, IsBestSpacings n (broughtAge x z best) (exp (top.1 / top.2)) top.2 ∧ ∀ start ∈ Dom,
      Tendsto (fun k => (next (spacingsAt n (broughtAge x z best)) Dom)^[k] start) atTop (𝓝 top) ∧
      ∃ C, ∀ᶠ k in atTop,
        DirectSpacingsNewton.halvings (spacingsAt n (broughtAge x z best)) Dom
          ((next (spacingsAt n (broughtAge x z best)) Dom)^[k] start) = 0 ∧
        ‖(next (spacingsAt n (broughtAge x z best)) Dom)^[k + 1] start - top‖ ≤
          C * ‖(next (spacingsAt n (broughtAge x z best)) Dom)^[k] start - top‖ ^ 2 := by
  obtain ⟨i, j, hij⟩ := two_brought (fun i => one_pos.trans_le (hn i)) hx hR hb h
  have hy := broughtAge_pos (z := z) hx best
  have H : Hill (spacingsAt n (broughtAge x z best)) Dom :=
    hill_congr (sample_hill (D := Weibull) hn hy hij) 0 fun q hq => by rw [spacingsAt_eq hy hq, add_zero]
  obtain ⟨top, htop, hu, hsteps⟩ := halved_newton_arrives H ⟨(0, 1), (one_pos : (0 : ℝ) < 1)⟩
  refine ⟨top, htop, ⟨exp_pos _, htop, fun a b ha hb' => ?_⟩, hsteps⟩
  have h1 : spacingsAt n (broughtAge x z best) (b * log a, b) = logSpacings n (broughtAge x z best) a b := by
    rw [spacingsAt]; simp only
    rw [mul_div_cancel_left₀ _ hb'.ne', exp_log ha]
  rw [← h1]
  by_cases he : (b * log a, b) = top
  · rw [he]; exact le_rfl
  · exact (hu _ hb' he).le

end weibull

end Surpyval.RegressionsByMomentsClimb

#print axioms Surpyval.RegressionsByMomentsClimb.moments_spacings_steps
