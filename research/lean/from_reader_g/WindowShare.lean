import Mathlib

/-!
# The share of a window that a row is (`docs/proofs/copulas.rst`, after Theorem 1)

`A i t` is the integral over `B` of the likelihood of what row `i` says of the other series and of
this one at `v`, `C i t` that over the window `W` of the windows of the others; `b i`, `w i` are the
lengths of `B` and `W`, and `t` the parameters of the copula.
-/

open Real

namespace Surpyval.WindowShare

variable {I T : Type*} [Fintype I] {n b w : I → ℝ} {A C : I → T → ℝ}

/-- The log-likelihood is that of the means over `B` and `W`, and a number that no parameter of the
copula moves. -/
theorem window_share (hA : ∀ i t, 0 < A i t) (hC : ∀ i t, 0 < C i t) (hb : ∀ i, 0 < b i)
    (hw : ∀ i, 0 < w i) (t : T) : ∑ i, n i * log (A i t / C i t) =
      ∑ i, n i * log (((b i)⁻¹ * A i t) / ((w i)⁻¹ * C i t)) + ∑ i, n i * log (b i / w i) := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h1 := (hA i t).ne'
  have h2 := (hC i t).ne'
  have h3 := (hb i).ne'
  have h4 := (hw i).ne'
  rw [← mul_add, ← log_mul (by positivity) (by positivity)]
  congr 2
  field_simp

/-- So no difference of two values is changed, and with them no best answer, peak or slope. -/
theorem window_share_differences (hA : ∀ i t, 0 < A i t) (hC : ∀ i t, 0 < C i t)
    (hb : ∀ i, 0 < b i) (hw : ∀ i, 0 < w i) (s t : T) :
    ∑ i, n i * log (A i s / C i s) - ∑ i, n i * log (A i t / C i t) =
      ∑ i, n i * log (((b i)⁻¹ * A i s) / ((w i)⁻¹ * C i s)) -
        ∑ i, n i * log (((b i)⁻¹ * A i t) / ((w i)⁻¹ * C i t)) := by
  rw [window_share hA hC hb hw s, window_share hA hC hb hw t]; ring

end Surpyval.WindowShare
