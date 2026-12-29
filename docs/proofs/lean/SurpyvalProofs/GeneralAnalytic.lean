import Mathlib

/-!
# Functions that are equal to their Taylor sum

* `analytic_of_slope`: if the slope of `f` is, on the real line, an entire function, `f` is analytic.
* `one_top`: a concave function that is analytic on the whole line, and falls without limit on one side, has one highest point at most.
-/

open Set Filter Topology

namespace Surpyval.GeneralAnalytic

/-- A function whose slope is an entire function on the real line is analytic there. -/
theorem analytic_of_slope {f : ℝ → ℝ} {g : ℂ → ℂ} (hg : Differentiable ℂ g) (hf : ∀ x : ℝ, HasDerivAt f (g x).re x) : AnalyticOnNhd ℝ f univ := by
  obtain ⟨G, hG⟩ := hg.isExactOn_univ
  have aG : ∀ x : ℝ, AnalyticAt ℝ (fun x : ℝ => (G x).re) x := fun x =>
    ((Differentiable.analyticAt (fun z => (hG z (mem_univ z)).differentiableAt) (x : ℂ))).re_ofReal
  have d : ∀ x : ℝ, HasDerivAt (fun x : ℝ => f x - (G x).re) 0 x := fun x => by
    exact ((hf x).sub (hG (x : ℂ) (mem_univ _)).real_of_complex).congr_deriv (sub_self _)
  have c : ∀ x, f x = (G x).re + (f 0 - (G (0 : ℝ)).re) := fun x => by
    have := is_const_of_deriv_eq_zero (fun x => (d x).differentiableAt) (fun x => (d x).deriv) x 0
    linarith
  intro x _
  exact ((aG x).add analyticAt_const).congr (Eventually.of_forall fun y => (c y).symm)

/-- A function that is concave from `a` on and analytic on the line has one highest point at most, if it falls without limit. -/
theorem one_top {f : ℝ → ℝ} {a : ℝ} (an : AnalyticOnNhd ℝ f univ) (conc : ConcaveOn ℝ (Ioi a) f) (falls : Tendsto f atTop atBot) {x y : ℝ} (hx : a < x) (hy : a < y) (tx : ∀ z, a < z → f z ≤ f x) (ty : ∀ z, a < z → f z ≤ f y) : x = y := by
  by_contra hne
  wlog h : x < y generalizing x y
  · exact this hy hx ty tx (Ne.symm hne) (lt_of_le_of_ne (not_lt.1 h) (Ne.symm hne))
  have e : f x = f y := le_antisymm (ty x hx) (tx y hy)
  have flat : ∀ z ∈ Ioo x y, f z = f x := fun z hz => by
    refine le_antisymm (tx z (hx.trans hz.1)) ?_
    have hmem : z ∈ segment ℝ x y := by rw [segment_eq_Icc h.le]; exact ⟨hz.1.le, hz.2.le⟩
    have := conc.min_le_of_mem_segment (mem_Ioi.2 hx) (mem_Ioi.2 hy) hmem
    rwa [← e, min_self] at this
  have all := an.eq_of_eventuallyEq (g := fun _ => f x) analyticOnNhd_const (z₀ := (x + y) / 2) (by
    filter_upwards [Ioo_mem_nhds (by linarith : x < (x + y) / 2) (by linarith : (x + y) / 2 < y)] with z hz using flat z hz)
  rw [all] at falls
  exact not_tendsto_const_atBot _ _ falls

end Surpyval.GeneralAnalytic

#print axioms Surpyval.GeneralAnalytic.analytic_of_slope
#print axioms Surpyval.GeneralAnalytic.one_top
