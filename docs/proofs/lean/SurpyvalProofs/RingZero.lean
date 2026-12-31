import SurpyvalProofs.RingTurns

/-!
# One zero at each point inside a loop, and it moves smoothly

The general part of Theorem 2 of `docs/proofs/turning_count.rst`: `Φ (v, u)` is analytic in both, with `Φ = A + B u` up to a rest that is small on the loop. Then at each `v` inside there is just one `u` below the size `r` with `Φ = 0`, and
it is analytic in `v` (`zero_analytic`). The rest is had from the third derivative in the way of Taylor (`taylor_two`).
-/

open Set Filter Topology Complex
open scoped Real ComplexConjugate ContDiff

namespace Surpyval.RingTurns

/-- **Taylor's formula with one term**, along a line from 0. -/
lemma taylor_one {F F1 : ℂ → ℂ} {r T : ℝ} (d : ∀ u, ‖u‖ ≤ r → HasDerivAt F (F1 u) u) (hT : ∀ u, ‖u‖ ≤ r → ‖F1 u‖ ≤ T) {u : ℂ} (hu : ‖u‖ ≤ r) : ‖F u - F 0‖ ≤ T * ‖u‖ := by
  have := (convex_closedBall (0 : ℂ) r).norm_image_sub_le_of_norm_hasDerivWithin_le (f := F) (f' := F1) (C := T) (x := 0) (y := u)
    (fun x hx => (d x (mem_closedBall_zero_iff.mp hx)).hasDerivWithinAt) (fun x hx => hT x (mem_closedBall_zero_iff.mp hx))
    (mem_closedBall_zero_iff.mpr (by simpa using (norm_nonneg u).trans hu)) (mem_closedBall_zero_iff.mpr hu)
  simpa using this

/-- **Taylor's formula with two terms.** -/
lemma taylor_two {F F1 F2 : ℂ → ℂ} {r T : ℝ} (d1 : ∀ u, ‖u‖ ≤ r → HasDerivAt F (F1 u) u) (d2 : ∀ u, ‖u‖ ≤ r → HasDerivAt F1 (F2 u) u) (hT : ∀ u, ‖u‖ ≤ r → ‖F2 u‖ ≤ T) {u : ℂ} (hu : ‖u‖ ≤ r) :
    ‖F u - F 0 - F1 0 * u‖ ≤ 1 / 2 * T * ‖u‖ ^ 2 := by
  have inside : ∀ t ∈ Icc (0:ℝ) 1, ‖(t : ℂ) * u‖ ≤ r := fun t ht => by
    rw [norm_mul, norm_real, Real.norm_of_nonneg ht.1]; exact (mul_le_of_le_one_left (norm_nonneg _) ht.2).trans hu
  have dl : ∀ t : ℝ, HasDerivAt (fun t : ℝ => (t : ℂ) * u) u t := fun t => by simpa using (hasDerivAt_id t).ofReal_comp.mul_const u
  have dg : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun t : ℝ => F (t * u) - F 0 - F1 0 * (t * u)) ((F1 (t * u) - F1 0) * u) t := fun t ht => by
    have := (((d1 _ (inside t ht)).comp t (dl t)).sub_const (F 0)).sub ((dl t).const_mul (F1 0))
    exact this.congr_deriv (by ring)
  have db : ∀ t : ℝ, HasDerivAt (fun t : ℝ => 1 / 2 * T * ‖u‖ ^ 2 * t ^ 2) (T * ‖u‖ ^ 2 * t) t := fun t =>
    ((hasDerivAt_pow 2 t).const_mul (1 / 2 * T * ‖u‖ ^ 2)).congr_deriv (by norm_num; ring)
  have := image_norm_le_of_norm_deriv_right_le_deriv_boundary (a := 0) (b := 1) (f := fun t : ℝ => F (t * u) - F 0 - F1 0 * (t * u)) (fun t ht => (dg t ht).continuousAt.continuousWithinAt)
    (fun t ht => (dg t ⟨ht.1, ht.2.le⟩).hasDerivWithinAt) (B := fun t : ℝ => 1 / 2 * T * ‖u‖ ^ 2 * t ^ 2) (by simp) db
    (fun t ht => by
      have i := inside t ⟨ht.1, ht.2.le⟩
      have := taylor_one d2 hT i
      rw [norm_mul, norm_real, Real.norm_of_nonneg ht.1] at this
      rw [norm_mul]
      calc _ ≤ T * (t * ‖u‖) * ‖u‖ := mul_le_mul_of_nonneg_right this (norm_nonneg _)
        _ = _ := by ring) (right_mem_Icc.mpr zero_le_one)
  simpa using this

/-- The same along a real line: on an arc of the half length `ε` about `θ₀` a function is within `ε ^ 2 M / 2` of its tangent. -/
lemma near_tangent {F F1 F2 : ℝ → ℂ} {θ₀ ε M : ℝ} (d1 : ∀ θ, |θ - θ₀| ≤ ε → HasDerivAt F (F1 θ) θ) (d2 : ∀ θ, |θ - θ₀| ≤ ε → HasDerivAt F1 (F2 θ) θ) (hM : ∀ θ, |θ - θ₀| ≤ ε → ‖F2 θ‖ ≤ M) {θ : ℝ} (hθ : |θ - θ₀| ≤ ε) :
    ‖F θ - (F θ₀ + (θ - θ₀ : ℝ) * F1 θ₀)‖ ≤ 1 / 2 * ε ^ 2 * M := by
  have e0 : 0 ≤ ε := (abs_nonneg _).trans hθ
  have M0 : 0 ≤ M := (norm_nonneg _).trans (hM θ₀ (by simpa using e0))
  have one : ∀ x, |x - θ₀| ≤ |θ - θ₀| → ‖F1 x - F1 θ₀‖ ≤ M * |x - θ₀| := fun x hx => by
    have cv : Convex ℝ (Metric.closedBall θ₀ |θ - θ₀|) := convex_closedBall _ _
    have := cv.norm_image_sub_le_of_norm_hasDerivWithin_le (f := F1) (f' := F2) (C := M) (x := θ₀) (y := x)
      (fun y hy => (d2 y ((Metric.mem_closedBall.mp hy).trans hθ)).hasDerivWithinAt) (fun y hy => hM y ((Metric.mem_closedBall.mp hy).trans hθ)) (Metric.mem_closedBall_self (abs_nonneg _)) (Metric.mem_closedBall.mpr hx)
    simpa using this
  set δ := θ - θ₀ with hδ
  have inside : ∀ t ∈ Icc (0:ℝ) 1, |θ₀ + t * δ - θ₀| ≤ |δ| := fun t ht => by
    rw [add_sub_cancel_left, abs_mul, abs_of_nonneg ht.1]; exact mul_le_of_le_one_left (abs_nonneg _) ht.2
  have dg : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun t : ℝ => F (θ₀ + t * δ) - F θ₀ - (t * δ : ℝ) * F1 θ₀) (δ * (F1 (θ₀ + t * δ) - F1 θ₀)) t := fun t ht => by
    have dl : HasDerivAt (fun t : ℝ => θ₀ + t * δ) δ t := by simpa using ((hasDerivAt_id t).mul_const δ).const_add θ₀
    have dm : HasDerivAt (fun t : ℝ => ((t * δ : ℝ) : ℂ)) (δ : ℂ) t := by simpa using ((hasDerivAt_id t).mul_const δ).ofReal_comp
    have a := (d1 _ ((inside t ht).trans hθ)).scomp t dl
    refine ((a.sub_const (F θ₀)).sub (dm.mul_const (F1 θ₀))).congr_deriv ?_
    rw [real_smul]; ring
  have db : ∀ t : ℝ, HasDerivAt (fun t : ℝ => 1 / 2 * M * δ ^ 2 * t ^ 2) (M * δ ^ 2 * t) t := fun t =>
    ((hasDerivAt_pow 2 t).const_mul (1 / 2 * M * δ ^ 2)).congr_deriv (by norm_num; ring)
  have := image_norm_le_of_norm_deriv_right_le_deriv_boundary (a := 0) (b := 1) (f := fun t : ℝ => F (θ₀ + t * δ) - F θ₀ - (t * δ : ℝ) * F1 θ₀) (fun t ht => (dg t ht).continuousAt.continuousWithinAt)
    (fun t ht => (dg t ⟨ht.1, ht.2.le⟩).hasDerivWithinAt) (B := fun t : ℝ => 1 / 2 * M * δ ^ 2 * t ^ 2) (by simp) db
    (fun t ht => by
      have := one _ (inside t ⟨ht.1, ht.2.le⟩)
      rw [add_sub_cancel_left, abs_mul, abs_of_nonneg ht.1] at this
      rw [norm_mul, norm_real, Real.norm_eq_abs]
      calc _ ≤ |δ| * (M * (t * |δ|)) := mul_le_mul_of_nonneg_left this (abs_nonneg _)
        _ = M * |δ| ^ 2 * t := by ring
        _ = _ := by rw [sq_abs]) (right_mem_Icc.mpr zero_le_one)
  simp only [one_mul, one_pow, mul_one] at this
  rw [show θ₀ + δ = θ by rw [hδ]; ring] at this
  rw [← sub_sub]
  refine this.trans ?_
  have : δ ^ 2 ≤ ε ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hθ 2
  nlinarith

section zero

variable {D : Set ℂ} {γ : ℝ → ℂ}

/-- **Theorem 2, the general part.** -/
theorem zero_analytic (E : Loop D γ) {Φ : ℂ × ℂ → ℂ} {B : ℂ → ℂ} {r : ℝ} (hr : 0 < r) (hΦ : ∀ v ∈ D, ∀ u, ‖u‖ ≤ r → AnalyticAt ℂ Φ (v, u)) (hB : AnalyticOnNhd ℂ B D)
    (near : ∀ θ u, ‖u‖ = r → ‖Φ (γ θ, u) - B (γ θ) * u‖ < ‖B (γ θ)‖ * r) (turn : Turns (fun θ => B (γ θ)) 0) :
    ∃ u : ℂ → ℂ, AnalyticOnNhd ℂ u D ∧ ∀ v ∈ D, ‖u v‖ < r ∧ Φ (v, u v) = 0 ∧ ∀ w, ‖w‖ ≤ r → Φ (v, w) = 0 → w = u v := by
  have slice1 : ∀ {v u : ℂ}, AnalyticAt ℂ Φ (v, u) → AnalyticAt ℂ (fun v => Φ (v, u)) v := fun {v u} H => H.comp_of_eq (f := fun v : ℂ => (v, u)) (analyticAt_id.prod analyticAt_const) rfl
  have slice2 : ∀ {v u : ℂ}, AnalyticAt ℂ Φ (v, u) → AnalyticAt ℂ (fun u => Φ (v, u)) u := fun {v u} H => H.comp_of_eq (f := fun u : ℂ => (v, u)) (analyticAt_const.prod analyticAt_id) rfl
  have one := fun {v : ℂ} (hv : v ∈ D) => one_zero_inside E (Φ := fun v u => Φ (v, u)) hr (fun u hu v hv => slice1 (hΦ v hv u hu.le)) (fun v hv u hu => slice2 (hΦ v hv u (mem_closedBall_zero_iff.mp hu))) hB near turn hv
  classical
  let u : ℂ → ℂ := fun v => if h : ∃ w, ‖w‖ < r ∧ Φ (v, w) = 0 ∧ ∀ w', ‖w'‖ ≤ r → Φ (v, w') = 0 → w' = w then h.choose else 0
  have hu : ∀ v, (∃ w, ‖w‖ < r ∧ Φ (v, w) = 0 ∧ ∀ w', ‖w'‖ ≤ r → Φ (v, w') = 0 → w' = w) → ‖u v‖ < r ∧ Φ (v, u v) = 0 ∧ ∀ w', ‖w'‖ ≤ r → Φ (v, w') = 0 → w' = u v := fun v h => by
    have : u v = h.choose := by simp only [u, h, dite_true]
    rw [this]; exact h.choose_spec
  refine ⟨u, fun v hv => ?_, fun v hv => hu v (by obtain ⟨-, w, a, b, -, c⟩ := one hv; exact ⟨w, a, b, c⟩)⟩
  -- the same near `v`
  obtain ⟨edge, w, wr, w0, wd, wone⟩ := one hv
  have open1 : ∀ᶠ v' in 𝓝 v, ∀ u ∈ Metric.closedBall (0:ℂ) r, AnalyticAt ℂ Φ (v', u) :=
    (isCompact_closedBall (0:ℂ) r).eventually_forall_of_forall_eventually fun u hu => (hΦ v hv u (mem_closedBall_zero_iff.mp hu)).eventually_analyticAt
  have open2 : ∀ᶠ v' in 𝓝 v, ∀ u ∈ Metric.sphere (0:ℂ) r, ‖Φ (v', u) - B v' * u‖ < ‖B v'‖ * r :=
    (isCompact_sphere (0:ℂ) r).eventually_forall_of_forall_eventually fun u hu => by
      have hu := mem_sphere_zero_iff_norm.mp hu
      have c1 := (hΦ v hv u hu.le).continuousAt
      have c2 : ContinuousAt (fun x : ℂ × ℂ => B x.1) (v, u) := (hB v hv).continuousAt.comp_of_eq continuousAt_fst rfl
      exact (c1.sub (c2.mul continuousAt_snd)).norm.eventually_lt (c2.norm.mul continuousAt_const) (edge u hu)
  have nearby : ∀ᶠ v' in 𝓝 v, ‖u v'‖ < r ∧ Φ (v', u v') = 0 ∧ ∀ w', ‖w'‖ ≤ r → Φ (v', w') = 0 → w' = u v' := by
    filter_upwards [open1, open2] with v' h1 h2
    obtain ⟨w', a, b, -, c⟩ := one_zero_at (F := fun u => Φ (v', u)) (B := B v') hr (fun u hu => slice2 (h1 u hu)) fun u hu => h2 u (mem_sphere_zero_iff_norm.mpr hu)
    exact hu v' ⟨w', a, b, c⟩
  have uv : u v = w := wone _ (nearby.self_of_nhds.1.le) nearby.self_of_nhds.2.1
  -- the implicit function
  have an := hΦ v hv w wr.le
  have hc : ContDiffAt ℂ ω Φ (v, w) := an.contDiffAt
  have hval : (fderiv ℂ Φ (v, w) ∘L .inr ℂ ℂ ℂ) 1 ≠ 0 := by
    have h1 := an.differentiableAt.hasFDerivAt
    have h2 : HasDerivAt (fun u : ℂ => (v, u)) (0, 1) w := (hasDerivAt_const w v).prodMk (hasDerivAt_id w)
    have h3 := (HasFDerivAt.comp_hasDerivAt (l := Φ) w h1 h2).deriv
    have h3 : deriv (fun u => Φ (v, u)) w = fderiv ℂ Φ (v, w) (0, 1) := h3
    rw [h3] at wd; simpa using wd
  have hinv : (fderiv ℂ Φ (v, w) ∘L .inr ℂ ℂ ℂ).IsInvertible := by
    set L := fderiv ℂ Φ (v, w) ∘L .inr ℂ ℂ ℂ with hL
    refine ⟨ContinuousLinearEquiv.unitsEquivAut ℂ (Units.mk0 (L 1) hval), ?_⟩
    ext; simp
  have hψ := hc.contDiffAt_implicitFunction (by simp) hinv
  have at0 := hc.eventually_apply_implicitFunction (by simp) hinv
  have self := hc.implicitFunction_apply_self (by simp) hinv
  refine hψ.analyticAt.congr ?_
  have small : ∀ᶠ v' in 𝓝 v, ‖hc.implicitFunction (by simp) hinv v'‖ < r := by
    refine hψ.continuousAt.norm.eventually (gt_mem_nhds ?_)
    exact (congrArg norm self).trans_lt wr
  filter_upwards [nearby, at0, small] with v' n1 n2 n3
  exact n1.2.2 _ n3.le (by rw [n2, w0])

end zero

end Surpyval.RingTurns

#print axioms Surpyval.RingTurns.near_tangent
#print axioms Surpyval.RingTurns.zero_analytic
