import SurpyvalProofs.MeasureOffsetWindowSquaresRules

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: the second derivatives

Theorem 46, parts 1, 3 and 4, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows"). The slopes and the second derivatives are stated by `Bends f x g H` of
`MeasureOffsetWindowSquaresRules.lean`: `g u` is the slope of `f` at `x` along the step `u`, and `H u v` the second derivative by `u` and `v`. With the unit steps for `u` and `v` they are the numbers of the page.

* **Part 1.** `log_ratio`: `log ρ` (and `log σ`) by `-λ N`, by `log (λ M) + κ(λ M)` for the start of the point if it is ahead, and minus that for the start of the pivot. `way_line_bends`, `start_bends` and `rate_bends`:
  the slopes and the second derivatives of these. `log_ratio_bends` and `log_ratio_bends_ahead` put them together.
* **Part 3.** `half_square_bends`: those of half `(F - p)²` without an end; `half_square_bends_end`: with one.
* **Part 4.** `bends_in_fast` and `bends_in_slow`: by `c` and `s`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N1 N2 N_slope N1_slope)
open MeasureWindowSquares (gone)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- `ψ(t) = 1 + t κ'(t)`. -/
noncomputable def psi (t : ℝ) : ℝ := 1 + t * kappa1 t

/-- `ψ'(t) = κ'(t) + t κ''(t)`. -/
noncomputable def psi1 (t : ℝ) : ℝ := kappa1 t + t * kappa2 t

lemma psi_has_slope (t : ℝ) : HasDerivAt psi (psi1 t) t := by
  refine (((hasDerivAt_id t).mul (hasDerivAt_kappa1 t)).const_add 1).congr_deriv ?_
  simp [psi1]

/-- `ψ(t) = t / (e ^ t - 1)`. -/
theorem psi_closed {t : ℝ} (ht : t ≠ 0) : psi t = t / (exp t - 1) := by
  have := expm1_ne ht
  rw [psi, kappa1_of_ne ht]; field_simp; ring

/-! ## Part 1: the log of a ratio -/

/-- `log (λ M) + κ(λ M)` for the way `M = N(y, a)` to a start that is ahead of the offset, and 0 for one that is passed. -/
noncomputable def startLog (y l s : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (z : ℝ) => if s * z < 1 then log (l * N y z s) + kappa (l * N y z s) else 0

section Part1

variable {v y z l s : ℝ} {A a : WithTop ℝ}

lemma startLog_coe : startLog y l s (z : ℝ) = if s * z < 1 then log (l * N y z s) + kappa (l * N y z s) else 0 := rfl

lemma startLog_is (hl : 0 < l) (hy : s * y < 1) (ha : (y : WithTop ℝ) < a) (hv : s * v < 1) :
    log (hazardAt v y l s - hazardFrom v l s a) = -(l * N v y s) + startLog y l s a := by
  have out : log (hazardAt v y l s) = -(l * N v y s) := by rw [hazardAt_in hy, log_exp]
  cases a with
  | top => rw [hazardFrom_top, sub_zero, out]; simp [startLog]
  | coe z =>
    rw [startLog_coe, hazardFrom_coe]
    split_ifs with h
    · have m := mul_pos hl (way_above (WithTop.coe_lt_coe.mp ha) hy h)
      have e := hazard_between (v := v) (l := l) hv hy h
      have e2 : l * (hazardAt v y l s * begun l (N y z s)) = exp (-(l * N v y s)) * (l * N y z s * exp (kappa (l * N y z s))) := by rw [begun, hazardAt_in hy]; ring
      rw [e, e2, log_mul (exp_pos _).ne' (mul_pos m (exp_pos _)).ne', log_mul m.ne' (exp_pos _).ne', log_exp, log_exp]
    · rw [hazardAt_out (not_lt.mp h), sub_zero, out, add_zero]

/-- **Theorem 46, part 1, the formula.** At a place that the offset has not passed `log ρ = -λ N + [a ahead] {log (λ M) + κ(λ M)} - [A ahead] {log (λ M_k) + κ(λ M_k)}`, for the place of an
age (`ρ`) or of an end (`σ`). -/
theorem log_ratio (hl : 0 < l) (hv : s * v < 1) (hy : s * y < 1) (hA : (v : WithTop ℝ) < A) (ha : (y : WithTop ℝ) < a) :
    log (ratioTo v A a y l s) = -(l * N v y s) + startLog y l s a - startLog v l s A := by
  have e := startLog_is (v := v) hl hv hA hv
  rw [hazardAt_pivot hv, MeasureOffsetSquares.N_same, mul_zero, neg_zero, zero_add] at e
  rw [ratio_of_ne hl.ne', log_div (sub_pos.mpr (hazard_falls hl hv hy ha)).ne' (pivot_pos hl hv hA).ne', startLog_is hl hy ha hv, e]

/-- With both starts ahead `log λ` is not there, and the formula holds for `λ = 0` too. -/
theorem log_ratio_ahead {A a : ℝ} (hv : s * v < 1) (hy : s * y < 1) (hA : v < A) (ha : y < a) (hA' : s * A < 1) (ha' : s * a < 1) :
    log (ratioTo v A a y l s) = -(l * N v y s) + (log (N y a s) + kappa (l * N y a s)) - (log (N v A s) + kappa (l * N v A s)) := by
  have m1 := way_above ha hy ha'
  have m2 := way_above hA hv hA'
  rw [ratio_by_kappa hv hy ha' hA', hazardAt_in hy, begun, begun, log_div (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_mul m1.ne' (by positivity),
    log_mul m2.ne' (by positivity), log_exp, log_exp, log_exp]

lemma way_bends (hv : s * v < 1) (hy : s * y < 1) : Bends (fun q : ℝ × ℝ => N v y q.2) (l, s) (fun u => N1 v y s * u.2) fun u w => N2 v y s * u.2 * w.2 := by
  refine (bends_of_real (φ := N v y) (φ1 := N1 v y) (φ2 := N2 v y s) (t := s) ?_ (N1_slope hv hy)).second
  have o : IsOpen ({r : ℝ | r * v < 1} ∩ {r : ℝ | r * y < 1}) := (isOpen_lt (by fun_prop) continuous_const).inter (isOpen_lt (by fun_prop) continuous_const)
  filter_upwards [o.mem_nhds ⟨hv, hy⟩] with r hr using N_slope hr.1 hr.2

lemma lam_bends : Bends (fun q : ℝ × ℝ => q.1) (l, s) (fun u => u.1) fun _ _ => 0 := bends_linear (ContinuousLinearMap.fst ℝ ℝ ℝ)

/-- **Theorem 46, part 1**: the slopes of `-λ N` by `λ` and `s` are `-N` and `-λ N'`, and its second derivatives 0, `-N'` and `-λ N''`. -/
theorem way_line_bends (hv : s * v < 1) (hy : s * y < 1) : Bends (fun q : ℝ × ℝ => -(q.1 * N v y q.2)) (l, s) (fun u => -N v y s * u.1 + -(l * N1 v y s) * u.2)
    fun u w => -N1 v y s * (u.1 * w.2 + u.2 * w.1) + -(l * N2 v y s) * (u.2 * w.2) :=
  (lam_bends.mul (way_bends hv hy)).neg.congr (fun u => by ring) fun u w => by ring

lemma log_second {t : ℝ} (ht : 0 < t) : (∀ᶠ r in 𝓝 t, HasDerivAt log r⁻¹ r) ∧ HasDerivAt (fun r : ℝ => r⁻¹) (-(t ^ 2)⁻¹) t :=
  ⟨(lt_mem_nhds ht).mono fun r hr => hasDerivAt_log (ne_of_gt hr), by simpa using hasDerivAt_inv ht.ne'⟩

lemma kappa_second (t : ℝ) : (∀ᶠ r in 𝓝 t, HasDerivAt kappa (kappa1 r) r) ∧ HasDerivAt kappa1 (kappa2 t) t := ⟨Eventually.of_forall hasDerivAt_kappa, hasDerivAt_kappa1 t⟩

/-- **Theorem 46, part 1**: with `M = N(y, a)` and `t = λ M` the slopes of `log M + κ(λ M)` by `λ` and `s` are `M κ'(t)` and `M' / M ψ(t)`, and its second derivatives `M² κ''(t)`, `M' ψ'(t)` and
`M'' / M ψ(t) - (M' / M)² (1 - t² κ''(t))`. -/
theorem start_bends (hy : s * y < 1) (hz : s * z < 1) (h : y < z) :
    Bends (fun q : ℝ × ℝ => log (N y z q.2) + kappa (q.1 * N y z q.2)) (l, s)
      (fun u => N y z s * kappa1 (l * N y z s) * u.1 + N1 y z s / N y z s * psi (l * N y z s) * u.2)
      fun u w => N y z s ^ 2 * kappa2 (l * N y z s) * (u.1 * w.1) + N1 y z s * psi1 (l * N y z s) * (u.1 * w.2 + u.2 * w.1) +
        (N2 y z s / N y z s * psi (l * N y z s) - (N1 y z s / N y z s) ^ 2 * (1 - (l * N y z s) ^ 2 * kappa2 (l * N y z s))) * (u.2 * w.2) := by
  have m := way_above h hy hz
  have w := way_bends (l := l) hy hz
  have a := w.by (φ := log) (φ1 := fun r => r⁻¹) (log_second m).1 (log_second m).2
  have b := (lam_bends.mul w).by (φ := kappa) (φ1 := kappa1) (kappa_second _).1 (kappa_second _).2
  refine (a.add b).congr (fun u => ?_) fun u w => ?_
  · simp only [psi]; field_simp; ring
  · simp only [psi, psi1]; field_simp; ring

/-- **Theorem 46, part 1**: `log λ`, which is left where just one of the two starts is ahead, has the slope `1 / λ` and the second derivative `-1 / λ²`. -/
theorem rate_bends (hl : 0 < l) : Bends (fun q : ℝ × ℝ => log q.1) (l, s) (fun u => 1 / l * u.1) fun u w => -(1 / l ^ 2) * (u.1 * w.1) :=
  (lam_bends.by (φ := log) (φ1 := fun r => r⁻¹) (log_second hl).1 (log_second hl).2).congr (fun u => by simp only; ring) fun u w => by simp only; ring

/-- The slopes of `log (λ M) + κ(λ M)`, and its second derivatives: 0 for a start that is passed. -/
noncomputable def startSlope (y l s : ℝ) : WithTop ℝ → ℝ × ℝ → ℝ
  | ⊤, _ => 0
  | (z : ℝ), u => if s * z < 1 then 1 / l * u.1 + (N y z s * kappa1 (l * N y z s) * u.1 + N1 y z s / N y z s * psi (l * N y z s) * u.2) else 0
noncomputable def startBend (y l s : ℝ) : WithTop ℝ → ℝ × ℝ → ℝ × ℝ → ℝ
  | ⊤, _, _ => 0
  | (z : ℝ), u, w => if s * z < 1 then -(1 / l ^ 2) * (u.1 * w.1) + (N y z s ^ 2 * kappa2 (l * N y z s) * (u.1 * w.1) + N1 y z s * psi1 (l * N y z s) * (u.1 * w.2 + u.2 * w.1) +
        (N2 y z s / N y z s * psi (l * N y z s) - (N1 y z s / N y z s) ^ 2 * (1 - (l * N y z s) ^ 2 * kappa2 (l * N y z s))) * (u.2 * w.2)) else 0

lemma startLog_bends (hl : 0 < l) (hy : s * y < 1) (ha : (y : WithTop ℝ) < a) (ca : Clear s a) :
    Bends (fun q : ℝ × ℝ => startLog y q.1 q.2 a) (l, s) (startSlope y l s a) (startBend y l s a) := by
  cases a with
  | top => exact bends_const 0
  | coe z =>
    have h := WithTop.coe_lt_coe.mp ha
    have o : ∀ c : ℝ, IsOpen {q : ℝ × ℝ | q.2 * c < 1} := fun c => isOpen_lt (by fun_prop) continuous_const
    rcases lt_or_gt_of_ne (show s * z ≠ 1 from ca) with c | c
    · refine ((rate_bends hl).add (start_bends hy c h)).congr (fun u => by simp [startSlope, c]) (fun u w => by simp [startBend, c]) |>.near ?_
      have pos : ∀ᶠ q : ℝ × ℝ in 𝓝 (l, s), 0 < q.1 := (isOpen_lt continuous_const (by fun_prop) : IsOpen {q : ℝ × ℝ | 0 < q.1}).mem_nhds hl
      filter_upwards [(o z).mem_nhds c, (o y).mem_nhds hy, pos] with q h1 h2 h3
      have h1 : q.2 * z < 1 := h1
      rw [startLog_coe, ite_eq_left h1, log_mul h3.ne' (way_above h h2 h1).ne', add_assoc]
    · refine (bends_const (0 : ℝ)).congr (fun u => by simp [startSlope, c.le, not_lt.mpr]) (fun u w => by simp [startBend, c.le, not_lt.mpr]) |>.near ?_
      filter_upwards [(isOpen_lt continuous_const (by fun_prop) : IsOpen {q : ℝ × ℝ | 1 < q.2 * z}).mem_nhds c] with q h1
      rw [startLog_coe, ite_eq_right (not_lt.mpr (le_of_lt h1))]

/-- **Theorem 46, part 1, put together**: the slopes and the second derivatives of `log ρ` at a `λ > 0`, where no start is just reached. -/
theorem log_ratio_bends (hl : 0 < l) (hv : s * v < 1) (hy : s * y < 1) (hA : (v : WithTop ℝ) < A) (ha : (y : WithTop ℝ) < a) (cA : Clear s A) (ca : Clear s a) :
    Bends (fun q : ℝ × ℝ => log (ratioTo v A a y q.1 q.2)) (l, s)
      (fun u => -N v y s * u.1 + -(l * N1 v y s) * u.2 + startSlope y l s a u - startSlope v l s A u)
      fun u w => -N1 v y s * (u.1 * w.2 + u.2 * w.1) + -(l * N2 v y s) * (u.2 * w.2) + startBend y l s a u w - startBend v l s A u w := by
  refine (((way_line_bends hv hy).add (startLog_bends hl hy ha ca)).sub (startLog_bends hl hv hA cA)).near ?_
  have o : ∀ c : ℝ, IsOpen {q : ℝ × ℝ | q.2 * c < 1} := fun c => isOpen_lt (by fun_prop) continuous_const
  have pos : ∀ᶠ q : ℝ × ℝ in 𝓝 (l, s), 0 < q.1 := (isOpen_lt continuous_const (by fun_prop) : IsOpen {q : ℝ × ℝ | 0 < q.1}).mem_nhds hl
  filter_upwards [(o v).mem_nhds hv, (o y).mem_nhds hy, pos] with q h1 h2 h3 using log_ratio h3 h1 h2 hA ha

/-- And with both starts ahead, at `λ = 0` too. -/
theorem log_ratio_bends_ahead {A a : ℝ} (hv : s * v < 1) (hy : s * y < 1) (hA : v < A) (ha : y < a) (hA' : s * A < 1) (ha' : s * a < 1) :
    Bends (fun q : ℝ × ℝ => log (ratioTo v A a y q.1 q.2)) (l, s)
      (fun u => -N v y s * u.1 + -(l * N1 v y s) * u.2 + (N y a s * kappa1 (l * N y a s) * u.1 + N1 y a s / N y a s * psi (l * N y a s) * u.2) -
        (N v A s * kappa1 (l * N v A s) * u.1 + N1 v A s / N v A s * psi (l * N v A s) * u.2))
      fun u w => -N1 v y s * (u.1 * w.2 + u.2 * w.1) + -(l * N2 v y s) * (u.2 * w.2) +
        (N y a s ^ 2 * kappa2 (l * N y a s) * (u.1 * w.1) + N1 y a s * psi1 (l * N y a s) * (u.1 * w.2 + u.2 * w.1) +
          (N2 y a s / N y a s * psi (l * N y a s) - (N1 y a s / N y a s) ^ 2 * (1 - (l * N y a s) ^ 2 * kappa2 (l * N y a s))) * (u.2 * w.2)) -
        (N v A s ^ 2 * kappa2 (l * N v A s) * (u.1 * w.1) + N1 v A s * psi1 (l * N v A s) * (u.1 * w.2 + u.2 * w.1) +
          (N2 v A s / N v A s * psi (l * N v A s) - (N1 v A s / N v A s) ^ 2 * (1 - (l * N v A s) ^ 2 * kappa2 (l * N v A s))) * (u.2 * w.2)) := by
  refine (((way_line_bends hv hy).add (start_bends hy ha' ha)).sub (start_bends hv hA' hA)).near ?_
  have o : ∀ c : ℝ, IsOpen {q : ℝ × ℝ | q.2 * c < 1} := fun c => isOpen_lt (by fun_prop) continuous_const
  filter_upwards [(o v).mem_nhds hv, (o y).mem_nhds hy, (o A).mem_nhds hA', (o a).mem_nhds ha'] with q h1 h2 h3 h4 using log_ratio_ahead h1 h2 hA ha h3 h4

end Part1

/-! ## Part 3: the square of a point -/

section Part3

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {x : E} {r t : E → ℝ} {L K : E → ℝ} {LL KK : E → E → ℝ} {h p : ℝ}

/-- `D = h ρ`, with `log ρ` as a function of the other numbers. -/
lemma hazard_bends (hr : Bends r x L LL) : Bends (fun q : ℝ × E => q.1 * exp (r q.2)) (h, x) (fun u => exp (r x) * u.1 + h * exp (r x) * L u.2)
    fun u w => exp (r x) * (u.1 * L w.2 + w.1 * L u.2) + h * exp (r x) * (L u.2 * L w.2 + LL u.2 w.2) := by
  have e := (hr.second (F := ℝ) (y := h)).by (φ := exp) (φ1 := exp) (φ2 := exp (r x)) (Eventually.of_forall hasDerivAt_exp) (hasDerivAt_exp _)
  exact ((bends_linear (x := (h, x)) (ContinuousLinearMap.fst ℝ ℝ E)).mul e).congr (fun u => by simp; ring) fun u w => by simp; ring

/-- Half the square of `f - p`. -/
lemma half_square {f : E → ℝ} {g : E → ℝ} {H : E → E → ℝ} (hf : Bends f x g H) :
    Bends (fun q => (f q - p) ^ 2 / 2) x (fun u => (f x - p) * g u) fun u w => g u * g w + (f x - p) * H u w := by
  have a := hf.sub (bends_const p)
  exact (((a.mul a).const_mul (1 / 2)).near (Eventually.of_forall fun q => by simp only; ring)).congr (fun u => by ring) fun u w => by ring

/-- **Theorem 46, part 3, without an end.** With `ρ = exp (r x)`, `D = h ρ`, `F = 1 - exp (-D)` and `V = D exp (-D) + (F - p) (1 - D)` half the slopes of `(F - p)²` are `(F - p) ρ exp (-D)` by `h` and
`(F - p) D exp (-D) L j` by the others, and half the second derivatives `ρ² exp (-D) (p - 1 + 2 exp (-D))`, `ρ exp (-D) V L j` and `D exp (-D) {V L j L l + (F - p) L j l}`. -/
theorem half_square_bends (hr : Bends r x L LL) :
    let ρ := exp (r x)
    let D := h * ρ
    let F := 1 - exp (-D)
    let V := D * exp (-D) + (F - p) * (1 - D)
    Bends (fun q : ℝ × E => (gone (q.1 * exp (r q.2)) - p) ^ 2 / 2) (h, x) (fun u => (F - p) * ρ * exp (-D) * u.1 + (F - p) * D * exp (-D) * L u.2)
      fun u w => ρ ^ 2 * exp (-D) * (p - 1 + 2 * exp (-D)) * (u.1 * w.1) + ρ * exp (-D) * V * (u.1 * L w.2 + w.1 * L u.2) +
        D * exp (-D) * (V * L u.2 * L w.2 + (F - p) * LL u.2 w.2) := by
  intro ρ D F V
  have d1 : ∀ t : ℝ, HasDerivAt gone (exp (-t)) t := fun t => by
    have := ((hasDerivAt_neg t).exp).const_sub 1
    exact this.congr_deriv (by ring)
  have d2 : HasDerivAt (fun t : ℝ => exp (-t)) (-exp (-D)) D := by simpa using (hasDerivAt_neg D).exp
  have f := (hazard_bends (h := h) hr).by (φ := gone) (φ1 := fun t => exp (-t)) (Eventually.of_forall d1) d2
  refine (half_square (p := p) f).congr (fun u => ?_) fun u w => ?_
  · simp only [gone, F, D, ρ]; ring
  · simp only [gone]
    change (exp (-D) * (ρ * u.1 + D * L u.2)) * (exp (-D) * (ρ * w.1 + D * L w.2)) + (F - p) *
      (-exp (-D) * (ρ * u.1 + D * L u.2) * (ρ * w.1 + D * L w.2) + exp (-D) * (ρ * (u.1 * L w.2 + w.1 * L u.2) + D * (L u.2 * L w.2 + LL u.2 w.2))) = _
    simp only [V, F]; ring

/-- The log of the chance with an end: `κ(h ρ) - κ(h σ) + log ρ - log σ`. -/
noncomputable def chanceLog (r t : E → ℝ) (q : ℝ × E) : ℝ := kappa (q.1 * exp (r q.2)) - kappa (q.1 * exp (t q.2)) + (r q.2 - t q.2)

/-- **Theorem 46, part 3, the `Y`**: with `C = h σ` the slopes `Y_h = ρ κ'(D) - σ κ'(C)` and `Y_j = ψ(D) L j - ψ(C) K j`, and the second derivatives `Y_hh = ρ² κ''(D) - σ² κ''(C)`,
`Y_hj = ρ ψ'(D) L j - σ ψ'(C) K j` and `Y_jl = D ψ'(D) L j L l - C ψ'(C) K j K l + ψ(D) L j l - ψ(C) K j l`. -/
theorem chanceLog_bends (hr : Bends r x L LL) (ht : Bends t x K KK) :
    let ρ := exp (r x)
    let σ := exp (t x)
    let D := h * ρ
    let C := h * σ
    Bends (chanceLog r t) (h, x) (fun u => (ρ * kappa1 D - σ * kappa1 C) * u.1 + (psi D * L u.2 - psi C * K u.2))
      fun u w => (ρ ^ 2 * kappa2 D - σ ^ 2 * kappa2 C) * (u.1 * w.1) + (u.1 * (ρ * psi1 D * L w.2 - σ * psi1 C * K w.2) + w.1 * (ρ * psi1 D * L u.2 - σ * psi1 C * K u.2)) +
        (D * psi1 D * L u.2 * L w.2 - C * psi1 C * K u.2 * K w.2 + psi D * LL u.2 w.2 - psi C * KK u.2 w.2) := by
  intro ρ σ D C
  have a := (hazard_bends (h := h) hr).by (φ := kappa) (φ1 := kappa1) (kappa_second _).1 (kappa_second _).2
  have b := (hazard_bends (h := h) ht).by (φ := kappa) (φ1 := kappa1) (kappa_second _).1 (kappa_second _).2
  have c := (hr.sub ht).second (F := ℝ) (y := h)
  refine ((a.sub b).add c).congr (fun u => ?_) fun u w => ?_
  · simp only [psi, D, C, ρ, σ]; ring
  · simp only [psi, psi1, D, C, ρ, σ]; ring

/-- **Theorem 46, part 3, with an end**: half the slopes of `(F - p)²` are `F (F - p) Y j`, and half its second derivatives `F (2 F - p) Y j Y l + F (F - p) Y j l`, for each two of the numbers. -/
theorem half_square_bends_end {Y : ℝ × E → ℝ} {Y1 : ℝ × E → ℝ} {Y2 : ℝ × E → ℝ × E → ℝ} (hY : Bends Y (h, x) Y1 Y2) :
    let F := exp (Y (h, x))
    Bends (fun q : ℝ × E => (exp (Y q) - p) ^ 2 / 2) (h, x) (fun u => F * (F - p) * Y1 u) fun u w => F * (2 * F - p) * (Y1 u * Y1 w) + F * (F - p) * Y2 u w := by
  intro F
  have e := hY.by (φ := exp) (φ1 := exp) (φ2 := exp (Y (h, x))) (Eventually.of_forall hasDerivAt_exp) (hasDerivAt_exp _)
  exact (half_square (p := p) e).congr (fun u => by simp only [F]; ring) fun u w => by simp only [F]; ring

/-- The other way to write `Y j` and the last two terms of `Y j l`. -/
theorem y_by_kappa (D C L K : ℝ) : psi D * L - psi C * K = D * kappa1 D * L - C * kappa1 C * K + (L - K) := by simp only [psi]; ring

/-- `F` is what part 3 takes it for: at an age that is not reached it is `1 - exp (-h ρ)` without an end, and `exp (Y)` with one. -/
theorem chance_by_logs {v u l s : ℝ} {A a : WithTop ℝ} (hl : l = 0 → ¬Passed s A ∧ ¬Passed s a) (l0 : 0 ≤ l) (hv : s * v < 1) (hu : s * u < 1) (hA : (v : WithTop ℝ) < A) (ha : (u : WithTop ℝ) < a)
    (h : ℝ) : seenChance v A u a ⊥ h l s = gone (h * exp (log (ratioTo v A a u l s))) ∧ ∀ c : ℝ, 0 ≤ s → c < u →
      seenChance v A u a (c : ℝ) h l s = exp (chanceLog (fun q : ℝ × ℝ => log (ratioTo v A a u q.1 q.2)) (fun q => log (ratioTo v A a c q.1 q.2)) (h, l, s)) := by
  have p1 := ratio_above l0 hv hu hA ha hl
  refine ⟨by rw [chance_no_end hu, exp_log p1], fun c s0 hc => ?_⟩
  have p2 := ratio_above l0 hv (proper_before s0 hc.le hu) hA ((WithTop.coe_lt_coe.mpr hc).trans ha) hl
  rw [seen_by_kappa hu, chanceLog]
  simp only
  rw [exp_add, exp_sub (log _), exp_log p1, exp_log p2, mul_comm]

end Part3

/-! ## Part 4: by `c` and `s` -/

section Part4

variable {φ : ℝ × ℝ → ℝ} {L : ℝ × ℝ → ℝ} {LL : ℝ × ℝ → ℝ × ℝ → ℝ} {c s Ll Ls Lll Lls Lss : ℝ}

/-- **Theorem 46, part 4, a fast cell.** A function of `λ` and `s` with the slopes `L λ` and `L s` and the second derivatives `L λλ`, `L λs` and `L ss` has by `c` and `s`, where `λ = c + s`, the slopes `L λ` and
`L s + L λ`, and the second derivatives `L λλ`, `L λλ + L λs` and `L λλ + 2 L λs + L ss`. -/
theorem bends_in_fast (h : Bends φ (c + s, s) (fun u => Ll * u.1 + Ls * u.2) fun u w => Lll * (u.1 * w.1) + Lls * (u.1 * w.2 + u.2 * w.1) + Lss * (u.2 * w.2)) :
    Bends (fun q : ℝ × ℝ => φ (q.1 + q.2, q.2)) (c, s) (fun u => Ll * u.1 + (Ls + Ll) * u.2)
      fun u w => Lll * (u.1 * w.1) + (Lll + Lls) * (u.1 * w.2 + u.2 * w.1) + (Lll + 2 * Lls + Lss) * (u.2 * w.2) := by
  have a : Bends (fun q : ℝ × ℝ => q.1) (c, s) (fun u => u.1) fun _ _ => 0 := lam_bends
  have b : Bends (fun q : ℝ × ℝ => q.2) (c, s) (fun u => u.2) fun _ _ => 0 := bends_linear (ContinuousLinearMap.snd ℝ ℝ ℝ)
  exact (Bends.pair (f := fun q : ℝ × ℝ => q.1 + q.2) (f' := fun q : ℝ × ℝ => q.2) (x := (c, s)) h (a.add b) b).congr (fun u => by simp only; ring) fun u w => by simp only; ring

/-- **Theorem 46, part 4, a slow cell**, where `λ = (1 - c) s`: with `θ = 1 - c` the slopes `-s L λ` and `L s + θ L λ`, and the second derivatives `s² L λλ`, `-L λ - s (L λs + θ L λλ)` and
`L ss + 2 θ L λs + θ² L λλ`. -/
theorem bends_in_slow (h : Bends φ ((1 - c) * s, s) (fun u => Ll * u.1 + Ls * u.2) fun u w => Lll * (u.1 * w.1) + Lls * (u.1 * w.2 + u.2 * w.1) + Lss * (u.2 * w.2)) :
    Bends (fun q : ℝ × ℝ => φ ((1 - q.1) * q.2, q.2)) (c, s) (fun u => -(s * Ll) * u.1 + (Ls + (1 - c) * Ll) * u.2)
      fun u w => s ^ 2 * Lll * (u.1 * w.1) + (-Ll - s * (Lls + (1 - c) * Lll)) * (u.1 * w.2 + u.2 * w.1) + (Lss + 2 * (1 - c) * Lls + (1 - c) ^ 2 * Lll) * (u.2 * w.2) := by
  have a : Bends (fun q : ℝ × ℝ => q.1) (c, s) (fun u => u.1) fun _ _ => 0 := lam_bends
  have b : Bends (fun q : ℝ × ℝ => q.2) (c, s) (fun u => u.2) fun _ _ => 0 := bends_linear (ContinuousLinearMap.snd ℝ ℝ ℝ)
  exact (Bends.pair (f := fun q : ℝ × ℝ => (1 - q.1) * q.2) (f' := fun q : ℝ × ℝ => q.2) (x := (c, s)) h (((bends_const 1).sub a).mul b) b).congr (fun u => by simp only; ring)
    fun u w => by simp only; ring

end Part4

end Surpyval.MeasureOffsetWindowSquares
