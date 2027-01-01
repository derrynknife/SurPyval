import SurpyvalProofs.OffsetWindowSmooth

/-!
# The best Weibull with an offset in windows: the derivatives of the log of a stretch are bounded

The last sentence of **Theorem 11e (c)** of `docs/proofs/offsets_mixtures.rst`, for a closed and bounded cell with `s > 0` and `β = b / s ≥ 2` on which the offset does not reach `t`, and may pass `l`.

* `stretchFirst` and `stretchSecond` are the page's formulas for the derivatives. They are the derivatives: the first by `stretchLog_grad`; the second by `stretch_second_all` for every point at which the offset is
  not just at `l`, and by `stretch_second_held` where it is, in the directions that keep it there. Across that line the second derivatives can jump.
* `time_second`: the second derivatives of `G = b y(l; s)`, by the product rule; `passed_sizes` bounds `W y`, `W ∂y` and `W² ∂²y`.
* **`stretch_share_below`**: `θ` is at most a number below 1 on such a cell. **`stretch_bounded`**: both derivatives are bounded on it, also as the offset comes to `l`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

section Bounds

variable {Ω : Set (ℝ × ℝ)} {b : ℝ × ℝ → ℝ} {d dl dt : ℝ}

/-- The gradient of the log of a stretch, as the page has it: `∂B + σ W Δ`, `Δ = W (∂B - ∂G)`. The `σ` term is `0` where the offset is at `l` or past it. -/
noncomputable def stretchFirst (b : ℝ × ℝ → ℝ) (dl dt : ℝ) (ω : ℝ × ℝ) : ℝ × ℝ →L[ℝ] ℝ :=
  timeGrad b dt ω + (sigmaAt ω.1 (b ω) dl dt * (1 + ω.1 * dl)) • (1 + ω.1 * dl) • (timeGrad b dt ω - timeGrad b dl ω)

/-- The second derivatives of the log of a stretch in the directions `i` and `j`, as the page has them: `∂ᵢⱼB + σ (W² ∂ᵢⱼB - W² ∂ᵢⱼG) - σ / (1 - θ) Δᵢ Δⱼ`. -/
noncomputable def stretchSecond (b : ℝ × ℝ → ℝ) (dl dt : ℝ) (ω i j : ℝ × ℝ) : ℝ :=
  fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i +
    sigmaAt ω.1 (b ω) dl dt * ((1 + ω.1 * dl) ^ 2 * fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i -
      (1 + ω.1 * dl) ^ 2 * fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dl) ω j i) -
    sigmaAt ω.1 (b ω) dl dt / (1 - passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt))) *
      (((1 + ω.1 * dl) * (timeGrad b dt ω i - timeGrad b dl ω i)) * ((1 + ω.1 * dl) * (timeGrad b dt ω j - timeGrad b dl ω j)))

/-- **Theorem 11e (c): its second derivatives**, before the offset comes to `l` and past it: everywhere but where it is just at `l`. -/
theorem stretch_second_all (hb : ContDiff ℝ 2 b) {ω : ℝ × ℝ} (hs : 0 < ω.1) (hb0 : 0 < b ω) (hd : dl < dt) (ht : 0 < 1 + ω.1 * dt) (hW : 1 + ω.1 * dl ≠ 0) (i j : ℝ × ℝ) :
    HasDerivAt (fun τ : ℝ => fderiv ℝ (fun ω => stretchLog ω.1 (b ω) dl dt) (ω + τ • j) i) (stretchSecond b dl dt ω i j) 0 := by
  rcases lt_or_gt_of_ne hW with h | h
  · have hz : sigmaAt ω.1 (b ω) dl dt = 0 := by rw [sigmaAt, ite_eq_right (not_lt.mpr h.le)]
    have e : stretchSecond b dl dt ω i j = fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i := by rw [stretchSecond, hz]; ring
    rw [e]
    have line0 : ω + (0:ℝ) • j = ω := by simp
    have lineD : HasDerivAt (fun τ : ℝ => ω + τ • j) j 0 := line_deriv ω j 0
    have h1 : ContDiffAt ℝ 1 (fderiv ℝ fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) ω := (time_contDiffAt hb ht).fderiv_right (by norm_num)
    have h2 : HasFDerivAt (fderiv ℝ fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω) (ω + (0:ℝ) • j) := by
      rw [line0]; exact (h1.differentiableAt (by norm_num)).hasFDerivAt
    have h3 : HasDerivAt (fun τ : ℝ => fderiv ℝ (fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) (ω + τ • j)) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j) 0 :=
      HasFDerivAt.comp_hasDerivAt (f := fun τ : ℝ => ω + τ • j) 0 h2 lineD
    have h4 := h3.clm_apply (hasDerivAt_const (0:ℝ) i)
    have h5 : HasDerivAt (fun τ : ℝ => fderiv ℝ (fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) (ω + τ • j) i) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i) 0 := by simpa using h4
    refine h5.congr_of_eventuallyEq ?_
    have c1 : Continuous fun ω : ℝ × ℝ => 1 + ω.1 * dl := by fun_prop
    have c2 : Continuous fun ω : ℝ × ℝ => 1 + ω.1 * dt := by fun_prop
    have near : ∀ᶠ ω' in 𝓝 (ω + (0:ℝ) • j), 1 + ω'.1 * dl < 0 ∧ 0 < 1 + ω'.1 * dt := by
      rw [line0]; exact (c1.continuousAt.eventually (gt_mem_nhds h)).and (c2.continuousAt.eventually (lt_mem_nhds ht))
    filter_upwards [lineD.continuousAt.eventually near.eventually_nhds] with τ hτ
    have e2 : (fun ω => stretchLog ω.1 (b ω) dl dt) =ᶠ[𝓝 (ω + τ • j)] fun ω => b ω * farAge ω.1 dt := by
      filter_upwards [hτ] with ω' h' using stretchLog_past h'.1.le h'.2
    rw [e2.fderiv_eq]
  · exact stretchLog_second hb hs hb0 hd h i j

/-- And where the offset is just at `l`, in the directions that keep it there. So along every segment the page's second derivative is that of the log of the stretch but at one point at most, the one at which the
offset comes to `l`. (`stretchFirst` is the gradient by `stretchLog_grad`.) -/
theorem stretch_second_held (hb : ContDiff ℝ 2 b) {ω j : ℝ × ℝ} (ht : 0 < 1 + ω.1 * dt) (hW : 1 + ω.1 * dl = 0) (hj : j.1 = 0) (i : ℝ × ℝ) :
    HasDerivAt (fun τ : ℝ => stretchFirst b dl dt (ω + τ • j) i) (stretchSecond b dl dt ω i j) 0 := by
  have at_l : ∀ τ : ℝ, (ω + τ • j).1 = ω.1 := fun τ => by simp [hj]
  have hz : ∀ b' : ℝ, sigmaAt ω.1 b' dl dt = 0 := fun b' => by rw [sigmaAt, ite_eq_right (not_lt.mpr hW.le)]
  have e1 : (fun τ : ℝ => stretchFirst b dl dt (ω + τ • j) i) = fun τ : ℝ => fderiv ℝ (fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) (ω + τ • j) i := funext fun τ => by
    rw [(time_grad (hb.differentiable (by norm_num) _) (by rw [at_l]; exact ht)).fderiv, stretchFirst, at_l, hz, zero_mul, zero_smul, add_zero]
  have e2 : stretchSecond b dl dt ω i j = fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i := by rw [stretchSecond, hz]; ring
  rw [e1, e2]
  have line0 : ω + (0:ℝ) • j = ω := by simp
  have h1 : ContDiffAt ℝ 1 (fderiv ℝ fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) ω := (time_contDiffAt hb ht).fderiv_right (by norm_num)
  have h2 : HasFDerivAt (fderiv ℝ fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω) (ω + (0:ℝ) • j) := by
    rw [line0]; exact (h1.differentiableAt (by norm_num)).hasFDerivAt
  have h3 : HasDerivAt (fun τ : ℝ => fderiv ℝ (fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) (ω + τ • j)) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j) 0 :=
    HasFDerivAt.comp_hasDerivAt (f := fun τ : ℝ => ω + τ • j) 0 h2 (line_deriv ω j 0)
  simpa using h3.clm_apply (hasDerivAt_const (0:ℝ) i)

/-- **The second derivatives of `b y(d; s)`**, by the product rule. -/
theorem time_second (hb : ContDiff ℝ 2 b) {ω : ℝ × ℝ} (h : 0 < 1 + ω.1 * d) (i j : ℝ × ℝ) :
    fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω j i = farAge ω.1 d * fderiv ℝ (fderiv ℝ b) ω j i + deriv (fun s => farAge s d) ω.1 * (i.1 * fderiv ℝ b ω j + j.1 * fderiv ℝ b ω i) +
      b ω * deriv (deriv fun s => farAge s d) ω.1 * (i.1 * j.1) := by
  have hdb : Differentiable ℝ b := hb.differentiable (by norm_num)
  have line0 : ω + (0:ℝ) • j = ω := by simp
  have lineD : HasDerivAt (fun τ : ℝ => ω + τ • j) j 0 := line_deriv ω j 0
  have c1 : Continuous fun ω : ℝ × ℝ => 1 + ω.1 * d := by fun_prop
  have along : ∀ {f : ℝ × ℝ → ℝ} {f' : ℝ × ℝ →L[ℝ] ℝ}, HasFDerivAt f f' ω → HasDerivAt (fun τ : ℝ => f (ω + τ • j)) (f' j) 0 := fun {f f'} hf => by
    rw [← line0] at hf
    exact HasFDerivAt.comp_hasDerivAt (f := fun τ : ℝ => ω + τ • j) 0 hf lineD
  -- the second derivative is that of the gradient along the line
  have h1 : ContDiffAt ℝ 1 (fderiv ℝ fun ω : ℝ × ℝ => b ω * farAge ω.1 d) ω := (time_contDiffAt hb h).fderiv_right (by norm_num)
  have left : HasDerivAt (fun τ : ℝ => timeGrad b d (ω + τ • j) i) (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω j i) 0 := by
    have h2 : HasFDerivAt (fun ω' => fderiv ℝ (fun ω : ℝ × ℝ => b ω * farAge ω.1 d) ω' i) ((ContinuousLinearMap.apply ℝ ℝ i).comp (fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω)) ω :=
      (ContinuousLinearMap.apply ℝ ℝ i).hasFDerivAt.comp ω (h1.differentiableAt (by norm_num)).hasFDerivAt
    refine (along h2).congr_of_eventuallyEq ?_
    have h3 : ∀ᶠ ω' in 𝓝 (ω + (0:ℝ) • j), 0 < 1 + ω'.1 * d := by rw [line0]; exact c1.continuousAt.eventually (lt_mem_nhds h)
    filter_upwards [lineD.continuousAt.eventually h3] with τ hτ
    rw [(time_grad (hdb _) hτ).fderiv]
  -- and the product rule
  have e2 : deriv (fun s => farAge s d) =ᶠ[𝓝 ω.1] fun s => -(d ^ 2 * rayMean 1 (s * d)) := by
    have hc : Continuous fun s : ℝ => 1 + s * d := by fun_prop
    filter_upwards [hc.continuousAt.eventually (lt_mem_nhds h)] with s' h' using (farAge_deriv h').deriv
  have d1 := (farAge_deriv h).deriv
  have d2 : deriv (deriv fun s => farAge s d) ω.1 = 2 * d ^ 3 * rayMean 2 (ω.1 * d) := by rw [e2.deriv_eq, (farAge_deriv2 h).deriv]
  have p1 : HasDerivAt (fun τ : ℝ => b (ω + τ • j)) (fderiv ℝ b ω j) 0 := along (hdb ω).hasFDerivAt
  have p2 : HasDerivAt (fun τ : ℝ => -(d ^ 2 * rayMean 1 ((ω + τ • j).1 * d))) (2 * d ^ 3 * rayMean 2 (ω.1 * d) * j.1) 0 :=
    (along (HasDerivAt.comp_hasFDerivAt (f := fun ω : ℝ × ℝ => ω.1) ω (farAge_deriv2 h) hasFDerivAt_fst)).congr_deriv (by simp)
  have p3 : HasDerivAt (fun τ : ℝ => farAge (ω + τ • j).1 d) (-(d ^ 2 * rayMean 1 (ω.1 * d)) * j.1) 0 :=
    (along (HasDerivAt.comp_hasFDerivAt (f := fun ω : ℝ × ℝ => ω.1) ω (farAge_deriv h) hasFDerivAt_fst)).congr_deriv (by simp)
  have p4 : HasDerivAt (fun τ : ℝ => fderiv ℝ b (ω + τ • j) i) (fderiv ℝ (fderiv ℝ b) ω j i) 0 := by
    have h4 : ContDiffAt ℝ 1 (fderiv ℝ b) ω := hb.contDiffAt.fderiv_right (by norm_num)
    exact along ((ContinuousLinearMap.apply ℝ ℝ i).hasFDerivAt.comp ω (h4.differentiableAt (by norm_num)).hasFDerivAt)
  have right := (p1.mul (p2.mul_const i.1)).add (p3.mul p4)
  have e : (fun τ : ℝ => timeGrad b d (ω + τ • j) i) = fun τ => b (ω + τ • j) * (-(d ^ 2 * rayMean 1 ((ω + τ • j).1 * d)) * i.1) + farAge (ω + τ • j).1 d * fderiv ℝ b (ω + τ • j) i := rfl
  rw [e] at left
  rw [left.unique right, d1, d2]
  simp only [line0]
  ring

/-- **The sizes of the three products with `W`**, for `s ≥ s₁ > 0`. -/
theorem passed_sizes {s s₁ : ℝ} (hs1 : 0 < s₁) (hs : s₁ ≤ s) (hd : d < 0) (hW : 0 < 1 + s * d) : |(1 + s * d) * farAge s d| ≤ 1 / s₁ ∧ |(1 + s * d) * deriv (fun s => farAge s d) s| ≤ |d| / s₁ + 1 / s₁ ^ 2 ∧
    |(1 + s * d) ^ 2 * deriv (deriv fun s => farAge s d) s| ≤ d ^ 2 / s₁ + 2 * |d| / s₁ ^ 2 + 2 / s₁ ^ 3 := by
  have h0 : 0 < s := hs1.trans_le hs
  obtain ⟨e1, e2, e3⟩ := passed_products h0 hW
  have hW1 : 1 + s * d ≤ 1 := by nlinarith
  have h1 : |(1 + s * d) * log (1 + s * d)| ≤ 1 := by rw [mul_comm]; exact (abs_log_mul_self_lt _ hW hW1).le
  have h2 : |(1 + s * d) ^ 2 * log (1 + s * d)| ≤ 1 := by
    rw [sq, mul_assoc, abs_mul, abs_of_pos hW]
    nlinarith [abs_nonneg ((1 + s * d) * log (1 + s * d))]
  rw [e1, e2, e3]
  refine ⟨?_, ?_, ?_⟩
  · rw [abs_div, abs_of_pos h0]; gcongr
  · refine (abs_sub _ _).trans ?_
    rw [abs_div, abs_div, abs_of_pos h0, abs_of_pos (pow_pos h0 2)]; gcongr
  · have t1 : |(-d ^ 2 / s : ℝ)| ≤ d ^ 2 / s₁ := by rw [neg_div, abs_neg, abs_div, abs_of_pos h0, abs_of_nonneg (sq_nonneg d)]; gcongr
    have t2 : |2 * d * (1 + s * d) / s ^ 2| ≤ 2 * |d| / s₁ ^ 2 := by
      rw [abs_div, abs_mul, abs_mul, abs_of_pos hW, abs_of_pos (pow_pos h0 2), abs_two]
      exact div_le_div₀ (by positivity) (mul_le_of_le_one_right (by positivity) hW1) (by positivity) (by gcongr)
    have t3 : |2 * (1 + s * d) ^ 2 * log (1 + s * d) / s ^ 3| ≤ 2 / s₁ ^ 3 := by
      rw [abs_div, mul_assoc, abs_mul, abs_two, abs_of_pos (pow_pos h0 3)]
      gcongr
      linarith
    have := abs_add_le (-d ^ 2 / s - 2 * d * (1 + s * d) / s ^ 2) (2 * (1 + s * d) ^ 2 * log (1 + s * d) / s ^ 3)
    have := abs_sub (-d ^ 2 / s) (2 * d * (1 + s * d) / s ^ 2)
    linarith

/-- **`θ` is below a number below 1** on a closed and bounded cell on which the offset does not reach `t`. -/
theorem stretch_share_below (hΩ : IsCompact Ω) (hb : ContDiff ℝ 2 b) (hs : ∀ ω ∈ Ω, 0 < ω.1) (hb2 : ∀ ω ∈ Ω, 2 * ω.1 ≤ b ω) (hl : dl < 0) (hd : dl < dt) (ht : ∀ ω ∈ Ω, 0 < 1 + ω.1 * dt) :
    ∃ θ < 1, 0 ≤ θ ∧ ∀ ω ∈ Ω, passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt)) ≤ θ := by
  have hb0 : ∀ ω ∈ Ω, 0 < b ω := fun ω hω => by linarith [hs ω hω, hb2 ω hω]
  rcases Ω.eq_empty_or_nonempty with rfl | hne
  · exact ⟨0, zero_lt_one, le_rfl, fun ω hω => absurd hω (notMem_empty ω)⟩
  have c1 : ContinuousOn (fun ω => passPow ω.1 (b ω) dl) Ω := (passPow_smooth hb (fun ω hω => (hs ω hω).le) hb0 hb2 hl).once.continuousOn
  have c2 : ContinuousOn (fun ω : ℝ × ℝ => exp (-(b ω * farAge ω.1 dt))) Ω := fun ω hω => (time_contDiffAt hb (ht ω hω)).continuousAt.neg.rexp.continuousWithinAt
  obtain ⟨ω0, h0, hmax⟩ := hΩ.exists_isMaxOn hne (c1.mul c2)
  obtain ⟨n0, n1, -⟩ := stretchLog_eq (hs ω0 h0).le (hb0 ω0 h0) hd (ht ω0 h0)
  exact ⟨_, n1, n0, fun ω hω => hmax hω⟩

lemma second_size {L : ℝ × ℝ →L[ℝ] ℝ × ℝ →L[ℝ] ℝ} {K : ℝ} (h : ‖L‖ ≤ K) (i j : ℝ × ℝ) : |L j i| ≤ K * (‖i‖ * ‖j‖) := by
  have h1 : ‖L j i‖ ≤ ‖L‖ * ‖j‖ * ‖i‖ := L.le_opNorm₂ j i
  have h2 := mul_le_mul_of_nonneg_right h (mul_nonneg (norm_nonneg j) (norm_nonneg i))
  rw [← norm_eq_abs]; linarith

lemma first_size {L : ℝ × ℝ →L[ℝ] ℝ} {K : ℝ} (h : ‖L‖ ≤ K) (v : ℝ × ℝ) : |L v| ≤ K * ‖v‖ := (L.le_opNorm v).trans (mul_le_mul_of_nonneg_right h (norm_nonneg v))

/-- With `W ≤ 1` the sizes of `W ∂G` and `W² ∂²G`, from those of `b` and its derivatives and of the three products. -/
lemma time_sizes (hb : ContDiff ℝ 2 b) {ω : ℝ × ℝ} (hW : 0 < 1 + ω.1 * d) (hW1 : 1 + ω.1 * d ≤ 1) {Kb K1 K2 Y0 Y1 Y2 : ℝ} (bb : |b ω| ≤ Kb) (k1 : ‖fderiv ℝ b ω‖ ≤ K1) (k2 : ‖fderiv ℝ (fderiv ℝ b) ω‖ ≤ K2)
    (y0 : |(1 + ω.1 * d) * farAge ω.1 d| ≤ Y0) (y1 : |(1 + ω.1 * d) * deriv (fun s => farAge s d) ω.1| ≤ Y1) (y2 : |(1 + ω.1 * d) ^ 2 * deriv (deriv fun s => farAge s d) ω.1| ≤ Y2) :
    (∀ v : ℝ × ℝ, |(1 + ω.1 * d) * timeGrad b d ω v| ≤ (Kb * Y1 + Y0 * K1) * ‖v‖) ∧
      ∀ i j : ℝ × ℝ, |(1 + ω.1 * d) ^ 2 * fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω j i| ≤ (Y0 * K2 + Y1 * (K1 + K1) + Kb * Y2) * (‖i‖ * ‖j‖) := by
  have Kb0 : 0 ≤ Kb := (abs_nonneg _).trans bb
  have K10 : 0 ≤ K1 := (norm_nonneg _).trans k1
  have Y00 : 0 ≤ Y0 := (abs_nonneg _).trans y0
  have Y10 : 0 ≤ Y1 := (abs_nonneg _).trans y1
  have Y20 : 0 ≤ Y2 := (abs_nonneg _).trans y2
  have Db : ∀ v, |fderiv ℝ b ω v| ≤ K1 * ‖v‖ := first_size k1
  have wle : ∀ x : ℝ, |(1 + ω.1 * d) * x| ≤ |x| := fun x => by rw [abs_mul, abs_of_pos hW]; exact mul_le_of_le_one_left (abs_nonneg x) hW1
  constructor
  · intro v
    have e : (1 + ω.1 * d) * timeGrad b d ω v = b ω * ((1 + ω.1 * d) * deriv (fun s => farAge s d) ω.1) * v.1 + (1 + ω.1 * d) * farAge ω.1 d * fderiv ℝ b ω v := by
      rw [(farAge_deriv hW).deriv]
      change (1 + ω.1 * d) * (b ω * (-(d ^ 2 * rayMean 1 (ω.1 * d)) * v.1) + farAge ω.1 d * fderiv ℝ b ω v) = _
      ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    have a1 : |b ω * ((1 + ω.1 * d) * deriv (fun s => farAge s d) ω.1) * v.1| ≤ Kb * Y1 * ‖v‖ := by
      rw [abs_mul, abs_mul]; exact mul_le_mul (mul_le_mul bb y1 (abs_nonneg _) Kb0) (norm_fst_le v) (abs_nonneg _) (by positivity)
    have a2 : |(1 + ω.1 * d) * farAge ω.1 d * fderiv ℝ b ω v| ≤ Y0 * (K1 * ‖v‖) := by
      rw [abs_mul]; exact mul_le_mul y0 (Db v) (abs_nonneg _) Y00
    linarith
  · intro i j
    have hi := norm_nonneg i
    have hj := norm_nonneg j
    have i1 : |i.1| ≤ ‖i‖ := norm_fst_le i
    have j1 : |j.1| ≤ ‖j‖ := norm_fst_le j
    have D2b : |fderiv ℝ (fderiv ℝ b) ω j i| ≤ K2 * (‖i‖ * ‖j‖) := second_size k2 i j
    have e : (1 + ω.1 * d) ^ 2 * fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 d) ω j i = (1 + ω.1 * d) * ((1 + ω.1 * d) * farAge ω.1 d) * fderiv ℝ (fderiv ℝ b) ω j i +
        (1 + ω.1 * d) * ((1 + ω.1 * d) * deriv (fun s => farAge s d) ω.1) * (i.1 * fderiv ℝ b ω j + j.1 * fderiv ℝ b ω i) +
        b ω * ((1 + ω.1 * d) ^ 2 * deriv (deriv fun s => farAge s d) ω.1) * (i.1 * j.1) := by
      rw [time_second hb hW i j]; ring
    have a1 : |(1 + ω.1 * d) * ((1 + ω.1 * d) * farAge ω.1 d) * fderiv ℝ (fderiv ℝ b) ω j i| ≤ Y0 * (K2 * (‖i‖ * ‖j‖)) := by
      rw [abs_mul]; exact mul_le_mul ((wle _).trans y0) D2b (abs_nonneg _) Y00
    have a2 : |(1 + ω.1 * d) * ((1 + ω.1 * d) * deriv (fun s => farAge s d) ω.1) * (i.1 * fderiv ℝ b ω j + j.1 * fderiv ℝ b ω i)| ≤ Y1 * ((K1 + K1) * (‖i‖ * ‖j‖)) := by
      rw [abs_mul]
      refine mul_le_mul ((wle _).trans y1) ?_ (abs_nonneg _) Y10
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul]
      have m1 := mul_le_mul i1 (Db j) (abs_nonneg _) hi
      have m2 := mul_le_mul j1 (Db i) (abs_nonneg _) hj
      linarith
    have a3 : |b ω * ((1 + ω.1 * d) ^ 2 * deriv (deriv fun s => farAge s d) ω.1) * (i.1 * j.1)| ≤ Kb * Y2 * (‖i‖ * ‖j‖) := by
      rw [abs_mul, abs_mul, abs_mul i.1]
      exact mul_le_mul (mul_le_mul bb y2 (abs_nonneg _) Kb0) (mul_le_mul i1 j1 (abs_nonneg _) hi) (by positivity) (by positivity)
    rw [e]
    refine (abs_add_three _ _ _).trans ?_
    linarith

/-- The two derivatives at a point where the offset is before `l`, from the sizes of their parts. -/
lemma stretch_sizes {ω : ℝ × ℝ} (hW : 0 < 1 + ω.1 * dl) (hW1 : 1 + ω.1 * dl ≤ 1) {θ S B1 B2 G1 G2 : ℝ} (hθ : passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt)) ≤ θ) (hθ1 : θ < 1)
    (s0 : 0 ≤ sigmaAt ω.1 (b ω) dl dt) (sS : sigmaAt ω.1 (b ω) dl dt ≤ S) (B10 : 0 ≤ B1) (G10 : 0 ≤ G1) (tB : ∀ v, |timeGrad b dt ω v| ≤ B1 * ‖v‖)
    (tB2 : ∀ i j, |fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i| ≤ B2 * (‖i‖ * ‖j‖)) (tG : ∀ v, |(1 + ω.1 * dl) * timeGrad b dl ω v| ≤ G1 * ‖v‖)
    (tG2 : ∀ i j, |(1 + ω.1 * dl) ^ 2 * fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dl) ω j i| ≤ G2 * (‖i‖ * ‖j‖)) (i j : ℝ × ℝ) :
    |stretchFirst b dl dt ω i| ≤ (B1 + S * (B1 + G1)) * ‖i‖ ∧ |stretchSecond b dl dt ω i j| ≤ (B2 + S * (B2 + G2) + S / (1 - θ) * ((B1 + G1) * (B1 + G1))) * (‖i‖ * ‖j‖) := by
  have S0 : 0 ≤ S := s0.trans sS
  have hθ' : 0 < 1 - θ := by linarith
  have hi := norm_nonneg i
  have hj := norm_nonneg j
  unfold stretchSecond
  have e1 : stretchFirst b dl dt ω i = timeGrad b dt ω i + sigmaAt ω.1 (b ω) dl dt * ((1 + ω.1 * dl) * ((1 + ω.1 * dl) * (timeGrad b dt ω i - timeGrad b dl ω i))) := by
    change timeGrad b dt ω i + sigmaAt ω.1 (b ω) dl dt * (1 + ω.1 * dl) * ((1 + ω.1 * dl) * (timeGrad b dt ω i - timeGrad b dl ω i)) = _
    ring
  rw [e1]
  have sθ : sigmaAt ω.1 (b ω) dl dt / (1 - passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt))) ≤ S / (1 - θ) := div_le_div₀ S0 sS hθ' (by linarith)
  have sθ0 : 0 ≤ sigmaAt ω.1 (b ω) dl dt / (1 - passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt))) := div_nonneg s0 (by linarith)
  have tB2' := tB2 i j
  have tG2' := tG2 i j
  have tBi := tB i
  have wle : ∀ x : ℝ, |(1 + ω.1 * dl) * x| ≤ |x| := fun x => by rw [abs_mul, abs_of_pos hW]; exact mul_le_of_le_one_left (abs_nonneg x) hW1
  have tD : ∀ v : ℝ × ℝ, |(1 + ω.1 * dl) * (timeGrad b dt ω v - timeGrad b dl ω v)| ≤ (B1 + G1) * ‖v‖ := fun v => by
    rw [mul_sub]
    refine (abs_sub _ _).trans ?_
    have := (wle (timeGrad b dt ω v)).trans (tB v)
    have := tG v
    linarith
  have tDi := tD i
  have tDj := tD j
  generalize sigmaAt ω.1 (b ω) dl dt / (1 - passPow ω.1 (b ω) dl * exp (-(b ω * farAge ω.1 dt))) = sr at *
  generalize sigmaAt ω.1 (b ω) dl dt = sg at *
  generalize fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i = X at *
  generalize fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dl) ω j i = X' at *
  generalize timeGrad b dt ω i - timeGrad b dl ω i = Di at *
  generalize timeGrad b dt ω j - timeGrad b dl ω j = Dj at *
  generalize timeGrad b dt ω i = T at *
  generalize 1 + ω.1 * dl = W at *
  constructor
  · refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_of_nonneg s0]
    have m := mul_le_mul sS ((wle _).trans tDi) (abs_nonneg _) S0
    linarith
  · have tX : |W ^ 2 * X| ≤ B2 * (‖i‖ * ‖j‖) := by rw [sq, mul_assoc]; exact (wle _).trans ((wle _).trans tB2')
    have m1 : |sg * (W ^ 2 * X - W ^ 2 * X')| ≤ S * ((B2 + G2) * (‖i‖ * ‖j‖)) := by
      rw [abs_mul, abs_of_nonneg s0]
      refine mul_le_mul sS ((abs_sub _ _).trans ?_) (abs_nonneg _) S0
      linarith
    have m2 : |sr * ((W * Di) * (W * Dj))| ≤ S / (1 - θ) * (((B1 + G1) * ‖i‖) * ((B1 + G1) * ‖j‖)) := by
      rw [abs_mul, abs_of_nonneg sθ0, abs_mul]
      exact mul_le_mul sθ (mul_le_mul tDi tDj (abs_nonneg _) (by positivity)) (by positivity) (div_nonneg S0 hθ'.le)
    have m3 := abs_add_le X (sg * (W ^ 2 * X - W ^ 2 * X'))
    refine (abs_sub _ _).trans ?_
    linarith

/-- What is continuous on a closed and bounded cell is bounded on it. -/
lemma bound_of {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] (hΩ : IsCompact Ω) {f : ℝ × ℝ → F} (h : ∀ ω ∈ Ω, ContDiffAt ℝ 0 f ω) : ∃ C, ∀ ω ∈ Ω, ‖f ω‖ ≤ C :=
  hΩ.exists_bound_of_continuousOn fun ω hω => (h ω hω).continuousAt.continuousWithinAt

/-- So are `b` and its two derivatives. -/
lemma bound_b (hΩ : IsCompact Ω) (hb : ContDiff ℝ 2 b) : ∃ Kb K1 K2 : ℝ, ∀ ω ∈ Ω, |b ω| ≤ Kb ∧ ‖fderiv ℝ b ω‖ ≤ K1 ∧ ‖fderiv ℝ (fderiv ℝ b) ω‖ ≤ K2 := by
  have cD : ContDiff ℝ 1 (fderiv ℝ b) := hb.fderiv_right (by norm_num)
  obtain ⟨Kb, kb⟩ := bound_of hΩ fun ω _ => (hb.of_le (by norm_num)).contDiffAt
  obtain ⟨K1, k1⟩ := bound_of hΩ fun ω _ => (cD.of_le (by norm_num)).contDiffAt
  obtain ⟨K2, k2⟩ := bound_of hΩ fun ω _ => cD.contDiffAt.fderiv_right (m := 0) (by norm_num)
  exact ⟨Kb, K1, K2, fun ω hω => ⟨kb ω hω, k1 ω hω, k2 ω hω⟩⟩

/-- And `B = b y(t; s)` with its two, and `e^(-B)`. -/
lemma bound_end (hΩ : IsCompact Ω) (hb : ContDiff ℝ 2 b) (ht : ∀ ω ∈ Ω, 0 < 1 + ω.1 * dt) :
    ∃ B1 B2 Ke : ℝ, ∀ ω ∈ Ω, (∀ v, |timeGrad b dt ω v| ≤ B1 * ‖v‖) ∧ (∀ i j, |fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i| ≤ B2 * (‖i‖ * ‖j‖)) ∧ exp (-(b ω * farAge ω.1 dt)) ≤ Ke := by
  have hdb : Differentiable ℝ b := hb.differentiable (by norm_num)
  have c0 : ∀ ω ∈ Ω, ContDiffAt ℝ 2 (fun ω : ℝ × ℝ => b ω * farAge ω.1 dt) ω := fun ω hω => time_contDiffAt hb (ht ω hω)
  have gB : ∀ ω ∈ Ω, timeGrad b dt ω = fderiv ℝ (fun ω => b ω * farAge ω.1 dt) ω := fun ω hω => (time_grad (hdb ω) (ht ω hω)).fderiv.symm
  obtain ⟨B1, b1⟩ := bound_of hΩ fun ω hω => (c0 ω hω).fderiv_right (m := 0) (by norm_num)
  obtain ⟨B2, b2⟩ := bound_of hΩ fun ω hω => ((c0 ω hω).fderiv_right (m := 1) (by norm_num)).fderiv_right (m := 0) (by norm_num)
  obtain ⟨Ke, ke⟩ := bound_of hΩ fun ω hω => ((c0 ω hω).neg.exp).of_le (m := 0) (by norm_num)
  exact ⟨B1, B2, Ke, fun ω hω => ⟨fun v => by rw [gB ω hω]; exact first_size (b1 ω hω) v, second_size (b2 ω hω), (le_abs_self _).trans (ke ω hω)⟩⟩

/-- **Theorem 11e (c): all of it is bounded.** On a closed and bounded cell with `s > 0` and shapes of 2 or more, on which the offset does not reach `t`, one number bounds the page's first and second derivatives of
the log of the stretch in every direction, also as the offset comes to `l`. -/
theorem stretch_bounded (hΩ : IsCompact Ω) (hb : ContDiff ℝ 2 b) (hs : ∀ ω ∈ Ω, 0 < ω.1) (hb2 : ∀ ω ∈ Ω, 2 * ω.1 ≤ b ω) (hl : dl < 0) (hd : dl < dt) (ht : ∀ ω ∈ Ω, 0 < 1 + ω.1 * dt) :
    ∃ K, ∀ ω ∈ Ω, ∀ i j : ℝ × ℝ, |stretchFirst b dl dt ω i| ≤ K * ‖i‖ ∧ |stretchSecond b dl dt ω i j| ≤ K * (‖i‖ * ‖j‖) := by
  rcases Ω.eq_empty_or_nonempty with rfl | hne
  · exact ⟨0, fun ω hω => absurd hω (notMem_empty ω)⟩
  obtain ⟨ωs, hωs, hmin⟩ := hΩ.exists_isMinOn hne continuous_fst.continuousOn
  have hs1 : 0 < ωs.1 := hs ωs hωs
  have hsmin : ∀ ω ∈ Ω, ωs.1 ≤ ω.1 := fun ω hω => hmin hω
  generalize ωs.1 = s₁ at *
  obtain ⟨θ, hθ1, hθ0, hθ⟩ := stretch_share_below hΩ hb hs hb2 hl hd ht
  have hθ' : 0 < 1 - θ := by linarith
  obtain ⟨Kb, K1, K2, k⟩ := bound_b hΩ hb
  obtain ⟨B1, B2, Ke, kB⟩ := bound_end hΩ hb ht
  have B10 : 0 ≤ B1 := by
    have h1 := (abs_nonneg _).trans ((kB ωs hωs).1 (1, 1))
    have h2 : (0:ℝ) < ‖((1, 1) : ℝ × ℝ)‖ := norm_pos_iff.mpr (by simp)
    exact nonneg_of_mul_nonneg_left h1 h2
  have Kb0 : 0 ≤ Kb := (abs_nonneg _).trans (k ωs hωs).1
  have K10 : 0 ≤ K1 := (norm_nonneg _).trans (k ωs hωs).2.1
  -- the sizes of `W ∂G` and `W² ∂²G`, and the two numbers
  obtain ⟨G1, hG1⟩ : ∃ G, G = Kb * (|dl| / s₁ + 1 / s₁ ^ 2) + 1 / s₁ * K1 := ⟨_, rfl⟩
  obtain ⟨G2, hG2⟩ : ∃ G, G = 1 / s₁ * K2 + (|dl| / s₁ + 1 / s₁ ^ 2) * (K1 + K1) + Kb * (dl ^ 2 / s₁ + 2 * |dl| / s₁ ^ 2 + 2 / s₁ ^ 3) := ⟨_, rfl⟩
  have G10 : 0 ≤ G1 := by rw [hG1]; positivity
  obtain ⟨S, hS⟩ : ∃ S, S = Ke / (1 - θ) := ⟨_, rfl⟩
  obtain ⟨N1, hN1⟩ : ∃ N, N = B1 + S * (B1 + G1) := ⟨_, rfl⟩
  obtain ⟨N2, hN2⟩ : ∃ N, N = B2 + S * (B2 + G2) + S / (1 - θ) * ((B1 + G1) * (B1 + G1)) := ⟨_, rfl⟩
  refine ⟨max (max B1 B2) (max N1 N2), fun ω hω i j => ?_⟩
  obtain ⟨tB, tB2, ke⟩ := kB ω hω
  have raise : ∀ {x N z : ℝ}, x ≤ N * z → N ≤ max (max B1 B2) (max N1 N2) → 0 ≤ z → x ≤ max (max B1 B2) (max N1 N2) * z := fun h1 h2 h3 => h1.trans (mul_le_mul_of_nonneg_right h2 h3)
  rcases le_or_gt (1 + ω.1 * dl) 0 with hW | hW
  · have hz : sigmaAt ω.1 (b ω) dl dt = 0 := by rw [sigmaAt, ite_eq_right (not_lt.mpr hW)]
    have e1 : stretchFirst b dl dt ω i = timeGrad b dt ω i := by rw [stretchFirst, hz]; simp
    have e2 : stretchSecond b dl dt ω i j = fderiv ℝ (fderiv ℝ fun ω => b ω * farAge ω.1 dt) ω j i := by rw [stretchSecond, hz]; ring
    rw [e1, e2]
    exact ⟨raise (tB i) ((le_max_left _ _).trans (le_max_left _ _)) (norm_nonneg i), raise (tB2 i j) ((le_max_right _ _).trans (le_max_left _ _)) (by positivity)⟩
  · have hW1 : 1 + ω.1 * dl ≤ 1 := by nlinarith [hs ω hω]
    obtain ⟨y0, y1, y2⟩ := passed_sizes hs1 (hsmin ω hω) hl hW
    obtain ⟨-, -, s0, s1⟩ := passed_bounds (hs ω hω) (hb2 ω hω) hl hW (hθ ω hω) hθ1
    have sS : sigmaAt ω.1 (b ω) dl dt ≤ S := by rw [hS]; exact s1.trans (div_le_div_of_nonneg_right ke hθ'.le)
    obtain ⟨kb, k1, k2⟩ := k ω hω
    obtain ⟨tG, tG2⟩ := time_sizes hb hW hW1 kb k1 k2 y0 y1 y2
    rw [← hG1] at tG
    rw [← hG2] at tG2
    obtain ⟨m1, m2⟩ := stretch_sizes hW hW1 (hθ ω hω) hθ1 s0 sS B10 G10 tB tB2 tG tG2 i j
    rw [← hN1] at m1
    rw [← hN2] at m2
    exact ⟨raise m1 ((le_max_left _ _).trans (le_max_right _ _)) (norm_nonneg i), raise m2 ((le_max_right _ _).trans (le_max_right _ _)) (by positivity)⟩

end Bounds

end Surpyval.OffsetWindow
