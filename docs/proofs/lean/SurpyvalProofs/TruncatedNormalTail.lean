import SurpyvalProofs.TruncatedRegressionsNearLaws
import SurpyvalProofs.TruncatedTopProves
import SurpyvalProofs.TruncatedBoxConcave

/-!
# Units still running in the normal law's tail chart

For **Theorem 12** of `docs/proofs/truncated.rst`, chart 2, the normal law in `(h, k)`: a unit still running after `p`, in a window without an upper limit. Beyond `p` the density falls by at least `ρ = h + k p` a unit, so with `t = y - p`,
`E tʲ ≤ j! / ρʲ` (`moments_beyond`), which bounds the variance of the step (`variance_beyond`), and with it the ceiling of a box (`running_ceiling`). `expo` and `logWhole` are those of truncated_regressions.rst.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedNormalTail

open TruncatedRegressions TruncatedTopProves

/-- `∫ tʲ exp ψ` beyond `p`, `t = y - p`. -/
noncomputable def beyond (θ : ℝ × ℝ) (p : ℝ) (j : ℕ) : ℝ := ∫ y in Ioi p, (y - p) ^ j * exp (expo θ y)

variable {θ : ℝ × ℝ} (hk : 0 < θ.2) {p : ℝ}
include hk

lemma dies (j : ℕ) : Tendsto (fun y : ℝ => (y - p) ^ j * exp (expo θ y)) atTop (𝓝 0) ∧ IntegrableOn (fun y => (y - p) ^ j * exp (expo θ y)) (Ioi p) := by
  -- `tʲ ≤ j! exp t`, and with one less in `h` the density still dies out
  have bd : ∀ y, p ≤ y → ‖(y - p) ^ j * exp (expo θ y)‖ ≤ j.factorial * exp (-p) * exp (expo (θ.1 - 1, θ.2) y) := fun y hy => by
    have t0 : 0 ≤ y - p := sub_nonneg.mpr hy
    rw [Real.norm_of_nonneg (by positivity)]
    have := pow_div_factorial_le_exp (y - p) t0 j
    rw [div_le_iff₀ (by positivity)] at this
    calc _ ≤ exp (y - p) * j.factorial * exp (expo θ y) := by gcongr
      _ = _ := by rw [mul_right_comm, ← exp_add, mul_assoc (j.factorial : ℝ), ← exp_add, mul_comm]; congr 2; simp only [expo]; ring
  have c : Continuous fun y : ℝ => (y - p) ^ j * exp (expo θ y) := by have := expo_continuous θ; fun_prop
  constructor
  · have lim : Tendsto (fun y : ℝ => expo (θ.1 - 1, θ.2) y) atTop atBot := by
      have a : Tendsto (fun y : ℝ => y * (θ.2 / 2 * y + (θ.1 - 1))) atTop atTop := tendsto_id.atTop_mul_atTop₀ (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop (by positivity)))
      exact (tendsto_neg_atTop_atBot.comp a).congr fun y => by simp only [Function.comp, expo]; ring
    have := (tendsto_exp_atBot.comp lim).const_mul (j.factorial * exp (-p))
    rw [mul_zero] at this
    exact squeeze_zero_norm' ((eventually_ge_atTop p).mono fun y hy => bd y hy) this
  · have i : IntegrableOn (fun v => exp (expo (θ.1 - 1, θ.2) v)) (ages p ⊤) := there_of_pos (θ := (θ.1 - 1, θ.2)) hk
    rw [ages_right] at i
    exact Integrable.mono' (i.const_mul (j.factorial * exp (-p))) c.aestronglyMeasurable ((ae_restrict_iff' measurableSet_Ioi).mpr (Eventually.of_forall fun y hy => bd y (le_of_lt hy)))

lemma falls_by (j : ℕ) : (θ.1 + θ.2 * p) * beyond θ p (j + 1) ≤ (j + 1) * beyond θ p j := by
  have d : ∀ y, HasDerivAt (fun y : ℝ => (y - p) ^ (j + 1) * exp (expo θ y)) ((j + 1) * ((y - p) ^ j * exp (expo θ y)) - (θ.1 + θ.2 * p) * ((y - p) ^ (j + 1) * exp (expo θ y)) - θ.2 * ((y - p) ^ (j + 2) * exp (expo θ y))) y := fun y => by
    have e : HasDerivAt (expo θ) (-(θ.2 * y + θ.1)) y := by
      unfold expo
      exact ((((hasDerivAt_pow 2 y).const_mul θ.2).div_const 2).add ((hasDerivAt_id y).const_mul θ.1)).neg.congr_deriv (by push_cast; ring)
    refine ((((hasDerivAt_id y).sub_const p).pow (j + 1)).mul e.exp).congr_deriv ?_
    simp only [id, Pi.pow_apply]; push_cast; ring
  have i0 := (dies hk (p := p) j).2
  have i1 := (dies hk (p := p) (j + 1)).2
  have i2 := (dies hk (p := p) (j + 2)).2
  have key := integral_Ioi_of_hasDerivAt_of_tendsto' (a := p) (fun y _ => d y) (((i0.const_mul _).sub (i1.const_mul _)).sub (i2.const_mul _)) (dies hk (j + 1)).1
  have s1 := integral_sub ((i0.const_mul (j + 1 : ℝ)).sub (i1.const_mul (θ.1 + θ.2 * p))) (i2.const_mul θ.2)
  have s2 := integral_sub (i0.const_mul (j + 1 : ℝ)) (i1.const_mul (θ.1 + θ.2 * p))
  simp only [Pi.sub_apply] at s1 s2
  rw [s1, s2, integral_const_mul, integral_const_mul, integral_const_mul] at key
  have nn : 0 ≤ ∫ y in Ioi p, (y - p) ^ (j + 2) * exp (expo θ y) := setIntegral_nonneg measurableSet_Ioi fun y hy => by have : p < y := hy; have := sub_pos.mpr this; positivity
  have := mul_nonneg hk.le nn
  simp only [sub_self, ne_eq, Nat.add_eq_zero_iff, one_ne_zero, and_false, not_false_eq_true, zero_pow, zero_mul] at key
  unfold beyond; linarith

/-- **`E tʲ ≤ j! / ρʲ`** beyond the start `p` of a range without an end. -/
theorem moments_beyond (hρ : 0 < θ.1 + θ.2 * p) (j : ℕ) : beyond θ p j ≤ j.factorial / (θ.1 + θ.2 * p) ^ j * beyond θ p 0 := by
  induction j with
  | zero => simp
  | succ j ih =>
    have := falls_by hk (p := p) j
    rw [mul_comm, ← le_div_iff₀ hρ] at this
    refine this.trans ?_
    rw [div_le_iff₀ hρ]
    calc (j + 1 : ℝ) * beyond θ p j ≤ (j + 1) * (j.factorial / (θ.1 + θ.2 * p) ^ j * beyond θ p 0) := by gcongr
      _ = _ := by rw [Nat.factorial_succ]; push_cast; field_simp; ring

omit hk in
/-- How far the step `d` moves the exponent at `y`, beside `p`. -/
lemma move_beside (d : ℝ × ℝ) (p y : ℝ) : expo d y - expo d p = -((y - p) * (d.1 + p * d.2) + (y - p) ^ 2 * (d.2 / 2)) := by simp only [expo]; ring

/-- The page's bound of the variance: `al` and `be` are the sizes of `dh + p dk` and `dk / 2`. -/
noncomputable def spread (θ d : ℝ × ℝ) (p : ℝ) : ℝ := 2 * (|d.1 + p * d.2| / (θ.1 + θ.2 * p)) ^ 2 + 12 * |d.1 + p * d.2| * |d.2 / 2| / (θ.1 + θ.2 * p) ^ 3 + 24 * (|d.2 / 2| / (θ.1 + θ.2 * p) ^ 2) ^ 2

/-- The variance of the step beyond `p` is at most that. (`twice` is twice the variance.) -/
theorem variance_beyond (hρ : 0 < θ.1 + θ.2 * p) (d : ℝ × ℝ) : twice p ⊤ (densIn p ⊤ θ) (expo d) / 2 ≤ spread θ d p := by
  set ρ := θ.1 + θ.2 * p with hρd
  set al := |d.1 + p * d.2| with hal
  set be := |d.2 / 2| with hbe
  have hW := whole_there (EReal.coe_lt_top p) (there_of_pos (A := p) (B := ⊤) hk)
  have eW : whole p ⊤ θ = beyond θ p 0 := by unfold whole beyond; rw [ages_right]; simp
  set W := whole p ⊤ θ with hWd
  obtain ⟨m1, m2⟩ := expo_moments (A := p) (B := ⊤) hk d
  have i0 : IntegrableOn (densIn p ⊤ θ) (ages p ⊤) := (there_of_pos (A := p) (B := ⊤) hk).div_const _
  have c1 : (fun v => densIn p ⊤ θ v * expo d v) = fun v => W⁻¹ * (exp (expo θ v) * expo d v) := by funext v; simp only [densIn]; ring
  have c2 : (fun v => densIn p ⊤ θ v * expo d v ^ 2) = fun v => W⁻¹ * (exp (expo θ v) * expo d v ^ 2) := by funext v; simp only [densIn]; ring
  have i1 : IntegrableOn (fun v => densIn p ⊤ θ v * expo d v) (ages p ⊤) := by rw [c1]; exact m1.const_mul _
  have i2 : IntegrableOn (fun v => densIn p ⊤ θ v * expo d v ^ 2) (ages p ⊤) := by rw [c2]; exact m2.const_mul _
  rw [(twice_eq i0 i1 i2).2.2]
  have s0 : ∫ v in ages p ⊤, densIn p ⊤ θ v = 1 := by
    show ∫ v in ages p ⊤, exp (expo θ v) / W = 1
    rw [integral_div]; exact div_self hW.ne'
  -- about `p` in the place of the mean
  set c := expo d p with hc
  set I1 := ∫ v in ages p ⊤, densIn p ⊤ θ v * expo d v
  set I2 := ∫ v in ages p ⊤, densIn p ⊤ θ v * expo d v ^ 2
  have about : ∫ v in ages p ⊤, densIn p ⊤ θ v * (expo d v - c) ^ 2 = I2 - 2 * c * I1 + c ^ 2 := by
    have e : (fun v => densIn p ⊤ θ v * (expo d v - c) ^ 2) = fun v => densIn p ⊤ θ v * expo d v ^ 2 + -(2 * c) * (densIn p ⊤ θ v * expo d v) + c ^ 2 * densIn p ⊤ θ v := by funext v; ring
    rw [e, integral_three i2 (i1.const_mul _) (i0.const_mul _), integral_const_mul, integral_const_mul, s0]; ring
  have le : (2 * (1 * I2 - I1 ^ 2)) / 2 ≤ ∫ v in ages p ⊤, densIn p ⊤ θ v * (expo d v - c) ^ 2 := by rw [about]; nlinarith [sq_nonneg (I1 - c)]
  rw [s0]
  refine le.trans ?_
  -- by the moments
  have j := fun k => (dies hk (p := p) k).2
  have up : ∫ v in ages p ⊤, densIn p ⊤ θ v * (expo d v - c) ^ 2 ≤ W⁻¹ * (al ^ 2 * beyond θ p 2 + 2 * al * be * beyond θ p 3 + be ^ 2 * beyond θ p 4) := by
    have i : IntegrableOn (fun v => W⁻¹ * (al ^ 2 * ((v - p) ^ 2 * exp (expo θ v)) + 2 * al * be * ((v - p) ^ 3 * exp (expo θ v)) + be ^ 2 * ((v - p) ^ 4 * exp (expo θ v)))) (Ioi p) :=
      ((((j 2).const_mul _).add ((j 3).const_mul _)).add ((j 4).const_mul _)).const_mul _
    have eq : ∫ v in Ioi p, W⁻¹ * (al ^ 2 * ((v - p) ^ 2 * exp (expo θ v)) + 2 * al * be * ((v - p) ^ 3 * exp (expo θ v)) + be ^ 2 * ((v - p) ^ 4 * exp (expo θ v))) = W⁻¹ * (al ^ 2 * beyond θ p 2 + 2 * al * be * beyond θ p 3 + be ^ 2 * beyond θ p 4) := by
      rw [integral_const_mul, integral_three ((j 2).const_mul _) ((j 3).const_mul _) ((j 4).const_mul _), integral_const_mul, integral_const_mul, integral_const_mul]; rfl
    rw [← eq, ages_right]
    refine integral_mono_of_nonneg (Eventually.of_forall fun v => mul_nonneg (div_nonneg (exp_pos _).le hW.le) (sq_nonneg _)) i ((ae_restrict_iff' measurableSet_Ioi).mpr (Eventually.of_forall fun v hv => ?_))
    have t0 : 0 ≤ v - p := sub_nonneg.mpr (le_of_lt hv)
    simp only [densIn]
    rw [hc, move_beside, neg_sq]
    have a1 : |(v - p) * (d.1 + p * d.2) + (v - p) ^ 2 * (d.2 / 2)| ≤ (v - p) * al + (v - p) ^ 2 * be := by
      refine (abs_add_le _ _).trans (le_of_eq ?_)
      rw [abs_mul, abs_mul, abs_of_nonneg t0, abs_of_nonneg (sq_nonneg (v - p))]
    have a2 : ((v - p) * (d.1 + p * d.2) + (v - p) ^ 2 * (d.2 / 2)) ^ 2 ≤ ((v - p) * al + (v - p) ^ 2 * be) ^ 2 := by rw [← sq_abs]; gcongr
    calc _ ≤ exp (expo θ v) / W * ((v - p) * al + (v - p) ^ 2 * be) ^ 2 := mul_le_mul_of_nonneg_left a2 (div_nonneg (exp_pos _).le hW.le)
      _ = _ := by ring
  refine up.trans ?_
  have m := fun k => moments_beyond hk hρ k
  rw [← eW] at m
  have al0 : 0 ≤ al := abs_nonneg _
  have be0 : 0 ≤ be := abs_nonneg _
  calc W⁻¹ * (al ^ 2 * beyond θ p 2 + 2 * al * be * beyond θ p 3 + be ^ 2 * beyond θ p 4)
      ≤ W⁻¹ * (al ^ 2 * ((2 : ℕ).factorial / ρ ^ 2 * W) + 2 * al * be * ((3 : ℕ).factorial / ρ ^ 3 * W) + be ^ 2 * ((4 : ℕ).factorial / ρ ^ 4 * W)) := by
        have h2 := mul_le_mul_of_nonneg_left (m 2) (sq_nonneg al)
        have h3 := mul_le_mul_of_nonneg_left (m 3) (by positivity : 0 ≤ 2 * al * be)
        have h4 := mul_le_mul_of_nonneg_left (m 4) (sq_nonneg be)
        exact mul_le_mul_of_nonneg_left (by linarith) (inv_nonneg.mpr hW.le)
    _ = spread θ d p := by
        have : W ≠ 0 := hW.ne'
        unfold spread
        rw [← hρd, ← hal, ← hbe]
        norm_num [Nat.factorial]; field_simp; ring

/-- **The ceiling of a box for a unit still running**, the normal law in `(h, k)`: from the member `θ` along the step `d`, with `Q` at least the variance bound all along it. -/
theorem running_ceiling {d : ℝ × ℝ} (hk' : 0 < θ.2 + d.2) {l Q : ℝ} (hρ : ∀ s ∈ Icc (0 : ℝ) 1, 0 < (θ + s • d).1 + (θ + s • d).2 * p) (hQ : ∀ s ∈ Icc (0 : ℝ) 1, spread (θ + s • d) d p ≤ Q) :
    logWhole p ⊤ (θ + d) - logWhole l ⊤ (θ + d) ≤ logWhole p ⊤ θ - logWhole l ⊤ θ + (pair (-meanV p ⊤ θ) (-meanSq p ⊤ θ) d - pair (-meanV l ⊤ θ) (-meanSq l ⊤ θ) d) + Q / 2 := by
  have pos : ∀ s ∈ Icc (0 : ℝ) 1, 0 < (θ + s • d).2 := fun s hs => by
    simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    rcases le_or_gt 0 d.2 with h | h
    · have := mul_nonneg hs.1 h; linarith
    · nlinarith [hs.2]
  have line : ∀ s : ℝ, HasDerivAt (fun s : ℝ => θ + s • d) d s := fun s => by simpa using ((hasDerivAt_id s).smul_const d).const_add θ
  have d1 : ∀ (A : ℝ), ∀ s : ℝ, 0 < (θ + s • d).2 → HasDerivAt (fun s : ℝ => logWhole A ⊤ (θ + s • d)) (pair (-meanV A ⊤ (θ + s • d)) (-meanSq A ⊤ (θ + s • d)) d) s := fun A s hs =>
    HasFDerivAt.comp_hasDerivAt (l := logWhole A ⊤) (f := fun s : ℝ => θ + s • d) s (logWhole_gradient (EReal.coe_lt_top A) hs) (line s)
  have near : ∀ s : ℝ, 0 < (θ + s • d).2 → ∀ᶠ u in 𝓝 s, 0 < (θ + u • d).2 := fun s hs => by
    have c : Continuous fun t : ℝ => (θ + t • d).2 := by fun_prop
    exact c.continuousAt.eventually (lt_mem_nhds hs)
  -- the second derivative
  have d2 : ∀ (A : ℝ), ∀ s : ℝ, 0 < (θ + s • d).2 → HasDerivAt (fun s : ℝ => pair (-meanV A ⊤ (θ + s • d)) (-meanSq A ⊤ (θ + s • d)) d) (twice A ⊤ (densIn A ⊤ (θ + s • d)) (expo d) / 2) s := fun A s hs => by
    obtain ⟨g, g1, g2⟩ := normal_bend (EReal.coe_lt_top A) hs d
    have sh : HasDerivAt (fun u : ℝ => u - s) 1 s := (hasDerivAt_id s).sub_const s
    have tz : Tendsto (fun u : ℝ => u - s) (𝓝 s) (𝓝 0) := by simpa using sh.continuousAt.tendsto
    have mv : ∀ u : ℝ, θ + s • d + (u - s) • d = θ + u • d := fun u => by module
    have eq : (fun u : ℝ => pair (-meanV A ⊤ (θ + u • d)) (-meanSq A ⊤ (θ + u • d)) d) =ᶠ[𝓝 s] fun u => g (u - s) := by
      filter_upwards [tz.eventually g1, near s hs] with u h1 h2
      have a : HasDerivAt (fun u : ℝ => logWhole A ⊤ (θ + s • d + (u - s) • d)) (g (u - s) * 1) u := HasDerivAt.comp (h₂ := fun t : ℝ => logWhole A ⊤ (θ + s • d + t • d)) (h := fun u : ℝ => u - s) u h1 ((hasDerivAt_id u).sub_const s)
      simp only [mv, mul_one] at a
      exact (d1 A u h2).unique a
    have b : HasDerivAt (fun u : ℝ => g (u - s)) (twice A ⊤ (densIn A ⊤ (θ + s • d)) (expo d) / 2 * 1) s := HasDerivAt.comp (h₂ := g) (h := fun u : ℝ => u - s) s (by simpa using g2) sh
    rw [mul_one] at b
    exact b.congr_of_eventuallyEq eq
  have nn : ∀ (A : ℝ), ∀ s : ℝ, 0 < (θ + s • d).2 → 0 ≤ twice A ⊤ (densIn A ⊤ (θ + s • d)) (expo d) / 2 := fun A s hs => by
    have w := whole_there (EReal.coe_lt_top A) (there_of_pos (A := A) (B := ⊤) hs)
    refine div_nonneg (integral_nonneg fun v => ?_) two_pos.le
    exact mul_nonneg (div_nonneg (exp_pos _).le w.le) (integral_nonneg fun v' => mul_nonneg (div_nonneg (exp_pos _).le w.le) (sq_nonneg _))
  have up := TruncatedBox.rest_above (g := fun s => -logWhole p ⊤ (θ + s • d)) (g' := fun s => -(pair (-meanV p ⊤ (θ + s • d)) (-meanSq p ⊤ (θ + s • d)) d)) (k := -Q) (fun s hs => (d1 p s (pos s hs)).neg) (fun s hs => (d2 p s (pos s hs)).neg)
    fun s hs => neg_le_neg ((variance_beyond (pos s hs) (hρ s hs) d).trans (hQ s hs))
  have low := TruncatedBox.rest_above (g := fun s => logWhole l ⊤ (θ + s • d)) (g' := fun s => pair (-meanV l ⊤ (θ + s • d)) (-meanSq l ⊤ (θ + s • d)) d) (k := 0) (fun s hs => d1 l s (pos s hs)) (fun s hs => d2 l s (pos s hs)) fun s hs => nn l s (pos s hs)
  simp only [one_smul, zero_smul, add_zero] at up low
  linarith

end Surpyval.TruncatedNormalTail

#print axioms Surpyval.TruncatedNormalTail.moments_beyond
#print axioms Surpyval.TruncatedNormalTail.variance_beyond
#print axioms Surpyval.TruncatedNormalTail.running_ceiling
