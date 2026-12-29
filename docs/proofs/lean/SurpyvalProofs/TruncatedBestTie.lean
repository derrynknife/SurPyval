import SurpyvalProofs.TruncatedBestCompare

/-!
# Late entry for the Logistic, the LogLogistic and the GumbelLEV: a tie, Theorem 7d

`docs/proofs/truncated.rst`, Theorem 7d. (a) `D` is not 0 if all ages and weights are fractions, by the theorem of Lindemann and Weierstrass, which is in Mathlib. (b) If `D = 0` the
second order decides next to the best constant hazard: with the page's `C > 0` there is a highest point, and with `C < 0` Theorem 7c holds with another least `ω`.
-/

open Real Set Filter Topology

set_option linter.unusedSectionVars false

namespace Surpyval.TruncatedBestTie

open TruncatedDefinitions TruncatedRates TruncatedLosses TruncatedLateRatio TruncatedBestNear TruncatedBestLate TruncatedBestHazards TruncatedBestCompare

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## (a) -/

/-- All ages and weights are fractions. -/
def Fractions (D : ι → LineRow) : Prop := ∀ i, ∃ l p n : ℚ, (D i).l = ((l : ℝ) : EReal) ∧ (D i).starts = ((p : ℝ) : EReal) ∧ (D i).n = (n : ℝ)

/-- Powers of `e` with different fractions as exponents have no relation with fractions as coefficients. -/
lemma powers_free : LinearIndependent ℚ fun q : ℚ => Complex.exp (q : ℂ) := by
  have h := Complex.linearIndependent_exp (fun q : ℚ => (q : ℂ)) (fun q => isAlgebraic_algebraMap q) Rat.cast_injective
  exact h.restrict_scalars' ℚ

/-- **Theorem 7d (a)** of truncated.rst. If all ages, on the scale on which the law has a place and a spread, and all weights are fractions, `D ≠ 0`. -/
theorem tie_never (h : Late D) (hk : SomeKnown D) (hq : Fractions D) : tilt D (rate D) ≠ 0 := by
  classical
  intro h0
  choose l p n hl hp hn using hq
  let f : ι → ℚ := fun i => if ∃ y, (D i).seen = .at y then n i else 0
  have hf : ∀ i, failed (D i) = (f i : ℝ) := fun i => by
    by_cases c : ∃ y, (D i).seen = .at y
    · obtain ⟨y, e⟩ := c
      rw [failed_at e, hn, show f i = n i from ite_eq_left ⟨y, e⟩]
    · rw [failed, ite_eq_right c, show f i = 0 from ite_eq_right c, Rat.cast_zero]
  let H : ℚ := (∑ i, f i) / ∑ i, n i * (p i - l i)
  have hH : rate D = (H : ℝ) := by
    have e1 : fails D = ((∑ i, f i : ℚ) : ℝ) := by rw [fails, Rat.cast_sum]; exact Finset.sum_congr rfl fun i _ => hf i
    have e2 : time D = ((∑ i, n i * (p i - l i) : ℚ) : ℝ) := by
      rw [time, Rat.cast_sum]; refine Finset.sum_congr rfl fun i _ => ?_
      rw [watched, hl, hp, hn, EReal.toReal_coe, EReal.toReal_coe]; push_cast; ring
    rw [rate, e1, e2, ← Rat.cast_div]
  -- the terms of `D`, gathered by their exponents
  let c : ℚ →₀ ℚ := ∑ i, (Finsupp.single (-(H * l i)) (n i) - Finsupp.single (-(H * p i)) (n i + f i))
  have key : Finsupp.linearCombination ℚ (fun q : ℚ => Complex.exp (q : ℂ)) c = ((tilt D (rate D) : ℝ) : ℂ) := by
    simp only [c, map_sum, map_sub, Finsupp.linearCombination_single]
    rw [tilt, Complex.ofReal_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [tiltRow, hl, hp, hn, hf, hH, EReal.toReal_coe, EReal.toReal_coe]
    simp only [Rat.smul_def]; push_cast; ring
  rw [h0, Complex.ofReal_zero] at key
  have c0 : c = 0 := linearIndependent_iff.mp powers_free c key
  have total := congrArg (Finsupp.linearCombination ℚ fun _ : ℚ => (1 : ℚ)) c0
  simp only [c, map_sum, map_sub, Finsupp.linearCombination_single, map_zero, smul_eq_mul, mul_one] at total
  have e : ∑ i, f i = 0 := by
    have : ∑ i, (n i - (n i + f i)) = -∑ i, f i := by rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [this] at total; linarith
  have pos := fails_pos h hk
  have : fails D = ((∑ i, f i : ℚ) : ℝ) := by rw [fails, Rat.cast_sum]; exact Finset.sum_congr rfl fun i _ => hf i
  rw [this, e, Rat.cast_zero] at pos
  exact lt_irrefl _ pos

/-! ## (b) The second order -/

/-- The hazard next to 1 to the second order: with `v = k exp (-b) exp (-a y)` its log is `-v + g₁ v`, and what is missing of the constant hazard over a stretch is `v - g₂ v` at its start less that at its
end; `g₁` and `g₂` are `c₁ v²` and `c₂ v²`, but for less than `v²`. -/
structure Second (L : Law) (k c1 c2 : ℝ) where
  g1 : ℝ → ℝ
  g2 : ℝ → ℝ
  dens : ∀ a b p : ℝ, log (haz L (a * p + b)) = -(k * exp (-b) * exp (-(a * p))) + g1 (k * exp (-b) * exp (-(a * p)))
  past : ∀ a b l p : ℝ, a * (p - l) - rise L a b l p = (k * exp (-b) * exp (-(a * l)) - g2 (k * exp (-b) * exp (-(a * l)))) - (k * exp (-b) * exp (-(a * p)) - g2 (k * exp (-b) * exp (-(a * p))))
  lim1 : Tendsto (fun v => g1 v / v ^ 2) (𝓝[>] 0) (𝓝 c1)
  lim2 : Tendsto (fun v => g2 v / v ^ 2) (𝓝[>] 0) (𝓝 c2)

lemma log_second : Tendsto (fun v : ℝ => (v - log (1 + v)) / v ^ 2) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have d : ∀ v ∈ Ioo (0 : ℝ) 1, HasDerivAt (fun v : ℝ => v - log (1 + v)) (v / (1 + v)) v := fun v hv => by
    have : 1 + v ≠ 0 := by have := hv.1; linarith
    refine ((hasDerivAt_id v).sub (((hasDerivAt_id v).const_add 1).log (by simpa using this))).congr_deriv ?_
    simp only [id]; field_simp; ring
  refine HasDerivAt.lhopital_zero_right_on_Ioo (f' := fun v => v / (1 + v)) (g' := fun v => 2 * v) one_pos d (fun v hv => by simpa using hasDerivAt_pow 2 v) (fun v hv => by have := hv.1; positivity) ?_ ?_ ?_
  · have : ContinuousAt (fun v : ℝ => v - log (1 + v)) 0 := by
      have : (1 : ℝ) + 0 ≠ 0 := by norm_num
      fun_prop (disch := assumption)
    simpa using this.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  · have : Tendsto (fun v : ℝ => v ^ 2) (𝓝 0) (𝓝 (0 ^ 2)) := (continuous_pow 2).tendsto 0
    simpa using this.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  · have c : ContinuousAt (fun v : ℝ => 1 / (2 * (1 + v))) 0 := by
      have : 2 * ((1 : ℝ) + 0) ≠ 0 := by norm_num
      fun_prop (disch := assumption)
    refine ((c.tendsto.mono_left nhdsWithin_le_nhds).congr' (ev_pos.mono fun v hv => ?_)).trans_eq (by norm_num)
    field_simp

noncomputable def logisticSecond : Second logistic 1 (1 / 2) (1 / 2) where
  g1 v := v - log (1 + v)
  g2 v := v - log (1 + v)
  dens a b p := by rw [haz_logistic, split_exp, one_div, log_inv]; ring_nf
  past a b l p := by
    have S : ∀ z, log (1 - logistic.F z) = -z - log (1 + exp (-z)) := fun z => by
      have : 1 - logistic.F z = exp (-z) / (1 + exp (-z)) := by simp only [logistic]; have : 0 < 1 + exp (-z) := by positivity
                                                                field_simp; ring
      rw [this, log_div (exp_pos _).ne' (by positivity), log_exp]
    rw [rise, S, S, split_exp, split_exp, one_mul]; ring
  lim1 := log_second
  lim2 := log_second

lemma sinh_second : Tendsto (fun v : ℝ => log (sinh v / v) / v ^ 2) (𝓝[>] 0) (𝓝 (1 / 6)) := by
  have s1 : Tendsto (fun s : ℝ => sinh s / s ^ 1) (𝓝[≠] 0) (𝓝 1) := by
    have := power_step (G := sinh) (g := cosh) (m := 0) (k := 1) hasDerivAt_sinh sinh_zero (by simpa using (continuous_cosh.tendsto 0).mono_left nhdsWithin_le_nhds)
    simpa using this
  have s2 := power_step (G := fun s => cosh s - 1) (g := sinh) (m := 1) (fun s => (hasDerivAt_cosh s).sub_const 1) (by simp) s1
  have s3 := power_step (G := fun s => sinh s - s) (g := fun s => cosh s - 1) (m := 2) (fun s => (hasDerivAt_sinh s).sub (hasDerivAt_id s)) (by simp) s2
  have s4 : Tendsto (fun s : ℝ => (sinh s - s) / s ^ 3) (𝓝[>] 0) (𝓝 (1 / 6)) := (s3.mono_left (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))).trans_eq (by norm_num)
  have sm : Tendsto (fun s : ℝ => s ^ 2) (𝓝[>] 0) (𝓝 0) := by simpa using small_id.pow 2
  have := log_step (x := fun s => sinh s / s) (x0 := 1) (e := fun s => s ^ 2) one_pos (ev_pos.mono fun s hs => pow_pos hs 2) sm (s4.congr' (ev_pos.mono fun s hs => by field_simp))
  simpa using this

noncomputable def largestSecond : Second largest (1 / 2) (-(1 / 6)) (1 / 6) where
  g1 v := -log (sinh v / v)
  g2 v := log (sinh v / v)
  dens a b p := by
    have u := exp_pos (-(a * p + b))
    have s : 0 < sinh (exp (-(a * p + b)) / 2) := sinh_pos_iff.mpr (by positivity)
    have ev : 1 / 2 * exp (-b) * exp (-(a * p)) = exp (-(a * p + b)) / 2 := by rw [split_exp]; ring
    rw [largest_haz, exp_sub_one, ev, log_div u.ne' (by positivity), log_mul (by positivity) (exp_pos _).ne', log_mul two_ne_zero s.ne', log_exp (exp (-(a * p + b)) / 2), log_div s.ne' (by positivity),
      log_div u.ne' two_ne_zero]; ring
  past a b l p := by
    have S : ∀ z, log (1 - largest.F z) = log (sinh (exp (-z) / 2) / (exp (-z) / 2)) - z - exp (-z) / 2 := fun z => by
      have s : 0 < sinh (exp (-z) / 2) := sinh_pos_iff.mpr (by positivity)
      have : 1 - largest.F z = 2 * sinh (exp (-z) / 2) * exp (-(exp (-z) / 2)) := by
        simp only [largest]
        have e1 : exp (-exp (-z)) = exp (-(exp (-z) / 2)) * exp (-(exp (-z) / 2)) := by rw [← exp_add]; congr 1; ring
        have e3 : exp (exp (-z) / 2) * exp (-(exp (-z) / 2)) = 1 := by rw [← exp_add]; simp
        rw [e1, sinh_eq]; linear_combination -e3
      rw [this, log_mul (by positivity) (exp_pos _).ne', log_mul two_ne_zero s.ne', log_exp, log_div s.ne' (by positivity), log_div (exp_pos _).ne' two_ne_zero, log_exp]; ring
    have ev : ∀ y, 1 / 2 * exp (-b) * exp (-(a * y)) = exp (-(a * y + b)) / 2 := fun y => by rw [split_exp]; ring
    rw [rise, S, S, ev, ev]; ring
  lim1 := by simpa [neg_div] using sinh_second.neg
  lim2 := sinh_second

/-- The slope of `D(a)` at `H`: the bracket of the page's `C`. -/
noncomputable def tiltSlope (D : ι → LineRow) (a : ℝ) : ℝ :=
  ∑ i, ((D i).n * ((D i).starts.toReal * exp (-(a * (D i).starts.toReal)) - (D i).l.toReal * exp (-(a * (D i).l.toReal))) + failed (D i) * ((D i).starts.toReal * exp (-(a * (D i).starts.toReal))))

/-- `R`, and the sum of `n exp (-2 a y)` over the failures. -/
noncomputable def twice (D : ι → LineRow) (a : ℝ) : ℝ := ∑ i, (D i).n * (exp (-(a * (D i).l.toReal)) ^ 2 - exp (-(a * (D i).starts.toReal)) ^ 2)
noncomputable def failTwice (D : ι → LineRow) (a : ℝ) : ℝ := ∑ i, failed (D i) * exp (-(a * (D i).starts.toReal)) ^ 2

/-- **The `C` of the page**: `H² / d` times the square of the slope of `D(a)`, and `S = 2 c₁ (failures) - 2 c₂ R`. -/
noncomputable def second (F : Family) (D : ι → LineRow) : ℝ :=
  rate D ^ 2 / fails D * tiltSlope D (rate D) ^ 2 + match F with
    | .largest => -(1 / 3) * (failTwice D (rate D) + twice D (rate D))
    | _ => failTwice D (rate D) - twice D (rate D)

lemma hasDeriv_tilt (a : ℝ) : HasDerivAt (tilt D) (tiltSlope D a) a := by
  have : tilt D = fun a => ∑ i, tiltRow a (D i) := rfl
  rw [this]
  refine HasDerivAt.fun_sum fun i _ => ?_
  have e : ∀ x : ℝ, HasDerivAt (fun a => exp (-(a * x))) (-(x * exp (-(a * x)))) a := fun x => by
    refine (((hasDerivAt_id a).mul_const x).neg.exp).congr_deriv ?_
    simp only [Pi.neg_apply, id]; ring
  exact ((((e _).sub (e _)).const_mul _).sub ((e _).const_mul _)).congr_deriv (by ring)

section
variable {L : Law} {k c1 c2 : ℝ} (hS : Second L k c1 c2) (k0 : 0 < k)
include hS k0

/-- **The log-likelihood with nothing left out.** -/
lemma lik_second (h : Late D) {a : ℝ} (ha : 0 < a) (b : ℝ) : L.lik D a b = constant D a + k * exp (-b) * tilt D a +
    ∑ i, (failed (D i) * hS.g1 (k * exp (-b) * exp (-(a * (D i).starts.toReal))) -
      (D i).n * (hS.g2 (k * exp (-b) * exp (-(a * (D i).l.toReal))) - hS.g2 (k * exp (-b) * exp (-(a * (D i).starts.toReal))))) := by
  set w := k * exp (-b) with hw
  have row : ∀ i, L.add a b (D i) = failed (D i) * log a - a * watched (D i) + w * tiltRow a (D i) + (failed (D i) * hS.g1 (w * exp (-(a * (D i).starts.toReal))) -
      (D i).n * (hS.g2 (w * exp (-(a * (D i).l.toReal))) - hS.g2 (w * exp (-(a * (D i).starts.toReal))))) := fun i => by
    obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
    rw [late_add hl hr hs ha, tiltRow, watched, late_starts hs, hl, EReal.toReal_coe, EReal.toReal_coe, hS.dens]
    have k1 := hS.past a b l p
    rw [← hw] at k1 ⊢
    linear_combination (D i).n * k1
  rw [Law.lik, Finset.sum_congr rfl fun i _ => row i, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ← Finset.mul_sum]
  simp only [constant, tilt, fails, time]

/-- The last sum over `ω²`, as `a → H` and `ω → 0`. -/
lemma second_tends {α : Type*} {u : Filter α} {a w : α → ℝ} {H : ℝ} (hu : Tendsto a u (𝓝 H)) (hw : Tendsto w u (𝓝[>] 0)) :
    Tendsto (fun x => (∑ i, (failed (D i) * hS.g1 (w x * exp (-(a x * (D i).starts.toReal))) -
      (D i).n * (hS.g2 (w x * exp (-(a x * (D i).l.toReal))) - hS.g2 (w x * exp (-(a x * (D i).starts.toReal)))))) / w x ^ 2) u (𝓝 (c1 * failTwice D H - c2 * twice D H)) := by
  have ex : ∀ y : ℝ, Tendsto (fun x => exp (-(a x * y))) u (𝓝 (exp (-(H * y)))) := fun y => (continuous_exp.tendsto _).comp ((hu.mul_const y).neg)
  have wp : ∀ᶠ x in u, 0 < w x := hw.eventually self_mem_nhdsWithin
  have w0 : Tendsto w u (𝓝 0) := hw.mono_right nhdsWithin_le_nhds
  have g : ∀ (f : ℝ → ℝ) (c y : ℝ), Tendsto (fun v => f v / v ^ 2) (𝓝[>] 0) (𝓝 c) → Tendsto (fun x => f (w x * exp (-(a x * y))) / w x ^ 2) u (𝓝 (c * exp (-(H * y)) ^ 2)) := fun f c y hf => by
    have m : Tendsto (fun x => w x * exp (-(a x * y))) u (𝓝[>] 0) := tendsto_nhdsWithin_iff.mpr ⟨by simpa using w0.mul (ex y), wp.mono fun x hx => mul_pos hx (exp_pos _)⟩
    refine ((hf.comp m).mul ((ex y).pow 2)).congr' (wp.mono fun x hx => ?_)
    have := exp_pos (-(a x * y))
    simp only [Function.comp]; field_simp
  have row := fun i => ((g _ _ (D i).starts.toReal hS.lim1).const_mul (failed (D i))).sub (((g _ _ (D i).l.toReal hS.lim2).sub (g _ _ (D i).starts.toReal hS.lim2)).const_mul (D i).n)
  refine ((tendsto_finsetSum Finset.univ fun i _ => row i).congr fun x => ?_).trans_eq ?_
  · rw [Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
  · congr 1; rw [failTwice, twice, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring

/-- **`C > 0`**: a member above the best constant hazard. -/
lemma second_above (h : Late D) (hk : SomeKnown D) (hD : tilt D (rate D) = 0)
    (hC : 0 < rate D ^ 2 / fails D * tiltSlope D (rate D) ^ 2 + (2 * c1 * failTwice D (rate D) - 2 * c2 * twice D (rate D))) : ∃ a b, 0 < a ∧ bestConstant D < L.lik D a b := by
  have h1 := fails_pos h hk; have h3 := rate_pos h hk
  set H := rate D with hH
  set d := fails D
  set q := H * tiltSlope D H / d with hq
  -- the path `a = H (1 + q ω)`
  have ta : Tendsto (fun w : ℝ => H * (1 + q * w)) (𝓝[>] 0) (𝓝 H) := by
    have : Tendsto (fun w : ℝ => H * (1 + q * w)) (𝓝 0) (𝓝 (H * (1 + q * 0))) := (by fun_prop : Continuous fun w : ℝ => H * (1 + q * w)).tendsto 0
    rw [mul_zero, add_zero, mul_one] at this; exact this.mono_left nhdsWithin_le_nhds
  have t2 := second_tends (D := D) hS k0 ta tendsto_id
  -- `D(a) / ω`
  have t1 : Tendsto (fun w : ℝ => tilt D (H * (1 + q * w)) / w) (𝓝[>] 0) (𝓝 (tiltSlope D H * (H * q))) := by
    have d1 : HasDerivAt (fun w : ℝ => H * (1 + q * w)) (H * q) 0 := by simpa using (((hasDerivAt_id (0 : ℝ)).const_mul q).const_add 1).const_mul H
    have d2 : HasDerivAt (fun w : ℝ => tilt D (H * (1 + q * w))) (tiltSlope D H * (H * q)) 0 := by
      have := hasDeriv_tilt (D := D) (H * (1 + q * 0))
      have := this.comp (0 : ℝ) d1
      rwa [mul_zero, add_zero, mul_one] at this
    refine ((hasDerivAt_iff_tendsto_slope.mp d2).mono_left (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))).congr fun w => ?_
    simp only [slope_def_field, mul_zero, add_zero, mul_one, hD, sub_zero]
  -- the constant hazards
  have t0 : Tendsto (fun w : ℝ => (constant D (H * (1 + q * w)) - bestConstant D) / w ^ 2) (𝓝[>] 0) (𝓝 (-(d * q ^ 2 / 2))) := by
    have e2 : Tendsto (fun s : ℝ => (s - log (1 + s)) / s ^ 2) (𝓝[≠] 0) (𝓝 (1 / 2)) := by
      have dd : ∀ᶠ s in 𝓝 (0 : ℝ), HasDerivAt (fun v : ℝ => v - log (1 + v)) (s / (1 + s)) s := by
        filter_upwards [lt_mem_nhds (show (-1 : ℝ) < 0 by norm_num)] with s hs
        have : 1 + s ≠ 0 := by linarith
        refine ((hasDerivAt_id s).sub (((hasDerivAt_id s).const_add 1).log (by simpa using this))).congr_deriv ?_
        simp only [id]; field_simp; ring
      refine HasDerivAt.lhopital_zero_nhdsNE (f' := fun s => s / (1 + s)) (g' := fun s => 2 * s) (dd.filter_mono nhdsWithin_le_nhds) (.of_forall fun s => by simpa using hasDerivAt_pow 2 s)
        (by filter_upwards [self_mem_nhdsWithin] with s hs using mul_ne_zero two_ne_zero hs) ?_ ?_ ?_
      · have : ContinuousAt (fun v : ℝ => v - log (1 + v)) 0 := by
          have : (1 : ℝ) + 0 ≠ 0 := by norm_num
          fun_prop (disch := assumption)
        simpa using this.tendsto.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
      · have : Tendsto (fun v : ℝ => v ^ 2) (𝓝 0) (𝓝 (0 ^ 2)) := (continuous_pow 2).tendsto 0
        simpa using this.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
      · have c : ContinuousAt (fun v : ℝ => 1 / (2 * (1 + v))) 0 := by
          have : 2 * ((1 : ℝ) + 0) ≠ 0 := by norm_num
          fun_prop (disch := assumption)
        refine ((c.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_).trans_eq (by norm_num)
        filter_upwards [self_mem_nhdsWithin] with s (hs : s ≠ 0)
        field_simp
    rcases eq_or_ne q 0 with q0 | q0
    · rw [q0]
      refine (tendsto_const_nhds (x := (0 : ℝ))).congr (fun w => ?_) |>.trans_eq (by simp)
      rw [zero_mul, add_zero, mul_one, bestConstant_eq h hk, sub_self, zero_div]
    · have e3 := ((e2.comp (small_times q0)).const_mul (-(d * q ^ 2)))
      have pos : ∀ᶠ w in 𝓝[>] (0 : ℝ), 0 < H * (1 + q * w) := ta.eventually (lt_mem_nhds h3)
      refine (e3.congr' ?_).trans_eq (by congr 1; ring)
      filter_upwards [ev_pos, pos] with w hw hp
      have k1 := constant_gap h hk hp
      have e4 : H * (1 + q * w) / rate D = 1 + w * q := by rw [← hH]; field_simp
      rw [e4] at k1
      simp only [Function.comp]
      have : constant D (H * (1 + q * w)) - bestConstant D = -(d * (w * q - log (1 + w * q))) := by linear_combination -k1
      rw [this]; field_simp
  have total := (t0.add t1).add t2
  have val : -(d * q ^ 2 / 2) + tiltSlope D H * (H * q) + (c1 * failTwice D H - c2 * twice D H) = (H ^ 2 / d * tiltSlope D H ^ 2 + (2 * c1 * failTwice D H - 2 * c2 * twice D H)) / 2 := by
    rw [hq]; field_simp; ring
  rw [val] at total
  have pos : ∀ᶠ w in 𝓝[>] (0 : ℝ), 0 < H * (1 + q * w) := ta.eventually (lt_mem_nhds h3)
  obtain ⟨w, e1, hw, hp⟩ := ((total.eventually (lt_mem_nhds (half_pos hC))).and (ev_pos.and pos)).exists
  refine ⟨H * (1 + q * w), -log (w / k), hp, ?_⟩
  have ew : k * exp (-(-log (w / k))) = w := by rw [neg_neg, exp_log (div_pos hw k0)]; field_simp
  rw [lik_second hS k0 h hp, ew]
  have e2 : 0 < (constant D (H * (1 + q * w)) - bestConstant D + w * tilt D (H * (1 + q * w)) + ∑ i, (failed (D i) * hS.g1 (w * exp (-(H * (1 + q * w) * (D i).starts.toReal))) -
      (D i).n * (hS.g2 (w * exp (-(H * (1 + q * w) * (D i).l.toReal))) - hS.g2 (w * exp (-(H * (1 + q * w) * (D i).starts.toReal)))))) / w ^ 2 := by
    refine lt_of_lt_of_eq e1 ?_
    simp only [id]; field_simp
  have := (div_pos_iff_of_pos_right (pow_pos hw 2)).mp e2
  linarith
/-- **`C < 0`**: next to the best constant hazard every member is below it. -/
lemma second_near (h : Late D) (hk : SomeKnown D) (hD : tilt D (rate D) = 0)
    (hC : rate D ^ 2 / fails D * tiltSlope D (rate D) ^ 2 + (2 * c1 * failTwice D (rate D) - 2 * c2 * twice D (rate D)) < 0) :
    ∃ e, 0 < e ∧ e ≤ 1 / 4 ∧ ∀ a b, 0 < a → |a / rate D - 1| ≤ e → k * exp (-b) ≤ e → L.lik D a b < bestConstant D := by
  have h1 := fails_pos h hk; have h3 := rate_pos h hk
  set H := rate D with hH
  set d := fails D with hd
  set s := -(c1 * failTwice D H - c2 * twice D H) with hs
  -- the gap of the constant hazards, over the square of the distance
  let rho : ℝ → ℝ := fun x => dslope (fun x => dslope (fun x => x - log (1 + x)) 0 x) 0 x
  have base : Tendsto rho (𝓝 0) (𝓝 (1 / 2)) ∧ ∀ x, x - log (1 + x) = rho x * x ^ 2 := by
    have dd : ∀ x : ℝ, -1 < x → HasDerivAt (fun v : ℝ => v - log (1 + v)) (x / (1 + x)) x := fun x hx => by
      have : 1 + x ≠ 0 := by linarith
      refine ((hasDerivAt_id x).sub (((hasDerivAt_id x).const_add 1).log (by simpa using this))).congr_deriv ?_
      simp only [id]; field_simp; ring
    have d0 := dd 0 (by norm_num)
    rw [zero_div] at d0
    have z0 : dslope (fun x : ℝ => x - log (1 + x)) 0 0 = 0 := by rw [dslope_same, d0.deriv]
    -- the first quotient has the slope 1/2 at 0
    have lim : Tendsto (fun x : ℝ => (x - log (1 + x)) / x ^ 2) (𝓝[≠] 0) (𝓝 (1 / 2)) := by
      refine HasDerivAt.lhopital_zero_nhdsNE (f' := fun s => s / (1 + s)) (g' := fun s => 2 * s) ?_ (.of_forall fun s => by simpa using hasDerivAt_pow 2 s)
        (by filter_upwards [self_mem_nhdsWithin] with s hs using mul_ne_zero two_ne_zero hs) ?_ ?_ ?_
      · exact ((lt_mem_nhds (show (-1 : ℝ) < 0 by norm_num)) |> Filter.Eventually.mono <| fun s hs => dd s hs).filter_mono nhdsWithin_le_nhds
      · have := d0.continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ)); simpa using this
      · have : Tendsto (fun v : ℝ => v ^ 2) (𝓝 0) (𝓝 (0 ^ 2)) := (continuous_pow 2).tendsto 0
        simpa using this.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
      · have c : ContinuousAt (fun v : ℝ => 1 / (2 * (1 + v))) 0 := by
          have : 2 * ((1 : ℝ) + 0) ≠ 0 := by norm_num
          fun_prop (disch := assumption)
        refine ((c.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_).trans_eq (by norm_num)
        filter_upwards [self_mem_nhdsWithin] with s (hs : s ≠ 0)
        field_simp
    have d1 : HasDerivAt (fun x => dslope (fun x : ℝ => x - log (1 + x)) 0 x) (1 / 2) 0 := by
      rw [hasDerivAt_iff_tendsto_slope]
      refine lim.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with x (hx : x ≠ 0)
      rw [slope_def_field, z0, sub_zero, sub_zero, dslope_of_ne _ hx, slope_def_field]
      simp only [add_zero, log_one, sub_zero]; field_simp
    refine ⟨?_, fun x => ?_⟩
    · have c := (continuousAt_dslope_same.mpr d1.differentiableAt).tendsto
      rw [dslope_same, d1.deriv] at c; exact c
    · have e1 := sub_smul_dslope (fun x : ℝ => x - log (1 + x)) 0 x
      have e2 := sub_smul_dslope (fun x => dslope (fun x : ℝ => x - log (1 + x)) 0 x) 0 x
      simp only [z0, sub_zero, smul_eq_mul, add_zero, log_one] at e1 e2
      simp only [rho]; rw [← e1, ← e2]; ring
  obtain ⟨r1, r2⟩ := base
  let sig : ℝ → ℝ := fun a => dslope (tilt D) H a
  have s1 : Tendsto sig (𝓝 H) (𝓝 (tiltSlope D H)) := by
    have dt := hasDeriv_tilt (D := D) H
    have c := (continuousAt_dslope_same.mpr dt.differentiableAt).tendsto
    rwa [dslope_same, dt.deriv] at c
  have s2 : ∀ a, tilt D a = (a - H) * sig a := fun a => by
    have := sub_smul_dslope (tilt D) H a
    rw [smul_eq_mul, hD, sub_zero] at this; exact this.symm
  let tau : ℝ × ℝ → ℝ := fun q => (∑ i, (failed (D i) * hS.g1 (q.2 * exp (-(q.1 * (D i).starts.toReal))) -
      (D i).n * (hS.g2 (q.2 * exp (-(q.1 * (D i).l.toReal))) - hS.g2 (q.2 * exp (-(q.1 * (D i).starts.toReal)))))) / q.2 ^ 2
  have t1 : Tendsto tau (𝓝 H ×ˢ 𝓝[>] 0) (𝓝 (-s)) := by
    have := second_tends (D := D) hS k0 (u := 𝓝 H ×ˢ 𝓝[>] (0 : ℝ)) (a := Prod.fst) (w := Prod.snd) tendsto_fst tendsto_snd
    rwa [show c1 * failTwice D H - c2 * twice D H = -s by rw [hs]; ring] at this
  have near : Tendsto (fun q : ℝ × ℝ => q.1 / H - 1) (𝓝 H ×ˢ 𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun a : ℝ => a / H - 1) (𝓝 H) (𝓝 (H / H - 1)) := (by fun_prop : Continuous fun a : ℝ => a / H - 1).tendsto H
    rw [div_self h3.ne', sub_self] at this; exact this.comp tendsto_fst
  have big : (H * tiltSlope D H) ^ 2 < 2 * d * s := by
    have : H ^ 2 / d * tiltSlope D H ^ 2 = (H * tiltSlope D H) ^ 2 / d := by ring
    rw [this] at hC
    have h5 : (H * tiltSlope D H) ^ 2 / d < 2 * s := by rw [hs]; linarith
    rw [div_lt_iff₀ h1] at h5; linarith
  have s0 : 0 < s := by nlinarith [sq_nonneg (H * tiltSlope D H)]
  -- the form is below 0 at the limit, and so next to it
  have l1 := (r1.comp near).const_mul d
  have l2 := ((s1.comp (tendsto_fst (f := 𝓝 H) (g := 𝓝[>] (0 : ℝ)))).const_mul H)
  have l3 := ((l1.const_mul 4).mul t1.neg).sub (l2.pow 2)
  have ev := (l3.eventually (lt_mem_nhds (show 0 < 4 * (d * (1 / 2)) * - -s - (H * tiltSlope D H) ^ 2 by linarith))).and (l1.eventually (lt_mem_nhds (show 0 < d * (1 / 2) by positivity)))
  obtain ⟨pa, ha, pb, hb, both⟩ := Filter.eventually_prod_iff.mp ev
  obtain ⟨r, r0, hr⟩ := Metric.eventually_nhds_iff.mp ha
  obtain ⟨w1, w0, hw⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp hb
  refine ⟨min (min (r / (2 * H)) (w1 / 2)) (1 / 4), lt_min (lt_min (by positivity) (half_pos w0)) (by norm_num), min_le_right _ _, fun a b a0 q1 q2 => ?_⟩
  set w := k * exp (-b) with hw'
  have wp : 0 < w := mul_pos k0 (exp_pos _)
  have p1 : pa a := hr (by
    have : |a / H - 1| ≤ r / (2 * H) := q1.trans ((min_le_left _ _).trans (min_le_left _ _))
    have e : a - H = H * (a / H - 1) := by field_simp
    rw [Real.dist_eq, e, abs_mul, abs_of_pos h3]
    calc H * |a / H - 1| ≤ H * (r / (2 * H)) := mul_le_mul_of_nonneg_left this h3.le
      _ = r / 2 := by field_simp
      _ < r := by linarith)
  have p2 : pb w := hw ⟨wp, by have : w ≤ w1 / 2 := q2.trans ((min_le_left _ _).trans (min_le_right _ _)); have : 0 < w1 := w0; linarith⟩
  obtain ⟨g1, g2⟩ := both p1 p2
  have gap := constant_gap h hk a0
  have rr := r2 (a / H - 1)
  rw [show 1 + (a / H - 1) = a / H by ring] at rr
  have tt : (∑ i, (failed (D i) * hS.g1 (w * exp (-(a * (D i).starts.toReal))) -
      (D i).n * (hS.g2 (w * exp (-(a * (D i).l.toReal))) - hS.g2 (w * exp (-(a * (D i).starts.toReal)))))) = tau (a, w) * w ^ 2 := by simp only [tau]; field_simp
  rw [lik_second hS k0 h a0, ← hw', tt, s2 a]
  simp only [Function.comp] at g1 g2
  set P := d * rho (a / H - 1)
  set x := a / H - 1 with hx
  have ex : a - H = H * x := by rw [hx]; field_simp
  rw [ex]
  have e1 : bestConstant D - constant D a = P * x ^ 2 := by rw [gap, ← hd, ← hH, rr]; ring
  -- `4 P (P x² - Q x w + R w²) = (2 P x - Q w)² + (4 P R - Q²) w²`
  have key : 0 < 4 * P * (P * x ^ 2 - H * sig a * x * w + -tau (a, w) * w ^ 2) := by
    have : 4 * P * (P * x ^ 2 - H * sig a * x * w + -tau (a, w) * w ^ 2) = (2 * P * x - H * sig a * w) ^ 2 + (4 * P * -tau (a, w) - (H * sig a) ^ 2) * w ^ 2 := by ring
    rw [this]; have := mul_pos g1 (pow_pos wp 2); positivity
  have := (mul_pos_iff_of_pos_left (by positivity : 0 < 4 * P)).mp key
  nlinarith
end

/-- **Theorem 7d (b), `C > 0`**: there is a highest point. -/
theorem tie_above {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (ht : ¬∃ t : ℝ, Explains D t) (hD : tilt D (rate D) = 0) (hC : 0 < second F D) : F.law.HasBest D := by
  refine (late_reaches_iff F h hk).mpr ⟨ht, ?_⟩
  rcases hF with rfl | rfl
  · obtain ⟨a, b, ha, k⟩ := second_above logisticSecond one_pos h hk hD (by simp only [second] at hC; linarith)
    exact ⟨a, b, ha, k.le⟩
  · obtain ⟨a, b, ha, k⟩ := second_above largestSecond (by norm_num) h hk hD (by simp only [second] at hC; linarith)
    exact ⟨a, b, ha, k.le⟩

/-- What is below `B` next to the best constant hazard is below it wherever `ω` is small enough. -/
lemma small_all {L : Law} {k e : ℝ} (hR : Rises L k) (h : Late D) (hk : SomeKnown D) (h0 : ∀ i, 0 ≤ (D i).l) (e0 : 0 < e) (e1 : e ≤ 1 / 4)
    (near : ∀ a b, 0 < a → |a / rate D - 1| ≤ e → k * exp (-b) ≤ e → L.lik D a b < bestConstant D) :
    ∃ low, 0 < low ∧ ∀ a b, 0 < a → k * exp (-b) < low → L.lik D a b < bestConstant D := by
  have h1 := fails_pos h hk; have h3 := rate_pos h hk
  have t3 := (tilt_bounds h h0 h3).2.2.1
  have N0 : 0 < units D := h1.trans_le t3
  refine ⟨min (min e 1) (2 * fails D * e ^ 2 / (9 * units D)), lt_min (lt_min e0 one_pos) (by positivity), fun a b a0 hb => ?_⟩
  have b1 := hb.trans_le ((min_le_left _ _).trans (min_le_left _ _))
  have b2 := hb.trans_le ((min_le_left _ _).trans (min_le_right _ _))
  have b3 := hb.trans_le (min_le_right _ _)
  by_cases hc : |a / rate D - 1| ≤ e
  · exact near a b a0 hc b1.le
  · push Not at hc
    have w0 : 0 < k * exp (-b) := mul_pos hR.k_pos (exp_pos _)
    have key := beside_constant hR h h0 a0 b
    set w := k * exp (-b)
    set d := fails D
    set N := units D
    have t2 := (tilt_bounds h h0 a0).2.1
    have q1 := gap_far (div_pos a0 h3) e0 e1 hc
    have q2 := constant_gap h hk a0
    have q3 := mul_le_mul_of_nonneg_left q1 h1.le
    have q4 := mul_le_mul_of_nonneg_left t2 w0.le
    have w3 : w * d ≤ w * N := mul_le_mul_of_nonneg_left t3 w0.le
    have q5 : w ^ 2 * d / 2 ≤ w * N / 2 := by
      have : w * d ≤ 1 * N := w3.trans (mul_le_mul_of_nonneg_right b2.le N0.le)
      have := mul_le_mul_of_nonneg_left this w0.le
      nlinarith
    rw [lt_div_iff₀ (by positivity)] at b3
    change _ = d * _ at q2
    linarith

/-- **Theorem 7d (b), `C < 0`**: Theorem 7c holds with some other least `ω`, the ages counted from the first entry. -/
theorem tie_below {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (h0 : ∀ i, 0 ≤ (D i).l) (ht : ¬∃ t : ℝ, Explains D t) (hD : tilt D (rate D) = 0) (hC : second F D < 0)
    {kap del : ℝ} (hS : Spread D kap del) : ∃ low, 0 < low ∧
    IsCompact (Room F D low kap del) ∧ (∀ a b, 0 < a → (a, b) ∉ Room F D low kap del → F.law.lik D a b < bestConstant D) ∧
    (F.law.HasBest D ↔ ∃ q ∈ Room F D low kap del, (∀ q' ∈ Room F D low kap del, F.law.lik D q'.1 q'.2 ≤ F.law.lik D q.1 q.2) ∧ bestConstant D ≤ F.law.lik D q.1 q.2) ∧
      ∀ a b, F.law.IsBest D a b → (a, b) ∈ Room F D low kap del := by
  obtain ⟨low, l0, hlow⟩ : ∃ low, 0 < low ∧ ∀ a b, 0 < a → share F * exp (-b) < low → F.law.lik D a b < bestConstant D := by
    rcases hF with rfl | rfl
    · obtain ⟨e, e0, e1, near⟩ := second_near logisticSecond one_pos h hk hD (by simp only [second] at hC; linarith)
      exact small_all logistic_rises h hk h0 e0 e1 near
    · obtain ⟨e, e0, e1, near⟩ := second_near largestSecond (by norm_num) h hk hD (by simp only [second] at hC; linarith)
      exact small_all largest_rises h hk h0 e0 e1 near
  exact ⟨low, l0, room_compact F h hk (TruncatedBestCompare.share_rises hF).k_pos l0 kap del, fun a b ha hq => outside_room hF h hk ht hlow hS ha hq, compare_of hF h hk ht l0 hlow hS⟩

end Surpyval.TruncatedBestTie

#print axioms Surpyval.TruncatedBestTie.tie_never
#print axioms Surpyval.TruncatedBestTie.tie_above
#print axioms Surpyval.TruncatedBestTie.tie_below
