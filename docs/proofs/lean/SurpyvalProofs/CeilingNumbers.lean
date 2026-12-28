import SurpyvalProofs.CeilingRows

/-!
# The small end, and the inequalities behind the ceiling's numbers

What SurPyval's ceiling (`surpyval/univariate/parametric/fitters/_curve_ceiling.py`) uses besides `CeilingRows.lean` and
`CeilingEnds.lean`.

* `ceiling_small_shapes`: Theorem 11 (a) of `docs/proofs/counting_peaks.rst`, a ceiling for all shapes up to `v`, where a window can have a hazard next
  to 0 and a range one without limit.
* `etaRest_le`, `z_etaOf_anti`: the size of `η (1 - v - η)`.
* `chiOf_ge`: `χ` at small `v`.
* `hazSize_ge`, `hazSize_le`: the size of a stretch near the shape 0.
* `exact_chance_ratio`: a failure at a known age in a window with an end, where the rate cancels.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The small end -/

/-- `χ`, and 0 for no hazard. -/
noncomputable def chiFrom (z : ℝ) : ℝ := if 0 < z then chiOf z else 0

/-- `mostChi`, and `1 / (1 - f) ^ 2` for a hazard without a limit (as `χ` is at most 1). -/
noncomputable def mostChiTo (f : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1 / (1 - f) ^ 2
  | (z : ℝ) => mostChi f z

/-- `leastBend` where `most` can be without a limit and `least` can be 0. -/
noncomputable def smallBend (rows : List Row) (f : ℝ) (most : Row → WithTop ℝ) (least : Row → ℝ) : ℝ :=
  sumRows rows fun row => row.n * (((row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r) +
    onEnd (fun _ => chiFrom ((1 + f) * least row)) row.r) / (1 + f) ^ 2 - onEnd (fun _ => mostChiTo f (most row)) row.goneBy)

lemma mostChi_mono {f z z' : ℝ} (hz : 0 < z) (hzz : z ≤ z') : mostChi f z ≤ mostChi f z' := by
  have h2 : z ^ 2 / 12 ≤ z' ^ 2 / 12 := by gcongr
  unfold mostChi
  split_ifs with hf
  · have hf0 : 0 < 1 - f := by linarith
    exact min_le_min (div_le_div_of_nonneg_right (chiOf_mono (mul_pos hf0 hz) (mul_le_mul_of_nonneg_left hzz hf0.le)) (sq_nonneg _)) h2
  · exact h2

lemma chiOf_le_one (z : ℝ) : chiOf z ≤ 1 := by unfold chiOf; linarith [sq_nonneg (z / 2 / sinh (z / 2))]

lemma mostChi_le_top {f z : ℝ} (hf : f < 1) : mostChi f z ≤ 1 / (1 - f) ^ 2 := by
  unfold mostChi
  rw [ite_eq_left hf]
  exact (min_le_left _ _).trans (div_le_div_of_nonneg_right (chiOf_le_one _) (sq_nonneg _))

/-- **Theorem 11 (a), as SurPyval uses it.** At each shape of `I`, say all from 0 to `v`, some rate `k` is taken: the same `k` for all, or a number times the shape. `W` is
at least the log-likelihood there, `U` and `D` bound the slope `S` in the rate and minus that slope. Either `S` is nowhere above 0 and `G` is at least `D`; or the log-likelihood
bends by at least `μ` within `f` of the rate `k`, `max U D` is at most `f μ`, and `G` is at least `max U D ^ 2 / (2 μ)`. `most` bounds the hazards of a row's range from above, and is
`⊤` where they have no limit on `I` (then `f < 1` is asked for); `least` bounds those of its window from below, and is 0 where they come as close to 0 as one likes. Then no Weibull
with a shape in `I` is above `W + G`. -/
theorem ceiling_small_shapes {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {I : Set ℝ} (hI : ∀ b ∈ I, 0 < b) {k : ℝ → ℝ} (hk : ∀ b ∈ I, 0 < k b)
    {W G U D : ℝ} (hW : ∀ b ∈ I, (sumRows rows fun row => row.valueAt b (k b)) ≤ W)
    (hS : ∀ b ∈ I, (sumRows rows fun row => row.inRate b (k b)) ∈ Icc (-D) U)
    (hG : (U ≤ 0 ∧ D ≤ G) ∨ ∃ (f μ : ℝ) (most : Row → WithTop ℝ) (least : Row → ℝ), 0 < μ ∧ max U D ≤ f * μ ∧ max U D ^ 2 / (2 * μ) ≤ G ∧
      μ ≤ smallBend rows f most least ∧ (∀ row ∈ rows, row.goneBy ≠ ⊤ → most row = ⊤ → f < 1) ∧
      (∀ b ∈ I, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → ((k b * hazSize row.aliveAt q b : ℝ) : WithTop ℝ) ≤ most row) ∧
      ∀ b ∈ I, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → least row ≤ k b * hazSize row.l r b) :
    ∀ b ∈ I, ∀ alpha, 0 < alpha → logLik rows alpha b ≤ W + G := by
  intro b hb
  have hb0 := hI b hb
  have hkb := hk b hb
  -- one shape at a time, with the hazards that the rows have there
  refine ceiling_from_rates h (I := {b}) (k := k) (fun c hc => hc ▸ hb0) (fun c hc => hc ▸ hkb) (W := W) (G := G) (fun c hc => hc ▸ hW b hb)
    ⟨U, D, fun c hc => hc ▸ hS b hb, ?_⟩ b rfl
  rcases hG with hG | ⟨f, μ, most, least, hμ, hsf, hval, hbend, hf1, hmost, hleast⟩
  · exact Or.inl hG
  · have hf0 : 0 ≤ f := by
      by_contra hcon
      have h1 := hS b hb
      have h2 : 0 ≤ max U D := by
        by_contra h3
        have := lt_of_le_of_lt (le_max_left U D) (not_le.mp h3)
        have := lt_of_le_of_lt (le_max_right U D) (not_le.mp h3)
        linarith [h1.1, h1.2]
      nlinarith [mul_neg_of_neg_of_pos (not_le.mp hcon) hμ]
    refine Or.inr ⟨f, μ, fun row => k b * onEnd (fun q => hazSize row.aliveAt q b) row.goneBy,
      fun row => k b * onEnd (fun r => hazSize row.l r b) row.r, hμ, hsf, hval, hbend.trans ?_, ?_, ?_⟩
    · refine sumRows_le fun row hr => ?_
      obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
      refine mul_le_mul_of_nonneg_left ?_ hn.le
      have a1 : onEnd (fun _ => chiFrom ((1 + f) * least row)) row.r ≤
          onEnd (fun _ => chiOf ((1 + f) * (k b * onEnd (fun r => hazSize row.l r b) row.r))) row.r := by
        have hle := hleast b hb row hr
        generalize row.r = r at *
        induction r with
        | top => exact le_rfl
        | coe r =>
          show chiFrom ((1 + f) * least row) ≤ chiOf ((1 + f) * (k b * hazSize row.l r b))
          have hz := mul_pos hkb (hazSize_pos hl (WithTop.coe_lt_coe.mp hlr) hb0)
          unfold chiFrom
          split_ifs with h0
          · exact chiOf_mono h0 (mul_le_mul_of_nonneg_left (hle r rfl) (by linarith))
          · exact chiOf_nonneg (mul_pos (by linarith) hz)
      have a2 : onEnd (fun _ => mostChi f (k b * onEnd (fun q => hazSize row.aliveAt q b) row.goneBy)) row.goneBy ≤
          onEnd (fun _ => mostChiTo f (most row)) row.goneBy := by
        have hle := hmost b hb row hr
        have hf := hf1 row hr
        generalize row.goneBy = q at *
        induction q with
        | top => exact le_rfl
        | coe q =>
          show mostChi f (k b * hazSize row.aliveAt q b) ≤ mostChiTo f (most row)
          have hz := mul_pos hkb (hazSize_pos (hl.trans hls) (WithTop.coe_lt_coe.mp hstop) hb0)
          have hle := hle q rfl
          have hf := hf (WithTop.coe_ne_top)
          generalize most row = m at *
          induction m with
          | top => exact mostChi_le_top (hf rfl)
          | coe m => exact mostChi_mono hz (WithTop.coe_le_coe.mp hle)
      have a3 := div_le_div_of_nonneg_right (add_le_add_right a1 (row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r))
        (sq_nonneg (1 + f))
      linarith
    · intro c hc row hr q hq
      show _ ≤ k b * onEnd (fun q => hazSize row.aliveAt q b) row.goneBy
      rw [show c = b from hc, hq]; exact le_rfl
    · intro c hc row hr r hrr
      have hl := (Row.parts (h row hr)).2.1
      have hlr := (Row.parts (h row hr)).2.2.2.2.1
      rw [hrr] at hlr
      show 0 < k b * onEnd (fun r => hazSize row.l r b) row.r ∧ k b * onEnd (fun r => hazSize row.l r b) row.r ≤ _
      rw [show c = b from hc, hrr]
      exact ⟨mul_pos hkb (hazSize_pos hl (WithTop.coe_lt_coe.mp hlr) hb0), le_rfl⟩

/-! ## The functions of a hazard -/

/-- The size of `η (1 - z - η)` is at most `z η`. -/
lemma etaRest_le {z : ℝ} (hz : 0 < z) : |etaOf z * (1 - z - etaOf z)| ≤ z * etaOf z := by
  have h1 := etaOf_pos hz
  have h2 := etaOf_lt_one hz
  have h3 := restOf_neg hz
  rw [abs_mul, abs_of_pos h1, abs_of_neg h3]
  nlinarith

/-- And `z η` falls from 2 on. -/
lemma z_etaOf_anti {v w : ℝ} (hv : 2 ≤ v) (h : v ≤ w) : w * etaOf w ≤ v * etaOf v := by
  have d : ∀ x : ℝ, 0 < x → HasDerivAt (fun x => x * etaOf x) (etaOf x * (2 - x - etaOf x)) x := fun x hx => by
    refine ((hasDerivAt_id x).mul (hasDeriv_etaOf hx)).congr_deriv ?_
    simp only [id]; field_simp; ring
  have : AntitoneOn (fun x => x * etaOf x) (Ici 2) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici 2)
      (fun x hx => (d x (by linarith [mem_Ici.mp hx])).continuousAt.continuousWithinAt)
      (fun x hx => (d x (by linarith [mem_Ici.mp (interior_subset hx)])).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    have hx : 2 ≤ x := interior_subset hx
    have h0 : 0 < x := by linarith
    rw [(d x h0).deriv]
    exact mul_nonpos_of_nonneg_of_nonpos (etaOf_pos h0).le (by linarith [etaOf_pos h0])
  exact this (mem_Ici.mpr hv) (mem_Ici.mpr (hv.trans h)) h

/-- Five terms of the series of `sinh`. -/
lemma sinh_ge {u : ℝ} (hu : 0 ≤ u) : u + u ^ 3 / 6 + u ^ 5 / 120 ≤ sinh u := by
  have k1 := nonneg_of_deriv (F := fun x => sinh x - x) (F' := fun x => cosh x - 1) (by simp)
    (fun x => (hasDerivAt_sinh x).sub (hasDerivAt_id x)) fun x _ => by linarith [one_le_cosh x]
  have k2 := nonneg_of_deriv (F := fun x => cosh x - 1 - x ^ 2 / 2) (F' := fun x => sinh x - x) (by simp) (fun x => by
      have h2 := (((hasDerivAt_id x).pow 2).div_const 2)
      exact (((hasDerivAt_cosh x).sub_const 1).sub h2).congr_deriv (by simp only [id]; ring)) fun x hx => k1 x hx.le
  have k3 := nonneg_of_deriv (F := fun x => sinh x - x - x ^ 3 / 6) (F' := fun x => cosh x - 1 - x ^ 2 / 2) (by simp) (fun x => by
      have h2 := (((hasDerivAt_id x).pow 3).div_const 6)
      exact (((hasDerivAt_sinh x).sub (hasDerivAt_id x)).sub h2).congr_deriv (by simp only [id]; ring)) fun x hx => k2 x hx.le
  have k4 := nonneg_of_deriv (F := fun x => cosh x - 1 - x ^ 2 / 2 - x ^ 4 / 24) (F' := fun x => sinh x - x - x ^ 3 / 6) (by simp) (fun x => by
      have h2 := (((hasDerivAt_id x).pow 2).div_const 2)
      have h3 := (((hasDerivAt_id x).pow 4).div_const 24)
      exact ((((hasDerivAt_cosh x).sub_const 1).sub h2).sub h3).congr_deriv (by simp only [id]; ring)) fun x hx => k3 x hx.le
  have k5 := nonneg_of_deriv (F := fun x => sinh x - x - x ^ 3 / 6 - x ^ 5 / 120) (F' := fun x => cosh x - 1 - x ^ 2 / 2 - x ^ 4 / 24)
    (by simp) (fun x => by
      have h2 := (((hasDerivAt_id x).pow 3).div_const 6)
      have h3 := (((hasDerivAt_id x).pow 5).div_const 120)
      exact ((((hasDerivAt_sinh x).sub (hasDerivAt_id x)).sub h2).sub h3).congr_deriv (by simp only [id]; ring)) (fun x hx => k4 x hx.le) u hu
  linarith

/-- `χ(z)` is at least `z ^ 2 / 12 - z ^ 4 / 240`. -/
lemma chiOf_ge {z : ℝ} (hz : 0 < z) : z ^ 2 / 12 - z ^ 4 / 240 ≤ chiOf z := by
  have hu : 0 < z / 2 := by linarith
  have hs := sinh_half_pos hz
  have h1 := sinh_ge hu.le
  set u := z / 2 with hudef
  have ez : z = 2 * u := by rw [hudef]; ring
  have h2 : (u + u ^ 3 / 6 + u ^ 5 / 120) ^ 2 ≤ sinh u ^ 2 := pow_le_pow_left₀ (by positivity) h1 2
  have h3 : 0 < 1 - u ^ 2 / 3 + u ^ 4 / 15 := by nlinarith [sq_nonneg (u ^ 2 - 5 / 2)]
  have h4 : u ^ 2 ≤ (u + u ^ 3 / 6 + u ^ 5 / 120) ^ 2 * (1 - u ^ 2 / 3 + u ^ 4 / 15) := by
    have e : (u + u ^ 3 / 6 + u ^ 5 / 120) ^ 2 * (1 - u ^ 2 / 3 + u ^ 4 / 15) - u ^ 2 =
        u ^ 8 * (11 / 1080 + 91 / 43200 * u ^ 2 + 7 / 43200 * u ^ 4 + u ^ 6 / 216000) := by ring
    have : 0 ≤ u ^ 8 * (11 / 1080 + 91 / 43200 * u ^ 2 + 7 / 43200 * u ^ 4 + u ^ 6 / 216000) := by positivity
    linarith
  have h5 : (u / sinh u) ^ 2 ≤ 1 - u ^ 2 / 3 + u ^ 4 / 15 := by
    rw [div_pow, div_le_iff₀ (by positivity)]
    linarith [mul_le_mul_of_nonneg_right h2 h3.le]
  have e : chiOf z = 1 - (u / sinh u) ^ 2 := rfl
  rw [e, ez]; linarith

/-! ## A stretch near the shape 0 -/

section Stretch

variable {p q b : ℝ}

/-- A stretch is at least its length times `exp (b y)` in its middle. -/
lemma hazSize_ge (hp : 0 < p) (hpq : p < q) (hb : 0 < b) :
    (log q - log p) * exp (b * ((log p + log q) / 2)) ≤ hazSize p q b := by
  have hle := (log_lt_log hp hpq).le
  set y0 := (log p + log q) / 2 with hy
  have h1 : ∫ y in (log p)..(log q), exp (b * y0) * (1 + b * (y - y0)) = (log q - log p) * exp (b * y0) := by
    have d : ∀ y ∈ uIcc (log p) (log q),
        HasDerivAt (fun y => exp (b * y0) * (y + b * (y - y0) ^ 2 / 2)) (exp (b * y0) * (1 + b * (y - y0))) y := fun y _ => by
      have k := ((((hasDerivAt_id y).sub_const y0).pow 2).const_mul b).div_const 2
      exact (((hasDerivAt_id y).add k).const_mul (exp (b * y0))).congr_deriv (by simp only [id]; ring)
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _), hy]; ring
  rw [← h1, ← hazSize_is hp hpq hb]
  refine intervalIntegral.integral_mono_on hle (Continuous.intervalIntegrable (by fun_prop) _ _)
    (Continuous.intervalIntegrable (by fun_prop) _ _) fun y _ => ?_
  have k := add_one_le_exp (b * (y - y0))
  have e : exp (b * y) = exp (b * y0) * exp (b * (y - y0)) := by rw [← exp_add]; ring_nf
  rw [e]; exact mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le

/-- And at most its length times `exp (b m)`, where `m` is its mean at `b`, or at any greater `v`. -/
lemma hazSize_le {v : ℝ} (hp : 0 < p) (hpq : p < q) (hb : 0 < b) (hbv : b ≤ v) :
    hazSize p q b ≤ (log q - log p) * exp (b * ageMean p q v) := by
  have hlt := log_lt_log hp hpq
  set m := ageMean p q b with hm
  have h1 : hazSize p q b = ∫ y in (log p)..(log q), ((1 + b * m) * exp (b * y) - b * (y * exp (b * y))) := by
    rw [intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
      hazSize_is hp hpq hb, ageMean_is hp hpq hb]
    ring
  have h2 : hazSize p q b ≤ ∫ _ in (log p)..(log q), exp (b * m) := by
    rw [h1]
    refine intervalIntegral.integral_mono_on hlt.le (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _) fun y _ => ?_
    have k := add_one_le_exp (b * (m - y))
    have e : exp (b * m) = exp (b * y) * exp (b * (m - y)) := by rw [← exp_add]; ring_nf
    have := mul_le_mul_of_nonneg_left k (exp_pos (b * y)).le
    rw [e]; linarith
  rw [intervalIntegral.integral_const, smul_eq_mul] at h2
  refine h2.trans (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (by linarith))
  exact mul_le_mul_of_nonneg_left (ageMean_mono hp.le hpq hb hbv) hb.le

/-- From the start of time it is `q ^ b / b`. -/
lemma hazSize_start (hb : 0 < b) : hazSize 0 q b = q ^ b / b := by
  unfold hazSize; rw [zero_rpow hb.ne', sub_zero]

end Stretch

/-- For a failure at a known age, in a window with an end and the size `F`, the rate `k` cancels but for a share near 1. -/
lemma exact_chance_ratio {k F y b : ℝ} (hk : 0 < k) (hF : 0 < F) :
    log k + b * y - log (1 - exp (-(k * F))) = b * y - log F - log ((1 - exp (-(k * F))) / (k * F)) := by
  have hz := mul_pos hk hF
  have : 0 < 1 - exp (-(k * F)) := by
    have : exp (-(k * F)) < 1 := by rw [exp_lt_one_iff]; linarith
    linarith
  rw [log_div this.ne' hz.ne', log_mul hk.ne' hF.ne']; ring

end Surpyval

#print axioms Surpyval.ceiling_small_shapes
#print axioms Surpyval.etaRest_le
#print axioms Surpyval.z_etaOf_anti
#print axioms Surpyval.chiOf_ge
#print axioms Surpyval.hazSize_ge
#print axioms Surpyval.hazSize_le
#print axioms Surpyval.exact_chance_ratio
