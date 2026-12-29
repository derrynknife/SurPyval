import Mathlib

/-!
# The turn of one part about an age

`docs/proofs/mixture_highest_peak.rst`, "The likelihood". `y` is the log of an age. A Weibull part with the shape `b` and the log scale `a` has `z = b (y - a)`, `x = e^z`, the
density `b e^(z - x)` and the chance `e^(-x)` to be running. One part moves; what the others give a row, times their weights, is `o i` for the failures and `o' i` for the running units:
any numbers not below 0, so the other parts can be any laws.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakTurn

/-- `z`, the density (of `y`) and the chance to be running. -/
noncomputable def zz (a b y : ℝ) : ℝ := b * (y - a)
noncomputable def dens (a b y : ℝ) : ℝ := b * exp (zz a b y - exp (zz a b y))
noncomputable def surv (a b y : ℝ) : ℝ := exp (-exp (zz a b y))

variable {ι : Type*} [Fintype ι] {y n m o o' : ι → ℝ} {w a b : ℝ}

/-- The log-likelihood as a function of the one part. -/
noncomputable def partLik (y n m o o' : ι → ℝ) (w : ℝ) (p : ℝ × ℝ) : ℝ :=
  ∑ i, n i * log (w * dens p.1 p.2 (y i) + o i) + ∑ i, m i * log (w * surv p.1 p.2 (y i) + o' i)

/-- The shares of the part in a failure and in a running unit. -/
noncomputable def shareF (y o : ι → ℝ) (w a b : ℝ) (i : ι) : ℝ := w * dens a b (y i) / (w * dens a b (y i) + o i)
noncomputable def shareR (y o' : ι → ℝ) (w a b : ℝ) (i : ι) : ℝ := w * surv a b (y i) / (w * surv a b (y i) + o' i)

lemma share_mem {u v : ℝ} (hu : 0 < u) (hv : 0 ≤ v) : 0 < u / (u + v) ∧ u / (u + v) ≤ 1 :=
  ⟨by positivity, by rw [div_le_one (by positivity)]; linarith⟩

lemma dens_pos (hb : 0 < b) (a y : ℝ) : 0 < dens a b y := mul_pos hb (exp_pos _)
lemma surv_pos (a b y : ℝ) : 0 < surv a b y := exp_pos _

/-! ## A row in which one log moves -/

/-- `log (w e^h + o)` has the slope `r h'`, `r` the share, and the share the slope `r (1 - r) h'`. -/
lemma row_slopes {h : ℝ → ℝ} {h1 s v : ℝ} (hw : 0 < w) (hv : 0 ≤ v) (hd : HasDerivAt h h1 s) :
    HasDerivAt (fun s => log (w * exp (h s) + v)) (w * exp (h s) / (w * exp (h s) + v) * h1) s ∧
      HasDerivAt (fun s => w * exp (h s) / (w * exp (h s) + v)) (w * exp (h s) / (w * exp (h s) + v) * (1 - w * exp (h s) / (w * exp (h s) + v)) * h1) s := by
  have p : 0 < w * exp (h s) + v := by positivity
  have e : HasDerivAt (fun s => w * exp (h s)) (w * (exp (h s) * h1)) s := hd.exp.const_mul w
  refine ⟨((e.add_const v).log p.ne').congr_deriv (by ring), (e.div (e.add_const v) p.ne').congr_deriv (by field_simp)⟩

/-- Rows in which one log each moves: the first and the second slope of their sum. -/
lemma sum_slopes {H H1 H2 : ι → ℝ → ℝ} {c v : ι → ℝ} (hw : 0 < w) (hv : ∀ i, 0 ≤ v i) (d1 : ∀ i s, HasDerivAt (H i) (H1 i s) s) (d2 : ∀ i s, HasDerivAt (H1 i) (H2 i s) s) (s : ℝ) :
    let r := fun i s => w * exp (H i s) / (w * exp (H i s) + v i)
    HasDerivAt (fun s => ∑ i, c i * log (w * exp (H i s) + v i)) (∑ i, c i * (r i s * H1 i s)) s ∧
      HasDerivAt (fun s => ∑ i, c i * (r i s * H1 i s)) (∑ i, c i * (r i s * ((1 - r i s) * H1 i s ^ 2 + H2 i s))) s := by
  intro r
  refine ⟨HasDerivAt.fun_sum fun i _ => (row_slopes hw (hv i) (d1 i s)).1.const_mul (c i), HasDerivAt.fun_sum fun i _ => ?_⟩
  exact (((row_slopes hw (hv i) (d1 i s)).2.mul (d2 i s)).const_mul (c i)).congr_deriv (by simp only [r]; ring)

/-- The turn: `T = t e^s`, `Z = z₀ + T`; the log of the density `β + s + Z - e^Z` and that of the chance to be running `-e^Z`, with their first and second slopes. -/
noncomputable def tT (t s : ℝ) : ℝ := t * exp s
noncomputable def tF (β z₀ t s : ℝ) : ℝ := β + s + (z₀ + tT t s - exp (z₀ + tT t s))
noncomputable def tF1 (z₀ t s : ℝ) : ℝ := 1 + tT t s * (1 - exp (z₀ + tT t s))
noncomputable def tF2 (z₀ t s : ℝ) : ℝ := tT t s * (1 - exp (z₀ + tT t s)) - tT t s ^ 2 * exp (z₀ + tT t s)
noncomputable def tS (z₀ t s : ℝ) : ℝ := -exp (z₀ + tT t s)
noncomputable def tS1 (z₀ t s : ℝ) : ℝ := -(tT t s * exp (z₀ + tT t s))
noncomputable def tS2 (z₀ t s : ℝ) : ℝ := -(tT t s + tT t s ^ 2) * exp (z₀ + tT t s)

lemma turn_slopes (β z₀ t s : ℝ) : HasDerivAt (tF β z₀ t) (tF1 z₀ t s) s ∧ HasDerivAt (tF1 z₀ t) (tF2 z₀ t s) s ∧ HasDerivAt (tS z₀ t) (tS1 z₀ t s) s ∧
    HasDerivAt (tS1 z₀ t) (tS2 z₀ t s) s := by
  have dT : HasDerivAt (tT t) (tT t s) s := (hasDerivAt_exp s).const_mul t
  have dZ : HasDerivAt (fun s => z₀ + tT t s) (tT t s) s := dT.const_add z₀
  exact ⟨(((hasDerivAt_id' s).const_add β).add (dZ.sub dZ.exp)).congr_deriv (by unfold tF1; ring),
    ((dT.mul (dZ.exp.const_sub 1)).const_add 1).congr_deriv (by unfold tF2; ring), dZ.exp.neg.congr_deriv (by unfold tS1; ring),
    ((dT.mul dZ.exp).neg).congr_deriv (by unfold tS2; ring)⟩

/-- A smooth function with a local maximum has a slope of 0 there and a second slope that is not above 0. -/
lemma peak_second {G G1 : ℝ → ℝ} {c : ℝ} (hm : IsLocalMax G 0) (h1 : ∀ s, HasDerivAt G (G1 s) s) (h2 : HasDerivAt G1 c 0) : G1 0 = 0 ∧ c ≤ 0 := by
  have z := hm.hasDerivAt_eq_zero (h1 0)
  refine ⟨z, ?_⟩
  by_contra hc
  push Not at hc
  -- the slope is above 0 next to the right of 0
  have t := (hasDerivAt_iff_tendsto_slope.mp h2).eventually (lt_mem_nhds hc)
  have t' := t.filter_mono (nhdsGT_le_nhdsNE 0)
  obtain ⟨e, he, hs⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp t'
  have he : (0 : ℝ) < e := he
  have pos (s : ℝ) (h : s ∈ Ioo 0 e) : 0 < G1 s := by
    have := hs h
    simp only [mem_ofPred_eq, slope_def_field, z, sub_zero] at this
    exact (div_pos_iff_of_pos_right h.1).mp this
  have up : StrictMonoOn G (Icc 0 (e / 2)) := by
    refine strictMonoOn_of_hasDerivWithinAt_pos (convex_Icc _ _) (fun s _ => (h1 s).continuousAt.continuousWithinAt) (fun s _ => (h1 s).hasDerivWithinAt) fun s h => ?_
    rw [interior_Icc] at h; exact pos s ⟨h.1, h.2.trans (by linarith)⟩
  obtain ⟨s, h3, h4⟩ := ((hm.filter_mono (nhdsWithin_le_nhds (s := Ioi 0))).and (Ioo_mem_nhdsGT (half_pos he))).exists
  exact absurd h3 (not_le.mpr (up (left_mem_Icc.mpr (half_pos he).le) (Ioo_subset_Icc_self h4) h4.1))

/-! ## What holds at a peak -/

/-- What the rows have: weights not below 0, and the other parts' numbers not below 0. -/
structure Rows (n m o o' : ι → ℝ) : Prop where
  n0 : ∀ i, 0 ≤ n i
  m0 : ∀ i, 0 ≤ m i
  o0 : ∀ i, 0 ≤ o i
  o0' : ∀ i, 0 ≤ o' i

variable (y n m o o') in
/-- The first and the second slope along the turn about `yp`, row by row, with `t = b (y - yp)`. -/
noncomputable def turn1 (w a b yp : ℝ) : ℝ :=
  ∑ i, n i * (shareF y o w a b i * (1 + b * (y i - yp) * (1 - exp (zz a b (y i))))) + ∑ i, m i * (shareR y o' w a b i * (-(b * (y i - yp) * exp (zz a b (y i)))))

variable (y n m o o') in
noncomputable def turn2 (w a b yp : ℝ) : ℝ :=
  ∑ i, n i * (shareF y o w a b i * ((1 - shareF y o w a b i) * (1 + b * (y i - yp) * (1 - exp (zz a b (y i)))) ^ 2 +
    (b * (y i - yp) * (1 - exp (zz a b (y i))) - (b * (y i - yp)) ^ 2 * exp (zz a b (y i))))) +
  ∑ i, m i * (shareR y o' w a b i * ((1 - shareR y o' w a b i) * (b * (y i - yp) * exp (zz a b (y i))) ^ 2 - (b * (y i - yp) + (b * (y i - yp)) ^ 2) * exp (zz a b (y i))))

/-- "So at a peak, for each part and each `p`": the slopes along `c` and along the turn are 0, and the second slope along the turn is at most 0. `yp` can be any number. -/
theorem peak_slopes (hR : Rows n m o o') (hw : 0 < w) (hb : 0 < b) (hm : IsLocalMax (partLik y n m o o' w) (a, b)) :
    (∑ i, n i * (shareF y o w a b i * (1 - exp (zz a b (y i)))) = ∑ i, m i * (shareR y o' w a b i * exp (zz a b (y i)))) ∧
      ∀ yp, turn1 y n m o o' w a b yp = 0 ∧ turn2 y n m o o' w a b yp ≤ 0 := by
  constructor
  · -- `c` moves: `z` falls by `u`
    have t : Tendsto (fun u : ℝ => ((a + u / b, b) : ℝ × ℝ)) (𝓝 0) (𝓝 (a, b)) := by
      have : Continuous fun u : ℝ => ((a + u / b, b) : ℝ × ℝ) := by fun_prop
      simpa using this.tendsto 0
    have z (u : ℝ) (i : ι) : zz (a + u / b) b (y i) = zz a b (y i) - u := by unfold zz; field_simp; ring
    have dz (i : ι) : HasDerivAt (fun u : ℝ => zz a b (y i) - u) (-1) 0 := by simpa using (hasDerivAt_id' (0 : ℝ)).const_sub (zz a b (y i))
    have key : HasDerivAt (fun u : ℝ => partLik y n m o o' w (a + u / b, b))
        (∑ i, n i * (shareF y o w a b i * (-(1 - exp (zz a b (y i))))) + ∑ i, m i * (shareR y o' w a b i * exp (zz a b (y i)))) 0 := by
      refine HasDerivAt.add (HasDerivAt.fun_sum fun i _ => ?_) (HasDerivAt.fun_sum fun i _ => ?_)
      · refine HasDerivAt.const_mul (n i) ?_
        have h : HasDerivAt (fun u : ℝ => log b + (zz a b (y i) - u - exp (zz a b (y i) - u))) (-(1 - exp (zz a b (y i)))) 0 :=
          (((dz i).sub (dz i).exp).const_add _).congr_deriv (by simp only [sub_zero]; ring)
        have r := (row_slopes hw (hR.o0 i) h).1
        have e (u : ℝ) : exp (log b + (zz a b (y i) - u - exp (zz a b (y i) - u))) = dens (a + u / b) b (y i) := by rw [exp_add, exp_log hb, dens, z]
        simp only [e] at r
        simpa only [shareF, zero_div, add_zero] using r
      · refine HasDerivAt.const_mul (m i) ?_
        have h : HasDerivAt (fun u : ℝ => -exp (zz a b (y i) - u)) (exp (zz a b (y i))) 0 := (dz i).exp.neg.congr_deriv (by simp)
        have r := (row_slopes hw (hR.o0' i) h).1
        have e (u : ℝ) : exp (-exp (zz a b (y i) - u)) = surv (a + u / b) b (y i) := by rw [surv, z]
        simp only [e] at r
        simpa only [shareR, zero_div, add_zero] using r
    have hm' : IsLocalMax (fun u : ℝ => partLik y n m o o' w (a + u / b, b)) 0 := by
      have e : a + 0 / b = a := by simp
      filter_upwards [t.eventually hm] with u hu
      rw [e]; exact hu
    have := hm'.hasDerivAt_eq_zero key
    simp only [mul_neg, Finset.sum_neg_distrib] at this
    linarith
  · intro yp
    -- the turn
    set B := fun s : ℝ => b * exp s with hB
    set A := fun s : ℝ => yp - zz a b yp / (b * exp s) with hA
    have t : Tendsto (fun s : ℝ => ((A s, B s) : ℝ × ℝ)) (𝓝 0) (𝓝 (a, b)) := by
      have cB : Continuous B := by fun_prop
      have cA : Continuous A := continuous_const.sub (continuous_const.div cB fun s => (mul_pos hb (exp_pos s)).ne')
      have := (cA.prodMk cB).tendsto 0
      have e : ((A 0, B 0) : ℝ × ℝ) = (a, b) := by
        simp only [hA, hB, exp_zero, mul_one, zz]; ext
        · simp only; field_simp; ring
        · rfl
      rwa [e] at this
    set t' := fun i => b * (y i - yp) with ht'
    have z (s : ℝ) (i : ι) : zz (A s) (B s) (y i) = zz a b yp + tT (t' i) s := by
      simp only [zz, hA, hB, tT, ht']; have := exp_pos s; field_simp; ring
    have eF (i : ι) (s : ℝ) : dens (A s) (B s) (y i) = exp (tF (log b) (zz a b yp) (t' i) s) := by
      rw [dens, z, tF, exp_add (log b + s), exp_add (log b) s, exp_log hb]
    have eS (i : ι) (s : ℝ) : surv (A s) (B s) (y i) = exp (tS (zz a b yp) (t' i) s) := by rw [surv, z, tS]
    have f := sum_slopes (H := fun i => tF (log b) (zz a b yp) (t' i)) (H1 := fun i => tF1 (zz a b yp) (t' i)) (H2 := fun i => tF2 (zz a b yp) (t' i)) (c := n) hw hR.o0
      (fun i s => (turn_slopes _ _ _ s).1) (fun i s => (turn_slopes (log b) _ _ s).2.1)
    have g := sum_slopes (H := fun i => tS (zz a b yp) (t' i)) (H1 := fun i => tS1 (zz a b yp) (t' i)) (H2 := fun i => tS2 (zz a b yp) (t' i)) (c := m) hw hR.o0'
      (fun i s => (turn_slopes (log b) _ _ s).2.2.1) (fun i s => (turn_slopes (log b) _ _ s).2.2.2)
    have hm' : IsLocalMax (fun s => ∑ i, n i * log (w * exp (tF (log b) (zz a b yp) (t' i) s) + o i) + ∑ i, m i * log (w * exp (tS (zz a b yp) (t' i) s) + o' i)) 0 := by
      have e : ((A 0, B 0) : ℝ × ℝ) = (a, b) := by
        simp only [hA, hB, exp_zero, mul_one, zz]; ext
        · simp only; field_simp; ring
        · rfl
      have same (s : ℝ) : ∑ i, n i * log (w * exp (tF (log b) (zz a b yp) (t' i) s) + o i) + ∑ i, m i * log (w * exp (tS (zz a b yp) (t' i) s) + o' i) =
          partLik y n m o o' w (A s, B s) := by simp only [partLik, eF, eS]
      filter_upwards [t.eventually hm] with s hs
      rw [same, same, e]; exact hs
    obtain ⟨p1, p2⟩ := peak_second hm' (fun s => (f s).1.add (g s).1) ((f 0).2.add (g 0).2)
    -- at `s = 0` they are the page's
    have T0 (i : ι) : tT (t' i) 0 = b * (y i - yp) := by simp only [tT, ht', exp_zero, mul_one]
    have Z0 (i : ι) : zz a b yp + b * (y i - yp) = zz a b (y i) := by unfold zz; ring
    have F0 (i : ι) : exp (tF (log b) (zz a b yp) (t' i) 0) = dens a b (y i) := by rw [tF, T0, Z0, add_zero, exp_add (log b), exp_log hb, dens]
    have S0 (i : ι) : exp (tS (zz a b yp) (t' i) 0) = surv a b (y i) := by rw [tS, T0, Z0, surv]
    simp only [F0, S0, tF1, tF2, tS1, tS2, T0, Z0] at p1 p2
    constructor
    · rw [← p1]; rfl
    · refine le_trans (le_of_eq ?_) p2
      unfold turn2 shareF shareR
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring

end Surpyval.MixtureHighestPeakTurn

#print axioms Surpyval.MixtureHighestPeakTurn.peak_slopes
