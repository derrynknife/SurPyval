import SurpyvalProofs.CountingPeaksRightEnd
import SurpyvalProofs.LateShareWeibull

/-!
# A Weibull with a limited share, if nearly all have failed

Theorem 9 (b) of `docs/proofs/weibull_direct_late.rst`: with `r / N ≥ 1 - exp (-3)` failed and failures at two different ages there is one peak in all (`one_share_peak`).

First the two curves of highest log-likelihoods over the shape `b`, in the shares `p` of the failures and their distances `w = log (T / x)` from the end (`Dist` of `CountingPeaksCurveEnd.lean`). `cT b` is the cumulative hazard at `T` of the best Weibull for the failures alone, with the slope `slopeT b`; `cP b` that of the plain fit, with
the slope `slopeP b`. Both are `c₀ = -log (1 - r / N)` at the same shape, and there the slopes agree (`meet`). Then the two kinds of peaks: with a share below 1 it is one of the failures alone, with `c > c₀` (`below_one`); with the share 1 it is the plain fit, with `c ≤ c₀`.
-/

open Real Set Filter Topology

namespace Surpyval.LateShareNearlyAll

open CountingPeaksCurveEnd CountingPeaksWatched LateShare LateShareWeibull

/-! ## The two curves -/

section curves

variable {ι : Type*} [Fintype ι] {p w : ι → ℝ} {b b' μ : ℝ}

/-- The plain fit's cumulative hazard at `T`, with `μ` units running for each failure. -/
noncomputable def cP (p w : ι → ℝ) (μ b : ℝ) : ℝ := 1 / (mom p w 0 b + μ)

/-- The slope of its log-likelihood over the shape, times `b / r`. -/
noncomputable def slopeP (p w : ι → ℝ) (μ b : ℝ) : ℝ := 1 - b * ∑ i, p i * w i + cP p w μ b * (b * mom p w 1 b)

/-- The cumulative hazard at which the chance to have failed is `r / N = 1 / (1 + μ)`. -/
noncomputable def c₀ (μ : ℝ) : ℝ := log (1 + 1 / μ)

lemma c₀_pos (hμ : 0 < μ) : 0 < c₀ μ := log_pos (by have := one_div_pos.mpr hμ; linarith)

lemma mm_c₀ (hμ : 0 < μ) : mm (c₀ μ) = 1 / c₀ μ - μ := by
  rw [mm_eq (c₀_pos hμ).ne']
  have : 0 < 1 + 1 / μ := by positivity
  rw [c₀, exp_log this]; field_simp; ring

lemma cP_side (D : Dist p w) (hμ : 0 < μ) (hb : 0 < b) : (c₀ μ < cP p w μ b ↔ c₀ μ < cT p w b) ∧ (cT p w b = c₀ μ → cP p w μ b = c₀ μ) ∧ (cP p w μ b = c₀ μ → cT p w b = c₀ μ) := by
  have c0 := c₀_pos hμ
  have s0 := mom_pos D 0 b
  have e := cT_spec D hb
  refine ⟨?_, fun h => ?_, fun h => ?_⟩
  · rw [show c₀ μ < cT p w b ↔ mm (cT p w b) < mm (c₀ μ) from mm_anti.lt_iff_gt.symm, e, mm_c₀ hμ, cP, lt_div_iff₀ (by linarith), lt_sub_iff_add_lt, lt_div_iff₀ c0, mul_comm]
  · rw [h, mm_c₀ hμ] at e
    rw [cP, ← e, sub_add_cancel, one_div_one_div]
  · refine mm_anti.injective ?_
    rw [e, mm_c₀ hμ, ← h, cP, one_div_one_div]; ring

lemma meet (h : cT p w b = c₀ μ) (h' : cP p w μ b = c₀ μ) : slopeT p w b = slopeP p w μ b := by unfold slopeT slopeP; rw [h, h']

/-- The plain fit's log-likelihood is strictly concave over the shape: so its slope has one zero, above 0 before it and below 0 after it. -/
lemma slopeP_falls (D : Dist p w) (hμ : 0 < μ) (hb : 0 < b) (h : b < b') : slopeP p w μ b' / b' < slopeP p w μ b / b := by
  have d : ∀ x : ℝ, HasDerivAt (fun x => mom p w 1 x * cP p w μ x) ((-mom p w 2 x * (mom p w 0 x + μ) + mom p w 1 x ^ 2) / (mom p w 0 x + μ) ^ 2) x := fun x => by
    have q : mom p w 0 x + μ ≠ 0 := by have := mom_pos D 0 x; linarith
    refine (((hasDeriv_mom (p := p) (w := w) 1 x).mul (((hasDeriv_mom (p := p) (w := w) 0 x).add_const μ).inv q)).congr_of_eventuallyEq (Eventually.of_forall fun y => by simp [cP])).congr_deriv ?_
    simp only [Pi.inv_apply]; field_simp
  have anti : AntitoneOn (fun x => mom p w 1 x * cP p w μ x) (Ioi 0) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioi 0) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).hasDerivWithinAt) fun x hx => ?_
    rw [interior_Ioi] at hx
    have hx : 0 < x := hx
    refine div_nonpos_of_nonpos_of_nonneg ?_ (sq_nonneg _)
    have k := (first_le D hx).1
    have k : mom p w 1 x ^ 2 ≤ mom p w 0 x * mom p w 2 x := by
      have : x ^ 2 * mom p w 1 x ^ 2 ≤ x ^ 2 * (mom p w 0 x * mom p w 2 x) := by linarith [mul_pow x (mom p w 1 x) 2]
      exact le_of_mul_le_mul_left this (by positivity)
    nlinarith [mul_pos (mom_pos D 2 x) hμ]
  have e : ∀ x : ℝ, 0 < x → slopeP p w μ x / x = 1 / x - ∑ i, p i * w i + mom p w 1 x * cP p w μ x := fun x hx => by unfold slopeP; field_simp
  rw [e b hb, e b' (hb.trans h)]
  have a := anti (mem_Ioi.mpr hb) (mem_Ioi.mpr (hb.trans h)) h.le
  have := one_div_lt_one_div_of_lt hb h
  simp only at a; linarith

/-- **If the plain fit has at most** `c₀ ≥ 3`, there is no zero of the slope for the failures alone with more. -/
lemma none_beyond (D : Dist p w) (hμ : 0 < μ) (three : 3 ≤ c₀ μ) {b₁ : ℝ} (h1 : 0 < b₁) (z1 : slopeP p w μ b₁ = 0) (le : cP p w μ b₁ ≤ c₀ μ) (hb : 0 < b) (c : c₀ μ < cT p w b) : slopeT p w b ≠ 0 := fun z => by
  have t1 : cT p w b₁ ≤ c₀ μ := not_lt.mp fun h => absurd ((cP_side D hμ h1).1.mpr h) (not_lt.mpr le)
  have h1b : b₁ < b := (cT_rises D).lt_iff_lt h1 hb |>.mp (t1.trans_lt c)
  have cont : ContinuousOn (cT p w) (Icc b₁ b) := fun t ht => (hasDeriv_cT D (h1.trans_le ht.1)).continuousAt.continuousWithinAt
  obtain ⟨b₀, hb₀, e₀⟩ := intermediate_value_Icc h1b.le cont ⟨t1, c.le⟩
  have p0 := h1.trans_le hb₀.1
  have lt0 : b₀ < b := lt_of_le_of_ne hb₀.2 fun e => by rw [e] at e₀; linarith
  have s0 : slopeT p w b₀ ≤ 0 := by
    rw [meet e₀ ((cP_side D hμ p0).2.1 e₀)]
    rcases hb₀.1.eq_or_lt with e | e
    · rw [← e, z1]
    · have := slopeP_falls D hμ h1 e
      rw [z1, zero_div, div_lt_iff₀ p0, zero_mul] at this; exact this.le
  have tc : ∀ t, b₀ ≤ t → 3 ≤ cT p w t := fun t ht => by
    rw [← e₀] at three; exact three.trans ((cT_rises D).monotoneOn p0 (p0.trans_le ht) ht)
  have same : ∀ t, b₀ ≤ t → slopeT p w t = 0 → t = b := fun t ht h => (one_zero D).1 t b (p0.trans_le ht) hb (tc t ht) (tc b lt0.le) h z
  rcases s0.eq_or_lt with e | s0
  · exact absurd (same b₀ le_rfl e) lt0.ne
  -- a little before `b` the slope is above 0
  have sl := (hasDerivAt_iff_tendsto_slope.mp (hasDeriv_slopeT D hb)).eventually_lt_const (slope_falls D hb (tc b lt0.le) z)
  have sl2 : ∀ᶠ t in 𝓝[<] b, slope (slopeT p w) b t < 0 := sl.filter_mono (nhdsWithin_mono _ fun t ht => ne_of_lt ht)
  obtain ⟨t, h2, h3⟩ := (sl2.and (Ico_mem_nhdsLT lt0)).exists
  have up : 0 < slopeT p w t := by
    rw [slope_def_field, z, sub_zero, div_neg_iff] at h2
    rcases h2 with h2 | h2
    · exact h2.1
    · linarith [h2.2, h3.2]
  obtain ⟨y, hy, ey⟩ := intermediate_value_Icc h3.1 (fun s hs => (hasDeriv_slopeT D (p0.trans_le hs.1)).continuousAt.continuousWithinAt) (show (0:ℝ) ∈ Icc (slopeT p w b₀) (slopeT p w t) from ⟨s0.le, up.le⟩)
  have := same y hy.1 ey
  linarith [hy.2, h3.2]

/-- **If it has more**, there is one. -/
lemma some_beyond (D : Dist p w) (hμ : 0 < μ) (three : 3 ≤ c₀ μ) {b₁ : ℝ} (h1 : 0 < b₁) (z1 : slopeP p w μ b₁ = 0) (gt : c₀ μ < cP p w μ b₁) : ∃ b, 0 < b ∧ c₀ μ < cT p w b ∧ slopeT p w b = 0 := by
  have one : mom p w 0 0 = 1 := by unfold mom; simpa using D.one
  have cont : ContinuousOn (cP p w μ) (Icc 0 b₁) := fun t _ => by
    have q : mom p w 0 t + μ ≠ 0 := by have := mom_pos D 0 t; linarith
    exact (continuousAt_const.div ((hasDeriv_mom 0 t).continuousAt.add continuousAt_const) q).continuousWithinAt
  have start : cP p w μ 0 < c₀ μ := by
    have : cP p w μ 0 < 1 := by rw [cP, one, div_lt_one (by linarith)]; linarith
    linarith
  obtain ⟨b₀, hb₀, e₀⟩ := intermediate_value_Icc h1.le cont ⟨start.le, gt.le⟩
  have p0 : 0 < b₀ := lt_of_le_of_ne hb₀.1 fun e => by rw [← e] at e₀; linarith
  have lt1 : b₀ < b₁ := lt_of_le_of_ne hb₀.2 fun e => by rw [e] at e₀; linarith
  have t0 := (cP_side D hμ p0).2.2 e₀
  have s0 : 0 < slopeT p w b₀ := by
    rw [meet t0 e₀]
    have := slopeP_falls D hμ p0 lt1
    rwa [z1, zero_div, lt_div_iff₀ p0, zero_mul] at this
  obtain ⟨B, hB, neg⟩ := slope_ends D
  set u := max B (b₀ + 1)
  have hu : b₀ < u := lt_of_lt_of_le (by linarith) (le_max_right _ _)
  have cu : 0 < cT p w u := by have := cT_rises D p0 (p0.trans hu) hu; have := c₀_pos hμ; linarith
  obtain ⟨z, hz, e⟩ := intermediate_value_Icc' hu.le (fun t ht => (hasDeriv_slopeT D (p0.trans_le ht.1)).continuousAt.continuousWithinAt) (show (0:ℝ) ∈ Icc (slopeT p w u) (slopeT p w b₀) from ⟨(neg u (le_max_left _ _) cu).le, s0.le⟩)
  have hz0 : b₀ < z := lt_of_le_of_ne hz.1 fun h => by rw [← h] at e; linarith
  exact ⟨z, p0.trans hz0, by rw [← t0]; exact cT_rises D p0 (p0.trans hz0) hz0, e⟩

/-- Where a log-likelihood `log b + log c - b W - c M(b) - Ψ(c)` has a top in `b` and in `c`, both slopes are 0. -/
lemma top_slopes {Ψ : ℝ → ℝ} {ψ' c : ℝ} (hb : 0 < b) (hc : 0 < c) (d : HasDerivAt Ψ ψ' c)
    (tb : IsLocalMax (fun b => log b + log c - b * ∑ i, p i * w i - c * mom p w 0 b - Ψ c) b) (tc : IsLocalMax (fun c => log b + log c - b * ∑ i, p i * w i - c * mom p w 0 b - Ψ c) c) :
    1 - b * ∑ i, p i * w i + c * (b * mom p w 1 b) = 0 ∧ 1 / c - mom p w 0 b - ψ' = 0 := by
  constructor
  · have h := ((((hasDerivAt_log hb.ne').add_const (log c)).sub ((hasDerivAt_id b).mul_const (∑ i, p i * w i))).sub ((hasDeriv_mom (p := p) (w := w) 0 b).const_mul c)).sub_const (Ψ c)
    have := tb.hasDerivAt_eq_zero h
    field_simp at this; linarith
  · have h := ((((hasDerivAt_log hc.ne').const_add (log b)).sub_const (b * ∑ i, p i * w i)).sub ((hasDerivAt_id c).mul_const (mom p w 0 b))).sub d
    have := tc.hasDerivAt_eq_zero h
    rw [one_div]; linarith

end curves

/-! ## The data -/

section data

variable {D : Failures} {T m : ℝ}

/-- The ages and the distances from the end. -/
noncomputable def ages (D : Failures) (i : Fin D.length) : ℝ := D[i].1

/-- The failures alone, each in the data because it came by `T`. -/
noncomputable def alone (D : Failures) (T : ℝ) (i : Fin D.length) : Row := ⟨.failedAt (ages D i), 0, (T : WithTop ℝ), D[i].2⟩

/-- Their shares and distances. -/
noncomputable def shares (D : Failures) (T : ℝ) : Fin D.length → ℝ := CountingPeaksRightEnd.share (alone D T)
noncomputable def far (D : Failures) (T : ℝ) : Fin D.length → ℝ := CountingPeaksRightEnd.back T (ages D)

lemma over_list (f : ℝ × ℝ → ℝ) : (D.map f).sum = ∑ i : Fin D.length, f D[i] := (Fin.sum_univ_fun_getElem D f).symm

lemma total_alone : CountingPeaksRightEnd.total (alone D T) = number D := (over_list Prod.snd).symm

variable (hx : ∀ d ∈ D, 0 < d.1 ∧ d.1 ≤ T) (hw : ∀ d ∈ D, 0 < d.2) (hm : 0 < m) (two : ∃ d ∈ D, ∃ d' ∈ D, d.1 ≠ d'.1)

include hx hw two

lemma failed_by : CountingPeaksRightEnd.FailedBy (alone D T) T (ages D) where
  rows i := ⟨rfl, rfl, rfl, hw _ (List.getElem_mem _)⟩
  ages i := hx _ (List.getElem_mem _)
  two := by
    obtain ⟨d, hd, d', hd', h⟩ := two
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hd'
    exact ⟨⟨i, hi⟩, ⟨j, hj⟩, h⟩

lemma T_up : 0 < T := CountingPeaksRightEnd.T_pos (failed_by hx hw two)
lemma r_up : 0 < number D := by rw [← total_alone (T := T)]; exact CountingPeaksRightEnd.total_pos (failed_by hx hw two)
lemma law : Dist (shares D T) (far D T) := CountingPeaksRightEnd.dist (failed_by hx hw two)

omit hx hw two in
/-- The log of the density, in the shape and the cumulative hazard at `T`. -/
lemma log_dens {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (h0 : 0 < x) (hT : 0 < T) : log (dens a b x) = log b + log ((T / a) ^ b) - log x - b * log (T / x) - (T / a) ^ b * exp (-(b * log (T / x))) := by
  have e : (x / a) ^ b = (T / a) ^ b * exp (-(b * log (T / x))) := by
    have : exp (-(b * log (T / x))) = (x / T) ^ b := by
      rw [rpow_def_of_pos (div_pos h0 hT), show T / x = (x / T)⁻¹ by rw [inv_div], log_inv]; congr 1; ring
    rw [this, ← mul_rpow (div_pos hT ha).le (div_pos h0 hT).le]; congr 1; field_simp
  have p : 0 < (x / a) ^ b := rpow_pos_of_pos (div_pos h0 ha) b
  have d : dens a b x = b / x * (x / a) ^ b * exp (-(x / a) ^ b) := by
    unfold dens; rw [rpow_sub_one (div_pos h0 ha).ne']; field_simp
  rw [d, log_mul (by positivity) (exp_pos _).ne', log_exp, log_mul (by positivity) p.ne', log_div hb.ne' h0.ne', e, log_mul (rpow_pos_of_pos (div_pos hT ha) b).ne' (exp_pos _).ne', log_exp]; ring

omit hx hw two in
/-- The log-likelihood of `top_slopes`, at a scale and a shape. -/
noncomputable def curveAt (D : Failures) (T : ℝ) (Ψ : ℝ → ℝ) (b c : ℝ) : ℝ := log b + log c - b * ∑ i, shares D T i * far D T i - c * mom (shares D T) (far D T) 0 b - Ψ c

lemma sum_dens {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : (D.map fun d => d.2 * log (dens a b d.1)).sum = number D * curveAt D T (fun _ => 0) b ((T / a) ^ b) - (D.map fun d => d.2 * log d.1).sum := by
  have r0 := r_up hx hw two
  have hT := T_up hx hw two
  have sh : ∀ i, number D * shares D T i = D[i].2 := fun i => by
    unfold shares CountingPeaksRightEnd.share; rw [total_alone]; exact mul_div_cancel₀ _ r0.ne'
  have s1 : number D * ∑ i, shares D T i * far D T i = ∑ i : Fin D.length, D[i].2 * log (T / D[i].1) := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by rw [← mul_assoc, sh]; rfl
  have s0 : number D * mom (shares D T) (far D T) 0 b = ∑ i : Fin D.length, D[i].2 * exp (-(b * log (T / D[i].1))) := by
    unfold mom; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by rw [pow_zero, mul_one, ← mul_assoc, sh]; rfl
  have n : number D = ∑ i : Fin D.length, D[i].2 := over_list Prod.snd
  have e : number D * curveAt D T (fun _ => 0) b ((T / a) ^ b) = number D * (log b + log ((T / a) ^ b)) - b * (number D * ∑ i, shares D T i * far D T i) - (T / a) ^ b * (number D * mom (shares D T) (far D T) 0 b) := by unfold curveAt; ring
  rw [e, s1, s0, over_list, over_list, n, Finset.sum_mul, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have l := log_dens (T := T) (x := D[i].1) ha hb (hx _ (List.getElem_mem _)).1 hT
  rw [l]; ring

omit hx hw two in
lemma curve_with (Ψ : ℝ → ℝ) (b c : ℝ) : curveAt D T Ψ b c = curveAt D T (fun _ => 0) b c - Ψ c := by unfold curveAt; ring

/-- The plain log-likelihood. -/
lemma plain_curve {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logLik (plainRows D T m) a b = number D * curveAt D T (fun c => m / number D * c) b ((T / a) ^ b) - (D.map fun d => d.2 * log d.1).sum := by
  have r0 := r_up hx hw two
  have s0 : between a b 0 ⊤ = 1 := by unfold between surv; simp [zero_rpow hb.ne']
  have e : logLik (plainRows D T m) a b = (D.map fun d => d.2 * log (dens a b d.1)).sum - m * (T / a) ^ b := by
    unfold logLik plainRows
    rw [List.map_append, List.sum_append, List.map_map, sub_eq_add_neg]
    congr 1
    · congr 1
      refine List.map_congr_left fun d _ => ?_
      simp only [Function.comp, Row.logLik, Row.seenChance, Row.windowChance]
      rw [s0, log_one, sub_zero]
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, Row.logLik, Row.seenChance, Row.windowChance]
      rw [s0, log_one, sub_zero]; simp only [between, surv, log_exp]; ring
  rw [e, sum_dens hx hw two ha hb, curve_with fun c => m / number D * c]
  have : number D * (m / number D * (T / a) ^ b) = m * (T / a) ^ b := by field_simp
  rw [mul_sub, this]; ring

/-- That of the failures alone. -/
lemma alone_curve {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logLik (CountingPeaksCount.rowsOf (alone D T)) a b = number D * curveAt D T (fun c => log (1 - exp (-c))) b ((T / a) ^ b) - (D.map fun d => d.2 * log d.1).sum := by
  have s0 : surv a b 0 = 1 := by unfold surv; simp [zero_rpow hb.ne']
  have e : logLik (CountingPeaksCount.rowsOf (alone D T)) a b = (D.map fun d => d.2 * log (dens a b d.1)).sum - number D * log (1 - exp (-(T / a) ^ b)) := by
    have l : logLik (CountingPeaksCount.rowsOf (alone D T)) a b = ∑ i, (alone D T i).logLik a b := by
      unfold logLik CountingPeaksCount.rowsOf; rw [List.map_map]; exact Finset.sum_map_toList _ _
    have n : number D = ∑ i : Fin D.length, D[i].2 := over_list Prod.snd
    rw [l, over_list, n, Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Row.logLik, alone, Row.seenChance, Row.windowChance, between, ages]
    rw [s0, mul_sub]; rfl
  rw [e, sum_dens hx hw two ha hb, curve_with fun c => log (1 - exp (-c))]; ring

/-- And it is the log of their chance. -/
lemma alone_chance {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : failedChance (weibull a b ha hb) D T = exp (logLik (CountingPeaksCount.rowsOf (alone D T)) a b) := by
  have hT := T_up hx hw two
  have s0 : surv a b 0 = 1 := by unfold surv; simp [zero_rpow hb.ne']
  have l : logLik (CountingPeaksCount.rowsOf (alone D T)) a b = ∑ i, (alone D T i).logLik a b := by
    unfold logLik CountingPeaksCount.rowsOf; rw [List.map_map]; exact Finset.sum_map_toList _ _
  rw [l, exp_sum, failedChance, ← Fin.prod_univ_fun_getElem D fun d => ((weibull a b ha hb).f d.1 / Law.by (weibull a b ha hb) T) ^ d.2]
  refine Finset.prod_congr rfl fun i _ => ?_
  have x0 := (hx _ (List.getElem_mem i.2)).1
  have c0 := chance_pos (b := b) ha hT
  have d0 := dens_pos ha hb x0
  have f : (weibull a b ha hb).f D[i].1 = dens a b D[i].1 := by simp only [weibull]; exact ite_eq_left x0.le
  have B : Law.by (weibull a b ha hb) T = 1 - surv a b T := rfl
  simp only [Fin.getElem_fin] at f x0 d0 ⊢
  rw [f, B, rpow_def_of_pos (div_pos d0 c0), log_div d0.ne' c0.ne']
  simp only [Row.logLik, alone, Row.seenChance, Row.windowChance, between, ages, Fin.getElem_fin]
  rw [s0]; congr 1; ring

omit hw two hx in
lemma scale_back {a b c t : ℝ} (hT : 0 < T) (hc : 0 < c) (ht : 0 < t) : 0 < T * c ^ (-1 / t) ∧ (T / (T * c ^ (-1 / t))) ^ t = c ∧ (0 < a → 0 < b → T * ((T / a) ^ b) ^ (-1 / b) = a) := by
  have p : 0 < c ^ (-1 / t) := rpow_pos_of_pos hc _
  refine ⟨mul_pos hT p, ?_, fun ha hb => ?_⟩
  · rw [show T / (T * c ^ (-1 / t)) = (c ^ (-1 / t))⁻¹ by field_simp, ← rpow_neg hc.le, ← rpow_mul hc.le, show -(-1 / t) * t = 1 by field_simp, rpow_one]
  · rw [← rpow_mul (div_pos hT ha).le, show b * (-1 / b) = -1 by field_simp, rpow_neg_one]; field_simp

omit hw two hx in
/-- At a top in the scale and the shape both slopes are 0. -/
lemma top_both {G : ℝ → ℝ → ℝ} {Ψ : ℝ → ℝ} {r K a b ψ' : ℝ} (hr : 0 < r) (hT : 0 < T) (ha : 0 < a) (hb : 0 < b) (form : ∀ a b, 0 < a → 0 < b → G a b = r * curveAt D T Ψ b ((T / a) ^ b) - K) (top : ∀ᶠ q : ℝ × ℝ in 𝓝 (a, b), G q.1 q.2 ≤ G a b) (d : HasDerivAt Ψ ψ' ((T / a) ^ b)) :
    1 - b * ∑ i, shares D T i * far D T i + (T / a) ^ b * (b * mom (shares D T) (far D T) 1 b) = 0 ∧ 1 / (T / a) ^ b - mom (shares D T) (far D T) 0 b - ψ' = 0 := by
  set c := (T / a) ^ b with hc
  have c0 : 0 < c := rpow_pos_of_pos (div_pos hT ha) b
  have back : T * c ^ (-1 / b) = a := (scale_back hT c0 hb).2.2 ha hb
  have here : G a b = r * curveAt D T Ψ b c - K := form a b ha hb
  refine top_slopes hb c0 d ?_ ?_
  · have path : ContinuousAt (fun t : ℝ => (T * c ^ (-1 / t), t)) b := by
      refine ContinuousAt.prodMk (continuousAt_const.mul ?_) continuousAt_id
      exact continuousAt_const.rpow (continuousAt_const.div continuousAt_id hb.ne') (Or.inl c0.ne')
    have lim : Tendsto (fun t : ℝ => (T * c ^ (-1 / t), t)) (𝓝 b) (𝓝 (a, b)) := by have := path.tendsto; rwa [back] at this
    filter_upwards [lim.eventually top, lt_mem_nhds hb] with t h1 h2
    obtain ⟨k1, k2, -⟩ := scale_back (a := a) (b := b) hT c0 h2
    rw [form _ _ k1 h2, k2, here] at h1
    exact le_of_mul_le_mul_left (show r * curveAt D T Ψ t c ≤ r * curveAt D T Ψ b c by linarith) hr
  · have path : ContinuousAt (fun s : ℝ => (T * s ^ (-1 / b), b)) c := ContinuousAt.prodMk (continuousAt_const.mul (continuousAt_id.rpow continuousAt_const (Or.inl c0.ne'))) continuousAt_const
    have lim : Tendsto (fun s : ℝ => (T * s ^ (-1 / b), b)) (𝓝 c) (𝓝 (a, b)) := by have := path.tendsto; rwa [back] at this
    filter_upwards [lim.eventually top, lt_mem_nhds c0] with s h1 h2
    obtain ⟨k1, k2, -⟩ := scale_back (a := a) (b := b) hT h2 hb
    rw [form _ _ k1 hb, k2, here] at h1
    exact le_of_mul_le_mul_left (show r * curveAt D T Ψ b s ≤ r * curveAt D T Ψ b c by linarith) hr

/-- The plain fit is on its curve, at the zero of the slope. -/
lemma plain_facts {a b : ℝ} (top : IsTop (plainRows D T m) a b) : (T / a) ^ b = cP (shares D T) (far D T) (m / number D) b ∧ slopeP (shares D T) (far D T) (m / number D) b = 0 := by
  obtain ⟨ha, hb, top⟩ := top
  have hT := T_up hx hw two
  have c0 : 0 < (T / a) ^ b := rpow_pos_of_pos (div_pos hT ha) b
  obtain ⟨h1, h2⟩ := top_both (r_up hx hw two) hT ha hb (fun a b h h' => plain_curve hx hw two h h') top ((hasDerivAt_id _).const_mul (m / number D))
  have e : (T / a) ^ b = cP (shares D T) (far D T) (m / number D) b := by
    rw [cP, show mom (shares D T) (far D T) 0 b + m / number D = 1 / (T / a) ^ b by linarith, one_div_one_div]
  exact ⟨e, by rw [slopeP, ← e]; exact h1⟩

/-- A top of the failures alone is on theirs, at the zero of the slope. -/
lemma alone_facts {a b : ℝ} (top : IsTop (CountingPeaksCount.rowsOf (alone D T)) a b) : (T / a) ^ b = cT (shares D T) (far D T) b ∧ slopeT (shares D T) (far D T) b = 0 := by
  obtain ⟨ha, hb, top⟩ := top
  have hT := T_up hx hw two
  set c := (T / a) ^ b with hc
  have c0 : 0 < c := rpow_pos_of_pos (div_pos hT ha) b
  have g : 0 < 1 - exp (-c) := by have := exp_lt_one_iff.mpr (neg_neg_of_pos c0); linarith
  have d : HasDerivAt (fun c => log (1 - exp (-c))) (exp (-c) / (1 - exp (-c))) c := by
    refine (((hasDerivAt_neg c).exp.const_sub 1).log g.ne').congr_deriv ?_; ring
  obtain ⟨h1, h2⟩ := top_both (r_up hx hw two) hT ha hb (fun a b h h' => alone_curve hx hw two h h') top d
  have L := law hx hw two
  have e : c = cT (shares D T) (far D T) b := by
    refine mm_anti.injective ?_
    rw [cT_spec L hb, mm_eq c0.ne']
    have k : exp (-c) / (1 - exp (-c)) = 1 / (exp c - 1) := by
      have : exp c - 1 ≠ 0 := by have := add_one_lt_exp c0.ne'; linarith
      rw [div_eq_div_iff g.ne' this, mul_sub, ← exp_add]; simp
    rw [← k]; linarith
  exact ⟨e, by rw [slopeT, ← e]; exact h1⟩

/-- At a zero of that slope with 3 or more there is a peak of the failures alone. -/
lemma alone_peak {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (e : (T / a) ^ b = cT (shares D T) (far D T) b) (three : 3 ≤ cT (shares D T) (far D T) b) (z : slopeT (shares D T) (far D T) b = 0) : IsPeak (CountingPeaksCount.rowsOf (alone D T)) a b := by
  have F := failed_by hx hw two
  have hT := T_up hx hw two
  refine (CountingPeaksRightEnd.peak_zero F ha hb three).mpr ⟨z, ?_⟩
  rw [(CountingPeaksRightEnd.root_at F hb).2, (CountingPeaksRightEnd.sizes F hb).1]
  have e' : (T / a) ^ b = cT (CountingPeaksRightEnd.share (alone D T)) (CountingPeaksRightEnd.back T (ages D)) b := e
  have n := (CountingPeaksRightEnd.total_pos F).ne'
  have s := (mom_pos (CountingPeaksRightEnd.dist F) 0 b).ne'
  have Tb := (rpow_pos_of_pos hT b).ne'
  rw [← e', div_rpow hT.le ha.le, rpow_neg ha.le]; field_simp

omit hx hw two in
lemma peak_top {rows : List Row} {a b : ℝ} (h : IsPeak rows a b) : IsTop rows a b := ⟨h.1, h.2.1, h.2.2.mono fun q hq => by
  by_cases e : q = (a, b)
  · rw [e]
  · exact (hq e).le⟩

/-! ## The peaks with a share -/

include hm

omit hx hw two in
/-- More than `r / N` have failed by `T` exactly if the cumulative hazard is above `c₀`. -/
lemma more_failed (hr : 0 < number D) {a b : ℝ} : number D / (number D + m) < 1 - surv a b T ↔ c₀ (m / number D) < (T / a) ^ b := by
  have e : number D / (number D + m) = 1 - exp (-c₀ (m / number D)) := by
    rw [c₀, ← log_inv, exp_log (by positivity)]; field_simp; ring
  rw [e, surv, sub_lt_sub_iff_left, exp_lt_exp, neg_lt_neg_iff]

/-- **A peak with a share below 1** is one of the failures alone, and the share is `(r / N) / F(T)`. -/
lemma below_one {a b s : ℝ} (top : IsShareTop a b s D T m) (h1 : s < 1) : s * (1 - surv a b T) = number D / (number D + m) ∧ IsTop (CountingPeaksCount.rowsOf (alone D T)) a b := by
  obtain ⟨ha, hb, s0, -, top⟩ := top
  have hT := T_up hx hw two
  have hr := r_up hx hw two
  set F := 1 - surv a b T with hF
  have F0 : 0 < F := chance_pos ha hT
  have F1 : F ≤ 1 := by have := exp_pos (-(T / a) ^ b); rw [hF]; unfold surv; linarith
  have Z := failed_pos hx hT ha hb
  have q1 : number D / (number D + m) < 1 := by rw [div_lt_one (by linarith)]; linarith
  have split : ∀ a b (ha : 0 < a) (hb : 0 < b) t, 0 ≤ t → likelihood a b t D T m = counts (number D) m (t * (1 - surv a b T)) * failedChance (weibull a b ha hb) D T := fun a b ha hb t ht => by
    have B : 0 < Law.by (weibull a b ha hb) T := chance_pos ha hT
    rw [likelihood_eq hx ha hb, share_split hw _ B ht]; rfl
  have line : ContinuousAt (fun t : ℝ => (a, b, t)) s := by fun_prop
  have near := (line.tendsto.eventually top).and ((lt_mem_nhds s0).and (gt_mem_nhds h1))
  have key : ∀ᶠ t in 𝓝 s, counts (number D) m (t * F) ≤ counts (number D) m (s * F) := near.mono fun t ⟨h, t0, t1⟩ => by
    have := h t1.le
    simp only at this
    rw [split a b ha hb t t0.le, split a b ha hb s s0.le] at this
    exact le_of_mul_le_mul_right this Z
  have e : s * F = number D / (number D + m) := by
    rcases lt_trichotomy (s * F) (number D / (number D + m)) with h | h | h
    · exfalso
      have c : ContinuousAt (fun t : ℝ => t * F) s := by fun_prop
      have c := c.eventually (gt_mem_nhds h)
      obtain ⟨t, ⟨k1, k2⟩, k3⟩ := (((key.and c).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin : Ioi s ∈ 𝓝[>] s)).exists
      exact absurd (counts_rise hr hm (mul_nonneg s0.le F0.le) (mul_lt_mul_of_pos_right (show s < t from k3) F0) k2.le) (not_lt.mpr k1)
    · exact h
    · exfalso
      have c : ContinuousAt (fun t : ℝ => t * F) s := by fun_prop
      have c := c.eventually (lt_mem_nhds h)
      obtain ⟨t, ⟨⟨k1, k2⟩, k4⟩, k3⟩ := ((((key.and c).and (lt_mem_nhds s0)).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin : Iio s ∈ 𝓝[<] s)).exists
      rw [counts_mirror, counts_mirror _ _ (s * F)] at k1
      have : m / (m + number D) = 1 - number D / (number D + m) := by field_simp; ring
      refine absurd (counts_rise hm hr (q := 1 - s * F) (q' := 1 - t * F) (by nlinarith) ?_ (by rw [this]; linarith)) (not_lt.mpr k1)
      have := mul_lt_mul_of_pos_right (show t < s from k3) F0; linarith
  refine ⟨e, ha, hb, ?_⟩
  -- the share that is best for a Weibull next to it
  set q := number D / (number D + m) with hq
  have q0 : 0 < q := by positivity
  have cF : ContinuousAt (fun z : ℝ × ℝ => 1 - surv z.1 z.2 T) (a, b) := by
    have := (chance_continuous (b := b) ha hT).comp (f := fun z : ℝ × ℝ => (z.1, z.2, (1:ℝ))) (x := (a, b)) (by fun_prop)
    exact this
  have cs : ContinuousAt (fun z : ℝ × ℝ => q / (1 - surv z.1 z.2 T)) (a, b) := continuousAt_const.div cF F0.ne'
  have se : q / F = s := by rw [← e]; field_simp
  have lim : Tendsto (fun z : ℝ × ℝ => (z.1, z.2, q / (1 - surv z.1 z.2 T))) (𝓝 (a, b)) (𝓝 (a, b, s)) := by
    have := (continuousAt_fst.prodMk (continuousAt_snd.prodMk cs)).tendsto
    simp only [← hF, se] at this; exact this
  have small : ∀ᶠ z : ℝ × ℝ in 𝓝 (a, b), q / (1 - surv z.1 z.2 T) < 1 := cs.eventually (gt_mem_nhds (by simp only [← hF, se]; exact h1))
  filter_upwards [lim.eventually top, small, continuousAt_fst.eventually (lt_mem_nhds ha), continuousAt_snd.eventually (lt_mem_nhds hb)] with z h2 h3 h4 h5
  have G0 : 0 < 1 - surv z.1 z.2 T := chance_pos h4 hT
  have h2 := h2 h3.le
  rw [split z.1 z.2 h4 h5 _ (div_pos q0 G0).le, split a b ha hb s s0.le, div_mul_cancel₀ _ G0.ne', e] at h2
  have := le_of_mul_le_mul_left h2 (mul_pos (rpow_pos_of_pos q0 _) (rpow_pos_of_pos (by linarith) _))
  rwa [alone_chance hx hw two h4 h5, alone_chance hx hw two ha hb, exp_le_exp] at this

/-- The other way round, and also where the two shares are equal: a top of the failures alone with `F(T) ≥ r / N` is one with that share. -/
lemma from_alone {a b : ℝ} (top : IsTop (CountingPeaksCount.rowsOf (alone D T)) a b) (h : number D / (number D + m) ≤ 1 - surv a b T) : IsShareTop a b (number D / (number D + m) / (1 - surv a b T)) D T m := by
  obtain ⟨ha, hb, top⟩ := top
  have hT := T_up hx hw two
  have hr := r_up hx hw two
  have F0 := chance_pos (b := b) ha hT
  have q0 : 0 < number D / (number D + m) := by positivity
  refine ⟨ha, hb, div_pos q0 F0, (div_le_one F0).mpr h, ?_⟩
  have c1 : ContinuousAt (fun z : ℝ × ℝ × ℝ => (z.1, z.2.1)) (a, b, number D / (number D + m) / (1 - surv a b T)) := by fun_prop
  have c3 : ContinuousAt (fun z : ℝ × ℝ × ℝ => z.2.2) (a, b, number D / (number D + m) / (1 - surv a b T)) := by fun_prop
  filter_upwards [c1.tendsto.eventually top, c1.tendsto.eventually (continuousAt_fst.eventually (lt_mem_nhds ha)), c1.tendsto.eventually (continuousAt_snd.eventually (lt_mem_nhds hb)), c3.eventually (lt_mem_nhds (div_pos q0 F0))] with z h1 h2 h3 h4 h5
  have G0 : 0 < 1 - surv z.1 z.2.1 T := chance_pos h2 hT
  have G1 : 1 - surv z.1 z.2.1 T ≤ 1 := by have := exp_pos (-(T / z.1) ^ z.2.1); unfold surv; linarith
  have G0' : 0 < Law.by (weibull z.1 z.2.1 h2 h3) T := G0
  have F0' : 0 < Law.by (weibull a b ha hb) T := F0
  rw [likelihood_eq hx h2 h3, share_split hw _ G0' h4.le, likelihood_eq hx ha hb, share_split hw _ F0' (div_pos q0 F0).le]
  have B : Law.by (weibull a b ha hb) T = 1 - surv a b T := rfl
  rw [B, div_mul_cancel₀ _ F0.ne']
  refine mul_le_mul (counts_le hr hm (mul_pos h4 G0).le (by have : z.2.2 * (1 - surv z.1 z.2.1 T) ≤ 1 * 1 := mul_le_mul h5 G1 G0.le zero_le_one; rw [one_mul] at this; exact this)) ?_ (failed_pos hx hT h2 h3).le ?_
  · rw [alone_chance hx hw two h2 h3, alone_chance hx hw two ha hb]; exact exp_le_exp.mpr h1
  · have : number D / (number D + m) < 1 := by rw [div_lt_one (by linarith)]; linarith
    exact mul_nonneg (rpow_nonneg q0.le _) (rpow_nonneg (by linarith) _)

/-- There is a plain fit. -/
theorem plain_exists : ∃ a b, IsBest (plainRows D T m) a b := by
  have hT := T_up hx hw two
  obtain ⟨legal, followed⟩ := plain_legal hx hw hm hT
  obtain ⟨d, hd, d', hd', ne⟩ := two
  have mem : ∀ d ∈ D, (⟨.failedAt d.1, 0, ⊤, d.2⟩ : Row) ∈ plainRows D T m := fun d hd => List.mem_append_left _ (List.mem_map_of_mem (f := fun d : ℝ × ℝ => (⟨.failedAt d.1, 0, ⊤, d.2⟩ : Row)) hd)
  refine (best_iff_no_windows legal (fun row hr => ?_) ⟨_, mem d hd, ?_⟩).mpr ?_
  · rcases List.mem_append.mp hr with hr | hr
    · obtain ⟨e, -, rfl⟩ := List.mem_map.mp hr
      exact ⟨rfl, rfl⟩
    · rw [List.mem_singleton.mp hr]; exact ⟨rfl, rfl⟩
  · exact Or.inl ⟨_, rfl⟩
  · rintro ⟨t, -, ht⟩
    have k : ∀ d ∈ D, d.1 = t := fun d hd => by
      have := ht _ (mem d hd)
      exact le_antisymm this.1 (this.2 (WithTop.coe_lt_top _))
    exact ne ((k d hd).trans (k d' hd').symm)

/-- **Theorem 9 (b).** Failures at two different ages, and at least the share `1 - e ^ (-3)` of all units failed by `T`, where the rest are still running: there is one peak in all. It is the plain fit, with the share 1, if that expects no more than `r / N` to have failed by `T`; else it has a share below 1. -/
theorem one_share_peak (nearly : 1 - exp (-3) ≤ number D / (number D + m)) {a₁ b₁ : ℝ} (best : IsBest (plainRows D T m) a₁ b₁) :
    (∃! t : ℝ × ℝ × ℝ, IsShareTop t.1 t.2.1 t.2.2 D T m) ∧ (1 - surv a₁ b₁ T ≤ number D / (number D + m) → IsShareTop a₁ b₁ 1 D T m) ∧ (number D / (number D + m) < 1 - surv a₁ b₁ T → ∀ a b s, IsShareTop a b s D T m → s < 1) := by
  have hT := T_up hx hw two
  have hr := r_up hx hw two
  have L := law hx hw two
  have hμ : 0 < m / number D := div_pos hm hr
  have some : D ≠ [] := by rintro rfl; simp [number] at hr
  have three : 3 ≤ c₀ (m / number D) := by
    have e : number D / (number D + m) = 1 - exp (-c₀ (m / number D)) := by
      rw [c₀, ← log_inv, exp_log (by positivity)]; field_simp; ring
    rw [e, sub_le_sub_iff_left, exp_le_exp, neg_le_neg_iff] at nearly; exact nearly
  obtain ⟨c1, z1⟩ := plain_facts (m := m) hx hw two best.isTop
  have b1 := best.2.1
  have a1 := best.1
  have more := fun a b => more_failed (T := T) hm hr (a := a) (b := b)
  -- the peaks below 1
  have low : ∀ a b s, IsShareTop a b s D T m → s < 1 → c₀ (m / number D) < cT (shares D T) (far D T) b ∧ slopeT (shares D T) (far D T) b = 0 ∧ (T / a) ^ b = cT (shares D T) (far D T) b ∧ s = number D / (number D + m) / (1 - surv a b T) := fun a b s h h1 => by
    obtain ⟨e, t⟩ := below_one hx hw hm two h h1
    obtain ⟨k1, k2⟩ := alone_facts hx hw two t
    have F0 := chance_pos (b := b) h.1 hT
    refine ⟨?_, k2, k1, by rw [← e]; field_simp⟩
    rw [← k1, ← more, ← e]; exact mul_lt_of_lt_one_left F0 h1
  -- the plain fit, if it expects no more
  have plain : 1 - surv a₁ b₁ T ≤ number D / (number D + m) → IsShareTop a₁ b₁ 1 D T m := fun h => by
    rcases h.lt_or_eq with h | h
    · exact plain_is_top hx hw hm hT best hr h
    · have e : (T / a₁) ^ b₁ = c₀ (m / number D) := by
        have : exp (-(T / a₁) ^ b₁) = exp (-c₀ (m / number D)) := by
          have e : number D / (number D + m) = 1 - exp (-c₀ (m / number D)) := by
            rw [c₀, ← log_inv, exp_log (by positivity)]; field_simp; ring
          rw [e] at h; unfold surv at h; linarith
        have := exp_injective this; linarith
      have t := (cP_side L hμ b1).2.2 (c1.symm.trans e)
      have p := alone_peak hx hw two a1 b1 (e.trans t.symm) (by rw [t]; exact three) (by rw [meet t (c1.symm.trans e)]; exact z1)
      have := from_alone hx hw hm two (peak_top p) h.ge
      rwa [h, div_self (by positivity)] at this
  have none : IsShareTop a₁ b₁ 1 D T m → 1 - surv a₁ b₁ T ≤ number D / (number D + m) := fun h => not_lt.mp fun hn => plain_is_no_top hx hw hm hT hr hn h
  -- with the share 1 it is the plain fit
  have one : ∀ a b, IsShareTop a b 1 D T m → a = a₁ ∧ b = b₁ := fun a b h => by
    have B := share_one_is_plain hx hw hm hT h some
    obtain ⟨legal, followed⟩ := plain_legal hx hw hm hT
    obtain ⟨d0, hd0⟩ := List.exists_mem_of_ne_nil D some
    exact one_top_followed legal followed ⟨_, List.mem_append_left _ (List.mem_map_of_mem hd0), d0.1, rfl⟩ B.isTop best.isTop
  have apart : ∀ a b s, IsShareTop a b s D T m → s < 1 → ¬IsShareTop a₁ b₁ 1 D T m := fun a b s h h1 h' => by
    obtain ⟨k1, k2, -, -⟩ := low a b s h h1
    refine none_beyond L hμ three b1 z1 (not_lt.mp fun hn => ?_) h.2.1 k1 k2
    rw [← c1, ← more] at hn; exact absurd (none h') (not_le.mpr hn)
  refine ⟨?_, plain, fun h a b s hs => ?_⟩
  · rcases le_or_gt (1 - surv a₁ b₁ T) (number D / (number D + m)) with h | h
    · refine ⟨(a₁, b₁, 1), plain h, fun t ht => ?_⟩
      obtain ⟨a, b, s⟩ := t
      simp only at ht
      rcases ht.2.2.2.1.lt_or_eq with e | rfl
      · exact absurd (plain h) (apart a b s ht e)
      · obtain ⟨rfl, rfl⟩ := one a b ht; rfl
    · obtain ⟨b, b0, k1, k2⟩ := some_beyond L hμ three b1 z1 (by rw [← c1, ← more]; exact h)
      have c0 : 0 < cT (shares D T) (far D T) b := (c₀_pos hμ).trans k1
      obtain ⟨g1, g2, -⟩ := scale_back (a := 1) (b := 1) hT c0 b0
      set a := T * cT (shares D T) (far D T) b ^ (-1 / b) with ha
      have p := alone_peak hx hw two g1 b0 g2 (three.trans k1.le) k2
      have F : number D / (number D + m) < 1 - surv a b T := by rw [more, g2]; exact k1
      have t := from_alone hx hw hm two (peak_top p) F.le
      refine ⟨(a, b, _), t, fun t' ht' => ?_⟩
      obtain ⟨a', b', s'⟩ := t'
      simp only at ht'
      have s1 : s' < 1 := by
        rcases ht'.2.2.2.1.lt_or_eq with e | rfl
        · exact e
        · obtain ⟨rfl, rfl⟩ := one a' b' ht'; exact absurd (none ht') (not_le.mpr h)
      obtain ⟨j1, j2, j3, j4⟩ := low a' b' s' ht' s1
      have eb : b' = b := (one_zero L).1 b' b ht'.2.1 b0 (three.trans j1.le) (three.trans k1.le) j2 k2
      subst eb
      have ea : a' = a := by rw [ha, ← j3]; exact ((scale_back (a := a') (b := b') hT c0 b0).2.2 ht'.1 b0).symm
      subst ea
      rw [j4]
  · rcases hs.2.2.2.1.lt_or_eq with e | rfl
    · exact e
    · obtain ⟨rfl, rfl⟩ := one a b hs; exact absurd (none hs) (not_le.mpr h)

end data

end Surpyval.LateShareNearlyAll

#print axioms Surpyval.LateShareNearlyAll.below_one
#print axioms Surpyval.LateShareNearlyAll.plain_exists
#print axioms Surpyval.LateShareNearlyAll.one_share_peak
