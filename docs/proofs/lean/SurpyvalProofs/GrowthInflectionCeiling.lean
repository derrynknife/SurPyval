import SurpyvalProofs.GrowthInflectionModel

/-!
# `InflectionS`: a ceiling over a triangle of either chart

Theorem 10 of `docs/proofs/growth.rst`. `cornerTop` is one of the three numbers of the page, made from the values at the corners of the planes above the events and below the stretches; `triangle_ceiling` is the theorem for any functions with such planes. For the charts the planes are written out: `…At` a corner, for the plane through the corners, and `…On` a corner, for the tangent plane at the middle, with its slopes.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionCeiling

open GrowthRates GrowthInflectionCurve GrowthInflectionModel

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

abbrev Tri := Fin 3 → ℝ × ℝ

/-- The middle of the triangle. -/
noncomputable def mid (c : Tri) : ℝ × ℝ := ((∑ k, (c k).1) / 3, (∑ k, (c k).2) / 3)

/-- The mean of the three values of a plane: its value at the middle. -/
noncomputable def bar (v : Fin 3 → ℝ) : ℝ := (∑ k, v k) / 3

/-- The number of the page at the corner `k`: `ux`, `uk` are the values there of the planes above the failures and the counted events, `lo` those of the planes below the stretches. -/
noncomputable def cornerTop (D : History ι κ σ) (ux : ι → Fin 3 → ℝ) (uk : κ → Fin 3 → ℝ) (lo : σ → Fin 3 → ℝ) (k : Fin 3) : ℝ :=
  ∑ i, D.w i * ux i k + ∑ j, D.n j * uk j k - D.N * (log (∑ j, exp (bar (lo j))) + (∑ j, exp (bar (lo j)) * (lo j k - bar (lo j))) / ∑ j, exp (bar (lo j)))

/-- The log of a sum of exponentials is above its tangent plane. -/
lemma sum_exp_tangent {J : Type*} [Fintype J] [Nonempty J] (a d : J → ℝ) :
    log (∑ j, exp (a j)) + (∑ j, exp (a j) * d j) / ∑ j, exp (a j) ≤ log (∑ j, exp (a j + d j)) := by
  have W : 0 < ∑ j, exp (a j) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
  have Z : 0 < ∑ j, exp (a j + d j) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
  set M := (∑ j, exp (a j) * d j) / ∑ j, exp (a j) with eM
  have eM' : ∑ j, exp (a j) * d j = M * ∑ j, exp (a j) := by rw [eM, div_mul_cancel₀ _ W.ne']
  rw [le_log_iff_exp_le Z, exp_add, exp_log W]
  have pt : ∀ j, exp M * (exp (a j) * d j) + exp M * (1 - M) * exp (a j) ≤ exp (a j + d j) := fun j => by
    have := mul_le_mul_of_nonneg_left (add_one_le_exp (d j - M)) (mul_pos (exp_pos (a j)) (exp_pos M)).le
    have e : exp (a j) * exp M * exp (d j - M) = exp (a j + d j) := by rw [← exp_add, ← exp_add]; ring_nf
    rw [e] at this; linarith
  refine le_trans (le_of_eq ?_) (Finset.sum_le_sum fun j _ => pt j)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, eM']; ring

/-- A sum with weights that add up to 1 is at most the greatest. -/
lemma le_corner {lam v : Fin 3 → ℝ} (h0 : ∀ k, 0 ≤ lam k) (h1 : ∑ k, lam k = 1) : ∃ k, ∑ k, lam k * v k ≤ v k := by
  by_contra hn
  push Not at hn
  have : ∀ k, lam k * v k ≤ lam k * ∑ k, lam k * v k := fun k => mul_le_mul_of_nonneg_left (hn k).le (h0 k)
  have hs : ∃ k, 0 < lam k := by
    by_contra h
    push Not at h
    have : ∑ k, lam k ≤ 0 := Finset.sum_nonpos fun k _ => h k
    linarith
  obtain ⟨k0, hk⟩ := hs
  have := Finset.sum_lt_sum (fun k (_ : k ∈ Finset.univ) => this k) ⟨k0, Finset.mem_univ _, mul_lt_mul_of_pos_left (hn k0) hk⟩
  rw [← Finset.sum_mul, h1, one_mul] at this
  exact lt_irrefl _ this

/-- **Theorem 10** of growth.rst, for any functions with planes above and below. `lam` are the weights of the place among the corners. -/
theorem triangle_ceiling (h : D.Legal) [Nonempty σ] {ux : ι → Fin 3 → ℝ} {uk : κ → Fin 3 → ℝ} {lo : σ → Fin 3 → ℝ} {fx : ι → ℝ} {fk : κ → ℝ} {fj : σ → ℝ} {lam : Fin 3 → ℝ} (h0 : ∀ k, 0 ≤ lam k) (h1 : ∑ k, lam k = 1)
    (hx : ∀ i, fx i ≤ ∑ k, lam k * ux i k) (hk : ∀ j, fk j ≤ ∑ k, lam k * uk j k) (hj : ∀ j, ∑ k, lam k * lo j k ≤ fj j) :
    ∃ k, ∑ i, D.w i * fx i + ∑ j, D.n j * fk j - D.N * log (∑ j, exp (fj j)) ≤ cornerTop D ux uk lo k := by
  obtain ⟨k, hk'⟩ := le_corner (v := cornerTop D ux uk lo) h0 h1
  refine ⟨k, le_trans ?_ hk'⟩
  have W : 0 < ∑ j, exp (bar (lo j)) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
  have a := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => mul_le_mul_of_nonneg_left (hx i) (h.w_pos i).le
  have b := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => mul_le_mul_of_nonneg_left (hk j) (h.n_pos j).le
  have t := sum_exp_tangent (fun j => bar (lo j)) fun j => ∑ k, lam k * lo j k - bar (lo j)
  have u : log (∑ j, exp (bar (lo j) + (∑ k, lam k * lo j k - bar (lo j)))) ≤ log (∑ j, exp (fj j)) :=
    log_le_log (Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty) (Finset.sum_le_sum fun j _ => exp_le_exp.2 (by linarith [hj j]))
  have c := mul_le_mul_of_nonneg_left (t.trans u) h.N_pos.le
  have e : ∑ k, lam k * cornerTop D ux uk lo k = ∑ i, D.w i * ∑ k, lam k * ux i k + ∑ j, D.n j * ∑ k, lam k * uk j k - D.N * (log (∑ j, exp (bar (lo j))) + (∑ j, exp (bar (lo j)) * (∑ k, lam k * lo j k - bar (lo j))) / ∑ j, exp (bar (lo j))) := by
    have s1 : ∑ i, D.w i * ∑ k, lam k * ux i k = ∑ k, lam k * ∑ i, D.w i * ux i k := by
      simp only [Finset.mul_sum]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    have s2 : ∑ j, D.n j * ∑ k, lam k * uk j k = ∑ k, lam k * ∑ j, D.n j * uk j k := by
      simp only [Finset.mul_sum]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    have s3 : ∑ j, exp (bar (lo j)) * (∑ k, lam k * lo j k - bar (lo j)) = ∑ k, lam k * ∑ j, exp (bar (lo j)) * (lo j k - bar (lo j)) := by
      have : ∀ j, ∑ k, lam k * lo j k - bar (lo j) = ∑ k, lam k * (lo j k - bar (lo j)) := fun j => by
        simp only [mul_sub, Finset.sum_sub_distrib]; rw [← Finset.sum_mul, h1, one_mul]
      simp only [this, Finset.mul_sum]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    rw [s1, s2, s3]
    have g : ∀ k, lam k * cornerTop D ux uk lo k = lam k * ∑ i, D.w i * ux i k + lam k * ∑ j, D.n j * uk j k - (lam k * (D.N * log (∑ j, exp (bar (lo j)))) + lam k * (∑ j, exp (bar (lo j)) * (lo j k - bar (lo j))) * (D.N / ∑ j, exp (bar (lo j)))) := fun k => by
      unfold cornerTop; ring
    rw [Finset.sum_congr rfl fun k _ => g k, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, h1]
    ring
  rw [e]; linarith

/-! ## Planes of a convex and of a concave function -/

lemma weights {c : Tri} {z : ℝ × ℝ} (hz : z ∈ convexHull ℝ (range c)) : ∃ lam : Fin 3 → ℝ, (∀ k, 0 ≤ lam k) ∧ ∑ k, lam k = 1 ∧ ∑ k, lam k • c k = z := by
  have cv : Convex ℝ {z : ℝ × ℝ | ∃ lam : Fin 3 → ℝ, (∀ k, 0 ≤ lam k) ∧ ∑ k, lam k = 1 ∧ ∑ k, lam k • c k = z} := by
    rintro _ ⟨l, l0, l1, rfl⟩ _ ⟨m, m0, m1, rfl⟩ a b ha hb hab
    refine ⟨fun k => a * l k + b * m k, fun k => add_nonneg (mul_nonneg ha (l0 k)) (mul_nonneg hb (m0 k)), ?_, ?_⟩
    · rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, l1, m1]; linarith
    · simp only [add_smul, mul_smul, Finset.sum_add_distrib, Finset.smul_sum]
  refine convexHull_min ?_ cv hz
  rintro _ ⟨k, rfl⟩
  exact ⟨fun j => if j = k then 1 else 0, fun j => ite_nonneg zero_le_one le_rfl, by simp, by simp⟩

lemma mid_mem {c : Tri} {S : Set (ℝ × ℝ)} (hS : Convex ℝ S) (hc : ∀ k, c k ∈ S) : mid c ∈ S := by
  have := hS.sum_mem (t := Finset.univ) (w := fun _ : Fin 3 => (1/3:ℝ)) (z := c) (fun _ _ => by norm_num) (by simp) fun k _ => hc k
  convert this using 1
  ext <;> simp [mid, Fin.sum_univ_three] <;> ring

/-- A concave function is below its tangent plane. -/
lemma below_tangent {S : Set (ℝ × ℝ)} {F : ℝ × ℝ → ℝ} (hF : ConcaveOn ℝ S F) {m z : ℝ × ℝ} (hm : m ∈ S) (hz : z ∈ S) {p q : ℝ} (hd : HasFDerivAt F (p • ContinuousLinearMap.fst ℝ ℝ ℝ + q • ContinuousLinearMap.snd ℝ ℝ ℝ) m) :
    F z ≤ F m + p * (z.1 - m.1) + q * (z.2 - m.2) := by
  have l : HasDerivAt (fun t : ℝ => m + t • (z - m)) (z - m) 0 := by simpa using ((hasDerivAt_id (0:ℝ)).smul_const (z - m)).const_add m
  have d : HasDerivAt (fun t : ℝ => F (m + t • (z - m))) (p * (z.1 - m.1) + q * (z.2 - m.2)) 0 := by
    have e : m + (0:ℝ) • (z - m) = m := by simp
    have := HasFDerivAt.comp_hasDerivAt (l := F) (f := fun t : ℝ => m + t • (z - m)) (0:ℝ) (by rw [e]; exact hd) l
    refine this.congr_deriv ?_
    simp
  have t := (hasDerivAt_iff_tendsto_slope.1 d).mono_left (nhdsWithin_mono _ (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => (ne_of_gt hx : x ≠ 0)))
  have : F z - F m ≤ p * (z.1 - m.1) + q * (z.2 - m.2) := by
    refine ge_of_tendsto t ?_
    filter_upwards [Ioo_mem_nhdsGT (one_pos : (0:ℝ) < 1)] with s hs
    have c := hF.2 hm hz (sub_nonneg.2 hs.2.le) hs.1.le (by ring)
    rw [show (1 - s) • m + s • z = m + s • (z - m) by rw [sub_smul, smul_sub, one_smul]; abel] at c
    simp only [smul_eq_mul] at c
    rw [slope_def_field, sub_zero, le_div_iff₀ hs.1]
    simp only [zero_smul, add_zero]; linarith
  linarith

/-- The value at the corner `k` of the tangent plane at the middle. -/
noncomputable def tang (c : Tri) (v p q : ℝ) (k : Fin 3) : ℝ := v + p * ((c k).1 - (mid c).1) + q * ((c k).2 - (mid c).2)

lemma tang_sum {c : Tri} {lam : Fin 3 → ℝ} (h1 : ∑ k, lam k = 1) (v p q : ℝ) :
    ∑ k, lam k * tang c v p q k = v + p * ((∑ k, lam k • c k).1 - (mid c).1) + q * ((∑ k, lam k • c k).2 - (mid c).2) := by
  have e1 : (∑ k, lam k • c k).1 = ∑ k, lam k * (c k).1 := by simp [Fin.sum_univ_three]
  have e2 : (∑ k, lam k • c k).2 = ∑ k, lam k * (c k).2 := by simp [Fin.sum_univ_three]
  rw [e1, e2]
  simp only [Fin.sum_univ_three, tang] at h1 ⊢
  linear_combination (v - p * (mid c).1 - q * (mid c).2) * h1

section
variable {S : Set (ℝ × ℝ)} {F : ℝ × ℝ → ℝ} {c : Tri} (hc : ∀ k, c k ∈ S) {lam : Fin 3 → ℝ} (h0 : ∀ k, 0 ≤ lam k) (h1 : ∑ k, lam k = 1)
include hc h0 h1

lemma sum_mem (hS : Convex ℝ S) : ∑ k, lam k • c k ∈ S := hS.sum_mem (fun k _ => h0 k) h1 fun k _ => hc k

lemma convex_up (hF : ConvexOn ℝ S F) : F (∑ k, lam k • c k) ≤ ∑ k, lam k * F (c k) := by
  simpa using hF.map_sum_le (t := Finset.univ) (w := lam) (p := c) (fun k _ => h0 k) h1 fun k _ => hc k

lemma concave_lo (hF : ConcaveOn ℝ S F) : ∑ k, lam k * F (c k) ≤ F (∑ k, lam k • c k) := by
  simpa using hF.le_map_sum (t := Finset.univ) (w := lam) (p := c) (fun k _ => h0 k) h1 fun k _ => hc k

lemma concave_up (hF : ConcaveOn ℝ S F) {p q : ℝ} (hd : HasFDerivAt F (p • ContinuousLinearMap.fst ℝ ℝ ℝ + q • ContinuousLinearMap.snd ℝ ℝ ℝ) (mid c)) :
    F (∑ k, lam k • c k) ≤ ∑ k, lam k * tang c (F (mid c)) p q k := by
  rw [tang_sum h1]; exact below_tangent hF (mid_mem hF.1 hc) (sum_mem hc h0 h1 hF.1) hd

lemma convex_lo (hF : ConvexOn ℝ S F) {p q : ℝ} (hd : HasFDerivAt F (p • ContinuousLinearMap.fst ℝ ℝ ℝ + q • ContinuousLinearMap.snd ℝ ℝ ℝ) (mid c)) :
    ∑ k, lam k * tang c (F (mid c)) p q k ≤ F (∑ k, lam k • c k) := by
  have d : HasFDerivAt (-F) ((-p) • ContinuousLinearMap.fst ℝ ℝ ℝ + (-q) • ContinuousLinearMap.snd ℝ ℝ ℝ) (mid c) := by
    convert hd.neg using 1; ext <;> simp
  have := below_tangent hF.neg (mid_mem hF.1 hc) (sum_mem hc h0 h1 hF.1) d
  rw [tang_sum h1]; simp only [Pi.neg_apply] at this; linarith
end

/-! ## The slopes -/

/-- The slope of `S` in `β`. -/
noncomputable def ssB (β u : ℝ) : ℝ := (u * cc β u - ss β u) / (2 * β)

lemma cc_by {β : ℝ} (hβ : 0 < β) (u : ℝ) : HasDerivAt (fun β => cc β u) (u * ss β u / 2) β := by
  have r := (sqrt_pos.2 hβ).ne'
  refine ((hasDerivAt_cosh _).comp β ((hasDerivAt_sqrt hβ.ne').mul_const u)).congr_deriv ?_
  rw [← root_ss]; field_simp

lemma ss_by {β : ℝ} (hβ : 0 < β) (u : ℝ) : HasDerivAt (fun β => ss β u) (ssB β u) β := by
  have r := (sqrt_pos.2 hβ).ne'
  have e : (fun β => ss β u) =ᶠ[𝓝 β] fun β => sinh (√β * u) / √β := by filter_upwards [lt_mem_nhds hβ] with b hb using ss_eq hb u
  refine HasDerivAt.congr_of_eventuallyEq ?_ e
  refine (((hasDerivAt_sinh _).comp β ((hasDerivAt_sqrt hβ.ne').mul_const u)).div (hasDerivAt_sqrt hβ.ne') r).congr_deriv ?_
  simp only [Function.comp]
  rw [← root_ss]; unfold ssB cc
  have q := sq_sqrt hβ.le
  nth_rw 7 [← q]; field_simp
  rw [q, q]

/-- The slope of `log y` in `β`, and in `σ`. -/
noncomputable def yB (z : ℝ × ℝ) (u : ℝ) : ℝ := (u * ss z.1 u / 2 + z.2 * ssB z.1 u) / yy z.1 z.2 u
noncomputable def yS (z : ℝ × ℝ) (u : ℝ) : ℝ := ss z.1 u / yy z.1 z.2 u

lemma curve_fderiv {z : ℝ × ℝ} (h1 : 0 < z.1) (h2 : 0 ≤ z.2) {u : ℝ} (hu : 0 ≤ u) :
    HasFDerivAt (fun z : ℝ × ℝ => log (yy z.1 z.2 u)) (yB z u • ContinuousLinearMap.fst ℝ ℝ ℝ + yS z u • ContinuousLinearMap.snd ℝ ℝ ℝ) z := by
  have f1 : HasFDerivAt (fun z : ℝ × ℝ => z.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) z := hasFDerivAt_fst
  have f2 : HasFDerivAt (fun z : ℝ × ℝ => z.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) z := hasFDerivAt_snd
  have d1 := (cc_by h1 u).comp_hasFDerivAt z f1
  have d2 := (ss_by h1 u).comp_hasFDerivAt z f1
  have hy := (yy_pos (β := z.1) h2 hu).ne'
  have d := ((d1.add (f2.mul d2)).log (by simpa [Function.comp, yy] using hy))
  refine d.congr_fderiv ?_
  have hy' : cc z.1 u + z.2 * ss z.1 u ≠ 0 := hy
  ext
  · simp [yB, yS, yy]; ring
  · simp [yB, yS, yy]; ring

/-- The slope of `log S`. -/
noncomputable def sB (β u : ℝ) : ℝ := ssB β u / ss β u

lemma swing_fderiv {z : ℝ × ℝ} (h1 : 0 < z.1) {u : ℝ} (hu : 0 < u) :
    HasFDerivAt (fun z : ℝ × ℝ => log (ss z.1 u)) (sB z.1 u • ContinuousLinearMap.fst ℝ ℝ ℝ + (0:ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) z := by
  have f1 : HasFDerivAt (fun z : ℝ × ℝ => z.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) z := hasFDerivAt_fst
  have d := ((ss_by h1 u).log (ss_pos z.1 hu).ne').comp_hasFDerivAt z f1
  refine d.congr_fderiv ?_
  ext <;> simp [sB]

/-- The slopes of `L`. -/
noncomputable def LB (z : ℝ × ℝ) (t : ℝ) : ℝ := t * exp (z.1 * t) / (exp (z.1 * t) + exp z.2)
noncomputable def LM (z : ℝ × ℝ) (t : ℝ) : ℝ := exp z.2 / (exp (z.1 * t) + exp z.2)

lemma late_fderiv (z : ℝ × ℝ) (t : ℝ) : HasFDerivAt (fun z : ℝ × ℝ => LL z.1 z.2 t) (LB z t • ContinuousLinearMap.fst ℝ ℝ ℝ + LM z t • ContinuousLinearMap.snd ℝ ℝ ℝ) z := by
  have f1 : HasFDerivAt (fun z : ℝ × ℝ => z.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) z := hasFDerivAt_fst
  have f2 : HasFDerivAt (fun z : ℝ × ℝ => z.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) z := hasFDerivAt_snd
  have hp := (add_pos (exp_pos (z.1 * t)) (exp_pos z.2)).ne'
  refine ((((f1.mul_const t).exp).add f2.exp).log hp).congr_fderiv ?_
  ext
  · simp [LB, LM]; ring
  · simp [LB, LM]; ring

/-- The slope of the log of `(e^(b w) - 1) / b`. -/
noncomputable def eB (b w : ℝ) : ℝ := (w * exp (b * w) / ee b w - 1) / b

lemma span_fderiv {z : ℝ × ℝ} (h1 : 0 < z.1) {w : ℝ} (hw : 0 < w) :
    HasFDerivAt (fun z : ℝ × ℝ => log (ee z.1 w)) (eB z.1 w • ContinuousLinearMap.fst ℝ ℝ ℝ + (0:ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) z := by
  have f1 : HasFDerivAt (fun z : ℝ × ℝ => z.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) z := hasFDerivAt_fst
  have e : (fun b => ee b w) =ᶠ[𝓝 z.1] fun b => (exp (b * w) - 1) / b := by filter_upwards [lt_mem_nhds h1] with b hb using ee_eq hb.ne' w
  have d0 : HasDerivAt (fun b => ee b w) ((w * exp (z.1 * w) - ee z.1 w) / z.1) z.1 := by
    refine HasDerivAt.congr_of_eventuallyEq ?_ e
    have d1 : HasDerivAt (fun b : ℝ => exp (b * w) - 1) (exp (z.1 * w) * w) z.1 := by simpa using (((hasDerivAt_id z.1).mul_const w).exp).sub_const 1
    refine (d1.div (hasDerivAt_id z.1) h1.ne').congr_deriv ?_
    have := h1.ne'
    rw [ee_eq h1.ne']; simp only [id]; field_simp
  have d := (d0.log (ee_pos z.1 hw).ne').comp_hasFDerivAt z f1
  refine d.congr_fderiv ?_
  have := (ee_pos z.1 hw).ne'
  have := h1.ne'
  ext
  · simp [eB]; field_simp
  · simp

/-! ## The two charts -/

/-- The early chart: the planes through the corners, and the tangent planes at the middle, of `log y` at the time `u` after the first, and of `log S`. -/
noncomputable def yAt (c : Tri) (u : ℝ) (k : Fin 3) : ℝ := log (yy (c k).1 (c k).2 u)
noncomputable def yOn (c : Tri) (u : ℝ) : Fin 3 → ℝ := tang c (log (yy (mid c).1 (mid c).2 u)) (yB (mid c) u) (yS (mid c) u)
noncomputable def sAt (c : Tri) (u : ℝ) (k : Fin 3) : ℝ := log (ss (c k).1 u)
noncomputable def sOn (c : Tri) (u : ℝ) : Fin 3 → ℝ := tang c (log (ss (mid c).1 u)) (sB (mid c).1 u) 0

/-- The three numbers for the early chart. -/
noncomputable def earlyTop (D : History ι κ σ) (s : ℝ) (c : Tri) : Fin 3 → ℝ :=
  cornerTop D (fun i k => 0 - 2 * yAt c (D.x i - s) k) (fun j k => 0 + sOn c (D.r j - D.l j) k - yAt c (D.l j - s) k - yAt c (D.r j - s) k) fun j k => 0 + sAt c (D.e j - D.a j) k - yOn c (D.a j - s) k - yOn c (D.e j - s) k

/-- The late chart: the same of `L` and of the log of `(e^(b w) - 1) / b`. -/
noncomputable def lAt (c : Tri) (t : ℝ) (k : Fin 3) : ℝ := LL (c k).1 (c k).2 t
noncomputable def lOn (c : Tri) (t : ℝ) : Fin 3 → ℝ := tang c (LL (mid c).1 (mid c).2 t) (LB (mid c) t) (LM (mid c) t)
noncomputable def eAt (c : Tri) (w : ℝ) (k : Fin 3) : ℝ := log (ee (c k).1 w)
noncomputable def eOn (c : Tri) (w : ℝ) : Fin 3 → ℝ := tang c (log (ee (mid c).1 w)) (eB (mid c).1 w) 0

/-- The three numbers for the late chart. -/
noncomputable def lateTop (D : History ι κ σ) (c : Tri) : Fin 3 → ℝ :=
  cornerTop D (fun i k => (c k).1 * D.x i - 2 * lOn c (D.x i) k) (fun j k => (c k).1 * D.l j + eAt c (D.r j - D.l j) k - lOn c (D.l j) k - lOn c (D.r j) k) fun j k => (c k).1 * D.a j + eOn c (D.e j - D.a j) k - lAt c (D.a j) k - lAt c (D.e j) k

lemma mean_pos {c : Tri} (h : ∀ k, 0 ≤ (c k).1) (h' : ∃ k, 0 < (c k).1) : 0 < (mid c).1 := by
  obtain ⟨k, hk⟩ := h'
  exact div_pos (Finset.sum_pos' (fun k _ => h k) ⟨k, Finset.mem_univ k, hk⟩) three_pos

/-- **Theorem 10** of growth.rst, on a triangle of the early chart. -/
theorem growth_early_ceiling (h : D.Legal) {s : ℝ} (hs : From D s) {c : Tri} (hc : ∀ k, 0 ≤ (c k).1 ∧ 0 ≤ (c k).2) (h' : ∃ k, 0 < (c k).1) {z : ℝ × ℝ} (hz : z ∈ convexHull ℝ (range c)) : ∃ k, earlyP D s z.1 z.2 ≤ earlyTop D s c k := by
  have := some_stretch h
  obtain ⟨lam, l0, l1, rfl⟩ := weights hz
  have hc' : ∀ k, c k ∈ Ici (0:ℝ) ×ˢ Ici (0:ℝ) := fun k => ⟨(hc k).1, (hc k).2⟩
  have hm := mid_mem ((convex_Ici (0:ℝ)).prod (convex_Ici (0:ℝ))) hc'
  have hm1 := mean_pos (fun k => (hc k).1) h'
  have y1 : ∀ u, 0 ≤ u → ∑ k, lam k * yAt c u k ≤ log (yy (∑ k, lam k • c k).1 (∑ k, lam k • c k).2 u) := fun u hu => concave_lo hc' l0 l1 (growth_curve_concave hu)
  have y2 : ∀ u, 0 ≤ u → log (yy (∑ k, lam k • c k).1 (∑ k, lam k • c k).2 u) ≤ ∑ k, lam k * yOn c u k := fun u hu => concave_up hc' l0 l1 (growth_curve_concave hu) (curve_fderiv hm1 hm.2 hu)
  have cS : ∀ u, 0 < u → ConcaveOn ℝ (Ici (0:ℝ) ×ˢ Ici (0:ℝ)) fun z : ℝ × ℝ => log (ss z.1 u) := fun u hu =>
    ((growth_swing_concave hu).comp_linearMap (LinearMap.fst ℝ ℝ ℝ)).subset (fun z hz => hz.1) ((convex_Ici 0).prod (convex_Ici 0))
  have s1 : ∀ u, 0 < u → ∑ k, lam k * sAt c u k ≤ log (ss (∑ k, lam k • c k).1 u) := fun u hu => concave_lo hc' l0 l1 (cS u hu)
  have s2 : ∀ u, 0 < u → log (ss (∑ k, lam k • c k).1 u) ≤ ∑ k, lam k * sOn c u k := fun u hu => concave_up hc' l0 l1 (cS u hu) (swing_fderiv hm1 hu)
  refine triangle_ceiling h l0 l1 (fun i => ?_) (fun j => ?_) fun j => ?_
  · have := y1 _ (sub_nonneg.2 (from_x h hs i))
    simp only [Fin.sum_univ_three] at this ⊢; linarith
  · have a := y1 _ (sub_nonneg.2 (from_l h hs j))
    have b := y1 (D.r j - s) (by linarith [from_l h hs j, h.l_lt j])
    have e := s2 (D.r j - D.l j) (sub_pos.2 (h.l_lt j))
    simp only [Fin.sum_univ_three] at a b e ⊢; linarith
  · have a := y2 _ (sub_nonneg.2 (hs.2 j))
    have b := y2 (D.e j - s) (by linarith [hs.2 j, h.a_lt j])
    have e := s1 (D.e j - D.a j) (sub_pos.2 (h.a_lt j))
    simp only [Fin.sum_univ_three] at a b e ⊢; linarith

/-- **Theorem 10** of growth.rst, on a triangle of the late chart. -/
theorem growth_late_ceiling (h : D.Legal) {c : Tri} (hc : ∀ k, 0 ≤ (c k).1) (h' : ∃ k, 0 < (c k).1) {z : ℝ × ℝ} (hz : z ∈ convexHull ℝ (range c)) : ∃ k, lateP D z.1 z.2 ≤ lateTop D c k := by
  have := some_stretch h
  obtain ⟨lam, l0, l1, rfl⟩ := weights hz
  have hc' : ∀ k, c k ∈ (univ : Set (ℝ × ℝ)) := fun k => mem_univ _
  have hm1 := mean_pos hc h'
  have y1 : ∀ t, LL (∑ k, lam k • c k).1 (∑ k, lam k • c k).2 t ≤ ∑ k, lam k * lAt c t k := fun t => convex_up hc' l0 l1 (growth_late_convex t)
  have y2 : ∀ t, ∑ k, lam k * lOn c t k ≤ LL (∑ k, lam k • c k).1 (∑ k, lam k • c k).2 t := fun t => convex_lo hc' l0 l1 (growth_late_convex t) (late_fderiv _ t)
  have cS : ∀ w, 0 < w → ConvexOn ℝ (univ : Set (ℝ × ℝ)) fun z : ℝ × ℝ => log (ee z.1 w) := fun w hw =>
    ((growth_late_span_convex hw).comp_linearMap (LinearMap.fst ℝ ℝ ℝ)).subset (fun z _ => mem_univ _) convex_univ
  have s1 : ∀ w, 0 < w → log (ee (∑ k, lam k • c k).1 w) ≤ ∑ k, lam k * eAt c w k := fun w hw => convex_up hc' l0 l1 (cS w hw)
  have s2 : ∀ w, 0 < w → ∑ k, lam k * eOn c w k ≤ log (ee (∑ k, lam k • c k).1 w) := fun w hw => convex_lo hc' l0 l1 (cS w hw) (span_fderiv hm1 hw)
  have ln : ∀ t, (∑ k, lam k • c k).1 * t = ∑ k, lam k * ((c k).1 * t) := fun t => by simp [Fin.sum_univ_three]; ring
  refine triangle_ceiling h l0 l1 (fun i => ?_) (fun j => ?_) fun j => ?_
  · have := y2 (D.x i)
    beta_reduce; rw [ln]; simp only [Fin.sum_univ_three] at this ⊢; linarith
  · have a := y2 (D.l j)
    have b := y2 (D.r j)
    have e := s1 (D.r j - D.l j) (sub_pos.2 (h.l_lt j))
    beta_reduce; rw [ln]; simp only [Fin.sum_univ_three] at a b e ⊢; linarith
  · have a := y1 (D.a j)
    have b := y1 (D.e j)
    have e := s2 (D.e j - D.a j) (sub_pos.2 (h.a_lt j))
    beta_reduce; rw [ln]; simp only [Fin.sum_univ_three] at a b e ⊢; linarith

end Surpyval.GrowthInflectionCeiling

#print axioms Surpyval.GrowthInflectionCeiling.triangle_ceiling
#print axioms Surpyval.GrowthInflectionCeiling.growth_early_ceiling
#print axioms Surpyval.GrowthInflectionCeiling.growth_late_ceiling
