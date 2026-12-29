import SurpyvalProofs.GrowthMusaCover

/-!
# `MusaOkumoto`: the steep curves

The chart `σ = 1 / s` of Theorem 6 of `docs/proofs/growth.rst`, and Theorem 7 (4). `log ∫` of the rate `1 / (σ + t)` from `l` to `r` is `log log ((σ + r) / (σ + l))`. The times are over the last one.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthMusaSteep

open GrowthRates GrowthEnds GrowthLimits GrowthNear GrowthCeiling GrowthMusa GrowthMusaCover

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-- The integral from `l` to `r`, and its slope in `σ` (with the other sign). -/
noncomputable def lam (l r c : ℝ) : ℝ := log ((c + r) / (c + l))
noncomputable def lam1 (l r c : ℝ) : ℝ := 1 / (c + l) - 1 / (c + r)

/-- `C` and `D` of the page in `σ`, and their slopes. -/
noncomputable def steepC (D : History ι κ σ) (c : ℝ) : ℝ := -(∑ i, D.w i * log (c + D.x i)) + ∑ k, D.n k * log (lam (D.l k) (D.r k) c)
noncomputable def steepD (D : History ι κ σ) (c : ℝ) : ℝ := D.N * log (∑ j, lam (D.a j) (D.e j) c)
noncomputable def steepC1 (D : History ι κ σ) (c : ℝ) : ℝ := -(∑ i, D.w i * (1 / (c + D.x i))) - ∑ k, D.n k * (lam1 (D.l k) (D.r k) c / lam (D.l k) (D.r k) c)
noncomputable def steepD1 (D : History ι κ σ) (c : ℝ) : ℝ := -(D.N * ((∑ j, lam1 (D.a j) (D.e j) c) / ∑ j, lam (D.a j) (D.e j) c))

lemma lam_pos {l r c : ℝ} (h : 0 < c + l) (hr : l < r) : 0 < lam l r c := log_pos (by rw [lt_div_iff₀ h]; linarith)

lemma lam_deriv {l r c : ℝ} (h : 0 < c + l) (hr : l < r) : HasDerivAt (lam l r) (-lam1 l r c) c := by
  have h2 : 0 < c + r := by linarith
  refine ((((hasDerivAt_id c).add_const r).div ((hasDerivAt_id c).add_const l) h.ne').log (div_pos h2 h).ne').congr_deriv ?_
  simp only [id, Pi.div_apply]; unfold lam1; field_simp; ring

section
variable (h : D.Legal) (hx : ∀ i, 0 < D.x i)
include h hx

lemma steep_parts {c : ℝ} (hc : Fine D c) : profile D (steep c) = steepC D c - steepD D c := by
  obtain ⟨c0, x0, l0, a0⟩ := fine_pos h hc
  have e1 : ∀ i, D.w i * log (steep c (D.x i)) = -(D.w i * log (c + D.x i)) := fun i => by unfold steep; rw [one_div, log_inv]; ring
  have e2 : D.G (steep c) = ∑ j, lam (D.a j) (D.e j) c := Finset.sum_congr rfl fun j _ => int_steep c0 (a0 j) (h.a_lt j).le
  unfold profile steepC steepD
  rw [e2]
  simp only [e1, Finset.sum_neg_distrib]
  congr 2
  exact Finset.sum_congr rfl fun k _ => by rw [int_steep c0 (l0 k) (h.l_lt k).le]; rfl

theorem steep_slopes {c : ℝ} (hc : Fine D c) : HasDerivAt (steepC D) (steepC1 D c) c ∧ HasDerivAt (steepD D) (steepD1 D c) c := by
  obtain ⟨c0, x0, l0, a0⟩ := fine_pos h hc
  constructor
  · have a : ∀ i, HasDerivAt (fun c => D.w i * log (c + D.x i)) (D.w i * (1 / (c + D.x i))) c := fun i => (((hasDerivAt_id c).add_const (D.x i)).log (x0 i (hx i)).ne').const_mul (D.w i)
    have b : ∀ k, HasDerivAt (fun c => D.n k * log (lam (D.l k) (D.r k) c)) (-(D.n k * (lam1 (D.l k) (D.r k) c / lam (D.l k) (D.r k) c))) c := fun k =>
      (((lam_deriv (l0 k) (h.l_lt k)).log (lam_pos (l0 k) (h.l_lt k)).ne').const_mul (D.n k)).congr_deriv (by ring)
    refine ((HasDerivAt.fun_sum fun i _ => a i).neg.add (HasDerivAt.fun_sum fun k _ => b k)).congr_deriv ?_
    unfold steepC1; rw [Finset.sum_neg_distrib]; ring
  · obtain ⟨j0⟩ := h.someW
    have p : 0 < ∑ j, lam (D.a j) (D.e j) c := Finset.sum_pos (fun j _ => lam_pos (a0 j) (h.a_lt j)) ⟨j0, Finset.mem_univ j0⟩
    refine (((HasDerivAt.fun_sum fun j _ => lam_deriv (a0 j) (h.a_lt j)).log p.ne').const_mul D.N).congr_deriv ?_
    unfold steepD1; rw [Finset.sum_neg_distrib]; ring

/-- They are convex, by Lemma 2. -/
theorem steep_convex {S : Set ℝ} (hS : Convex ℝ S) (hf : ∀ c ∈ S, Fine D c) : ConvexOn ℝ S (steepC D) ∧ ConvexOn ℝ S (steepD D) := by
  have pt : ∀ {t : ℝ}, (∀ c ∈ S, 0 < c + t) → ConvexOn ℝ S fun c => -log (c + t) := fun {t} ht => by
    refine ⟨hS, fun x hx y hy a b ha hb hab => ?_⟩
    have := strictConcaveOn_log_Ioi.concaveOn.2 (show x + t ∈ Ioi (0:ℝ) from ht x hx) (show y + t ∈ Ioi (0:ℝ) from ht y hy) ha hb hab
    simp only [smul_eq_mul] at this ⊢
    rw [show a * x + b * y + t = a * (x + t) + b * (y + t) by linear_combination t * (-hab)]; linarith
  have e : ∀ {c t : ℝ}, 0 < c + t → steep c t = exp (-log (c + t)) := fun hp => by unfold steep; rw [exp_neg, exp_log hp, one_div]
  have cell : ∀ {μ : Measure ℝ}, μ ≠ 0 → (∀ᵐ t ∂μ, ∀ c ∈ S, 0 < c + t) → (∀ c ∈ S, Integrable (steep c) μ) → ConvexOn ℝ S fun c => log (∫ t, steep c t ∂μ) := fun {μ} hμ h0 hi => by
    have := growth_integral_log_convex (μ := μ) (φ := fun c t => -log (c + t)) hS (by filter_upwards [h0] with t ht using pt ht) (fun c hc => (hi c hc).congr (by filter_upwards [h0] with t ht using e (ht c hc))) hμ
    refine this.congr fun c hc => ?_
    simp only
    congr 1; exact integral_congr_ae (by filter_upwards [h0] with t ht using (e (ht c hc)).symm)
  have ne : ∀ {l r : ℝ}, l < r → (volume.restrict (Ioc l r) : Measure ℝ) ≠ 0 := fun hr e => by
    rw [Measure.restrict_eq_zero, Real.volume_Ioc, ENNReal.ofReal_eq_zero] at e; linarith
  have nn : ∀ {l r : ℝ}, (∀ c ∈ S, 0 < c + l) → ∀ᵐ t ∂(volume.restrict (Ioc l r) : Measure ℝ), ∀ c ∈ S, 0 < c + t := fun hl => by
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht c hc
    linarith [hl c hc, ht.1]
  have ii : ∀ {l r : ℝ}, (∀ c ∈ S, 0 < c + l) → l < r → ∀ c ∈ S, Integrable (steep c) (volume.restrict (Ioc l r)) := fun hl hr c hc => (intervalIntegrable_iff_integrableOn_Ioc_of_le hr.le).1 (ii_steep (fine_pos h (hf c hc)).1 (hl c hc) hr.le)
  have l0 : ∀ k, ∀ c ∈ S, 0 < c + D.l k := fun k c hc => (fine_pos h (hf c hc)).2.2.1 k
  have a0 : ∀ j, ∀ c ∈ S, 0 < c + D.a j := fun j c hc => (fine_pos h (hf c hc)).2.2.2 j
  have sm : ∀ {f : ℝ → ℝ} {w : ℝ}, 0 ≤ w → ConvexOn ℝ S f → ConvexOn ℝ S fun c => w * f c := fun hw hf => hf.smul hw
  constructor
  · have p1 : ConvexOn ℝ S fun c => -(∑ i, D.w i * log (c + D.x i)) := by
      have e : (fun c => -(∑ i, D.w i * log (c + D.x i))) = ∑ i, fun c => D.w i * -log (c + D.x i) := by funext c; simp
      rw [e]
      exact Finset.sum_induction _ (fun f => ConvexOn ℝ S f) (fun f g hf hg => hf.add hg) (convexOn_const _ hS) fun i _ => sm (h.w_pos i).le (pt fun c hc => (fine_pos h (hf c hc)).2.1 i (hx i))
    have p2 : ConvexOn ℝ S fun c => ∑ k, D.n k * log (lam (D.l k) (D.r k) c) := by
      have e : (fun c => ∑ k, D.n k * log (lam (D.l k) (D.r k) c)) = ∑ k, fun c => D.n k * log (lam (D.l k) (D.r k) c) := by funext c; simp
      rw [e]
      refine Finset.sum_induction _ (fun f => ConvexOn ℝ S f) (fun f g hf hg => hf.add hg) (convexOn_const _ hS) fun k _ => sm (h.n_pos k).le ?_
      refine (cell (ne (h.l_lt k)) (nn (l0 k)) (ii (l0 k) (h.l_lt k))).congr fun c hc => ?_
      simp only
      rw [← intervalIntegral.integral_of_le (h.l_lt k).le, int_steep (fine_pos h (hf c hc)).1 (l0 k c hc) (h.l_lt k).le]; rfl
    exact p1.add p2
  · obtain ⟨j0⟩ := h.someW
    set μ : Measure ℝ := ∑ j, volume.restrict (Ioc (D.a j) (D.e j)) with hμ
    have i := fun c hc j => ii (a0 j) (h.a_lt j) c hc
    have ne' : μ ≠ 0 := fun e0 => ne (h.a_lt j0) (le_antisymm (e0 ▸ Finset.single_le_sum (f := fun j => (volume.restrict (Ioc (D.a j) (D.e j)) : Measure ℝ)) (fun _ _ => Measure.zero_le _) (Finset.mem_univ j0)) (Measure.zero_le _))
    refine (sm h.N_pos.le (cell ne' (by rw [hμ, ae_finsetSum_measure_iff]; exact fun j _ => nn (a0 j)) fun c hc => (integrable_finsetSum_measure.2 fun j _ => i c hc j))).congr fun c hc => ?_
    simp only [steepD]
    rw [hμ, integral_finsetSum_measure fun j _ => i c hc j]
    congr 2
    exact Finset.sum_congr rfl fun j _ => by rw [← intervalIntegral.integral_of_le (h.a_lt j).le, int_steep (fine_pos h (hf c hc)).1 (a0 j c hc) (h.a_lt j).le]; rfl

/-- **Theorem 6** of growth.rst for `MusaOkumoto` in `σ = 1 / s`: a ceiling of `P` from `a` to `b`; `a` can be 0 where no system was watched from the time 0. -/
theorem growth_steep_ceiling {a b c : ℝ} (hab : a < b) (hf : ∀ c ∈ Icc a b, Fine D c) (hc : c ∈ Icc a b) :
    profile D (steep c) ≤ max (steepC D a + steepD1 D ((a + b) / 2) * ((b - a) / 2)) (steepC D b - steepD1 D ((a + b) / 2) * ((b - a) / 2)) - steepD D ((a + b) / 2) := by
  obtain ⟨c1, c2⟩ := steep_convex h hx (convex_Icc a b) hf
  rw [steep_parts h hx (hf c hc)]
  exact chord_ceiling hab c1 c2 (steep_slopes h hx (hf _ ⟨by linarith, by linarith⟩)).2 hc

end

end Surpyval.GrowthMusaSteep
