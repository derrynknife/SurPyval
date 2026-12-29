import Mathlib

/-!
# The highest value of a parabola on a rectangle

What `docs/proofs/logistic_peaks.rst` says under Theorem 4 in brackets, and what the ceiling of a fit uses of it: the highest value of `g · x + x' J x / 2` on `|x| ≤ h`, `|z| ≤ k` is on an edge, or inside if `J` bends down every way and its top is there.
-/

open Set Filter Topology

namespace Surpyval.LogisticPeaksParabola

/-- `g · (x, z) + (x, z)' J (x, z) / 2`, `J` with `p` and `r` on its diagonal and `q` beside it. -/
noncomputable def par (g1 g2 p q r x z : ℝ) : ℝ := g1 * x + g2 * z + (p * x ^ 2 + 2 * q * (x * z) + r * z ^ 2) / 2

/-- From a point inside a rectangle one gets along any direction to an edge. -/
lemma to_edge {h k x z u v : ℝ} (hx : |x| ≤ h) (hz : |z| ≤ k) (huv : u ≠ 0 ∨ v ≠ 0) : ∃ t : ℝ, |x + t * u| ≤ h ∧ |z + t * v| ≤ k ∧ (|x + t * u| = h ∨ |z + t * v| = k) := by
  -- the largest `t` at which one is still in the rectangle
  set T : Set ℝ := {t | |x + t * u| ≤ h ∧ |z + t * v| ≤ k} ∩ Ici 0 with hT
  have hc : IsClosed T := by
    have c1 : IsClosed {t : ℝ | |x + t * u| ≤ h} := isClosed_le (by fun_prop) (by fun_prop)
    have c2 : IsClosed {t : ℝ | |z + t * v| ≤ k} := isClosed_le (by fun_prop) (by fun_prop)
    exact (c1.inter c2).inter isClosed_Ici
  have hne : T.Nonempty := ⟨0, by simpa using ⟨hx, hz⟩, le_refl (0 : ℝ)⟩
  have hb : BddAbove T := by
    rcases huv with hu | hv
    · refine ⟨2 * h / |u|, fun t ht => ?_⟩
      have h1 := ht.1.1
      have ht0 : 0 ≤ t := ht.2
      rw [le_div_iff₀ (abs_pos.mpr hu)]
      have : |t * u| ≤ |x + t * u| + |x| := by
        have := abs_sub (x + t * u) x
        rwa [add_sub_cancel_left] at this
      rw [abs_mul, abs_of_nonneg ht0] at this
      linarith
    · refine ⟨2 * k / |v|, fun t ht => ?_⟩
      have h1 := ht.1.2
      have ht0 : 0 ≤ t := ht.2
      rw [le_div_iff₀ (abs_pos.mpr hv)]
      have : |t * v| ≤ |z + t * v| + |z| := by
        have := abs_sub (z + t * v) z
        rwa [add_sub_cancel_left] at this
      rw [abs_mul, abs_of_nonneg ht0] at this
      linarith
  have hs := hc.csSup_mem hne hb
  set t := sSup T
  refine ⟨t, hs.1.1, hs.1.2, ?_⟩
  by_contra hcon
  push Not at hcon
  have l1 := lt_of_le_of_ne hs.1.1 hcon.1
  have l2 := lt_of_le_of_ne hs.1.2 hcon.2
  have e1 : ∀ᶠ s in 𝓝 t, |x + s * u| < h := (by fun_prop : Continuous fun s : ℝ => |x + s * u|).continuousAt.eventually (gt_mem_nhds l1)
  have e2 : ∀ᶠ s in 𝓝 t, |z + s * v| < k := (by fun_prop : Continuous fun s : ℝ => |z + s * v|).continuousAt.eventually (gt_mem_nhds l2)
  obtain ⟨s, ⟨s1, s2⟩, s3⟩ := (((e1.and e2).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi t))).exists
  have : s ∈ T := ⟨⟨s1.le, s2.le⟩, hs.2.trans (le_of_lt s3)⟩
  exact absurd (le_csSup hb this) (not_le.mpr s3)

/-- **The highest value of a parabola on a rectangle** (logistic_peaks.rst, under Theorem 4). For every point of the rectangle there is one no lower that is on an edge, or at which the slopes are 0 while `J` bends down every way. So the higher of the values at such points is the highest of all. -/
theorem logisticPeaks_parabola (g1 g2 p q r : ℝ) {h k x z : ℝ} (hx : |x| ≤ h) (hz : |z| ≤ k) :
    ∃ x' z', |x'| ≤ h ∧ |z'| ≤ k ∧ par g1 g2 p q r x z ≤ par g1 g2 p q r x' z' ∧
      (|x'| = h ∨ |z'| = k ∨ (p < 0 ∧ r < 0 ∧ 0 < p * r - q ^ 2 ∧ g1 + p * x' + q * z' = 0 ∧ g2 + q * x' + r * z' = 0)) := by
  have hh : 0 ≤ h := (abs_nonneg _).trans hx
  have hk : 0 ≤ k := (abs_nonneg _).trans hz
  obtain ⟨⟨x', z'⟩, hq, hmax⟩ := (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc (-h) h ×ˢ Icc (-k) k)).exists_isMaxOn ⟨(0, 0), ⟨by linarith, hh⟩, ⟨by linarith, hk⟩⟩
    ((by unfold par; fun_prop : Continuous fun q' : ℝ × ℝ => par g1 g2 p q r q'.1 q'.2).continuousOn)
  have hm : ∀ u v, |u| ≤ h → |v| ≤ k → par g1 g2 p q r u v ≤ par g1 g2 p q r x' z' := fun u v hu hv => isMaxOn_iff.mp hmax (u, v) ⟨abs_le.mp hu, abs_le.mp hv⟩
  have hx' : |x'| ≤ h := abs_le.mpr hq.1
  have hz' : |z'| ≤ k := abs_le.mpr hq.2
  by_cases he : |x'| = h ∨ |z'| = k
  · exact ⟨x', z', hx', hz', hm x z hx hz, he.imp_right Or.inl⟩
  push Not at he
  have l1 := lt_of_le_of_ne hx' he.1
  have l2 := lt_of_le_of_ne hz' he.2
  -- inside, the slopes are 0
  have s1 : g1 + p * x' + q * z' = 0 := by
    have hd : HasDerivAt (fun u => par g1 g2 p q r u z') (g1 + p * x' + q * z') x' := by
      unfold par
      refine ((((hasDerivAt_id x').const_mul g1).add_const (g2 * z')).add (((((hasDerivAt_pow 2 x').const_mul p).add (((hasDerivAt_id x').mul_const z').const_mul (2 * q))).add_const (r * z' ^ 2)).div_const 2)).congr_deriv ?_
      norm_num; ring
    refine IsLocalMax.hasDerivAt_eq_zero (f := fun u => par g1 g2 p q r u z') ?_ hd
    filter_upwards [(continuous_abs.continuousAt (x := x')).eventually (gt_mem_nhds l1)] with u hu using hm u z' (le_of_lt hu) hz'
  have s2 : g2 + q * x' + r * z' = 0 := by
    have hd : HasDerivAt (fun v => par g1 g2 p q r x' v) (g2 + q * x' + r * z') z' := by
      unfold par
      refine ((((hasDerivAt_id z').const_mul g2).const_add (g1 * x')).add ((((((hasDerivAt_id z').const_mul x').const_mul (2 * q)).const_add (p * x' ^ 2)).add ((hasDerivAt_pow 2 z').const_mul r)).div_const 2)).congr_deriv ?_
      norm_num; ring
    refine IsLocalMax.hasDerivAt_eq_zero (f := fun v => par g1 g2 p q r x' v) ?_ hd
    filter_upwards [(continuous_abs.continuousAt (x := z')).eventually (gt_mem_nhds l2)] with v hv using hm x' v hx' (le_of_lt hv)
  by_cases hJ : p < 0 ∧ r < 0 ∧ 0 < p * r - q ^ 2
  · exact ⟨x', z', hx', hz', hm x z hx hz, Or.inr (Or.inr ⟨hJ.1, hJ.2.1, hJ.2.2, s1, s2⟩)⟩
  -- otherwise there is a direction along which it does not bend down
  have hdir : ∃ u v : ℝ, (u ≠ 0 ∨ v ≠ 0) ∧ 0 ≤ p * u ^ 2 + 2 * q * (u * v) + r * v ^ 2 := by
    by_cases hp : p < 0
    · by_cases hr : r < 0
      · refine ⟨q, -p, Or.inr (by linarith), ?_⟩
        have : p * r - q ^ 2 ≤ 0 := not_lt.mp fun h => hJ ⟨hp, hr, h⟩
        nlinarith
      · exact ⟨0, 1, Or.inr one_ne_zero, by linarith [not_lt.mp hr]⟩
    · exact ⟨1, 0, Or.inl one_ne_zero, by linarith [not_lt.mp hp]⟩
  obtain ⟨u, v, huv, hJ'⟩ := hdir
  obtain ⟨t, t1, t2, t3⟩ := to_edge hx' hz' huv
  refine ⟨x' + t * u, z' + t * v, t1, t2, (hm x z hx hz).trans ?_, t3.imp_right Or.inl⟩
  have e : par g1 g2 p q r (x' + t * u) (z' + t * v) = par g1 g2 p q r x' z' + t ^ 2 * (p * u ^ 2 + 2 * q * (u * v) + r * v ^ 2) / 2 := by
    unfold par; linear_combination (t * u) * s1 + (t * v) * s2
  rw [e]
  have := mul_nonneg (sq_nonneg t) hJ'
  linarith

end Surpyval.LogisticPeaksParabola

#print axioms Surpyval.LogisticPeaksParabola.logisticPeaks_parabola
