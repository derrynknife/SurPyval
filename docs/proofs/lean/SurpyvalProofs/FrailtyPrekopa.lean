import Mathlib

/-!
# The inequality of Prékopa and Leindler on the line

What Theorems 7 and 15 of `docs/proofs/frailty.rst` take from Brascamp and Lieb (1976): a log-concave
function with a variable integrated out is log-concave in the others. It rests on this inequality for
functions of one variable, shown here by the map that carries the mass of `f` to that of `g`.
-/

open MeasureTheory Real Set Filter Topology

namespace Surpyval.FrailtyPrekopa

/-- The mass of `f` in `I` up to `x`. -/
noncomputable def upTo (f : ℝ → ℝ) (I : Set ℝ) (x : ℝ) : ℝ := ∫ t in I ∩ Iic x, f t

section
variable {f : ℝ → ℝ} {I : Set ℝ}

lemma upTo_sub (hI : I.OrdConnected) (hi : IntegrableOn f I) {x y : ℝ} (hx : x ∈ I)
    (hy : y ∈ I) (hxy : x ≤ y) : upTo f I y - upTo f I x = ∫ t in x..y, f t := by
  rw [intervalIntegral.integral_of_le hxy, upTo, upTo, sub_eq_iff_eq_add, add_comm,
    ← setIntegral_union ?_ measurableSet_Ioc (hi.mono_set inter_subset_left)
      (hi.mono_set (Ioc_subset_Icc_self.trans (hI.out hx hy)))]
  · congr 2
    ext t
    constructor
    · rintro ⟨h1, h2⟩
      rcases le_or_gt t x with h | h
      · exact Or.inl ⟨h1, h⟩
      · exact Or.inr ⟨h, h2⟩
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
      · exact ⟨h1, le_trans h2 hxy⟩
      · exact ⟨hI.out hx hy ⟨h1.le, h2⟩, h2⟩
  · rw [Set.disjoint_left]; rintro t ⟨-, h1⟩ ⟨h2, -⟩; exact absurd h1 (not_le.mpr h2)

lemma upTo_hasDerivAt (hI : I.OrdConnected) (ho : IsOpen I) (hi : IntegrableOn f I)
    (hc : ContinuousOn f I) {x : ℝ} (hx : x ∈ I) : HasDerivAt (upTo f I) (f x) x := by
  have hn : I ∈ 𝓝 x := ho.mem_nhds hx
  have h1 : HasDerivAt (fun y => ∫ t in x..y, f t) (f x) x :=
    intervalIntegral.integral_hasDerivAt_right (by simp)
      (hc.stronglyMeasurableAtFilter ho x hx) (hc.continuousAt hn)
  refine ((h1.const_add (upTo f I x))).congr_of_eventuallyEq ?_
  filter_upwards [hn] with y hy
  rcases le_total x y with h | h
  · rw [← upTo_sub hI hi hx hy h]; ring
  · rw [intervalIntegral.integral_symm, ← upTo_sub hI hi hy hx h]; ring

lemma upTo_strictMonoOn (hI : I.OrdConnected) (hi : IntegrableOn f I)
    (hc : ContinuousOn f I) (hp : ∀ x ∈ I, 0 < f x) : StrictMonoOn (upTo f I) I := by
  intro x hx y hy hxy
  rw [← sub_pos, upTo_sub hI hi hx hy hxy.le]
  have hs : Icc x y ⊆ I := hI.out hx hy
  exact intervalIntegral.intervalIntegral_pos_of_pos_on
    ((hc.mono hs).intervalIntegrable_of_Icc hxy.le) (fun t ht => hp t (hs (Ioo_subset_Icc_self ht))) hxy

/-- The mass up to a point takes every value between 0 and the whole. -/
lemma upTo_surj (hI : I.OrdConnected) (ho : IsOpen I) (hne : I.Nonempty) (hi : IntegrableOn f I)
    (hc : ContinuousOn f I) (hp : ∀ x ∈ I, 0 < f x) :
    upTo f I '' I = Ioo 0 (∫ t in I, f t) := by
  have hnn : ∀ t ∈ I, 0 ≤ f t := fun t ht => (hp t ht).le
  have hmono := upTo_strictMonoOn hI hi hc hp
  have inside : ∀ x ∈ I, upTo f I x ∈ Ioo 0 (∫ t in I, f t) := by
    intro x hx
    obtain ⟨l, hl, hl'⟩ : ∃ l ∈ I, l < x := by
      obtain ⟨ε, hε, h⟩ := Metric.isOpen_iff.mp ho x hx
      exact ⟨x - ε / 2, h (by rw [Metric.mem_ball, dist_eq]; rw [abs_lt]; constructor <;> linarith), by linarith⟩
    obtain ⟨r, hr, hr'⟩ : ∃ r ∈ I, x < r := by
      obtain ⟨ε, hε, h⟩ := Metric.isOpen_iff.mp ho x hx
      exact ⟨x + ε / 2, h (by rw [Metric.mem_ball, dist_eq]; rw [abs_lt]; constructor <;> linarith), by linarith⟩
    constructor
    · refine lt_of_le_of_lt ?_ (hmono hl hx hl')
      exact setIntegral_nonneg (ho.measurableSet.inter measurableSet_Iic) fun t ht => hnn t ht.1
    · refine lt_of_lt_of_le (hmono hx hr hr') ?_
      exact setIntegral_mono_set hi ((ae_restrict_mem ho.measurableSet).mono hnn)
        (ae_of_all _ fun t ht => ht.1)
  refine Subset.antisymm (image_subset_iff.mpr inside) ?_
  -- on the whole line, with 0 outside `I`
  set F := I.indicator f
  have hF : Integrable F := (integrable_indicator_iff ho.measurableSet).mpr hi
  have e (x : ℝ) : ∫ t in Iic x, F t = upTo f I x := by
    rw [setIntegral_indicator ho.measurableSet, inter_comm, upTo]
  have hcont : Continuous fun x => ∫ t in Iic x, F t := by
    have : (fun x => ∫ t in Iic x, F t) = fun x => (∫ t in Iic 0, F t) + ∫ t in (0 : ℝ)..x, F t := by
      ext x; rw [← intervalIntegral.integral_Iic_sub_Iic hF.integrableOn hF.integrableOn]; ring
    rw [this]
    exact continuous_const.add (intervalIntegral.continuous_primitive (fun a b => hF.intervalIntegrable) 0)
  have top : Tendsto (fun x => ∫ t in Iic x, F t) atTop (𝓝 (∫ t in I, f t)) := by
    rw [← integral_indicator ho.measurableSet]
    exact (aecover_Iic tendsto_id).integral_tendsto_of_countably_generated hF
  have bot : Tendsto (fun x => ∫ t in Iic x, F t) atBot (𝓝 0) := by
    have h1 : Tendsto (fun x => ∫ t in Ioi x, F t) atBot (𝓝 (∫ t, F t)) :=
      (aecover_Ioi tendsto_id).integral_tendsto_of_countably_generated hF
    have h2 := (tendsto_const_nhds (x := ∫ t, F t)).sub h1
    rw [sub_self] at h2
    refine h2.congr fun x => ?_
    rw [← intervalIntegral.integral_Iic_add_Ioi hF.integrableOn hF.integrableOn (b := x)]; ring
  rintro y ⟨hy0, hy1⟩
  obtain ⟨x, hx⟩ := mem_range_of_exists_le_of_exists_ge hcont
    ((bot.eventually (gt_mem_nhds hy0)).exists.imp fun _ h => h.le)
    ((top.eventually (lt_mem_nhds hy1)).exists.imp fun _ h => h.le)
  have hx : upTo f I x = y := by rw [← e]; exact hx
  by_cases hxI : x ∈ I
  · exact ⟨x, hxI, hx⟩
  · exfalso
    obtain ⟨x₀, hx₀⟩ := hne
    rcases lt_trichotomy x x₀ with h | h | h
    · have : I ∩ Iic x = ∅ := by
        refine eq_empty_of_forall_notMem fun t ht => hxI (hI.out ht.1 hx₀ ⟨ht.2, h.le⟩)
      rw [upTo, this, setIntegral_empty] at hx; linarith
    · exact hxI (h ▸ hx₀)
    · have : I ∩ Iic x = I := inter_eq_left.mpr fun t ht => by
        by_contra hn
        exact hxI (hI.out hx₀ ht ⟨h.le, (not_le.mp hn).le⟩)
      rw [upTo, this] at hx; linarith

/-- The map that carries the share of the mass of `f` below a point to that of `g`. -/
lemma transport {g : ℝ → ℝ} {J : Set ℝ} (hI : I.OrdConnected) (oI : IsOpen I) (nI : I.Nonempty)
    (iI : IntegrableOn f I) (cI : ContinuousOn f I) (pI : ∀ x ∈ I, 0 < f x)
    (hJ : J.OrdConnected) (oJ : IsOpen J) (nJ : J.Nonempty) (iJ : IntegrableOn g J)
    (cJ : ContinuousOn g J) (pJ : ∀ x ∈ J, 0 < g x) :
    0 < (∫ t in I, f t) ∧ 0 < (∫ t in J, g t) ∧ ∃ T : ℝ → ℝ, ∀ x ∈ I, T x ∈ J ∧
      HasDerivAt T (f x * (∫ t in J, g t) / (∫ t in I, f t) / g (T x)) x := by
  set A := ∫ t in I, f t
  set B := ∫ t in J, g t
  have sI := upTo_surj hI oI nI iI cI pI
  have sJ := upTo_surj hJ oJ nJ iJ cJ pJ
  have hA : 0 < A := by
    obtain ⟨x, hx⟩ := nI
    have := sI ▸ mem_image_of_mem (upTo f I) hx
    exact this.1.trans this.2
  have hB : 0 < B := by
    obtain ⟨x, hx⟩ := nJ
    have := sJ ▸ mem_image_of_mem (upTo g J) hx
    exact this.1.trans this.2
  have mI := upTo_strictMonoOn hI iI cI pI
  have mJ := upTo_strictMonoOn hJ iJ cJ pJ
  have ex : ∀ x ∈ I, ∃ z ∈ J, upTo g J z = upTo f I x * B / A := by
    intro x hx
    have h1 : upTo f I x ∈ Ioo 0 A := sI ▸ mem_image_of_mem (upTo f I) hx
    have : upTo f I x * B / A ∈ upTo g J '' J := by
      rw [sJ]
      refine ⟨by have := h1.1; positivity, ?_⟩
      rw [div_lt_iff₀ hA]; have := h1.2; nlinarith
    exact this
  choose! T hTJ hT using ex
  refine ⟨hA, hB, T, fun x hx => ⟨hTJ x hx, ?_⟩⟩
  have mT : StrictMonoOn T I := by
    intro x hx y hy hxy
    rw [← mJ.lt_iff_lt (hTJ x hx) (hTJ y hy), hT x hx, hT y hy]
    have := mI hx hy hxy
    gcongr
  have imT : T '' I = J := by
    refine Subset.antisymm (image_subset_iff.mpr hTJ) fun z hz => ?_
    have h1 : upTo g J z ∈ Ioo 0 B := sJ ▸ mem_image_of_mem (upTo g J) hz
    have : upTo g J z * A / B ∈ upTo f I '' I := by
      rw [sI]
      refine ⟨by have := h1.1; positivity, ?_⟩
      rw [div_lt_iff₀ hB]; have := h1.2; nlinarith
    obtain ⟨x, hx, he⟩ := this
    refine ⟨x, hx, mJ.injOn (hTJ x hx) hz ?_⟩
    rw [hT x hx, he]; field_simp
  have cT : ContinuousAt T x := by
    refine continuousAt_of_monotoneOn_of_image_mem_nhds mT.monotoneOn (oI.mem_nhds hx) ?_
    rw [imT]; exact oJ.mem_nhds (hTJ x hx)
  -- `T` undoes the mass of `g`, near `x`
  have hG := upTo_hasDerivAt hJ oJ iJ cJ (hTJ x hx)
  have hFd := ((upTo_hasDerivAt hI oI iI cI hx).mul_const B).div_const A
  have gp := pJ _ (hTJ x hx)
  have hloc : ∀ᶠ y in 𝓝 x, upTo g J (T y) = upTo f I y * B / A := by
    filter_upwards [oI.mem_nhds hx] with y hy using hT y hy
  rw [hasDerivAt_iff_tendsto_slope]
  have s1 := (hasDerivAt_iff_tendsto_slope.mp hG)
  have hne : Tendsto T (𝓝[≠] x) (𝓝[≠] (T x)) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨cT.tendsto.mono_left nhdsWithin_le_nhds, ?_⟩
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (oI.mem_nhds hx)] with y hy hyI h
    exact hy (mT.injOn hyI hx h)
  have s2 := s1.comp hne
  have s3 := (hasDerivAt_iff_tendsto_slope.mp hFd).div s2 gp.ne'
  refine s3.congr' ?_
  filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (oI.mem_nhds hx)] with y hy hyI
  have hy : y ≠ x := hy
  have h1 : T y - T x ≠ 0 := sub_ne_zero.mpr fun h => hy (mT.injOn hyI hx h)
  have h2 : y - x ≠ 0 := sub_ne_zero.mpr hy
  have h3 : upTo f I y * B / A - upTo f I x * B / A ≠ 0 := by
    rw [← hT y hyI, ← hT x hx]
    exact sub_ne_zero.mpr fun h => h1 (by rw [mJ.injOn (hTJ y hyI) (hTJ x hx) h, sub_self])
  have h4 : upTo f I y - upTo f I x ≠ 0 := fun h => h3 (by rw [sub_eq_zero.mp h, sub_self])
  have e4 : upTo f I y * B / A - upTo f I x * B / A = (upTo f I y - upTo f I x) * (B / A) := by ring
  simp only [Pi.div_apply, Function.comp, slope_def_field, hT y hyI, hT x hx, e4]
  have h5 : B / A ≠ 0 := by positivity
  field_simp

/-- **The inequality of Prékopa and Leindler** on the line, for `f` and `g` that are continuous and
above 0 on open intervals `I` and `J`: where `h` at every mean of a point of `I` and one of `J` is at
least the geometric mean, so is its integral. And if it is more at every such mean, so is the
integral. -/
theorem prekopa_leindler {g h : ℝ → ℝ} {J : Set ℝ} (hI : I.OrdConnected) (oI : IsOpen I)
    (nI : I.Nonempty) (iI : IntegrableOn f I) (cI : ContinuousOn f I) (pI : ∀ x ∈ I, 0 < f x)
    (hJ : J.OrdConnected) (oJ : IsOpen J) (nJ : J.Nonempty) (iJ : IntegrableOn g J)
    (cJ : ContinuousOn g J) (pJ : ∀ x ∈ J, 0 < g x) (ih : Integrable h) (ph : ∀ x, 0 ≤ h x) {a b : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1)
    (H : ∀ x ∈ I, ∀ y ∈ J, f x ^ a * g y ^ b ≤ h (a * x + b * y)) :
    (∫ t in I, f t) ^ a * (∫ t in J, g t) ^ b ≤ ∫ t, h t ∧
      ((∀ x ∈ I, ∀ y ∈ J, f x ^ a * g y ^ b < h (a * x + b * y)) →
        (∫ t in I, f t) ^ a * (∫ t in J, g t) ^ b < ∫ t, h t) := by
  obtain ⟨hA, hB, T, hT⟩ := transport hI oI nI iI cI pI hJ oJ nJ iJ cJ pJ
  set A := ∫ t in I, f t
  set B := ∫ t in J, g t
  set T' : ℝ → ℝ := fun x => f x * B / A / g (T x)
  have pT : ∀ x ∈ I, 0 < T' x := fun x hx => by
    have := pI x hx; have := pJ _ (hT x hx).1; positivity
  set z : ℝ → ℝ := fun x => a * x + b * T x
  have dz : ∀ x ∈ I, HasDerivAt z (a + b * T' x) x := fun x hx =>
    (((hasDerivAt_id' x).const_mul a).add ((hT x hx).2.const_mul b)).congr_deriv (by
      rw [mul_one])
  have mz : StrictMonoOn z I := by
    refine strictMonoOn_of_deriv_pos (convex_iff_ordConnected.mpr hI)
      (fun x hx => (dz x hx).continuousAt.continuousWithinAt) fun x hx => ?_
    have hx := interior_subset hx
    rw [(dz x hx).deriv]; have := pT x hx; positivity
  have ch := integral_image_eq_integral_abs_deriv_smul oI.measurableSet
    (fun x hx => (dz x hx).hasDerivWithinAt) mz.injOn h
  have chi := (integrableOn_image_iff_integrableOn_abs_deriv_smul oI.measurableSet
    (fun x hx => (dz x hx).hasDerivWithinAt) mz.injOn h).mp ih.integrableOn
  -- at each `x`
  have pt : ∀ x ∈ I, f x * (B / A) ^ b ≤ f x ^ a * g (T x) ^ b * (a + b * T' x) := by
    intro x hx
    have fx := pI x hx
    have gx := pJ _ (hT x hx).1
    have tx := pT x hx
    have am := geom_mean_le_arith_mean2_weighted ha.le hb.le zero_le_one tx.le hab
    rw [one_rpow, one_mul, mul_one] at am
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left am (by positivity))
    have : T' x = f x * (B / A) / g (T x) := by simp only [T']; ring
    rw [this, div_rpow (by positivity) gx.le, mul_rpow fx.le (by positivity)]
    have e : f x = f x ^ a * f x ^ b := by rw [← rpow_add fx, hab, rpow_one]
    have := rpow_pos_of_pos gx b
    nth_rewrite 1 [e]; field_simp
  have lhs : ∫ x in I, f x * (B / A) ^ b = A ^ a * B ^ b := by
    rw [integral_mul_const, div_rpow hB.le hA.le]
    have e : A = A ^ a * A ^ b := by rw [← rpow_add hA, hab, rpow_one]
    have := rpow_pos_of_pos hA b
    change A * _ = _
    nth_rewrite 1 [e]; field_simp
  have le1 : ∫ t in z '' I, h t ≤ ∫ t, h t :=
    setIntegral_le_integral ih (ae_of_all _ ph)
  have pw (x : ℝ) (hx : x ∈ I) : |a + b * T' x| = a + b * T' x :=
    abs_of_pos (by have := pT x hx; positivity)
  constructor
  · refine le_trans ?_ le1
    rw [ch, ← lhs]
    refine setIntegral_mono_on (iI.mul_const _) chi oI.measurableSet fun x hx => ?_
    rw [pw x hx, smul_eq_mul, mul_comm (a + b * T' x)]
    refine (pt x hx).trans (mul_le_mul_of_nonneg_right (H x hx _ (hT x hx).1) ?_)
    have := pT x hx; positivity
  · intro Hs
    refine lt_of_lt_of_le ?_ le1
    rw [ch, ← lhs, ← sub_pos, ← integral_sub chi (iI.mul_const _)]
    have pos : ∀ x ∈ I, 0 < |a + b * T' x| • h (z x) - f x * (B / A) ^ b := fun x hx => by
      rw [pw x hx, smul_eq_mul, mul_comm (a + b * T' x), sub_pos]
      refine (pt x hx).trans_lt (mul_lt_mul_of_pos_right (Hs x hx _ (hT x hx).1) ?_)
      have := pT x hx; positivity
    rw [setIntegral_pos_iff_support_of_nonneg_ae
      ((ae_restrict_mem oI.measurableSet).mono fun x hx => (pos x hx).le) (chi.sub (iI.mul_const _))]
    refine lt_of_lt_of_le (oI.measure_pos volume nI) (measure_mono fun x hx => ⟨(pos x hx).ne', hx⟩)

#print axioms prekopa_leindler

end

end Surpyval.FrailtyPrekopa
