import Mathlib

/-!
Fact 1 of larger_families.rst (Prekopa 1973), for one variable of integration: the integral over `t` of a function that is
log-concave in `(x, t)` together is log-concave in `x`. The proof is by the lengths of the sets where a function is above a
height: for log-concave functions they are intervals, and the lengths of intervals add.
-/

open Real Set MeasureTheory
open scoped ENNReal

namespace Surpyval.LargerFamiliesPrekopa

/-- A function that is at least 0 and *log-concave*: at a point between two it is at least the weighted geometric mean of its
values there. (It may be 0, where the log is minus infinity.) -/
def LogConcave {E : Type*} [AddCommGroup E] [Module ℝ E] (f : E → ℝ) : Prop :=
  (∀ x, 0 ≤ f x) ∧ ∀ x y : E, ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 → f x ^ a * f y ^ b ≤ f (a • x + b • y)

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

lemma LogConcave.convex_above {f : E → ℝ} (hf : LogConcave f) {c : ℝ} (hc : 0 ≤ c) : Convex ℝ {x | c < f x} := by
  refine convex_iff_forall_pos.2 fun x hx y hy a b ha hb hab => ?_
  have hx' : c < f x := hx
  have hy' : c < f y := hy
  refine lt_of_lt_of_le ?_ (hf.2 x y a b ha hb hab)
  rcases hc.eq_or_lt with rfl | hc
  · exact mul_pos (rpow_pos_of_pos hx' _) (rpow_pos_of_pos hy' _)
  calc c = c ^ a * c ^ b := by rw [← rpow_add hc, hab, rpow_one]
    _ < f x ^ a * f y ^ b := mul_lt_mul'' (rpow_lt_rpow hc.le hx' ha) (rpow_lt_rpow hc.le hy' hb)
        (rpow_nonneg hc.le _) (rpow_nonneg hc.le _)

/-- The length of an interval is that of the stretches between two of its points. -/
lemma length_le {C : Set ℝ} (hC : C.OrdConnected) (hne : C.Nonempty) :
    volume C ≤ ⨆ I : C × C, ENNReal.ofReal ((I.2 : ℝ) - I.1) := by
  obtain ⟨x, hx⟩ := hne
  rw [hC.measurableSet.measure_eq_iSup_isCompact]
  refine iSup_le fun K => iSup_le fun hK => iSup_le fun hKc => ?_
  rcases K.eq_empty_or_nonempty with rfl | hne
  · simp
  refine le_trans ?_ (le_iSup (fun I : C × C => ENNReal.ofReal ((I.2 : ℝ) - I.1))
    (⟨sInf K, hK (hKc.sInf_mem hne)⟩, ⟨sSup K, hK (hKc.sSup_mem hne)⟩))
  rw [← Real.volume_Icc]
  exact measure_mono fun y hy => ⟨csInf_le hKc.bddBelow hy, le_csSup hKc.bddAbove hy⟩

/-- The lengths of two intervals add. -/
lemma length_add {A B S : Set ℝ} (hA : A.OrdConnected) (hB : B.OrdConnected) (hA0 : A.Nonempty) (hB0 : B.Nonempty)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hS : ∀ x ∈ A, ∀ y ∈ B, a * x + b * y ∈ S) :
    ENNReal.ofReal a * volume A + ENNReal.ofReal b * volume B ≤ volume S := by
  refine (add_le_add (mul_le_mul_right (length_le hA hA0) _) (mul_le_mul_right (length_le hB hB0) _)).trans ?_
  haveI := hA0.to_subtype
  haveI := hB0.to_subtype
  rw [ENNReal.mul_iSup, ENNReal.mul_iSup]
  refine ENNReal.iSup_add_iSup_le fun I J => ?_
  obtain ⟨⟨p, hp⟩, ⟨q, hq⟩⟩ := I
  obtain ⟨⟨r, hr⟩, ⟨s, hs⟩⟩ := J
  -- the stretch from `a p + b r` to `a q' + b s'`
  set q' := max p q with hq'
  set s' := max r s with hs'
  have hq'A : q' ∈ A := by rcases max_choice p q with h | h <;> rw [hq', h] <;> assumption
  have hs'B : s' ∈ B := by rcases max_choice r s with h | h <;> rw [hs', h] <;> assumption
  have h1 : p ≤ q' := le_max_left _ _
  have h2 : r ≤ s' := le_max_left _ _
  have hsub : Icc (a * p + b * r) (a * q' + b * s') ⊆ S := by
    intro z hz
    obtain ⟨θ, h0, h1', e⟩ : ∃ θ : ℝ, 0 ≤ θ ∧ θ ≤ 1 ∧ z = a * p + b * r + θ * (a * q' + b * s' - (a * p + b * r)) := by
      rcases (hz.1.trans hz.2).eq_or_lt with h | h
      · exact ⟨0, le_rfl, zero_le_one, by linarith [hz.1, hz.2]⟩
      · refine ⟨(z - (a * p + b * r)) / (a * q' + b * s' - (a * p + b * r)), div_nonneg (by linarith [hz.1]) (by linarith),
          (div_le_one (by linarith)).2 (by linarith [hz.2]), ?_⟩
        rw [div_mul_cancel₀ _ (by linarith)]; ring
    have hx : p + θ * (q' - p) ∈ A := hA.out hp hq'A ⟨by nlinarith, by nlinarith⟩
    have hy : r + θ * (s' - r) ∈ B := hB.out hr hs'B ⟨by nlinarith, by nlinarith⟩
    have := hS _ hx _ hy
    rwa [show a * (p + θ * (q' - p)) + b * (r + θ * (s' - r)) = z by rw [e]; ring] at this
  calc ENNReal.ofReal a * ENNReal.ofReal (q - p) + ENNReal.ofReal b * ENNReal.ofReal (s - r)
      ≤ ENNReal.ofReal a * ENNReal.ofReal (q' - p) + ENNReal.ofReal b * ENNReal.ofReal (s' - r) := by
        gcongr
        · exact le_max_right _ _
        · exact le_max_right _ _
    _ = ENNReal.ofReal (a * q' + b * s' - (a * p + b * r)) := by
        rw [← ENNReal.ofReal_mul ha.le, ← ENNReal.ofReal_mul hb.le,
          ← ENNReal.ofReal_add (mul_nonneg ha.le (by linarith)) (mul_nonneg hb.le (by linarith))]
        congr 1; ring
    _ = volume (Icc (a * p + b * r) (a * q' + b * s')) := by rw [Real.volume_Icc]
    _ ≤ volume S := measure_mono hsub

lemma measurable_length (f : ℝ → ℝ) : Measurable fun s : ℝ => volume {x | s < f x} :=
  Antitone.measurable fun _ _ h => measure_mono fun _ hx => lt_of_le_of_lt h hx

/-- **Fact 1** of larger_families.rst for three functions of one variable (Prekopa and Leindler): if `h` is at `a x + b y` at least
the weighted geometric mean of `f x` and `g y`, its integral is at least that of theirs. Here `f` and `g` are log-concave. -/
theorem families_prekopa_line {f g h : ℝ → ℝ} (hf : LogConcave f) (hg : LogConcave g) (hh : ∀ x, 0 ≤ h x)
    (hfb : BddAbove (range f)) (hgb : BddAbove (range g)) (hfi : Integrable f) (hgi : Integrable g) (hhi : Integrable h)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (H : ∀ x y, f x ^ a * g y ^ b ≤ h (a * x + b * y)) :
    (∫ x, f x) ^ a * (∫ x, g x) ^ b ≤ ∫ x, h x := by
  have hIf : 0 ≤ ∫ x, f x := integral_nonneg hf.1
  have hIg : 0 ≤ ∫ x, g x := integral_nonneg hg.1
  have hIh : 0 ≤ ∫ x, h x := integral_nonneg hh
  rcases hIf.eq_or_lt with h0 | hIf'
  · rw [← h0, zero_rpow ha.ne', zero_mul]; exact hIh
  rcases hIg.eq_or_lt with h0 | hIg'
  · rw [← h0, zero_rpow hb.ne', mul_zero]; exact hIh
  have top : ∀ {k : ℝ → ℝ}, LogConcave k → BddAbove (range k) → 0 < ∫ x, k x → 0 < ⨆ x, k x := by
    intro k hk hkb hI
    by_contra! hneg
    have : ∀ x, k x = 0 := fun x => le_antisymm ((le_ciSup hkb x).trans hneg) (hk.1 x)
    simp [this] at hI
  set Mf := ⨆ x, f x
  set Mg := ⨆ x, g x
  have hMf : 0 < Mf := top hf hfb hIf'
  have hMg : 0 < Mg := top hg hgb hIg'
  set M := Mf ^ a * Mg ^ b
  have hM : 0 < M := mul_pos (rpow_pos_of_pos hMf _) (rpow_pos_of_pos hMg _)
  -- at every height the lengths add
  have len : ∀ s ∈ Ioi (0 : ℝ), ENNReal.ofReal a * volume {x | s < f x / Mf} + ENNReal.ofReal b * volume {x | s < g x / Mg}
      ≤ volume {x | s < h x / M} := by
    intro s hs
    have hs : 0 < s := hs
    have e : ∀ {k : ℝ → ℝ} {m : ℝ}, 0 < m → {x | s < k x / m} = {x | s * m < k x} := by
      intro k m hm; ext x; exact lt_div_iff₀ hm
    rw [e hMf, e hMg, e hM]
    rcases lt_or_ge s 1 with h1 | h1
    · have ne : ∀ {k : ℝ → ℝ}, 0 < (⨆ x, k x) → {x | s * (⨆ x, k x) < k x}.Nonempty := by
        intro k hk
        obtain ⟨x, hx⟩ := exists_lt_of_lt_ciSup (show s * (⨆ x, k x) < ⨆ x, k x by nlinarith)
        exact ⟨x, hx⟩
      refine length_add (hf.convex_above (by positivity)).ordConnected (hg.convex_above (by positivity)).ordConnected
        (ne hMf) (ne hMg) ha hb fun x hx y hy => ?_
      have hx : s * Mf < f x := hx
      have hy : s * Mg < g y := hy
      refine lt_of_lt_of_le ?_ (H x y)
      calc s * M = (s * Mf) ^ a * (s * Mg) ^ b := by
            rw [mul_rpow hs.le hMf.le, mul_rpow hs.le hMg.le]
            have : s ^ a * s ^ b = s := by rw [← rpow_add hs, hab, rpow_one]
            linear_combination -(Mf ^ a * Mg ^ b) * this
        _ < _ := mul_lt_mul'' (rpow_lt_rpow (by positivity) hx ha) (rpow_lt_rpow (by positivity) hy hb) (by positivity)
            (by positivity)
    · have em : ∀ {k : ℝ → ℝ}, BddAbove (range k) → 0 < (⨆ x, k x) → {x | s * (⨆ x, k x) < k x} = ∅ := by
        intro k hkb hk
        ext x
        simp only [mem_setOf_eq, mem_empty_iff_false, iff_false, not_lt]
        have := le_ciSup hkb x
        nlinarith
      rw [em hfb hMf, em hgb hMg]; simp
  have cake : ∀ {k : ℝ → ℝ} {m : ℝ}, (∀ x, 0 ≤ k x) → Integrable k → 0 < m →
      ENNReal.ofReal ((∫ x, k x) / m) = ∫⁻ s in Ioi 0, volume {x | s < k x / m} := by
    intro k m hk hki hm
    rw [← lintegral_eq_lintegral_meas_lt volume (.of_forall fun x => div_nonneg (hk x) hm.le) (hki.div_const m).aemeasurable,
      ← ofReal_integral_eq_lintegral_ofReal (hki.div_const m) (.of_forall fun x => div_nonneg (hk x) hm.le), integral_div]
  have hsum : a * ((∫ x, f x) / Mf) + b * ((∫ x, g x) / Mg) ≤ (∫ x, h x) / M := by
    rw [← ENNReal.ofReal_le_ofReal_iff (by positivity), ENNReal.ofReal_add (by positivity) (by positivity),
      ENNReal.ofReal_mul ha.le, ENNReal.ofReal_mul hb.le, cake hf.1 hfi hMf, cake hg.1 hgi hMg, cake hh hhi hM,
      ← lintegral_const_mul _ (measurable_length _), ← lintegral_const_mul _ (measurable_length _),
      ← lintegral_add_left ((measurable_length _).const_mul _)]
    exact setLIntegral_mono (measurable_length _) len
  have hgm := (geom_mean_le_arith_mean2_weighted ha.le hb.le (div_nonneg hIf hMf.le) (div_nonneg hIg hMg.le) hab).trans hsum
  rw [div_rpow hIf hMf.le, div_rpow hIg hMg.le, div_mul_div_comm] at hgm
  exact (div_le_div_iff_of_pos_right hM).1 hgm

/-- **Fact 1** of larger_families.rst (Prekopa 1973), for one variable of integration: if `F (x, t)` is log-concave in both
together, then its integral over `t` is log-concave in `x`. (At each `x` it is to be bounded, and to have an integral.) -/
theorem families_prekopa {F : E × ℝ → ℝ} (hF : LogConcave F) (hb : ∀ x, BddAbove (range fun t => F (x, t)))
    (hi : ∀ x, Integrable fun t => F (x, t)) : LogConcave fun x => ∫ t, F (x, t) := by
  have slice : ∀ x, LogConcave fun t => F (x, t) := fun x =>
    ⟨fun t => hF.1 _, fun s t a b ha hb hab => by
      have := hF.2 (x, s) (x, t) a b ha hb hab
      rwa [Prod.smul_mk, Prod.smul_mk, Prod.mk_add_mk, ← add_smul, hab, one_smul] at this⟩
  refine ⟨fun x => integral_nonneg fun t => hF.1 _, fun x y a b ha hb' hab => ?_⟩
  refine families_prekopa_line (slice x) (slice y) (fun t => hF.1 _) (hb x) (hb y) (hi x) (hi y) (hi _) ha hb' hab
    fun s t => ?_
  exact hF.2 (x, s) (y, t) a b ha hb' hab

end Surpyval.LargerFamiliesPrekopa

#print axioms Surpyval.LargerFamiliesPrekopa.families_prekopa_line
#print axioms Surpyval.LargerFamiliesPrekopa.families_prekopa
