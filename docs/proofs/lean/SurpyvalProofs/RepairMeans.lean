import SurpyvalProofs.RepairAges

/-!
# Imperfect repair: what moves which way (`docs/proofs/repair.rst`, Lemma 6)

In a row the age `t` has the density `t ^ (b - 1)`, over its integral `mass`, on `[v, u]`, `u = v + x`. `mean` is the mean of a function under it.
-/

open Real MeasureTheory intervalIntegral Set

namespace Surpyval.RepairMeans

open RepairAges

/-- The integral of the density. -/
noncomputable def mass (v u b : ℝ) : ℝ := ∫ t in v..u, t ^ (b - 1)

/-- The mean of `f` over a row that runs from the age `v` to `u`. -/
noncomputable def mean (f : ℝ → ℝ) (v u b : ℝ) : ℝ := (∫ t in v..u, f t * t ^ (b - 1)) / mass v u b

variable {f : ℝ → ℝ} {v u w b c : ℝ}

lemma mass_there (v u : ℝ) (hb : 0 < b) : IntervalIntegrable (fun t => t ^ (b - 1)) volume v u :=
  intervalIntegrable_rpow' (by linarith)

lemma mass_pos (hv : 0 ≤ v) (hvu : v < u) (hb : 0 < b) : 0 < mass v u b := by
  rw [mass, integral_rpow (Or.inl (by linarith)), sub_add_cancel]
  exact div_pos (sub_pos.2 (rpow_lt_rpow hv hvu hb)) hb

/-- `f` falls over the ages of a row, but for the first of them, where it can be without limit (`log (T / t)` at 0), and has a mean at every
shape. -/
structure Falls (f : ℝ → ℝ) (v u : ℝ) : Prop where
  anti : AntitoneOn f (Ioc v u)
  there : ∀ b : ℝ, 0 < b → IntervalIntegrable (fun t => f t * t ^ (b - 1)) volume v u

/-- A function that falls, and is a number at the start, has a mean at every shape. -/
lemma Falls.of_antitone (hf : AntitoneOn f (Icc v u)) (hvu : v ≤ u) : Falls f v u := by
  refine ⟨hf.mono Ioc_subset_Icc_self, fun b hb => (intervalIntegrable_iff_integrableOn_Ioc_of_le hvu).2 ?_⟩
  have h2 := (intervalIntegrable_iff_integrableOn_Ioc_of_le hvu).1 (mass_there v u hb)
  refine Integrable.bdd_mul (c := max |f v| |f u|) h2 ?_ ?_
  · exact (aemeasurable_restrict_of_antitoneOn measurableSet_Ioc (hf.mono Ioc_subset_Icc_self)).aestronglyMeasurable
  · filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht
    have ht' := Ioc_subset_Icc_self ht
    have h3 := hf (left_mem_Icc.2 hvu) ht' ht'.1
    have h4 := hf ht' (right_mem_Icc.2 hvu) ht'.2
    exact abs_le_max_abs_abs h4 h3 |>.trans (by rw [max_comm])

/-- The log of a time over the age, from any age, 0 too. -/
lemma Falls.of_log (T : ℝ) (hv : 0 ≤ v) (hvu : v ≤ u) (hT : 0 < T) : Falls (fun t => log (T / t)) v u := by
  refine ⟨fun s hs t ht hst => ?_, fun b hb => (intervalIntegrable_iff_integrableOn_Ioc_of_le hvu).2 ?_⟩
  · have hs0 := hv.trans_lt hs.1
    exact log_le_log (div_pos hT (hs0.trans_le hst)) (div_le_div_of_nonneg_left hT.le hs0 hst)
  · -- `|log (T / t)|` is at most a number and a small power of `1 / t`
    have h1 := (intervalIntegrable_iff_integrableOn_Ioc_of_le hvu).1 (mass_there v u (half_pos hb))
    have h2 := (intervalIntegrable_iff_integrableOn_Ioc_of_le hvu).1 (mass_there v u hb)
    have h3 := (intervalIntegrable_iff_integrableOn_Ioc_of_le hvu).1 (mass_there v u (show 0 < b + b / 2 by linarith))
    refine Integrable.mono' (g := fun t => |log T| * t ^ (b - 1) + (2 / b * t ^ (b / 2 - 1) + 2 / b * t ^ (b + b / 2 - 1)))
      ((h2.const_mul _).add ((h1.const_mul _).add (h3.const_mul _))) ?_ ?_
    · exact (((measurable_const.div measurable_id).log).mul (measurable_id.pow_const _)).aestronglyMeasurable
    · filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht
      have ht0 := hv.trans_lt ht.1
      have hp := rpow_pos_of_pos ht0 (b - 1)
      have hb2 : 0 < b / 2 := by linarith
      have h4 : |log t| ≤ 2 / b * t ^ (-(b / 2)) + 2 / b * t ^ (b / 2) := by
        have h5 := log_le_rpow_div ht0.le hb2
        have h6 := log_le_rpow_div (inv_nonneg.2 ht0.le) hb2
        rw [log_inv, inv_rpow ht0.le, ← rpow_neg ht0.le] at h6
        have e : ∀ y : ℝ, y / (b / 2) = 2 / b * y := fun y => by field_simp
        rw [e] at h5 h6
        have h7 := rpow_pos_of_pos ht0 (b / 2)
        have h8 := rpow_pos_of_pos ht0 (-(b / 2))
        have h9 : 0 < 2 / b := by positivity
        exact abs_le.2 ⟨by nlinarith [mul_pos h9 h7, mul_pos h9 h8], by nlinarith [mul_pos h9 h7, mul_pos h9 h8]⟩
      rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hp, log_div hT.ne' ht0.ne']
      have h5 : |log T - log t| ≤ |log T| + |log t| := abs_sub _ _
      have e1 : t ^ (b / 2 - 1) = t ^ (-(b / 2)) * t ^ (b - 1) := by rw [← rpow_add ht0]; congr 1; ring
      have e2 : t ^ (b + b / 2 - 1) = t ^ (b / 2) * t ^ (b - 1) := by rw [← rpow_add ht0]; congr 1; ring
      rw [e1, e2]
      calc _ ≤ (|log T| + (2 / b * t ^ (-(b / 2)) + 2 / b * t ^ (b / 2))) * t ^ (b - 1) :=
            mul_le_mul_of_nonneg_right (by linarith) hp.le
        _ = _ := by ring

lemma Falls.mono {v' u' : ℝ} (hf : Falls f v u) (h1 : v ≤ v') (h2 : v' ≤ u') (h3 : u' ≤ u) : Falls f v' u' :=
  ⟨hf.anti.mono (Ioc_subset_Ioc h1 h3), fun b hb => (hf.there b hb).mono_set (by
    rw [uIcc_of_le h2, uIcc_of_le (h1.trans (h2.trans h3))]; exact Icc_subset_Icc h1 h3)⟩

/-- The mean is at least the value at the end, and at most any number that `f` does not pass. -/
lemma mean_mem (hf : Falls f v u) (hv : 0 ≤ v) (hvu : v < u) (hb : 0 < b) :
    f u ≤ mean f v u b ∧ ∀ M, (∀ t ∈ Ioc v u, f t ≤ M) → mean f v u b ≤ M := by
  have hm := mass_pos hv hvu hb
  have low := mass_there v u hb
  refine ⟨?_, fun M hM => ?_⟩
  · rw [mean, le_div_iff₀ hm, mass, ← intervalIntegral.integral_const_mul]
    exact integral_mono_on_of_le_Ioo hvu.le (low.const_mul _) (hf.there b hb) fun t ht =>
      mul_le_mul_of_nonneg_right (hf.anti ⟨ht.1, ht.2.le⟩ ⟨hvu, le_rfl⟩ ht.2.le) (rpow_nonneg (hv.trans ht.1.le) _)
  · rw [mean, div_le_iff₀ hm, mass, ← intervalIntegral.integral_const_mul]
    exact integral_mono_on_of_le_Ioo hvu.le (hf.there b hb) (low.const_mul _) fun t ht =>
      mul_le_mul_of_nonneg_right (hM t ⟨ht.1, ht.2.le⟩) (rpow_nonneg (hv.trans ht.1.le) _)

/-- Cut at `w`, the mean of a falling function is highest below, lowest above, and between the two for the whole. -/
lemma mean_cut (hf : Falls f v u) (hv : 0 ≤ v) (h1 : v < w) (h2 : w < u) (hb : 0 < b) :
    mean f w u b ≤ mean f v u b ∧ mean f v u b ≤ mean f v w b := by
  have hf1 := hf.mono le_rfl h1.le h2.le
  have hf2 := hf.mono h1.le h2.le le_rfl
  have hm1 := mass_pos hv h1 hb
  have hm2 := mass_pos (hv.trans h1.le) h2 hb
  have e1 : mass v u b = mass v w b + mass w u b := (integral_add_adjacent_intervals (mass_there _ _ hb) (mass_there _ _ hb)).symm
  have e2 := (integral_add_adjacent_intervals (hf1.there b hb) (hf2.there b hb)).symm
  have hab : mean f w u b ≤ mean f v w b := ((mean_mem hf2 (hv.trans h1.le) h2 hb).2 (f w) fun t ht =>
    hf.anti ⟨h1, h2.le⟩ ⟨h1.trans ht.1, ht.2⟩ ht.1.le).trans (mean_mem hf1 hv h1 hb).1
  have e3 : ∫ t in v..w, f t * t ^ (b - 1) = mean f v w b * mass v w b := by rw [mean, div_mul_cancel₀ _ hm1.ne']
  have e4 : ∫ t in w..u, f t * t ^ (b - 1) = mean f w u b * mass w u b := by rw [mean, div_mul_cancel₀ _ hm2.ne']
  have e5 : mean f v u b = (mean f v w b * mass v w b + mean f w u b * mass w u b) / (mass v w b + mass w u b) := by
    rw [← e3, ← e4, ← e2, ← e1, mean]
  rw [e5, le_div_iff₀ (by linarith), div_le_iff₀ (by linarith)]
  constructor <;> nlinarith

/-- **Lemma 6** of repair.rst: the mean of a function that falls with the age falls with the age at the start, ... -/
theorem repair_mean_falls_age {v₁ v₂ x : ℝ} (hv : 0 ≤ v₁) (h12 : v₁ ≤ v₂) (hx : 0 < x) (hb : 0 < b)
    (hf : Falls f v₁ (v₂ + x)) : mean f v₂ (v₂ + x) b ≤ mean f v₁ (v₁ + x) b := by
  rcases h12.eq_or_lt with rfl | h
  · exact le_rfl
  · exact (mean_cut hf hv h (by linarith) hb).1.trans (mean_cut hf hv (by linarith) (by linarith) hb).2

/-- **Lemma 6** of repair.rst: ... and with the shape. -/
theorem repair_mean_falls_shape {b₁ b₂ : ℝ} (hv : 0 ≤ v) (hvu : v < u) (hb : 0 < b₁) (h12 : b₁ ≤ b₂)
    (hf : Falls f v u) : mean f v u b₂ ≤ mean f v u b₁ := by
  have hb2 : 0 < b₂ := by linarith
  have hm1 := mass_pos hv hvu hb
  have hm2 := mass_pos hv hvu hb2
  set m := mean f v u b₁
  -- the age at which `f` passes its mean
  obtain ⟨τ, hτ, hlow, hhigh⟩ : ∃ τ ∈ Icc v u, (∀ t ∈ Ioo v u, t < τ → m ≤ f t) ∧ ∀ t ∈ Ioo v u, τ < t → f t ≤ m := by
    set A : Set ℝ := insert v {t ∈ Ioo v u | m ≤ f t}
    have hne : A.Nonempty := ⟨v, mem_insert _ _⟩
    have hle : ∀ t ∈ A, t ≤ u := fun t ht => ht.elim (fun e => e.le.trans hvu.le) fun ht => ht.1.2.le
    have hbd : BddAbove A := ⟨u, hle⟩
    refine ⟨sSup A, ⟨le_csSup hbd (mem_insert _ _), csSup_le hne hle⟩, fun t ht hlt => ?_, fun t ht hlt => ?_⟩
    · obtain ⟨s, hs, hts⟩ := exists_lt_of_lt_csSup hne hlt
      rcases hs with rfl | hs
      · exact absurd hts (not_lt.2 ht.1.le)
      · exact hs.2.trans (hf.anti ⟨ht.1, ht.2.le⟩ ⟨hs.1.1, hs.1.2.le⟩ hts.le)
    · by_contra h
      exact absurd (le_csSup hbd (mem_insert_of_mem _ ⟨ht, (not_le.1 h).le⟩)) (not_le.2 hlt)
  have there1 := hf.there b₁ hb
  have there2 := hf.there b₂ hb2
  have key : ∫ t in v..u, (f t * t ^ (b₂ - 1) - m * t ^ (b₂ - 1)) ≤
      ∫ t in v..u, τ ^ (b₂ - b₁) * (f t * t ^ (b₁ - 1) - m * t ^ (b₁ - 1)) := by
    refine integral_mono_on_of_le_Ioo hvu.le (there2.sub ((mass_there v u hb2).const_mul m))
      ((there1.sub ((mass_there v u hb).const_mul m)).const_mul _) fun t ht => ?_
    have ht0 : 0 < t := hv.trans_lt ht.1
    have e : t ^ (b₂ - 1) = t ^ (b₂ - b₁) * t ^ (b₁ - 1) := by rw [← rpow_add ht0]; congr 1; ring
    have hp := rpow_pos_of_pos ht0 (b₁ - 1)
    rw [e]
    have hd : 0 ≤ b₂ - b₁ := by linarith
    have main : (f t - m) * t ^ (b₂ - b₁) ≤ (f t - m) * τ ^ (b₂ - b₁) := by
      rcases lt_trichotomy t τ with h | h | h
      · exact mul_le_mul_of_nonneg_left (rpow_le_rpow ht0.le h.le hd) (sub_nonneg.2 (hlow t ht h))
      · rw [h]
      · exact mul_le_mul_of_nonpos_left (rpow_le_rpow (hv.trans hτ.1) h.le hd) (sub_nonpos.2 (hhigh t ht h))
    nlinarith
  rw [integral_sub there2 ((mass_there v u hb2).const_mul m), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
    integral_sub there1 ((mass_there v u hb).const_mul m), intervalIntegral.integral_const_mul] at key
  have e1 : ∫ t in v..u, f t * t ^ (b₁ - 1) = m * mass v u b₁ := by simp only [m]; rw [mean, div_mul_cancel₀ _ hm1.ne']
  rw [e1, mass, sub_self, mul_zero] at key
  rw [mean, div_le_iff₀ hm2, mass]
  linarith

/-- **Lemma 6** of repair.rst: every chance `Pr (t > τ)` rises with the age at the start and with the shape: that of `t ≤ τ` falls. -/
theorem repair_chance_falls {v₁ v₂ x b₁ b₂ : ℝ} (hv : 0 ≤ v₁) (h12 : v₁ ≤ v₂) (hx : 0 < x) (hb : 0 < b₁) (hb12 : b₁ ≤ b₂) (τ : ℝ) :
    mean (fun t => if t ≤ τ then 1 else 0) v₂ (v₂ + x) b₂ ≤ mean (fun t => if t ≤ τ then 1 else 0) v₁ (v₁ + x) b₁ := by
  have hf : Antitone fun t : ℝ => if t ≤ τ then (1 : ℝ) else 0 := fun s t hst => by
    dsimp only
    split_ifs with h1 h2 h2 <;> first | exact le_rfl | exact zero_le_one | exact absurd (hst.trans h1) h2
  exact (repair_mean_falls_shape (by linarith) (by linarith) hb hb12 (.of_antitone (hf.antitoneOn _) (by linarith))).trans
    (repair_mean_falls_age hv h12 hx hb (.of_antitone (hf.antitoneOn _) (by linarith)))

/-- In units of the age at the start, the row runs from 1 to `u / v`. -/
lemma mean_scaled (hv : 0 < v) (hvu : v < u) (hb : 0 < b) : mean (fun t => v / t) v u b = mean (fun t => 1 / t) 1 (u / v) b := by
  have hu : 0 < u := hv.trans hvu
  have h1 : ∀ g : ℝ → ℝ, ∫ t in v..u, g (t / v) = v * ∫ s in (1 : ℝ)..(u / v), g s := fun g => by
    rw [integral_comp_div g hv.ne', div_self hv.ne', smul_eq_mul]
  have e1 : mass v u b = v ^ (b - 1) * (v * mass 1 (u / v) b) := by
    rw [mass, mass, ← h1 fun s => s ^ (b - 1), ← intervalIntegral.integral_const_mul]
    refine integral_congr fun t ht => ?_
    rw [uIcc_of_le hvu.le] at ht
    have ht0 : 0 < t := hv.trans_le ht.1
    show _ = _ * _
    rw [div_rpow ht0.le hv.le]
    have := rpow_pos_of_pos hv (b - 1)
    field_simp
  have e2 : ∫ t in v..u, v / t * t ^ (b - 1) = v ^ (b - 1) * (v * ∫ s in (1 : ℝ)..(u / v), 1 / s * s ^ (b - 1)) := by
    rw [← h1 fun s => 1 / s * s ^ (b - 1), ← intervalIntegral.integral_const_mul]
    refine integral_congr fun t ht => ?_
    rw [uIcc_of_le hvu.le] at ht
    have ht0 : 0 < t := hv.trans_le ht.1
    show _ = _ * _
    rw [div_rpow ht0.le hv.le]
    have := rpow_pos_of_pos hv (b - 1)
    field_simp
  have := rpow_pos_of_pos hv (b - 1)
  rw [mean, mean, e1, e2]
  field_simp

lemma one_div_falls (hv : 0 < v) : AntitoneOn (fun t : ℝ => 1 / t) (Icc v u) := fun _ hs _ _ hst =>
  one_div_le_one_div_of_le (hv.trans_le hs.1) hst

/-- **Lemma 6** of repair.rst: the mean of `v / t` rises with `v`, ... -/
theorem repair_ratio_rises_age {v₁ v₂ x : ℝ} (hv : 0 < v₁) (h12 : v₁ ≤ v₂) (hx : 0 < x) (hb : 0 < b) :
    mean (fun t => v₁ / t) v₁ (v₁ + x) b ≤ mean (fun t => v₂ / t) v₂ (v₂ + x) b := by
  have hv2 : 0 < v₂ := by linarith
  rw [mean_scaled hv (by linarith) hb, mean_scaled hv2 (by linarith) hb]
  rcases h12.eq_or_lt with rfl | h
  · exact le_rfl
  · have h1 : 1 < (v₂ + x) / v₂ := (one_lt_div hv2).2 (by linarith)
    have h2 : (v₂ + x) / v₂ < (v₁ + x) / v₁ := by
      rw [div_lt_div_iff₀ hv2 hv]; nlinarith
    exact (mean_cut (.of_antitone (one_div_falls one_pos) (h1.trans h2).le) zero_le_one h1 h2 hb).2

/-- **Lemma 6** of repair.rst: ... and falls with the shape. -/
theorem repair_ratio_falls_shape {b₁ b₂ : ℝ} (hv : 0 < v) (hvu : v < u) (hb : 0 < b₁) (h12 : b₁ ≤ b₂) :
    mean (fun t => v / t) v u b₂ ≤ mean (fun t => v / t) v u b₁ :=
  repair_mean_falls_shape hv.le hvu hb h12
    (.of_antitone (fun _ hs _ _ hst => div_le_div_of_nonneg_left hv.le (hv.trans_le hs.1) hst) hvu.le)

/-- **Lemma 6** of repair.rst: over `T ^ b`, for a `T` that no age passes, the integral falls with the shape, ... -/
theorem repair_mass_falls_shape {T b₁ b₂ : ℝ} (hv : 0 ≤ v) (hvu : v ≤ u) (huT : u ≤ T) (hT : 0 < T) (hb : 0 < b₁) (h12 : b₁ ≤ b₂) :
    T ^ (-b₂) * mass v u b₂ ≤ T ^ (-b₁) * mass v u b₁ := by
  rw [mass, mass, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul]
  refine integral_mono_on_of_le_Ioo hvu ((mass_there v u (by linarith)).const_mul _) ((mass_there v u hb).const_mul _) fun t ht => ?_
  have ht0 : 0 < t := hv.trans_lt ht.1
  have e : ∀ b : ℝ, T ^ (-b) * t ^ (b - 1) = T⁻¹ * (t / T) ^ (b - 1) := fun b => by
    rw [div_rpow ht0.le hT.le, show -b = -(b - 1) + -1 by ring, rpow_add hT, rpow_neg_one, rpow_neg hT.le]
    ring
  rw [e, e]
  exact mul_le_mul_of_nonneg_left (rpow_le_rpow_of_exponent_ge (by positivity) ((div_le_one hT).2 (ht.2.le.trans huT)) (by linarith))
    (inv_nonneg.2 hT.le)

/-- **Lemma 6** of repair.rst: ... and rises with the age at the start for a shape of 1 or more, ... -/
theorem repair_mass_rises_age {v₁ v₂ x : ℝ} (hv : 0 ≤ v₁) (h12 : v₁ ≤ v₂) (hx : 0 ≤ x) (hb : 1 ≤ b) :
    mass v₁ (v₁ + x) b ≤ mass v₂ (v₂ + x) b := by
  have hb0 : 0 < b := by linarith
  have e : ∀ v, mass v (v + x) b = ∫ y in (0 : ℝ)..x, (v + y) ^ (b - 1) := fun v => by
    rw [integral_comp_add_left (fun t => t ^ (b - 1)), add_zero, mass]
  have there : ∀ v, IntervalIntegrable (fun y => (v + y) ^ (b - 1)) volume 0 x := fun v => by
    have := (mass_there v (v + x) hb0).comp_add_left v
    simpa using this
  rw [e, e]
  exact integral_mono_on hx (there _) (there _) fun y hy => rpow_le_rpow (by linarith [hy.1]) (by linarith) (by linarith)

/-- **Lemma 6** of repair.rst: ... and falls for one of 1 or less. -/
theorem repair_mass_falls_age {v₁ v₂ x : ℝ} (hv : 0 ≤ v₁) (h12 : v₁ ≤ v₂) (hx : 0 ≤ x) (hb0 : 0 < b) (hb : b ≤ 1) :
    mass v₂ (v₂ + x) b ≤ mass v₁ (v₁ + x) b := by
  have e : ∀ v, mass v (v + x) b = ∫ y in (0 : ℝ)..x, (v + y) ^ (b - 1) := fun v => by
    rw [integral_comp_add_left (fun t => t ^ (b - 1)), add_zero, mass]
  have there : ∀ v, IntervalIntegrable (fun y => (v + y) ^ (b - 1)) volume 0 x := fun v => by
    have := (mass_there v (v + x) hb0).comp_add_left v
    simpa using this
  rw [e, e]
  exact integral_mono_on_of_le_Ioo hx (there _) (there _) fun y hy =>
    rpow_le_rpow_of_nonpos (by linarith [hy.1]) (by linarith) (by linarith)

/-! ## The ages -/

/-- **Lemma 6** of repair.rst: `v`, `v'` and `q v' / v` rise with `q`. -/
theorem repair_ages_rise {v : ℝ → ℝ} {d : ℕ} {a : ℝ} (h : AgeAt v d a) (hd : 0 < d) : ∃ v' : ℝ → ℝ, (∀ q, HasDerivAt v (v' q) q) ∧
    MonotoneOn v (Ici 0) ∧ MonotoneOn v' (Ici 0) ∧ MonotoneOn (fun q => q * v' q / v q) (Ioi 0) := by
  have hpos := fun q (hq : 0 < q) => h.pos hd hq
  have hmono := h.monotoneOn
  obtain ⟨⟨c, c0, -, e⟩, -⟩ := h
  refine ⟨fun q => ∑ j ∈ Finset.Icc 1 d, c j * (j * q ^ (j - 1)), fun q => ?_, hmono, fun q hq q' _ hle => ?_, ?_⟩
  · rw [funext e]
    exact HasDerivAt.fun_sum fun j _ => (hasDerivAt_pow j q).const_mul (c j)
  · exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hq hle _) (Nat.cast_nonneg j)) (c0 j)
  · intro q hq q' hq' hle
    have hq : 0 < q := hq
    have hq' : 0 < q' := hq'
    have e2 : ∀ q : ℝ, q * ∑ j ∈ Finset.Icc 1 d, c j * (j * q ^ (j - 1)) = ∑ j ∈ Finset.Icc 1 d, j * (c j * q ^ j) := fun q => by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j hj => ?_
      obtain ⟨k, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by have := (Finset.mem_Icc.1 hj).1; omega⟩
      rw [Nat.add_sub_cancel, pow_succ]; ring
    simp only [e2]
    rw [div_le_div_iff₀ (hpos q hq) (hpos q' hq'), e, e, Finset.sum_mul_sum, Finset.sum_mul_sum, ← sub_nonneg,
      ← Finset.sum_sub_distrib]
    simp only [← Finset.sum_sub_distrib]
    -- the double sum is half of itself with the two powers exchanged
    set F : ℕ → ℕ → ℝ := fun i j => (i : ℝ) * (c i * q' ^ i) * (c j * q ^ j) - (i : ℝ) * (c i * q ^ i) * (c j * q' ^ j)
    have sym : 2 * ∑ i ∈ Finset.Icc 1 d, ∑ j ∈ Finset.Icc 1 d, F i j = ∑ i ∈ Finset.Icc 1 d, ∑ j ∈ Finset.Icc 1 d, (F i j + F j i) := by
      simp only [Finset.sum_add_distrib]
      rw [Finset.sum_comm (f := fun i j => F j i)]; ring
    have each : ∀ i j : ℕ, 0 ≤ F i j + F j i := fun i j => by
      have e3 : F i j + F j i = c i * c j * (((i : ℝ) - j) * (q' ^ i * q ^ j - q ^ i * q' ^ j)) := by simp only [F]; ring
      rw [e3]
      refine mul_nonneg (mul_nonneg (c0 i) (c0 j)) ?_
      have cross : ∀ i j : ℕ, j ≤ i → 0 ≤ q' ^ i * q ^ j - q ^ i * q' ^ j := fun i j hij => by
        obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hij
        have : q' ^ (j + k) * q ^ j - q ^ (j + k) * q' ^ j = q' ^ j * q ^ j * (q' ^ k - q ^ k) := by ring
        rw [this]
        exact mul_nonneg (by positivity) (sub_nonneg.2 (pow_le_pow_left₀ hq.le hle k))
      rcases le_total j i with hij | hij
      · exact mul_nonneg (sub_nonneg.2 (by exact_mod_cast hij)) (cross i j hij)
      · have h1 := cross j i hij
        have h2 : (i : ℝ) - j ≤ 0 := sub_nonpos.2 (by exact_mod_cast hij)
        nlinarith
    have := Finset.sum_nonneg fun i (_ : i ∈ Finset.Icc 1 d) => Finset.sum_nonneg fun j (_ : j ∈ Finset.Icc 1 d) => each i j
    linarith

#print axioms repair_mean_falls_age
#print axioms repair_mean_falls_shape
#print axioms repair_chance_falls
#print axioms repair_ratio_rises_age
#print axioms repair_ratio_falls_shape
#print axioms repair_mass_falls_shape
#print axioms repair_mass_rises_age
#print axioms repair_mass_falls_age
#print axioms repair_ages_rise

end Surpyval.RepairMeans
