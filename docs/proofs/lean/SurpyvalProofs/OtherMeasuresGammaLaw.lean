import Mathlib

/-!
# The Gamma: how its chance of failure goes with the shape

`docs/proofs/other_measures.rst`, for Theorem 17. `share a z` is the chance that a unit Gamma of the shape `a` is at most `z`. It gathers about `a` as the shape grows (`near_shape`), gets flat as the
shape goes to 0 (`share_gap`), is near `z ^ a / Γ(1 + a)` for a small `z` (`share_small`), and is continuous in both numbers (`share_lim`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.OtherMeasuresGammaLaw

/-- The density of a unit Gamma of the shape `a`. -/
noncomputable def dens (a t : ℝ) : ℝ := exp (-t) * t ^ (a - 1) / Gamma a

/-- The chance that it is at most `z`. -/
noncomputable def share (a z : ℝ) : ℝ := ∫ t in Ioc 0 z, dens a t

variable {a z z' : ℝ}

lemma dens_pos (ha : 0 < a) {t : ℝ} (ht : 0 < t) : 0 < dens a t := by
  have := Gamma_pos_of_pos ha; have := rpow_pos_of_pos ht (a - 1); unfold dens; positivity

lemma dens_int (ha : 0 < a) : IntegrableOn (dens a) (Ioi 0) := (GammaIntegral_convergent ha).div_const _

lemma dens_on (ha : 0 < a) {l r : ℝ} (hl : 0 ≤ l) : IntegrableOn (dens a) (Ioc l r) := (dens_int ha).mono_set fun _ ht => hl.trans_lt ht.1

lemma dens_one (ha : 0 < a) : ∫ t in Ioi 0, dens a t = 1 := by
  unfold dens; rw [integral_div, ← Gamma_eq_integral ha, div_self (Gamma_pos_of_pos ha).ne']

lemma share_add (ha : 0 < a) (hz : 0 ≤ z) : share a z + ∫ t in Ioi z, dens a t = 1 := by
  rw [← dens_one ha, ← Ioc_union_Ioi_eq_Ioi hz, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi (dens_on ha le_rfl) ((dens_int ha).mono_set (Ioi_subset_Ioi hz))]
  rfl

lemma share_sub (ha : 0 < a) (hz : 0 ≤ z) (h : z ≤ z') : share a z' - share a z = ∫ t in Ioc z z', dens a t := by
  unfold share
  rw [← Ioc_union_Ioc_eq_Ioc hz h, setIntegral_union (Ioc_disjoint_Ioc_of_le le_rfl) measurableSet_Ioc (dens_on ha le_rfl) (dens_on ha hz)]; ring

lemma part_pos (ha : 0 < a) (hz : 0 ≤ z) (h : z < z') : 0 < ∫ t in Ioc z z', dens a t := by
  rw [← intervalIntegral.integral_of_le h.le]
  exact intervalIntegral.intervalIntegral_pos_of_pos_on ((intervalIntegrable_iff_integrableOn_Ioc_of_le h.le).2 (dens_on ha hz)) (fun t ht => dens_pos ha (hz.trans_lt ht.1)) h

lemma share_mono (ha : 0 < a) (hz : 0 ≤ z) (h : z < z') : share a z < share a z' := by
  have := part_pos ha hz h; rw [← share_sub ha hz h.le] at this; linarith

lemma share_pos (ha : 0 < a) (hz : 0 < z) : 0 < share a z := part_pos ha le_rfl hz

lemma share_lt_one (ha : 0 < a) (hz : 0 ≤ z) : share a z < 1 := by
  have h := share_mono ha hz (lt_add_one z)
  have k := share_add ha (by linarith : 0 ≤ z + 1)
  have : 0 ≤ ∫ t in Ioi (z + 1), dens a t := setIntegral_nonneg measurableSet_Ioi fun t ht => (dens_pos ha (lt_trans (by linarith : (0:ℝ) < z + 1) ht)).le
  linarith

/-! ## It gathers about its shape -/

/-- The spread about the shape `a` is `a`. -/
lemma spread (ha : 0 < a) : IntegrableOn (fun t => (t - a) ^ 2 * dens a t) (Ioi 0) ∧ ∫ t in Ioi 0, (t - a) ^ 2 * dens a t = a := by
  have g := Gamma_pos_of_pos ha
  have i0 := GammaIntegral_convergent ha
  have i1 := GammaIntegral_convergent (by linarith : 0 < a + 1)
  have i2 := GammaIntegral_convergent (by linarith : 0 < a + 1 + 1)
  have e : ∀ t ∈ Ioi (0:ℝ), (t - a) ^ 2 * dens a t = 1 / Gamma a * (exp (-t) * t ^ (a + 1 + 1 - 1)) - 2 * a / Gamma a * (exp (-t) * t ^ (a + 1 - 1)) + a ^ 2 / Gamma a * (exp (-t) * t ^ (a - 1)) := fun t ht => by
    have ht : 0 < t := ht
    rw [show a + 1 + 1 - 1 = (a - 1) + 2 by ring, show a + 1 - 1 = (a - 1) + 1 by ring, rpow_add ht, rpow_add ht, rpow_one, rpow_two]
    unfold dens; ring
  have I := ((i2.const_mul (1 / Gamma a)).sub (i1.const_mul (2 * a / Gamma a))).add (i0.const_mul (a ^ 2 / Gamma a))
  refine ⟨(integrableOn_congr_fun e measurableSet_Ioi).2 I, ?_⟩
  have J : ∫ t in Ioi (0:ℝ), (1 / Gamma a * (exp (-t) * t ^ (a + 1 + 1 - 1)) - 2 * a / Gamma a * (exp (-t) * t ^ (a + 1 - 1)) + a ^ 2 / Gamma a * (exp (-t) * t ^ (a - 1))) =
      (∫ t in Ioi (0:ℝ), 1 / Gamma a * (exp (-t) * t ^ (a + 1 + 1 - 1))) - (∫ t in Ioi (0:ℝ), 2 * a / Gamma a * (exp (-t) * t ^ (a + 1 - 1))) + ∫ t in Ioi (0:ℝ), a ^ 2 / Gamma a * (exp (-t) * t ^ (a - 1)) :=
    (integral_add ((i2.const_mul (1 / Gamma a)).sub (i1.const_mul (2 * a / Gamma a))) (i0.const_mul _)).trans (congrArg (· + _) (integral_sub (i2.const_mul _) (i1.const_mul _)))
  rw [setIntegral_congr_fun measurableSet_Ioi e, J, integral_const_mul, integral_const_mul, integral_const_mul,
    ← Gamma_eq_integral ha, ← Gamma_eq_integral (by linarith), ← Gamma_eq_integral (by linarith), Gamma_add_one (by linarith : a + 1 ≠ 0), Gamma_add_one ha.ne']
  field_simp; ring

lemma low_share (ha : 0 < a) (h : z ≤ a) : (a - z) ^ 2 * share a z ≤ a := by
  obtain ⟨i, e⟩ := spread ha
  calc (a - z) ^ 2 * share a z = ∫ t in Ioc 0 z, (a - z) ^ 2 * dens a t := (integral_const_mul _ _).symm
    _ ≤ ∫ t in Ioc 0 z, (t - a) ^ 2 * dens a t := setIntegral_mono_on ((dens_on ha le_rfl).const_mul _) (i.mono_set fun _ ht => ht.1) measurableSet_Ioc fun t ht =>
        mul_le_mul_of_nonneg_right (by nlinarith [ht.2]) (dens_pos ha ht.1).le
    _ ≤ ∫ t in Ioi 0, (t - a) ^ 2 * dens a t := setIntegral_mono_set i ((ae_restrict_iff' measurableSet_Ioi).2 (.of_forall fun t ht => mul_nonneg (sq_nonneg _) (dens_pos ha ht).le)) (.of_forall fun t ht => ht.1)
    _ = a := e

lemma high_share (ha : 0 < a) (h : a ≤ z) : (z - a) ^ 2 * (1 - share a z) ≤ a := by
  obtain ⟨i, e⟩ := spread ha
  have hz := ha.le.trans h
  have s := share_add ha hz
  rw [show 1 - share a z = ∫ t in Ioi z, dens a t by linarith]
  have sub : Ioi z ⊆ Ioi 0 := Ioi_subset_Ioi hz
  calc (z - a) ^ 2 * ∫ t in Ioi z, dens a t = ∫ t in Ioi z, (z - a) ^ 2 * dens a t := (integral_const_mul _ _).symm
    _ ≤ ∫ t in Ioi z, (t - a) ^ 2 * dens a t := setIntegral_mono_on (((dens_int ha).mono_set sub).const_mul _) (i.mono_set sub) measurableSet_Ioi fun t ht =>
        mul_le_mul_of_nonneg_right (by have : z < t := ht; nlinarith) (dens_pos ha (hz.trans_lt ht)).le
    _ ≤ ∫ t in Ioi 0, (t - a) ^ 2 * dens a t := setIntegral_mono_set i ((ae_restrict_iff' measurableSet_Ioi).2 (.of_forall fun t ht => mul_nonneg (sq_nonneg _) (dens_pos ha ht).le)) (.of_forall fun t ht => sub ht)
    _ = a := e

/-- Where the chance is neither near 0 nor near 1, `z` is near the shape. -/
lemma near_shape (ha : 0 < a) {δ : ℝ} (hδ : 0 < δ) (h0 : δ ≤ share a z) (h1 : share a z ≤ 1 - δ) : |z - a| ≤ √(a / δ) := by
  refine abs_le_sqrt ?_
  rw [le_div_iff₀ hδ]
  rcases le_total z a with h | h
  · have := low_share ha h
    nlinarith [mul_le_mul_of_nonneg_left h0 (sq_nonneg (a - z))]
  · have := high_share ha h
    nlinarith [mul_le_mul_of_nonneg_left (show δ ≤ 1 - share a z by linarith) (sq_nonneg (z - a))]

/-! ## It gets flat as the shape goes to 0 -/

lemma share_gap (ha : 0 < a) (h1 : a ≤ 1) (hz : 0 < z) (h : z ≤ z') : share a z' - share a z ≤ log (z' / z) * (a / Gamma (1 + a)) := by
  have g := Gamma_pos_of_pos ha
  have ge : a / Gamma (1 + a) = 1 / Gamma a := by rw [add_comm, Gamma_add_one ha.ne']; field_simp
  rw [share_sub ha hz.le h, ge]
  have b : ∀ t ∈ Ioc z z', dens a t ≤ t⁻¹ * (1 / Gamma a) := fun t ht => by
    have t0 := hz.trans ht.1
    have k : t ^ a ≤ exp t := by
      rcases le_total t 1 with c | c
      · exact (rpow_le_one t0.le c ha.le).trans (one_le_exp t0.le)
      · calc t ^ a ≤ t ^ (1:ℝ) := rpow_le_rpow_of_exponent_le c h1
          _ = t := rpow_one t
          _ ≤ exp t := by linarith [add_one_le_exp t]
    unfold dens
    rw [rpow_sub t0, rpow_one, exp_neg, div_eq_mul_one_div]
    refine mul_le_mul_of_nonneg_right ?_ (one_div_pos.2 g).le
    rw [mul_div_assoc', inv_mul_eq_div]
    rw [div_le_iff₀ t0, inv_mul_cancel₀ t0.ne', div_le_one (exp_pos t)]; exact k
  have i : IntegrableOn (fun t : ℝ => t⁻¹) (Ioc z z') := by
    rw [← intervalIntegrable_iff_integrableOn_Ioc_of_le h]
    exact intervalIntegral.intervalIntegrable_inv (fun t ht => ne_of_gt (by rw [uIcc_of_le h] at ht; exact hz.trans_le ht.1)) continuousOn_id
  calc _ ≤ ∫ t in Ioc z z', t⁻¹ * (1 / Gamma a) := setIntegral_mono_on (dens_on ha hz.le) (i.mul_const _) measurableSet_Ioc b
    _ = _ := by rw [integral_mul_const, ← intervalIntegral.integral_of_le h, integral_inv_of_pos hz (hz.trans_le h)]

/-! ## At a small `z` -/

lemma share_small (ha : 0 < a) (hz : 0 < z) : share a z ≤ z ^ a / Gamma (1 + a) ∧ z ^ a / Gamma (1 + a) * (1 - a * z) ≤ share a z := by
  have g := Gamma_pos_of_pos ha
  have ge : Gamma (1 + a) = a * Gamma a := by rw [add_comm, Gamma_add_one ha.ne']
  have p1 : ∀ b : ℝ, 0 < b → IntegrableOn (fun t : ℝ => t ^ (b - 1)) (Ioc 0 z) ∧ ∫ t in Ioc 0 z, t ^ (b - 1) = z ^ b / b := fun b hb => by
    constructor
    · rw [← intervalIntegrable_iff_integrableOn_Ioc_of_le hz.le]; exact intervalIntegral.intervalIntegrable_rpow' (by linarith)
    · rw [← intervalIntegral.integral_of_le hz.le, integral_rpow (Or.inl (by linarith)), sub_add_cancel, zero_rpow hb.ne', sub_zero]
  obtain ⟨i, e⟩ := p1 a ha
  obtain ⟨i', e'⟩ := p1 (a + 1) (by linarith)
  constructor
  · calc share a z ≤ ∫ t in Ioc 0 z, t ^ (a - 1) / Gamma a := setIntegral_mono_on (dens_on ha le_rfl) (i.div_const _) measurableSet_Ioc fun t ht => by
          unfold dens
          refine div_le_div_of_nonneg_right ?_ g.le
          exact mul_le_of_le_one_left (rpow_nonneg ht.1.le _) (exp_le_one_iff.2 (by linarith [ht.1]))
      _ = _ := by rw [integral_div, e, ge]; field_simp
  · have low : ∫ t in Ioc 0 z, (t ^ (a - 1) - t ^ (a + 1 - 1)) / Gamma a ≤ share a z := setIntegral_mono_on ((i.sub i').div_const _) (dens_on ha le_rfl) measurableSet_Ioc fun t ht => by
      unfold dens
      refine div_le_div_of_nonneg_right ?_ g.le
      have t0 : 0 < t := ht.1
      rw [show a + 1 - 1 = (a - 1) + 1 by ring, rpow_add t0, rpow_one]
      have := mul_le_mul_of_nonneg_right (add_one_le_exp (-t)) (rpow_nonneg t0.le (a - 1))
      nlinarith
    refine le_trans ?_ low
    rw [integral_div, integral_sub i i', e, e', rpow_add hz, rpow_one, ge]
    have k : z ^ a / (a * Gamma a) * (1 - a * z) = (z ^ a / a - z ^ a * z) / Gamma a := by field_simp
    rw [k]
    refine div_le_div_of_nonneg_right (sub_le_sub_left ?_ _) g.le
    exact div_le_self (by positivity) (by linarith)

/-! ## It is continuous in both -/

lemma share_lim {u v : ℕ → ℝ} (hu : Tendsto u atTop (𝓝 a)) (hv : Tendsto v atTop (𝓝 z)) (ha : 0 < a) (hz : 0 < z) : Tendsto (fun m => share (u m) (v m)) atTop (𝓝 (share a z)) := by
  have form : ∀ b y : ℝ, share b y = (∫ t in Ioi 0, (Iic y).indicator (fun t => exp (-t) * t ^ (b - 1)) t) / Gamma b := fun b y => by
    rw [setIntegral_indicator measurableSet_Iic, Ioi_inter_Iic, ← integral_div]; rfl
  simp only [form]
  refine Tendsto.div ?_ ((differentiableAt_Gamma fun m => by have : (0:ℝ) ≤ m := m.cast_nonneg; linarith).continuousAt.tendsto.comp hu) (Gamma_pos_of_pos ha).ne'
  have b0 : 0 < a / 2 := by linarith
  have low := hu.eventually_const_lt (show a / 2 < a by linarith)
  have high := hu.eventually_lt_const (show a < a + 1 by linarith)
  refine tendsto_integral_filter_of_dominated_convergence (fun t => exp (-t) * t ^ (a / 2 - 1) + exp (-t) * t ^ (a + 1 - 1)) ?_ ?_ ((GammaIntegral_convergent b0).add (GammaIntegral_convergent (by linarith))) ?_
  · refine .of_forall fun m => ((Measurable.indicator ?_ measurableSet_Iic).aestronglyMeasurable)
    fun_prop
  · filter_upwards [low, high] with m h1 h2
    refine (ae_restrict_iff' measurableSet_Ioi).2 (.of_forall fun t (ht : 0 < t) => ?_)
    have p1 := rpow_pos_of_pos ht (a / 2 - 1)
    have p2 := rpow_pos_of_pos ht (a + 1 - 1)
    have E := exp_pos (-t)
    refine (norm_indicator_le_norm_self _ _).trans ?_
    rw [norm_of_nonneg (by positivity), ← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ E.le
    rcases le_total t 1 with c | c
    · exact (rpow_le_rpow_of_exponent_ge ht c (by linarith : a / 2 - 1 ≤ u m - 1)).trans (by linarith)
    · exact (rpow_le_rpow_of_exponent_le c (by linarith : u m - 1 ≤ a + 1 - 1)).trans (by linarith)
  · have ne : ∀ᵐ t : ℝ, t ≠ z := by simp [ae_iff, measure_singleton]
    refine (ae_restrict_iff' measurableSet_Ioi).2 (ne.mono fun t hne (ht : 0 < t) => ?_)
    have c : Tendsto (fun m => exp (-t) * t ^ (u m - 1)) atTop (𝓝 (exp (-t) * t ^ (a - 1))) := ((continuousAt_const_rpow ht.ne').tendsto.comp (hu.sub_const 1)).const_mul _
    rcases lt_or_gt_of_ne hne with h | h
    · rw [indicator_of_mem (show t ∈ Iic z from h.le)]
      exact c.congr' ((hv.eventually_const_lt h).mono fun m hm => (indicator_of_mem (show t ∈ Iic (v m) from hm.le) _).symm)
    · rw [indicator_of_notMem (show t ∉ Iic z from not_le.2 h)]
      exact tendsto_const_nhds.congr' ((hv.eventually_lt_const h).mono fun m hm => (indicator_of_notMem (show t ∉ Iic (v m) from not_le.2 hm) _).symm)

lemma share_cont (ha : 0 < a) : ContinuousOn (share a) (Ioi 0) := fun z hz => by
  have : ContinuousAt (share a) z := tendsto_of_seq_tendsto fun _ hv => share_lim tendsto_const_nhds hv ha hz
  exact this.continuousWithinAt

/-- Every chance between 0 and 1 is had at some `z`. -/
lemma share_reach (ha : 0 < a) {q : ℝ} (hq : q ∈ Ioo (0:ℝ) 1) : ∃ z, 0 < z ∧ share a z = q := by
  -- low enough: `z ^ a / Γ(1 + a) → 0`
  have g : 0 < Gamma (1 + a) := Gamma_pos_of_pos (by linarith)
  have l : ∃ z, 0 < z ∧ share a z < q := by
    have t : Tendsto (fun z : ℝ => z ^ a / Gamma (1 + a)) (𝓝[>] 0) (𝓝 0) := by
      have := ((continuousAt_rpow_const 0 a (Or.inr ha.le)).tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))).div_const (Gamma (1 + a))
      rwa [zero_rpow ha.ne', zero_div] at this
    obtain ⟨z, hz, z0⟩ := ((t.eventually_lt_const hq.1).and self_mem_nhdsWithin).exists
    exact ⟨z, z0, (share_small ha z0).1.trans_lt hz⟩
  have r : ∃ z, 0 < z ∧ q < share a z := by
    have d : 0 < 1 - q := sub_pos.2 hq.2
    set s := √(2 * a / (1 - q)) with hs
    have s0 : 0 < s := by positivity
    have h := high_share ha (show a ≤ a + s by linarith)
    rw [add_sub_cancel_left, hs, sq_sqrt (by positivity), div_mul_eq_mul_div, div_le_iff₀ d] at h
    refine ⟨a + s, by linarith, ?_⟩
    have : 2 * (1 - share a (a + s)) ≤ 1 - q := by rw [hs]; nlinarith
    linarith
  obtain ⟨z₀, p0, h0⟩ := l
  obtain ⟨z₁, p1, h1⟩ := r
  obtain ⟨z, hz, e⟩ := isPreconnected_Ioi.intermediate_value (show z₀ ∈ Ioi (0:ℝ) from p0) (show z₁ ∈ Ioi (0:ℝ) from p1) (share_cont ha) ⟨h0.le, h1.le⟩
  exact ⟨z, hz, e⟩

end Surpyval.OtherMeasuresGammaLaw
