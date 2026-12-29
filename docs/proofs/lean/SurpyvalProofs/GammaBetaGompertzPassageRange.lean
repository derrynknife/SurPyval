import SurpyvalProofs.GammaBetaGompertzPassageClaims
import SurpyvalProofs.GeneralBest

/-!
# Theorem 13: the second derivatives of an InverseGaussian range

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 13. `chance_split` is its last line, `log P - (v + h)² / 4` is concave, for the chance `P` of any range of ages, as the integral of the density.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzPassageRange

open GammaBetaGompertzPassage GammaBetaGompertzPassageEnds GammaBetaGompertzPassageLower GammaBetaGompertzPassageBends GammaBetaGompertzPassageClaims

variable {v h : ℝ}

lemma pas_pos (hv : 0 < v) (hh : 0 < h) {b : ℝ} (hb : 0 < b) : 0 < pas v h b := by
  have h1 : 0 ≤ pas v h (b / 2) := by
    refine le_of_tendsto (at_zero (v := v) hh).1 ?_
    filter_upwards [Ioo_mem_nhdsGT (show 0 < b / 2 by linarith)] with u hu using (pas_lt hv hh hu.1 hu.2).le
  exact h1.trans_lt (pas_lt hv hh (by linarith) (by linarith))

/-- The three claims of the proof of Theorem 13, for a range with two ends above 0. -/
lemma finite_good (hv : 0 < v) (hh : 0 < h) {a b : ℝ} (ha : 0 < a) (hab : a < b) : Good v h (F v h a b) (M v h a b) (K v h a b) (M2 v h a b) (K2 v h a b) := by
  obtain ⟨r1, r2⟩ := upper_rise hv hh ha
  obtain ⟨t0, t1, t2, t3, t4⟩ := at_infinity hv hh
  obtain ⟨s0, s1, s2, s3, s4⟩ := tends_age hv hh ha (𝓝[>] a) nhdsWithin_le_nhds
  have Fo := (upper_open hv hh).chance a ha
  have oc := open_claims hv hh a ha
  have hv' := hv.ne'
  have hh' := hh.ne'
  have near : ∀ t ∈ Ioi a, ∀ᶠ u in 𝓝[>] a, u ∈ Ioi a ∧ u ≤ t := fun t ht => by filter_upwards [Ioo_mem_nhdsGT ht] with u hu using ⟨hu.1, hu.2.le⟩
  have far : ∀ t ∈ Ioi a, ∀ᶠ u in atTop, u ∈ Ioi a ∧ t ≤ u := fun t ht => by filter_upwards [eventually_ge_atTop t] with u hu using ⟨lt_of_lt_of_le (mem_Ioi.1 ht) hu, hu⟩
  refine ⟨F_pos hv hh ha hab, ?_, ?_, ?_, ?_⟩
  · refine up_then_down (J := Ioi a) (N := fun t => bendV v (F v h a t) (M v h a t) (M2 v h a t)) (N' := fun t => pasDens v h t * (t - v ^ 2 * (t - M v h a t / F v h a t) ^ 2)) ordConnected_Ioi (fun t ht => ?_) (fun t ht ε hε => ?_) (fun t ht ε hε => ?_) (fun t ht hn u hu htu => ?_) b hab
    · obtain ⟨d1, d2, -, d4, -⟩ := upper_slopes hv hh ha ht
      have Fp := (F_pos hv hh ha ht).ne'
      refine (d2.sub ((d4.sub ((d2.pow 2).div d1 Fp)).const_mul (v ^ 2))).congr_deriv ?_
      simp only [Pi.pow_apply]; push_cast; field_simp; ring
    · have lim : Tendsto (fun u => M v h a u - v ^ 2 * M2 v h a u) (𝓝[>] a) (𝓝 0) := lim_to ((s1.sub_const (pasUp v h a)).sub ((s3.sub_const (pasUp2 v h a)).const_mul (v ^ 2))) (by ring)
      obtain ⟨u, ⟨hu, hut⟩, hN⟩ := near_of le_rfl lim (near t ht) hε
      refine ⟨u, hu, hut, hN.trans ?_⟩
      have := mul_nonneg (sq_nonneg v) (div_nonneg (sq_nonneg (M v h a u)) (F_pos hv hh ha hu).le)
      unfold bendV; linarith
    · have lim : Tendsto (fun t => bendV v (F v h a t) (M v h a t) (M2 v h a t)) atTop (𝓝 (bendV v (1 - pas v h a) (h / v - pasUp v h a) ((h / v + h ^ 2) / v ^ 2 - pasUp2 v h a))) :=
        (t1.sub_const _).sub (((t3.sub_const _).sub (((t1.sub_const _).pow 2).div (t0.sub_const _) Fo.ne')).const_mul (v ^ 2))
      obtain ⟨u, ⟨hu, htu⟩, hN⟩ := near_of oc.1 lim (far t ht) hε
      exact ⟨u, hu, htu, hN⟩
    · have t0 : 0 < t := ha.trans ht
      have u0 : 0 < u := ha.trans hu
      have ft := pasDens_pos (v := v) hh t0
      have fu := pasDens_pos (v := v) hh u0
      have h1 := r1 ht hu htu
      simp only at h1
      have h2 : t - v ^ 2 * (t - M v h a t / F v h a t) ^ 2 < 0 := by
        by_contra hc; have := mul_nonneg ft.le (not_lt.1 hc); linarith
      have h3 : 1 / v ^ 2 < (t - M v h a t / F v h a t) ^ 2 / t := by rw [div_lt_div_iff₀ (by positivity) t0]; linarith
      have h4 := h3.trans_le h1
      rw [div_lt_div_iff₀ (by positivity) u0] at h4
      exact mul_nonpos_of_nonneg_of_nonpos fu.le (by linarith)
  · refine second_claim (J := Ioo 0 b) (Q0 := pasDown2 v h b) hv hh (upper_finite hv hh) ?_ ordConnected_Ioo (fun t ht u hu => ⟨hu.1, hu.2.trans_lt ht.2⟩) (fun t ht ε hε => ?_) (found_second hv hh (ha.trans hab)) a ⟨ha, hab⟩
    · exact pas_pos hv hh (ha.trans hab)
    · obtain ⟨b0, b1, b2, b3, b4⟩ := tends_age hv hh (ha.trans hab) (𝓝[<] b) nhdsWithin_le_nhds
      have lim : Tendsto (fun u => (pasDown v h b - pasDown v h u) + (pas v h b - pas v h u) / h ^ 2 - h ^ 2 * (pasDown2 v h b - pasDown2 v h u)) (𝓝[<] b) (𝓝 0) := lim_to (((b2.const_sub _).add ((b0.const_sub _).div_const (h ^ 2))).sub ((b4.const_sub _).const_mul (h ^ 2))) (by ring)
      obtain ⟨u, hu, hN⟩ := near_of le_rfl lim (Ioo_mem_nhdsLT ht.2 : ∀ᶠ u in 𝓝[<] b, u ∈ Ioo t b) hε
      exact ⟨u, ⟨ht.1.trans hu.1, hu.2⟩, hu.1.le, hN⟩
  · refine up_then_down (J := Ioi a) (N := fun t => mixed v h (F v h a t) (M v h a t) (K v h a t)) (N' := fun t => pasDens v h t * (1 / (v * h) - (t - M v h a t / F v h a t) * (K v h a t / F v h a t - 1 / t))) ordConnected_Ioi (fun t ht => ?_) (fun t ht ε hε => ?_) (fun t ht ε hε => ?_) (fun t ht hn u hu htu => ?_) b hab
    · obtain ⟨d1, d2, d3, -⟩ := upper_slopes hv hh ha ht
      have Fp := (F_pos hv hh ha ht).ne'
      have t0 : t ≠ 0 := (ha.trans ht).ne'
      refine (((d1.div_const (v * h)).add d1).sub ((d2.mul d3).div d1 Fp)).congr_deriv ?_
      simp only [Pi.mul_apply]; field_simp; ring
    · have lim : Tendsto (fun u => -(t * K v h a u)) (𝓝[>] a) (𝓝 0) := lim_to ((s2.sub_const (pasDown v h a)).const_mul t).neg (by ring)
      obtain ⟨u, ⟨hu, hut⟩, hN⟩ := near_of le_rfl lim (near t ht) hε
      refine ⟨u, hu, hut, hN.trans ?_⟩
      have u0 : 0 < u := ha.trans hu
      have Fp := F_pos hv hh ha hu
      obtain ⟨-, m2, m3, -⟩ := means hv hh ha hu
      have K0 : 0 ≤ K v h a u := (div_pos Fp u0).le.trans m3
      have h1 : M v h a u * K v h a u / F v h a u ≤ t * K v h a u := by
        rw [div_le_iff₀ Fp]
        have := mul_le_mul_of_nonneg_right (m2.trans (mul_le_mul_of_nonneg_right hut Fp.le)) K0
        linarith
      have h2 : 0 ≤ F v h a u / (v * h) := by positivity
      unfold mixed; linarith
    · have lim : Tendsto (fun t => mixed v h (F v h a t) (M v h a t) (K v h a t)) atTop (𝓝 (mixed v h (1 - pas v h a) (h / v - pasUp v h a) ((1 + v * h) / h ^ 2 - pasDown v h a))) :=
        (((t0.sub_const _).div_const (v * h)).add (t0.sub_const _)).sub (((t1.sub_const _).mul (t2.sub_const _)).div (t0.sub_const _) Fo.ne')
      obtain ⟨u, ⟨hu, htu⟩, hN⟩ := near_of oc.2 lim (far t ht) hε
      exact ⟨u, hu, htu, hN⟩
    · have ft := pasDens_pos (v := v) hh (ha.trans ht)
      have fu := pasDens_pos (v := v) hh (ha.trans hu)
      have h1 := r2 ht hu htu
      simp only at h1
      have h2 : 1 / (v * h) - (t - M v h a t / F v h a t) * (K v h a t / F v h a t - 1 / t) < 0 := by
        by_contra hc; have := mul_nonneg ft.le (not_lt.1 hc); linarith
      exact mul_nonpos_of_nonneg_of_nonpos fu.le (by linarith)
  · have inside : ∀ t ∈ Ioi a, 0 ≤ pasDens v h t * ((t - M v h a t / F v h a t) * (K v h a t / F v h a t - 1 / t)) := fun t ht => by
      have t0 : 0 < t := ha.trans ht
      have Fp := F_pos hv hh ha ht
      obtain ⟨-, m2, m3, -⟩ := means hv hh ha ht
      have h1 : 0 ≤ t - M v h a t / F v h a t := by rw [sub_nonneg, div_le_iff₀ Fp]; exact m2
      have h2 : 0 ≤ K v h a t / F v h a t - 1 / t := by rw [sub_nonneg, div_le_div_iff₀ t0 Fp, one_mul]; rw [div_le_iff₀ t0] at m3; exact m3
      exact mul_nonneg (pasDens_pos hh t0).le (mul_nonneg h1 h2)
    have start : ∀ t ∈ Ioi a, ∀ ε > 0, ∃ u ∈ Ioi a, u ≤ t ∧ -ε ≤ against (F v h a u) (M v h a u) (K v h a u) := fun t ht ε hε => by
      have lim : Tendsto (fun u => -F v h a u) (𝓝[>] a) (𝓝 0) := lim_to (s0.sub_const (pas v h a)).neg (by ring)
      obtain ⟨u, ⟨hu, hut⟩, hN⟩ := near_of le_rfl lim (near t ht) hε
      refine ⟨u, hu, hut, hN.trans ?_⟩
      have Fp := F_pos hv hh ha hu
      obtain ⟨m1, -, m3, -⟩ := means hv hh ha hu
      have u0 : 0 < u := ha.trans hu
      have := div_nonneg (mul_nonneg ((mul_pos ha Fp).le.trans m1) ((div_pos Fp u0).le.trans m3)) Fp.le
      unfold against; linarith
    have d : ∀ t ∈ Ioi a, HasDerivAt (fun t => against (F v h a t) (M v h a t) (K v h a t)) (pasDens v h t * ((t - M v h a t / F v h a t) * (K v h a t / F v h a t - 1 / t))) t := fun t ht => by
      obtain ⟨d1, d2, d3, -⟩ := upper_slopes hv hh ha ht
      have Fp := (F_pos hv hh ha ht).ne'
      have t0 : t ≠ 0 := (ha.trans ht).ne'
      refine (((d2.mul d3).div d1 Fp).sub d1).congr_deriv ?_
      simp only [Pi.mul_apply]; field_simp; ring
    -- it only rises
    refine le_of_forall_pos_le_add fun ε hε => ?_
    obtain ⟨u, hu, hut, hN⟩ := start b hab ε hε
    have sub : Icc u b ⊆ Ioi a := fun x hx => lt_of_lt_of_le (mem_Ioi.1 hu) hx.1
    have m : MonotoneOn (fun t => against (F v h a t) (M v h a t) (K v h a t)) (Icc u b) := monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun x hx => (d x (sub hx)).continuousAt.continuousWithinAt) (fun x hx => (d x (sub (interior_subset hx))).differentiableAt.differentiableWithinAt) fun x hx => by
      rw [(d x (sub (interior_subset hx))).deriv]; exact inside x (sub (interior_subset hx))
    have := m (left_mem_Icc.2 hut) (right_mem_Icc.2 hut) hut
    simp only at this; linarith

/-- A unit still running at `a > 0`. -/
lemma open_good (hv : 0 < v) (hh : 0 < h) {a : ℝ} (ha : 0 < a) : Good v h (1 - pas v h a) (h / v - pasUp v h a) ((1 + v * h) / h ^ 2 - pasDown v h a) ((h / v + h ^ 2) / v ^ 2 - pasUp2 v h a) ((3 * ((1 + v * h) / h ^ 2) + v ^ 2) / h ^ 2 - pasDown2 v h a) := by
  obtain ⟨t0, t1, t2, t3, t4⟩ := at_infinity hv hh
  refine Good.of_limit (l := atTop) ((upper_open hv hh).chance a ha) (t0.sub_const _) (t1.sub_const _) (t2.sub_const _) (t3.sub_const _) (t4.sub_const _) ?_
  filter_upwards [eventually_gt_atTop a] with b hb using finite_good hv hh ha hb

/-- A unit found failed by `b`. -/
lemma found_good (hv : 0 < v) (hh : 0 < h) {b : ℝ} (hb : 0 < b) : Good v h (pas v h b) (pasUp v h b) (pasDown v h b) (pasUp2 v h b) (pasDown2 v h b) := by
  obtain ⟨z0, z1, z2, z3, z4⟩ := at_zero (v := v) hh
  refine Good.of_limit (l := 𝓝[>] 0) (pas_pos hv hh hb) (lim_to (z0.const_sub _) (sub_zero _)) (lim_to (z1.const_sub _) (sub_zero _)) (lim_to (z2.const_sub _) (sub_zero _)) (lim_to (z3.const_sub _) (sub_zero _)) (lim_to (z4.const_sub _) (sub_zero _)) ?_
  filter_upwards [Ioo_mem_nhdsGT hb] with a ha using finite_good hv hh ha.1 ha.2

/-- All ages. -/
lemma whole_good (hv : 0 < v) (hh : 0 < h) : Good v h 1 (h / v) ((1 + v * h) / h ^ 2) ((h / v + h ^ 2) / v ^ 2) ((3 * ((1 + v * h) / h ^ 2) + v ^ 2) / h ^ 2) := by
  obtain ⟨t0, t1, t2, t3, t4⟩ := at_infinity hv hh
  refine Good.of_limit (l := atTop) one_pos t0 t1 t2 t3 t4 ?_
  filter_upwards [eventually_gt_atTop 0] with b hb using found_good hv hh hb

/-! ## The chance of a range, as an integral -/

/-- The ages from `a` to `b`; `⊤` is no upper end. -/
def stretch (a : ℝ) (b : WithTop ℝ) : Set ℝ := {x | a < x ∧ (x : WithTop ℝ) < b}

/-- The chance that the age is between `a` and `b`: the integral of the density. -/
noncomputable def rangeChance (a : ℝ) (b : WithTop ℝ) (v h : ℝ) : ℝ := ∫ x in stretch a b, pasDens v h x

/-- The five numbers up to an end: 0 at the age 0, and those of the whole law with no end. -/
noncomputable def upTo (g : ℝ → ℝ → ℝ → ℝ) (whole : ℝ → ℝ → ℝ) (e : WithTop ℝ) (v h : ℝ) : ℝ := match e with
  | ⊤ => whole v h
  | (x : ℝ) => if x ≤ 0 then 0 else g v h x

noncomputable def cum := upTo pas fun _ _ => 1
noncomputable def cumUp := upTo pasUp fun v h => h / v
noncomputable def cumDown := upTo pasDown fun v h => (1 + v * h) / h ^ 2
noncomputable def cumUp2 := upTo pasUp2 fun v h => (h / v + h ^ 2) / v ^ 2
noncomputable def cumDown2 := upTo pasDown2 fun v h => (3 * ((1 + v * h) / h ^ 2) + v ^ 2) / h ^ 2

lemma cum_flows (e : WithTop ℝ) : Flows (cum e) (cumUp e) (cumDown e) (cumUp2 e) (cumDown2 e) := by
  induction e with
  | top => exact flows_infinity
  | coe x =>
    rcases le_or_gt x 0 with hx | hx
    · have e : ∀ g w, upTo g w (x : WithTop ℝ) = fun _ _ => 0 := fun g w => by funext v h; exact ite_eq_left hx
      unfold cum cumUp cumDown cumUp2 cumDown2
      simp only [e]; exact flows_zero
    · have e : ∀ g w, upTo g w (x : WithTop ℝ) = fun v h => g v h x := fun g w => by funext v h; exact ite_eq_right (not_le.2 hx)
      unfold cum cumUp cumDown cumUp2 cumDown2
      simp only [e]; exact flows_age hx

variable {a : ℝ} {b : WithTop ℝ}

/-- What the three claims say of every range. -/
theorem range_good (hv : 0 < v) (hh : 0 < h) (ha : 0 ≤ a) (hab : (a : WithTop ℝ) < b) :
    Good v h (cum b v h - cum a v h) (cumUp b v h - cumUp a v h) (cumDown b v h - cumDown a v h) (cumUp2 b v h - cumUp2 a v h) (cumDown2 b v h - cumDown2 a v h) := by
  have fin : ∀ {x : ℝ}, 0 < x → ∀ g w, upTo g w (x : WithTop ℝ) v h = g v h x := fun hx g w => ite_eq_right (not_le.2 hx)
  have zero : ∀ g w, upTo g w ((0 : ℝ) : WithTop ℝ) v h = 0 := fun g w => ite_eq_left le_rfl
  unfold cum cumUp cumDown cumUp2 cumDown2
  rcases eq_or_lt_of_le ha with rfl | ha
  · simp only [zero, sub_zero]
    induction b with
    | top => exact whole_good hv hh
    | coe b =>
      have hb : 0 < b := WithTop.coe_lt_coe.1 hab
      simp only [fin hb]; exact found_good hv hh hb
  · simp only [fin ha]
    induction b with
    | top => exact open_good hv hh ha
    | coe b =>
      have hb : a < b := WithTop.coe_lt_coe.1 hab
      simp only [fin (ha.trans hb)]; exact finite_good hv hh ha hb

/-- The integral of the density is what is written out. -/
theorem range_chance (hv : 0 < v) (hh : 0 < h) (ha : 0 ≤ a) (hab : (a : WithTop ℝ) < b) : rangeChance a b v h = cum b v h - cum a v h := by
  have cont : ContinuousOn (pasDens v h) (Ioi 0) := fun x hx => (slope_dens hx).continuousAt.continuousWithinAt
  -- the distribution function, 0 up to the age 0
  set G : ℝ → ℝ := fun x => if x ≤ 0 then 0 else pas v h x with hG
  have cG : ContinuousWithinAt G (Ici a) a := by
    rcases eq_or_lt_of_le ha with rfl | ha
    · rw [← continuousWithinAt_Ioi_iff_Ici]
      have : G 0 = 0 := ite_eq_left le_rfl
      unfold ContinuousWithinAt; rw [this]
      refine (at_zero (v := v) hh).1.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with x hx using (ite_eq_right (not_le.2 hx)).symm
    · refine ((slope_age hv hh ha).1.continuousAt.congr ?_).continuousWithinAt
      filter_upwards [lt_mem_nhds ha] with x hx using (ite_eq_right (not_le.2 hx)).symm
  have dG : ∀ x ∈ Ioi a, HasDerivAt G (pasDens v h x) x := fun x hx => by
    have x0 : 0 < x := ha.trans_lt hx
    refine (slope_age hv hh x0).1.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds x0] with y hy using ite_eq_right (not_le.2 hy)
  have pos : ∀ x ∈ Ioi a, 0 ≤ pasDens v h x := fun x hx => (pasDens_pos hh (ha.trans_lt hx)).le
  have lim : Tendsto G atTop (𝓝 1) := by
    refine (at_infinity hv hh).1.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with x hx using (ite_eq_right (not_le.2 hx)).symm
  have iG := integrableOn_Ioi_deriv_of_nonneg cG dG pos lim
  have open_ : ∫ x in Ioi a, pasDens v h x = 1 - G a := integral_Ioi_of_hasDerivAt_of_nonneg cG dG pos lim
  unfold rangeChance
  induction b with
  | top =>
    have e : stretch a ⊤ = Ioi a := by ext x; simp [stretch]
    rw [e, open_]; rfl
  | coe b =>
    have hb : a < b := WithTop.coe_lt_coe.1 hab
    have e : stretch a (b : WithTop ℝ) = Ioo a b := by ext x; simp [stretch]
    have b0 : 0 < b := ha.trans_lt hb
    have open_b : ∫ x in Ioi b, pasDens v h x = 1 - G b := integral_Ioi_of_hasDerivAt_of_nonneg (dG b hb).continuousAt.continuousWithinAt (fun x hx => dG x (hb.trans hx)) (fun x hx => pos x (hb.trans hx)) lim
    have two := setIntegral_union (Ioc_disjoint_Ioi (le_refl b)) measurableSet_Ioi (iG.mono_set Ioc_subset_Ioi_self) (iG.mono_set (Ioi_subset_Ioi hb.le)) (μ := volume)
    rw [Ioc_union_Ioi_eq_Ioi hb.le, open_, open_b, integral_Ioc_eq_integral_Ioo] at two
    rw [e]
    change _ = G b - G a
    linarith

/-! ## Theorem 13 -/

/-- The slopes of `log P` along a line, and the second: with the direction `(p, q)` it is `-p² bendV / P - q² bendH / P + 2 p q θ`, `0 ≤ θ ≤ 1`. -/
lemma along (ha : 0 ≤ a) (hab : (a : WithTop ℝ) < b) {x y : ℝ → ℝ} {p q : ℝ} (hx : ∀ t, HasDerivAt x p t) (hy : ∀ t, HasDerivAt y q t) :
    ∃ d1 d2 : ℝ → ℝ, ∀ t, 0 < x t → 0 < y t → HasDerivAt (fun t => log (rangeChance a b (x t) (y t))) (d1 t) t ∧
      (d1 t = p * (y t - x t * ((cumUp b (x t) (y t) - cumUp a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t)))) + q * (x t + 1 / y t - y t * ((cumDown b (x t) (y t) - cumDown a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t))))) ∧
      HasDerivAt d1 (d2 t) t ∧ d2 t = -(p ^ 2 * (bendV (x t) (cum b (x t) (y t) - cum a (x t) (y t)) (cumUp b (x t) (y t) - cumUp a (x t) (y t)) (cumUp2 b (x t) (y t) - cumUp2 a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t)))) -
        q ^ 2 * (bendH (y t) (cum b (x t) (y t) - cum a (x t) (y t)) (cumDown b (x t) (y t) - cumDown a (x t) (y t)) (cumDown2 b (x t) (y t) - cumDown2 a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t))) +
        2 * (p * q) * (x t * y t * mixed (x t) (y t) (cum b (x t) (y t) - cum a (x t) (y t)) (cumUp b (x t) (y t) - cumUp a (x t) (y t)) (cumDown b (x t) (y t) - cumDown a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t))) := by
  have fl := (cum_flows b).sub (cum_flows (a : WithTop ℝ))
  refine ⟨fun t => p * (y t - x t * ((cumUp b (x t) (y t) - cumUp a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t)))) + q * (x t + 1 / y t - y t * ((cumDown b (x t) (y t) - cumDown a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t)))), fun t => -(p ^ 2 * (bendV (x t) (cum b (x t) (y t) - cum a (x t) (y t)) (cumUp b (x t) (y t) - cumUp a (x t) (y t)) (cumUp2 b (x t) (y t) - cumUp2 a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t)))) - q ^ 2 * (bendH (y t) (cum b (x t) (y t) - cum a (x t) (y t)) (cumDown b (x t) (y t) - cumDown a (x t) (y t)) (cumDown2 b (x t) (y t) - cumDown2 a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t))) + 2 * (p * q) * (x t * y t * mixed (x t) (y t) (cum b (x t) (y t) - cum a (x t) (y t)) (cumUp b (x t) (y t) - cumUp a (x t) (y t)) (cumDown b (x t) (y t) - cumDown a (x t) (y t)) / (cum b (x t) (y t) - cum a (x t) (y t))), fun t h1 h2 => ⟨?_, rfl, ?_, rfl⟩⟩
  · obtain ⟨f1, -, -⟩ := fl _ _ _ _ _ (hx t) (hy t) h1 h2
    have Fp := (range_good h1 h2 ha hab).chance
    have near : (fun t => log (rangeChance a b (x t) (y t))) =ᶠ[𝓝 t] fun t => log (cum b (x t) (y t) - cum a (x t) (y t)) := by
      filter_upwards [(hx t).continuousAt.eventually (lt_mem_nhds h1), (hy t).continuousAt.eventually (lt_mem_nhds h2)] with s s1 s2
      rw [range_chance s1 s2 ha hab]
    refine ((f1.log Fp.ne').congr_of_eventuallyEq near).congr_deriv ?_
    have := Fp.ne'
    have := h2.ne'
    field_simp
  · obtain ⟨f1, f2, f3⟩ := fl _ _ _ _ _ (hx t) (hy t) h1 h2
    have Fp := (range_good h1 h2 ha hab).chance.ne'
    have x0 := h1.ne'
    have y0 := h2.ne'
    refine ((((hy t).sub ((hx t).mul (f2.div f1 Fp))).const_mul p).add ((((hx t).add ((hasDerivAt_const t (1 : ℝ)).div (hy t) y0)).sub ((hy t).mul (f3.div f1 Fp))).const_mul q)).congr_deriv ?_
    unfold bendV bendH mixed
    simp only [Pi.div_apply]
    generalize cum b (x t) (y t) - cum a (x t) (y t) = F at Fp ⊢
    generalize cumUp b (x t) (y t) - cumUp a (x t) (y t) = M
    generalize cumDown b (x t) (y t) - cumDown a (x t) (y t) = K
    generalize cumUp2 b (x t) (y t) - cumUp2 a (x t) (y t) = M2
    generalize cumDown2 b (x t) (y t) - cumDown2 a (x t) (y t) = K2
    generalize x t = X at x0 ⊢
    generalize y t = Y at y0 ⊢
    field_simp; ring

/-- The mixed slope is between 0 and 1. -/
lemma theta_between {F M K M2 K2 : ℝ} (hv : 0 < v) (hh : 0 < h) (g : Good v h F M K M2 K2) : 0 ≤ v * h * mixed v h F M K / F ∧ v * h * mixed v h F M K / F ≤ 1 := by
  refine ⟨div_nonneg (mul_nonneg (mul_pos hv hh).le g.third) g.chance.le, ?_⟩
  rw [div_le_one g.chance]
  have h1 := mul_nonneg (mul_pos hv hh).le g.fourth
  have hv' := hv.ne'
  have hh' := hh.ne'
  have e : v * h * mixed v h F M K = F - v * h * against F M K := by unfold mixed against; field_simp; ring
  linarith

/-- **Theorem 13** of gamma_beta_gompertz.rst, its last line. Let `P` be the chance that an InverseGaussian age is between `a` and `b`, `0 ≤ a < b ≤ ∞`, as a function of `v = √λ / μ` and `h = √λ`. Then `log P - (v + h)² / 4` is concave for `v, h > 0`. -/
theorem range_split (ha : 0 ≤ a) (hab : (a : WithTop ℝ) < b) : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} fun p => log (rangeChance a b p.1 p.2) - (p.1 + p.2) ^ 2 / 4 := by
  have hC : Convex ℝ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} := ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)).inter ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ))
  refine GeneralBest.concaveOn_of_lines hC fun z hz w hw => ?_
  set p := w.1 - z.1 with hp
  set q := w.2 - z.2 with hq
  have line : ∀ c d t : ℝ, HasDerivAt (fun t : ℝ => c + t * d) d t := fun c d t => by simpa using ((hasDerivAt_id t).mul_const d).const_add c
  obtain ⟨d1, d2, H⟩ := along ha hab (line z.1 p) (line z.2 q)
  have inn : ∀ t ∈ Icc (0 : ℝ) 1, 0 < z.1 + t * p ∧ 0 < z.2 + t * q := fun t ht => by
    have := hC hz hw (sub_nonneg.2 ht.2) ht.1 (by ring)
    refine ⟨lt_of_lt_of_eq this.1 ?_, lt_of_lt_of_eq this.2 ?_⟩
    · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul, hp]; ring
    · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul, hq]; ring
  refine ⟨fun t => d1 t - (z.1 + t * p + (z.2 + t * q)) * (p + q) / 2, fun t => d2 t - (p + q) * (p + q) / 2, fun t ht => ?_⟩
  obtain ⟨i1, i2⟩ := inn t ht
  obtain ⟨h1, -, h2, e2⟩ := H t i1 i2
  have s := (line z.1 p t).add (line z.2 q t)
  refine ⟨(h1.sub ((s.pow 2).div_const 4)).congr_deriv ?_, h2.sub ((s.mul_const (p + q)).div_const 2), ?_⟩
  · simp only [Pi.add_apply]; push_cast; ring
  · have g := range_good i1 i2 ha hab
    obtain ⟨t1, t2⟩ := theta_between i1 i2 g
    have b1 := mul_nonneg (sq_nonneg p) (div_nonneg g.first g.chance.le)
    have b2 := mul_nonneg (sq_nonneg q) (div_nonneg g.second g.chance.le)
    simp only at e2 ⊢
    rw [e2]
    revert t1 t2
    generalize (z.1 + t * p) * (z.2 + t * q) * mixed (z.1 + t * p) (z.2 + t * q) (cum b (z.1 + t * p) (z.2 + t * q) - cum a (z.1 + t * p) (z.2 + t * q)) (cumUp b (z.1 + t * p) (z.2 + t * q) - cumUp a (z.1 + t * p) (z.2 + t * q)) (cumDown b (z.1 + t * p) (z.2 + t * q) - cumDown a (z.1 + t * p) (z.2 + t * q)) / (cum b (z.1 + t * p) (z.2 + t * q) - cum a (z.1 + t * p) (z.2 + t * q)) = θ
    intro t1 t2
    have b3 : 2 * (p * q) * θ ≤ (p + q) * (p + q) / 2 := by
      rcases le_total (p * q) 0 with hs | hs
      · have := mul_nonpos_of_nonpos_of_nonneg hs t1; nlinarith [mul_self_nonneg (p + q)]
      · have := mul_le_mul_of_nonneg_left t2 hs; nlinarith [sq_nonneg (p - q)]
    linarith

/-- **Theorem 13** of gamma_beta_gompertz.rst: the second derivatives. For `v, h > 0` the log of the chance `P` of a range of ages has slopes in `v` and in `h`; that in `v` has a slope of at most 0 in `v`, that in `h` one of at most 0 in `h`, and the mixed one, taken either way, is between 0 and 1. -/
theorem range_second_slopes (ha : 0 ≤ a) (hab : (a : WithTop ℝ) < b) : ∃ Lv Lh : ℝ → ℝ → ℝ, ∀ v h, 0 < v → 0 < h →
    HasDerivAt (fun v => log (rangeChance a b v h)) (Lv v h) v ∧ HasDerivAt (fun h => log (rangeChance a b v h)) (Lh v h) h ∧
      (∃ s ≤ 0, HasDerivAt (fun v => Lv v h) s v) ∧ (∃ s ≤ 0, HasDerivAt (fun h => Lh v h) s h) ∧ ∃ θ ∈ Icc (0 : ℝ) 1, HasDerivAt (fun h => Lv v h) θ h ∧ HasDerivAt (fun v => Lh v h) θ v := by
  set P : ℝ → ℝ → ℝ := fun v h => cum b v h - cum a v h with hP
  set A : ℝ → ℝ → ℝ := fun v h => h - v * ((cumUp b v h - cumUp a v h) / P v h) with hA
  set B : ℝ → ℝ → ℝ := fun v h => v + 1 / h - h * ((cumDown b v h - cumDown a v h) / P v h) with hB
  refine ⟨A, B, fun v h hv hh => ?_⟩
  have g := range_good hv hh ha hab
  have cst : ∀ c t : ℝ, HasDerivAt (fun _ : ℝ => c) 0 t := fun c t => hasDerivAt_const t c
  have idd : ∀ t : ℝ, HasDerivAt (fun t : ℝ => t) 1 t := fun t => hasDerivAt_id t
  obtain ⟨dv, dv2, Hv⟩ := along ha hab idd (cst h)
  obtain ⟨dh, dh2, Hh⟩ := along ha hab (cst v) idd
  obtain ⟨v1, -, v3, ev2⟩ := Hv v hv hh
  obtain ⟨h1, -, h3, eh2⟩ := Hh h hv hh
  have ev : ∀ v, 0 < v → dv v = A v h := fun v hv => by rw [(Hv v hv hh).2.1]; simp only [hA, hP]; ring
  have eh : ∀ h, 0 < h → dh h = B v h := fun h hh => by rw [(Hh h hv hh).2.1]; simp only [hB, hP]; ring
  have nv : (fun v => A v h) =ᶠ[𝓝 v] dv := by filter_upwards [lt_mem_nhds hv] with w hw using (ev w hw).symm
  have nh : (fun h => B v h) =ᶠ[𝓝 h] dh := by filter_upwards [lt_mem_nhds hh] with w hw using (eh w hw).symm
  have fl := (cum_flows b).sub (cum_flows (a : WithTop ℝ))
  have Fp := g.chance.ne'
  have hv' := hv.ne'
  have hh' := hh.ne'
  refine ⟨by rw [← ev v hv]; exact v1, by rw [← eh h hh]; exact h1, ⟨_, ?_, v3.congr_of_eventuallyEq nv⟩, ⟨_, ?_, h3.congr_of_eventuallyEq nh⟩, _, theta_between hv hh g, ?_, ?_⟩
  · rw [ev2]; have := div_nonneg g.first g.chance.le; simp only [mul_zero, zero_mul, add_zero]; nlinarith
  · rw [eh2]; have := div_nonneg g.second g.chance.le; simp only [mul_zero, zero_mul, add_zero]; nlinarith
  · obtain ⟨f1, f2, -⟩ := fl _ _ _ _ _ (cst v h) (idd h) hv hh
    refine ((idd h).sub ((cst v h).mul (f2.div f1 Fp))).congr_deriv ?_
    unfold mixed; simp only [Pi.div_apply]
    generalize cum b v h - cum a v h = F at Fp ⊢
    generalize cumUp b v h - cumUp a v h = M
    generalize cumDown b v h - cumDown a v h = K
    field_simp; ring
  · obtain ⟨f1, -, f3⟩ := fl _ _ _ _ _ (idd v) (cst h v) hv hh
    refine (((idd v).add (cst (1 / h) v)).sub ((cst h v).mul (f3.div f1 Fp))).congr_deriv ?_
    unfold mixed; simp only [Pi.div_apply]
    generalize cum b v h - cum a v h = F at Fp ⊢
    generalize cumUp b v h - cumUp a v h = M
    generalize cumDown b v h - cumDown a v h = K
    field_simp; ring

end Surpyval.GammaBetaGompertzPassageRange

#print axioms Surpyval.GammaBetaGompertzPassageRange.range_split
#print axioms Surpyval.GammaBetaGompertzPassageRange.range_second_slopes
