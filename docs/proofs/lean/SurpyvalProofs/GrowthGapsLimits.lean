import SurpyvalProofs.GrowthGapsCeiling

/-!
# LittlewoodVerrall: when there is a best fit

Theorems 17 and 19a of `docs/proofs/growth.rst`, and the last step of Theorem 19. `growth_gap_continuous`, `growth_gap_zero_first`, `growth_gap_zero_last`: `P` at the edges of the triangle. `growth_gap_exists_iff`: there is a best fit exactly if some model is at least as likely as every point of the sides that are limits.
`growth_gap_none`: that there is none. `growth_gap_means`, `growth_gap_enough`: gaps that are more scattered than exponential ones.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthGapsLimits

open GrowthGapsModel GrowthGapsCeiling

variable {ι : Type*} [Fintype ι] {D : GapData ι}

/-- The closed triangle. -/
def Triangle : Set (ℝ × ℝ × ℝ) := {x | 0 ≤ x.1 ∧ 0 ≤ x.2.1 ∧ 0 ≤ x.2.2 ∧ x.1 + x.2.1 + x.2.2 = 1}

/-- The part of it where `P` has a value: without the side `x₀ = 0`, and without `x₁ = 0` if time has passed since the last failure. -/
def Valued (D : GapData ι) : Set (ℝ × ℝ × ℝ) := {x | x ∈ Finite D ∧ x.1 + x.2.1 + x.2.2 = 1}

/-- The points of its sides, which are no models: exponential gaps at `x₂ = 0`, and `ψ` falling to 0 at the next gap at `x₁ = 0`. -/
def Sides (D : GapData ι) : Set (ℝ × ℝ × ℝ) := {x | x ∈ Valued D ∧ (x.2.2 = 0 ∨ x.2.1 = 0)}

lemma triangle_compact : IsCompact Triangle := by
  have c : IsClosed Triangle := by
    have e : Triangle = {x : ℝ × ℝ × ℝ | 0 ≤ x.1} ∩ ({x | 0 ≤ x.2.1} ∩ ({x | 0 ≤ x.2.2} ∩ {x | x.1 + x.2.1 + x.2.2 = 1})) := by ext; simp [Triangle]
    rw [e]
    exact (isClosed_le continuous_const continuous_fst).inter ((isClosed_le continuous_const continuous_snd.fst).inter ((isClosed_le continuous_const continuous_snd.snd).inter (isClosed_eq (by fun_prop) continuous_const)))
  refine (isCompact_Icc (a := ((0, 0, 0) : ℝ × ℝ × ℝ)) (b := (1, 1, 1))).of_isClosed_subset c fun x ⟨a, b, d, e⟩ => ?_
  exact ⟨⟨a, b, d⟩, ⟨by show x.1 ≤ 1; linarith, by show x.2.1 ≤ 1; linarith, by show x.2.2 ≤ 1; linarith⟩⟩

lemma valued_sub : Valued D ⊆ Triangle := fun _ hx => ⟨hx.1.1.le, hx.1.2.1, hx.1.2.2.2, hx.2⟩

/-- A function on a part of a compact set that goes to minus infinity at the rest of it has a highest value. -/
lemma exists_highest_of_falls {X : Type*} [TopologicalSpace X] [T2Space X] {C U : Set X} {f : X → ℝ} (hC : IsCompact C) (hU : U ⊆ C) (hf : ContinuousOn f U) (hz : ∀ z ∈ C, z ∉ U → Tendsto f (𝓝[U] z) atBot) (hne : U.Nonempty) : ∃ x ∈ U, ∀ y ∈ U, f y ≤ f x := by
  obtain ⟨u, hu⟩ := hne
  set B := {x | x ∈ U ∧ f u ≤ f x} with hB
  have BU : B ⊆ U := fun _ hx => hx.1
  have cl : IsClosed B := by
    refine isClosed_of_closure_subset fun z z' => ?_
    have nb := mem_closure_iff_nhdsWithin_neBot.1 z'
    have zC : z ∈ C := hC.isClosed.closure_subset (closure_mono (BU.trans hU) z')
    have ge : ∀ᶠ x in 𝓝[B] z, f u ≤ f x := by filter_upwards [self_mem_nhdsWithin] with x hx using hx.2
    by_cases zU : z ∈ U
    · exact ⟨zU, ge_of_tendsto ((hf z zU).mono_left (nhdsWithin_mono z BU)) ge⟩
    · have := ((hz z zC zU).mono_left (nhdsWithin_mono z BU)).eventually (eventually_lt_atBot (f u))
      obtain ⟨x, h1, h2⟩ := (this.and ge).exists
      exact absurd h1 (not_lt.2 h2)
  obtain ⟨x, hx, top⟩ := (hC.of_isClosed_subset cl (BU.trans hU)).exists_isMaxOn ⟨u, hu, le_rfl⟩ (hf.mono BU)
  refine ⟨x, hx.1, fun y hy => ?_⟩
  by_cases g : f u ≤ f y
  · exact top ⟨hy, g⟩
  · exact (not_le.1 g).le.trans hx.2

section

variable (h : D.Legal)

include h

/-- **Theorem 17** of growth.rst: `P` is continuous where it has a value, on the side `x₂ = 0` too, and, where no time has passed since the last failure, on the side `x₁ = 0`. -/
theorem growth_gap_continuous : ContinuousOn (gapP D) (Finite D) := by
  have ec : ∀ g u, Continuous (ell g u) := fun g u => by unfold ell; fun_prop
  have cF : ContinuousOn (gapF D) (Finite D) := (continuousOn_finsetSum _ fun i _ => (ec (D.g i) (D.t i)).continuousOn.log fun x hx => (form_pos' h hx i).ne').neg
  have cA : ContinuousOn (gapA D) (Finite D) := by
    refine continuousOn_finsetSum _ fun i _ => ?_
    by_cases hi : D.tt i = 0
    · simp only [hi, intervalIntegral.integral_same]; exact continuousOn_const
    intro x hx
    have b0 : 0 < ell (D.gg i) 0 x := form_pos h hx i hi le_rfl
    have near : ∀ᶠ y in 𝓝[Finite D] x, ell (D.gg i) 0 x / 2 < ell (D.gg i) 0 y := ((ec _ _).continuousWithinAt (s := Finite D) (x := x)).eventually (lt_mem_nhds (half_lt_self b0))
    refine intervalIntegral.continuousWithinAt_of_dominated_interval (bound := fun _ => (ell (D.gg i) 0 x / 2)⁻¹) ?_ ?_ intervalIntegrable_const ?_
    · filter_upwards [self_mem_nhdsWithin] with y hy
      exact (form_ii' h hy i).aestronglyMeasurable_restrict_uIoc
    · filter_upwards [near, self_mem_nhdsWithin] with y hy hyF
      refine Eventually.of_forall fun u hu => ?_
      rw [uIoc_of_le (tt_nonneg h i)] at hu
      rw [norm_of_nonneg (inv_pos.2 (form_pos h hyF i hi hu.1.le)).le]
      refine inv_anti₀ (half_pos b0) (hy.le.trans ?_)
      have := mul_nonneg hyF.2.2.2 hu.1.le
      unfold ell; linarith
    · refine Eventually.of_forall fun u hu => ?_
      rw [uIoc_of_le (tt_nonneg h i)] at hu
      exact ((ec _ u).continuousWithinAt).inv₀ (form_pos h hx i hi hu.1.le).ne'
  exact cF.sub (continuousOn_const.mul (cA.log fun x hx => (gapA_pos h hx).ne'))

/-- As `s` goes to 0 from above, `log (1 + t / s)` grows without bound, and so does its log. -/
lemma log_log_top {t : ℝ} (ht : 0 < t) : Tendsto (fun s : ℝ => log (log (1 + t / s))) (𝓝[>] 0) atTop := by
  refine tendsto_log_atTop.comp (tendsto_log_atTop.comp (tendsto_atTop_add_const_left _ _ ?_))
  have := (tendsto_inv_nhdsGT_zero (𝕜 := ℝ)).const_mul_atTop ht
  exact this.congr fun s => (div_eq_mul_inv t s).symm

omit h in
/-- An integral with a coefficient of 1 at most is at least that with 1. -/
lemma int_ge {a b s : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (h1 : b ≤ 1) (hs : 0 ≤ s) : log (1 + s / a) ≤ ∫ u in (0:ℝ)..s, (a + b * u)⁻¹ := by
  have e := cell_int ha one_pos hs
  rw [div_one, one_mul] at e
  rw [← e]
  have c : ∀ b : ℝ, 0 ≤ b → IntervalIntegrable (fun u => (a + b * u)⁻¹) volume 0 s := fun b hb => by
    have k : Continuous fun u : ℝ => a + b * u := by fun_prop
    refine (k.continuousOn.inv₀ fun u hu => ?_).intervalIntegrable
    rw [uIcc_of_le hs] at hu
    have := mul_nonneg hb hu.1
    exact (show 0 < a + b * u by linarith).ne'
  refine intervalIntegral.integral_mono_on hs (c 1 zero_le_one) (c b hb) fun u hu => inv_anti₀ ?_ ?_
  · have := mul_nonneg hb hu.1; linarith
  · have := mul_le_mul_of_nonneg_right h1 hu.1; linarith

/-- **Theorem 17** of growth.rst: at every point of the side `x₀ = 0`, with both corners, `P` goes to minus infinity. -/
theorem growth_gap_zero_first {z : ℝ × ℝ × ℝ} (hz : z ∈ Triangle) (h0 : z.1 = 0) : Tendsto (gapP D) (𝓝[Valued D] z) atBot := by
  classical
  obtain ⟨-, z1, z2, zs⟩ := hz
  have t1 := h.t_pos D.first
  have n0 := card_pos h
  have n1 : (0:ℝ) < Fintype.card ι - 1 := by
    obtain ⟨i, hi⟩ := h.two
    have : 1 < Fintype.card ι := Fintype.one_lt_card_iff.2 ⟨i, D.first, hi⟩
    have : (1:ℝ) < Fintype.card ι := by exact_mod_cast this
    linarith
  -- the other logs have a limit
  have ec : ∀ g u, Continuous (ell g u) := fun g u => by unfold ell; fun_prop
  have pos : ∀ i ∈ Finset.univ.erase D.first, 0 < ell (D.g i) (D.t i) z := fun i hi => by
    have g0 := h.g_pos i (Finset.ne_of_mem_erase hi)
    have t0 := h.t_pos i
    unfold ell; rw [h0]
    rcases z1.eq_or_lt with e | l
    · have : z.2.2 = 1 := by linarith
      rw [← e, this]; linarith
    · have := mul_pos l g0; have := mul_nonneg z2 t0.le; linarith
  have lim : Tendsto (fun x => ∑ i ∈ Finset.univ.erase D.first, log (ell (D.g i) (D.t i) x)) (𝓝[Valued D] z) (𝓝 (∑ i ∈ Finset.univ.erase D.first, log (ell (D.g i) (D.t i) z))) :=
    tendsto_finsetSum _ fun i hi => (((ec _ _).tendsto z).mono_left nhdsWithin_le_nhds).log (pos i hi).ne'
  have x0 : Tendsto (fun x : ℝ × ℝ × ℝ => x.1) (𝓝[Valued D] z) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, by filter_upwards [self_mem_nhdsWithin] with x hx using hx.1.1⟩
    have := (continuous_fst.tendsto z).mono_left (nhdsWithin_le_nhds (s := Valued D))
    rwa [h0] at this
  have top := ((log_log_top h t1).comp x0).const_mul_atTop n1
  have low := (tendsto_atBot_add_const_right _ (-log (D.t D.first)) (tendsto_neg_atTop_atBot.comp top)).atBot_add lim.neg
  refine tendsto_atBot_mono' _ ?_ low
  filter_upwards [self_mem_nhdsWithin] with x hx
  have hF := hx.1
  have r0 : 0 < x.1 + x.2.2 * D.t D.first := by have := mul_nonneg hF.2.2.2 t1.le; linarith [hF.1]
  have x2 : x.2.2 ≤ 1 := by linarith [hx.2, hF.1, hF.2.1]
  have a1 : log (1 + D.t D.first / x.1) ≤ gapA D x := (int_ge hF.1 hF.2.2.2 x2 t1.le).trans (first_part h hF)
  have B0 : 0 < log (1 + D.t D.first / x.1) := log_pos (by have := div_pos t1 hF.1; linarith)
  have a2 : D.t D.first / (x.1 + x.2.2 * D.t D.first) ≤ gapA D x := by
    refine le_trans ?_ (first_part h hF)
    have : ∫ _u in (0:ℝ)..(D.t D.first), (x.1 + x.2.2 * D.t D.first)⁻¹ = D.t D.first / (x.1 + x.2.2 * D.t D.first) := by rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero, div_eq_mul_inv]
    rw [← this]
    have ii := form_ii' h hF (some D.first)
    refine intervalIntegral.integral_mono_on t1.le intervalIntegrable_const (ii.congr fun u _ => ?_) fun u hu => ?_
    · rw [show D.gg (some D.first) = D.g D.first from rfl, first_form h]
    · refine inv_anti₀ ?_ ?_
      · have := mul_nonneg hF.2.2.2 hu.1; linarith [hF.1]
      · have := mul_le_mul_of_nonneg_left hu.2 hF.2.2.2; linarith
  have b1 := log_le_log B0 a1
  have b2 := log_le_log (div_pos t1 r0) a2
  rw [log_div t1.ne' r0.ne'] at b2
  have d : gapF D x = -(log (x.1 + x.2.2 * D.t D.first) + ∑ i ∈ Finset.univ.erase D.first, log (ell (D.g i) (D.t i) x)) := by
    unfold gapF
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ D.first), first_form h]
  have := mul_le_mul_of_nonneg_left b1 n1.le
  unfold gapP; rw [d]
  simp only [Function.comp]
  linarith

/-- **Theorem 17** of growth.rst: where time has passed since the last failure, `P` goes to minus infinity at every point of the side `x₁ = 0`. -/
theorem growth_gap_zero_last (hs : 0 < D.since) {z : ℝ × ℝ × ℝ} (hz : z ∈ Triangle) (h0 : 0 < z.1) (h1 : z.2.1 = 0) : Tendsto (gapP D) (𝓝[Valued D] z) atBot := by
  obtain ⟨-, z1, z2, zs⟩ := hz
  have n0 := card_pos h
  have ec : ∀ g u, Continuous (ell g u) := fun g u => by unfold ell; fun_prop
  have pos : ∀ i, 0 < ell (D.g i) (D.t i) z := fun i => by
    have := mul_pos h0 (sub_pos.2 (h.g_lt i)); have := mul_nonneg z2 (h.t_pos i).le
    unfold ell; rw [h1]; linarith
  have lim : Tendsto (gapF D) (𝓝[Valued D] z) (𝓝 (gapF D z)) := (tendsto_finsetSum _ fun i _ => (((ec _ _).tendsto z).mono_left nhdsWithin_le_nhds).log (pos i).ne').neg
  have x1 : Tendsto (fun x : ℝ × ℝ × ℝ => x.2.1) (𝓝[Valued D] z) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, by filter_upwards [self_mem_nhdsWithin] with x hx using hx.1.2.2.1.resolve_right hs.ne'⟩
    have := (continuous_snd.fst.tendsto z).mono_left (nhdsWithin_le_nhds (s := Valued D))
    rwa [h1] at this
  have top := ((log_log_top h hs).comp x1).const_mul_atTop n0
  have low := (tendsto_neg_atTop_atBot.comp top).atBot_add lim
  refine tendsto_atBot_mono' _ ?_ low
  filter_upwards [self_mem_nhdsWithin] with x hx
  have hF := hx.1
  have p := hF.2.2.1.resolve_right hs.ne'
  have x2 : x.2.2 ≤ 1 := by linarith [hx.2, hF.1, hF.2.1]
  have a : log (1 + D.since / x.2.1) ≤ gapA D x := by
    refine (int_ge p hF.2.2.2 x2 hs.le).trans ?_
    have := Finset.single_le_sum (f := fun i => ∫ u in (0:ℝ)..(D.tt i), (ell (D.gg i) u x)⁻¹) (fun i _ => ?_) (Finset.mem_univ (none : Option ι))
    · refine le_trans (le_of_eq ?_) this
      refine intervalIntegral.integral_congr fun u _ => ?_
      simp only [ell, GapData.gg]; ring_nf
    · by_cases hi : D.tt i = 0
      · simp only [hi, intervalIntegral.integral_same]; exact le_rfl
      · exact intervalIntegral.integral_nonneg (tt_nonneg h i) fun u hu => (inv_pos.2 (form_pos h hF i hi hu.1)).le
  have B0 : 0 < log (1 + D.since / x.2.1) := log_pos (by have := div_pos hs p; linarith)
  have := mul_le_mul_of_nonneg_left (log_le_log B0 a) n0.le
  unfold gapP
  simp only [Function.comp]
  linarith

/-- At the rest of the closed triangle `P` goes to minus infinity. -/
lemma falls_outside {z : ℝ × ℝ × ℝ} (hz : z ∈ Triangle) (hn : z ∉ Valued D) : Tendsto (gapP D) (𝓝[Valued D] z) atBot := by
  rcases hz.1.eq_or_lt with e | l
  · exact growth_gap_zero_first h hz e.symm
  · have q : ¬(0 < z.2.1 ∨ D.since = 0) := fun q => hn ⟨⟨l, hz.2.1, q, hz.2.2.1⟩, hz.2.2.2⟩
    push Not at q
    exact growth_gap_zero_last h (h.since_nonneg.lt_of_ne' q.2) hz l (le_antisymm q.1 hz.2.1)

lemma models_valued : (Models : Set (ℝ × ℝ × ℝ)) ⊆ Valued D := fun _ hx => ⟨models_finite hx, hx.2.2.2⟩

/-- A point of a side is the limit of models. -/
lemma side_le {x y : ℝ × ℝ × ℝ} (hy : y ∈ Valued D) (hb : ∀ z ∈ Models, gapP D z ≤ gapP D x) : gapP D y ≤ gapP D x := by
  have t : Tendsto (fun s : ℝ => (1 - s) • y + s • ((1/3, 1/3, 1/3) : ℝ × ℝ × ℝ)) (𝓝[>] 0) (𝓝[Finite D] y) := by
    have mem : ∀ s ∈ Ioo (0:ℝ) 1, (1 - s) • y + s • ((1/3, 1/3, 1/3) : ℝ × ℝ × ℝ) ∈ Models := fun s hs => by
      obtain ⟨⟨a, b, -, d⟩, e⟩ := hy
      have q : 0 < 1 - s := sub_pos.2 hs.2
      have a' := mul_nonneg q.le a.le; have b' := mul_nonneg q.le b; have d' := mul_nonneg q.le d
      refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
      · linarith [hs.1]
      · linarith [hs.1]
      · linarith [hs.1]
      · linear_combination (1 - s) * e
    refine tendsto_nhdsWithin_iff.2 ⟨?_, by filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with s hs using models_finite (mem s hs)⟩
    have c : Continuous fun s : ℝ => (1 - s) • y + s • ((1/3, 1/3, 1/3) : ℝ × ℝ × ℝ) := by fun_prop
    have := c.tendsto 0
    simp only [sub_zero, one_smul, zero_smul, add_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  refine le_of_tendsto (((growth_gap_continuous h) y hy.1).tendsto.comp t) ?_
  filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with s hs
  refine hb _ ?_
  obtain ⟨⟨a, b, -, d⟩, e⟩ := hy
  have q : 0 < 1 - s := sub_pos.2 hs.2
  have a' := mul_nonneg q.le a.le; have b' := mul_nonneg q.le b; have d' := mul_nonneg q.le d
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  · linarith [hs.1]
  · linarith [hs.1]
  · linarith [hs.1]
  · linear_combination (1 - s) * e

/-- A best fit of the gaps as they are is a highest point of `P`. -/
lemma best_iff_highest : (∃ α p₀ p₁, IsGapBest D α p₀ p₁) ↔ Highest D := by
  have e : D.over 1 = D := by cases D; simp [GapData.over]
  have := growth_gap_best_iff h one_pos
  rwa [e] at this

/-- **Theorem 17** of growth.rst. There is a best fit if and only if some model is at least as likely as every point of the side `x₂ = 0` and, where no time has passed since the last failure, of the side `x₁ = 0`. -/
theorem growth_gap_exists_iff : (∃ α p₀ p₁, IsGapBest D α p₀ p₁) ↔ ∃ x ∈ Models, ∀ y ∈ Sides D, gapP D y ≤ gapP D x := by
  rw [best_iff_highest h]
  constructor
  · rintro ⟨x, hx, hb⟩
    exact ⟨x, hx, fun y hy => side_le h hy.1 hb⟩
  · rintro ⟨x, hx, hb⟩
    obtain ⟨m, hm, top⟩ := exists_highest_of_falls triangle_compact valued_sub ((growth_gap_continuous h).mono fun _ hx => hx.1) (fun z hz hn => falls_outside h hz hn) ⟨x, models_valued h hx⟩
    by_cases e : m.2.2 = 0 ∨ m.2.1 = 0
    · exact ⟨x, hx, fun y hy => (top y (models_valued h hy)).trans (hb m ⟨hm, e⟩)⟩
    · push Not at e
      exact ⟨m, ⟨hm.1.1, hm.1.2.1.lt_of_ne' e.2, hm.1.2.2.2.lt_of_ne' e.1, hm.2⟩, fun y hy => top y (models_valued h hy)⟩

/-- **Theorem 19** of growth.rst, the last step: if every model is less likely than some point of the sides, there is no best fit. A model is that where one of the two slopes is below 0 (`growth_gap_first_falls`, `growth_gap_last_falls`), or in a triangle with a ceiling below the highest value on the sides (`growth_gap_ceiling`). -/
theorem growth_gap_none (hn : ∀ x ∈ Models, ∃ y ∈ Sides D, gapP D x < gapP D y) : ¬∃ α p₀ p₁, IsGapBest D α p₀ p₁ := by
  rw [growth_gap_exists_iff h]
  rintro ⟨x, hx, hb⟩
  obtain ⟨y, hy, lt⟩ := hn x hx
  exact absurd (hb y hy) (not_le.2 lt)

/-! ## Enough for a best fit -/

/-- The log-likelihood of exponential gaps with means that go in a line from `y0`, at the first gap, to `y1`, at the next one. -/
noncomputable def expLik (D : GapData ι) (y0 y1 : ℝ) : ℝ := -∑ i, log (psi y0 y1 (D.g i)) - ∑ i, D.tt i / psi y0 y1 (D.gg i)

/-- The most likely ones. -/
def BestMeans (D : GapData ι) (y0 y1 : ℝ) : Prop := (0 < y0 ∧ 0 < y1) ∧ ∀ y0' y1', 0 < y0' → 0 < y1' → expLik D y0' y1' ≤ expLik D y0 y1

lemma ratio_pos {y0 y1 : ℝ} (h0 : 0 < y0) (h1 : 0 < y1) : 0 < ∑ i, D.tt i / psi y0 y1 (D.gg i) := by
  rw [← (side_parts h h0 h1).1]; exact gapA_pos h (side_finite h h0 h1)

/-- On the side `x₂ = 0` `P` is the log-likelihood of exponential gaps at the best scale. -/
lemma exp_profile {y0 y1 : ℝ} (h0 : 0 < y0) (h1 : 0 < y1) : expLik D y0 y1 = gapP D (y0, y1, 0) + (Fintype.card ι * log (Fintype.card ι) - Fintype.card ι) -
    Fintype.card ι * ((∑ i, D.tt i / psi y0 y1 (D.gg i)) / Fintype.card ι - 1 - log ((∑ i, D.tt i / psi y0 y1 (D.gg i)) / Fintype.card ι)) := by
  have n0 := card_pos h
  have Q := ratio_pos h h0 h1
  have f : gapF D (y0, y1, 0) = -∑ i, log (psi y0 y1 (D.g i)) := by
    unfold gapF; congr 1; refine Finset.sum_congr rfl fun i _ => ?_; congr 1; unfold ell psi; ring
  unfold expLik gapP
  rw [f, (side_parts h h0 h1).1, log_div Q.ne' n0.ne']
  field_simp; ring

lemma side_scale {y0 y1 r : ℝ} (h0 : 0 < y0) (h1 : 0 < y1) (hr : 0 < r) : gapP D (r * y0, r * y1, 0) = gapP D (y0, y1, 0) := by
  have := gapP_scale (gapA_pos h (side_finite h h0 h1)) (fun i => form_pos' h (side_finite h h0 h1) i) hr
  simpa using this

/-- For the most likely means the sum of the ratios is `n`, and `P` is highest on the side. -/
lemma means_ratio {y0 y1 : ℝ} (hb : BestMeans D y0 y1) : ∑ i, D.tt i / psi y0 y1 (D.gg i) = Fintype.card ι ∧ ∀ y0' y1', 0 < y0' → 0 < y1' → gapP D (y0', y1', 0) ≤ gapP D (y0, y1, 0) := by
  obtain ⟨⟨h0, h1⟩, top⟩ := hb
  have n0 := card_pos h
  -- a mean at its best scale
  have scaled : ∀ {y0' y1' : ℝ}, 0 < y0' → 0 < y1' → gapP D (y0', y1', 0) + (Fintype.card ι * log (Fintype.card ι) - Fintype.card ι) ≤ expLik D y0 y1 := fun {y0' y1'} k0 k1 => by
    set Q := ∑ i, D.tt i / psi y0' y1' (D.gg i) with hQ
    have Q0 : 0 < Q := ratio_pos h k0 k1
    have r0 : 0 < Q / Fintype.card ι := div_pos Q0 n0
    have := top _ _ (mul_pos r0 k0) (mul_pos r0 k1)
    rw [exp_profile h (mul_pos r0 k0) (mul_pos r0 k1), side_scale h k0 k1 r0] at this
    have e : ∑ i, D.tt i / psi (Q / Fintype.card ι * y0') (Q / Fintype.card ι * y1') (D.gg i) = Fintype.card ι := by
      have g : ∀ i, D.tt i / psi (Q / Fintype.card ι * y0') (Q / Fintype.card ι * y1') (D.gg i) = D.tt i / psi y0' y1' (D.gg i) * (Fintype.card ι / Q) := fun i => by
        rw [show psi (Q / Fintype.card ι * y0') (Q / Fintype.card ι * y1') (D.gg i) = Q / Fintype.card ι * psi y0' y1' (D.gg i) by unfold psi; ring]
        have := (psi_pos k0 k1 (gg_range h i).1 (gg_range h i).2).ne'
        have := Q0.ne'; have := n0.ne'
        field_simp
      simp only [g]; rw [← Finset.sum_mul, ← hQ]; field_simp
    rw [e, div_self n0.ne', log_one] at this
    linarith
  have own := scaled h0 h1
  rw [exp_profile h h0 h1] at own
  have Q0 := ratio_pos h h0 h1
  set Q := ∑ i, D.tt i / psi y0 y1 (D.gg i)
  have ρ0 : 0 < Q / Fintype.card ι := div_pos Q0 n0
  have one : Q / Fintype.card ι = 1 := by
    by_contra ne
    have := mul_pos n0 (sub_pos.2 (log_lt_sub_one_of_pos ρ0 ne))
    linarith
  refine ⟨(div_eq_one_iff_eq n0.ne').1 one, fun y0' y1' k0 k1 => ?_⟩
  have := scaled k0 k1
  rw [exp_profile h h0 h1, one, log_one] at this
  linarith

/-- In the proof of **Theorem 19a** of growth.rst: where time has passed since the last failure there are most likely means. -/
theorem growth_gap_means (hs : 0 < D.since) : ∃ y0 y1, BestMeans D y0 y1 := by
  have n0 := card_pos h
  have cl : IsClosed {x : ℝ × ℝ × ℝ | x.2.2 = 0} := isClosed_eq continuous_snd.snd continuous_const
  obtain ⟨m, hm, top⟩ := exists_highest_of_falls (triangle_compact.inter_right cl) (U := Valued D ∩ {x | x.2.2 = 0}) (inter_subset_inter_left _ valued_sub) ((growth_gap_continuous h).mono fun _ hx => hx.1.1)
    (fun z hz hn => (falls_outside h hz.1 fun hv => hn ⟨hv, hz.2⟩).mono_left (nhdsWithin_mono z inter_subset_left)) ⟨(1/2, 1/2, 0), ⟨⟨by norm_num, by norm_num, Or.inl (by norm_num), le_rfl⟩, by norm_num⟩, rfl⟩
  have m0 := hm.1.1.1
  have m1 : 0 < m.2.1 := hm.1.1.2.2.1.resolve_right hs.ne'
  have em : m = (m.1, m.2.1, 0) := by ext <;> first | rfl | exact hm.2
  have Q0 := ratio_pos h m0 m1
  set Q := ∑ i, D.tt i / psi m.1 m.2.1 (D.gg i) with hQ
  have r0 : 0 < Q / Fintype.card ι := div_pos Q0 n0
  refine ⟨Q / Fintype.card ι * m.1, Q / Fintype.card ι * m.2.1, ⟨mul_pos r0 m0, mul_pos r0 m1⟩, fun y0 y1 k0 k1 => ?_⟩
  rw [exp_profile h k0 k1, exp_profile h (mul_pos r0 m0) (mul_pos r0 m1), side_scale h m0 m1 r0]
  have e : ∑ i, D.tt i / psi (Q / Fintype.card ι * m.1) (Q / Fintype.card ι * m.2.1) (D.gg i) = Fintype.card ι := by
    have g : ∀ i, D.tt i / psi (Q / Fintype.card ι * m.1) (Q / Fintype.card ι * m.2.1) (D.gg i) = D.tt i / psi m.1 m.2.1 (D.gg i) * (Fintype.card ι / Q) := fun i => by
      rw [show psi (Q / Fintype.card ι * m.1) (Q / Fintype.card ι * m.2.1) (D.gg i) = Q / Fintype.card ι * psi m.1 m.2.1 (D.gg i) by unfold psi; ring]
      have := (psi_pos m0 m1 (gg_range h i).1 (gg_range h i).2).ne'
      have := Q0.ne'; have := n0.ne'
      field_simp
    simp only [g]; rw [← Finset.sum_mul, ← hQ]; field_simp
  rw [e, div_self n0.ne', log_one]
  -- `y` in the triangle
  have s : 0 < y0 + y1 := by linarith
  have a := top (y0 / (y0 + y1), y1 / (y0 + y1), 0) ⟨⟨⟨div_pos k0 s, (div_pos k1 s).le, Or.inl (div_pos k1 s), le_rfl⟩, by simp only; field_simp; ring⟩, rfl⟩
  have b := side_scale h k0 k1 (inv_pos.2 s)
  rw [← div_eq_inv_mul, ← div_eq_inv_mul] at b
  rw [em] at a
  rw [b] at a
  have ρ := div_pos (ratio_pos h k0 k1) n0
  have := mul_nonneg n0.le (show 0 ≤ (∑ i, D.tt i / psi y0 y1 (D.gg i)) / Fintype.card ι - 1 - log ((∑ i, D.tt i / psi y0 y1 (D.gg i)) / Fintype.card ι) by linarith [log_le_sub_one_of_pos ρ])
  linarith

/-- Where the slope of `P` from the side is above 0 at the side, some model is higher. -/
lemma rises_from_side {y0 y1 : ℝ} (h0 : 0 < y0) (h1 : 0 < y1) (hd : 0 < -∑ i, D.t i / psi y0 y1 (D.g i) + Fintype.card ι * ((∑ i, D.tt i ^ 2 / (2 * psi y0 y1 (D.gg i) ^ 2)) / ∑ i, D.tt i / psi y0 y1 (D.gg i))) : ∃ x ∈ Models, gapP D (y0, y1, 0) < gapP D x := by
  have n0 := card_pos h
  have pp := fun i => psi_pos h0 h1 (gg_range h i).1 (gg_range h i).2
  set a0 := ∑ i, D.tt i / psi y0 y1 (D.gg i) with ha0
  set a1 := ∑ i, D.tt i ^ 2 / (2 * psi y0 y1 (D.gg i) ^ 2) with ha1
  set a2 := ∑ i, D.tt i ^ 3 / (3 * psi y0 y1 (D.gg i) ^ 3) with ha2
  have A0 : 0 < a0 := ratio_pos h h0 h1
  -- `A` is below a parabola
  have up : ∀ r : ℝ, 0 ≤ r → gapA D (y0, y1, r) ≤ a0 - r * a1 + r ^ 2 * a2 := fun r hr => by
    have fin : ((y0, y1, r) : ℝ × ℝ × ℝ) ∈ Finite D := ⟨h0, h1.le, Or.inl h1, hr⟩
    rw [ha0, ha1, ha2, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    set m := psi y0 y1 (D.gg i) with hm
    have m0 : 0 < m := pp i
    have e : ∫ u in (0:ℝ)..(D.tt i), (1 / m - r / m ^ 2 * u + r ^ 2 / m ^ 3 * u ^ 2) = D.tt i / m - r * (D.tt i ^ 2 / (2 * m ^ 2)) + r ^ 2 * (D.tt i ^ 3 / (3 * m ^ 3)) := by
      have c1 : Continuous fun u : ℝ => 1 / m - r / m ^ 2 * u := by fun_prop
      have c2 : Continuous fun u : ℝ => r ^ 2 / m ^ 3 * u ^ 2 := by fun_prop
      have c3 : IntervalIntegrable (fun u : ℝ => r / m ^ 2 * u) volume 0 (D.tt i) := (by fun_prop : Continuous fun u : ℝ => r / m ^ 2 * u).intervalIntegrable _ _
      rw [intervalIntegral.integral_add (c1.intervalIntegrable _ _) (c2.intervalIntegrable _ _), intervalIntegral.integral_sub intervalIntegrable_const c3, intervalIntegral.integral_const, intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul, integral_id, integral_pow]
      simp only [smul_eq_mul]; norm_num; field_simp
    rw [← e]
    have c : Continuous fun u : ℝ => 1 / m - r / m ^ 2 * u + r ^ 2 / m ^ 3 * u ^ 2 := by fun_prop
    refine intervalIntegral.integral_mono_on (tt_nonneg h i) (form_ii' h fin i) (c.intervalIntegrable _ _) fun u hu => ?_
    have q : 0 ≤ r * u := mul_nonneg hr hu.1
    have el : ell (D.gg i) u (y0, y1, r) = m + r * u := by rw [hm]; unfold ell psi; ring
    rw [el, inv_eq_one_div, div_le_iff₀ (by linarith)]
    have : (1 / m - r / m ^ 2 * u + r ^ 2 / m ^ 3 * u ^ 2) * (m + r * u) = 1 + (r * u) ^ 3 / m ^ 3 := by field_simp; ring
    rw [this]
    have := div_nonneg (pow_nonneg q 3) (pow_nonneg m0.le 3); linarith
  -- a function below `P`, with its slope
  set G : ℝ → ℝ := fun r => -∑ i, log (psi y0 y1 (D.g i) + r * D.t i) - Fintype.card ι * log (a0 - r * a1 + r ^ 2 * a2) with hG
  have dG : HasDerivAt G (-∑ i, D.t i / psi y0 y1 (D.g i) + Fintype.card ι * (a1 / a0)) 0 := by
    have d1 : HasDerivAt (fun r : ℝ => ∑ i, log (psi y0 y1 (D.g i) + r * D.t i)) (∑ i, D.t i / psi y0 y1 (D.g i)) 0 := HasDerivAt.fun_sum fun i _ => by
      have : HasDerivAt (fun r : ℝ => psi y0 y1 (D.g i) + r * D.t i) (D.t i) 0 := by simpa using ((hasDerivAt_id (0:ℝ)).mul_const (D.t i)).const_add (psi y0 y1 (D.g i))
      have q := this.log (by rw [zero_mul, add_zero]; exact (pp (some i)).ne')
      simpa using q
    have d2 : HasDerivAt (fun r : ℝ => a0 - r * a1 + r ^ 2 * a2) (-a1) 0 := by
      have := (((hasDerivAt_id (0:ℝ)).mul_const a1).const_sub a0).add (((hasDerivAt_id (0:ℝ)).pow 2).mul_const a2)
      refine this.congr_deriv ?_
      simp
    have d3 := (d2.log (by simpa using A0.ne')).const_mul (Fintype.card ι : ℝ)
    refine (d1.neg.sub d3).congr_deriv ?_
    simp only [zero_mul, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, add_zero]; ring
  have sl := ((hasDerivAt_iff_tendsto_slope.1 dG).eventually (lt_mem_nhds hd)).filter_mono (nhdsWithin_mono (0:ℝ) (s := Ioi 0) (t := {0}ᶜ) fun x hx => (show 0 < x from hx).ne')
  obtain ⟨r, h3, h4⟩ := (sl.and self_mem_nhdsWithin).exists
  have h4 : 0 < r := h4
  rw [slope_def_field, sub_zero] at h3
  have h3 := (div_pos_iff_of_pos_right h4).1 h3
  have fin : ((y0, y1, r) : ℝ × ℝ × ℝ) ∈ Finite D := ⟨h0, h1.le, Or.inl h1, h4.le⟩
  have f : ∀ r : ℝ, gapF D (y0, y1, r) = -∑ i, log (psi y0 y1 (D.g i) + r * D.t i) := fun r => rfl
  have g0 : gapP D (y0, y1, 0) = G 0 := by
    unfold gapP; rw [f, (side_parts h h0 h1).1, hG]; simp [ha0]
  have g1 : G r ≤ gapP D (y0, y1, r) := by
    have := mul_le_mul_of_nonneg_left (log_le_log (gapA_pos h fin) (up r h4.le)) n0.le
    unfold gapP; rw [f, hG]; simp only; linarith
  -- its place in the triangle
  have s : 0 < y0 + y1 + r := by linarith
  have e := gapP_scale (gapA_pos h fin) (fun i => form_pos' h fin i) (inv_pos.2 s)
  refine ⟨(y0 + y1 + r)⁻¹ • (y0, y1, r), ⟨mul_pos (inv_pos.2 s) h0, mul_pos (inv_pos.2 s) h1, mul_pos (inv_pos.2 s) h4, ?_⟩, ?_⟩
  · simp only [Prod.smul_mk, smul_eq_mul]; field_simp
  · rw [e, g0]; linarith

/-- **Theorem 19a** of growth.rst. Let `y0`, `y1` be the ends of the most likely means of exponential gaps. If the squares of the ratios of the times to their means, the time since the last failure too, add up to more than twice the sum of the ratios of the gaps, there is a best fit: where time has passed since the last failure; and
where none has, if the best point of the side `x₂ = 0` is at least as high as every point of the side `x₁ = 0`. -/
theorem growth_gap_enough {y0 y1 : ℝ} (hb : BestMeans D y0 y1) (hs : 0 < D.since ∨ ∀ z ∈ Sides D, z.2.1 = 0 → gapP D z ≤ gapP D (y0, y1, 0)) (hq : 2 * ∑ i, D.t i / psi y0 y1 (D.g i) < ∑ i, (D.tt i / psi y0 y1 (D.gg i)) ^ 2) : ∃ α p₀ p₁, IsGapBest D α p₀ p₁ := by
  have n0 := card_pos h
  obtain ⟨Q, top⟩ := means_ratio h hb
  obtain ⟨⟨h0, h1⟩, -⟩ := hb
  obtain ⟨x, hx, lt⟩ := rises_from_side h h0 h1 (by
    rw [Q]
    have e : ∑ i, D.tt i ^ 2 / (2 * psi y0 y1 (D.gg i) ^ 2) = (∑ i, (D.tt i / psi y0 y1 (D.gg i)) ^ 2) / 2 := by
      rw [Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by rw [div_pow, div_div, mul_comm]
    rw [e, mul_div_cancel₀ _ n0.ne']; linarith)
  refine (growth_gap_exists_iff h).2 ⟨x, hx, fun y hy => ?_⟩
  rcases hy.2 with e | e
  · by_cases y1' : y.2.1 = 0
    · rcases hs with p | p
      · exact absurd (hy.1.1.2.2.1) (by push Not; exact ⟨y1'.le, p.ne'⟩)
      · exact (p y hy y1').trans lt.le
    · have := top y.1 y.2.1 hy.1.1.1 (hy.1.1.2.1.lt_of_ne' y1')
      have ey : y = (y.1, y.2.1, 0) := by ext <;> first | rfl | exact e
      rw [ey]; exact this.trans lt.le
  · rcases hs with p | p
    · exact absurd (hy.1.1.2.2.1) (by push Not; exact ⟨e.le, p.ne'⟩)
    · exact (p y hy e).trans lt.le

/-- For the most likely means the ratios add up to `n`, as the page says. -/
theorem growth_gap_means_ratio {y0 y1 : ℝ} (hb : BestMeans D y0 y1) : ∑ i, D.tt i / psi y0 y1 (D.gg i) = Fintype.card ι := (means_ratio h hb).1

end

#print axioms growth_gap_continuous
#print axioms growth_gap_zero_first
#print axioms growth_gap_zero_last
#print axioms growth_gap_exists_iff
#print axioms growth_gap_none
#print axioms growth_gap_means
#print axioms growth_gap_enough
#print axioms growth_gap_means_ratio

end Surpyval.GrowthGapsLimits
