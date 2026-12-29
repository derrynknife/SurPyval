import SurpyvalProofs.LargerFamiliesLimits

/-!
Fact 2 of larger_families.rst (convergence of types), as the families of the page need it: densities that converge give laws that
converge; members `placed d_n r_n a_n` whose laws converge to one that is no single point, with `d_n` tending to a density `d`, tend
to `placed d r a` for some `r > 0` and `a`.
-/

open Real Set MeasureTheory Filter Topology
open scoped ENNReal
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge
open Surpyval.LargerFamiliesDensity Surpyval.LargerFamiliesBounded Surpyval.LargerFamiliesLimits

namespace Surpyval.LargerFamiliesTypes

/-- A density: nowhere below 0, with the integral 1. -/
structure IsDensity (g : ℝ → ℝ) : Prop where
  nonneg : ∀ y, 0 ≤ g y
  integrable : Integrable g
  one : ∫ y, g y = 1

lemma _root_.Surpyval.LargerFamiliesDensity.Peaked.isDensity {g : ℝ → ℝ} {t : ℝ} (h : Peaked g t) : IsDensity g :=
  ⟨fun y => (h.pos y).le, h.integrable, h.one⟩

/-- Its law. -/
noncomputable def lawD {g : ℝ → ℝ} (h : IsDensity g) : ProbabilityMeasure ℝ :=
  ⟨lawOf g, ⟨by rw [lawOf, withDensity_apply _ MeasurableSet.univ, setLIntegral_univ,
    ← ofReal_integral_eq_lintegral_ofReal h.integrable (.of_forall h.nonneg), h.one, ENNReal.ofReal_one]⟩⟩

lemma lawD_real {g : ℝ → ℝ} (h : IsDensity g) {S : Set ℝ} (hS : MeasurableSet S) : (lawD h : Measure ℝ).real S = ∫ y in S, g y := by
  show (lawOf g).real S = _
  rw [Measure.real, lawOf, withDensity_apply _ hS, ← ofReal_integral_eq_lintegral_ofReal h.integrable.integrableOn (.of_forall h.nonneg),
    ENNReal.toReal_ofReal (integral_nonneg h.nonneg)]

/-- Densities that converge at almost every age give laws that converge. -/
theorem law_tendsto {s : ℕ → ℝ → ℝ} {g : ℝ → ℝ} (hs : ∀ n, IsDensity (s n)) (hg : IsDensity g)
    (h : ∀ᵐ y, Tendsto (fun n => s n y) atTop (𝓝 (g y))) : Tendsto (fun n => lawD (hs n)) atTop (𝓝 (lawD hg)) := by
  refine tendsto_of_forall_isOpen_le_liminf' fun G hG => ?_
  show (lawOf g) G ≤ atTop.liminf fun n => (lawOf (s n)) G
  simp only [lawOf, withDensity_apply _ hG.measurableSet]
  refine le_trans (le_of_eq ?_) (lintegral_liminf_le' fun n => (hs n).integrable.aestronglyMeasurable.aemeasurable.ennreal_ofReal.restrict)
  refine lintegral_congr_ae ?_
  filter_upwards [ae_restrict_of_ae h] with y hy
  exact ((ENNReal.continuous_ofReal.tendsto _).comp hy).liminf_eq.symm

/-- A chance of an open set that the limit has, members have from some one on. -/
lemma open_keeps {μ : ProbabilityMeasure ℝ} {P : ℕ → ProbabilityMeasure ℝ} (hP : Tendsto P atTop (𝓝 μ)) {G : Set ℝ} (hG : IsOpen G)
    {q : ℝ} (hq : q < (μ : Measure ℝ).real G) : ∀ᶠ n in atTop, q < (P n : Measure ℝ).real G := by
  by_contra hn
  rw [not_eventually] at hn
  obtain ⟨φ, hφ, hφ2⟩ := extraction_of_frequently_atTop hn
  have h := closed_keeps (hP.comp hφ.tendsto_atTop) hG.isClosed_compl (v := fun _ => 1 - q) tendsto_const_nhds fun n => by
    have := hφ2 n
    rw [not_lt] at this
    simp only [Function.comp]
    rw [probReal_compl_eq_one_sub hG.measurableSet]; linarith
  rw [probReal_compl_eq_one_sub hG.measurableSet] at h
  linarith

variable {s : ℕ → ℝ → ℝ} {tt : ℕ → ℝ} {μ : ProbabilityMeasure ℝ}

/-- Where the laws converge to one that is no single point, the peaks are bounded, above and away from 0, and so are their places. -/
theorem peaks_bounded (hp : ∀ n, Peaked (s n) (tt n)) (hP : Tendsto (fun n => lawD (hp n).isDensity) atTop (𝓝 μ))
    (hμ : ∀ y, (μ : Measure ℝ) ≠ Measure.dirac y) :
    ∃ m K T : ℝ, 0 < m ∧ 0 < K ∧ ∀ᶠ n in atTop, m ≤ s n (tt n) ∧ s n (tt n) ≤ K ∧ |tt n| ≤ T := by
  -- most of the limit is within `R`
  obtain ⟨R, hR0, hR⟩ : ∃ R : ℝ, 0 < R ∧ 3 / 4 < (μ : Measure ℝ).real (Ioo (-R) R) := by
    have hm : Monotone fun n : ℕ => Ioo (-(n : ℝ)) n := fun a b hab => Ioo_subset_Ioo (by simpa using hab) (by simpa using hab)
    have hu : ⋃ n : ℕ, Ioo (-(n : ℝ)) n = univ := by
      ext y; simp only [mem_iUnion, mem_univ, iff_true]
      obtain ⟨n, hn⟩ := exists_nat_gt |y|
      exact ⟨n, abs_lt.1 hn⟩
    have h1 := tendsto_measure_iUnion_atTop (μ := (μ : Measure ℝ)) hm
    rw [hu, measure_univ] at h1
    have h2 := (ENNReal.tendsto_toReal ENNReal.one_ne_top).comp h1
    obtain ⟨n, hn1, hn2⟩ := ((h2.eventually_const_lt (show (3 / 4 : ℝ) < (1 : ℝ≥0∞).toReal by norm_num)).and (eventually_gt_atTop 0)).exists
    exact ⟨n, by exact_mod_cast hn2, hn1⟩
  have ev := open_keeps hP isOpen_Ioo hR
  have inR : ∀ n, (lawD (hp n).isDensity : Measure ℝ).real (Ioo (-R) R) = ∫ y in Ioo (-R) R, s n y := fun n => lawD_real _ measurableSet_Ioo
  set m := 3 / (8 * R) with hm
  have hm0 : 0 < m := by positivity
  have low : ∀ n, 3 / 4 < ∫ y in Ioo (-R) R, s n y → m ≤ s n (tt n) := by
    intro n hn
    have := setIntegral_mono_on (f := s n) (g := fun _ => s n (tt n)) (s := Ioo (-R) R) (hp n).integrable.integrableOn (integrableOn_const (by simp))
      measurableSet_Ioo fun y _ => (hp n).top y
    rw [setIntegral_const, Real.volume_real_Ioo_of_le (by linarith), smul_eq_mul] at this
    rw [hm, div_le_iff₀ (by positivity)]; nlinarith
  -- the place is not far out
  have lim : Tendsto (fun D : ℝ => 2 * exp (-(D * m / 2))) atTop (𝓝 0) := by
    have h1 : Tendsto (fun D : ℝ => D * m / 2) atTop atTop := (tendsto_id.atTop_mul_const hm0).atTop_div_const two_pos
    simpa using (tendsto_exp_neg_atTop_nhds_zero.comp h1).const_mul 2
  obtain ⟨D, hD1, hD2⟩ := ((lim.eventually_lt_const (show (0 : ℝ) < 1 / 2 by norm_num)).and (eventually_gt_atTop (2 / m))).exists
  have place : ∀ n, 3 / 4 < ∫ y in Ioo (-R) R, s n y → |tt n| ≤ R + D := by
    intro n hn
    have hmt := low n hn
    by_contra! hT
    have hDg : 2 / s n (tt n) < D := lt_of_le_of_lt (div_le_div_of_nonneg_left (by norm_num) hm0 hmt) hD2
    have hD0 : 0 < D := lt_trans (div_pos two_pos hm0) hD2
    have h3 : exp (-(D * s n (tt n) / 2)) ≤ exp (-(D * m / 2)) := exp_le_exp.2 (by nlinarith)
    rcases lt_or_ge (tt n) 0 with h | h
    · rw [abs_of_neg h] at hT
      have h1 := (families_fall_right (hp n) (y := tt n + D) (by simpa using hDg)).2
      simp only [add_sub_cancel_left] at h1
      have h2 := chance_le (hp n).pos (hp n).integrable (S := Ioo (-R) R) (T := Ioi (tt n + D)) fun y hy => by
        show tt n + D < y; linarith [hy.1]
      linarith
    · rw [abs_of_nonneg h] at hT
      have h1 := (families_fall_left (hp n) (y := tt n - D) (by simpa using hDg)).2
      simp only [sub_sub_cancel] at h1
      have h2 := chance_le (hp n).pos (hp n).integrable (S := Ioo (-R) R) (T := Iio (tt n - D)) fun y hy => by
        show y < tt n - D; linarith [hy.2]
      linarith
  -- nor the peak too high
  have high : ∃ K : ℝ, 0 < K ∧ ∀ᶠ n in atTop, s n (tt n) ≤ K := by
    by_contra! hn
    have fr : ∀ k : ℕ, ∃ᶠ n in atTop, ((k : ℝ) + 1 < s n (tt n)) ∧ 3 / 4 < ∫ y in Ioo (-R) R, s n y := fun k => by
      have h1 : ∃ᶠ n in atTop, (k : ℝ) + 1 < s n (tt n) := by
        have := hn ((k : ℝ) + 1) (by positivity)
        simpa using this
      exact h1.and_eventually (ev.mono fun n hn => by rwa [inR] at hn)
    obtain ⟨φ, hφ, hφ2⟩ := extraction_forall_of_frequently fr
    have inT : ∀ n, tt (φ n) ∈ Icc (-(R + D)) (R + D) := fun n => abs_le.1 (place _ (hφ2 n).2)
    obtain ⟨p, -, χ, hχ, hpl⟩ := isCompact_Icc.tendsto_subseq inT
    have hlaw := hP.comp (hφ.tendsto_atTop.comp hχ.tendsto_atTop)
    have grow : Tendsto (fun n => s (φ (χ n)) (tt (φ (χ n)))) atTop atTop := by
      refine tendsto_atTop_mono (f := fun n => ((χ n : ℕ) : ℝ)) (fun n => ?_) (tendsto_natCast_atTop_atTop.comp hχ.tendsto_atTop)
      linarith [(hφ2 (χ n)).1]
    have all : ∀ δ > 0, 1 ≤ (μ : Measure ℝ).real (Icc (p - 2 * δ) (p + 2 * δ)) := by
      intro δ hδ
      have e1 : Tendsto (fun n => 1 - 4 * exp (-(δ * s (φ (χ n)) (tt (φ (χ n))) / 2))) atTop (𝓝 (1 - 4 * 0)) := by
        refine Tendsto.const_sub _ (Tendsto.const_mul _ (tendsto_exp_neg_atTop_nhds_zero.comp ?_))
        exact ((grow.const_mul_atTop hδ).atTop_div_const two_pos)
      rw [mul_zero, sub_zero] at e1
      have e2 : ∀ᶠ n in atTop, 1 - 4 * exp (-(δ * s (φ (χ n)) (tt (φ (χ n))) / 2)) ≤
          (lawD (hp (φ (χ n))).isDensity : Measure ℝ).real (Icc (p - 2 * δ) (p + 2 * δ)) := by
        filter_upwards [grow.eventually_gt_atTop (2 / δ), hpl.eventually (Metric.ball_mem_nhds p hδ)] with n h1 h2
        rw [Real.dist_eq, abs_lt] at h2
        simp only [Function.comp] at h2
        set k := φ (χ n)
        have hM := (hp k).pos (tt k)
        have hd : 2 / s k (tt k) < δ := by
          rw [div_lt_iff₀ hM]; rw [div_lt_iff₀ hδ] at h1; linarith
        have a1 := (families_fall_right (hp k) (y := tt k + δ) (by simpa using hd)).2
        have a2 := (families_fall_left (hp k) (y := tt k - δ) (by simpa using hd)).2
        simp only [add_sub_cancel_left, sub_sub_cancel] at a1 a2
        rw [← lawD_real (hp k).isDensity measurableSet_Ioi] at a1
        rw [← lawD_real (hp k).isDensity measurableSet_Iio] at a2
        have sub : (Icc (p - 2 * δ) (p + 2 * δ))ᶜ ⊆ Iio (tt k - δ) ∪ Ioi (tt k + δ) := by
          intro z hz
          by_contra hno
          simp only [mem_union, mem_Iio, mem_Ioi, not_or, not_lt] at hno
          exact hz ⟨by linarith [hno.1], by linarith [hno.2]⟩
        have b := (measureReal_mono (μ := (lawD (hp k).isDensity : Measure ℝ)) sub).trans (measureReal_union_le _ _)
        rw [probReal_compl_eq_one_sub measurableSet_Icc] at b
        linarith
      obtain ⟨n0, hn0⟩ := e2.exists_forall_of_atTop
      exact closed_keeps (hlaw.comp (tendsto_add_atTop_nat n0)) isClosed_Icc (e1.comp (tendsto_add_atTop_nat n0)) fun n => hn0 _ (Nat.le_add_left _ _)
    refine hμ p ?_
    -- so all of it is at `p`
    have point : (μ : Measure ℝ) {p}ᶜ = 0 := by
      have cov : ({p}ᶜ : Set ℝ) = ⋃ n : ℕ, (Icc (p - 2 * (1 / ((n : ℝ) + 1))) (p + 2 * (1 / ((n : ℝ) + 1))))ᶜ := by
        ext z
        simp only [mem_compl_iff, mem_singleton_iff, mem_iUnion]
        constructor
        · intro hz
          have hz' : 0 < |z - p| / 2 := by have := abs_pos.2 (sub_ne_zero.2 hz); linarith
          obtain ⟨n, hn⟩ := exists_nat_one_div_lt hz'
          refine ⟨n, fun h => ?_⟩
          have : |z - p| ≤ 2 * (1 / ((n : ℝ) + 1)) := abs_le.2 ⟨by linarith [h.1], by linarith [h.2]⟩
          linarith
        · rintro ⟨n, hn⟩ rfl
          have : 0 < 1 / ((n : ℝ) + 1) := by positivity
          exact hn ⟨by linarith, by linarith⟩
      rw [cov, measure_iUnion_null_iff]
      intro n
      have h1 := all (1 / ((n : ℝ) + 1)) (by positivity)
      have h2 : (μ : Measure ℝ).real (Icc (p - 2 * (1 / ((n : ℝ) + 1))) (p + 2 * (1 / ((n : ℝ) + 1))))ᶜ = 0 := by
        rw [probReal_compl_eq_one_sub measurableSet_Icc]
        exact le_antisymm (by linarith) (by linarith [measureReal_le_one (μ := (μ : Measure ℝ)) (s := Icc (p - 2 * (1 / ((n : ℝ) + 1))) (p + 2 * (1 / ((n : ℝ) + 1))))])
      exact (measureReal_eq_zero_iff).1 h2
    ext S hS
    rw [Measure.dirac_apply' _ hS]
    by_cases hpS : p ∈ S
    · rw [indicator_of_mem hpS]
      have : (μ : Measure ℝ) Sᶜ = 0 := measure_mono_null (compl_subset_compl.2 (singleton_subset_iff.2 hpS)) point
      exact (prob_compl_eq_zero_iff hS).1 this
    · rw [indicator_of_notMem hpS]
      exact measure_mono_null (fun z hz => by simp only [mem_compl_iff, mem_singleton_iff]; rintro rfl; exact hpS hz) point
  obtain ⟨K, hK0, hK⟩ := high
  refine ⟨m, K, R + D, hm0, hK0, ?_⟩
  filter_upwards [ev, hK] with n h1 h2
  rw [inR] at h1
  exact ⟨low n h1, h2, place n h1⟩

/-- A law placed has its peak placed. -/
lemma peaked_placed {d : ℝ → ℝ} {u : ℝ} (h : Peaked d u) {r : ℝ} (hr : 0 < r) (a : ℝ) : Peaked (placed d r a) ((u + a) / r) where
  pos := fun y => mul_pos hr (h.pos _)
  concave := by
    refine ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => ?_⟩
    have := h.concave.2 (mem_univ (r * x - a)) (mem_univ (r * y - a)) hα hβ hαβ
    simp only [placed, smul_eq_mul] at this ⊢
    rw [log_mul hr.ne' (h.pos _).ne', log_mul hr.ne' (h.pos _).ne', log_mul hr.ne' (h.pos _).ne']
    have e : α * (r * x - a) + β * (r * y - a) = r * (α * x + β * y) - a := by
      obtain rfl : α = 1 - β := by linarith
      ring
    rw [e] at this
    have e2 : α * log r + β * log r = log r := by rw [← add_mul, hαβ, one_mul]
    linarith
  integrable := Surpyval.LargerFamiliesLaws.placed_integrable h.integrable hr a
  one := Surpyval.LargerFamiliesLaws.placed_one h.one hr a
  top := fun y => by
    have : r * ((u + a) / r) - a = u := by field_simp; ring
    simp only [placed, this]; exact mul_le_mul_of_nonneg_left (h.top _) hr.le

lemma density_placed {d : ℝ → ℝ} (h : IsDensity d) {r : ℝ} (hr : 0 < r) (a : ℝ) : IsDensity (placed d r a) :=
  ⟨fun y => mul_nonneg hr.le (h.nonneg _), Surpyval.LargerFamiliesLaws.placed_integrable h.integrable hr a,
    Surpyval.LargerFamiliesLaws.placed_one h.one hr a⟩

/-- A law with a density is no single point. -/
lemma lawD_ne_dirac {d : ℝ → ℝ} (h : IsDensity d) (y : ℝ) : (lawD h : Measure ℝ) ≠ Measure.dirac y := by
  intro e
  have h1 : (lawD h : Measure ℝ) {y} = 0 := by
    show (lawOf d) {y} = 0
    rw [lawOf, withDensity_apply _ (measurableSet_singleton y), setLIntegral_measure_zero _ _ (by simp)]
  rw [e] at h1; simp at h1

/-- The densities `d n` tend to `d`, evenly near each point outside a countable set `Z`. -/
def TendsOff (d : ℕ → ℝ → ℝ) (d' : ℝ → ℝ) (Z : Set ℝ) : Prop :=
  ∀ x ∉ Z, ∀ xs : ℕ → ℝ, Tendsto xs atTop (𝓝 x) → Tendsto (fun n => d n (xs n)) atTop (𝓝 (d' x))

/-- Moved and stretched by numbers that converge, they tend to the limit moved and stretched. -/
lemma placed_tendsto {d : ℕ → ℝ → ℝ} {d' : ℝ → ℝ} {Z : Set ℝ} (hZ : Z.Countable) (h : TendsOff d d' Z) {rs as : ℕ → ℝ} {r a : ℝ}
    (hr : 0 < r) (hrs : Tendsto rs atTop (𝓝 r)) (has : Tendsto as atTop (𝓝 a)) :
    ∀ᵐ y, Tendsto (fun n => placed (d n) (rs n) (as n) y) atTop (𝓝 (placed d' r a y)) := by
  have hc : ((fun y : ℝ => r * y - a) ⁻¹' Z).Countable :=
    hZ.preimage fun x y hxy => mul_left_cancel₀ hr.ne' (sub_left_injective hxy)
  filter_upwards [hc.ae_notMem volume] with y hy
  exact hrs.mul (h _ hy _ ((hrs.mul_const y).sub has))

/-- **Fact 2** of larger_families.rst (convergence of types), as it is used there. Let strictly log-concave densities `d n` tend to a density `d'`.
If the laws of members `placed (d n) (r n) (a n)` converge to a law that is no single point, that law has the density
`placed d' r a` for some `r > 0` and `a`. -/
theorem families_types {d : ℕ → ℝ → ℝ} {u : ℕ → ℝ} {d' : ℝ → ℝ} {Z : Set ℝ} (hd : ∀ n, Peaked (d n) (u n)) (hd' : IsDensity d')
    (hZ : Z.Countable) (h : TendsOff d d' Z) {rs as : ℕ → ℝ} (hrs : ∀ n, 0 < rs n)
    (hP : Tendsto (fun n => lawD (peaked_placed (hd n) (hrs n) (as n)).isDensity) atTop (𝓝 μ))
    (hμ : ∀ y, (μ : Measure ℝ) ≠ Measure.dirac y) : ∃ r a, 0 < r ∧ (μ : Measure ℝ) = lawOf (placed d' r a) := by
  have hdl : Tendsto (fun n => lawD (hd n).isDensity) atTop (𝓝 (lawD hd')) :=
    law_tendsto _ hd' (by filter_upwards [hZ.ae_notMem volume] with y hy; exact h y hy _ tendsto_const_nhds)
  obtain ⟨m1, K1, T1, hm1, hK1, e1⟩ := peaks_bounded hd hdl (lawD_ne_dirac hd')
  obtain ⟨m2, K2, T2, hm2, hK2, e2⟩ := peaks_bounded (fun n => peaked_placed (hd n) (hrs n) (as n)) hP hμ
  have ev : ∀ᶠ n in atTop, (rs n, as n) ∈ Icc (m2 / K1) (K2 / m1) ×ˢ Icc (-(T2 * (K2 / m1) + T1)) (T2 * (K2 / m1) + T1) := by
    filter_upwards [e1, e2] with n ⟨a1, a2, a3⟩ ⟨b1, b2, b3⟩
    have hr := hrs n
    have e : rs n * ((u n + as n) / rs n) - as n = u n := by field_simp; ring
    simp only [placed, e] at b1 b2
    have r1 : m2 / K1 ≤ rs n := by
      rw [div_le_iff₀ hK1]; exact b1.trans (mul_le_mul_of_nonneg_left a2 hr.le)
    have r2 : rs n ≤ K2 / m1 := by
      rw [le_div_iff₀ hm1]; exact (mul_le_mul_of_nonneg_left a1 hr.le).trans b2
    have hT2 : 0 ≤ T2 := (abs_nonneg _).trans b3
    have r3 : |u n + as n| ≤ T2 * (K2 / m1) := by
      rw [abs_div, abs_of_pos hr, div_le_iff₀ hr] at b3
      exact b3.trans (mul_le_mul_of_nonneg_left r2 hT2)
    have r4 := abs_le.1 r3
    have r5 := abs_le.1 a3
    exact ⟨⟨r1, r2⟩, ⟨by linarith [r4.1, r5.2], by linarith [r4.2, r5.1]⟩⟩
  obtain ⟨n0, hn0⟩ := ev.exists_forall_of_atTop
  obtain ⟨⟨r, a⟩, hra, φ, hφ, hlim⟩ := (isCompact_Icc.prod isCompact_Icc).tendsto_subseq fun n => hn0 (n + n0) (Nat.le_add_left _ _)
  have hr : 0 < r := (div_pos hm2 hK1).trans_le hra.1.1
  set ix := fun n => φ n + n0
  have hix : Tendsto ix atTop atTop := (tendsto_add_atTop_nat n0).comp hφ.tendsto_atTop
  have h1 : Tendsto (fun n => rs (ix n)) atTop (𝓝 r) := (continuous_fst.tendsto _).comp hlim
  have h2 : Tendsto (fun n => as (ix n)) atTop (𝓝 a) := (continuous_snd.tendsto _).comp hlim
  have sub : TendsOff (fun n => d (ix n)) d' Z := by
    intro x hx xs hxs
    -- a sequence for all `n` that agrees with this one on `ix`
    have inj : Function.Injective ix := fun i j hij => hφ.injective (Nat.add_right_cancel hij)
    let ys : ℕ → ℝ := Function.extend ix xs fun _ => x
    have hys : ∀ n, ys (ix n) = xs n := fun n => inj.extend_apply _ _ _
    have : Tendsto ys atTop (𝓝 x) := by
      rw [Metric.tendsto_atTop] at hxs ⊢
      intro e he
      obtain ⟨N, hN⟩ := hxs e he
      refine ⟨ix N, fun k hk => ?_⟩
      by_cases hex : ∃ i, ix i = k
      · obtain ⟨i, rfl⟩ := hex
        rw [hys]
        refine hN i ?_
        by_contra! hlt
        have : ix i < ix N := Nat.add_lt_add_right (hφ hlt) n0
        exact absurd hk (not_le.2 this)
      · rw [show ys k = x from Function.extend_apply' _ _ _ hex]; simpa using he
    have := (h x hx ys this).comp hix
    simpa only [Function.comp_def, hys] using this
  have lim := law_tendsto (fun n => (peaked_placed (hd (ix n)) (hrs (ix n)) (as (ix n))).isDensity) (density_placed hd' hr a)
    (placed_tendsto hZ sub hr h1 h2)
  have := tendsto_nhds_unique (hP.comp hix) lim
  exact ⟨r, a, hr, by rw [this]; rfl⟩

/-! ## Laws with a density that jumps -/

/-- At `y` the density `g` is next to `c` or lower, and on one side of `y` next to `c`. -/
def SideAt (g : ℝ → ℝ) (y : ℝ) : Prop :=
  ∀ e > 0, ∃ δ > 0, (∀ z ∈ Ioo (y - δ) (y + δ), g z ≤ g y + e) ∧
    ((∀ z ∈ Ioo (y - δ) y, g y - e ≤ g z) ∨ ∀ z ∈ Ioo y (y + δ), g y - e ≤ g z)

/-- The higher density of such a law is its value there. -/
lemma higher_side {g : ℝ → ℝ} (hg : IsDensity g) {y : ℝ} (h : SideAt g y) : higher (lawOf g) y = g y := by
  have re : ∀ a b, (lawOf g).real (Icc a b) = ∫ z in Icc a b, g z := fun a b => lawD_real hg measurableSet_Icc
  have le : ∀ c, NotAbove (lawOf g) y c → c ≤ g y := by
    intro c hn
    by_contra! hlt
    set e := (c - g y) / 3 with he
    have he0 : 0 < e := by rw [he]; linarith
    obtain ⟨δ, hδ, h1, -⟩ := h e he0
    obtain ⟨a, b, ha, hab, hb, hr⟩ := hn (min e δ) (lt_min he0 hδ)
    have m1 := min_le_left e δ
    have m2 := min_le_right e δ
    rw [re] at hr
    have h2 := setIntegral_mono_on (f := g) (g := fun _ => g y + e) (s := Icc a b) hg.integrable.integrableOn (integrableOn_const (by simp))
      measurableSet_Icc fun z hz => h1 z ⟨by linarith [hz.1], by linarith [hz.2]⟩
    rw [setIntegral_const, Real.volume_real_Icc_of_le hab.le, smul_eq_mul] at h2
    have h3 : (c - min e δ) * (b - a) ≤ (g y + e) * (b - a) := by linarith
    have h4 := le_of_mul_le_mul_right h3 (by linarith)
    rw [he] at m1 h4; linarith
  have mem : NotAbove (lawOf g) y (g y) := by
    intro e he
    obtain ⟨δ, hδ, -, h2⟩ := h e he
    set d := min e δ / 3 with hd
    have m0 := lt_min he hδ
    have m1 := min_le_left e δ
    have m2 := min_le_right e δ
    have d0 : 0 < d := by rw [hd]; linarith
    have bound : ∀ a, (∀ z ∈ Icc a (a + d), g y - e ≤ g z) → (g y - e) * (a + d - a) ≤ (lawOf g).real (Icc a (a + d)) := by
      intro a ha
      have := setIntegral_mono_on (f := fun _ => g y - e) (g := g) (s := Icc a (a + d)) (integrableOn_const (by simp)) hg.integrable.integrableOn
        measurableSet_Icc ha
      rw [setIntegral_const, Real.volume_real_Icc_of_le (by linarith), smul_eq_mul] at this
      rw [re]; linarith
    rcases h2 with h2 | h2
    · refine ⟨y - 2 * d, y - 2 * d + d, by rw [hd]; linarith, by linarith, by linarith, bound _ fun z hz => h2 z ⟨?_, ?_⟩⟩
      · have := hz.1; rw [hd] at this; linarith
      · linarith [hz.2]
    · refine ⟨y + d, y + d + d, by linarith, by linarith, by rw [hd]; linarith, bound _ fun z hz => h2 z ⟨?_, ?_⟩⟩
      · linarith [hz.1]
      · have := hz.2; rw [hd] at this; linarith
  exact le_antisymm (csSup_le ⟨_, mem⟩ le) (le_csSup ⟨g y, le⟩ mem)

lemma sideAt_of_continuousAt {g : ℝ → ℝ} {y : ℝ} (h : ContinuousAt g y) : SideAt g y := by
  intro e he
  obtain ⟨δ, hδ, hb⟩ := Metric.continuousAt_iff.1 h e he
  have key : ∀ z ∈ Ioo (y - δ) (y + δ), |g z - g y| < e := fun z hz => by
    have := hb (show dist z y < δ by rw [Real.dist_eq, abs_lt]; exact ⟨by linarith [hz.1], by linarith [hz.2]⟩)
    rwa [Real.dist_eq] at this
  exact ⟨δ, hδ, fun z hz => by linarith [(abs_lt.1 (key z hz)).2],
    Or.inl fun z hz => by linarith [(abs_lt.1 (key z ⟨hz.1, by linarith [hz.2]⟩)).1]⟩

/-- So the likelihood of what is known is worked out as for a member. -/
lemma limLik_density {g : ℝ → ℝ} (hg : IsDensity g) (h : ∀ y, SideAt g y) (k : Known) : limLik (lawOf g) k = k.lik g := by
  cases k with
  | failedAt y => exact higher_side hg (h y)
  | running y => exact lawD_real hg measurableSet_Ici
  | failedBy y => exact lawD_real hg measurableSet_Iic
  | failedBetween l r => exact lawD_real hg measurableSet_Icc

lemma limLogLik_density {g : ℝ → ℝ} (hg : IsDensity g) (h : ∀ y, SideAt g y) (rows : List Row) :
    limLogLik rows (lawOf g) = logLik rows g :=
  congrArg List.sum (List.map_congr_left fun row _ => by rw [limLik_density hg h])

/-- The data are possible under the density `g`: no row has the density or the chance 0. -/
def PossibleD (rows : List Row) (g : ℝ → ℝ) : Prop := ∀ row ∈ rows, 0 < row.known.lik g

/-- Densities that converge at every age have log-likelihoods that converge, where the data are possible under the limit. -/
theorem logLik_tendsto {s : ℕ → ℝ → ℝ} {g : ℝ → ℝ} (hs : ∀ n, IsDensity (s n)) (hg : IsDensity g)
    (h : ∀ y, Tendsto (fun n => s n y) atTop (𝓝 (g y))) {rows : List Row} (hp : PossibleD rows g) :
    Tendsto (fun n => logLik rows (s n)) atTop (𝓝 (logLik rows g)) := by
  have hl := law_tendsto hs hg (.of_forall h)
  have null : ∀ y, (lawD hg : Measure ℝ) {y} = 0 := fun y => by
    show (lawOf g) {y} = 0
    rw [lawOf, withDensity_apply _ (measurableSet_singleton y), setLIntegral_measure_zero _ _ (by simp)]
  have chance : ∀ S : Set ℝ, MeasurableSet S → (lawD hg : Measure ℝ) (frontier S) = 0 →
      Tendsto (fun n => ∫ y in S, s n y) atTop (𝓝 (∫ y in S, g y)) := by
    intro S hS hf
    have h1 := ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' hl hf
    have h2 := (ENNReal.tendsto_toReal (measure_ne_top (lawD hg : Measure ℝ) S)).comp h1
    rw [← lawD_real hg hS]
    exact h2.congr fun n => lawD_real (hs n) hS
  have lik : ∀ k : Known, Tendsto (fun n => k.lik (s n)) atTop (𝓝 (k.lik g)) := by
    intro k
    cases k with
    | failedAt y => exact h y
    | running y => exact chance _ measurableSet_Ici (by show (lawD hg : Measure ℝ) (frontier (Ici y)) = 0; rw [frontier_Ici]; exact null y)
    | failedBy y => exact chance _ measurableSet_Iic (by show (lawD hg : Measure ℝ) (frontier (Iic y)) = 0; rw [frontier_Iic]; exact null y)
    | failedBetween l r =>
      refine chance _ measurableSet_Icc (measure_mono_null (t := {l, r}) ?_ ?_)
      · show frontier (Icc l r) ⊆ _
        rcases le_or_gt l r with hlr | hlr
        · rw [frontier_Icc hlr]
        · rw [Icc_eq_empty (not_le.2 hlr), frontier_empty]; exact empty_subset _
      · rw [Set.insert_eq]; exact measure_union_null (null l) (null r)
  induction rows with
  | nil => simp [logLik]
  | cons row rows ih =>
    have h1 := ((lik row.known).log (hp row List.mem_cons_self).ne').const_mul row.n
    have h2 := ih fun r hr => hp r (List.mem_cons_of_mem _ hr)
    simpa [logLik] using h1.add h2

end Surpyval.LargerFamiliesTypes

#print axioms Surpyval.LargerFamiliesTypes.law_tendsto
#print axioms Surpyval.LargerFamiliesTypes.peaks_bounded
#print axioms Surpyval.LargerFamiliesTypes.families_types
#print axioms Surpyval.LargerFamiliesTypes.logLik_tendsto
