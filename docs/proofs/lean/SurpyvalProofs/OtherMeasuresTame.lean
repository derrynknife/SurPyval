import SurpyvalProofs.OtherMeasuresPlotTruth
import SurpyvalProofs.OtherMeasuresLeastPivotRay
import SurpyvalProofs.DirectMomentsLaws

/-!
# The nine families in Theorem 29

`docs/proofs/other_measures.rst`, Theorem 29: that the laws of the seven families, and those of the Exponential and the Rayleigh, are as its proof asks (`Tame`), and that their ages have a second moment on the scale of the plot. So the theorem holds for each of them: `families_plot`,
`families_plot_type2`, `ray_plot` and `ray_plot_type2`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory
open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.OtherMeasuresSquaresFamilies Surpyval.OtherMeasuresTruth Surpyval.OtherMeasuresTruthCounts Surpyval.OtherMeasuresTruthSample Surpyval.OtherMeasuresLeastTruth Surpyval.OtherMeasuresBases
open Surpyval.OtherMeasuresPlotData Surpyval.OtherMeasuresPlotStar Surpyval.OtherMeasuresPlotTruth Surpyval.OtherMeasuresLeastPivotRay

namespace Surpyval.OtherMeasuresTame

/-! ## The seven families -/

/-- The left tail falls at least as an exponential, so that the square of a place is at most a number over the root of its chance. -/
lemma left_size (K : Law) : ∃ M, 0 ≤ M ∧ ∀ z ≤ 0, z ^ 2 ≤ M * (1 / √(K.F z)) := by
  obtain ⟨w, hw⟩ := K.exists_rise
  set a := K.h1 w
  set c := K.phi w / a * exp (-(a * w)) with hc
  have c0 : 0 < c := mul_pos (div_pos (K.phi_pos w) hw) (exp_pos _)
  refine ⟨8 * √c / a ^ 2, by positivity, fun z hz => ?_⟩
  have f : K.F z ≤ c * exp (a * z) := by
    refine (K.F_le hw z).trans (le_of_eq ?_)
    rw [hc, mul_assoc, ← exp_add]; congr 2; change a * (z - w) = _; ring
  have r : √(K.F z) ≤ √c * exp (a * z / 2) := by
    have := sqrt_le_sqrt f
    rwa [sqrt_mul c0.le, ← exp_half] at this
  have q := quadratic_le_exp_of_nonneg (show 0 ≤ -(a * z / 2) by nlinarith)
  have F0 := sqrt_pos.2 (K.F_pos z)
  have k : 1 / (√c * exp (a * z / 2)) ≤ 1 / √(K.F z) := one_div_le_one_div_of_le F0 r
  have sc := sqrt_pos.2 c0
  have e : exp (-(a * z / 2)) = √c * (1 / (√c * exp (a * z / 2))) := by rw [exp_neg]; field_simp
  have b : a ^ 2 * z ^ 2 / 8 ≤ √c * (1 / √(K.F z)) := by
    calc a ^ 2 * z ^ 2 / 8 = (-(a * z / 2)) ^ 2 / 2 := by ring
      _ ≤ exp (-(a * z / 2)) := by nlinarith
      _ ≤ _ := by rw [e]; exact mul_le_mul_of_nonneg_left k sc.le
  have a2 : 0 < a ^ 2 := by positivity
  rw [show 8 * √c / a ^ 2 * (1 / √(K.F z)) = 8 * (√c * (1 / √(K.F z))) / a ^ 2 by ring, le_div_iff₀ a2]
  linarith

/-- **The seven families** are as the proof of Theorem 29 asks. -/
theorem law_tame (K : Law) : Tame K.F where
  cont := F_cont K
  mono := K.F_strictMono.monotone
  strict _ _ _ h := ⟨K.F_strictMono (by linarith), K.F_strictMono (by linarith)⟩
  low := K.tendsto_F
  high := F_top K
  size := by
    obtain ⟨M, M0, h⟩ := left_size K
    obtain ⟨M', M0', h'⟩ := left_size K.mirror
    refine ⟨M + M', by positivity, fun z h0 h1 => ?_⟩
    have a0 : 0 ≤ 1 / √(K.F z) := by positivity
    have b0 : 0 ≤ 1 / √(1 - K.F z) := by positivity
    rcases le_total z 0 with k | k
    · have := h z k; nlinarith [mul_nonneg M0 b0, mul_nonneg M0' a0, mul_nonneg M0' b0]
    · have := h' (-z) (by linarith)
      rw [neg_sq, ← K.S_eq, show K.S z = 1 - K.F z by linarith [K.F_add_S z]] at this
      nlinarith [mul_nonneg M0 b0, mul_nonneg M0 a0, mul_nonneg M0' a0]

lemma left_second (K : Law) : IntegrableOn (fun z => z ^ 2 * K.phi z) (Iic 0) := by
  obtain ⟨w, hw⟩ := K.exists_rise
  set a := K.h1 w
  have i := (integrableOn_exp_mul_Iic (show 0 < a / 2 by positivity) 0).const_mul (8 / a ^ 2 * (K.phi w * exp (-(a * w))))
  refine Integrable.mono' i ((by have := K.cont_phi; fun_prop : Continuous fun z => z ^ 2 * K.phi z).aestronglyMeasurable) ((ae_restrict_iff' measurableSet_Iic).2 (.of_forall fun z hz => ?_))
  have hz' : z ≤ 0 := hz
  rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (sq_nonneg _) (K.phi_pos z).le)]
  have p : K.phi z ≤ K.phi w * exp (-(a * w)) * exp (a * z) := by
    rw [Law.phi, Law.phi, ← exp_add, ← exp_add]; exact exp_le_exp.2 (by linarith [K.tangent w z])
  have q := quadratic_le_exp_of_nonneg (show 0 ≤ -(a * z / 2) by nlinarith)
  have a2 : 0 < a ^ 2 := by positivity
  have s : z ^ 2 ≤ 8 / a ^ 2 * exp (-(a * z / 2)) := by
    rw [div_mul_eq_mul_div, le_div_iff₀ a2]; nlinarith
  have e : exp (-(a * z / 2)) * exp (a * z) = exp (a / 2 * z) := by rw [← exp_add]; ring_nf
  calc z ^ 2 * K.phi z ≤ 8 / a ^ 2 * exp (-(a * z / 2)) * (K.phi w * exp (-(a * w)) * exp (a * z)) := mul_le_mul s p (K.phi_pos z).le (by positivity)
    _ = 8 / a ^ 2 * (K.phi w * exp (-(a * w))) * (exp (-(a * z / 2)) * exp (a * z)) := by ring
    _ = _ := by rw [e]

/-- They have a second moment. -/
theorem law_second (K : Law) : Integrable (fun z => z ^ 2) (baseOf K) := by
  have w : Integrable fun z => z ^ 2 * K.phi z := by
    have l := left_second K
    have r : IntegrableOn (fun z => z ^ 2 * K.phi z) (Ici 0) := by
      have := (left_second K.mirror).comp_neg
      rw [Set.neg_Iic, neg_zero] at this
      refine this.congr (.of_forall fun z => ?_)
      simp only [K.mirror_phi, neg_sq, neg_neg]
    rw [← integrableOn_univ, ← Iic_union_Ici (a := (0:ℝ))]; exact l.union r
  have m : Measurable fun w => ENNReal.ofReal (K.phi w) := K.cont_phi.measurable.ennreal_ofReal
  rw [baseOf, integrable_withDensity_iff m (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  exact w.congr (.of_forall fun z => by simp only [ENNReal.toReal_ofReal (K.phi_pos z).le])

/-! ## The Exponential and the Rayleigh -/

/-- **The Exponential** is as the proof asks. -/
theorem exponential_tame : Tame exponential where
  cont := exponential_from_zero.cont
  mono := exponential_from_zero.mono
  strict w hw ε hε := by
    have w0 : 0 < w := by by_contra k; rw [exponential_from_zero.zero w (not_lt.1 k)] at hw; exact lt_irrefl _ hw
    exact (exponential_from_zero.climbs w0 w).strict w ⟨le_rfl, le_rfl⟩ ε hε
  low := tendsto_const_nhds.congr' (by filter_upwards [eventually_le_atBot 0] with z hz using (exponential_from_zero.zero z hz).symm)
  high := exponential_life.top
  size := ⟨8, by norm_num, fun z h0 h1 => by
    have z0 : 0 < z := by by_contra k; rw [exponential_from_zero.zero z (not_lt.1 k)] at h0; exact lt_irrefl _ h0
    have e : 1 - exponential z = exp (-z) := by unfold exponential; rw [max_eq_left z0.le]; ring
    have r : 1 / √(1 - exponential z) = exp (z / 2) := by rw [e, ← exp_half, one_div, ← exp_neg]; ring_nf
    have q := quadratic_le_exp_of_nonneg (show 0 ≤ z / 2 by positivity)
    have a0 : 0 ≤ 1 / √(exponential z) := by positivity
    rw [r]; nlinarith⟩

/-- **The Rayleigh** too. -/
theorem rayleigh_tame : Tame rayleigh where
  cont := rayleigh_from_zero.cont
  mono := rayleigh_from_zero.mono
  strict w hw ε hε := by
    have w0 : 0 < w := by by_contra k; rw [rayleigh_from_zero.zero w (not_lt.1 k)] at hw; exact lt_irrefl _ hw
    exact (rayleigh_from_zero.climbs w0 w).strict w ⟨le_rfl, le_rfl⟩ ε hε
  low := tendsto_const_nhds.congr' (by filter_upwards [eventually_le_atBot 0] with z hz using (rayleigh_from_zero.zero z hz).symm)
  high := rayleigh_life.top
  size := ⟨4, by norm_num, fun z h0 h1 => by
    have z0 : 0 < z := by by_contra k; rw [rayleigh_from_zero.zero z (not_lt.1 k)] at h0; exact lt_irrefl _ h0
    have e : 1 - rayleigh z = exp (-z ^ 2 / 2) := by unfold rayleigh; rw [max_eq_left z0.le]; ring
    have r : 1 / √(1 - rayleigh z) = exp (z ^ 2 / 4) := by rw [e, ← exp_half, one_div, ← exp_neg]; ring_nf
    have q := add_one_le_exp (z ^ 2 / 4)
    have a0 : 0 ≤ 1 / √(rayleigh z) := by positivity
    rw [r]; nlinarith⟩

lemma life_second {a : ℝ} (ha : 0 < a) (c : ℝ) : Integrable (fun z => z ^ 2) (lifeBase a c) := by
  rw [lifeBase, integrable_map_measure (by fun_prop) (life_meas a c).aemeasurable]
  have := (DirectMomentsLaws.smallest_mgf (s := 2 * a) (by linarith)).1.const_mul (exp (2 * c))
  refine (show Integrable _ (baseOf smallest) from this).congr (.of_forall fun w => ?_)
  simp only [Function.comp_apply]; rw [← exp_add, ← exp_natCast_mul]; congr 1; push_cast; ring

/-! ## Theorem 29 for each -/

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {T : ℕ → Ω → ℝ} {C : ℕ → Ω → EReal} {u b : ℝ}

/-- The ages of a member have a second moment where the standard law has one. -/
lemma truth_of {Φ : ℝ → ℝ} {base : Measure ℝ} (h : Sample Pr T C (member Φ u b)) (hb : 0 < b) (law : Pr.map (T 0) = base.map fun z => u + b * z) (second : Integrable (fun z => z ^ 2) base) : Truth Pr T C Φ u b := by
  refine ⟨h, ?_⟩
  have m : AEMeasurable (T 0) Pr := T_meas h
  have : Integrable (fun y => ((y - u) / b) ^ 2) (Pr.map (T 0)) := by
    rw [law, integrable_map_measure (by fun_prop) (by fun_prop)]
    refine second.congr (.of_forall fun z => ?_)
    simp only [Function.comp_apply]; congr 1; field_simp; ring
  exact (integrable_map_measure (by fun_prop) m).1 this

lemma law_truth {K : Law} (hb : 0 < b) (h : Sample Pr T C (member K.F u b)) : Truth Pr T C K.F u b := by
  have := law_prob h
  refine truth_of h hb ((member_law K hb).1 fun y => ?_) (law_second K)
  rw [map_measureReal_apply_of_aemeasurable (T_meas h) measurableSet_Iic]; exact h.law y

lemma ray_truth {Φ : ℝ → ℝ} {a c : ℝ} (ha : 0 < a) (hΦ : ∀ y, (lifeBase a c).real (Iic y) = Φ y) (hb : 0 < b) (h : Sample Pr T C (member Φ 0 b)) : Truth Pr T C Φ 0 b := by
  have := law_prob h
  refine truth_of h hb ((member_law_ray hΦ hb).1 fun y => ?_) (life_second ha c)
  rw [map_measureReal_apply_of_aemeasurable (T_meas h) measurableSet_Iic]
  have := h.law y
  unfold member at this; rw [sub_zero] at this; exact this

/-- **Theorem 29** of other_measures.rst for the seven families, cases 1, 3 and 4. -/
theorem families_plot (K : Law) (hb : 0 < b) (h : Sample Pr T C (member K.F u b)) {pos : Position} (hr : Rule pos) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, LineGoes K.F u b (points pos (T · ω) (C · ω)) (T · ω) fun n k => pos (T · ω) (C · ω) n (T k ω) :=
  plot_to_truth (law_tame K) hb (law_truth hb h) hr some

/-- **Theorem 29** of other_measures.rst for the seven families, case 2. -/
theorem families_plot_type2 (K : Law) (hb : 0 < b) (h : Sample Pr T (fun _ _ => ⊤) (member K.F u b)) {pos : Position} (hr : Rule pos) {r : ℕ → ℕ} {ρ : ℝ} (hρ : 0 < ρ) (hrn : ∀ᶠ n : ℕ in atTop, ρ * n ≤ r n) {L : ℕ → Ω → ℝ}
    (hL : ∀ᵐ ω ∂Pr, ∀ᶠ n in atTop, EndsAt (T · ω) n (r n) (L n ω)) :
    ∀ᵐ ω ∂Pr, LineGoes K.F u b (fun n => points pos (T · ω) (fun _ => (L n ω : EReal)) n) (T · ω) fun n k => pos (T · ω) (fun _ => (L n ω : EReal)) n (T k ω) :=
  plot_to_truth_type2 (law_tame K) hb (law_truth hb h) hr hρ hrn hL

/-- **Theorem 29** of other_measures.rst for the Exponential and the Rayleigh, cases 1, 3 and 4. -/
theorem ray_plot {Φ : ℝ → ℝ} (hΦ : Φ = exponential ∨ Φ = rayleigh) (hb : 0 < b) (h : Sample Pr T C (member Φ 0 b)) {pos : Position} (hr : Rule pos) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, RayGoes Φ b (points pos (T · ω) (C · ω)) (T · ω) fun n k => pos (T · ω) (C · ω) n (T k ω) := by
  rcases hΦ with rfl | rfl
  · exact plot_to_truth_ray exponential_tame exponential_from_zero.zero hb (ray_truth one_pos exponential_base hb h) hr some
  · exact plot_to_truth_ray rayleigh_tame rayleigh_from_zero.zero hb (ray_truth (by norm_num) rayleigh_base hb h) hr some

/-- **Theorem 29** of other_measures.rst for the Exponential and the Rayleigh, case 2. -/
theorem ray_plot_type2 {Φ : ℝ → ℝ} (hΦ : Φ = exponential ∨ Φ = rayleigh) (hb : 0 < b) (h : Sample Pr T (fun _ _ => ⊤) (member Φ 0 b)) {pos : Position} (hr : Rule pos) {r : ℕ → ℕ} {ρ : ℝ} (hρ : 0 < ρ) (hrn : ∀ᶠ n : ℕ in atTop, ρ * n ≤ r n)
    {L : ℕ → Ω → ℝ} (hL : ∀ᵐ ω ∂Pr, ∀ᶠ n in atTop, EndsAt (T · ω) n (r n) (L n ω)) :
    ∀ᵐ ω ∂Pr, RayGoes Φ b (fun n => points pos (T · ω) (fun _ => (L n ω : EReal)) n) (T · ω) fun n k => pos (T · ω) (fun _ => (L n ω : EReal)) n (T k ω) := by
  rcases hΦ with rfl | rfl
  · exact plot_to_truth_ray_type2 exponential_tame exponential_from_zero.zero hb (ray_truth one_pos exponential_base hb h) hr hρ hrn hL
  · exact plot_to_truth_ray_type2 rayleigh_tame rayleigh_from_zero.zero hb (ray_truth (by norm_num) rayleigh_base hb h) hr hρ hrn hL

/-! ## An end at the `r`-th failure -/

/-- Where no two units fail at one age there is an age of the `r`-th failure, for `1 ≤ r ≤ n`. -/
theorem ends_exist {t : ℕ → ℝ} (inj : ∀ i j, t i = t j → i = j) {n r : ℕ} (h1 : 1 ≤ r) (h2 : r ≤ n) : ∃ L, EndsAt t n r L := by
  classical
  obtain ⟨e, he⟩ := exists_order (c := fun _ => ⊤) (n := n) inj
  have all : (allFails t (fun _ => ⊤) n) = Finset.range n := by unfold allFails; simp [Fails]
  have c : (allFails t (fun _ => ⊤) n).card = n := by rw [all, Finset.card_range]
  have hj : r - 1 < (allFails t (fun _ => ⊤) n).card := by omega
  refine ⟨t (e (r - 1)), ⟨e (r - 1), (fails_of (he.is _ hj)).1, rfl⟩, ?_⟩
  have := failed_order he hj
  rw [show r - 1 + 1 = r by omega] at this
  refine Eq.trans ?_ this
  unfold failed; congr 1; ext k; simp [Fails]

end Surpyval.OtherMeasuresTame

#print axioms Surpyval.OtherMeasuresTame.families_plot
#print axioms Surpyval.OtherMeasuresTame.families_plot_type2
#print axioms Surpyval.OtherMeasuresTame.ray_plot
#print axioms Surpyval.OtherMeasuresTame.ray_plot_type2
#print axioms Surpyval.OtherMeasuresTame.ends_exist
