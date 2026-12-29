import SurpyvalProofs.GrowthCounted

/-!
# Growth models: counts, systems watched over different stretches

The two parts of Theorem 3 of `docs/proofs/growth.rst` after "*Different stretches.*": `growth_counted_different`, for all models but `YamadaDelayedS`, if no counted interval is wider than the shortest stretch and something is narrower than a stretch; and `growth_from0_best`, for a power law with every system watched from the time 0 and every event counted from it. The width (`wide`) is that on the scale of `z`: of `t` for `GoelOkumoto` and `CoxLewis`, of `t²` for `RayleighDefects` (halved here), of `log t` for the power law, infinite from the time 0.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthStretches

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthEnds GrowthExact GrowthShorter GrowthCounted

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-- The width of the time from `l` to `r` on the scale of `z`. -/
noncomputable def wide (K : Kind) (l r : ℝ) : WithTop ℝ := match (span K l r).lo with
  | none => ⊤
  | some p => (((span K l r).hi - p : ℝ) : WithTop ℝ)

/-! ## The variance depends on the width alone -/

/-- Where the law starts and ends moved by the same. -/
lemma vr_shift {μ : Measure ℝ} {s : ℝ} (h0 : it (fun z => z) μ s ≠ 0) (i0 : Integrable (fun z => exp (s * z)) μ) (i1 : Integrable (fun z => z * exp (s * z)) μ) (c : ℝ) : vr (fun z => z) (μ.map (· + c)) s = vr (fun z => z) μ s := by
  have em : MeasurableEmbedding fun z : ℝ => z + c := measurableEmbedding_addRight c
  have e : ∀ z : ℝ, exp (s * (z + c)) = exp (s * c) * exp (s * z) := fun z => by rw [← exp_add]; congr 1; ring
  have e0 : it (fun z => z) (μ.map (· + c)) s = exp (s * c) * it (fun z => z) μ s := by
    unfold it; rw [em.integral_map]; simp only [e]; rw [integral_const_mul]
  have c0 := (exp_pos (s * c)).ne'
  have e1 : mn (fun z => z) (μ.map (· + c)) s = mn (fun z => z) μ s + c := by
    unfold mn; rw [e0, em.integral_map]
    have : ∫ z, (z + c) * exp (s * (z + c)) ∂μ = exp (s * c) * (∫ z, z * exp (s * z) ∂μ + c * it (fun z => z) μ s) := by
      unfold it
      rw [← integral_const_mul c, ← integral_add i1 (i0.const_mul c), ← integral_const_mul]
      congr 1; funext z; rw [e]; ring
    rw [this]; field_simp
  unfold vr; rw [e0, em.integral_map, e1]
  have : ∫ z, (z + c - (mn (fun z => z) μ s + c)) ^ 2 * exp (s * (z + c)) ∂μ = exp (s * c) * ∫ z, (z - mn (fun z => z) μ s) ^ 2 * exp (s * z) ∂μ := by
    rw [← integral_const_mul]; congr 1; funext z; rw [e]; ring
  rw [this, mul_div_mul_left _ _ c0]

lemma Tm_flat (hK : K ≠ .yamada) (l r : ℝ) : Tm K l r = volume.restrict (span K l r).set := by
  unfold Tm
  have : (fun z => ENNReal.ofReal (rho K z)) = 1 := by funext z; cases K <;> first | exact absurd rfl hK | simp [rho]
  rw [this]; exact withDensity_one

/-- A time of the same width that ends with the longer one. -/
lemma moved (hK : K ≠ .yamada) {a e l r : ℝ} (h : Times a e) (hl : Times l r) (hw : wide K l r ≤ wide K a e) :
    ∃ l', Times l' e ∧ a ≤ l' ∧ (K = .power → l ≠ 0 → l' ≠ 0) ∧ (wide K l r < wide K a e → l' ≠ a) ∧ ∃ c, ∀ z, z ∈ (span K l r).set ↔ z + c ∈ (span K l' e).set := by
  obtain ⟨a0, a1⟩ := h
  obtain ⟨l0, l1⟩ := hl
  cases K with
  | yamada => exact absurd rfl hK
  | goel =>
    simp only [wide, span, WithTop.coe_le_coe, WithTop.coe_lt_coe, Span.set, mem_Ioo] at hw ⊢
    refine ⟨l + (e - r), ⟨by linarith, by linarith⟩, by linarith, by simp, fun hs e1 => by linarith, r - e, fun z => ?_⟩
    constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  | cox =>
    simp only [wide, span, WithTop.coe_le_coe, WithTop.coe_lt_coe, Span.set, mem_Ioo] at hw ⊢
    refine ⟨l + (e - r), ⟨by linarith, by linarith⟩, by linarith, by simp, fun hs e1 => by linarith, e - r, fun z => ?_⟩
    constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  | rayleigh =>
    simp only [wide, span, WithTop.coe_le_coe, WithTop.coe_lt_coe, Span.set, mem_Ioo] at hw ⊢
    have n : a ^ 2 ≤ l ^ 2 + (e ^ 2 - r ^ 2) := by linarith
    have n0 : 0 ≤ l ^ 2 + (e ^ 2 - r ^ 2) := (sq_nonneg a).trans n
    have sq := sq_sqrt n0
    have e0 : 0 < e := by linarith
    refine ⟨√(l ^ 2 + (e ^ 2 - r ^ 2)), ⟨sqrt_nonneg _, ?_⟩, Real.le_sqrt_of_sq_le n, by simp, fun hs e1 => ?_, (r ^ 2 - e ^ 2) / 2, fun z => ?_⟩
    · rw [Real.sqrt_lt' e0]; nlinarith
    · rw [e1] at sq; linarith
    · rw [sq]; constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  | power =>
    have r0 : 0 < r := by linarith
    have e0 : 0 < e := by linarith
    by_cases hl : l = 0
    · subst hl
      have ha : a = 0 := by
        by_contra ha
        simp only [wide, span, ite_true, ite_eq_right ha] at hw
        exact absurd hw (by simp)
      subst ha
      refine ⟨0, ⟨le_rfl, a1⟩, le_rfl, fun _ h => absurd rfl h, fun hs => ?_, log e - log r, fun z => ?_⟩
      · simp [wide, span] at hs
      · simp only [span, ite_true, Span.set, mem_Iio]; constructor <;> intro <;> linarith
    · have l0' : 0 < l := lt_of_le_of_ne l0 (Ne.symm hl)
      have p : 0 < l * e / r := by positivity
      have lg : log (l * e / r) = log l + log e - log r := by rw [log_div (by positivity) r0.ne', log_mul l0'.ne' e0.ne']
      refine ⟨l * e / r, ⟨p.le, ?_⟩, ?_, fun _ _ => p.ne', fun hs e1 => ?_, log e - log r, fun z => ?_⟩
      · rw [div_lt_iff₀ r0]; nlinarith
      · by_cases ha : a = 0
        · rw [ha]; exact p.le
        · have a0' : 0 < a := lt_of_le_of_ne a0 (Ne.symm ha)
          simp only [wide, span, ite_eq_right ha, ite_eq_right hl, WithTop.coe_le_coe] at hw
          rw [← log_le_log_iff a0' p, lg]; linarith
      · have ha : a ≠ 0 := by rw [← e1]; exact p.ne'
        simp only [wide, span, ite_eq_right ha, ite_eq_right hl, WithTop.coe_lt_coe] at hs
        rw [← e1, lg] at hs; linarith
      · simp only [span, ite_eq_right hl, ite_eq_right p.ne', Span.set, mem_Ioo, lg]
        constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith

/-- **The wider the time the higher the variance**, for all models but `YamadaDelayedS`. -/
theorem vr_width (hK : K ≠ .yamada) {a e l r s : ℝ} (h : Times a e) (hl : Times l r) (hs : s ∈ K.shapes) (hw : wide K l r ≤ wide K a e) :
    vr (fun z => z) (Tm K l r) s ≤ vr (fun z => z) (Tm K a e) s ∧ (wide K l r < wide K a e → vr (fun z => z) (Tm K l r) s < vr (fun z => z) (Tm K a e) s) := by
  obtain ⟨l', t', al, l0, ne, c, hc⟩ := moved hK h hl hw
  have d := dm_of (K := K) hl (Or.inl hs)
  have j := fun n => integrable_pow_mul_exp_of_mem_interior_integrableExpSet d n
  have e1 : vr (fun z => z) (Tm K l r) s = vr (fun z => z) (Tm K l' e) s := by
    have : Tm K l' e = (Tm K l r).map (· + c) := by
      rw [Tm_flat hK, Tm_flat hK]
      have := ((measurePreserving_add_right (volume : Measure ℝ) c).restrict_preimage (Span.meas (span K l' e))).map_eq
      rw [← this]; congr 2; ext z; exact (hc z).symm
    rw [this, vr_shift (it_pos (Tm_ne hl) d).ne' (by simpa using j 0) (by simpa using j 1)]
  rw [e1]
  have k := vr_shorter (K := K) h t' al le_rfl (dm_of h (Or.inl hs)) (dm_of t' (Or.inl hs))
  refine ⟨k.1, fun hlt => k.2 (fun hp => l0 hp fun hl0 => ?_) (Or.inl (ne hlt))⟩
  subst hp; subst hl0
  simp [wide, span] at hlt

/-! ## Theorem 3 for different stretches -/

/-- **Theorem 3** of growth.rst, *different stretches*, for all models but `YamadaDelayedS`: no counted interval is wider than any stretch, and something is narrower than a stretch, a failure at a known time or a counted interval. -/
theorem growth_counted_different (hK : K ≠ .yamada) (h : D.Legal) (ht : Timed K D) (hw : ∀ k j, wide K (D.l k) (D.r k) ≤ wide K (D.a j) (D.e j)) (hn : Nonempty ι ∨ ∃ k j, wide K (D.l k) (D.r k) < wide K (D.a j) (D.e j))
    (h0 : K = .power → (∃ j, D.a j = 0) → NotFrom0 D) :
    StrictConcaveOn ℝ K.shapes (prof K D) ∧ ((∃ A s, BestCurve K D A s) ↔ FirstCond K D ∧ SecondCond K D) ∧ ∀ A s, BestCurve K D A s → OnePeak K D A s := by
  have wd := fun k j s (hs : s ∈ K.shapes) => vr_width hK (h.watch j) (h.cell k) hs (hw k j)
  have fall : StrictAntiOn (slopeP K D) K.shapes := by
    refine fall_of_less h (fun s hs k => (vW_ge h hs fun j => (wd k j s hs).1).1) (hn.imp_right ?_)
    rintro ⟨k, j, hj⟩
    exact ⟨k, fun s hs => (vW_ge h hs fun j => (wd k j s hs).1).2 ⟨j, (wd k j s hs).2 hj⟩⟩
  exact ⟨concave_of_fall h fall, best_of_fall h ht fall h0⟩

/-- **Theorem 3** of growth.rst: for a power law this holds whenever every system was watched from the time 0 and some event is not counted from it. -/
theorem growth_power_from0 (h : D.Legal) (ht : ∀ i, 0 < D.x i) (ha : ∀ j, D.a j = 0) (hn : NotFrom0 D) :
    StrictConcaveOn ℝ (Ioi 0) (prof .power D) ∧ ((∃ A s, BestCurve .power D A s) ↔ NotLast D) ∧ ∀ A s, BestCurve .power D A s → OnePeak .power D A s := by
  obtain ⟨j0⟩ := h.someW
  have top : ∀ j, wide .power (D.a j) (D.e j) = ⊤ := fun j => by simp [wide, span, ha]
  obtain ⟨g1, g2, g3⟩ := growth_counted_different (K := .power) (by simp) h (fun i => Or.inl (ht i)) (fun k j => by rw [top]; exact le_top) (hn.imp_right fun ⟨k, hk⟩ => ⟨k, j0, by
    rw [top]; simp only [wide, span, ite_eq_right hk]; exact WithTop.coe_lt_top _⟩) (fun _ _ => hn)
  refine ⟨g1, ?_, g3⟩
  rw [g2]
  exact and_iff_right (Or.inr (Or.inl ⟨rfl, j0, ha j0⟩))

/-! ## A power law with everything from the time 0 -/

section
variable [IsEmpty ι] (h : D.Legal) (hl : ∀ k, D.l k = 0) (ha : ∀ j, D.a j = 0)
include h hl ha

/-- `P` is `s Σ n log r - N log Σ e^s`. -/
theorem prof_from0 {s : ℝ} (hs : 0 < s) : prof .power D s = s * ∑ k, D.n k * log (D.r k) - D.N * log (∑ j, D.e j ^ s) := by
  have e0 := fun j => (h.a_nonneg j).trans_lt (h.a_lt j)
  have r0 := fun k => (h.l_nonneg k).trans_lt (h.l_lt k)
  have eN : D.N = ∑ k, D.n k := by unfold History.N; rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty, zero_add]
  have ek : ∀ k, lI .power D k s = s * log (D.r k) - log s := fun k => by unfold lI; rw [hl]; exact lg_from0 (r0 k) hs
  have eW : lW .power D s = log (∑ j, D.e j ^ s) - log s := by
    obtain ⟨j0⟩ := h.someW
    have ei : ∀ j, it (fun z => z) (Tm .power (D.a j) (D.e j)) s = D.e j ^ s / s := fun j => by
      have := lg_from0 (e0 j) hs
      rw [ha]
      have t : Times 0 (D.e j) := ⟨le_rfl, e0 j⟩
      have p := it_pos (Tm_ne (K := .power) t) (dm_of t (Or.inl hs))
      unfold lg at this
      rw [← exp_log p, this, exp_sub, exp_log hs, rpow_def_of_pos (e0 j), mul_comm s]
    unfold lW lg
    rw [it_W h (Or.inl hs)]
    simp only [ei]
    rw [← Finset.sum_div, log_div (Finset.sum_pos (fun j _ => rpow_pos_of_pos (e0 j) s) ⟨j0, Finset.mem_univ j0⟩).ne' hs.ne']
  unfold prof Zx
  rw [eW, Finset.univ_eq_empty (α := ι), Finset.sum_empty]
  simp only [ek, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  rw [← eN, Finset.mul_sum]
  have : ∀ k, D.n k * (s * log (D.r k)) = s * (D.n k * log (D.r k)) := fun k => by ring
  simp only [this]; ring

/-- **Theorem 3** of growth.rst: a power law with every system watched from the time 0 and every event counted from it, the systems not all to the same time. `P` is strictly concave, there is a best fit exactly if the geometric mean of the ends of the counts is above that of the ends of the watches and some count ends before some watch, and there is one at most. -/
theorem growth_from0_best (hd : ∃ j j', D.e j ≠ D.e j') :
    StrictConcaveOn ℝ (Ioi 0) (prof .power D) ∧
    ((∃ A s, BestCurve .power D A s) ↔ (∑ j, log (D.e j)) / Fintype.card σ < (∑ k, D.n k * log (D.r k)) / D.N ∧ ∃ k j, D.r k < D.e j) ∧
    ∀ A s A' s', BestCurve .power D A s → BestCurve .power D A' s' → A' = A ∧ s' = s := by
  let _ : MeasurableSpace σ := ⊤
  have : MeasurableSingletonClass σ := ⟨fun _ => trivial⟩
  obtain ⟨j1, j2, h12⟩ := hd
  have e0 := fun j => (h.a_nonneg j).trans_lt (h.a_lt j)
  have r0 := fun k => (h.l_nonneg k).trans_lt (h.l_lt k)
  have c0 : 0 < (Fintype.card σ : ℝ) := by exact_mod_cast Fintype.card_pos_iff.2 ⟨j1⟩
  -- the log of the sum is one of `GrowthMeans`, with the ends for places
  set μ : Measure σ := Measure.count with hμ
  set z : σ → ℝ := fun j => log (D.e j) with hz
  have eq : ∀ s, lg z μ s = log (∑ j, D.e j ^ s) := fun s => by
    unfold lg it; rw [hμ, integral_count]; congr 1
    exact Finset.sum_congr rfl fun j _ => by rw [rpow_def_of_pos (e0 j), hz, mul_comm]
  have all : ∀ s, s ∈ Dm z μ := fun s => by
    have : ProbabilityTheory.integrableExpSet z μ = univ := eq_univ_of_forall fun s => (Integrable.of_finite : Integrable (fun j => exp (s * z j)) μ)
    rw [Dm, this, interior_univ]; trivial
  have ne : μ ≠ 0 := by
    intro e
    have : μ {j1} = 1 := Measure.count_singleton j1
    rw [e] at this; simp at this
  have sp : ∀ c, ¬∀ᵐ j ∂μ, z j = c := fun c e => by
    rw [hμ, Measure.ae_count_iff] at e
    exact h12 (log_injOn_pos (e0 j1) (e0 j2) ((e j1).trans (e j2).symm))
  -- the slope
  have sl : ∀ s, 0 < s → slopeP .power D s = ∑ k, D.n k * log (D.r k) - D.N * mn z μ s := fun s hs => by
    have d1 := (prof_slopes (K := .power) h (Or.inl hs)).1
    have d2 : HasDerivAt (fun s => s * ∑ k, D.n k * log (D.r k) - D.N * lg z μ s) (∑ k, D.n k * log (D.r k) - D.N * mn z μ s) s :=
      (((hasDerivAt_id s).mul_const _).sub ((growth_log_slopes (all s)).1.const_mul D.N)).congr_deriv (by ring)
    refine d1.unique (d2.congr_of_eventuallyEq ?_)
    filter_upwards [lt_mem_nhds hs] with t ht'
    rw [prof_from0 h hl ha ht', eq]
  have mono : StrictMonoOn (mn z μ) univ := by
    have := mn_strictMono ne sp
    rwa [eq_univ_of_forall all] at this
  have fall : StrictAntiOn (slopeP .power D) Kind.power.shapes := fun x hx y hy hxy => by
    rw [sl x hx, sl y hy]
    have := mul_lt_mul_of_pos_left (mono trivial trivial hxy) h.N_pos
    linarith
  have ht : Timed .power D := fun i => isEmptyElim i
  refine ⟨concave_of_fall h fall, ?_, fun A s A' s' hb hb' => growth_one_best h fall ht hb hb'⟩
  rw [best_iff_turns h fall ht, below_iff h fall, miss_times h ht]
  have m0 : mn z μ 0 = (∑ j, log (D.e j)) / Fintype.card σ := by
    unfold mn it; rw [hμ, integral_count, integral_count]; simp [hz]
  refine and_congr ?_ ?_
  · rw [← m0, lt_div_iff₀ h.N_pos]
    have t : Tendsto (mn z μ) (𝓝[>] 0) (𝓝 (mn z μ 0)) := (growth_log_slopes (all 0)).2.continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    constructor
    · rintro ⟨s, hs, hp⟩
      rw [sl s hs] at hp
      have := mul_lt_mul_of_pos_left (mono trivial trivial (show (0:ℝ) < s from hs)) h.N_pos
      linarith
    · intro hp
      have hp : mn z μ 0 < (∑ k, D.n k * log (D.r k)) / D.N := by rw [lt_div_iff₀ h.N_pos]; exact hp
      obtain ⟨s, h1, h2⟩ := ((t.eventually (gt_mem_nhds hp)).and self_mem_nhdsWithin).exists
      refine ⟨s, h2, ?_⟩
      rw [sl s h2]; rw [lt_div_iff₀ h.N_pos] at h1; linarith
  · show NotLast D ↔ _
    exact or_iff_right fun ⟨i, _⟩ => isEmptyElim i

/-- **Theorem 3** of growth.rst: the same where all systems were watched to one time `e`. There is no best fit if some count ends before `e`; if none does every shape is as good as every other. -/
theorem growth_from0_none {e : ℝ} (he : ∀ j, D.e j = e) : ((∃ k, D.r k < e) → ¬∃ A s, BestCurve .power D A s) ∧ ((∀ k, ¬D.r k < e) → ∀ s, 0 < s → prof .power D s = -(D.N * log (Fintype.card σ))) := by
  obtain ⟨j0⟩ := h.someW
  have e0 : 0 < e := by rw [← he j0]; exact (h.a_nonneg j0).trans_lt (h.a_lt j0)
  have r0 := fun k => (h.l_nonneg k).trans_lt (h.l_lt k)
  have c0 : 0 < (Fintype.card σ : ℝ) := by exact_mod_cast Fintype.card_pos_iff.2 ⟨j0⟩
  have re : ∀ k, D.r k ≤ e := fun k => by obtain ⟨j, -, h2⟩ := h.k_in k; rwa [he] at h2
  have eN : D.N = ∑ k, D.n k := by unfold History.N; rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty, zero_add]
  have form : ∀ s, 0 < s → prof .power D s = s * ∑ k, D.n k * (log (D.r k) - log e) - D.N * log (Fintype.card σ) := fun s hs => by
    rw [prof_from0 h hl ha hs]
    simp only [he, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    rw [log_mul c0.ne' (rpow_pos_of_pos e0 s).ne', log_rpow e0]
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [← eN]; ring
  constructor
  · rintro ⟨k, hk⟩ ⟨A, s, hb⟩
    obtain ⟨hs, -, top⟩ := (growth_best_iff h fun i => isEmptyElim i).1 hb
    have hs : 0 < s := hs
    have neg : ∑ k, D.n k * (log (D.r k) - log e) < 0 := Finset.sum_neg' (fun k _ => mul_nonpos_of_nonneg_of_nonpos (h.n_pos k).le (sub_nonpos.2 (log_le_log (r0 k) (re k)))) ⟨k, Finset.mem_univ k, mul_neg_of_pos_of_neg (h.n_pos k) (sub_neg.2 (log_lt_log (r0 k) hk))⟩
    obtain ⟨t, t0, ts⟩ := exists_between hs
    have := top t t0
    rw [form t t0, form s hs] at this
    nlinarith
  · intro hk s hs
    rw [form s hs, Finset.sum_eq_zero fun k _ => by rw [le_antisymm (re k) (not_lt.1 (hk k)), sub_self, mul_zero]]; ring

end

end Surpyval.GrowthStretches

#print axioms Surpyval.GrowthStretches.growth_counted_different
#print axioms Surpyval.GrowthStretches.growth_power_from0
#print axioms Surpyval.GrowthStretches.growth_from0_best
#print axioms Surpyval.GrowthStretches.growth_from0_none
