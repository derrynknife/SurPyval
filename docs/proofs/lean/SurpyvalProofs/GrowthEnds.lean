import SurpyvalProofs.GrowthPeak

/-!
# Growth models with one shape: the lower end of the shapes

As the shape goes to 0 the models go to the rate `h` of the table of `docs/proofs/growth.rst`; there the slope of `P` is the first condition of Theorems 2 and 3 (`growth_slope_near`), with the means of `z` that `h` gives as integrals over the times (`meanH`, `muW`). For a power law with a system watched from the time 0 `P` goes to minus infinity instead, if some event is not counted from 0 (`prof_down`). For `CoxLewis` the lower end is minus infinity (`slope_down`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthEnds

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-! ## Integrals under the rate `h` -/

/-- A function of `z` over the times. -/
lemma span_integral {l r : ℝ} (h : Times l r) (hl : K = .power → l ≠ 0) {f : ℝ → ℝ} (hf : Continuous f) : ∫ t in l..r, K.h t * f (K.z t) = ∫ z, f z ∂(Tm K l r) := by
  rw [integral_Tm h]
  obtain ⟨h0, h1⟩ := h
  have toII : ∀ {a b : ℝ} (f : ℝ → ℝ), a ≤ b → ∫ z in Ioo a b, f z = ∫ z in a..b, f z := fun f hab => by
    rw [intervalIntegral.integral_of_le hab, integral_Ioc_eq_integral_Ioo]
  cases K with
  | goel =>
    simp only [span, Span.set, rho, one_mul, Kind.h, Kind.z]
    rw [toII _ (by linarith), ← intervalIntegral.integral_comp_neg f]
  | yamada =>
    simp only [span, Span.set, rho, Kind.h, Kind.z]
    rw [toII _ (by linarith), ← intervalIntegral.integral_comp_neg (fun z => -z * f z)]
    simp
  | rayleigh =>
    simp only [span, Span.set, rho, one_mul, Kind.h, Kind.z]
    rw [toII _ (by nlinarith)]
    have d : ∀ t ∈ uIcc l r, HasDerivAt (fun t : ℝ => -t ^ 2 / 2) (-t) t := fun t _ => by
      refine (((hasDerivAt_pow 2 t).neg).div_const 2).congr_deriv ?_
      norm_num; ring
    have := intervalIntegral.integral_comp_mul_deriv (g := f) d (by fun_prop) hf
    rw [intervalIntegral.integral_symm (-l ^ 2 / 2), ← this, ← intervalIntegral.integral_neg]
    congr 1; funext t; simp only [Function.comp]; ring
  | power =>
    have hl := hl rfl
    have hl0 : 0 < l := lt_of_le_of_ne h0 (Ne.symm hl)
    simp only [span, Span.set, rho, one_mul, Kind.h, Kind.z]
    rw [ite_eq_right hl]; simp only
    rw [toII _ (log_le_log hl0 h1.le)]
    have pos : ∀ t ∈ uIcc l r, 0 < t := fun t ht => by rw [uIcc_of_le h1.le] at ht; exact hl0.trans_le ht.1
    have d : ∀ t ∈ uIcc l r, HasDerivAt log t⁻¹ t := fun t ht => hasDerivAt_log (pos t ht).ne'
    have := intervalIntegral.integral_comp_mul_deriv (g := f) d (continuousOn_inv₀.mono fun t ht => (pos t ht).ne') hf
    rw [← this]
    congr 1; funext t; simp only [Function.comp]; ring
  | cox =>
    simp only [span, Span.set, rho, one_mul, Kind.h, Kind.z]
    rw [toII _ h1.le]

/-- The mean of `z` from `l` to `r` under the rate `h`: `E_0 z` of the page. -/
noncomputable def meanH (K : Kind) (l r : ℝ) : ℝ := (∫ t in l..r, K.z t * K.h t) / ∫ t in l..r, K.h t

/-- `μ` of the page: the same over all that was watched. -/
noncomputable def muW (K : Kind) (D : History ι κ σ) : ℝ := (∑ j, ∫ t in (D.a j)..(D.e j), K.z t * K.h t) / ∑ j, ∫ t in (D.a j)..(D.e j), K.h t

/-- No power law is watched from the time 0. -/
def Late (K : Kind) (D : History ι κ σ) : Prop := K = .power → ∀ j, D.a j ≠ 0

section
variable (h : D.Legal)
include h

lemma late_able (hl : Late K D) (s : ℝ) : Able K D s := Or.inr hl

lemma late_cell (hl : Late K D) (k : κ) : K = .power → D.l k ≠ 0 := ((able_cell h (Or.inr hl : Able K D (-1)) k)).elim (fun hs hK _ => by subst hK; exact absurd (show (0:ℝ) < -1 from hs) (by norm_num)) id

lemma mk_zero (hl : Late K D) (k : κ) : mI K D k 0 = meanH K (D.l k) (D.r k) := by
  have c := h.cell k
  have a := span_integral c (late_cell h hl k) continuous_id
  have b := span_integral (f := fun _ => 1) c (late_cell h hl k) continuous_const
  unfold mI mn it meanH
  simp only [zero_mul, exp_zero, mul_one]
  simp only [mul_one, id] at a b
  rw [← a, ← b]; congr 2; funext t; ring

lemma mW_zero (hl : Late K D) : mW K D 0 = muW K D := by
  have a := fun j => span_integral (h.watch j) (fun hK => hl hK j) continuous_id
  have b := fun j => span_integral (f := fun _ => 1) (h.watch j) (fun hK => hl hK j) continuous_const
  simp only [mul_one, id] at a b
  have i1 : ∀ j, Integrable (fun z : ℝ => z) (Tm K (D.a j) (D.e j)) := fun j => by
    have := ProbabilityTheory.integrable_pow_mul_exp_of_mem_interior_integrableExpSet (dm_of (K := K) (s := 0) (h.watch j) (Or.inr fun hK => hl hK j)) 1
    simpa using this
  have i0 : ∀ j, Integrable (fun _ : ℝ => (1:ℝ)) (Tm K (D.a j) (D.e j)) := fun j => by
    have := ProbabilityTheory.integrable_pow_mul_exp_of_mem_interior_integrableExpSet (dm_of (K := K) (s := 0) (h.watch j) (Or.inr fun hK => hl hK j)) 0
    simpa using this
  unfold mW mn it muW Wm
  simp only [zero_mul, exp_zero, mul_one]
  rw [integral_finsetSum_measure fun j _ => i1 j, integral_finsetSum_measure fun j _ => i0 j]
  congr 1
  · exact Finset.sum_congr rfl fun j _ => by rw [← a]; congr 1; funext t; ring
  · exact Finset.sum_congr rfl fun j _ => (b j).symm

/-- The slope of `P` at the rate `h`. -/
theorem growth_slope_zero (hl : Late K D) : slopeP K D 0 = Zx K D + ∑ k, D.n k * meanH K (D.l k) (D.r k) - D.N * muW K D := by
  unfold slopeP
  rw [mW_zero h hl]
  congr 2
  exact Finset.sum_congr rfl fun k _ => by rw [mk_zero h hl]

/-- As the shape goes to 0 the slope and `P` go to those at the rate `h`. -/
theorem growth_slope_near (hl : Late K D) : Tendsto (slopeP K D) (𝓝[>] 0) (𝓝 (slopeP K D 0)) ∧ Tendsto (prof K D) (𝓝[>] 0) (𝓝 (prof K D 0)) := by
  have a := prof_slopes h (late_able h hl 0)
  exact ⟨a.2.continuousAt.tendsto.mono_left nhdsWithin_le_nhds, a.1.continuousAt.tendsto.mono_left nhdsWithin_le_nhds⟩

/-- `P` at the shape 0 is that of the rate `h`. -/
lemma prof_zero (ht : Timed K D) (hl : Late K D) {A : ℝ} (hA : 0 < A) : growthLik D K.h A ≤ prof K D 0 + rest K D ∧ growthLik D K.h (bestScale K D 0) = prof K D 0 + rest K D := by
  have e : K.rate 0 = K.h := by funext t; simp [Kind.rate]
  have a := curve_le h ht hA (late_able h hl 0)
  have b := curve_top h ht (late_able h hl 0)
  rw [e] at a b
  exact ⟨a, b⟩

end

/-! ## A power law watched from the time 0 -/

/-- The integral from the time 0. -/
lemma lg_from0 {r s : ℝ} (hr : 0 < r) (hs : 0 < s) : lg (fun z => z) (Tm .power 0 r) s = s * log r - log s := by
  have c : Times 0 r := ⟨le_rfl, hr⟩
  unfold lg
  rw [← rate_span c (Or.inl hs)]
  have e1 : ∫ t in (0:ℝ)..r, Kind.power.rate s t = ∫ t in (0:ℝ)..r, t ^ (s - 1) := by
    rw [intervalIntegral.integral_of_le hr.le, intervalIntegral.integral_of_le hr.le]
    refine setIntegral_congr_fun measurableSet_Ioc fun t ht => ?_
    have ht : 0 < t := ht.1
    show 1 / t * exp (s * log t) = _
    rw [mul_comm s, ← rpow_def_of_pos ht, rpow_sub_one ht.ne']; field_simp
  rw [e1, integral_rpow (Or.inl (by linarith)), show s - 1 + 1 = s by ring, zero_rpow hs.ne', sub_zero, log_div (rpow_pos_of_pos hr s).ne' hs.ne', log_rpow hr]

/-- An event that is not counted from the time 0: one at a known time, or counted from later on. -/
def NotFrom0 (D : History ι κ σ) : Prop := Nonempty ι ∨ ∃ k, D.l k ≠ 0

/-- `P` goes to minus infinity at the lower end if a system was watched from the time 0 and some event is not counted from it. -/
theorem prof_down {D : History ι κ σ} (h : D.Legal) {j0 : σ} (hj : D.a j0 = 0) (hn : NotFrom0 D) : Tendsto (prof .power D) (𝓝[>] 0) atBot := by
  classical
  have able : ∀ s : ℝ, 0 < s → Able .power D s := fun s hs => Or.inl hs
  have e0 : 0 < D.e j0 := by have := h.a_lt j0; rwa [hj] at this
  -- the events counted from 0, and the others
  set N0 := ∑ k, if D.l k = 0 then D.n k else 0 with hN0
  have N1 : N0 < D.N := by
    have le : N0 ≤ ∑ k, D.n k := Finset.sum_le_sum fun k _ => by split_ifs <;> linarith [h.n_pos k]
    rcases hn with ⟨⟨i⟩⟩ | ⟨k, hk⟩
    · have : 0 < ∑ i, D.w i := Finset.sum_pos (fun i _ => h.w_pos i) ⟨i, Finset.mem_univ i⟩
      unfold History.N; linarith
    · have : N0 < ∑ k, D.n k := Finset.sum_lt_sum (fun k _ => by split_ifs <;> linarith [h.n_pos k]) ⟨k, Finset.mem_univ k, by rw [ite_eq_right hk]; exact h.n_pos k⟩
      have : 0 ≤ ∑ i, D.w i := Finset.sum_nonneg fun i _ => (h.w_pos i).le
      unfold History.N; linarith
  -- each part near 0
  have ck : ∀ k, ∃ C, ∀ᶠ s in 𝓝[>] (0:ℝ), D.n k * lI .power D k s ≤ C - (if D.l k = 0 then D.n k else 0) * log s := fun k => by
    by_cases hk : D.l k = 0
    · have r0 : 0 < D.r k := by have := h.l_lt k; rwa [hk] at this
      refine ⟨D.n k * |log (D.r k)|, ?_⟩
      filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with s hs
      have : lI .power D k s = s * log (D.r k) - log s := by unfold lI; rw [hk]; exact lg_from0 r0 hs.1
      rw [this, ite_eq_left hk]
      have : s * log (D.r k) ≤ |log (D.r k)| := by
        have := mul_le_mul_of_nonneg_left (le_abs_self (log (D.r k))) hs.1.le
        have := mul_le_mul_of_nonneg_right hs.2.le (abs_nonneg (log (D.r k)))
        linarith
      have := mul_le_mul_of_nonneg_left this (h.n_pos k).le
      linarith
    · have c := (growth_log_slopes (dm_of (K := .power) (s := 0) (h.cell k) (Or.inr fun _ => hk))).1.continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi (0:ℝ)))
      refine ⟨D.n k * (lI .power D k 0 + 1), ?_⟩
      filter_upwards [c.eventually (gt_mem_nhds (show lI .power D k 0 < lI .power D k 0 + 1 by linarith))] with s hs
      rw [ite_eq_right hk, zero_mul, sub_zero]
      exact mul_le_mul_of_nonneg_left (le_of_lt hs) (h.n_pos k).le
  choose C hC using ck
  have t : Tendsto (fun s : ℝ => |Zx .power D| + ∑ k, C k + D.N * |log (D.e j0)| + (D.N - N0) * log s) (𝓝[>] 0) atBot :=
    tendsto_atBot_add_const_left _ _ ((tendsto_log_nhdsGT_zero).const_mul_atBot (by linarith))
  refine tendsto_atBot_mono' _ ?_ t
  filter_upwards [eventually_all.2 hC, Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with s h1 h2
  have a1 : s * Zx .power D ≤ |Zx .power D| := by
    have := mul_le_mul_of_nonneg_left (le_abs_self (Zx .power D)) h2.1.le
    have := mul_le_mul_of_nonneg_right h2.2.le (abs_nonneg (Zx .power D))
    linarith
  have a2 : ∑ k, D.n k * lI .power D k s ≤ ∑ k, C k - N0 * log s := by
    rw [hN0, Finset.sum_mul, ← Finset.sum_sub_distrib]; exact Finset.sum_le_sum fun k _ => h1 k
  have a3 : -|log (D.e j0)| - log s ≤ lW .power D s := by
    have : lg (fun z => z) (Tm .power (D.a j0) (D.e j0)) s ≤ lW .power D s := by
      unfold lW lg
      refine log_le_log (it_pos (Tm_ne (h.watch j0)) (dm_of (h.watch j0) (Or.inl h2.1))) ?_
      rw [it_W h (able s h2.1)]
      exact Finset.single_le_sum (f := fun j => it (fun z => z) (Tm .power (D.a j) (D.e j)) s) (fun j _ => (it_pos (Tm_ne (h.watch j)) (dm_of (h.watch j) (Or.inl h2.1))).le) (Finset.mem_univ j0)
    rw [hj, lg_from0 e0 h2.1] at this
    have b := mul_le_mul_of_nonneg_left (neg_abs_le (log (D.e j0))) h2.1.le
    have := mul_le_mul_of_nonneg_right h2.2.le (abs_nonneg (log (D.e j0)))
    linarith
  have a4 := mul_le_mul_of_nonneg_left a3 h.N_pos.le
  unfold prof; nlinarith

/-! ## The other end of a `CoxLewis` -/

/-- The mean seen from the other side. -/
lemma mn_mirror (μ : Measure ℝ) (s : ℝ) : mn (fun z => -z) μ s = -mn (fun z => z) μ (-s) := by
  unfold mn it
  have e : ∀ t : ℝ, s * -t = -s * t := fun t => by ring
  simp only [e]
  rw [← neg_div, ← integral_neg]; congr 2; funext t; ring

lemma dm_mirror (μ : Measure ℝ) (hu : Dm (fun z => z) μ = univ) : Dm (fun z : ℝ => -z) μ = univ := by
  have : ProbabilityTheory.integrableExpSet (fun z : ℝ => z) μ = univ := eq_univ_of_univ_subset (by rw [← hu]; exact interior_subset)
  have e : ProbabilityTheory.integrableExpSet (fun z : ℝ => -z) μ = univ := by
    refine eq_univ_of_forall fun s => ?_
    have a : -s ∈ ProbabilityTheory.integrableExpSet (fun z : ℝ => z) μ := by rw [this]; trivial
    have a : Integrable (fun z => exp (-s * z)) μ := a
    show Integrable (fun z => exp (s * -z)) μ
    exact a.congr (Eventually.of_forall fun z => by simp only; congr 1; ring)
  rw [Dm, e, interior_univ]

/-- The first instant that any system was watched. -/
noncomputable def firstSeen (D : History ι κ σ) (h : D.Legal) : ℝ := Finset.univ.inf' (Finset.univ_nonempty_iff.2 h.someW) D.a

lemma cox_all (h : D.Legal) (s : ℝ) : Able .cox D s := Or.inl trivial

/-- As the shape goes to minus infinity the slope of `P` goes to how far the events are from the first instant. -/
theorem slope_down (h : D.Legal) : Tendsto (slopeP .cox D) atBot (𝓝 (∑ i, D.w i * (D.x i - firstSeen D h) + ∑ k, D.n k * (D.l k - firstSeen D h))) := by
  have full : ∀ {l r : ℝ}, Times l r → Dm (fun z => z) (Tm .cox l r) = univ := fun c => (Tm_fin c).2 (fun hK => by simp at hK)
  have low : ∀ {l r : ℝ}, Times l r → (∀ᵐ z ∂(Tm .cox l r), -z ≤ -l) ∧ ∀ c < -l, Tm .cox l r {z | c < -z} ≠ 0 := fun {l r} c => by
    constructor
    · refine (withDensity_absolutelyContinuous _ _).ae_le ?_
      filter_upwards [ae_restrict_mem (Span.meas _)] with z hz
      have : l < z := hz.1
      linarith
    · intro d hd e
      have e : Tm .cox l r (Iio (-d)) = 0 := by convert e using 2; ext z; simp [lt_neg]
      have eT : Tm .cox l r = volume.restrict (Ioo l r) := by
        unfold Tm; simp only [rho, ENNReal.ofReal_one]; exact withDensity_one
      rw [eT, Measure.restrict_apply measurableSet_Iio] at e
      have := measure_mono_null (show Ioo l (min r (-d)) ⊆ Iio (-d) ∩ Ioo l r from fun z hz => ⟨hz.2.trans_le (min_le_right _ _), hz.1, hz.2.trans_le (min_le_left _ _)⟩) e
      rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at this
      have := lt_min c.2 (show l < -d by linarith)
      linarith
  have flip : ∀ {f : ℝ → ℝ} {l : ℝ}, Tendsto (fun s => -f (-s)) atTop (𝓝 (-l)) → Tendsto f atBot (𝓝 l) := fun {f l} hf => by
    have := (hf.comp tendsto_neg_atBot_atTop).neg
    simpa [Function.comp_def] using this
  have ck : ∀ k, Tendsto (mI .cox D k) atBot (𝓝 (D.l k)) := fun k => flip (by
    have := growth_mean_far (z := fun z : ℝ => -z) (Tm_ne (K := .cox) (h.cell k)) (s0 := 0) (fun s _ => by rw [dm_mirror _ (full (h.cell k))]; trivial) (low (h.cell k)).1 (low (h.cell k)).2
    refine this.congr fun s => ?_
    rw [mn_mirror]; rfl)
  have cW : Tendsto (mW .cox D) atBot (𝓝 (firstSeen D h)) := flip (by
    have dW : Dm (fun z => z) (Wm .cox D) = univ := eq_univ_of_forall fun s => dm_W h (cox_all h s)
    have := growth_mean_far (z := fun z : ℝ => -z) (zs := -firstSeen D h) (Wm_ne h) (s0 := 0) (fun s _ => by rw [dm_mirror _ dW]; trivial) (by
      unfold Wm
      rw [ae_finsetSum_measure_iff]
      intro j _
      filter_upwards [(low (h.watch j)).1] with z hz
      exact hz.trans (neg_le_neg (Finset.inf'_le _ (Finset.mem_univ j)))) (fun c hc e => by
      obtain ⟨j, -, hj⟩ := (Finset.inf'_lt_iff _).1 (show firstSeen D h < -c by linarith)
      exact (low (h.watch j)).2 c (by linarith) (le_antisymm (e ▸ Tm_le_W j _) (Measure.zero_le _ _)))
    refine this.congr fun s => ?_
    rw [mn_mirror]; rfl)
  have := ((tendsto_finsetSum Finset.univ fun k _ => (ck k).const_mul (D.n k)).const_add (Zx .cox D)).sub (cW.const_mul D.N)
  refine this.trans (le_of_eq ?_)
  congr 1
  unfold Zx History.N Kind.z
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]; ring

/-! ## The signs of the slope -/

section
variable (h : D.Legal) (fall : StrictAntiOn (slopeP K D) K.shapes)
include h fall

/-- Somewhere it is below 0 exactly if some event does not reach the greatest value of `z`. -/
lemma below_iff : (∃ s ∈ K.shapes, slopeP K D s < 0) ↔ 0 < miss K D h := by
  have t := slope_far (K := K) h
  constructor
  · rintro ⟨s, hs, hn⟩
    -- it is above its limit
    have : -miss K D h ≤ slopeP K D s := by
      refine le_of_tendsto t ?_
      filter_upwards [eventually_ge_atTop (max s 1)] with s' hs'
      exact fall.antitoneOn hs (shapes_up ((le_max_right _ _).trans hs')) ((le_max_left _ _).trans hs')
    linarith
  · intro hp
    obtain ⟨s, h1, h2⟩ := ((t.eventually (gt_mem_nhds (show -miss K D h < 0 by linarith))).and (eventually_ge_atTop 1)).exists
    exact ⟨s, shapes_up h2, h1⟩

/-- Somewhere it is above 0 exactly if it is at the rate `h`. -/
lemma above_iff (hK : K ≠ .cox) (hl : Late K D) : (∃ s ∈ K.shapes, 0 < slopeP K D s) ↔ 0 < slopeP K D 0 := by
  have e : K.shapes = Ioi 0 := by cases K <;> first | rfl | exact absurd rfl hK
  have t := (growth_slope_near h hl).1
  rw [e] at fall ⊢
  constructor
  · rintro ⟨s, hs, hp⟩
    have hs : 0 < s := hs
    obtain ⟨u, u0, us⟩ := exists_between hs
    have : slopeP K D u ≤ slopeP K D 0 := by
      refine ge_of_tendsto t ?_
      filter_upwards [Ioo_mem_nhdsGT u0] with s' hs'
      exact fall.antitoneOn (show 0 < s' from hs'.1) (show 0 < u from u0) hs'.2.le
    have := fall (show 0 < u from u0) (show 0 < s from hs) us
    linarith
  · intro hp
    obtain ⟨s, h1, h2⟩ := ((t.eventually (lt_mem_nhds hp)).and self_mem_nhdsWithin).exists
    exact ⟨s, h2, h1⟩

end

/-- For a power law with a system watched from the time 0, and an event that is not counted from it, it is above 0 somewhere. -/
lemma above_from0 (h : D.Legal) {j0 : σ} (hj : D.a j0 = 0) (hn : NotFrom0 D) : ∃ s ∈ Kind.power.shapes, 0 < slopeP .power D s := by
  have t := prof_down h hj hn
  obtain ⟨s, h1, h2⟩ := ((t.eventually_lt_atBot (prof .power D 1)).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
  by_contra hcon
  push Not at hcon
  have anti : AntitoneOn (prof .power D) (Icc s 1) := antitoneOn_of_deriv_nonpos (convex_Icc s 1) (fun x hx => (prof_slopes h (Or.inl (h2.1.trans_le hx.1))).1.continuousAt.continuousWithinAt)
    (fun x hx => (prof_slopes h (Or.inl (h2.1.trans_le (interior_subset hx).1))).1.differentiableAt.differentiableWithinAt) fun x hx => by
      have m : 0 < x := h2.1.trans_le (interior_subset hx).1
      rw [(prof_slopes h (Or.inl m)).1.deriv]; exact hcon x m
  exact absurd (anti ⟨le_rfl, h2.2.le⟩ ⟨h2.2.le, le_rfl⟩ h2.2.le) (not_le.2 h1)

/-- For a `CoxLewis` it is above 0 somewhere exactly if some event does not reach the first instant. -/
lemma above_cox (h : D.Legal) (fall : StrictAntiOn (slopeP .cox D) univ) : (∃ s ∈ Kind.cox.shapes, 0 < slopeP .cox D s) ↔ 0 < ∑ i, D.w i * (D.x i - firstSeen D h) + ∑ k, D.n k * (D.l k - firstSeen D h) := by
  have t := slope_down h
  constructor
  · rintro ⟨s, -, hp⟩
    refine hp.trans_le (ge_of_tendsto t ?_)
    filter_upwards [eventually_le_atBot s] with s' hs' using fall.antitoneOn trivial trivial hs'
  · intro hp
    obtain ⟨s, hs⟩ := (t.eventually (lt_mem_nhds hp)).exists
    exact ⟨s, trivial, hs⟩

/-- Better than every limiting process, a start is better than the lower end of the shapes. -/
lemma near_of_better (h : D.Legal) (ht : Timed K D) {c : ℝ} (hs : (K = .power ∧ (∃ j, D.a j = 0) ∧ NotFrom0 D) ∨ (Late K D ∧ ∀ A, 0 < A → growthLik D K.h A < c)) : ∀ᶠ s in 𝓝[>] (0:ℝ), prof K D s + rest K D < c := by
  rcases hs with ⟨hK, ⟨j, hj⟩, hn⟩ | ⟨hl, hc⟩
  · subst hK
    filter_upwards [(prof_down h hj hn).eventually_lt_atBot (c - rest .power D)] with s hs; linarith
  · have a := hc _ (scale_pos h ht (late_able h hl 0))
    rw [(prof_zero h ht hl one_pos).2] at a
    filter_upwards [(growth_slope_near h hl).2.eventually (gt_mem_nhds (show prof K D 0 < c - rest K D by linarith))] with s hs; linarith

end Surpyval.GrowthEnds

#print axioms Surpyval.GrowthEnds.growth_slope_zero
#print axioms Surpyval.GrowthEnds.prof_down
#print axioms Surpyval.GrowthEnds.slope_down
