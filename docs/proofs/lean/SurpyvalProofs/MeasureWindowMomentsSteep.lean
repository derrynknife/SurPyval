import SurpyvalProofs.MeasureWindowMoments
import SurpyvalProofs.MeasureWindowMomentsEnds

/-!
# Fitting a Weibull by its moments to ages seen through windows: an answer from one Weibull with too high a mean square

Parts of Theorem 38 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`) that hold for windows of any kind. The data and the equations are those
of `MeasureWindowMoments.lean`. `Gathered` says that each unit failed at the last age of all or at the end of its window.

* `some_between`: if of two Weibulls with the mean of the ages one has a mean square that is not below theirs and the other one that is not above, some Weibull has both.
* `some_steep`: if the ages have not gathered, some Weibull has their mean and a lower mean square.
* `solves_of_above` (the second half of part 1): so if the ages have not gathered, and some Weibull with their mean has a mean square that is not below theirs, some Weibull solves
  both equations.
* `none_if_gathered`: if the ages have gathered, none does.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMomentsSteep

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMomentsLimits MeasureWindowMomentsEnds MeasureWindowMoments

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {ι : Type*} [Fintype ι] [Nonempty ι] (D : AgesInWindows ι)

/-- Each unit failed at the last age or at the end of its window. -/
def _root_.Surpyval.MeasureWindowMoments.AgesInWindows.Gathered (D : AgesInWindows ι) : Prop := ∀ i, (D.x i : WithTop ℝ) = D.b i ∨ ∀ j, D.x j ≤ D.x i

/-! ## From a mean square that is too high to one that is too low -/

/-- If one Weibull with the mean of the ages has a mean square that is not below theirs, and another one that is not above, some Weibull has both. -/
theorem some_between {c₀ β₀ c₁ β₁ : ℝ} (hc₀ : 0 < c₀) (hβ₀ : 0 < β₀) (hc₁ : 0 < c₁) (hβ₁ : 0 < β₁) (h₀ : D.under (rate c₀ β₀) 1 = D.total 1)
    (h₁ : D.under (rate c₁ β₁) 1 = D.total 1) (s₀ : D.total 2 ≤ D.under (rate c₀ β₀) 2) (s₁ : D.under (rate c₁ β₁) 2 ≤ D.total 2) :
    ∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  have low : ∃ α, 0 < α ∧ D.MeanHolds α (min β₀ β₁) := by
    rcases min_choice β₀ β₁ with h | h <;> rw [h]
    · exact (holds_iff_rate D hβ₀).mpr ⟨c₀, hc₀, h₀⟩
    · exact (holds_iff_rate D hβ₁).mpr ⟨c₁, hc₁, h₁⟩
  have hm : 0 < min β₀ β₁ := lt_min hβ₀ hβ₁
  have ex : ∀ β, ∃ c, min β₀ β₁ ≤ β → 0 < c ∧ D.under (rate c β) 1 = D.total 1 := fun β => by
    by_cases h : min β₀ β₁ ≤ β
    · obtain ⟨c, hc⟩ := (holds_iff_rate D (hm.trans_le h)).mp (shapes_upward D hm h low)
      exact ⟨c, fun _ => hc⟩
    · exact ⟨1, fun q => absurd q h⟩
  choose C hC using ex
  have uniq : ∀ {c β}, 0 < c → min β₀ β₁ ≤ β → D.under (rate c β) 1 = D.total 1 → C β = c := fun {c β} hc hβ h => by
    obtain ⟨h1, h2⟩ := hC β hβ
    have b0 := hm.trans_le hβ
    rcases lt_trichotomy (C β) c with l | l | l
    · exact absurd (h.trans h2.symm) (under_falls D h1 l b0 le_rfl).ne
    · exact l
    · exact absurd (h2.trans h.symm) (under_falls D hc l b0 le_rfl).ne
  have order : ∀ {c β}, 0 < c → min β₀ β₁ ≤ β → (D.under (rate c β) 1 < D.total 1 → C β < c) ∧ (D.total 1 < D.under (rate c β) 1 → c < C β) := fun {c β} hc hβ => by
    obtain ⟨h1, h2⟩ := hC β hβ
    have b0 := hm.trans_le hβ
    constructor <;> intro h <;> by_contra k
    · rcases (not_lt.mp k).eq_or_lt with e | l
      · rw [e, h2] at h; exact lt_irrefl _ h
      · have := under_falls D hc l b0 le_rfl (k := 1); rw [h2] at this; exact lt_asymm h this
    · rcases (not_lt.mp k).eq_or_lt with e | l
      · rw [← e, h2] at h; exact lt_irrefl _ h
      · have := under_falls D h1 l b0 le_rfl (k := 1); rw [h2] at this; exact lt_asymm h this
  have cont : ContinuousOn C (Ici (min β₀ β₁)) := fun β hβ => by
    obtain ⟨h1, h2⟩ := hC β hβ
    have b0 := hm.trans_le hβ
    have near : ∀ c, 0 < c → Tendsto (fun β' => D.under (rate c β') 1) (𝓝[Ici (min β₀ β₁)] β) (𝓝 (D.under (rate c β) 1)) := fun c hc =>
      (under_cont D hc b0 le_rfl tendsto_const_nhds tendsto_id).mono_left nhdsWithin_le_nhds
    refine tendsto_order.mpr ⟨fun c hc => ?_, fun c hc => ?_⟩
    · have m0 : 0 < max c (C β / 2) := lt_max_of_lt_right (half_pos h1)
      have m1 : max c (C β / 2) < C β := max_lt hc (half_lt_self h1)
      have k := under_falls D m0 m1 b0 le_rfl (k := 1)
      rw [h2] at k
      filter_upwards [(near _ m0).eventually (lt_mem_nhds k), self_mem_nhdsWithin] with β' q1 q2
      exact (le_max_left _ _).trans_lt ((order m0 q2).2 q1)
    · have c0 := h1.trans hc
      have k := under_falls D h1 hc b0 le_rfl (k := 1)
      rw [h2] at k
      filter_upwards [(near _ c0).eventually (gt_mem_nhds k), self_mem_nhdsWithin] with β' q1 q2
      exact (order c0 q2).1 q1
  have sq : ContinuousOn (fun β => D.under (rate (C β) β) 2) (uIcc β₀ β₁) := fun β hβ =>
    (under_cont D (hC β hβ.1).1 (hm.trans_le hβ.1) (by norm_num) ((cont β hβ.1).mono_left (nhdsWithin_mono β fun x hx => hx.1)) (tendsto_id.mono_left nhdsWithin_le_nhds))
  have e₀ := uniq hc₀ (min_le_left _ _) h₀
  have e₁ := uniq hc₁ (min_le_right _ _) h₁
  have mem : D.total 2 ∈ uIcc (D.under (rate (C β₀) β₀) 2) (D.under (rate (C β₁) β₁) 2) := by
    rw [e₀, e₁]; exact Icc_subset_uIcc' ⟨s₁, s₀⟩
  obtain ⟨β, hβ, e⟩ := intermediate_value_uIcc sq mem
  obtain ⟨h1, h2⟩ := hC β hβ.1
  have b0 := hm.trans_le hβ.1
  obtain ⟨α, hα, q⟩ := scale_of_rate h1 b0
  exact ⟨α, β, hα, b0, by rw [AgesInWindows.MeanHolds, under_dens D hα, q, h2], by rw [under_dens D hα, q]; exact e.symm⟩

/-! ## High shapes -/

lemma stay_cont (a : ℝ) (b : WithTop ℝ) : Continuous fun α => stay α a b := by
  induction b using WithTop.recTopCoe with
  | top => simp only [stay_top]; fun_prop
  | coe b => simp only [stay_coe]; fun_prop

/-- The nearest age to `t` in the window: no other age of the window has less of `x ^ 2 - 2 t x`. -/
lemma stay_best {t a x : ℝ} {b : WithTop ℝ} (ha : a < x) (hb : (x : WithTop ℝ) ≤ b) :
    (x - stay t a b) ^ 2 ≤ x ^ 2 - stay t a b ^ 2 - 2 * t * (x - stay t a b) := by
  have key : 0 ≤ (x - stay t a b) * (stay t a b - t) := by
    induction b using WithTop.recTopCoe with
    | top =>
      rw [stay_top]
      rcases le_total t a with h | h
      · rw [max_eq_right h]; exact mul_nonneg (by linarith) (by linarith)
      · rw [max_eq_left h]; simp
    | coe b =>
      have hb := WithTop.coe_le_coe.mp hb
      rw [stay_coe]
      rcases le_total t a with h | h
      · rw [max_eq_right h, min_eq_left (ha.le.trans hb)]; exact mul_nonneg (by linarith) (by linarith)
      · rw [max_eq_left h]
        rcases le_total t b with h' | h'
        · rw [min_eq_left h']; simp
        · rw [min_eq_right h']; exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith)
  nlinarith

/-- If the ages have not gathered, an age `t` has the nearest ages to it in the windows with a mean above theirs and a mean square below theirs. -/
lemma some_age (hg : ¬D.Gathered) : ∃ t, 0 < t ∧ D.total 1 < ∑ i, D.n i * stay t (D.a i) (D.b i) ^ 1 ∧ ∑ i, D.n i * stay t (D.a i) (D.b i) ^ 2 < D.total 2 := by
  set T : ℝ → ℝ := fun t => ∑ i, D.n i * stay t (D.a i) (D.b i) ^ 1 with hT
  have Tc : ∀ k : ℕ, Continuous fun t => ∑ i, D.n i * stay t (D.a i) (D.b i) ^ k := fun k => continuous_finsetSum _ fun i _ => continuous_const.mul ((stay_cont _ _).pow k)
  obtain ⟨m, hm⟩ := Finite.exists_max D.x
  have xm : 0 < D.x m := (D.start m).trans_lt (D.after m)
  have top : D.total 1 < T (D.x m) := by
    have le : ∀ i, D.x i ≤ stay (D.x m) (D.a i) (D.b i) := fun i => by
      have h1 := hm i
      have h2 := D.before i
      generalize D.b i = b at h2
      induction b using WithTop.recTopCoe with
      | top => exact h1.trans (le_max_left _ _)
      | coe b => exact le_min (h1.trans (le_max_left _ _)) (WithTop.coe_le_coe.mp h2)
    obtain ⟨i, hi⟩ := not_forall.mp hg
    rw [not_or, not_forall] at hi
    obtain ⟨hi1, j, hj⟩ := hi
    have lt : D.x i < stay (D.x m) (D.a i) (D.b i) := by
      have h1 : D.x i < D.x m := (not_le.mp hj).trans_le (hm j)
      have h2 := lt_of_le_of_ne (D.before i) hi1
      generalize D.b i = b at h2
      induction b using WithTop.recTopCoe with
      | top => exact h1.trans_le (le_max_left _ _)
      | coe b => exact lt_min (h1.trans_le (le_max_left _ _)) (WithTop.coe_lt_coe.mp h2)
    refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
    · rw [pow_one, pow_one]; exact mul_le_mul_of_nonneg_left (le i) (D.weight i).le
    · rw [pow_one, pow_one]; exact mul_lt_mul_of_pos_left lt (D.weight i)
  have bot : T 0 < D.total 1 := by
    have e : ∀ i, stay 0 (D.a i) (D.b i) = D.a i := fun i => by
      have h2 := D.lt i
      have h0 := D.start i
      generalize D.b i = b at h2
      induction b using WithTop.recTopCoe with
      | top => exact max_eq_right h0
      | coe b => rw [stay_coe, max_eq_right h0, min_eq_left (WithTop.coe_lt_coe.mp h2).le]
    refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => ?_
    rw [e, pow_one, pow_one]; exact mul_lt_mul_of_pos_left (D.after i) (D.weight i)
  obtain ⟨t, ⟨ht, ht'⟩, hmax⟩ := (isCompact_Icc.inter_right (isClosed_le (Tc 1) continuous_const)).exists_isGreatest
    (⟨0, left_mem_Icc.mpr xm.le, bot.le⟩ : (Icc 0 (D.x m) ∩ {t | T t ≤ D.total 1}).Nonempty)
  have ht' : T t ≤ D.total 1 := ht'
  have tm : t < D.x m := lt_of_le_of_ne ht.2 fun q => by rw [q] at ht'; exact not_lt.mpr ht' top
  have beyond : ∀ᶠ s in 𝓝[>] t, t < s ∧ D.total 1 < T s := by
    filter_upwards [Ioo_mem_nhdsGT tm] with s hs
    refine ⟨hs.1, not_le.mp fun q => not_lt.mpr (hmax ⟨⟨ht.1.trans hs.1.le, hs.2.le⟩, q⟩) hs.1⟩
  have at_t : T t = D.total 1 := le_antisymm ht' (ge_of_tendsto (((Tc 1).tendsto t).mono_left nhdsWithin_le_nhds) (beyond.mono fun s hs => hs.2.le))
  have sq : ∑ i, D.n i * stay t (D.a i) (D.b i) ^ 2 < D.total 2 := by
    have sum : ∑ i, D.n i * (D.x i - stay t (D.a i) (D.b i)) ^ 2 ≤ D.total 2 - ∑ i, D.n i * stay t (D.a i) (D.b i) ^ 2 := by
      have e : ∑ i, D.n i * (D.x i ^ 2 - stay t (D.a i) (D.b i) ^ 2 - 2 * t * (D.x i - stay t (D.a i) (D.b i))) =
          D.total 2 - ∑ i, D.n i * stay t (D.a i) (D.b i) ^ 2 - 2 * t * (D.total 1 - T t) := by
        simp only [hT, AgesInWindows.total]
        rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [at_t, sub_self, mul_zero, sub_zero] at e
      rw [← e]
      exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (stay_best (D.after i) (D.before i)) (D.weight i).le
    refine sub_pos.mp (lt_of_lt_of_le ?_ sum)
    obtain ⟨i, hi⟩ : ∃ i, D.x i ≠ stay t (D.a i) (D.b i) := by
      by_contra k
      have k : ∀ i, D.x i = stay t (D.a i) (D.b i) := fun i => not_not.mp fun q => k ⟨i, q⟩
      refine hg fun i => ?_
      have small : ∀ j, D.x j ≤ t := fun j => by
        have h1 := k j
        have h2 := D.after j
        have : stay t (D.a j) (D.b j) ≤ max t (D.a j) := by
          generalize D.b j = b
          induction b using WithTop.recTopCoe with
          | top => exact le_rfl
          | coe b => exact min_le_left _ _
        rcases le_total t (D.a j) with q | q
        · rw [max_eq_right q] at this; linarith
        · rw [max_eq_left q] at this; linarith
      by_cases q : (D.x i : WithTop ℝ) = D.b i
      · exact Or.inl q
      · refine Or.inr fun j => (small j).trans ?_
        have h1 := k i
        have h2 := lt_of_le_of_ne (D.before i) q
        rw [h1]
        generalize D.b i = b at h1 h2
        induction b using WithTop.recTopCoe with
        | top => exact le_max_left _ _
        | coe b =>
          have h2 := WithTop.coe_lt_coe.mp h2
          rw [stay_coe] at h1 ⊢
          rcases le_total (max t (D.a i)) b with q' | q'
          · rw [min_eq_left q']; exact le_max_left _ _
          · rw [min_eq_right q'] at h1; exact absurd h1 h2.ne
    exact Finset.sum_pos' (fun i _ => mul_nonneg (D.weight i).le (sq_nonneg _)) ⟨i, Finset.mem_univ i, mul_pos (D.weight i) (by have := sub_ne_zero.mpr hi; positivity)⟩
  obtain ⟨s, h1, h2⟩ := (beyond.and ((((Tc 2).tendsto t).mono_left nhdsWithin_le_nhds).eventually (gt_mem_nhds sq))).exists
  exact ⟨s, ht.1.trans_lt h1.1, h1.2, h2⟩

/-- **The high shapes**: if the ages have not gathered, some Weibull has their mean and a lower mean square. -/
theorem some_steep (hg : ¬D.Gathered) : ∃ c β, 0 < c ∧ 0 < β ∧ D.under (rate c β) 1 = D.total 1 ∧ D.under (rate c β) 2 < D.total 2 := by
  obtain ⟨t, ht, h1, h2⟩ := some_age D hg
  have lim : ∀ k : ℕ, 1 ≤ k → Tendsto (fun β => D.under (rate (t ^ (-β)) β) k) atTop (𝓝 (∑ i, D.n i * stay t (D.a i) (D.b i) ^ k)) := fun k hk =>
    tendsto_finsetSum _ fun i _ => (mean_steep ht (D.start i) (D.lt i) hk).const_mul _
  obtain ⟨β, ⟨q1, q2⟩, hβ⟩ := (((lim 1 le_rfl).eventually (lt_mem_nhds h1)).and ((lim 2 (by norm_num)).eventually (gt_mem_nhds h2))).and (eventually_gt_atTop 0) |>.exists
  have hc := rpow_pos_of_pos ht (-β)
  obtain ⟨c, hc', e⟩ := rate_of_above D hc hβ q1
  exact ⟨c, β, hc.trans hc', hβ, e, (under_falls D hc hc' hβ (by norm_num)).trans q2⟩

/-- **Theorem 38, the second half of part 1**: if not every unit failed at the last age or at the end of its window, and some Weibull with the mean of the ages has a mean square
that is not below theirs, then some Weibull solves both equations. The windows can be any. -/
theorem solves_of_above (hg : ¬D.Gathered) (h : ∃ α β, 0 < α ∧ 0 < β ∧ D.MeanHolds α β ∧ D.total 2 ≤ D.under (dens α β) 2) : ∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  obtain ⟨α, β, hα, hβ, h1, h2⟩ := h
  obtain ⟨c, β', hc, hβ', e, e'⟩ := some_steep D hg
  rw [AgesInWindows.MeanHolds, under_dens D hα] at h1
  rw [under_dens D hα] at h2
  exact some_between D (rpow_pos_of_pos hα _) hβ hc hβ' h1.symm e h2 e'.le

/-! ## Gathered ages -/

/-- The mean given a window lies in it, and the mean square is above the square of the mean. -/
lemma mean_inside {c β a : ℝ} {b : WithTop ℝ} (hc : 0 < c) (hβ : 0 < β) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) :
    ((meanPower (rate c β) 1 a b : ℝ) : WithTop ℝ) ≤ b ∧ meanPower (rate c β) 1 a b ^ 2 < meanPower (rate c β) 2 a b := by
  have i0 : IntegrableOn (rate c β) (window a b) := by simpa using (fits hc hβ h0 hl 0).dens
  have i1 : IntegrableOn (fun x => x * rate c β x) (window a b) := by simpa using (fits hc hβ h0 hl 1).dens
  have i2 := (fits hc hβ h0 hl 2).dens
  have p0 : 0 < ∫ x in window a b, rate c β x := by
    have t := (fits hc hβ h0 hl 0).parts
    simp only [pow_zero, one_mul, Nat.cast_zero, zero_mul, integral_zero, add_zero] at t
    rw [t]; exact sub_pos.mpr (fail_lt hc hβ h0 hl)
  obtain ⟨d, hd, hd'⟩ : ∃ d : ℝ, a < d ∧ (d : WithTop ℝ) < b := by
    obtain ⟨d, h1, h2⟩ := exists_between hl
    lift d to ℝ using (h2.trans_le le_top).ne
    exact ⟨d, WithTop.coe_lt_coe.mp h1, h2⟩
  set μ := meanPower (rate c β) 1 a b with hμ
  have eμ : ∫ x in window a b, x * rate c β x = μ * ∫ x in window a b, rate c β x := by
    rw [hμ, meanPower, div_mul_cancel₀ _ p0.ne']; simp only [pow_one]
  constructor
  · induction b using WithTop.recTopCoe with
    | top => exact le_top
    | coe b =>
      refine WithTop.coe_le_coe.mpr ?_
      have : ∫ x in window a (b : WithTop ℝ), x * rate c β x ≤ ∫ x in window a (b : WithTop ℝ), b * rate c β x :=
        setIntegral_mono_on i1 (i0.const_mul b) (window_meas _ _) fun x hx => mul_le_mul_of_nonneg_right (WithTop.coe_le_coe.mp hx.2) (rate_pos hc hβ (h0.trans_lt hx.1)).le
      rw [integral_const_mul, eμ] at this
      exact le_of_mul_le_mul_right this p0
  · have e : ∀ x, (x - μ) ^ 2 * rate c β x = x ^ 2 * rate c β x - 2 * μ * (x * rate c β x) + μ ^ 2 * rate c β x := fun x => by ring
    have s1 : IntegrableOn (fun x => x ^ 2 * rate c β x - 2 * μ * (x * rate c β x)) (window a b) := i2.sub (i1.const_mul (2 * μ))
    have ii : IntegrableOn (fun x => (x - μ) ^ 2 * rate c β x) (window a b) := by simp only [e]; exact s1.add (i0.const_mul _)
    have pos : 0 < ∫ x in window a b, (x - μ) ^ 2 * rate c β x := by
      rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' (window_meas a b)).mpr (Eventually.of_forall fun x hx =>
        mul_nonneg (sq_nonneg _) (rate_pos hc hβ (h0.trans_lt hx.1)).le)) ii]
      refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo a d \ {μ}) fun x hx =>
        ⟨mul_ne_zero (pow_ne_zero 2 (sub_ne_zero.mpr hx.2)) (rate_pos hc hβ (h0.trans_lt hx.1.1)).ne', hx.1.1, ((WithTop.coe_lt_coe.mpr hx.1.2).trans hd').le⟩)
      rw [measure_sdiff_null (measure_singleton μ), Real.volume_Ioo]
      exact ENNReal.ofReal_pos.mpr (sub_pos.mpr hd)
    simp only [e] at pos
    rw [integral_add s1 (i0.const_mul _), integral_sub i2 (i1.const_mul _), integral_const_mul, integral_const_mul, eμ] at pos
    rw [meanPower, lt_div_iff₀ p0]
    linarith

/-- **Theorem 38, gathered ages**: if each unit failed at the last age or at the end of its window, no Weibull solves both equations. The windows can be any. -/
theorem none_if_gathered (hg : D.Gathered) : ¬∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  rintro ⟨α, β, hα, hβ, h1, h2⟩
  rw [AgesInWindows.MeanHolds, under_dens D hα] at h1
  rw [under_dens D hα] at h2
  have hc := rpow_pos_of_pos hα (-β)
  generalize α ^ (-β) = c at h1 h2 hc
  obtain ⟨m, hm⟩ := Finite.exists_max D.x
  set X := D.x m
  set y : ι → ℝ := fun i => meanPower (rate c β) 1 (D.a i) (D.b i)
  have hy := fun i => mean_inside hc hβ (D.start i) (D.lt i)
  have each : ∀ i, 0 ≤ y i ^ 2 - D.x i ^ 2 - 2 * X * (y i - D.x i) := fun i => by
    rcases hg i with h | h
    · have q1 : y i ≤ D.x i := WithTop.coe_le_coe.mp (by rw [h]; exact (hy i).1)
      have q2 := hm i
      nlinarith [mul_nonneg (sub_nonneg.mpr q1) (show 0 ≤ 2 * X - y i - D.x i by linarith)]
    · have : D.x i = X := le_antisymm (hm i) (h m)
      rw [this]; nlinarith [sq_nonneg (y i - X)]
  have sum := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => mul_nonneg (D.weight i).le (each i)
  have e : ∑ i, D.n i * (y i ^ 2 - D.x i ^ 2 - 2 * X * (y i - D.x i)) = ∑ i, D.n i * y i ^ 2 - D.total 2 - 2 * X * (D.under (rate c β) 1 - D.total 1) := by
    simp only [AgesInWindows.total, AgesInWindows.under, y]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e, h1, sub_self, mul_zero, sub_zero] at sum
  have lt : ∑ i, D.n i * y i ^ 2 < D.under (rate c β) 2 := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => mul_lt_mul_of_pos_left (hy i).2 (D.weight i)
  linarith

end Surpyval.MeasureWindowMomentsSteep

#print axioms Surpyval.MeasureWindowMomentsSteep.some_between
#print axioms Surpyval.MeasureWindowMomentsSteep.some_steep
#print axioms Surpyval.MeasureWindowMomentsSteep.solves_of_above
#print axioms Surpyval.MeasureWindowMomentsSteep.none_if_gathered
