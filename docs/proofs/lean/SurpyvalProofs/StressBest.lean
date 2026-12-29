import SurpyvalProofs.StressLine

/-!
# `AcceleratedLife`: when a line in one stress has a best answer

Theorems L3 (`stress_best_from_ceilings`) and L4 (`stress_best_from_data`) of `docs/proofs/additive_distributional.rst`. L3 rests on ceilings that the code works out; L4 on the data alone.
-/

open Real Set Filter Topology

namespace Surpyval.StressBest

open SpreadLaws SpreadBest SpreadCeiling StressLine

variable {ι : Type*} [Fintype ι]

/-- A line falls faster than a log rises. -/
lemma log_minus_line (R C : ℝ) {k : ℝ} (hk : 0 < k) : Tendsto (fun b : ℝ => R * log b + C - k * b) atTop atBot := by
  have h1 : Tendsto (fun s : ℝ => s * (R * (log s / s) - k)) atTop atBot := by
    have h2 : Tendsto (fun s : ℝ => R * (log s / s) - k) atTop (𝓝 (R * 0 - k)) := (isLittleO_log_id_atTop.tendsto_div_nhds_zero.const_mul R).sub_const _
    exact tendsto_id.atTop_mul_neg (by linarith) h2
  refine (tendsto_atBot_add_const_left _ C h1).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with s hs
  field_simp; ring

/-! ## Theorem L3 -/

/-- A slope that a row has somewhere is one at which it has a ceiling. -/
lemma caps_of_slope (L : SpreadLaw) (k : Known) (z : ℝ) : Caps (L.add k) (L.slope k z) (L.add k z - L.slope k z * z) := fun y => by
  have := L.add_tangent k y z; linarith

lemma continuous_r {w : ℝ} (hw : 0 ≤ w ∧ w ≤ 1) : ContinuousOn (fun t => r w t) (Ioo 0 1) := by
  have h : ContinuousOn (fun t => rho w t) (Ioo 0 1) := by unfold rho; fun_prop
  exact h.log fun t ht => (rho_pos hw ht).ne'

lemma continuous_K {D : StressData ι} (hD : D.Legal) (s : ι → ℝ) : ContinuousOn (K D s) (Ioo 0 1) := by
  have h : ∀ i, ContinuousOn (fun t => D.n i * s i * (D.y i - r (D.w i) t)) (Ioo 0 1) := fun i => continuousOn_const.mul (continuousOn_const.sub (continuous_r (hD.w_mem i)))
  exact (continuousOn_finsetSum _ fun i _ => h i).neg

/-- **Theorem L3** of additive_distributional.rst. Let some member have a higher log-likelihood than every one with `t` in `(0, t1]` or `[t2, 1)`, by some margin, and let finitely many ranges cover `[t1, t2]`, with numbers `s` for each, every one a slope that its row has
somewhere, `sum n s = 0`, and `K > 0` on the range. Then there is a best answer. (With `b` held at 1, an Exponential, `K > 0` is not needed.) -/
theorem stress_best_from_ceilings (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) (held : Prop) {t1 t2 V : ℝ} (h1 : 0 < t1) (h2 : t2 < 1)
    (hthere : ∃ α0 α1 b, Member held α0 α1 b ∧ V < lifeLik L D α0 α1 b)
    (hlow : ∀ t a b, 0 < t → t ≤ t1 → 0 < b → (held → b = 1) → tLik L D t a b ≤ V) (hhigh : ∀ t a b, t2 ≤ t → t < 1 → 0 < b → (held → b = 1) → tLik L D t a b ≤ V)
    {ranges : List (ℝ × ℝ × (ι → ℝ))} (hcover : ∀ t, t1 ≤ t → t ≤ t2 → ∃ x ∈ ranges, x.1 ≤ t ∧ t ≤ x.2.1)
    (hrange : ∀ x ∈ ranges, (∀ i, ∃ z, L.slope (D.known i) z = x.2.2 i) ∧ ∑ i, D.n i * x.2.2 i = 0 ∧ (¬ held → ∀ t, x.1 ≤ t → t ≤ x.2.1 → t1 ≤ t → t ≤ t2 → 0 < K D x.2.2 t)) :
    ∃ α0 α1 b, IsStressBest L D held α0 α1 b := by
  classical
  obtain ⟨j, hj⟩ := hD.some_failed
  have hR := stress_R_pos hD
  -- next to each place of `[t1, t2]` the points as good as one stay between bounds
  have hlocal : ∀ t0 ∈ Icc t1 t2, ∃ U ∈ 𝓝 t0, ∃ B : ℝ, ∀ t ∈ U, t ∈ Icc t1 t2 → ∀ a b, 0 < b → (held → b = 1) → V < tLik L D t a b → |log b| ≤ B ∧ |a| ≤ B := by
    intro t0 ht0
    obtain ⟨x, hx, hx1, hx2⟩ := hcover t0 ht0.1 ht0.2
    obtain ⟨hz, hsum, hK⟩ := hrange x hx
    set s := x.2.2
    have hK0 : ¬ held → 0 < K D s t0 := fun h => hK h t0 hx1 hx2 ht0.1 ht0.2
    choose z hz using hz
    -- the slope of the failure `j` moved a little each way
    have ht0' : t0 ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [ht0.1], by linarith [ht0.2]⟩
    obtain ⟨κ, hκ0, hκ⟩ : ∃ κ, (¬ held → 0 < κ) ∧ κ < K D s t0 := by
      by_cases hh : held
      · exact ⟨K D s t0 - 1, fun h => absurd hh h, by linarith⟩
      · exact ⟨K D s t0 / 2, fun h => half_pos (hK0 h), half_lt_self (hK0 hh)⟩
    have hanti := (turns L .failed).anti
    -- numbers with another slope for `j`
    have hmove : ∀ z', let s' := Function.update s j (L.slope .failed z'); (∀ i, ∃ P, Caps (L.add (D.known i)) (s' i) P) ∧ (∑ i, D.n i * s' i = D.n j * (L.slope .failed z' - s j)) ∧
        ∀ t, K D s' t = K D s t - D.n j * (L.slope .failed z' - s j) * (D.y j - r (D.w j) t) := by
      intro z'
      have hs' : ∀ i, Function.update s j (L.slope .failed z') i = s i + if i = j then L.slope .failed z' - s j else 0 := fun i => by
        by_cases h : i = j
        · subst h; simp
        · simp [h]
      refine ⟨fun i => ?_, ?_, fun t => ?_⟩
      · by_cases h : i = j
        · subst h; rw [Function.update_self, hj]; exact ⟨_, caps_of_slope L .failed z'⟩
        · rw [Function.update_of_ne h, ← hz i]; exact ⟨_, caps_of_slope L _ _⟩
      · simp only [hs', mul_add, Finset.sum_add_distrib, hsum, zero_add, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      · unfold K
        simp only [hs', mul_add, add_mul, Finset.sum_add_distrib, mul_ite, ite_mul, mul_zero, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]; ring
    -- choose the two places so near that `K` stays above `κ`
    have hslc : Continuous (L.slope .failed) := (turns L .failed).cont
    have hzj : L.slope .failed (z j) = s j := by have := hz j; rwa [hj] at this
    have hnear : ∀ᶠ z' in 𝓝 (z j), κ < K D s t0 - D.n j * (L.slope .failed z' - s j) * (D.y j - r (D.w j) t0) := by
      have hc : Continuous fun z' => K D s t0 - D.n j * (L.slope .failed z' - s j) * (D.y j - r (D.w j) t0) := by fun_prop
      refine (hc.tendsto (z j)).eventually_const_lt ?_
      rw [hzj, sub_self, mul_zero, zero_mul, sub_zero]; linarith
    obtain ⟨e, he, hball⟩ := Metric.eventually_nhds_iff.1 hnear
    have hzup := hball (y := z j - e / 2) (by rw [Real.dist_eq, sub_sub_cancel_left, abs_neg, abs_of_pos (half_pos he)]; linarith)
    have hzdn := hball (y := z j + e / 2) (by rw [Real.dist_eq, add_sub_cancel_left, abs_of_pos (half_pos he)]; linarith)
    obtain ⟨hPu, hsu, hKu⟩ := hmove (z j - e / 2)
    obtain ⟨hPd, hsd, hKd⟩ := hmove (z j + e / 2)
    set su := Function.update s j (L.slope .failed (z j - e / 2))
    set sd := Function.update s j (L.slope .failed (z j + e / 2))
    choose Pu hPu using hPu
    choose Pd hPd using hPd
    have hup : 0 < D.n j * (L.slope .failed (z j - e / 2) - s j) := mul_pos (hD.n_pos j) (by rw [← hzj]; exact sub_pos.2 (hanti (by linarith)))
    have hdn : D.n j * (L.slope .failed (z j + e / 2) - s j) < 0 := mul_neg_of_pos_of_neg (hD.n_pos j) (by rw [← hzj]; exact sub_neg.2 (hanti (by linarith)))
    set η := min (D.n j * (L.slope .failed (z j - e / 2) - s j)) (-(D.n j * (L.slope .failed (z j + e / 2) - s j))) with hη
    have hη0 : 0 < η := lt_min hup (by linarith)
    set C := |∑ i, D.n i * Pu i| + |∑ i, D.n i * Pd i| with hC
    have hKe : ∀ (s' : ι → ℝ), κ < K D s' t0 → ∀ᶠ t in 𝓝 t0, κ < K D s' t := fun s' h =>
      ((continuous_K hD s').continuousAt (Ioo_mem_nhds ht0'.1 ht0'.2)).tendsto.eventually_const_lt h
    have hU := (hKe su (by rw [hKu]; exact hzup)).and (hKe sd (by rw [hKd]; exact hzdn))
    refine ⟨_, hU, ?_⟩
    -- the bound with both signs of `a`
    have hbound : ∀ t, (κ < K D su t ∧ κ < K D sd t) → ∀ a b, 0 < b → tLik L D t a b ≤ D.R * log b + C - κ * b - η * |a| := by
      intro t ht a b hb
      have u1 := stress_step L hD hPu t a b
      have d1 := stress_step L hD hPd t a b
      rw [hsu] at u1
      rw [hsd] at d1
      have c1 := le_abs_self (∑ i, D.n i * Pu i)
      have c2 := le_abs_self (∑ i, D.n i * Pd i)
      have c3 := abs_nonneg (∑ i, D.n i * Pu i)
      have c4 := abs_nonneg (∑ i, D.n i * Pd i)
      have k1 := mul_le_mul_of_nonneg_left ht.1.le hb.le
      have k2 := mul_le_mul_of_nonneg_left ht.2.le hb.le
      rcases le_total 0 a with h | h
      · rw [abs_of_nonneg h]
        have := mul_le_mul_of_nonneg_left (min_le_left (D.n j * (L.slope .failed (z j - e / 2) - s j)) (-(D.n j * (L.slope .failed (z j + e / 2) - s j)))) h
        rw [← hη] at this; linarith
      · rw [abs_of_nonpos h]
        have := mul_le_mul_of_nonneg_left (min_le_right (D.n j * (L.slope .failed (z j - e / 2) - s j)) (-(D.n j * (L.slope .failed (z j + e / 2) - s j)))) (neg_nonneg.2 h)
        rw [← hη] at this; linarith
    by_cases hh : held
    · -- `b = 1`, and `a` is bounded
      refine ⟨|(C - κ - V) / η|, fun t ht _ a b hb h1 hV => ?_⟩
      have h3 := hbound t ht a b hb
      rw [h1 hh, log_one, mul_zero, mul_one, zero_add] at h3
      rw [h1 hh] at hV
      refine ⟨by rw [h1 hh, log_one, abs_zero]; exact abs_nonneg _, le_trans ?_ (le_abs_self _)⟩
      rw [le_div_iff₀ hη0]; linarith
    replace hκ0 := hκ0 hh
    -- so `b` and `a` are bounded
    obtain ⟨B1, hB1⟩ := eventually_atTop.1 ((log_minus_line D.R C hκ0).eventually_lt_atBot V)
    set B2 := max B1 1 with hB2
    refine ⟨|(V - C) / D.R| + |log B2| + |(D.R * log B2 + C - V) / η|, fun t ht _ a b hb _ hV => ?_⟩
    have h3 := hbound t ht a b hb
    have h4 : b ≤ B2 := by
      by_contra hn
      have := hB1 b ((le_max_left _ _).trans (not_le.1 hn).le)
      have := mul_nonneg hη0.le (abs_nonneg a)
      linarith
    have h5 : log b ≤ log B2 := log_le_log hb h4
    have h6 : (V - C) / D.R ≤ log b := by
      rw [div_le_iff₀ hR]
      have := mul_nonneg hη0.le (abs_nonneg a)
      have := mul_pos hκ0 hb
      linarith
    have h7 : |a| ≤ (D.R * log B2 + C - V) / η := by
      rw [le_div_iff₀ hη0]
      have := mul_pos hκ0 hb
      have := mul_le_mul_of_nonneg_left h5 hR.le
      linarith
    have a1 := neg_abs_le ((V - C) / D.R)
    have a2 := le_abs_self (log B2)
    have a3 := le_abs_self ((D.R * log B2 + C - V) / η)
    have a4 := abs_nonneg ((V - C) / D.R)
    have a5 := abs_nonneg (log B2)
    have a6 := abs_nonneg ((D.R * log B2 + C - V) / η)
    exact ⟨abs_le.2 ⟨by linarith, by linarith⟩, by linarith⟩
  -- one bound for all of `[t1, t2]`
  have hglobal : ∃ B : ℝ, ∀ t ∈ Icc t1 t2, ∀ a b, 0 < b → (held → b = 1) → V < tLik L D t a b → |log b| ≤ B ∧ |a| ≤ B := by
    choose! U hU B hB using hlocal
    obtain ⟨T, hT, hsub⟩ := isCompact_Icc.elim_nhds_subcover U hU
    refine ⟨∑ t ∈ T, |B t|, fun t ht a b hb h1 hV => ?_⟩
    obtain ⟨t0, ht0, htU⟩ := mem_iUnion₂.1 (hsub ht)
    obtain ⟨k1, k2⟩ := hB t0 (hT t0 ht0) t htU ht a b hb h1 hV
    have k3 := (le_abs_self (B t0)).trans (Finset.single_le_sum (f := fun t => |B t|) (fun i _ => abs_nonneg _) ht0)
    exact ⟨k1.trans k3, k2.trans k3⟩
  obtain ⟨B, hB⟩ := hglobal
  -- the highest point over a closed and bounded set, in `(t, a, log b)`
  let f : ℝ × ℝ × ℝ → ℝ := fun v => tLik L D v.1 v.2.1 (exp v.2.2)
  let Kset : Set (ℝ × ℝ × ℝ) := (Icc t1 t2 ×ˢ Icc (-B) B ×ˢ Icc (-B) B) ∩ {v | held → v.2.2 = 0}
  have hKc : IsCompact Kset := by
    refine (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)).inter_right ?_
    by_cases hh : held
    · simp only [hh, forall_true_left]; exact isClosed_eq (by fun_prop) continuous_const
    · simp only [hh, IsEmpty.forall_iff, ofPred_true]; exact isClosed_univ
  have hfc : ContinuousOn f Kset := by
    have k1 : ContinuousOn (fun v : ℝ × ℝ × ℝ => D.R * log (exp v.2.2)) Kset := by simp only [log_exp]; fun_prop
    have k2 : ∀ i, ContinuousOn (fun v : ℝ × ℝ × ℝ => r (D.w i) v.1) Kset := fun i =>
      (continuous_r (hD.w_mem i)).comp continuous_fst.continuousOn fun v hv => ⟨h1.trans_le hv.1.1.1, hv.1.1.2.trans_lt h2⟩
    have k3 : ∀ i, ContinuousOn (fun v : ℝ × ℝ × ℝ => exp v.2.2 * (D.y i - r (D.w i) v.1) - v.2.1) Kset := fun i =>
      ((continuous_exp.comp continuous_snd.snd).continuousOn.mul (continuousOn_const.sub (k2 i))).sub continuous_snd.fst.continuousOn
    exact k1.add (continuousOn_finsetSum _ fun i _ => ((L.continuous_add (D.known i)).comp_continuousOn (k3 i)).const_mul (D.n i))
  have hin : ∀ α0 α1 b, Member held α0 α1 b → V < lifeLik L D α0 α1 b → (α1 / (α0 + α1), b * log (α0 + α1), log b) ∈ Kset := by
    intro α0 α1 b hm hV
    obtain ⟨ht, e⟩ := life_t' L hD (b := b) hm.1 hm.2.1
    rw [e] at hV
    have k1 : t1 < α1 / (α0 + α1) := by
      by_contra hn; exact absurd (hlow _ _ _ ht.1 (not_lt.1 hn) hm.2.2.1 hm.2.2.2) (not_le.2 hV)
    have k2 : α1 / (α0 + α1) < t2 := by
      by_contra hn; exact absurd (hhigh _ _ _ (not_lt.1 hn) ht.2 hm.2.2.1 hm.2.2.2) (not_le.2 hV)
    obtain ⟨k3, k4⟩ := hB _ ⟨k1.le, k2.le⟩ _ _ hm.2.2.1 hm.2.2.2 hV
    exact ⟨⟨⟨k1.le, k2.le⟩, abs_le.1 k4, abs_le.1 k3⟩, fun h => by rw [hm.2.2.2 h, log_one]⟩
  have hfv : ∀ α0 α1 b, Member held α0 α1 b → lifeLik L D α0 α1 b = f (α1 / (α0 + α1), b * log (α0 + α1), log b) := fun α0 α1 b hm => by
    rw [(life_t' L hD (b := b) hm.1 hm.2.1).2]; simp only [f, exp_log hm.2.2.1]
  obtain ⟨α0, α1, b, hm, hV⟩ := hthere
  obtain ⟨⟨t, a, v⟩, hv, hmax⟩ := hKc.exists_isMaxOn ⟨_, hin α0 α1 b hm hV⟩ hfc
  have ht : 0 < t ∧ t < 1 := ⟨h1.trans_le hv.1.1.1, hv.1.1.2.trans_lt h2⟩
  have hc : 0 < exp (a / exp v) := exp_pos _
  have e : lifeLik L D (exp (a / exp v) * (1 - t)) (exp (a / exp v) * t) (exp v) = f (t, a, v) := by
    rw [life_t L hD hc ht, log_exp]; simp only [f]; congr 1; field_simp
  have hVmax : V < f (t, a, v) := by
    rw [hfv α0 α1 b hm] at hV
    exact hV.trans_le (isMaxOn_iff.1 hmax _ (hin α0 α1 b hm (by rw [hfv α0 α1 b hm]; exact hV)))
  refine ⟨_, _, _, ⟨mul_pos hc (sub_pos.2 ht.2), mul_pos hc ht.1, exp_pos v, fun h => by rw [show v = 0 from hv.2 h, exp_zero]⟩, fun α0' α1' b' hm' => ?_⟩
  rw [e]
  rcases le_or_gt (lifeLik L D α0' α1' b') V with h | h
  · exact h.trans hVmax.le
  · rw [hfv _ _ _ hm'] at h ⊢
    exact isMaxOn_iff.1 hmax _ (hin _ _ _ hm' (by rw [hfv _ _ _ hm']; exact h))

/-! ## Theorem L4 -/

/-- What Theorem L4 asks of the data: at the lowest and at the highest stress some unit failed at a known age or was still running; one failed at a known age or was found failed above the lowest stress, and one below the highest; and, unless `b` is held,
no scales, 0 or above at every stress, are the ages of all failures. -/
structure Tells (D : StressData ι) (held : Prop) : Prop where
  low : ∃ i, D.w i = 0 ∧ D.known i ≠ .found
  high : ∃ i, D.w i = 1 ∧ D.known i ≠ .found
  above : ∃ i, 0 < D.w i ∧ D.known i ≠ .running
  below : ∃ i, D.w i < 1 ∧ D.known i ≠ .running
  off_line : ¬ held → ¬ ∃ α0 α1, 0 ≤ α0 ∧ 0 ≤ α1 ∧ ∀ i, D.known i = .failed → lifeAt α0 α1 (D.w i) = exp (D.y i)

lemma lifeAt_pos {α0 α1 w : ℝ} (h0 : 0 < α0) (h1 : 0 < α1) (hw : 0 ≤ w ∧ w ≤ 1) : 0 < lifeAt α0 α1 w := by
  unfold lifeAt
  rcases hw.1.eq_or_lt with h | h
  · rw [← h]; linarith
  · nlinarith [mul_pos h h1, mul_nonneg (sub_nonneg.2 hw.2) h0.le]

/-- The chance to have failed by `z < 0` falls at least as a power of `e`. -/
lemma found_line (L : SpreadLaw) : ∃ C k : ℝ, 0 < k ∧ ∀ z, L.add .found z ≤ C + k * z :=
  ⟨L.add .found (-1) + L.slope .found (-1), L.slope .found (-1), div_pos (L.lc.pos _) (L.lc.F_pos _), fun z => by have := L.add_tangent .found z (-1); linarith⟩

/-- The log-likelihood is at most `R log b`, a constant, and what any one row takes. -/
lemma one_row (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) {A : ℝ} (hA0 : 0 ≤ A) (hA : ∀ z, log (L.g z) ≤ A) (α0 α1 b : ℝ) (j : ι) :
    lifeLik L D α0 α1 b ≤ D.R * log b + (∑ i, D.n i) * A + D.n j * L.add (D.known j) (b * (D.y j - log (lifeAt α0 α1 (D.w j)))) := by
  classical
  have h1 : ∀ i, D.n i * L.add (D.known i) (b * (D.y i - log (lifeAt α0 α1 (D.w i)))) ≤ D.n i * A := fun i => by
    refine mul_le_mul_of_nonneg_left ?_ (hD.n_pos i).le
    by_cases hk : D.known i = .failed
    · rw [hk]; exact hA _
    · exact (L.add_neg hk _).le.trans hA0
  unfold lifeLik
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), Finset.sum_mul]
  have h2 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ.erase j) => h1 i
  have h3 : ∑ i ∈ Finset.univ.erase j, D.n i * A ≤ ∑ i, D.n i * A := Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun i _ _ => mul_nonneg (hD.n_pos i).le hA0
  linarith

/-- **Theorem L4** of additive_distributional.rst. If the data tell enough (`Tells`), there is a best answer. -/
theorem stress_best_from_data (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) (held : Prop) (h : Tells D held) : ∃ α0 α1 b, IsStressBest L D held α0 α1 b := by
  classical
  have hR := stress_R_pos hD
  obtain ⟨A, k, hk, htail⟩ := L.density_tails
  have hA0 : 0 ≤ |A| := abs_nonneg A
  have hA : ∀ z, log (L.g z) ≤ |A| := fun z => (htail z).trans (by linarith [le_abs_self A, mul_nonneg hk.le (abs_nonneg z)])
  obtain ⟨CF, kF, hkF, hfound⟩ := found_line L
  set N := (∑ i, D.n i) * |A| with hN
  set V := lifeLik L D 1 1 1 with hV
  let g : ℝ × ℝ × ℝ → ℝ := fun v => lifeLik L D (exp v.1) (exp v.2.1) (exp v.2.2)
  -- the points as good as one are bounded, in the logs of the scales and of `b`
  have hbd : ∃ m : ℕ, ∀ v : ℝ × ℝ × ℝ, (held → v.2.2 = 0) → V ≤ g v → v ∈ Icc (-(m : ℝ)) m ×ˢ Icc (-(m : ℝ)) m ×ˢ Icc (-(m : ℝ)) m := by
    by_contra hno
    push Not at hno
    choose v hheld hVv hout using hno
    let U : Ultrafilter ℕ := hyperfilter ℕ
    have hUtop : (U : Filter ℕ) ≤ atTop := by rw [← Nat.cofinite_eq_atTop]; exact hyperfilter_le_cofinite
    have hlim : ∀ f : ℕ → ℝ, ∃ x : EReal, Tendsto (fun n => (f n : EReal)) U (𝓝 x) := fun f => by
      obtain ⟨x, -, hx⟩ := isCompact_univ.ultrafilter_le_nhds (U.map fun n => (f n : EReal)) (by simp)
      exact ⟨x, hx⟩
    -- a bound for the log-likelihood that goes to minus infinity is a contradiction
    have hcontra : ∀ f : ℕ → ℝ, (∀ᶠ n in (U : Filter ℕ), g (v n) ≤ f n) → Tendsto f U atBot → False := fun f h1 h2 => by
      obtain ⟨n, n1, n2⟩ := (h1.and (h2.eventually_lt_atBot V)).exists
      exact absurd (hVv n) (not_le.2 (n1.trans_lt n2))
    have hone : ∀ j n, g (v n) ≤ D.R * (v n).2.2 + N + D.n j * L.add (D.known j) (exp (v n).2.2 * (D.y j - log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j)))) := fun j n => by
      have := one_row L hD hA0 hA (exp (v n).1) (exp (v n).2.1) (exp (v n).2.2) j
      rwa [log_exp] at this
    have hall : ∀ n, g (v n) ≤ D.R * (v n).2.2 + N := fun n => by
      obtain ⟨j, hj⟩ := hD.some_failed
      have h1 := one_row L hD hA0 hA (exp (v n).1) (exp (v n).2.1) (exp (v n).2.2) j
      -- (every row is at most its weight times `|A|`)
      have h2 : ∀ i, D.n i * L.add (D.known i) (exp (v n).2.2 * (D.y i - log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w i)))) ≤ D.n i * |A| := fun i => by
        refine mul_le_mul_of_nonneg_left ?_ (hD.n_pos i).le
        by_cases hk : D.known i = .failed
        · rw [hk]; exact hA _
        · exact (L.add_neg hk _).le.trans hA0
      have h3 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h2 i
      rw [← Finset.sum_mul] at h3
      simp only [g, lifeLik, log_exp]; linarith
    obtain ⟨x0, hx0⟩ := hlim fun n => (v n).1
    obtain ⟨x1, hx1⟩ := hlim fun n => (v n).2.1
    obtain ⟨xb, hxb⟩ := hlim fun n => (v n).2.2
    -- the scale at a stress above 0 goes to infinity with the one at the highest, and below 1 with the one at the lowest
    have hinf1 : x1 = ⊤ → ∀ j, 0 < D.w j → Tendsto (fun n => log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))) U atTop := fun e j hj => by
      rw [e] at hx1
      have h1 : Tendsto (fun n => (v n).2.1) U atTop := EReal.tendsto_coe_nhds_top_iff.1 hx1
      have h2 : Tendsto (fun n => D.w j * exp (v n).2.1) U atTop := (tendsto_exp_atTop.comp h1).const_mul_atTop hj
      refine tendsto_log_atTop.comp (tendsto_atTop_mono (fun n => ?_) h2)
      unfold lifeAt
      have := mul_nonneg (sub_nonneg.2 (hD.w_mem j).2) (exp_pos (v n).1).le
      linarith
    have hinf0 : x0 = ⊤ → ∀ j, D.w j < 1 → Tendsto (fun n => log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))) U atTop := fun e j hj => by
      rw [e] at hx0
      have h1 : Tendsto (fun n => (v n).1) U atTop := EReal.tendsto_coe_nhds_top_iff.1 hx0
      have h2 : Tendsto (fun n => (1 - D.w j) * exp (v n).1) U atTop := (tendsto_exp_atTop.comp h1).const_mul_atTop (sub_pos.2 hj)
      refine tendsto_log_atTop.comp (tendsto_atTop_mono (fun n => ?_) h2)
      unfold lifeAt
      have := mul_nonneg (hD.w_mem j).1 (exp_pos (v n).2.1).le
      linarith
    -- `b` does not go to 0
    have hb0 : xb ≠ ⊥ := fun e => by
      rw [e] at hxb
      have h1 : Tendsto (fun n => (v n).2.2) U atBot := EReal.tendsto_coe_nhds_bot_iff.1 hxb
      exact hcontra _ (Eventually.of_forall hall) (tendsto_atBot_add_const_right _ N (h1.const_mul_atBot hR))
    by_cases hbt : xb = ⊤
    · -- `b` goes to infinity
      rw [hbt] at hxb
      have hb1 : Tendsto (fun n => (v n).2.2) U atTop := EReal.tendsto_coe_nhds_top_iff.1 hxb
      have hbe : Tendsto (fun n => exp (v n).2.2) U atTop := tendsto_exp_atTop.comp hb1
      have hnh : ¬ held := fun hh => by
        obtain ⟨n, hn⟩ := (hb1.eventually_gt_atTop 0).exists
        exact absurd (hheld n hh) hn.ne'
      -- the bound that every row off by `δ` gives
      have hfall : ∀ C c, 0 < c → Tendsto (fun n => D.R * (v n).2.2 + C - c * exp (v n).2.2) U atBot := fun C c hc => by
        have := (log_minus_line D.R C hc).comp hbe
        refine this.congr fun n => ?_
        simp only [Function.comp, log_exp]
      -- so the scale at each failure's stress goes to its age
      have hfail : ∀ j, D.known j = .failed → Tendsto (fun n => log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))) U (𝓝 (D.y j)) := by
        intro j hj
        rw [Metric.tendsto_nhds]
        intro δ hδ
        by_contra hn
        have hn' : ∀ᶠ n in (U : Filter ℕ), ¬ dist (log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))) (D.y j) < δ := Ultrafilter.eventually_not.2 hn
        refine hcontra _ ?_ (hfall (N + D.n j * A) (D.n j * k * δ) (by have := hD.n_pos j; positivity))
        filter_upwards [hn'] with n hn
        rw [not_lt, Real.dist_eq, abs_sub_comm] at hn
        refine (hone j n).trans ?_
        rw [hj]
        have h1 := htail (exp (v n).2.2 * (D.y j - log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))))
        rw [abs_mul, abs_of_pos (exp_pos _)] at h1
        have h2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hn (exp_pos (v n).2.2).le) hk.le
        have h3 := mul_le_mul_of_nonneg_left (h1.trans (sub_le_sub_left h2 A)) (hD.n_pos j).le
        simp only [SpreadLaw.add]; linarith
      -- a unit whose stress has a scale that goes to infinity
      have hgone : ∀ j, D.known j ≠ .running → Tendsto (fun n => log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))) U atTop → False := by
        intro j hj ht
        by_cases hf : D.known j = .failed
        · exact not_tendsto_nhds_of_tendsto_atTop ht _ (hfail j hf)
        · have hfo : D.known j = .found := by cases hk : D.known j <;> simp_all
          refine hcontra _ ?_ (hfall (N + D.n j * CF) (D.n j * kF) (mul_pos (hD.n_pos j) hkF))
          filter_upwards [ht.eventually_ge_atTop (D.y j + 1)] with n hn
          refine (hone j n).trans ?_
          rw [hfo]
          have h1 := hfound (exp (v n).2.2 * (D.y j - log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))))
          have h2 : exp (v n).2.2 * (D.y j - log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))) ≤ exp (v n).2.2 * -1 := mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
          have h3 := mul_le_mul_of_nonneg_left (h1.trans (add_le_add_right (mul_le_mul_of_nonneg_left h2 hkF.le) CF)) (hD.n_pos j).le
          linarith
      have h1t : x1 ≠ ⊤ := fun e => by obtain ⟨j, hj, hk⟩ := h.above; exact hgone j hk (hinf1 e j hj)
      have h0t : x0 ≠ ⊤ := fun e => by obtain ⟨j, hj, hk⟩ := h.below; exact hgone j hk (hinf0 e j hj)
      -- then the scales have limits, and these are the ages of all failures
      have hscale : ∀ (f : ℕ → ℝ) (x : EReal), Tendsto (fun n => (f n : EReal)) U (𝓝 x) → x ≠ ⊤ → ∃ α, 0 ≤ α ∧ Tendsto (fun n => exp (f n)) U (𝓝 α) := by
        intro f x hx hne
        induction x with
        | bot => exact ⟨0, le_rfl, tendsto_exp_atBot.comp (EReal.tendsto_coe_nhds_bot_iff.1 hx)⟩
        | coe x => exact ⟨exp x, (exp_pos x).le, (continuous_exp.tendsto x).comp (EReal.tendsto_coe.1 hx)⟩
        | top => exact absurd rfl hne
      obtain ⟨β0, hβ0, l0⟩ := hscale _ _ hx0 h0t
      obtain ⟨β1, hβ1, l1⟩ := hscale _ _ hx1 h1t
      refine h.off_line hnh ⟨β0, β1, hβ0, hβ1, fun j hj => ?_⟩
      have a1 : Tendsto (fun n => lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j)) U (𝓝 (lifeAt β0 β1 (D.w j))) := (l0.const_mul _).add (l1.const_mul _)
      have a2 : Tendsto (fun n => lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j)) U (𝓝 (exp (D.y j))) := by
        refine ((continuous_exp.tendsto _).comp (hfail j hj)).congr fun n => ?_
        exact exp_log (lifeAt_pos (exp_pos _) (exp_pos _) (hD.w_mem j))
      exact tendsto_nhds_unique a1 a2
    · -- `b` has a limit between
      lift xb to ℝ using ⟨hbt, hb0⟩
      have hb1 : Tendsto (fun n => (v n).2.2) U (𝓝 xb) := EReal.tendsto_coe.1 hxb
      have hbe : Tendsto (fun n => exp (v n).2.2) U (𝓝 (exp xb)) := (continuous_exp.tendsto xb).comp hb1
      have hRb : Tendsto (fun n => D.R * (v n).2.2 + N) U (𝓝 (D.R * xb + N)) := (hb1.const_mul _).add_const _
      -- a row whose part goes to minus infinity
      have hrow : ∀ j, Tendsto (fun n => L.add (D.known j) (exp (v n).2.2 * (D.y j - log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))))) U atBot → False := fun j hj =>
        hcontra _ (Eventually.of_forall fun n => hone j n) (hRb.add_atBot (hj.const_mul_atBot (hD.n_pos j)))
      have hup : ∀ j, D.known j ≠ .found → Tendsto (fun n => log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))) U atBot → False := fun j hj ht => by
        have h1 : Tendsto (fun n => exp (v n).2.2 * (D.y j - log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j)))) U atTop :=
          hbe.pos_mul_atTop (exp_pos _) (tendsto_atTop_add_const_left _ (D.y j) (tendsto_neg_atBot_atTop.comp ht))
        refine hrow j ?_
        cases hk : D.known j with
        | failed => exact L.add_far.1.comp h1
        | running => exact L.add_far.2.2.1.comp h1
        | found => exact absurd hk hj
      have hdown : ∀ j, D.known j ≠ .running → Tendsto (fun n => log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j))) U atTop → False := fun j hj ht => by
        have h1 : Tendsto (fun n => exp (v n).2.2 * (D.y j - log (lifeAt (exp (v n).1) (exp (v n).2.1) (D.w j)))) U atBot :=
          hbe.pos_mul_atBot (exp_pos _) (tendsto_atBot_add_const_left _ (D.y j) (tendsto_neg_atTop_atBot.comp ht))
        refine hrow j ?_
        cases hk : D.known j with
        | failed => exact L.add_far.2.1.comp h1
        | found => exact L.add_far.2.2.2.comp h1
        | running => exact absurd hk hj
      have h0b : x0 ≠ ⊥ := fun e => by
        obtain ⟨j, hj, hk⟩ := h.low
        refine hup j hk ?_
        rw [e] at hx0
        refine (EReal.tendsto_coe_nhds_bot_iff.1 hx0).congr fun n => ?_
        rw [hj, lifeAt, sub_zero, one_mul, zero_mul, add_zero, log_exp]
      have h1b : x1 ≠ ⊥ := fun e => by
        obtain ⟨j, hj, hk⟩ := h.high
        refine hup j hk ?_
        rw [e] at hx1
        refine (EReal.tendsto_coe_nhds_bot_iff.1 hx1).congr fun n => ?_
        rw [hj, lifeAt, sub_self, one_mul, zero_mul, zero_add, log_exp]
      have h1t : x1 ≠ ⊤ := fun e => by obtain ⟨j, hj, hk⟩ := h.above; exact hdown j hk (hinf1 e j hj)
      have h0t : x0 ≠ ⊤ := fun e => by obtain ⟨j, hj, hk⟩ := h.below; exact hdown j hk (hinf0 e j hj)
      lift x0 to ℝ using ⟨h0t, h0b⟩
      lift x1 to ℝ using ⟨h1t, h1b⟩
      -- so all three stay bounded, and the sequence does not leave
      have key : ∀ (f : ℕ → ℝ) (x : ℝ), Tendsto (fun n => (f n : EReal)) U (𝓝 (x : EReal)) → ∀ᶠ n : ℕ in (U : Filter ℕ), f n ∈ Icc (-(n : ℝ)) (n : ℝ) := fun f x hx => by
        have h1 := EReal.tendsto_coe.1 hx
        have h2 : ∀ᶠ n : ℕ in (U : Filter ℕ), |x| + 1 ≤ n := (tendsto_natCast_atTop_atTop.eventually_ge_atTop (|x| + 1)).filter_mono hUtop
        filter_upwards [h1.eventually_const_lt (sub_one_lt x), h1.eventually_lt_const (lt_add_one x), h2] with n n1 n2 n3
        exact ⟨by linarith [neg_abs_le x], by linarith [le_abs_self x]⟩
      obtain ⟨n, n1, n2, n3⟩ := ((key _ _ hx0).and ((key _ _ hx1).and (key _ _ hxb))).exists
      exact hout n ⟨n1, n2, n3⟩
  obtain ⟨m, hm⟩ := hbd
  have hAc : ∀ i, Continuous fun v : ℝ × ℝ × ℝ => log (lifeAt (exp v.1) (exp v.2.1) (D.w i)) := fun i => by
    have h1 : Continuous fun v : ℝ × ℝ × ℝ => lifeAt (exp v.1) (exp v.2.1) (D.w i) := by unfold lifeAt; fun_prop
    exact h1.log fun v => (lifeAt_pos (exp_pos _) (exp_pos _) (hD.w_mem i)).ne'
  have hgc : Continuous g := by
    have k1 : Continuous fun v : ℝ × ℝ × ℝ => D.R * log (exp v.2.2) := by simp only [log_exp]; fun_prop
    exact k1.add (continuous_finsetSum _ fun i _ => ((L.continuous_add (D.known i)).comp ((continuous_exp.comp continuous_snd.snd).mul (continuous_const.sub (hAc i)))).const_mul (D.n i))
  let Kset : Set (ℝ × ℝ × ℝ) := (Icc (-(m : ℝ)) m ×ˢ Icc (-(m : ℝ)) m ×ˢ Icc (-(m : ℝ)) m) ∩ {v | held → v.2.2 = 0}
  have hKc : IsCompact Kset := by
    refine (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)).inter_right ?_
    by_cases hh : held
    · simp only [hh, forall_true_left]; exact isClosed_eq (by fun_prop) continuous_const
    · simp only [hh, IsEmpty.forall_iff, ofPred_true]; exact isClosed_univ
  have hg0 : g (0, 0, 0) = V := by simp only [g, exp_zero, hV]
  have h0K : ((0 : ℝ), (0 : ℝ), (0 : ℝ)) ∈ Kset := ⟨hm _ (fun _ => rfl) hg0.ge, fun _ => rfl⟩
  obtain ⟨v, hv, hmax⟩ := hKc.exists_isMaxOn ⟨_, h0K⟩ hgc.continuousOn
  refine ⟨exp v.1, exp v.2.1, exp v.2.2, ⟨exp_pos _, exp_pos _, exp_pos _, fun hh => by rw [hv.2 hh, exp_zero]⟩, fun α0 α1 b hmem => ?_⟩
  have e : lifeLik L D α0 α1 b = g (log α0, log α1, log b) := by simp only [g, exp_log hmem.1, exp_log hmem.2.1, exp_log hmem.2.2.1]
  rw [e]
  have hheld : held → (log α0, log α1, log b).2.2 = 0 := fun hh => by simp only [hmem.2.2.2 hh, log_one]
  rcases le_total V (g (log α0, log α1, log b)) with h1 | h1
  · exact isMaxOn_iff.1 hmax _ ⟨hm _ hheld h1, hheld⟩
  · exact h1.trans (hg0.ge.trans (isMaxOn_iff.1 hmax _ h0K))

end Surpyval.StressBest

#print axioms Surpyval.StressBest.stress_best_from_ceilings
#print axioms Surpyval.StressBest.stress_best_from_data
