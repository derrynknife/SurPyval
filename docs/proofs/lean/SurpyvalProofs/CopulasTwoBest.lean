import SurpyvalProofs.CopulasCovariates
import SurpyvalProofs.CopulasPeaks

/-!
# Data with two best answers: the swap, the Gaussian, the Frank of two series and the AMH

`docs/proofs/copulas.rst`, Theorem 4 (c).
-/

open Real Set Filter Topology

namespace Surpyval.CopulasTwoBest

/-- Two answers are equally good and the best, with a lower value between them: so there are two peaks. -/
def TwoBest (Θ : Set ℝ) (f : ℝ → ℝ) : Prop :=
  ∃ s ∈ Θ, ∃ t ∈ Θ, (∀ x ∈ Θ, f x ≤ f s) ∧ f t = f s ∧ ∃ m ∈ Θ, s < m ∧ m < t ∧ f m < f s

/-- A peak that is not the best: every point next to it is lower, another further off is higher. -/
def LowerPeak (Θ : Set ℝ) (f : ℝ → ℝ) : Prop :=
  ∃ s ∈ Θ, (∃ e > 0, ∀ x ∈ Θ, x ≠ s → |x - s| ≤ e → f x < f s) ∧ ∃ t ∈ Θ, f s < f t

/-- **Swap**, in the proof of Theorem 4 (c) of copulas.rst: a row moves over `S`, with a log-likelihood `g s`
that is 0 at the closed end `t0` and below 0 next to it and far out, evenly in `s`. If it is below 0
everywhere at `p` and above 0 somewhere at `q`, then for some row between, `t0` and another point
are equally good and the best. -/
theorem swap {g : ℝ → ℝ → ℝ} {a b t0 e T : ℝ} (he : 0 < e)
    (cont : ContinuousOn (fun p : ℝ × ℝ => g p.1 p.2) (Icc a b ×ˢ Icc (t0 + e) T))
    (zero : ∀ s ∈ Icc a b, g s t0 = 0) (near : ∀ s ∈ Icc a b, ∀ t ∈ Ioc t0 (t0 + e), g s t < 0)
    (far : ∀ s ∈ Icc a b, ∀ t ≥ T, g s t < 0) {p q : ℝ} (hp : p ∈ Icc a b) (hq : q ∈ Icc a b)
    (start : ∀ t > t0, g p t < 0) (finish : ∃ t > t0, 0 < g q t) :
    (∃ s ∈ Icc a b, s ≠ p ∧ TwoBest (Ici t0) (g s)) ∧ LowerPeak (Ici t0) (g q) := by
  set K := Icc (t0 + e) T
  have cK : IsCompact K := isCompact_Icc
  -- a value of 0 or more is in the middle
  have mid : ∀ s ∈ Icc a b, ∀ t > t0, 0 ≤ g s t → t ∈ K := fun s hs t ht h => by
    constructor
    · by_contra k; push Not at k; exact absurd (near s hs t ⟨ht, k.le⟩) (not_lt.mpr h)
    · by_contra k; push Not at k; exact absurd (far s hs t k.le) (not_lt.mpr h)
  constructor
  · obtain ⟨t₁, ht₁, h₁⟩ := finish
    have K0 : K.Nonempty := ⟨t₁, mid q hq t₁ ht₁ h₁.le⟩
    let A : Set ℝ := {s | s ∈ Icc a b ∧ ∃ t ∈ K, 0 ≤ g s t}
    let B : Set ℝ := {s | s ∈ Icc a b ∧ ∀ t ∈ K, g s t ≤ 0}
    have cA : IsClosed A := by
      have c : IsCompact ((Icc a b ×ˢ K) ∩ (fun p : ℝ × ℝ => g p.1 p.2) ⁻¹' Ici 0) :=
        (isCompact_Icc.prod cK).of_isClosed_subset (cont.preimage_isClosed_of_isClosed
          (isClosed_Icc.prod isClosed_Icc) isClosed_Ici) inter_subset_left
      have : A = Prod.fst '' ((Icc a b ×ˢ K) ∩ (fun p : ℝ × ℝ => g p.1 p.2) ⁻¹' Ici 0) := by
        ext s
        constructor
        · rintro ⟨h, t, ht, k⟩; exact ⟨(s, t), ⟨⟨h, ht⟩, k⟩, rfl⟩
        · rintro ⟨⟨s', t⟩, ⟨⟨h, ht⟩, k⟩, rfl⟩; exact ⟨h, t, ht, k⟩
      rw [this]; exact (c.image continuous_fst).isClosed
    have cB : IsClosed B := by
      have : B = ⋂ t ∈ K, (Icc a b ∩ (fun s => g s t) ⁻¹' Iic 0) := by
        ext s
        simp only [B, mem_ofPred_eq, mem_iInter, mem_inter_iff, mem_preimage, mem_Iic]
        obtain ⟨t, ht⟩ := K0
        exact ⟨fun h t ht => ⟨h.1, h.2 t ht⟩, fun h => ⟨(h t ht).1, fun t ht => (h t ht).2⟩⟩
      rw [this]
      refine isClosed_biInter fun t ht => ContinuousOn.preimage_isClosed_of_isClosed ?_ isClosed_Icc isClosed_Iic
      exact cont.comp (f := fun s => (s, t)) (by fun_prop) fun s hs => ⟨hs, ht⟩
    have cover : Icc a b ⊆ A ∪ B := fun s hs => by
      by_cases h : ∃ t ∈ K, 0 ≤ g s t
      · exact Or.inl ⟨hs, h⟩
      · push Not at h; exact Or.inr ⟨hs, fun t ht => (h t ht).le⟩
    obtain ⟨s, hs, ⟨-, t, ht, k⟩, -, all⟩ := isPreconnected_closed_iff.mp isPreconnected_Icc A B cA cB cover
      ⟨q, hq, hq, t₁, mid q hq t₁ ht₁ h₁.le, h₁.le⟩ ⟨p, hp, hp, fun t ht => (start t (by linarith [ht.1])).le⟩
    have gt : g s t = 0 := le_antisymm (all t ht) k
    have t0t : t0 < t := by linarith [ht.1]
    refine ⟨s, hs, ?_, t0, mem_Ici.mpr le_rfl, t, t0t.le, fun x hx => ?_, by rw [gt, zero s hs], ?_⟩
    · rintro rfl; exact absurd (start t t0t) (by rw [gt]; exact lt_irrefl _)
    · rw [zero s hs]
      rcases (mem_Ici.mp hx).eq_or_lt with rfl | h
      · exact (zero s hs).le
      · by_contra c
        push Not at c
        exact absurd (all x (mid s hs x h c.le)) (not_le.mpr c)
    · have n := near s hs (t0 + e / 2) ⟨by linarith, by linarith⟩
      refine ⟨t0 + e / 2, mem_Ici.mpr (by linarith), by linarith, by linarith [ht.1], by rwa [zero s hs]⟩
  · obtain ⟨t, ht, h⟩ := finish
    refine ⟨t0, mem_Ici.mpr le_rfl, ⟨e, he, fun x hx hne h => ?_⟩, t, ht.le, by rwa [zero q hq]⟩
    have x0 : t0 < x := lt_of_le_of_ne hx (Ne.symm hne)
    rw [zero q hq]
    exact near q hq x ⟨x0, by linarith [le_abs_self (x - t0)]⟩

/-- `ℓ` below 0 next to the closed end, evenly, from a slope there that is below 0 all along. -/
lemma near_of_slope {g D : ℝ → ℝ → ℝ} {a b t0 : ℝ} (zero : ∀ s ∈ Icc a b, g s t0 = 0)
    (hD : ∀ s ∈ Icc a b, ∀ t ∈ Icc t0 (t0 + 1), HasDerivAt (g s) (D s t) t)
    (cont : ContinuousOn (fun p : ℝ × ℝ => D p.1 p.2) (Icc a b ×ˢ Icc t0 (t0 + 1)))
    (neg : ∀ s ∈ Icc a b, D s t0 < 0) :
    ∃ e > 0, ∀ s ∈ Icc a b, ∀ t ∈ Ioc t0 (t0 + e), g s t < 0 := by
  rcases (Icc a b).eq_empty_or_nonempty with em | ne
  · exact ⟨1, one_pos, fun s hs => by rw [em] at hs; exact absurd hs (notMem_empty _)⟩
  have t00 : t0 ∈ Icc t0 (t0 + 1) := ⟨le_rfl, by linarith⟩
  obtain ⟨s₀, hs₀, top⟩ := isCompact_Icc.exists_isMaxOn ne
    (cont.comp (f := fun s => (s, t0)) (by fun_prop) fun s hs => ⟨hs, t00⟩)
  have m0 : 0 < -D s₀ t0 := by linarith [neg s₀ hs₀]
  have uc := (isCompact_Icc.prod isCompact_Icc).uniformContinuousOn_of_continuous cont
  obtain ⟨d, d0, hd⟩ := Metric.uniformContinuousOn_iff.mp uc _ m0
  refine ⟨min (d / 2) 1, by positivity, fun s hs t ht => ?_⟩
  have t1 : t ≤ t0 + 1 := ht.2.trans (by linarith [min_le_right (d / 2) 1])
  have td : t ≤ t0 + d / 2 := ht.2.trans (by linarith [min_le_left (d / 2) 1])
  obtain ⟨x, hx, eq⟩ := exists_hasDerivAt_eq_slope (g s) (D s) ht.1
    (fun x hx => (hD s hs x ⟨hx.1, hx.2.trans t1⟩).continuousAt.continuousWithinAt)
    fun x hx => hD s hs x ⟨hx.1.le, hx.2.le.trans t1⟩
  have near := hd (s, x) ⟨hs, hx.1.le, hx.2.le.trans t1⟩ (s, t0) ⟨hs, t00⟩ (by
    rw [Prod.dist_eq, dist_self, max_eq_right dist_nonneg, Real.dist_eq, abs_of_pos (by linarith [hx.1])]
    linarith [hx.2])
  have := top hs
  change D s t0 ≤ D s₀ t0 at this
  rw [Real.dist_eq] at near
  change |D s x - D s t0| < _ at near
  have n : D s x < 0 := by linarith [le_abs_self (D s x - D s t0)]
  rw [eq, zero s hs, sub_zero] at n
  by_contra c
  push Not at c
  exact absurd n (not_lt.mpr (div_nonneg c (by linarith [ht.1])))

/-- `log (1 + t) - m t + C` is below 0 from some point on. -/
lemma far_fall {m : ℝ} (hm : 0 < m) (C : ℝ) : ∃ T ≥ 0, ∀ t ≥ T, log (1 + t) - m * t + C < 0 := by
  have := CopulasCovariates.log_against (a := 1) zero_le_one hm one_pos
  obtain ⟨T, h⟩ := (this.eventually_lt_atBot (-C)).exists_forall_of_atTop
  refine ⟨max T 0, le_max_right _ _, fun t ht => ?_⟩
  have := h t ((le_max_left _ _).trans ht)
  simp only [one_mul] at this
  linarith

/-! ## The Gaussian and the Frank of two series: the same on both sides of 0 -/

lemma both_sides {Θ : Set ℝ} {f : ℝ → ℝ} (z : (0 : ℝ) ∈ Θ) (even : ∀ t ∈ Θ, -t ∈ Θ ∧ f (-t) = f t)
    (best : ∃ t ∈ Θ, ∀ s ∈ Θ, f s ≤ f t) (above : ∃ t ∈ Θ, f 0 < f t) : TwoBest Θ f := by
  obtain ⟨t, ht, h⟩ := best
  obtain ⟨s, hs, k⟩ := above
  have ft : f 0 < f t := k.trans_le (h s hs)
  have t0 : t ≠ 0 := by rintro rfl; exact lt_irrefl _ ft
  have a : |t| ∈ Θ ∧ f |t| = f t := by
    rcases abs_choice t with e | e <;> rw [e]
    · exact ⟨ht, rfl⟩
    · exact even t ht
  obtain ⟨a', e'⟩ := even _ a.1
  have p := abs_pos.mpr t0
  refine ⟨-|t|, a', |t|, a.1, fun x hx => ?_, e'.symm, 0, z, by linarith, p, ?_⟩
  · rw [e', a.2]; exact h x hx
  · rw [e', a.2]; exact ft

/-- **Theorem 4 (c)** of copulas.rst, the Gaussian: one row `(1/2, v)` with the score `0 < |b| < 1`. -/
theorem four_c_gauss {b : ℝ} (b0 : b ≠ 0) (b1 : |b| < 1) :
    TwoBest (Ioo (-1) 1) fun r => log (CopulasPeaks.gauss r 0 b) := by
  have hb2 : 0 < b ^ 2 := by positivity
  have hb1 : b ^ 2 < 1 := by rw [← sq_abs]; nlinarith [abs_nonneg b]
  refine both_sides (by norm_num) (fun t ht => ⟨⟨by linarith [ht.2], by linarith [ht.1]⟩, ?_⟩) ?_ ?_
  · simp only [CopulasPeaks.gauss]; norm_num
  · have := (CopulasGauss.gauss_best_iff_seen (I := [(0, b, 1)]) (by simp) (by simp)).mpr
      ⟨⟨_, List.mem_singleton_self _, fun h => b0 h.symm⟩, _, List.mem_singleton_self _, fun h => b0 (by
        simp only at h; linarith)⟩
    obtain ⟨r, hr, h⟩ := this
    refine ⟨r, hr, fun s hs => ?_⟩
    have := h s hs
    simpa [CopulasGauss.logLik, CopulasGauss.like] using this
  · refine ⟨√(1 - b ^ 2), ?_, ?_⟩
    · have := sqrt_nonneg (1 - b ^ 2)
      refine ⟨by linarith, ?_⟩
      rw [sqrt_lt' one_pos]; linarith
    · have hr : √(1 - b ^ 2) ∈ Ioo (-1 : ℝ) 1 := by
        have := sqrt_nonneg (1 - b ^ 2)
        refine ⟨by linarith, ?_⟩
        rw [sqrt_lt' one_pos]; linarith
      have s2 : √(1 - b ^ 2) ^ 2 = 1 - b ^ 2 := sq_sqrt (by linarith)
      have e0 : log (CopulasPeaks.gauss 0 0 b) = 0 := by simp [CopulasPeaks.gauss]
      have e1 : log (CopulasPeaks.gauss (√(1 - b ^ 2)) 0 b) = -(1 / 2) * log (b ^ 2) - (1 - b ^ 2) / 2 := by
        unfold CopulasPeaks.gauss
        rw [s2, show 1 - (1 - b ^ 2) = b ^ 2 by ring, log_mul (rpow_pos_of_pos hb2 _).ne' (exp_pos _).ne',
          log_rpow hb2, log_exp]
        field_simp; ring
      rw [e0, e1]
      have := log_lt_sub_one_of_pos hb2 hb1.ne
      linarith

/-- **Theorem 4 (c)** of copulas.rst, the Frank of two series: one row `(1/2, 0.49)`. -/
theorem four_c_frank_two :
    TwoBest univ fun t => log (CopulasFrankTwo.like t (.seen (1 / 2)) (.seen 0.49)) := by
  have hu : CopulasAMH.Side.Legal (.seen (1 / 2)) := by constructor <;> norm_num
  have hv : CopulasAMH.Side.Legal (.seen 0.49) := by constructor <;> norm_num
  have ev : ∀ t ≥ 0, CopulasFrankTwo.like (-t) (.seen (1 / 2)) (.seen 0.49)
      = CopulasFrankTwo.like t (.seen (1 / 2)) (.seen 0.49) := by
    intro t ht
    rcases (show 0 ≤ t from ht).eq_or_lt with rfl | h
    · rw [neg_zero]
    · rw [CopulasFrankTwo.like_off (by linarith), CopulasFrankTwo.like_off h.ne']
      show CopulasFrankTwo.den (-t) (1 / 2) 0.49 = CopulasFrankTwo.den t (1 / 2) 0.49
      have a := CopulasFrankTwo.den_turn (t := t) (u := 0.49) (v := 1 / 2) h (by constructor <;> norm_num)
        (by constructor <;> norm_num)
      have sw : ∀ t u v, CopulasFrankTwo.den t u v = CopulasFrankTwo.den t v u := fun t u v => by
        have : CopulasFrankTwo.low t u v = CopulasFrankTwo.low t v u := by unfold CopulasFrankTwo.low; ring
        unfold CopulasFrankTwo.den; rw [this]; ring
      rw [sw, a, sw]; norm_num
  refine both_sides (mem_univ _) (fun t _ => ⟨mem_univ _, ?_⟩) ?_ ⟨2, mem_univ _, ?_⟩
  · rcases le_total 0 t with h | h
    · simp only [ev t h]
    · have := ev (-t) (by linarith)
      rw [neg_neg] at this; simp only [this]
  · obtain ⟨t, h⟩ := (CopulasFrankTwo.frank_two_best_iff_seen (I := [(1 / 2, 0.49, 1)]) (by
      intro q hq; rw [List.mem_singleton.mp hq]; norm_num) (by simp)).mpr
      ⟨⟨_, List.mem_singleton_self _, by norm_num⟩, _, List.mem_singleton_self _, by norm_num⟩
    refine ⟨t, mem_univ _, fun s _ => ?_⟩
    have := h s
    simpa [CopulasFrankTwo.pairLik] using this
  · have z : CopulasFrankTwo.like 0 (.seen (1 / 2)) (.seen 0.49) = 1 := by simp [CopulasFrankTwo.like, CopulasFrankTwo.width]
    simp only [z, log_one]
    refine log_pos ?_
    rw [CopulasFrankTwo.like_off two_ne_zero]
    show 1 < CopulasFrankTwo.den 2 (1 / 2) 0.49
    -- `x = e^(-1)`, `y = e^(0.02)`
    set x := exp (-1) with hx
    set y := exp 0.02 with hy
    have x1 : x < 0.36788 := by
      rw [hx, exp_neg, inv_lt_comm₀ (exp_pos _) (by norm_num)]
      have := exp_one_gt_d9; norm_num at this ⊢; linarith
    have x2 : 0.36787 < x := by
      rw [hx, exp_neg, lt_inv_comm₀ (by norm_num) (exp_pos _)]
      have := exp_one_lt_d9; norm_num at this ⊢; linarith
    have y1 : 1.02 ≤ y := by have := add_one_le_exp (0.02 : ℝ); rw [hy]; norm_num at this ⊢; linarith
    have y2 : y ≤ 1.0205 := by
      have := add_one_le_exp (-0.02 : ℝ)
      rw [exp_neg] at this
      have p := exp_pos (0.02 : ℝ)
      have := mul_le_mul_of_nonneg_left this p.le
      rw [mul_inv_cancel₀ p.ne'] at this
      rw [hy]; norm_num at this ⊢; linarith
    have a1 : exp (-(2 * (1 / 2))) = x := by rw [hx]; norm_num
    have a2 : exp (-(2 * 0.49)) = x * y := by rw [hx, hy, ← exp_add]; norm_num
    have a3 : exp (-2) = x ^ 2 := by rw [hx, ← exp_natCast_mul]; norm_num
    simp only [CopulasFrankTwo.den, CopulasFrankTwo.low]
    rw [a1, a2, a3]
    have L0 : 0 < x + x * y - x * (x * y) - x ^ 2 := by nlinarith
    rw [lt_div_iff₀ (by positivity), one_mul]
    have L1 : x + x * y - x * (x * y) - x ^ 2 ≤ x * 1.2773 := by
      have e : x + x * y - x * (x * y) - x ^ 2 = x * ((1 + y) * (1 - x)) := by ring
      have : (1 + y) * (1 - x) ≤ 2.0205 * 0.63213 :=
        mul_le_mul (by linarith) (by linarith) (by linarith) (by norm_num)
      rw [e]; exact mul_le_mul_of_nonneg_left (this.trans (by norm_num)) (exp_pos _).le
    have L2 : (x + x * y - x * (x * y) - x ^ 2) ^ 2 ≤ (x * 1.2773) ^ 2 := pow_le_pow_left₀ L0.le L1 2
    have : (x * 1.2773) ^ 2 < 2 * (1 - x ^ 2) * (x * (x * y)) := by
      have x0 : 0 < x ^ 2 := by positivity
      have : 1.2773 ^ 2 < 2 * (1 - x ^ 2) * y := by nlinarith
      nlinarith
    linarith

end Surpyval.CopulasTwoBest

#print axioms Surpyval.CopulasTwoBest.swap
#print axioms Surpyval.CopulasTwoBest.four_c_gauss
#print axioms Surpyval.CopulasTwoBest.four_c_frank_two
