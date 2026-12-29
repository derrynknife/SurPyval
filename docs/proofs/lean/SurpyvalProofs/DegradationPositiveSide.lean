import SurpyvalProofs.DegradationPositive

/-!
# Destructive degradation with a Weibull or a LogLogistic response: the paths that are 0 at an open end

For a time `T` the paths `m |φ - T|` make the rows at the other times one sample of `y / |φ - T|`, with the scale `m` and
the shape `b`. The first sentence of Theorem 26 (d) of `degradation_joint.rst`: its best log-likelihood `M_T` is reached,
once.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationPositiveSide

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationBreaks Surpyval.DegradationBreaksBest
open Surpyval.DegradationPositive Surpyval.DegradationInequalities

variable {ι : Type*} [Fintype ι]

/-- An *open end* is the first or the last time, with every reading at it known only to be at most a value. -/
def OpenEnd (φ : ι → ℝ) (know : ι → Reading) (T : ℝ) : Prop :=
  (∃ i, φ i = T) ∧ ((∀ i, T ≤ φ i) ∨ ∀ i, φ i ≤ T) ∧ ∀ i, φ i = T → know i = .atMost

open Classical in
/-- The rows at other times than `T`. -/
noncomputable def others (φ : ι → ℝ) (T : ℝ) : Finset ι := Finset.univ.filter fun i => φ i ≠ T

/-- Their log-likelihood on the path `m |φ - T|`. -/
noncomputable def sideLik (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (T m b : ℝ) : ℝ :=
  ∑ i ∈ others φ T, rowLik F g (y i) (m * |φ i - T|) b (know i)

/-- `(m, b)` is the best of them. -/
def IsSideBest (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (T m b : ℝ) : Prop :=
  0 < m ∧ 0 < b ∧ ∀ m' b', 0 < m' → 0 < b' → sideLik F g φ y know T m' b' ≤ sideLik F g φ y know T m b

/-- The same in `(p, b)`, `p = - b log m`, in which `W = p + b log (y / |φ - T|)` is linear. -/
noncomputable def sideLine (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (T : ℝ) (v : ℝ × ℝ) : ℝ :=
  ∑ i ∈ others φ T, (part F g (know i) (v.1 + v.2 * log (y i / |φ i - T|)) + if know i = .exact then log v.2 - log (y i) else 0)

variable {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading} {T : ℝ}

lemma mem_others {i : ι} : i ∈ others φ T ↔ φ i ≠ T := by classical simp [others]

omit [Fintype ι] in
lemma far_pos {i : ι} (hi : φ i ≠ T) : 0 < |φ i - T| := abs_pos.2 (sub_ne_zero.2 hi)

lemma sideLik_eq (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) {m b : ℝ} (hm : 0 < m) (hb : 0 < b) :
    sideLik F g φ y know T m b = sideLine F g φ y know T (-(b * log m), b) := by
  refine Finset.sum_congr rfl fun i hi => ?_
  have hd := far_pos (mem_others.1 hi)
  rw [rowLik_eq h (hy i) hb]
  congr 2
  rw [log_div (hy i).ne' (mul_pos hm hd).ne', log_mul hm.ne' hd.ne', log_div (hy i).ne' hd.ne']
  ring

lemma sideBest_iff (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) {m b : ℝ} (hm : 0 < m) (hb : 0 < b) :
    IsSideBest F g φ y know T m b ↔ Highest (sideLine F g φ y know T) {v | 0 < v.2} (-(b * log m), b) := by
  constructor
  · rintro ⟨_, _, hh⟩
    refine ⟨hb, fun v hv => ?_⟩
    have hv : 0 < v.2 := hv
    have := hh (exp (-(v.1 / v.2))) v.2 (exp_pos _) hv
    rw [sideLik_eq h hy hm hb, sideLik_eq h hy (exp_pos _) hv, log_exp] at this
    have e : ((-(v.2 * -(v.1 / v.2)), v.2) : ℝ × ℝ) = v := by ext <;> simp; field_simp
    rwa [e] at this
  · rintro ⟨_, hh⟩
    refine ⟨hm, hb, fun m' b' hm' hb' => ?_⟩
    rw [sideLik_eq h hy hm hb, sideLik_eq h hy hm' hb']
    exact hh _ (show 0 < b' from hb')

/-- A function that lies below `A - D ‖v‖ + n log (β v)` has a highest place over `β v > 0`. -/
lemma highest_of_bound {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V] {β : V →L[ℝ] ℝ}
    {f : V → ℝ} {n D A : ℝ} (hn : 0 < n) (hD : 0 < D) (hb : ∀ v, 0 < β v → f v ≤ A - D * ‖v‖ + n * log (β v))
    (hc : ContinuousOn f {v | 0 < β v}) (hne : ∃ v, 0 < β v) : ∃ v, Highest f {v | 0 < β v} v := by
  have : ProperSpace V := FiniteDimensional.proper ℝ V
  obtain ⟨x₀, hx₀⟩ := hne
  let M := f x₀
  let N := ‖β‖ + 1
  have hN : 0 < N := by have := norm_nonneg β; positivity
  let R := 2 * (A + n * (log (2 * n * N / D) - 1) - M) / D
  let δ := exp ((M - A) / n)
  have hδ : 0 < δ := exp_pos _
  have hsub : ({v | δ ≤ β v} ∩ Metric.closedBall 0 R) ⊆ {v | 0 < β v} := fun v hv => hδ.trans_le hv.1
  refine exists_highest_of_bounded ((isCompact_closedBall _ _).inter_left (isClosed_le continuous_const β.continuous)) hsub
    (hc.mono hsub) (x₀ := x₀) hx₀ fun v hv hle => ?_
  have hv : 0 < β v := hv
  have hM : M ≤ A - D * ‖v‖ + n * log (β v) := hle.trans (hb v hv)
  have hnorm : β v ≤ N * ‖v‖ := by
    have := (le_abs_self _).trans (β.le_opNorm v)
    simp only [N]; nlinarith [norm_nonneg v]
  constructor
  · show exp ((M - A) / n) ≤ β v
    rw [← le_log_iff_exp_le hv, div_le_iff₀ hn]
    nlinarith [mul_nonneg hD.le (norm_nonneg v)]
  · rw [mem_closedBall_zero_iff, le_div_iff₀ hD]
    have h1 := log_le_sub_one_of_pos (show 0 < β v * (D / (2 * n * N)) by positivity)
    rw [log_mul hv.ne' (by positivity), show D / (2 * n * N) = (2 * n * N / D)⁻¹ by rw [inv_div], log_inv] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hn.le
    have h3 : n * (β v * (2 * n * N / D)⁻¹ - 1) = β v / N * D / 2 - n := by field_simp
    rw [h3] at h2
    have h4 : β v / N ≤ ‖v‖ := by rw [div_le_iff₀ hN]; linarith
    nlinarith [mul_le_mul_of_nonneg_left h4 hD.le]

/-- No one value of `m` explains all rows at the other times, if no closed path explains every row. -/
lemma side_seen (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T) (he : ∃ i, know i = .exact) (hna : ¬Explained φ y know) :
    ∀ v : ℝ × ℝ, 0 ≤ v.2 → (∀ i ∈ others φ T, wrong (know i) (v.1 + v.2 * log (y i / |φ i - T|)) = 0) → v = 0 := by
  intro v hv hw
  obtain ⟨i₀, hi₀⟩ := he
  have hiT : φ i₀ ≠ T := fun h => by have := hT.2.2 i₀ h; rw [hi₀] at this; simp at this
  have h0 := (wrong_zero (hw i₀ (mem_others.2 hiT))).1 hi₀
  rcases hv.eq_or_lt with hb | hb
  · rw [← hb, zero_mul, add_zero] at h0
    exact Prod.ext h0 hb.symm
  · exfalso
    refine hna ?_
    let m := exp (-(v.1 / v.2))
    have hm : 0 < m := exp_pos _
    -- `W ≤ 0`, `= 0` or `≥ 0` says the same of the reading and `m |φ - T|`
    have form : ∀ i ∈ others φ T, v.1 + v.2 * log (y i / |φ i - T|) = v.2 * (log (y i) - log (m * |φ i - T|)) := by
      intro i hi
      have hd := far_pos (mem_others.1 hi)
      rw [log_div (hy i).ne' hd.ne', log_mul hm.ne' hd.ne', log_exp]; field_simp; ring
    have expl : ∀ i, Explains (y i) (m * |φ i - T|) (know i) := by
      intro i
      by_cases hi : φ i = T
      · rw [hT.2.2 i hi]
        show m * |φ i - T| ≤ y i
        rw [hi, sub_self, abs_zero, mul_zero]; exact (hy i).le
      · have hi' := mem_others.2 hi
        have hd := far_pos hi
        have hw' := wrong_zero (hw i hi')
        rw [form i hi'] at hw'
        have hmd := mul_pos hm hd
        cases hk : know i with
        | exact =>
          have := (mul_eq_zero.1 (hw'.1 hk)).resolve_left hb.ne'
          exact (log_injOn_pos (mem_Ioi.2 (hy i)) (mem_Ioi.2 hmd) (by linarith)).symm
        | atLeast =>
          have := nonpos_of_mul_nonpos_right (hw'.2.1 hk) hb
          exact (log_le_log_iff (hy i) hmd).1 (by linarith)
        | atMost =>
          have := nonneg_of_mul_nonneg_right (hw'.2.2 hk) hb
          exact (log_le_log_iff hmd (hy i)).1 (by linarith)
    rcases hT.2.1 with hside | hside
    · refine ⟨-(m * T), m, ⟨fun i => ?_, i₀, ?_⟩, fun i => ?_⟩
      · have := mul_nonneg hm.le (sub_nonneg.2 (hside i)); linarith
      · have := mul_pos hm (sub_pos.2 (lt_of_le_of_ne (hside i₀) (Ne.symm hiT))); linarith
      · have := expl i
        rw [abs_of_nonneg (sub_nonneg.2 (hside i))] at this
        convert this using 1; ring
    · refine ⟨m * T, -m, ⟨fun i => ?_, i₀, ?_⟩, fun i => ?_⟩
      · have := mul_nonneg hm.le (sub_nonneg.2 (hside i)); linarith
      · have := mul_pos hm (sub_pos.2 (lt_of_le_of_ne (hside i₀) hiT)); linarith
      · have := expl i
        rw [abs_of_nonpos (sub_nonpos.2 (hside i))] at this
        convert this using 1; ring

/-- `(p, b)` gives `p + b Y`, as a linear function. -/
noncomputable def oneRow (Y : ℝ) : ℝ × ℝ →L[ℝ] ℝ := ContinuousLinearMap.fst ℝ ℝ ℝ + Y • ContinuousLinearMap.snd ℝ ℝ ℝ

lemma oneRow_apply (Y : ℝ) (v : ℝ × ℝ) : oneRow Y v = v.1 + v.2 * Y := by simp [oneRow, mul_comm]

lemma sideLine_highest (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T) (he : ∃ i, know i = .exact)
    (hna : ¬Explained φ y know) : ∃ v, Highest (sideLine F g φ y know T) {v | 0 < v.2} v := by
  obtain ⟨C, B, hC, hB, hpart⟩ := part_le h
  have hseen := side_seen hy hT he hna
  have hwc : ∀ i, Continuous fun v : ℝ × ℝ => wrong (know i) (v.1 + v.2 * log (y i / |φ i - T|)) := fun i => by
    cases know i <;> simp only [wrong] <;> fun_prop
  obtain ⟨m, hm, hbig⟩ := least_multiple_of_norm
    (h := fun v : ℝ × ℝ => (∑ i ∈ others φ T, wrong (know i) (v.1 + v.2 * log (y i / |φ i - T|))) + max (-v.2) 0)
    ((continuous_finsetSum _ fun i _ => hwc i).add (by fun_prop)) (fun r v hr => by
      rw [mul_add, Finset.mul_sum]
      congr 1
      · refine Finset.sum_congr rfl fun i _ => ?_
        have e : (r • v).1 + (r • v).2 * log (y i / |φ i - T|) = r * (v.1 + v.2 * log (y i / |φ i - T|)) := by
          simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
        rw [e]
        cases know i <;> simp only [wrong]
        · rw [abs_mul, abs_of_nonneg hr]
        · rw [mul_max_of_nonneg _ _ hr, mul_zero]
        · rw [mul_max_of_nonneg _ _ hr, mul_zero, mul_neg]
      · simp only [Prod.smul_snd, smul_eq_mul]
        rw [mul_max_of_nonneg _ _ hr, mul_zero, mul_neg]) (fun v hv => by
      have n1 : 0 ≤ ∑ i ∈ others φ T, wrong (know i) (v.1 + v.2 * log (y i / |φ i - T|)) :=
        Finset.sum_nonneg fun i _ => wrong_nonneg _ _
      refine lt_of_le_of_ne (add_nonneg n1 (le_max_right _ _)) fun h0 => hv (hseen v ?_ fun i hi => ?_)
      · have : max (-v.2) 0 = 0 := by linarith [le_max_right (-v.2) (0 : ℝ)]
        linarith [max_eq_right_iff.1 this]
      · have h1 : ∑ i ∈ others φ T, wrong (know i) (v.1 + v.2 * log (y i / |φ i - T|)) = 0 := by
          linarith [le_max_right (-v.2) (0 : ℝ)]
        exact (Finset.sum_eq_zero_iff_of_nonneg fun i _ => wrong_nonneg _ _).1 h1 i hi)
  let n : ℝ := (((others φ T).filter fun i => know i = .exact).card : ℝ)
  have hn : 0 < n := by
    obtain ⟨i, hi⟩ := he
    have hiT : φ i ≠ T := fun h => by have := hT.2.2 i h; rw [hi] at this; simp at this
    have : ((others φ T).filter fun i => know i = .exact).Nonempty := ⟨i, by simp [hi, mem_others, hiT]⟩
    exact Nat.cast_pos.2 this.card_pos
  have key := highest_of_bound (β := ContinuousLinearMap.snd ℝ ℝ ℝ) (f := sideLine F g φ y know T) hn (mul_pos hB hm)
    (A := (∑ i ∈ others φ T, (C + if know i = .exact then -log (y i) else 0))) (fun v hv => ?_) ?_ ⟨(0, 1), by simp⟩
  · exact key
  · have hv : 0 < v.2 := hv
    show _ ≤ _ + n * log v.2
    have h1 : sideLine F g φ y know T v ≤ ∑ i ∈ others φ T, ((C + if know i = .exact then -log (y i) else 0)
        - B * wrong (know i) (v.1 + v.2 * log (y i / |φ i - T|)) + if know i = .exact then log v.2 else 0) := by
      refine Finset.sum_le_sum fun i _ => ?_
      have := hpart (know i) (v.1 + v.2 * log (y i / |φ i - T|))
      split_ifs <;> linarith
    refine h1.trans ?_
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_filter, Finset.sum_const,
      nsmul_eq_mul]
    have h2 := hbig v
    rw [max_eq_right (by linarith), add_zero] at h2
    have := mul_le_mul_of_nonneg_left h2 hB.le
    simp only [n]
    linarith
  · unfold sideLine
    refine continuousOn_finsetSum _ fun i _ => ?_
    have c1 : ContinuousOn (fun v : ℝ × ℝ => part F g (know i) (v.1 + v.2 * log (y i / |φ i - T|))) {v | 0 < v.2} :=
      ((part_continuous h _).comp (by fun_prop)).continuousOn
    have c2 : ContinuousOn (fun v : ℝ × ℝ => if know i = .exact then log v.2 - log (y i) else 0) {v | 0 < v.2} := by
      split_ifs
      · exact (ContinuousOn.log (by fun_prop) fun v hv => (show (0 : ℝ) < v.2 from hv).ne').sub continuousOn_const
      · exact continuousOn_const
    exact c1.add c2

lemma sideLine_strictConcave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (he : ∃ i ∈ others φ T, know i = .exact) :
    StrictConcaveOn ℝ {v : ℝ × ℝ | 0 < v.2} (sideLine F g φ y know T) := by
  have hC : Convex ℝ {v : ℝ × ℝ | 0 < v.2} := (convex_Ioi (0 : ℝ)).is_linear_preimage (f := fun v : ℝ × ℝ => v.2)
    ⟨fun _ _ => rfl, fun _ _ => rfl⟩
  refine ⟨hC, fun x hx w hw hne α β hα hβ hαβ => ?_⟩
  have hx : 0 < x.2 := hx
  have hw : 0 < w.2 := hw
  unfold sideLine
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  have e : ∀ Y : ℝ, (α • x + β • w).1 + (α • x + β • w).2 * Y = α * (x.1 + x.2 * Y) + β * (w.1 + w.2 * Y) := fun Y => by
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  have h1 : ∀ i, _ := fun i => (part_concave h hs (know i)).concaveOn.2 (mem_univ (x.1 + x.2 * log (y i / |φ i - T|)))
    (mem_univ (w.1 + w.2 * log (y i / |φ i - T|))) hα.le hβ.le hαβ
  have h2 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hw) hα.le hβ.le hαβ
  simp only [smul_eq_mul] at h1 h2
  have hβ' : β = 1 - α := by linarith
  refine Finset.sum_lt_sum (fun i _ => ?_) ?_
  · rw [e]
    have := h1 i
    simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    subst hβ'
    split_ifs <;> linarith
  · obtain ⟨i, hi, hk⟩ := he
    refine ⟨i, hi, ?_⟩
    rw [e, hk]
    simp only [ite_true, Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    have h1i := h1 i
    rw [hk] at h1i
    by_cases hb : x.2 = w.2
    · have hW : x.1 + x.2 * log (y i / |φ i - T|) ≠ w.1 + w.2 * log (y i / |φ i - T|) := fun hh =>
        hne (Prod.ext (by rw [hb] at hh; linarith) hb)
      have := (part_concave h hs .exact).2 (mem_univ _) (mem_univ _) hW hα hβ hαβ
      simp only [smul_eq_mul] at this
      subst hβ'
      linarith
    · have h3 := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hx) (mem_Ioi.2 hw) hb hα hβ hαβ
      simp only [smul_eq_mul] at h3
      subst hβ'
      linarith

/-- **Theorem 26 (d), first sentence** of degradation_joint.rst. If no closed path explains every row, `M_T` is reached at each
open end `T`, once. -/
theorem positive_side_best (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hy : ∀ i, 0 < y i) (hT : OpenEnd φ know T)
    (he : ∃ i, know i = .exact) (hna : ¬Explained φ y know) :
    ∃ m b, IsSideBest F g φ y know T m b ∧ ∀ m' b', IsSideBest F g φ y know T m' b' → m' = m ∧ b' = b := by
  obtain ⟨v, hv⟩ := sideLine_highest h hy hT he hna
  have hb : 0 < v.2 := hv.1
  have e : ((-(v.2 * log (exp (-(v.1 / v.2)))), v.2) : ℝ × ℝ) = v := by rw [log_exp]; ext <;> simp; field_simp
  have h1 : IsSideBest F g φ y know T (exp (-(v.1 / v.2))) v.2 := (sideBest_iff h hy (exp_pos _) hb).2 (by rwa [e])
  refine ⟨_, _, h1, fun m' b' h2 => ?_⟩
  obtain ⟨i, hi⟩ := he
  have hiT : φ i ≠ T := fun h => by have := hT.2.2 i h; rw [hi] at this; simp at this
  have h3 := (sideBest_iff h hy h2.1 h2.2.1).1 h2
  have h4 := highest_unique (sideLine_strictConcave h hs ⟨i, mem_others.2 hiT, hi⟩) h3 hv
  have hb' : b' = v.2 := congrArg Prod.snd h4
  have hp : -(b' * log m') = v.1 := congrArg Prod.fst h4
  refine ⟨?_, hb'⟩
  rw [← exp_log h2.1]
  congr 1
  rw [hb'] at hp
  rw [← hp]; field_simp

end Surpyval.DegradationPositiveSide

#print axioms Surpyval.DegradationPositiveSide.positive_side_best
