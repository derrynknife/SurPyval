import SurpyvalProofs.DegradationBreaks

/-!
# Destructive degradation: when there is a best answer

Theorem 11 (b) and (c) of `degradation_joint.rst`.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationBreaksBest

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationBreaks

variable {ι : Type*} [Fintype ι] {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading}

omit [Fintype ι] in
lemma wrong_zero {k : Reading} {w : ℝ} (h : wrong k w = 0) :
    (k = .exact → w = 0) ∧ (k = .atLeast → w ≤ 0) ∧ (k = .atMost → 0 ≤ w) := by
  cases k with
  | exact => exact ⟨fun _ => abs_eq_zero.1 h, fun h => by simp at h, fun h => by simp at h⟩
  | atLeast => exact ⟨fun h => by simp at h, fun _ => max_eq_right_iff.1 h, fun h => by simp at h⟩
  | atMost => exact ⟨fun h => by simp at h, fun h => by simp at h, fun _ => by linarith [max_eq_right_iff.1 h]⟩

omit [Fintype ι] in
/-- A direction with `d_b ≥ 0` that takes no row to the wrong side and is not free moves no row; with an exact row it has
`d_b = 0`. -/
lemma not_free {d : ℝ × ℝ × ℝ} (hd : ¬Free φ y know d) (h0 : 0 ≤ d.2.2)
    (h : ∀ i, wrong (know i) (along φ y d i) = 0) :
    (∀ i, along φ y d i = 0) ∧ ((∃ i, know i = .exact) → d.2.2 = 0) := by
  have h1 := fun i => wrong_zero (h i)
  constructor
  · by_contra hcon
    push Not at hcon
    exact hd ⟨h0, fun i => (h1 i).1, fun i => (h1 i).2.1, fun i => (h1 i).2.2, Or.inl hcon⟩
  · intro he
    by_contra hcon
    exact hd ⟨h0, fun i => (h1 i).1, fun i => (h1 i).2.1, fun i => (h1 i).2.2,
      Or.inr ⟨lt_of_le_of_ne h0 (Ne.symm hcon), he⟩⟩

omit [Fintype ι] in
/-- Two different times see `(d_a, d_c)`. -/
lemma two_times {d : ℝ × ℝ × ℝ} (ht : ∃ i j, φ i ≠ φ j) (h0 : d.2.2 = 0) (h : ∀ i, along φ y d i = 0) : d = 0 := by
  obtain ⟨i, j, hij⟩ := ht
  have hi := h i
  have hj := h j
  simp only [along, h0, zero_mul, add_zero] at hi hj
  have h1 : d.2.1 * (φ i - φ j) = 0 := by linarith
  have hc : d.2.1 = 0 := (mul_eq_zero.1 h1).resolve_right (sub_ne_zero.2 hij)
  have ha : d.1 = 0 := by rw [hc] at hi; linarith
  exact Prod.ext ha (Prod.ext hc h0)

lemma part_continuous (h : LogConcaveLaw F g ψ) (k : Reading) : Continuous (part F g k) := by
  have hF : Continuous F := continuous_iff_continuousAt.2 fun z => (h.density z).continuousAt
  have hg : Continuous g := continuous_iff_continuousAt.2 fun z => (h.slope z).continuousAt
  cases k with
  | exact => exact hg.log fun z => (h.pos z).ne'
  | atLeast => exact (continuous_const.sub hF).log fun z => (sub_pos.2 (h.F_lt_one z)).ne'
  | atMost => exact hF.log fun z => (h.F_pos z).ne'

omit [Fintype ι] in
lemma along_continuous (i : ι) : Continuous fun θ => along φ y θ i := by unfold along; fun_prop

/-! ## (b) -/

/-- The log-likelihood is strictly concave where one row is exact and units are broken at two times. -/
theorem breaks_strictConcave (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (he : ∃ i, know i = .exact)
    (ht : ∃ i j, φ i ≠ φ j) : StrictConcaveOn ℝ {θ : ℝ × ℝ × ℝ | 0 < θ.2.2} (lineLik F g φ y know) := by
  refine ⟨half_convex, fun x hx w hw hne α β hα hβ hαβ => ?_⟩
  unfold lineLik
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  have h1 := fun i => (part_concave h hs (know i)).concaveOn.2 (mem_univ (along φ y x i)) (mem_univ (along φ y w i))
    hα.le hβ.le hαβ
  have h2 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hw) hα.le hβ.le hαβ
  simp only [smul_eq_mul] at h1 h2
  refine Finset.sum_lt_sum (fun i _ => ?_) ?_
  · rw [along_add, along_smul, along_smul]
    have := h1 i
    simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    split_ifs <;> linarith
  · by_cases hb : x.2.2 = w.2.2
    · -- the same `b`: then some `W` differs
      have : ∃ i, along φ y x i ≠ along φ y w i := by
        by_contra hcon
        push Not at hcon
        have h0 : x - w = 0 := two_times (y := y) ht (by simp [hb]) fun i => by
          have := hcon i
          simp only [along, Prod.fst_sub, Prod.snd_sub] at this ⊢
          linarith
        exact hne (sub_eq_zero.1 h0)
      obtain ⟨i, hi⟩ := this
      refine ⟨i, Finset.mem_univ i, ?_⟩
      rw [along_add, along_smul, along_smul]
      have := (part_concave h hs (know i)).2 (mem_univ (along φ y x i)) (mem_univ (along φ y w i)) hi hα hβ hαβ
      simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul] at this ⊢
      split_ifs <;> linarith
    · obtain ⟨i, hi⟩ := he
      refine ⟨i, Finset.mem_univ i, ?_⟩
      rw [along_add, along_smul, along_smul]
      have h3 := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hx) (mem_Ioi.2 hw) hb hα hβ hαβ
      have := h1 i
      simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul, hi, ite_true] at this h3 ⊢
      linarith

/-- With an exact row, two times and no free direction the places with `b > 0` that are as good as any one number are closed
and bounded. -/
lemma breaks_good (h : LogConcaveLaw F g ψ) (he : ∃ i, know i = .exact) (ht : ∃ i j, φ i ≠ φ j)
    (hf : ¬∃ d, Free φ y know d) (M : ℝ) : IsCompact {θ : ℝ × ℝ × ℝ | 0 < θ.2.2 ∧ M ≤ lineLik F g φ y know θ} := by
  obtain ⟨C, B, hC, hB, hpart⟩ := part_le h
  obtain ⟨m, hm, hseen⟩ := ways_seen (φ := φ) (y := y) (know := know) fun d h0 hd => by
    obtain ⟨a, b⟩ := not_free (fun hh => hf ⟨d, hh⟩) h0 hd
    exact two_times ht (b he) a
  let n : ℝ := ((Finset.univ.filter fun i => know i = .exact).card : ℝ)
  have hn : 0 < n := by
    obtain ⟨i, hi⟩ := he
    have : (Finset.univ.filter fun i => know i = .exact).Nonempty := ⟨i, by simp [hi]⟩
    exact Nat.cast_pos.2 this.card_pos
  -- a bound of the log-likelihood
  have bound : ∀ θ : ℝ × ℝ × ℝ, 0 < θ.2.2 →
      lineLik F g φ y know θ ≤ Fintype.card ι * C - B * m * ‖θ‖ + n * log θ.2.2 := by
    intro θ hθ
    have h1 : lineLik F g φ y know θ ≤ ∑ i, ((C - B * wrong (know i) (along φ y θ i))
        + if know i = .exact then log θ.2.2 else 0) :=
      Finset.sum_le_sum fun i _ => add_le_add_left (hpart _ _) _
    refine h1.trans ?_
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    have := mul_le_mul_of_nonneg_left (hseen θ hθ.le) hB.le
    simp only [n]
    linarith
  let A := Fintype.card ι * C
  let D := B * m
  have hD : 0 < D := mul_pos hB hm
  let R := 2 * (A + n * (log (2 * n / D) - 1) - M) / D
  let δ := exp ((M - A) / n)
  have hδ : 0 < δ := exp_pos _
  have hsub : ∀ θ ∈ {θ : ℝ × ℝ × ℝ | δ ≤ θ.2.2} ∩ Metric.closedBall 0 R, 0 < θ.2.2 := fun θ hθ => hδ.trans_le hθ.1
  have hcomp : IsCompact ({θ : ℝ × ℝ × ℝ | δ ≤ θ.2.2} ∩ Metric.closedBall 0 R) :=
    (isCompact_closedBall _ _).inter_left (isClosed_le continuous_const (by fun_prop))
  have hcont : ContinuousOn (lineLik F g φ y know) ({θ : ℝ × ℝ × ℝ | δ ≤ θ.2.2} ∩ Metric.closedBall 0 R) := by
    unfold lineLik
    refine continuousOn_finsetSum _ fun i _ => ?_
    refine ((part_continuous h _).comp (along_continuous i)).continuousOn.add ?_
    split_ifs
    · exact ContinuousOn.log (by fun_prop) fun θ hθ => (hsub θ hθ).ne'
    · exact continuousOn_const
  have hin : ∀ θ : ℝ × ℝ × ℝ, 0 < θ.2.2 → M ≤ lineLik F g φ y know θ →
      θ ∈ {θ : ℝ × ℝ × ℝ | δ ≤ θ.2.2} ∩ Metric.closedBall 0 R := by
    intro θ hθ hle
    have hb := hle.trans (bound θ hθ)
    have hnorm : θ.2.2 ≤ ‖θ‖ := (le_abs_self _).trans ((norm_snd_le θ.2).trans (norm_snd_le θ))
    have hM : M ≤ A - D * ‖θ‖ + n * log θ.2.2 := hb
    constructor
    · show exp ((M - A) / n) ≤ θ.2.2
      rw [← le_log_iff_exp_le hθ, div_le_iff₀ hn]
      nlinarith [mul_nonneg hD.le (norm_nonneg θ)]
    · rw [mem_closedBall_zero_iff, le_div_iff₀ hD]
      have h1 := log_le_sub_one_of_pos (show 0 < θ.2.2 * (D / (2 * n)) by positivity)
      rw [log_mul hθ.ne' (by positivity), show D / (2 * n) = (2 * n / D)⁻¹ by rw [inv_div], log_inv] at h1
      have h2 := mul_le_mul_of_nonneg_left h1 hn.le
      have h3 : n * (θ.2.2 * (2 * n / D)⁻¹ - 1) = θ.2.2 * D / 2 - n := by field_simp
      rw [h3] at h2
      nlinarith [mul_le_mul_of_nonneg_left hnorm hD.le]
  have e : {θ : ℝ × ℝ × ℝ | 0 < θ.2.2 ∧ M ≤ lineLik F g φ y know θ}
      = ({θ : ℝ × ℝ × ℝ | δ ≤ θ.2.2} ∩ Metric.closedBall 0 R) ∩ lineLik F g φ y know ⁻¹' Ici M := by
    ext θ
    exact ⟨fun hθ => ⟨hin θ hθ.1 hθ.2, hθ.2⟩, fun hθ => ⟨hsub θ hθ.1, hθ.2⟩⟩
  rw [e]
  exact hcomp.of_isClosed_subset (hcont.preimage_isClosed_of_isClosed hcomp.isClosed isClosed_Ici) inter_subset_left

/-- The log-likelihood is continuous where `b > 0`. -/
lemma lineLik_continuousOn (h : LogConcaveLaw F g ψ) : ContinuousOn (lineLik F g φ y know) {θ | 0 < θ.2.2} := by
  unfold lineLik
  refine continuousOn_finsetSum _ fun i _ => ?_
  refine ((part_continuous h _).comp (along_continuous i)).continuousOn.add ?_
  split_ifs
  · exact ContinuousOn.log (by fun_prop) fun θ hθ => (show 0 < θ.2.2 from hθ).ne'
  · exact continuousOn_const

/-- With an exact row, two times and no free direction there is a best answer. -/
lemma breaks_exists (h : LogConcaveLaw F g ψ) (he : ∃ i, know i = .exact) (ht : ∃ i j, φ i ≠ φ j)
    (hf : ¬∃ d, Free φ y know d) : ∃ θ, Highest (lineLik F g φ y know) {θ | 0 < θ.2.2} θ :=
  exists_highest_of_bounded (x₀ := (0, 0, 1)) (breaks_good h he ht hf (lineLik F g φ y know (0, 0, 1)))
    (fun _ hθ => hθ.1) ((lineLik_continuousOn h).mono fun _ hθ => hθ.1) (show (0 : ℝ) < 1 from one_pos) fun _ hθ hle => ⟨hθ, hle⟩

/-- **Theorem 11 (b)** of degradation_joint.rst. With an exact row, and units broken at two times or more, there is a best
answer if and only if no direction is free, -/
theorem breaks_best_iff (h : LogConcaveLaw F g ψ) (he : ∃ i, know i = .exact) (ht : ∃ i j, φ i ≠ φ j) :
    (∃ β₀ β₁ σ, IsBreakBest F g φ y know β₀ β₁ σ) ↔ ¬∃ d, Free φ y know d := by
  constructor
  · rintro hb ⟨d, hd⟩; exact breaks_none_if_free h hd hb
  · intro hf; exact (exists_best_iff h).2 (breaks_exists h he ht hf)

omit [Fintype ι] in
lemma same_params {β₀ β₁ σ β₀' β₁' σ' : ℝ} (hσ : 0 < σ) (hσ' : 0 < σ')
    (h : ((-β₀ / σ, -β₁ / σ, 1 / σ) : ℝ × ℝ × ℝ) = (-β₀' / σ', -β₁' / σ', 1 / σ')) : β₀ = β₀' ∧ β₁ = β₁' ∧ σ = σ' := by
  simp only [Prod.mk.injEq] at h
  obtain ⟨h1, h2, h3⟩ := h
  have h3 : σ = σ' := by simpa using h3
  subst h3
  have := hσ.ne'
  field_simp at h1 h2
  exact ⟨by linarith, by linarith, rfl⟩

/-- **Theorem 11 (b), only one** of degradation_joint.rst. and only one. -/
theorem breaks_best_unique (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (he : ∃ i, know i = .exact)
    (ht : ∃ i j, φ i ≠ φ j) {β₀ β₁ σ β₀' β₁' σ' : ℝ} (h1 : IsBreakBest F g φ y know β₀ β₁ σ)
    (h2 : IsBreakBest F g φ y know β₀' β₁' σ') : β₀ = β₀' ∧ β₁ = β₁' ∧ σ = σ' :=
  same_params h1.1 h2.1 (highest_unique (breaks_strictConcave h hs he ht) ((best_iff_highest h h1.1 _ _).1 h1)
    ((best_iff_highest h h2.1 _ _).1 h2))

omit [Fintype ι] in
/-- **Theorem 11 in plain words** of degradation_joint.rst. Exact readings that do not all lie on one path, at two times or
more, are enough, whatever the censored ones say. -/
theorem breaks_exact_off_path (ht : ∃ i j, know i = .exact ∧ know j = .exact ∧ φ i ≠ φ j)
    (hp : ¬∃ β₀ β₁, ∀ i, know i = .exact → y i = β₀ + β₁ * φ i) : ¬∃ d, Free φ y know d := by
  rintro ⟨d, h0, h1, -, -, h4⟩
  have hb : d.2.2 = 0 := by
    by_contra hne
    refine hp ⟨-d.1 / d.2.2, -d.2.1 / d.2.2, fun i hi => ?_⟩
    have := h1 i hi
    simp only [along] at this
    field_simp
    linarith
  obtain ⟨i, j, hi, hj, hij⟩ := ht
  have a := h1 i hi
  have b := h1 j hj
  simp only [along, hb, zero_mul, add_zero] at a b
  have hc : d.2.1 = 0 := (mul_eq_zero.1 (show d.2.1 * (φ i - φ j) = 0 by linarith)).resolve_right (sub_ne_zero.2 hij)
  have ha : d.1 = 0 := by rw [hc] at a; linarith
  rcases h4 with ⟨k, hk⟩ | ⟨hpos, _⟩
  · exact hk (by simp [along, hb, hc, ha])
  · linarith

/-! ## (c) -/

section Censored

variable (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hne : ∀ i, know i ≠ .exact)
  (hd : ∀ d : ℝ × ℝ × ℝ, (∀ i, along φ y d i = 0) → d = 0)

include hne in
lemma lineLik_censored (θ : ℝ × ℝ × ℝ) : lineLik F g φ y know θ = ∑ i, part F g (know i) (along φ y θ i) := by
  unfold lineLik
  exact Finset.sum_congr rfl fun i _ => by rw [ite_eq_right (hne i), add_zero]

include h hne in
lemma lineLik_continuous : Continuous (lineLik F g φ y know) := by
  have : lineLik F g φ y know = fun θ => ∑ i, part F g (know i) (along φ y θ i) := funext (lineLik_censored hne)
  rw [this]
  exact continuous_finsetSum _ fun i _ => (part_continuous h _).comp (along_continuous i)

include h hs hne hd in
/-- With no exact row, and no direction that moves no row, the log-likelihood is strictly concave everywhere. -/
lemma censored_strictConcave : StrictConcaveOn ℝ univ (lineLik F g φ y know) := by
  refine ⟨convex_univ, fun x _ w _ hxw α β hα hβ hαβ => ?_⟩
  simp only [lineLik_censored hne, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  have : ∃ i, along φ y x i ≠ along φ y w i := by
    by_contra hcon
    push Not at hcon
    have h0 : x - w = 0 := hd _ fun i => by
      have := hcon i
      simp only [along, Prod.fst_sub, Prod.snd_sub] at this ⊢
      linarith
    exact hxw (sub_eq_zero.1 h0)
  obtain ⟨j, hj⟩ := this
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩
  · rw [along_add, along_smul, along_smul]
    exact (part_concave h hs (know i)).concaveOn.2 (mem_univ _) (mem_univ _) hα.le hβ.le hαβ
  · rw [along_add, along_smul, along_smul]
    exact (part_concave h hs (know j)).2 (mem_univ _) (mem_univ _) hj hα hβ hαβ

include h hne hd in
/-- Without a free direction there is a highest place on every closed part of `b ≥ 0` that is not empty. -/
lemma censored_highest (hf : ¬∃ d, Free φ y know d) {S : Set (ℝ × ℝ × ℝ)} (hS : IsClosed S) (hS0 : ∀ θ ∈ S, 0 ≤ θ.2.2)
    (hSn : S.Nonempty) : ∃ θ, Highest (lineLik F g φ y know) S θ := by
  obtain ⟨C, B, hC, hB, hpart⟩ := part_le h
  obtain ⟨m, hm, hseen⟩ := ways_seen (φ := φ) (y := y) (know := know) fun d h0 hd' =>
    hd d (not_free (fun hh => hf ⟨d, hh⟩) h0 hd').1
  obtain ⟨x₀, hx₀⟩ := hSn
  let M := lineLik F g φ y know x₀
  let R := (Fintype.card ι * C - M) / (B * m)
  refine exists_highest_of_bounded (K := Metric.closedBall 0 R ∩ S) ((isCompact_closedBall _ _).inter_right hS)
    inter_subset_right (lineLik_continuous h hne).continuousOn hx₀ fun θ hθ hle => ⟨?_, hθ⟩
  rw [mem_closedBall_zero_iff, le_div_iff₀ (mul_pos hB hm)]
  have h1 : lineLik F g φ y know θ ≤ ∑ i, (C - B * wrong (know i) (along φ y θ i)) := by
    rw [lineLik_censored hne]; exact Finset.sum_le_sum fun i _ => hpart _ _
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h1
  have := mul_le_mul_of_nonneg_left (hseen θ (hS0 θ hθ)) hB.le
  have hle : M ≤ lineLik F g φ y know θ := hle
  linarith

include h hne hd in
/-- Without an exact row: the places with `b ≥ 0` that are as good as any one number are closed and bounded. -/
lemma censored_good (hf : ¬∃ d, Free φ y know d) (M : ℝ) :
    IsCompact {θ : ℝ × ℝ × ℝ | 0 ≤ θ.2.2 ∧ M ≤ lineLik F g φ y know θ} := by
  obtain ⟨C, B, hC, hB, hpart⟩ := part_le h
  obtain ⟨m, hm, hseen⟩ := ways_seen (φ := φ) (y := y) (know := know) fun d h0 hd' =>
    hd d (not_free (fun hh => hf ⟨d, hh⟩) h0 hd').1
  have hcl : IsClosed ({θ : ℝ × ℝ × ℝ | 0 ≤ θ.2.2} ∩ {θ | M ≤ lineLik F g φ y know θ}) :=
    (isClosed_le continuous_const (by fun_prop)).inter (isClosed_le continuous_const (lineLik_continuous h hne))
  refine (isCompact_closedBall (0 : ℝ × ℝ × ℝ) ((Fintype.card ι * C - M) / (B * m))).of_isClosed_subset hcl
    fun θ hθ => ?_
  rw [mem_closedBall_zero_iff, le_div_iff₀ (mul_pos hB hm)]
  have h1 : lineLik F g φ y know θ ≤ ∑ i, (C - B * wrong (know i) (along φ y θ i)) := by
    rw [lineLik_censored hne]; exact Finset.sum_le_sum fun i _ => hpart _ _
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h1
  have := mul_le_mul_of_nonneg_left (hseen θ hθ.1) hB.le
  have hle : M ≤ lineLik F g φ y know θ := hθ.2
  linarith

/-- The slope of what a row adds. -/
noncomputable def partSlope (F g ψ : ℝ → ℝ) : Reading → ℝ → ℝ
  | .exact, w => ψ w
  | .atLeast, w => -g w / (1 - F w)
  | .atMost, w => g w / F w

include h in
omit [Fintype ι] in
lemma part_hasDerivAt (k : Reading) (w : ℝ) : HasDerivAt (part F g k) (partSlope F g ψ k w) w := by
  cases k with
  | exact => exact ((h.slope w).log (h.pos w).ne').congr_deriv (mul_div_cancel_left₀ _ (h.pos w).ne')
  | atLeast => exact ((h.density w).const_sub 1).log (sub_pos.2 (h.F_lt_one w)).ne'
  | atMost => exact (h.density w).log (h.F_pos w).ne'

/-- The slope of the log-likelihood in `b`, without exact rows. -/
noncomputable def slopeInB (F g ψ : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (θ : ℝ × ℝ × ℝ) : ℝ :=
  ∑ i, partSlope F g ψ (know i) (along φ y θ i) * y i

include h hne in
/-- The slope along any direction. -/
lemma lineLik_slope (θ d : ℝ × ℝ × ℝ) (x : ℝ) : HasDerivAt (fun x : ℝ => lineLik F g φ y know (θ + x • d))
    (∑ i, partSlope F g ψ (know i) (along φ y (θ + x • d) i) * along φ y d i) x := by
  simp only [lineLik_censored hne]
  refine HasDerivAt.fun_sum fun i _ => ?_
  have h1 : HasDerivAt (fun x : ℝ => along φ y (θ + x • d) i) (along φ y d i) x := by
    have : (fun x : ℝ => along φ y (θ + x • d) i) = fun x => along φ y θ i + x * along φ y d i := by
      funext x; rw [along_add, along_smul]
    rw [this]
    simpa using ((hasDerivAt_id' x).mul_const (along φ y d i)).const_add (along φ y θ i)
  exact (part_hasDerivAt h (know i) (along φ y (θ + x • d) i)).comp x h1

include h hne in
/-- `slopeInB` is the slope in `b`. -/
theorem breaks_slope_in_b (a c b : ℝ) :
    HasDerivAt (fun b => lineLik F g φ y know (a, c, b)) (slopeInB F g ψ φ y know (a, c, b)) b := by
  have := lineLik_slope (φ := φ) (y := y) h hne (a, c, 0) (0, 0, 1) b
  have e : ∀ x : ℝ, ((a, c, 0) : ℝ × ℝ × ℝ) + x • ((0, 0, 1) : ℝ × ℝ × ℝ) = (a, c, x) := fun x => by ext <;> simp
  simp only [e] at this
  refine this.congr_deriv ?_
  unfold slopeInB
  exact Finset.sum_congr rfl fun i _ => by simp [along]

include h hs hne hd in
/-- **Theorem 11 (c)** of degradation_joint.rst. With no exact row, and no `d ≠ 0` with `d(i) = 0` for every row, there is a
best answer if and only if no direction is free and the slope in `b` at the best point with `b = 0` is above 0. -/
theorem breaks_censored_best_iff : (∃ β₀ β₁ σ, IsBreakBest F g φ y know β₀ β₁ σ) ↔
    (¬∃ d, Free φ y know d) ∧ ∃ a c, (∀ a' c', lineLik F g φ y know (a', c', 0) ≤ lineLik F g φ y know (a, c, 0)) ∧
      0 < slopeInB F g ψ φ y know (a, c, 0) := by
  rw [exists_best_iff h]
  have hsc := censored_strictConcave (φ := φ) (y := y) h hs hne hd
  have hcont := lineLik_continuous (φ := φ) (y := y) h hne
  constructor
  · rintro ⟨θ, hθ, hb⟩
    have hθ0 : 0 < θ.2.2 := hθ
    have hf : ¬∃ d, Free φ y know d := by
      rintro ⟨d, hfd⟩
      exact breaks_none_if_free h hfd ((exists_best_iff h).2 ⟨θ, hθ, hb⟩)
    refine ⟨hf, ?_⟩
    obtain ⟨p, hp, hpb⟩ := censored_highest h hne hd hf (S := {θ : ℝ × ℝ × ℝ | θ.2.2 = 0})
      (isClosed_eq (by fun_prop) continuous_const) (fun θ hθ => (show θ.2.2 = 0 from hθ).ge) ⟨0, rfl⟩
    have hp : p.2.2 = 0 := hp
    have ep : p = (p.1, p.2.1, 0) := by rw [← hp]
    refine ⟨p.1, p.2.1, fun a c => by rw [← ep]; exact hpb (a, c, 0) rfl, ?_⟩
    rw [← ep]
    by_contra hcon
    -- every place with `b ≥ 0` is then no higher than `p`, and one is
    have hne' : θ ≠ p := fun h => by rw [h, hp] at hθ0; exact lt_irrefl _ hθ0
    -- the slopes at `p` along the plane are 0
    have flat : ∀ d : ℝ × ℝ × ℝ, d.2.2 = 0 → ∑ i, partSlope F g ψ (know i) (along φ y p i) * along φ y d i = 0 := by
      intro d hd0
      have h1 := lineLik_slope (φ := φ) (y := y) h hne p d 0
      have h2 : IsLocalMax (fun x : ℝ => lineLik F g φ y know (p + x • d)) 0 := by
        refine Eventually.of_forall fun x => ?_
        simp only [zero_smul, add_zero]
        exact hpb _ (show (p + x • d).2.2 = 0 by simp [hp, hd0])
      simpa using h2.hasDerivAt_eq_zero h1
    have h3 := le_tangent hsc.concaveOn (mem_univ p) (mem_univ θ) (lineLik_slope (φ := φ) (y := y) h hne p (θ - p) 0)
    simp only [zero_smul, add_zero] at h3
    have h4 : ∑ i, partSlope F g ψ (know i) (along φ y p i) * along φ y (θ - p) i
        = θ.2.2 * slopeInB F g ψ φ y know p := by
      have h5 := flat (θ.1 - p.1, θ.2.1 - p.2.1, 0) rfl
      have e : ∀ i, along φ y (θ - p) i = along φ y (θ.1 - p.1, θ.2.1 - p.2.1, 0) i + θ.2.2 * y i := fun i => by
        simp only [along, Prod.fst_sub, Prod.snd_sub, hp]; ring
      simp only [e, mul_add, Finset.sum_add_distrib]
      rw [h5, zero_add]
      unfold slopeInB
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [h4] at h3
    have h6 : lineLik F g φ y know θ ≤ lineLik F g φ y know p := by
      nlinarith [mul_nonneg hθ0.le (neg_nonneg.2 (not_lt.1 hcon))]
    -- but `p` is no higher than `θ`
    have h7 : lineLik F g φ y know p ≤ lineLik F g φ y know θ := by
      have hlim : Tendsto (fun x : ℝ => lineLik F g φ y know (p + x • (θ - p))) (𝓝[>] 0) (𝓝 (lineLik F g φ y know p)) := by
        have hc : Continuous fun x : ℝ => lineLik F g φ y know (p + x • (θ - p)) := hcont.comp (by fun_prop)
        have := (hc.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
        simpa using this
      refine le_of_tendsto hlim ?_
      filter_upwards [self_mem_nhdsWithin] with x hx
      have hx : 0 < x := hx
      refine hb _ (show 0 < (p + x • (θ - p)).2.2 from ?_)
      simp only [Prod.snd_add, Prod.smul_snd, Prod.snd_sub, hp, sub_zero, zero_add, smul_eq_mul]
      positivity
    have h8 := hsc.2 (mem_univ p) (mem_univ θ) hne'.symm (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num)
      (by norm_num)
    have h9 : lineLik F g φ y know ((1 / 2 : ℝ) • p + (1 / 2 : ℝ) • θ) ≤ lineLik F g φ y know θ := by
      refine hb _ (show 0 < ((1 / 2 : ℝ) • p + (1 / 2 : ℝ) • θ).2.2 from ?_)
      simp only [Prod.snd_add, Prod.smul_snd, hp, smul_eq_mul, mul_zero, zero_add]
      positivity
    simp only [smul_eq_mul] at h8
    linarith
  · rintro ⟨hf, a, c, hac, hsl⟩
    obtain ⟨θ, hθ, hb⟩ := censored_highest h hne hd hf (S := {θ : ℝ × ℝ × ℝ | 0 ≤ θ.2.2})
      (isClosed_le continuous_const (by fun_prop)) (fun θ hθ => hθ) ⟨0, le_refl (0 : ℝ)⟩
    have hθ : 0 ≤ θ.2.2 := hθ
    refine ⟨θ, ?_, fun x hx => hb x (show 0 ≤ x.2.2 from (show 0 < x.2.2 from hx).le)⟩
    refine lt_of_le_of_ne hθ fun h0 => ?_
    -- at `b = 0` it would be no higher than `(a, c, 0)`, and that rises
    have h1 : lineLik F g φ y know θ ≤ lineLik F g φ y know (a, c, 0) := by
      have := hac θ.1 θ.2.1
      have e : θ = (θ.1, θ.2.1, 0) := by rw [h0]
      rwa [← e] at this
    have h2 := breaks_slope_in_b (φ := φ) (y := y) h hne a c 0
    have h3 := (hasDerivAt_iff_tendsto_slope_zero.1 h2).mono_left (nhdsGT_le_nhdsNE 0)
    have h4 := h3.eventually (lt_mem_nhds hsl)
    obtain ⟨x, hx, hx0⟩ := (h4.and self_mem_nhdsWithin).exists
    have hx0 : 0 < x := hx0
    simp only [zero_add, smul_eq_mul] at hx
    have h5 : 0 < lineLik F g φ y know (a, c, x) - lineLik F g φ y know (a, c, 0) :=
      (mul_pos_iff_of_pos_left (inv_pos.2 hx0)).1 hx
    have h6 := hb (a, c, x) (show 0 ≤ x from hx0.le)
    linarith

include h hs hne hd in
/-- In (c), too, there is one best answer at most, and one best point with `b = 0`. -/
theorem breaks_censored_unique {β₀ β₁ σ β₀' β₁' σ' : ℝ} (h1 : IsBreakBest F g φ y know β₀ β₁ σ)
    (h2 : IsBreakBest F g φ y know β₀' β₁' σ') : β₀ = β₀' ∧ β₁ = β₁' ∧ σ = σ' :=
  same_params h1.1 h2.1 (highest_unique ((censored_strictConcave h hs hne hd).subset (subset_univ _) half_convex)
    ((best_iff_highest h h1.1 _ _).1 h1) ((best_iff_highest h h2.1 _ _).1 h2))

end Censored

/-- **All at one time, or every censored level on one path** (the paragraph under Theorem 11 of degradation_joint.rst). If some
`d ≠ 0` with `d_b ≥ 0` has `d(i) = 0` for every row, with `d_b = 0` where a row is exact, no best answer is the only one. All units
broken at one time `T` is `d = (-T, 1, 0)`; all readings censored, at levels on one path, is a `d` with `d_b > 0`. -/
theorem breaks_never_single (h : LogConcaveLaw F g ψ) {d : ℝ × ℝ × ℝ} (hd : d ≠ 0) (h0 : 0 ≤ d.2.2)
    (hrow : ∀ i, along φ y d i = 0) (he : (∃ i, know i = .exact) → d.2.2 = 0) {β₀ β₁ σ : ℝ}
    (hb : IsBreakBest F g φ y know β₀ β₁ σ) :
    ∃ β₀' β₁' σ', IsBreakBest F g φ y know β₀' β₁' σ' ∧ ¬(β₀' = β₀ ∧ β₁' = β₁ ∧ σ' = σ) := by
  have hH := (best_iff_highest h hb.1 β₀ β₁).1 hb
  set θ : ℝ × ℝ × ℝ := (-β₀ / σ, -β₁ / σ, 1 / σ) with hθ
  have hpos : 0 < θ.2.2 := hH.1
  have hpos' : 0 < (θ + d).2.2 := by simp only [Prod.snd_add]; linarith
  have same : lineLik F g φ y know (θ + d) = lineLik F g φ y know θ := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [along_add, hrow, add_zero]
    by_cases hk : know i = .exact
    · simp only [hk, ite_true, Prod.snd_add, he ⟨i, hk⟩, add_zero]
    · simp only [hk, ite_false]
  have e : (-(-(θ + d).1 / (θ + d).2.2) / (1 / (θ + d).2.2), -(-(θ + d).2.1 / (θ + d).2.2) / (1 / (θ + d).2.2),
      1 / (1 / (θ + d).2.2)) = θ + d := by
    have := hpos'.ne'
    refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> field_simp
  refine ⟨-(θ + d).1 / (θ + d).2.2, -(θ + d).2.1 / (θ + d).2.2, 1 / (θ + d).2.2,
    (best_iff_highest h (by positivity) _ _).2 ⟨by rw [e]; exact hpos', fun x hx => by rw [e, same]; exact hH.2 x hx⟩, ?_⟩
  rintro ⟨h1, h2, h3⟩
  rw [h1, h2, h3] at e
  exact hd (by simpa using e.symm.trans hθ.symm)

/-- **Theorem 11, fewer than three rows** of degradation_joint.rst. They never have a single best answer. -/
theorem breaks_two_rows (h : LogConcaveLaw F g ψ) (hn : Fintype.card ι < 3) : ¬∃ β₀ β₁ σ, IsBreakBest F g φ y know β₀ β₁ σ ∧
    ∀ β₀' β₁' σ', IsBreakBest F g φ y know β₀' β₁' σ' → β₀' = β₀ ∧ β₁' = β₁ ∧ σ' = σ := by
  rintro ⟨β₀, β₁, σ, hb, hu⟩
  -- three unknowns and two equations
  let A : ℝ × ℝ × ℝ →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun d i => along φ y d i
      map_add' := fun x d => funext fun i => along_add x d i
      map_smul' := fun r d => funext fun i => along_smul r d i }
  have hker : LinearMap.ker A ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt (by
    have : Module.finrank ℝ (ℝ × ℝ × ℝ) = 3 := by simp
    rw [this, Module.finrank_fintype_fun_eq_card]; exact hn)
  obtain ⟨d, hd, hd0⟩ := (Submodule.ne_bot_iff _).1 hker
  have hrow : ∀ i, along φ y d i = 0 := fun i => congrFun (LinearMap.mem_ker.1 hd) i
  -- one of `d` and `-d` has `d_b ≥ 0`
  obtain ⟨d, hd0, h0, hrow⟩ : ∃ d : ℝ × ℝ × ℝ, d ≠ 0 ∧ 0 ≤ d.2.2 ∧ ∀ i, along φ y d i = 0 := by
    rcases le_total 0 d.2.2 with h1 | h1
    · exact ⟨d, hd0, h1, hrow⟩
    · refine ⟨-d, neg_ne_zero.2 hd0, by simpa using h1, fun i => ?_⟩
      have := along_smul (φ := φ) (y := y) (-1) d i
      rw [neg_one_smul, hrow, mul_zero] at this; exact this
  by_cases he : (∃ i, know i = .exact) → d.2.2 = 0
  · obtain ⟨_, _, _, h1, h2⟩ := breaks_never_single h hd0 h0 hrow he hb
    exact h2 (hu _ _ _ h1)
  · push Not at he
    refine breaks_none_if_free h (d := d) ⟨h0, fun i _ => hrow i, fun i _ => (hrow i).le, fun i _ => (hrow i).ge,
      Or.inr ⟨lt_of_le_of_ne h0 (Ne.symm he.2), he.1⟩⟩ ⟨β₀, β₁, σ, hb⟩

/-- **Theorem 11, the responses** of degradation_joint.rst: Gumbel, GumbelLEV, Logistic and Normal (a LogNormal one through
the logs of the readings) have such a law. -/
theorem breaks_responses :
    (LogConcaveLaw (fun z => 1 - exp (-exp z)) (fun z => exp (z - exp z)) (fun z => 1 - exp z)
        ∧ StrictAnti fun z : ℝ => 1 - exp z) ∧
      (LogConcaveLaw (fun z => exp (-exp (-z))) (fun z => exp (-z - exp (-z))) (fun z => exp (-z) - 1)
        ∧ StrictAnti fun z : ℝ => exp (-z) - 1) ∧
      (LogConcaveLaw (fun z => (1 + exp (-z))⁻¹) (fun z => (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹))
        (fun z => 1 - 2 * (1 + exp (-z))⁻¹) ∧ StrictAnti fun z : ℝ => 1 - 2 * (1 + exp (-z))⁻¹) ∧
      (LogConcaveLaw (fun z => ∫ u in Iic z, exp (-u ^ 2 / 2) / √(2 * π)) (fun z => exp (-z ^ 2 / 2) / √(2 * π))
        (fun z => -z) ∧ StrictAnti fun z : ℝ => -z) := by
  refine ⟨⟨sev_law, sev_slope_falls⟩, ⟨?_, fun a b h => ?_⟩, ⟨logistic_law, fun a b h => ?_⟩, normal_law, fun a b h => neg_lt_neg h⟩
  · have := sev_law.flip
    convert this using 2 <;> ring
  · exact sub_lt_sub_right (exp_lt_exp.2 (neg_lt_neg h)) 1
  · have h1 : exp (-b) < exp (-a) := exp_lt_exp.2 (neg_lt_neg h)
    have h2 : (1 + exp (-a))⁻¹ < (1 + exp (-b))⁻¹ := inv_strictAnti₀ (by positivity) (by linarith)
    show 1 - 2 * (1 + exp (-b))⁻¹ < 1 - 2 * (1 + exp (-a))⁻¹
    linarith

end Surpyval.DegradationBreaksBest

#print axioms Surpyval.DegradationBreaksBest.breaks_best_iff
#print axioms Surpyval.DegradationBreaksBest.breaks_best_unique
#print axioms Surpyval.DegradationBreaksBest.breaks_exact_off_path
#print axioms Surpyval.DegradationBreaksBest.breaks_censored_best_iff
#print axioms Surpyval.DegradationBreaksBest.breaks_censored_unique
#print axioms Surpyval.DegradationBreaksBest.breaks_responses
#print axioms Surpyval.DegradationBreaksBest.breaks_never_single
#print axioms Surpyval.DegradationBreaksBest.breaks_two_rows
