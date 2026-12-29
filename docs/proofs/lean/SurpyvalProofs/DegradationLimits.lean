import Mathlib

/-!
# What the proofs for degradation and joint models use throughout

Lemma 1, Lemma 2 and Theorem 21 of `degradation_joint.rst`: a continuous function that is sent to infinity by every
way out has a least value; a sum of `T` exponentials has at most `T - 1` zeros; and a peak that is seen through a
known error is one.
-/

open Filter Topology Set

namespace Surpyval.DegradationLimits

/-- The core of Lemma 1, on a space of its own: every way out has a part along which `f` goes to infinity. -/
theorem least_of_ways_out {X : Type*} [TopologicalSpace X] [LocallyCompactSpace X] [SigmaCompactSpace X] [Nonempty X]
    {f : X → ℝ} (hf : Continuous f)
    (hr : ∀ u : ℕ → X, Tendsto u atTop (cocompact X) →
      ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (f ∘ u ∘ φ) atTop atTop) :
    (∃ x, ∀ y, f x ≤ f y) ∧ ∀ x₀, IsCompact {x | f x ≤ f x₀} := by
  have key : ∀ x₀, IsCompact {x | f x ≤ f x₀} := by
    intro x₀
    let K := (default : CompactExhaustion X)
    by_contra hc
    have : ∀ n, ∃ x, f x ≤ f x₀ ∧ x ∉ K n := by
      intro n
      by_contra h
      push Not at h
      exact hc ((K.isCompact n).of_isClosed_subset (isClosed_le hf continuous_const) h)
    choose u hu hK using this
    have hu' : Tendsto u atTop (cocompact X) := by
      rw [Filter.tendsto_def]
      intro s hs
      obtain ⟨t, ht, hts⟩ := mem_cocompact.mp hs
      obtain ⟨n, hn⟩ := K.exists_superset_of_isCompact ht
      filter_upwards [eventually_ge_atTop n] with m hm
      exact hts fun hmt => hK m (K.subset hm (hn hmt))
    obtain ⟨φ, -, h⟩ := hr u hu'
    obtain ⟨n, hn⟩ := (h.eventually_gt_atTop (f x₀)).exists
    exact absurd (hu (φ n)) (not_le.mpr hn)
  refine ⟨?_, key⟩
  obtain ⟨x₀⟩ := ‹Nonempty X›
  obtain ⟨x, hx, hm⟩ := (key x₀).exists_isMinOn ⟨x₀, (le_refl (f x₀) : _)⟩ hf.continuousOn
  refine ⟨x, fun y => ?_⟩
  by_cases hy : f y ≤ f x₀
  · exact hm hy
  · exact le_trans hx (not_le.mp hy).le

variable {d : ℕ}

local notation "E" d => EuclideanSpace ℝ (Fin d)

/-- From the subset to the space of its points. -/
lemma least_on {S : Set (E d)} [LocallyCompactSpace S] [SigmaCompactSpace S] (hne : S.Nonempty)
    {f : (E d) → ℝ} (hf : ContinuousOn f S)
    (hr : ∀ u : ℕ → (E d), (∀ n, u n ∈ S) → (∀ K ⊆ S, IsCompact K → ∀ᶠ n in atTop, u n ∉ K) →
      ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (f ∘ u ∘ φ) atTop atTop) :
    (∃ x ∈ S, ∀ y ∈ S, f x ≤ f y) ∧ ∀ x₀ ∈ S, IsCompact {x ∈ S | f x ≤ f x₀} := by
  have : Nonempty S := hne.to_subtype
  have hc : Continuous fun x : S => f x := continuousOn_iff_continuous_domRestrict.mp hf
  obtain ⟨⟨x, hx⟩, h⟩ := least_of_ways_out hc fun u hu => by
    obtain ⟨φ, h1, h2⟩ := hr (fun n => u n) (fun n => (u n).2) fun K hK hKc => by
      have hK' : IsCompact ((↑) ⁻¹' K : Set S) := by
        rw [Subtype.isCompact_iff, Subtype.image_preimage_coe, inter_eq_right.mpr hK]
        exact hKc
      exact hu.eventually hK'.compl_mem_cocompact
    exact ⟨φ, h1, h2⟩
  refine ⟨⟨x, x.2, fun y hy => hx ⟨y, hy⟩⟩, fun x₀ hx₀ => ?_⟩
  have := (h ⟨x₀, hx₀⟩).image continuous_subtypeVal
  convert this using 1
  ext y
  simp only [mem_ofPred_eq, mem_image, Subtype.exists, exists_and_left, exists_prop, exists_eq_right_right]
  tauto

/-- **Lemma 1** of degradation_joint.rst, on a closed set. If every sequence in it that leaves every bounded set has a
part along which `f` goes to infinity, `f` has a least value, and the points as good as any one are closed and
bounded. -/
theorem least_on_closed {C : Set (E d)} (hC : IsClosed C) (hne : C.Nonempty) {f : (E d) → ℝ} (hf : ContinuousOn f C)
    (hr : ∀ u : ℕ → (E d), (∀ n, u n ∈ C) → Tendsto (fun n => ‖u n‖) atTop atTop →
      ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (f ∘ u ∘ φ) atTop atTop) :
    (∃ x ∈ C, ∀ y ∈ C, f x ≤ f y) ∧ ∀ x₀ ∈ C, IsCompact {x ∈ C | f x ≤ f x₀} := by
  have := hC.isClosedEmbedding_subtypeVal.locallyCompactSpace
  have := hC.isClosedEmbedding_subtypeVal.sigmaCompactSpace
  refine least_on hne hf fun u hu hK => hr u hu ?_
  rw [tendsto_atTop]
  intro b
  filter_upwards [hK (C ∩ Metric.closedBall 0 b) inter_subset_left ((isCompact_closedBall 0 b).inter_left hC)] with n hn
  by_contra h
  exact hn ⟨hu n, by simpa using (not_le.mp h).le⟩

/-- **Lemma 1** of degradation_joint.rst, on an open set, for sequences that leave every closed and bounded part of
it. -/
theorem least_on_open {O : Set (E d)} (hO : IsOpen O) (hne : O.Nonempty) {f : (E d) → ℝ} (hf : ContinuousOn f O)
    (hr : ∀ u : ℕ → (E d), (∀ n, u n ∈ O) → (∀ K ⊆ O, IsCompact K → ∀ᶠ n in atTop, u n ∉ K) →
      ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (f ∘ u ∘ φ) atTop atTop) :
    (∃ x ∈ O, ∀ y ∈ O, f x ≤ f y) ∧ ∀ x₀ ∈ O, IsCompact {x ∈ O | f x ≤ f x₀} := by
  have := hO.locallyCompactSpace
  have : SigmaCompactSpace O := inferInstance
  exact least_on hne hf hr

/-- Rolle: between the zeros of `f` lie as many zeros of its slope, less one. -/
lemma rolle_count {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (s : Finset ℝ) (hs : ∀ x ∈ s, f x = 0) :
    ∃ t : Finset ℝ, (∀ x ∈ t, f' x = 0) ∧ s.card ≤ t.card + 1 ∧ ∀ x ∈ t, ∃ y ∈ s, x < y := by
  induction s using Finset.induction_on_max with
  | empty => exact ⟨∅, by simp, by simp, by simp⟩
  | insert a s ha ih =>
    obtain ⟨t, h1, h2, h3⟩ := ih fun x hx => hs x (Finset.mem_insert_of_mem hx)
    have has : a ∉ s := fun h => lt_irrefl _ (ha a h)
    rcases s.eq_empty_or_nonempty with rfl | hne
    · exact ⟨∅, by simp, by simp, by simp⟩
    · have hm := s.max'_mem hne
      obtain ⟨c, hc, hc'⟩ := exists_hasDerivAt_eq_zero (ha _ hm) (fun x _ => (hf x).continuousAt.continuousWithinAt)
        (by rw [hs _ (Finset.mem_insert_of_mem hm), hs a (Finset.mem_insert_self a s)]) (fun x _ => hf x)
      have hct : c ∉ t := fun h => by
        obtain ⟨y, hy, hcy⟩ := h3 c h
        exact lt_irrefl _ (hc.1.trans (hcy.trans_le (s.le_max' y hy)))
      refine ⟨insert c t, ?_, ?_, ?_⟩
      · intro x hx
        rcases Finset.mem_insert.mp hx with rfl | hx
        exacts [hc', h1 x hx]
      · rw [Finset.card_insert_of_notMem has, Finset.card_insert_of_notMem hct]; omega
      · intro x hx
        rcases Finset.mem_insert.mp hx with rfl | hx
        · exact ⟨a, Finset.mem_insert_self a s, hc.2⟩
        · obtain ⟨y, hy, h⟩ := h3 x hx
          exact ⟨y, Finset.mem_insert_of_mem hy, h⟩

/-- **Lemma 2** of degradation_joint.rst. A sum of `T` exponentials `c k * exp (l k * x)` with different `l k`, not all
`c k` being 0, has at most `T - 1` real zeros. -/
theorem exponentials_zeros {ι : Type*} (T : Finset ι) (l c : ι → ℝ) (hl : Set.InjOn l T) (hc : ∃ k ∈ T, c k ≠ 0)
    (s : Finset ℝ) (hs : ∀ x ∈ s, ∑ k ∈ T, c k * Real.exp (l k * x) = 0) : s.card ≤ T.card - 1 := by
  classical
  suffices h : s.card < T.card by omega
  induction T using Finset.induction_on generalizing l c s with
  | empty => simp at hc
  | insert a T ha ih =>
    have hs' : ∀ x ∈ s, c a + ∑ k ∈ T, c k * Real.exp ((l k - l a) * x) = 0 := by
      intro x hx
      have h := hs x hx
      rw [Finset.sum_insert ha] at h
      have e : c a + ∑ k ∈ T, c k * Real.exp ((l k - l a) * x)
          = Real.exp (-(l a * x)) * (c a * Real.exp (l a * x) + ∑ k ∈ T, c k * Real.exp (l k * x)) := by
        rw [mul_add, Finset.mul_sum]
        congr 1
        · rw [mul_left_comm, ← Real.exp_add]; simp
        · refine Finset.sum_congr rfl fun k _ => ?_
          rw [mul_left_comm, ← Real.exp_add]; congr 2; ring
      rw [e, h, mul_zero]
    rw [Finset.card_insert_of_notMem ha]
    by_cases h0 : ∃ k ∈ T, c k ≠ 0
    · have hd : ∀ x, HasDerivAt (fun x => c a + ∑ k ∈ T, c k * Real.exp ((l k - l a) * x))
          (∑ k ∈ T, (c k * (l k - l a)) * Real.exp ((l k - l a) * x)) x := by
        intro x
        refine (HasDerivAt.fun_sum fun k _ => ?_).const_add _
        have := (((hasDerivAt_id' x).const_mul (l k - l a)).exp).const_mul (c k)
        convert this using 1
        ring
      obtain ⟨t, h1, h2, -⟩ := rolle_count hd s hs'
      have hne : ∀ k ∈ T, l k - l a ≠ 0 := fun k hk h => ha <| by
        have := hl (Finset.mem_coe.mpr (Finset.mem_insert_of_mem hk)) (Finset.mem_coe.mpr (Finset.mem_insert_self a T))
          (sub_eq_zero.mp h)
        exact this ▸ hk
      have := ih (fun k => l k - l a) (fun k => c k * (l k - l a))
        (fun i hi j hj h => hl (by simp_all) (by simp_all) (sub_left_injective h))
        (by obtain ⟨k, hk, h⟩ := h0; exact ⟨k, hk, mul_ne_zero h (hne k hk)⟩) t h1
      omega
    · push Not at h0
      have hca : c a ≠ 0 := by
        obtain ⟨k, hk, h⟩ := hc
        rcases Finset.mem_insert.mp hk with rfl | hk
        exacts [h, absurd (h0 k hk) h]
      have : s = ∅ := by
        by_contra hne
        obtain ⟨x, hx⟩ := Finset.ne_empty_iff_nonempty.mp hne
        have h := hs' x hx
        rw [Finset.sum_eq_zero fun k hk => by rw [h0 k hk, zero_mul], add_zero] at h
        exact hca h
      simp [this]

/-- Between two local maxima the slope is 0 somewhere. -/
lemma valley {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) {x y : ℝ} (hxy : x < y)
    (hx : IsLocalMax f x) (hy : IsLocalMax f y) : ∃ z ∈ Ioo x y, f' z = 0 := by
  by_contra h
  push Not at h
  have hc : ContinuousOn f (Icc x y) := fun z _ => (hf z).continuousAt.continuousWithinAt
  obtain ⟨m, hm, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hxy.le) hc
  -- a least point at an end leaves `f` level beside that end
  have flat : ∀ (p : ℝ) (l : Filter ℝ) [l.NeBot], l ≤ 𝓝 p → l ≤ 𝓟 (Ioo x y) → IsLocalMax f p → f p ≤ f m → False := by
    intro p l _ hl hl' hp hpm
    have h1 : ∀ᶠ z in l, f z ≤ f p := hl hp
    have h2 : ∀ᶠ z in l, z ∈ Ioo x y := hl' (mem_principal_self _)
    obtain ⟨z, hz1, hz2⟩ := (h1.and h2).exists
    have : f z = f m := le_antisymm (hz1.trans hpm) (hmin (Ioo_subset_Icc_self hz2))
    have hzmin : IsLocalMin f z := by
      filter_upwards [Ioo_mem_nhds hz2.1 hz2.2] with w hw
      rw [this]; exact hmin (Ioo_subset_Icc_self hw)
    exact h z hz2 (hzmin.hasDerivAt_eq_zero (hf z))
  rcases eq_or_lt_of_le hm.1 with rfl | h1
  · exact flat x (𝓝[>] x) nhdsWithin_le_nhds (le_principal_iff.mpr (Ioo_mem_nhdsGT hxy)) hx le_rfl
  rcases eq_or_lt_of_le hm.2 with rfl | h2
  · exact flat m (𝓝[<] m) nhdsWithin_le_nhds (le_principal_iff.mpr (Ioo_mem_nhdsLT hxy)) hy le_rfl
  have hmm : IsLocalMin f m := by
    filter_upwards [Ioo_mem_nhds h1 h2] with w hw
    exact hmin (Ioo_subset_Icc_self hw)
  exact h m ⟨h1, h2⟩ (hmm.hasDerivAt_eq_zero (hf m))

/-- The remark after Lemma 2: with `k` peaks the slope has at least `2 k - 1` zeros. So where it has at most `m`,
`2 k ≤ m + 1`. -/
theorem peaks_le {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) {m : ℕ}
    (hm : ∀ t : Finset ℝ, (∀ x ∈ t, f' x = 0) → t.card ≤ m) (s : Finset ℝ) (hs : ∀ x ∈ s, IsLocalMax f x) :
    2 * s.card ≤ m + 1 := by
  suffices h : ∃ t : Finset ℝ, (∀ x ∈ t, f' x = 0) ∧ 2 * s.card ≤ t.card + 1 ∧ ∀ x ∈ t, ∃ y ∈ s, x ≤ y by
    obtain ⟨t, h1, h2, -⟩ := h
    have := hm t h1
    omega
  induction s using Finset.induction_on_max with
  | empty => exact ⟨∅, by simp, by simp, by simp⟩
  | insert a s ha ih =>
    obtain ⟨t, h1, h2, h3⟩ := ih fun x hx => hs x (Finset.mem_insert_of_mem hx)
    have has : a ∉ s := fun h => lt_irrefl _ (ha a h)
    have hla := hs a (Finset.mem_insert_self a s)
    have h0 := hla.hasDerivAt_eq_zero (hf a)
    rcases s.eq_empty_or_nonempty with rfl | hne
    · exact ⟨{a}, by simpa using h0, by simp, by simp⟩
    · have hx := s.max'_mem hne
      obtain ⟨c, hc, hc'⟩ := valley hf (ha _ hx) (hs _ (Finset.mem_insert_of_mem hx)) hla
      have hct : c ∉ t := fun h => by
        obtain ⟨y, hy, hcy⟩ := h3 c h
        exact lt_irrefl _ (hc.1.trans_le (hcy.trans (s.le_max' y hy)))
      have hat : a ∉ insert c t := fun h => by
        rcases Finset.mem_insert.mp h with rfl | h
        · exact lt_irrefl _ hc.2
        · obtain ⟨y, hy, hay⟩ := h3 a h
          exact lt_irrefl _ ((ha y hy).trans_le hay)
      refine ⟨insert a (insert c t), ?_, ?_, ?_⟩
      · intro x hx
        simp only [Finset.mem_insert] at hx
        rcases hx with rfl | rfl | hx
        exacts [h0, hc', h1 x hx]
      · rw [Finset.card_insert_of_notMem has, Finset.card_insert_of_notMem hat, Finset.card_insert_of_notMem hct]; omega
      · intro x hx
        simp only [Finset.mem_insert] at hx
        rcases hx with rfl | rfl | hx
        · exact ⟨x, Finset.mem_insert_self _ _, le_rfl⟩
        · exact ⟨a, Finset.mem_insert_self _ _, hc.2.le⟩
        · obtain ⟨y, hy, h⟩ := h3 x hx
          exact ⟨y, Finset.mem_insert_of_mem hy, h⟩

/-- **Theorem 21** of degradation_joint.rst. The log-likelihood `logL` is known only through `near`, which is off by at
most `eps` on a closed ball around the fit. If `near` is below its value at the fit by more than `2 eps` on the whole
boundary, `logL` has a peak inside the ball: a point that is highest on it. -/
theorem peak_seen_through_an_error {logL near : (E d) → ℝ} {fit : E d} {r eps : ℝ} (hr : 0 < r)
    (hc : ContinuousOn logL (Metric.closedBall fit r)) (he : ∀ x ∈ Metric.closedBall fit r, |near x - logL x| ≤ eps)
    (hb : ∀ x ∈ Metric.sphere fit r, near x < near fit - 2 * eps) :
    ∃ x ∈ Metric.ball fit r, IsLocalMax logL x ∧ ∀ y ∈ Metric.closedBall fit r, logL y ≤ logL x := by
  have h0 : fit ∈ Metric.closedBall fit r := Metric.mem_closedBall_self hr.le
  obtain ⟨x, hx, hmax⟩ := (isCompact_closedBall fit r).exists_isMaxOn ⟨fit, h0⟩ hc
  have hin : x ∈ Metric.ball fit r := by
    rcases eq_or_lt_of_le (Metric.mem_closedBall.mp hx) with h | h
    · have h1 := hb x h
      have h2 := abs_le.mp (he x hx)
      have h3 := abs_le.mp (he fit h0)
      have h4 : logL fit ≤ logL x := hmax h0
      linarith
    · exact h
  refine ⟨x, hin, ?_, fun y hy => hmax hy⟩
  filter_upwards [Metric.isOpen_ball.mem_nhds hin] with y hy
  exact hmax (Metric.ball_subset_closedBall hy)

end Surpyval.DegradationLimits

#print axioms Surpyval.DegradationLimits.least_on_closed
#print axioms Surpyval.DegradationLimits.least_on_open
#print axioms Surpyval.DegradationLimits.exponentials_zeros
#print axioms Surpyval.DegradationLimits.peaks_le
#print axioms Surpyval.DegradationLimits.peak_seen_through_an_error
