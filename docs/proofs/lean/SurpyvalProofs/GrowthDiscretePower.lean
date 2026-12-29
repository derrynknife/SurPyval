import SurpyvalProofs.GrowthStageBinomial

/-!
# CrowAMSAADiscrete

Theorem 21 of `docs/proofs/growth.rst` (`growth_discrete_best_iff`), with the remark that the best can be on the edge (`growth_discrete_edge`). There are `K + 2` configurations; `T i` are the trials before configuration `i`, so `T 0 = 0`, and it has `T (i + 1) - T i` trials. The chance of failure in it is
`lam * wt T b i`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology

namespace Surpyval.GrowthDiscretePower

open GrowthStageBinomial

variable {K : ℕ} {F S : Fin (K + 2) → ℝ} {T : ℕ → ℝ}

/-- The chance of failure in configuration `i`, over `lam`. -/
noncomputable def wt (T : ℕ → ℝ) (b : ℝ) (i : Fin (K + 2)) : ℝ := (T (i + 1) ^ b - T i ^ b) / (T (i + 1) - T i)

noncomputable def powerQ (T : ℕ → ℝ) (lam b : ℝ) (i : Fin (K + 2)) : ℝ := lam * wt T b i

/-- The trials: they begin at 0, and every configuration has some; its failures and successes are all of them. -/
structure Trials (F S : Fin (K + 2) → ℝ) (T : ℕ → ℝ) : Prop where
  zero : T 0 = 0
  up : ∀ i : Fin (K + 2), T i < T (i + 1)
  f : ∀ i, 0 ≤ F i
  s : ∀ i, 0 ≤ S i
  all : ∀ i, F i + S i = T (i + 1) - T i

/-- `lam` and `b` make a model: they are above 0, and no chance is above 1. -/
def IsPower (K : ℕ) (T : ℕ → ℝ) (lam b : ℝ) : Prop := 0 < lam ∧ 0 < b ∧ ∀ i : Fin (K + 2), powerQ T lam b i ≤ 1

/-- There is no more likely model. -/
def IsPowerBest (F S : Fin (K + 2) → ℝ) (T : ℕ → ℝ) (lam b : ℝ) : Prop :=
  IsPower K T lam b ∧ ∀ lam' b', IsPower K T lam' b' → stageProb F S (powerQ T lam' b') ≤ stageProb F S (powerQ T lam b)

section

variable (h : Trials F S T)

include h

lemma counts : Counts F S := ⟨h.f, h.s, fun i => by rw [h.all]; linarith [h.up i]⟩

lemma T_nonneg : ∀ {k : ℕ}, k ≤ K + 2 → 0 ≤ T k
  | 0, _ => h.zero.ge
  | k + 1, hk => (T_nonneg (by omega : k ≤ K + 2)).trans (h.up ⟨k, by omega⟩).le

lemma T_pos (i : Fin (K + 2)) : 0 < T (i + 1) := (T_nonneg h (by omega : (i : ℕ) ≤ K + 2)).trans_lt (h.up i)

lemma T_mono : ∀ {k l : ℕ}, k ≤ l → l ≤ K + 2 → T k ≤ T l := by
  intro k l hkl hl
  induction l, hkl using Nat.le_induction with
  | base => exact le_rfl
  | succ l hkl ih => exact (ih (by omega)).trans (h.up ⟨l, by omega⟩).le

lemma wt_pos {b : ℝ} (hb : 0 < b) (i : Fin (K + 2)) : 0 < wt T b i :=
  div_pos (sub_pos.2 (rpow_lt_rpow (T_nonneg h (by omega)) (h.up i) hb)) (sub_pos.2 (h.up i))

lemma wt_continuous (i : Fin (K + 2)) : ContinuousOn (fun b => wt T b i) (Ioi 0) := by
  have c : ∀ k : ℕ, ContinuousOn (fun b : ℝ => T k ^ b) (Ioi 0) := fun k b hb =>
    (continuousAt_const_rpow' (a := T k) (ne_of_gt hb)).continuousWithinAt
  exact ((c _).sub (c _)).div_const _

lemma power_chances {lam b : ℝ} (hm : IsPower K T lam b) : Chances (powerQ (K := K) T lam b) := fun i => ⟨(mul_pos hm.1 (wt_pos h hm.2.1 i)).le, hm.2.2 i⟩

/-! ## The two ends -/

omit h in
lemma share_alg {A B C x n m : ℝ} (hx : 0 < x) : (A / x - B / x) / n / ((1 - C / x) / m) = (A - B) / n / ((x - C) / m) := by
  rw [show 1 - C / x = (x - C) / x by field_simp, ← sub_div, div_right_comm, div_right_comm (x - C), div_div_div_cancel_right₀ hx.ne', div_right_comm]

/-- As `b` goes to 0 all failures are in the first configuration. -/
lemma to_first {i : Fin (K + 2)} (hi : i ≠ 0) : Tendsto (fun b => wt T b i / wt (K := K) T b 0) (𝓝[>] 0) (𝓝 0) := by
  have p : 0 < T i := by
    have := T_pos h ⟨(i : ℕ) - 1, by omega⟩
    have e : (i : ℕ) - 1 + 1 = i := Nat.succ_pred_eq_of_pos (Nat.pos_of_ne_zero fun e => hi (Fin.ext e))
    simpa only [e] using this
  have t : ∀ {x : ℝ}, 0 < x → Tendsto (fun b : ℝ => x ^ b) (𝓝[>] 0) (𝓝 1) := fun {x} hx => by
    have := (continuousAt_const_rpow hx.ne' (b := 0)).tendsto
    rw [rpow_zero] at this; exact this.mono_left nhdsWithin_le_nhds
  have h1 : Tendsto (fun b => wt T b i) (𝓝[>] 0) (𝓝 0) := by
    have := ((t (T_pos h i)).sub (t p)).div_const (T (i + 1) - T i)
    simpa [wt] using this
  have h2 : Tendsto (fun b => wt (K := K) T b 0) (𝓝[>] 0) (𝓝 (1 / T 1)) := by
    have := (t (T_pos h 0)).div_const (T 1)
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb
    simp [wt, h.zero, zero_rpow (ne_of_gt hb)]
  have q : (1 : ℝ) / T 1 ≠ 0 := by have := T_pos h 0; simp only [Fin.val_zero, zero_add] at this; positivity
  have h3 := h1.div h2 q
  rw [zero_div] at h3
  exact h3

/-- As `b` grows without bound all are in the last. -/
lemma to_last {i : Fin (K + 2)} (hi : i ≠ Fin.last (K + 1)) : Tendsto (fun b => wt T b i / wt (K := K) T b (Fin.last (K + 1))) atTop (𝓝 0) := by
  set M := T (K + 2) with hM
  have M0 : 0 < M := T_pos h (Fin.last (K + 1))
  have hi' : (i : ℕ) < K + 1 := lt_of_le_of_ne (Nat.lt_succ_iff.1 i.2) fun e => hi (Fin.ext e)
  have up := h.up (Fin.last (K + 1))
  simp only [Fin.val_last] at up
  have t : ∀ {k : ℕ}, k ≤ K + 1 → Tendsto (fun b : ℝ => (T k / M) ^ b) atTop (𝓝 0) := fun {k} hk =>
    tendsto_rpow_atTop_of_base_lt_one _ (by have := div_nonneg (T_nonneg h (by omega : k ≤ K + 2)) M0.le; linarith) ((div_lt_one M0).2 ((T_mono h hk (by omega)).trans_lt up))
  have h1 := (((t (by omega : (i : ℕ) + 1 ≤ K + 1)).sub (t hi'.le)).div_const (T (i + 1) - T i)).div (((tendsto_const_nhds (x := (1:ℝ))).sub (t le_rfl)).div_const (M - T (K + 1))) (by
    have : 0 < M - T (K + 1) := sub_pos.2 up
    simp [this.ne'])
  simp only [sub_zero, zero_div] at h1
  refine h1.congr' (Eventually.of_forall fun b => ?_)
  have e : ∀ {k : ℕ}, k ≤ K + 2 → (T k / M) ^ b = T k ^ b / M ^ b := fun {k} hk => div_rpow (T_nonneg h hk) M0.le b
  show ((T (i + 1) / M) ^ b - (T i / M) ^ b) / (T (i + 1) - T i) / ((1 - (T (K + 1) / M) ^ b) / (M - T (K + 1))) = _
  rw [e (by omega), e (by omega), e (by omega), share_alg (rpow_pos_of_pos M0 b)]
  rfl

/-- A model of the chance `r` in one configuration, `k`, at `b`. -/
lemma pinned {b r : ℝ} (k i : Fin (K + 2)) : powerQ T (r / wt (K := K) T b k) b i = r * (wt T b i / wt (K := K) T b k) := by
  unfold powerQ; ring

lemma pinned_self {b r : ℝ} (hb : 0 < b) (k : Fin (K + 2)) : powerQ T (r / wt (K := K) T b k) b k = r := by
  rw [pinned h, div_self (wt_pos h hb k).ne', mul_one]

/-- The model with one chance for all, a half. -/
lemma half : ∃ lam b, IsPower K T lam b ∧ 0 < stageProb F S (powerQ T lam b) := by
  have w1 : ∀ i : Fin (K + 2), powerQ T (1 / 2) 1 i = 1 / 2 := fun i => by
    unfold powerQ wt; rw [rpow_one, rpow_one, div_self (sub_pos.2 (h.up i)).ne', mul_one]
  have m : IsPower K T (1 / 2) 1 := ⟨by norm_num, one_pos, fun i => by rw [w1]; norm_num⟩
  exact ⟨_, _, m, (prob_pos_iff (counts h) (power_chances h m)).2 (fit_of_inside fun i => by rw [w1]; norm_num)⟩

/-- **If every failure is in one configuration, and at an end of `b` all go there, there is no best model.** -/
lemma none_of_pivot {k : Fin (K + 2)} {l : Filter ℝ} [l.NeBot] (hl : ∀ᶠ b in l, (0:ℝ) < b) (ht : ∀ i, i ≠ k → Tendsto (fun b => wt T b i / wt (K := K) T b k) l (𝓝 0)) (hF : ∀ i, i ≠ k → F i = 0) : ¬∃ lam b, IsPowerBest F S T lam b := by
  classical
  rintro ⟨lam, b, hm, hb⟩
  set r := powerQ (K := K) T lam b k with hr
  have r0 : 0 < r := mul_pos hm.1 (wt_pos h hm.2.1 k)
  have r1 : r ≤ 1 := hm.2.2 k
  have ch := power_chances h hm
  obtain ⟨la, bb, hm2, hp⟩ := half h
  have P0 : 0 < stageProb F S (powerQ T lam b) := hp.trans_le (hb la bb hm2)
  -- the value of the limit
  have lim : Tendsto (fun b' => stageProb F S (powerQ T (r / wt (K := K) T b' k) b')) l (𝓝 (r ^ F k * (1 - r) ^ S k)) := by
    have c := (prob_continuous (counts h)).tendsto (fun i => if i = k then r else 0)
    have e : stageProb F S (fun i => if i = k then r else 0) = r ^ F k * (1 - r) ^ S k := by
      unfold stageProb
      rw [Finset.prod_eq_single k (fun i _ hi => by simp [hi, hF i hi]) (by simp)]; simp
    rw [e] at c
    refine c.comp (tendsto_pi_nhds.2 fun i => ?_)
    by_cases hi : i = k
    · subst hi
      simp only [ite_true]
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [hl] with b' hb'
      exact (pinned_self h hb' i).symm
    · simp only [hi, ite_false]
      have := (ht i hi).const_mul r
      rw [mul_zero] at this
      refine this.congr' ?_
      filter_upwards [hl] with b' hb'
      exact (pinned h k i).symm
  have small : stageProb F S (powerQ T lam b) < r ^ F k * (1 - r) ^ S k := by
    unfold stageProb at P0 ⊢
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ k)] at P0 ⊢
    have tp : 0 < r ^ F k * (1 - r) ^ S k := (term_nonneg ch k).lt_of_ne' fun e => by rw [e, zero_mul] at P0; exact lt_irrefl _ P0
    refine mul_lt_of_lt_one_right tp ?_
    obtain ⟨j, hj⟩ : ∃ j : Fin (K + 2), j ≠ k := exists_ne k
    have q0 : 0 < powerQ T lam b j := mul_pos hm.1 (wt_pos h hm.2.1 j)
    have Sj : 0 < S j := by have := (counts h).some j; rw [hF j hj, zero_add] at this; exact this
    have one : powerQ T lam b j ^ F j * (1 - powerQ T lam b j) ^ S j < 1 := by
      rw [hF j hj, rpow_zero, one_mul]
      exact rpow_lt_one (by linarith [(ch j).2]) (by linarith) Sj
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_erase.2 ⟨hj, Finset.mem_univ j⟩)]
    refine lt_of_le_of_lt (mul_le_of_le_one_right (term_nonneg ch j) ?_) one
    calc _ ≤ ∏ i ∈ (Finset.univ.erase k).erase j, (1:ℝ) := Finset.prod_le_prod₀ (fun i _ => term_nonneg ch i) fun i _ => term_le_one (counts h) ch i
      _ = 1 := Finset.prod_const_one
  -- near the end the pinned models are models, and better
  have legal : ∀ᶠ b' in l, IsPower K T (r / wt (K := K) T b' k) b' := by
    have : ∀ᶠ b' in l, ∀ i, i ≠ k → wt T b' i / wt (K := K) T b' k < 1 := eventually_all.2 fun i => by
      by_cases hi : i = k
      · exact Eventually.of_forall fun _ hn => absurd hi hn
      · exact ((ht i hi).eventually (gt_mem_nhds one_pos)).mono fun _ hx _ => hx
    filter_upwards [hl, this] with b' hb' h1
    refine ⟨div_pos r0 (wt_pos h hb' k), hb', fun i => ?_⟩
    by_cases hi : i = k
    · subst hi; rw [pinned_self h hb']; exact r1
    · rw [pinned h]
      have := div_nonneg (wt_pos h hb' i).le (wt_pos h hb' k).le
      exact (mul_le_of_le_one_left this r1).trans (h1 i hi).le
  obtain ⟨b', h1, h2⟩ := ((lim.eventually (lt_mem_nhds small)).and legal).exists
  exact absurd (hb _ _ h2) (not_le.2 h1)

/-- At an end of `b` where a failure is in a configuration to which none go, the likelihood goes to 0, whatever `lam`. -/
lemma falls_at {k i : Fin (K + 2)} {l : Filter ℝ} (hl : ∀ᶠ b in l, (0:ℝ) < b) (ht : Tendsto (fun b => wt T b i / wt (K := K) T b k) l (𝓝 0)) (hF : 0 < F i) {M : ℝ} (hM : 0 < M) :
    ∀ᶠ b in l, ∀ lam, IsPower K T lam b → stageProb F S (powerQ T lam b) < M := by
  have t : Tendsto (fun b => (wt T b i / wt (K := K) T b k) ^ F i) l (𝓝 0) := by
    have := ht.rpow_const (p := F i) (Or.inr hF.le); rwa [zero_rpow hF.ne'] at this
  filter_upwards [hl, t.eventually (gt_mem_nhds hM)] with b hb h1 lam hm
  refine (prob_le_failures (counts h) (power_chances h hm) i).trans_lt (lt_of_le_of_lt ?_ h1)
  refine rpow_le_rpow (power_chances h hm i).1 ?_ hF.le
  rw [le_div_iff₀ (wt_pos h hb k)]
  have := mul_le_mul_of_nonneg_left (hm.2.2 k) (wt_pos h hb i).le
  unfold powerQ at this ⊢; linarith

/-- **Theorem 21** of growth.rst. A CrowAMSAADiscrete has a best fit to the failures of two configurations or more if and only if some failure is after the first and some failure is before the last. -/
theorem growth_discrete_best_iff : (∃ lam b, IsPowerBest F S T lam b) ↔ (∃ i, i ≠ 0 ∧ 0 < F i) ∧ ∃ i, i ≠ Fin.last (K + 1) ∧ 0 < F i := by
  have pos0 : ∀ᶠ b : ℝ in 𝓝[>] 0, 0 < b := self_mem_nhdsWithin
  have none : ∀ {k : Fin (K + 2)}, (¬∃ i, i ≠ k ∧ 0 < F i) → ∀ i, i ≠ k → F i = 0 := fun hn i hi => le_antisymm (not_lt.1 fun l => hn ⟨i, hi, l⟩) (h.f i)
  constructor
  · intro hb
    constructor
    · by_contra hn
      exact none_of_pivot h pos0 (fun i hi => to_first h hi) (none hn) hb
    · by_contra hn
      exact none_of_pivot h (eventually_gt_atTop 0) (fun i hi => to_last h hi) (none hn) hb
  · rintro ⟨⟨i, hi, Fi⟩, ⟨j, hj, Fj⟩⟩
    obtain ⟨la, bb, hm, hM⟩ := half h
    set M := stageProb F S (powerQ T la bb) with hMd
    -- the range of `b`
    obtain ⟨b0, hb0, B0⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1 (falls_at h pos0 (to_first h hi) Fi hM)
    obtain ⟨b1, B1⟩ := eventually_atTop.1 (falls_at h (eventually_gt_atTop 0) (to_last h hj) Fj hM)
    have b0p : 0 < b0 := hb0
    have range : ∀ {lam b}, IsPower K T lam b → M ≤ stageProb F S (powerQ T lam b) → b ∈ Icc b0 b1 := fun {lam b} hm' hg => by
      constructor
      · by_contra hn; exact absurd (B0 ⟨hm'.2.1, not_le.1 hn⟩ lam hm') (not_lt.2 hg)
      · by_contra hn; exact absurd (B1 b (not_le.1 hn).le lam hm') (not_lt.2 hg)
    have sub : Icc b0 b1 ⊆ Ioi (0:ℝ) := fun b hb => b0p.trans_le hb.1
    have bin := range hm le_rfl
    -- the weights over it
    obtain ⟨m, hmI, hmin⟩ := isCompact_Icc.exists_isMinOn ⟨bb, bin⟩ ((wt_continuous h 0).mono sub)
    obtain ⟨x, hxI, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨bb, bin⟩ ((wt_continuous h i).mono sub)
    have w0 := wt_pos h (sub hmI) 0
    have w1 := wt_pos h (sub hxI) i
    -- the range of `lam`
    set c := M ^ (1 / F i) / wt T x i with hcd
    have c0 : 0 < c := div_pos (rpow_pos_of_pos hM _) w1
    have rangeL : ∀ {lam b}, IsPower K T lam b → M ≤ stageProb F S (powerQ T lam b) → lam ∈ Icc c (1 / wt (K := K) T m 0) := fun {lam b} hm' hg => by
      have hb := range hm' hg
      constructor
      · have h1 := hg.trans (prob_le_failures (counts h) (power_chances h hm') i)
        have h2 := rpow_le_rpow hM.le h1 (show 0 ≤ 1 / F i by positivity)
        rw [← rpow_mul (power_chances h hm' i).1, mul_one_div_cancel Fi.ne', rpow_one] at h2
        rw [hcd, div_le_iff₀ w1]
        exact h2.trans (mul_le_mul_of_nonneg_left (hmax hb) hm'.1.le)
      · rw [le_div_iff₀ w0]
        exact (mul_le_mul_of_nonneg_left (hmin hb) hm'.1.le).trans (hm'.2.2 0)
    -- the closed bounded set
    have cont : ContinuousOn (fun p : ℝ × ℝ => powerQ (K := K) T p.1 p.2) (Icc c (1 / wt (K := K) T m 0) ×ˢ Icc b0 b1) :=
      continuousOn_pi.2 fun a => continuousOn_fst.mul (((wt_continuous h a).mono sub).comp continuousOn_snd fun p hp => hp.2)
    have cl : IsCompact ((Icc c (1 / wt (K := K) T m 0) ×ˢ Icc b0 b1) ∩ (fun p : ℝ × ℝ => powerQ (K := K) T p.1 p.2) ⁻¹' {q | ∀ a, q a ≤ 1}) := by
      refine (isCompact_Icc.prod isCompact_Icc).of_isClosed_subset (cont.preimage_isClosed_of_isClosed (isClosed_Icc.prod isClosed_Icc) ?_) inter_subset_left
      simp only [Set.ofPred_forall]
      exact isClosed_iInter fun a => isClosed_le (continuous_apply a) continuous_const
    obtain ⟨⟨lam, b⟩, ⟨⟨h1, h2⟩, h3⟩, h4⟩ := cl.exists_isMaxOn ⟨(la, bb), ⟨rangeL hm le_rfl, bin⟩, hm.2.2⟩ ((prob_continuous (counts h)).comp_continuousOn (cont.mono inter_subset_left))
    have top : ∀ lam' b', IsPower K T lam' b' → M ≤ stageProb F S (powerQ T lam' b') → stageProb F S (powerQ T lam' b') ≤ stageProb F S (powerQ T lam b) := fun lam' b' hm' hg =>
      h4 (a := (lam', b')) ⟨⟨rangeL hm' hg, range hm' hg⟩, hm'.2.2⟩
    have hm3 : IsPower K T lam b := ⟨c0.trans_le h1.1, sub h2, h3⟩
    refine ⟨lam, b, hm3, fun lam' b' hm' => ?_⟩
    by_cases hg : M ≤ stageProb F S (powerQ T lam' b')
    · exact top _ _ hm' hg
    · exact (not_le.1 hg).le.trans (top _ _ hm le_rfl)

end

/-! ## The best can be on the edge -/

/-- The example below Theorem 21 of growth.rst: 1 failure of 3 trials, then 2 of 2. The best model has the chance 1 in the second configuration, and `(5 / 3) ^ b = 3`. -/
theorem growth_discrete_edge : ∃ lam b, IsPowerBest (K := 0) ![1, 2] ![2, 0] (fun k => if k = 0 then 0 else if k = 1 then 3 else 5) lam b ∧ ((5 : ℝ) / 3) ^ b = 3 ∧
    powerQ (K := 0) (fun k => if k = 0 then 0 else if k = 1 then 3 else 5) lam b 0 = 1 / 3 ∧ powerQ (K := 0) (fun k => if k = 0 then 0 else if k = 1 then 3 else 5) lam b 1 = 1 := by
  set T : ℕ → ℝ := fun k => if k = 0 then 0 else if k = 1 then 3 else 5 with hT
  have tr : Trials (K := 0) ![1, 2] ![2, 0] T := by
    refine ⟨by simp [hT], ?_, ?_, ?_, ?_⟩ <;> intro i <;> fin_cases i <;> simp [hT] <;> norm_num
  set b := log 3 / log (5 / 3) with hb
  have l1 : 0 < log (5 / 3 : ℝ) := log_pos (by norm_num)
  have b0 : 0 < b := div_pos (log_pos (by norm_num)) l1
  have e1 : ((5 : ℝ) / 3) ^ b = 3 := by
    rw [rpow_def_of_pos (by norm_num), hb, mul_div_cancel₀ _ l1.ne', exp_log (by norm_num)]
  have p3 : (0:ℝ) < 3 ^ b := rpow_pos_of_pos (by norm_num) _
  have e5 : (5 : ℝ) ^ b = 3 * 3 ^ b := by
    have := mul_rpow (show (0:ℝ) ≤ 5 / 3 by norm_num) (show (0:ℝ) ≤ 3 by norm_num) (z := b)
    rw [e1] at this; rw [← this]; norm_num
  have q0 : powerQ (K := 0) T (1 / 3 ^ b) b 0 = 1 / 3 := by
    simp [powerQ, wt, hT, zero_rpow b0.ne']; field_simp
  have q1 : powerQ (K := 0) T (1 / 3 ^ b) b 1 = 1 := by
    simp [powerQ, wt, hT, e5]; field_simp; norm_num
  have m : IsPower 0 T (1 / 3 ^ b) b := by
    refine ⟨by positivity, b0, fun i => ?_⟩
    fin_cases i
    · exact q0.le.trans (by norm_num)
    · exact q1.le
  refine ⟨1 / 3 ^ b, b, ⟨m, fun lam' b' hm' => ?_⟩, e1, q0, q1⟩
  have ch := power_chances tr hm'
  have h0 := ch 0; have h1 := ch 1
  have P : ∀ q : Fin 2 → ℝ, stageProb ![1, 2] ![2, 0] q = q 0 * (1 - q 0) ^ 2 * q 1 ^ 2 := fun q => by
    simp [stageProb, Fin.prod_univ_two]
  rw [P, P, q0, q1]
  set u := powerQ (K := 0) T lam' b' 0
  set v := powerQ (K := 0) T lam' b' 1
  have a1 : u * (1 - u) ^ 2 ≤ 4 / 27 := by nlinarith [mul_nonneg (sq_nonneg (u - 1 / 3)) (show 0 ≤ 4 / 3 - u by linarith [h0.2])]
  have a2 : v ^ 2 ≤ 1 := pow_le_one₀ h1.1 h1.2
  have a3 : 0 ≤ u * (1 - u) ^ 2 := mul_nonneg h0.1 (sq_nonneg _)
  calc _ ≤ u * (1 - u) ^ 2 * 1 := mul_le_mul_of_nonneg_left a2 a3
    _ ≤ _ := by linarith

#print axioms growth_discrete_best_iff
#print axioms growth_discrete_edge

end Surpyval.GrowthDiscretePower
