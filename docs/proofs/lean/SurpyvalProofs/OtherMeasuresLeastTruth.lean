import SurpyvalProofs.OtherMeasuresTruth
import SurpyvalProofs.OtherMeasuresTruthSample

/-!
# The best least-squares answer goes to the truth

`docs/proofs/other_measures.rst`, Theorem 33, for the seven families and for the Exponential and the Rayleigh. The points are the different ages seen, those of units still running too, each with the
Nelson-Aalen chance of failure by then. Cases 1, 3 and 4 of Theorem 29 are one theorem (`least_to_truth`), with `C = ⊤` in case 1 (`complete_sees`) and `C = L` in case 3 (`stopped_sees`). Case 2,
samples that end at their `r`-th failure, is `least_to_truth_type2`.
-/

open Set Filter Topology Real MeasureTheory ProbabilityTheory
open Surpyval.DirectSpacingsLaw Surpyval.OtherMeasuresSquaresFamilies Surpyval.OtherMeasuresTruth Surpyval.OtherMeasuresTruthCounts Surpyval.OtherMeasuresTruthSample

namespace Surpyval.OtherMeasuresLeastTruth

/-! ## The points -/

section Points
variable (t : ℕ → ℝ) (c : ℕ → EReal)

open Classical in
/-- The different ages seen, that of failure or that at which the unit was taken off, on the scale of the log for the families of the log age. A unit taken off at the age 0 (`⊥` on that scale) is no point:
every law has the chance 0 of failure there. -/
noncomputable def seenAges (n : ℕ) : Finset ℝ := ((Finset.range n).filter fun k => c k ≠ ⊥).image fun k => (min (t k : EReal) (c k)).toReal

variable {t c}

lemma mem_seen {n : ℕ} {x : ℝ} (hx : x ∈ seenAges t c n) : ∃ k < n, min (t k : EReal) (c k) = x := by
  classical
  obtain ⟨k, hk, e⟩ := Finset.mem_image.1 hx
  obtain ⟨hk, hc⟩ := Finset.mem_filter.1 hk
  refine ⟨k, Finset.mem_range.1 hk, ?_⟩
  rw [← e, EReal.coe_toReal]
  · exact ((min_le_left _ _).trans_lt (EReal.coe_lt_top _)).ne
  · exact (lt_min (EReal.bot_lt_coe _) (bot_lt_iff_ne_bot.2 hc)).ne'

lemma failure_seen {n k : ℕ} (hk : k < n) (h : Fails t c k) : t k ∈ seenAges t c n := by
  classical
  refine Finset.mem_image.2 ⟨k, Finset.mem_filter.2 ⟨Finset.mem_range.2 hk, fun e => ?_⟩, ?_⟩
  · unfold Fails at h; rw [e, le_bot_iff] at h; exact EReal.coe_ne_bot _ h
  · rw [min_eq_left h, EReal.toReal_coe]

lemma seen_card (n : ℕ) : (seenAges t c n).card ≤ n := by
  classical
  exact Finset.card_image_le.trans ((Finset.card_filter_le _ _).trans (Finset.card_range n).le)

open Classical in
/-- The number of units seen after `a`. -/
noncomputable def seenAfter (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) (a : ℝ) : ℕ := ((Finset.range n).filter fun k => a < t k ∧ (a : EReal) < c k).card

lemma after_card (n : ℕ) (a : ℝ) : ((seenAges t c n).filter fun x => ¬x ≤ a).card ≤ seenAfter t c n a := by
  classical
  refine (Finset.card_le_card (t := ((Finset.range n).filter fun k => a < t k ∧ (a : EReal) < c k).image fun k => (min (t k : EReal) (c k)).toReal) fun x hx => ?_).trans Finset.card_image_le
  obtain ⟨hx, lt⟩ := Finset.mem_filter.1 hx
  obtain ⟨k, hk, e⟩ := mem_seen hx
  have : (a : EReal) < min (t k : EReal) (c k) := by rw [e]; exact EReal.coe_lt_coe_iff.2 (not_le.1 lt)
  refine Finset.mem_image.2 ⟨k, Finset.mem_filter.2 ⟨Finset.mem_range.2 hk, EReal.coe_lt_coe_iff.1 (lt_min_iff.1 this).1, (lt_min_iff.1 this).2⟩, by rw [e, EReal.toReal_coe]⟩

/-- **The truth fits.** The chances plotted are near the true ones up to `a`, and few units are seen after it. -/
lemma truth_fits {G : ℝ → ℝ} (G0 : ∀ x, 0 ≤ G x) (G1 : ∀ x, G x ≤ 1)
    (h : ∀ ε > 0, ∃ a, (∀ᶠ n in atTop, ∀ x ≤ a, |chance t c n x - G x| ≤ ε) ∧ ∀ᶠ n : ℕ in atTop, (seenAfter t c n a : ℝ) / n ≤ 2 * ε) :
    Tendsto (fun n : ℕ => squaresOver (seenAges t c n) (chance t c n) G / n) atTop (𝓝 0) := by
  refine Metric.tendsto_nhds.2 fun ε hε => ?_
  set η := min (ε / 6) 1 with hη
  have η0 : 0 < η := lt_min (by linarith) one_pos
  obtain ⟨a, h1, h2⟩ := h η η0
  filter_upwards [h1, h2, eventually_gt_atTop 0] with n u v n0
  have n0' : (0:ℝ) < n := by exact_mod_cast n0
  rw [dist_zero_right, Real.norm_eq_abs, abs_of_nonneg (div_nonneg (squaresOver_nonneg _ _ _) n0'.le)]
  have s : squaresOver (seenAges t c n) (chance t c n) G ≤ n * η + seenAfter t c n a := by
    unfold squaresOver
    rw [← Finset.sum_filter_add_sum_filter_not _ fun x => x ≤ a]
    refine add_le_add ?_ ?_
    · refine (Finset.sum_le_card_nsmul _ _ η fun x hx => ?_).trans ?_
      · have := u x (Finset.mem_filter.1 hx).2
        rw [abs_sub_comm] at this
        rw [← sq_abs]
        have a0 := abs_nonneg (G x - chance t c n x)
        nlinarith [min_le_right (ε / 6) 1]
      · rw [nsmul_eq_mul]
        refine mul_le_mul_of_nonneg_right ?_ η0.le
        exact_mod_cast (Finset.card_filter_le _ _).trans (seen_card n)
    · refine (Finset.sum_le_card_nsmul _ _ 1 fun x _ => ?_).trans ?_
      · rw [← sq_abs]
        refine pow_le_one₀ (abs_nonneg _) (abs_le.2 ⟨?_, ?_⟩)
        · linarith [G0 x, chance_lt_one (t := t) (c := c) n x]
        · linarith [G1 x, chance_nonneg (t := t) (c := c) n x]
      · rw [nsmul_eq_mul, mul_one]; exact_mod_cast after_card n a
  have := min_le_left (ε / 6) 1
  calc _ ≤ (n * η + seenAfter t c n a) / n := div_le_div_of_nonneg_right s n0'.le
    _ = η + seenAfter t c n a / n := by field_simp
    _ < ε := by linarith

/-- **Enough points.** If no two failures are at one age and the share seen to fail grows over a stretch, any points that have these failures among them hold a share of `n` there. -/
lemma holds_of_failures {P : ℕ → Finset ℝ} {l r A A' : ℝ} (inj : ∀ i j, t i = t j → i = j) (hl : Tendsto (fun n : ℕ => (failed t c n l : ℝ) / n) atTop (𝓝 A))
    (hr : Tendsto (fun n : ℕ => (failed t c n r : ℝ) / n) atTop (𝓝 A')) (lt : A < A') (hP : ∀ᶠ n in atTop, ∀ k < n, Fails t c k → t k ≤ r → t k ∈ P n) : Holds P l r := by
  classical
  refine ⟨(A' - A) / 2, by linarith, ?_⟩
  filter_upwards [(hr.sub hl).eventually_const_lt (show (A' - A) / 2 < A' - A by linarith), hP, eventually_gt_atTop 0] with n h1 h2 n0
  have n0' : (0:ℝ) < n := by exact_mod_cast n0
  rw [← sub_div, lt_div_iff₀ n0'] at h1
  have key : failed t c n r ≤ failed t c n l + ((P n).filter (· ∈ Icc l r)).card := by
    have : ((Finset.range n).filter fun k => Fails t c k ∧ t k ≤ r) ⊆ ((Finset.range n).filter fun k => Fails t c k ∧ t k ≤ l) ∪ ((Finset.range n).filter fun k => (Fails t c k ∧ t k ≤ r) ∧ l < t k) := fun k hk => by
      simp only [Finset.mem_union, Finset.mem_filter] at hk ⊢
      rcases le_or_gt (t k) l with q | q
      · exact Or.inl ⟨hk.1, hk.2.1, q⟩
      · exact Or.inr ⟨hk.1, hk.2, q⟩
    refine (Finset.card_le_card this).trans ((Finset.card_union_le _ _).trans (Nat.add_le_add_left ?_ _))
    refine Finset.card_le_card_of_injOn t (fun k hk => ?_) fun i _ j _ e => inj i j e
    have hk' := Finset.mem_filter.1 (Finset.mem_coe.1 hk)
    exact Finset.mem_coe.2 (Finset.mem_filter.2 ⟨h2 k (Finset.mem_range.1 hk'.1) hk'.2.1.1 hk'.2.1.2, hk'.2.2.le, hk'.2.1.2⟩)
  have key' : (failed t c n r : ℝ) ≤ failed t c n l + ((P n).filter (· ∈ Icc l r)).card := by exact_mod_cast key
  linarith

/-! ## Other ways to write the sum -/

open Classical in
/-- The Nelson-Aalen sum by the different ages of failure: at each the number that fail over the number on test. -/
theorem hazard_by_age (n : ℕ) (z : ℝ) : hazard t c n z = ∑ s ∈ ((Finset.range n).filter fun k => Fails t c k ∧ t k ≤ z).image t,
    (((Finset.range n).filter fun k => Fails t c k ∧ t k = s).card : ℝ) / onTest t c n s := by
  unfold hazard
  rw [← Finset.sum_fiberwise_of_maps_to (fun k hk => Finset.mem_image_of_mem t hk)]
  refine Finset.sum_congr rfl fun s hs => ?_
  obtain ⟨j, hj, rfl⟩ := Finset.mem_image.1 hs
  have le := (Finset.mem_filter.1 hj).2.2
  rw [Finset.sum_congr rfl (g := fun _ => 1 / (onTest t c n (t j) : ℝ)) fun k hk => by rw [(Finset.mem_filter.1 hk).2], Finset.sum_const, nsmul_eq_mul, mul_one_div]
  congr 3
  ext k; simp only [Finset.mem_filter]
  exact ⟨fun h => ⟨h.1.1, h.1.2.1, h.2⟩, fun h => ⟨⟨h.1, h.2.1, h.2.2 ▸ le⟩, h.2.2⟩⟩

open Classical in
/-- The Fleming-Harrington sum: `d` failures at one age add `1 / Y + 1 / (Y - 1) + ... + 1 / (Y - d + 1)`. -/
noncomputable def flemingSum (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) (z : ℝ) : ℝ := ∑ s ∈ ((Finset.range n).filter fun k => Fails t c k ∧ t k ≤ z).image t,
    ∑ l ∈ Finset.range ((Finset.range n).filter fun k => Fails t c k ∧ t k = s).card, 1 / ((onTest t c n s : ℝ) - l)

/-- Without two failures at one age it is the Nelson-Aalen sum. -/
theorem fleming_same (inj : ∀ i j, t i = t j → i = j) (n : ℕ) (z : ℝ) : flemingSum t c n z = hazard t c n z := by
  classical
  rw [hazard_by_age, flemingSum]
  refine Finset.sum_congr rfl fun s hs => ?_
  obtain ⟨j, hj, rfl⟩ := Finset.mem_image.1 hs
  have hj' := Finset.mem_filter.1 hj
  have : ((Finset.range n).filter fun k => Fails t c k ∧ t k = t j) = {j} := by
    ext k; simp only [Finset.mem_filter, Finset.mem_singleton]
    exact ⟨fun h => inj _ _ h.2.2, fun h => by rw [h]; exact ⟨hj'.1, hj'.2.1, rfl⟩⟩
  rw [this]; simp

end Points

/-! ## What the units give -/

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {T : ℕ → Ω → ℝ} {C : ℕ → Ω → EReal} {G : ℝ → ℝ}

/-- What a sample gives in the end: the truth fits the points, and two stretches apart, not at the start of the law, hold a share of them. -/
def Told (G : ℝ → ℝ) (P : ℕ → Finset ℝ) (p : ℕ → ℝ → ℝ) : Prop :=
  Tendsto (fun n : ℕ => squaresOver (P n) (p n) G / n) atTop (𝓝 0) ∧ ∃ l r l' r', l < r ∧ r < l' ∧ l' < r' ∧ 0 < G l ∧ Holds P l r ∧ Holds P l' r'

/-- Cases 1, 3 and 4. -/
theorem sample_told (h : Sample Pr T C G) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, Told G (seenAges (T · ω) (C · ω)) (chance (T · ω) (C · ω)) := by
  -- ages after which hardly any unit is seen
  have e : ∀ m : ℕ, ∃ a, 0 < testShare Pr T C a ∧ overShare Pr T C a ≤ 1 / ((m:ℝ) + 1) := fun m => exists_end h some (by positivity)
  choose a ha small using e
  have near : ∀ᵐ ω ∂Pr, ∀ m : ℕ, ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ≤ a m, |chance (T · ω) (C · ω) n x - G x| ≤ ε := ae_all_iff.2 fun m => chance_uniform h (ha m)
  have after : ∀ᵐ ω ∂Pr, ∀ m : ℕ, Tendsto (fun n : ℕ => (seenAfter (T · ω) (C · ω) n (a m) : ℝ) / n) atTop (𝓝 (overShare Pr T C (a m))) := ae_all_iff.2 fun m => by
    have me : MeasurableSet {q : ℝ × EReal | a m < q.1 ∧ (a m : EReal) < q.2} := (measurable_fst measurableSet_Ioi).inter (measurable_snd measurableSet_Ioi)
    filter_upwards [share h me] with ω hω
    exact hω.congr fun n => by unfold seenAfter; congr!
  -- two stretches
  obtain ⟨z, hz⟩ := fail_high h some
  obtain ⟨l, r, l', r', o1, o2, o3, g0, g1, g2, -⟩ := two_stretches (fail_cont h) fail_mono (fail_low h) hz le_rfl
  filter_upwards [near, after, no_ties h, counts h l, counts h r, counts h l', counts h r'] with ω w1 w2 w3 w4 w5 w6 w7
  refine ⟨truth_fits (G_nonneg h) (G_le_one h) fun ε hε => ?_, l, r, l', r', o1, o2, o3, g0.trans_le (fail_le_G h l), ?_, ?_⟩
  · obtain ⟨m, hm⟩ := exists_nat_one_div_lt hε
    refine ⟨a m, w1 m ε hε, ((w2 m).eventually_lt_const (show _ < 2 * ε by linarith [small m])).mono fun _ k => k.le⟩
  · exact holds_of_failures w3 (w4 l (self_mem_grid l)).1 (w5 r (self_mem_grid r)).1 g1 (.of_forall fun n k hk f _ => failure_seen hk f)
  · exact holds_of_failures w3 (w6 l' (self_mem_grid l')).1 (w7 r' (self_mem_grid r')).1 g2 (.of_forall fun n k hk f _ => failure_seen hk f)

/-- Case 1, `C = ⊤`: every unit is seen to fail. -/
theorem complete_sees : Pr.real {ω | Fails (T · ω) (fun _ => ⊤) 0} = 1 := by simp [Fails]
/-- Case 3, `C = L`: a unit is seen to fail with the chance `G L`. -/
theorem stopped_sees (h : Sample Pr T C G) (L : ℝ) : Pr.real {ω | Fails (T · ω) (fun _ => (L : EReal)) 0} = G L := by
  rw [← h.law]; simp [Fails]

/-! ## Case 2 -/

open Classical in
/-- `L` is the age of the `r`-th of the first `n` failures. -/
def EndsAt (t : ℕ → ℝ) (n r : ℕ) (L : ℝ) : Prop := (∃ k < n, t k = L) ∧ ((Finset.range n).filter fun k => t k ≤ L).card = r

section Stop
variable {t : ℕ → ℝ} {L : ℝ} {n : ℕ}

/-- Up to the end the chances are those of the complete sample. -/
lemma chance_stopped {z : ℝ} (hz : z ≤ L) : chance t (fun _ => (L : EReal)) n z = chance t (fun _ => ⊤) n z := by
  classical
  have : hazard t (fun _ => (L : EReal)) n z = hazard t (fun _ => ⊤) n z := by
    unfold hazard
    have e : ((Finset.range n).filter fun k => Fails t (fun _ => (L : EReal)) k ∧ t k ≤ z) = (Finset.range n).filter fun k => Fails t (fun _ => ⊤) k ∧ t k ≤ z := by
      ext k; simp only [Finset.mem_filter, Fails, le_top, true_and, EReal.coe_le_coe_iff]
      exact ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, h.2.trans hz, h.2⟩⟩
    rw [e]
    refine Finset.sum_congr rfl fun k hk => ?_
    have le : t k ≤ L := ((Finset.mem_filter.1 hk).2.2).trans hz
    congr 2
    unfold onTest
    congr 1; ext j; simp only [Finset.mem_filter, EReal.coe_le_coe_iff, le, le_top]
  unfold chance; rw [this]

lemma seen_stopped {r : ℕ} (hL : EndsAt t n r L) {x : ℝ} (hx : x ∈ seenAges t (fun _ => (L : EReal)) n) : x ≤ L ∧ x ∈ seenAges t (fun _ => ⊤) n := by
  obtain ⟨k, hk, e⟩ := mem_seen hx
  have le : x ≤ L := EReal.coe_le_coe_iff.1 (e ▸ min_le_right _ _)
  refine ⟨le, ?_⟩
  rcases le_total (t k) L with q | q
  · rw [min_eq_left (EReal.coe_le_coe_iff.2 q), EReal.coe_eq_coe_iff] at e
    rw [← e]; exact failure_seen hk (by simp [Fails])
  · rw [min_eq_right (EReal.coe_le_coe_iff.2 q), EReal.coe_eq_coe_iff] at e
    obtain ⟨j, hj, e'⟩ := hL.1
    rw [← e, ← e']; exact failure_seen hj (by simp [Fails])

end Stop

/-- Case 2: samples of `n` units that end at the failure `r n`, where `r n / n` stays above some number above 0. A unit still running then is taken off at that age. -/
theorem type2_told (h : Sample Pr T (fun _ _ => ⊤) G) {r : ℕ → ℕ} {ρ : ℝ} (hρ : 0 < ρ) (hr : ∀ᶠ n : ℕ in atTop, ρ * n ≤ r n) {L : ℕ → Ω → ℝ}
    (hL : ∀ᵐ ω ∂Pr, ∀ᶠ n in atTop, EndsAt (T · ω) n (r n) (L n ω)) :
    ∀ᵐ ω ∂Pr, Told G (fun n => seenAges (T · ω) (fun _ => (L n ω : EReal)) n) fun n => chance (T · ω) (fun _ => (L n ω : EReal)) n := by
  classical
  have all : failShare Pr T (fun _ _ => ⊤) = G := funext fun z => by rw [← h.law]; simp [failShare, Fails]
  have low1 : ∃ z, min ρ (1/2) ≤ G z := by
    obtain ⟨z, hz⟩ := ((G_high h).eventually_const_lt (show (1/2:ℝ) < 1 by norm_num)).exists
    exact ⟨z, (min_le_right _ _).trans hz.le⟩
  obtain ⟨z, hz⟩ := low1
  obtain ⟨l, s, l', s', o1, o2, o3, g0, g1, g2, g3⟩ := two_stretches h.cont (G_mono h) (G_low h) (lt_min hρ (by norm_num)) hz
  filter_upwards [sample_told h (by rw [complete_sees]; exact one_pos), no_ties h, counts h l, counts h s, counts h l', counts h s', hL] with ω w1 w3 w4 w5 w6 w7 w8
  rw [all] at w4 w5 w6 w7
  -- the failures of the two stretches are before the end
  have before : ∀ᶠ n in atTop, s' < L n ω := by
    filter_upwards [(w7 s' (self_mem_grid s')).1.eventually_lt_const (g3.trans_le (min_le_left _ _)), hr, w8, eventually_gt_atTop 0] with n a1 a2 a3 n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    rw [div_lt_iff₀ n0'] at a1
    have lt : failed (T · ω) (fun _ => ⊤) n s' < r n := by exact_mod_cast a1.trans_le a2
    by_contra k
    refine absurd lt (not_lt.2 ?_)
    rw [← a3.2]
    refine Finset.card_le_card fun j hj => ?_
    simp only [Finset.mem_filter, Fails, le_top, true_and] at hj ⊢
    exact ⟨hj.1, hj.2.trans (not_lt.1 k)⟩
  have points : ∀ᶠ n in atTop, ∀ k < n, T k ω ≤ s' → T k ω ∈ seenAges (T · ω) (fun _ => (L n ω : EReal)) n := before.mono fun n hn k hk le =>
    failure_seen (t := (T · ω)) hk (EReal.coe_le_coe_iff.2 (le.trans hn.le))
  refine ⟨squeeze_zero' (.of_forall fun n => div_nonneg (squaresOver_nonneg _ _ _) n.cast_nonneg) (w8.mono fun n hn => ?_) w1.1, l, s, l', s', o1, o2, o3, g0, ?_, ?_⟩
  · refine div_le_div_of_nonneg_right ?_ n.cast_nonneg
    unfold squaresOver
    refine (Finset.sum_le_sum_of_subset_of_nonneg (fun x hx => (seen_stopped hn hx).2) fun _ _ _ => sq_nonneg _).trans' (Finset.sum_le_sum fun x hx => ?_)
    exact (congrArg (fun q => (G x - q) ^ 2) (chance_stopped (seen_stopped hn hx).1)).le
  · exact holds_of_failures w3 (w4 l (self_mem_grid l)).1 (w5 s (self_mem_grid s)).1 g1 (points.mono fun n hn k hk _ le => hn k hk (le.trans (o2.trans o3).le))
  · exact holds_of_failures w3 (w6 l' (self_mem_grid l')).1 (w7 s' (self_mem_grid s')).1 g2 (points.mono fun n hn k hk _ le => hn k hk le)

/-! ## Theorem 33 -/

/-- What Theorem 33 says of a family: from some `n` on there is a best answer, every choice of one for each `n` goes to the truth, and so does every choice of members with `S / n → 0`. -/
def GoesToTruth {Θ : Type*} [TopologicalSpace Θ] (A : Set Θ) (F : Θ → ℝ → ℝ) (θ₀ : Θ) (P : ℕ → Finset ℝ) (p : ℕ → ℝ → ℝ) : Prop :=
  (∀ᶠ n in atTop, ∃ θ, BestOver A F (P n) (p n) θ) ∧ (∀ θ : ℕ → Θ, (∀ᶠ n in atTop, BestOver A F (P n) (p n) (θ n)) → Tendsto θ atTop (𝓝 θ₀)) ∧
    ∀ θ : ℕ → Θ, (∀ᶠ n in atTop, θ n ∈ A) → Tendsto (fun n : ℕ => squaresOver (P n) (p n) (F (θ n)) / n) atTop (𝓝 0) → Tendsto θ atTop (𝓝 θ₀)

lemma placed_goes {K : Law} {u b : ℝ} (hb : 0 < b) {P : ℕ → Finset ℝ} {p : ℕ → ℝ → ℝ} (h : Told (placed K (u, b)) P p) : GoesToTruth Spread (placed K) (u, b) P p := by
  obtain ⟨fit, l, r, l', r', -, gap, -, -, h1, h2⟩ := h
  have near := fun (θ : ℕ → ℝ × ℝ) hθ hS => near_truth K hb fit h1 h2 gap (θ := θ) hθ hS
  obtain ⟨e, g⟩ := best_of_near spread_open (placed_cont K) (show (u, b) ∈ Spread from hb) fit near
  exact ⟨e, g, near⟩

/-- **Theorem 33** of other_measures.rst, cases 1, 3 and 4 of Theorem 29. The ages of `n` independent units come from the member `(u, b)` of a family, `y = u + b Z`, and each is taken off at an age of its own if it
still runs then, with a chance above 0 to see a failure. With probability 1 there is a best least-squares answer from some `n` on, and every choice of one for each `n` goes to `(u, b)`. So does every choice of members
with `S / n → 0`. -/
theorem least_to_truth {K : Law} {u b : ℝ} (hb : 0 < b) (h : Sample Pr T C (placed K (u, b))) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, GoesToTruth Spread (placed K) (u, b) (seenAges (T · ω) (C · ω)) (chance (T · ω) (C · ω)) :=
  (sample_told h some).mono fun _ hω => placed_goes hb hω

/-- **Theorem 33** of other_measures.rst, case 2: samples that end at their failure `r n`, where `r n / n` stays above some number above 0. -/
theorem least_to_truth_type2 {K : Law} {u b : ℝ} (hb : 0 < b) (h : Sample Pr T (fun _ _ => ⊤) (placed K (u, b))) {r : ℕ → ℕ} {ρ : ℝ} (hρ : 0 < ρ) (hr : ∀ᶠ n : ℕ in atTop, ρ * n ≤ r n)
    {L : ℕ → Ω → ℝ} (hL : ∀ᵐ ω ∂Pr, ∀ᶠ n in atTop, EndsAt (T · ω) n (r n) (L n ω)) :
    ∀ᵐ ω ∂Pr, GoesToTruth Spread (placed K) (u, b) (fun n => seenAges (T · ω) (fun _ => (L n ω : EReal)) n) fun n => chance (T · ω) (fun _ => (L n ω : EReal)) n :=
  (type2_told h hρ hr hL).mono fun _ hω => placed_goes hb hω

/-! ## The Exponential and the Rayleigh -/

/-- A law of a life with the chance 0 of failure up to the age 0, and a chance that rises after it without jumps. -/
structure FromZero (Φ : ℝ → ℝ) : Prop where
  cont : Continuous Φ
  mono : Monotone Φ
  zero : ∀ z ≤ 0, Φ z = 0
  strict : ∀ z w, 0 ≤ z → z < w → Φ z < Φ w

noncomputable def exponential (z : ℝ) : ℝ := 1 - exp (-max z 0)
noncomputable def rayleigh (z : ℝ) : ℝ := 1 - exp (-(max z 0) ^ 2 / 2)

theorem exponential_from_zero : FromZero exponential where
  cont := by unfold exponential; fun_prop
  mono x y h := by
    have := exp_le_exp.2 (neg_le_neg (max_le_max_right 0 h)); unfold exponential; linarith
  zero z hz := by simp [exponential, max_eq_right hz]
  strict z w hz h := by
    have := exp_lt_exp.2 (neg_lt_neg h); simp only [exponential, max_eq_left hz, max_eq_left (hz.trans h.le)]; linarith

theorem rayleigh_from_zero : FromZero rayleigh where
  cont := by unfold rayleigh; fun_prop
  mono x y h := by
    have a := max_le_max_right 0 h
    have := exp_le_exp.2 (show -(max y 0) ^ 2 / 2 ≤ -(max x 0) ^ 2 / 2 by nlinarith [le_max_right x 0]); unfold rayleigh; linarith
  zero z hz := by simp [rayleigh, max_eq_right hz]
  strict z w hz h := by
    have := exp_lt_exp.2 (show -w ^ 2 / 2 < -z ^ 2 / 2 by nlinarith)
    simp only [rayleigh, max_eq_left hz, max_eq_left (hz.trans h.le)]; linarith

lemma FromZero.climbs {Φ : ℝ → ℝ} (h : FromZero Φ) {A : ℝ} (hA : 0 < A) (B : ℝ) : Climbs Φ A B := ⟨h.cont, h.mono, fun w hw ε hε => by
  have w0 : 0 < w := hA.trans_le hw.1
  refine ⟨?_, h.strict _ _ w0.le (by linarith)⟩
  rcases le_total (w - ε) 0 with q | q
  · rw [h.zero _ q, ← h.zero 0 le_rfl]; exact h.strict _ _ le_rfl w0
  · exact h.strict _ _ q (by linarith)⟩

lemma stretched_goes {Φ : ℝ → ℝ} (hΦ : FromZero Φ) {b : ℝ} (hb : 0 < b) {P : ℕ → Finset ℝ} {p : ℕ → ℝ → ℝ} (h : Told (stretched Φ b) P p) : GoesToTruth (Ioi 0) (stretched Φ) b P p := by
  obtain ⟨fit, l, r, l', r', -, -, -, g0, h1, -⟩ := h
  have l0 : 0 < l := by
    by_contra k
    rw [stretched, hΦ.zero _ (div_nonpos_of_nonpos_of_nonneg (not_lt.1 k) hb.le)] at g0
    exact lt_irrefl _ g0
  have near := fun (s : ℕ → ℝ) (_ : ∀ᶠ n in atTop, s n ∈ Ioi (0:ℝ)) hS => near_truth_ray hb l0 (hΦ.climbs (div_pos l0 hb) _) fit h1 (s := s) hS
  obtain ⟨e, g⟩ := best_of_near isOpen_Ioi (F := stretched Φ) (fun y => hΦ.cont.comp_continuousOn (continuousOn_const.div continuousOn_id fun _ k => ne_of_gt k)) (show b ∈ Ioi 0 from hb) fit near
  exact ⟨e, g, near⟩

/-- **Theorem 33** of other_measures.rst for the Exponential and the Rayleigh (`exponential_from_zero`, `rayleigh_from_zero`), cases 1, 3 and 4. -/
theorem least_to_truth_ray {Φ : ℝ → ℝ} (hΦ : FromZero Φ) {b : ℝ} (hb : 0 < b) (h : Sample Pr T C (stretched Φ b)) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, GoesToTruth (Ioi 0) (stretched Φ) b (seenAges (T · ω) (C · ω)) (chance (T · ω) (C · ω)) :=
  (sample_told h some).mono fun _ hω => stretched_goes hΦ hb hω

/-- **Theorem 33** of other_measures.rst for them, case 2. -/
theorem least_to_truth_ray_type2 {Φ : ℝ → ℝ} (hΦ : FromZero Φ) {b : ℝ} (hb : 0 < b) (h : Sample Pr T (fun _ _ => ⊤) (stretched Φ b)) {r : ℕ → ℕ} {ρ : ℝ} (hρ : 0 < ρ)
    (hr : ∀ᶠ n : ℕ in atTop, ρ * n ≤ r n) {L : ℕ → Ω → ℝ} (hL : ∀ᵐ ω ∂Pr, ∀ᶠ n in atTop, EndsAt (T · ω) n (r n) (L n ω)) :
    ∀ᵐ ω ∂Pr, GoesToTruth (Ioi 0) (stretched Φ) b (fun n => seenAges (T · ω) (fun _ => (L n ω : EReal)) n) fun n => chance (T · ω) (fun _ => (L n ω : EReal)) n :=
  (type2_told h hρ hr hL).mono fun _ hω => stretched_goes hΦ hb hω

end Surpyval.OtherMeasuresLeastTruth

#print axioms Surpyval.OtherMeasuresLeastTruth.least_to_truth
#print axioms Surpyval.OtherMeasuresLeastTruth.least_to_truth_type2
#print axioms Surpyval.OtherMeasuresLeastTruth.least_to_truth_ray
#print axioms Surpyval.OtherMeasuresLeastTruth.least_to_truth_ray_type2
#print axioms Surpyval.OtherMeasuresLeastTruth.exponential_from_zero
#print axioms Surpyval.OtherMeasuresLeastTruth.rayleigh_from_zero
#print axioms Surpyval.OtherMeasuresLeastTruth.hazard_by_age
#print axioms Surpyval.OtherMeasuresLeastTruth.fleming_same
