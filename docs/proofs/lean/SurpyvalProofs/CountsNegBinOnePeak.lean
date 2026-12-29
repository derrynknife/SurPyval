import SurpyvalProofs.CountsBend

/-!
# One peak of the NegativeBinomial, where every count is seen exactly

**Theorem 5a** of `docs/proofs/counts.rst`: `negBin_one_peak`. The hypothesis is `Covered`: the mean `m` of the counts is at most 1, or a whole number, or with `M` the next whole number the mean of `max (y - M) 0` is at least `(m + 1 - M) ^ 2 / 2`. `covered_of_half`: at least one half is always enough.

`rise_one_zero` is the heart: the slope in `r`, at the best `p` for each `r`, is 0 at one `r` at most.
-/

open Real Set Filter Topology

namespace Surpyval.CountsNegBinOnePeak

open CountsDefinitions CountsOneNumber CountsPoisson CountsLaws CountsMembers CountsPoissonGeometric CountsNegBinExists CountsSeen CountsNegBinSeen CountsKernel CountsBend

variable {rows : List Row}

lemma share_pos (hr : PlainRows rows) (hu : 0 < units rows) (hm : 0 < meanCount rows) : 0 < shareLate rows := by
  obtain ⟨r, m, hs⟩ := late_of_mean hm
  have hs' : r.s ≠ 0 := by unfold Row.StartsLate at hs; omega
  have := List.sum_lt_sum (l := rows) (f := fun _ => (0:ℝ)) (g := fun r => r.n * (if r.s = 0 then (0:ℝ) else 1)) (fun r m => mul_nonneg (hr.legal r m).weight.le (by split_ifs <;> simp))
    ⟨r, m, by simp [hs', (hr.legal r m).weight]⟩
  exact div_pos (by simpa [tally] using this) hu

/-- `K` has one change of sign. -/
lemma bend_one_change (hr : PlainRows rows) (hu : 0 < units rows) (hm : 0 < meanCount rows) (hc : Covered rows) {L : ℝ} (hL : Past rows L) : ∃ t₀, OneChange (bend rows) L t₀ := by
  have L0 : 1 < L := by linarith [hL.mean]
  have once := bend_once hr hu hm hc L
  -- it is below 0 at first
  obtain ⟨t₀, mem, low, high⟩ : ∃ t₀ ∈ Icc 0 L, (∀ t ∈ Icc 0 L, t < t₀ → bend rows t ≤ 0) ∧ ∀ t ∈ Icc 0 L, t₀ < t → 0 ≤ bend rows t := by
    by_cases h : ∃ t ∈ Icc 0 L, 0 < bend rows t
    · obtain ⟨c, hc1, hc2⟩ := h
      set P : Set ℝ := {t | t ∈ Icc 0 L ∧ 0 < bend rows t}
      have ne : P.Nonempty := ⟨c, hc1, hc2⟩
      have bdd : BddBelow P := ⟨0, fun t ht => ht.1.1⟩
      refine ⟨sInf P, ⟨le_csInf ne fun t ht => ht.1.1, (csInf_le bdd ⟨hc1, hc2⟩).trans hc1.2⟩, fun t ht h1 => ?_, fun t ht h1 => ?_⟩
      · by_contra h2
        exact absurd (csInf_le bdd ⟨ht, not_le.1 h2⟩) (not_le.2 h1)
      · obtain ⟨s, hs, hst⟩ := exists_lt_of_csInf_lt ne h1
        exact once s t hs.1.1 hst ht.2 hs.2
    · push Not at h
      exact ⟨L, ⟨by linarith, le_rfl⟩, fun t ht _ => h t ht, fun t ht h1 => absurd ht.2 (not_le.2 h1)⟩
  refine ⟨t₀, bend_continuous _, mem, low, high, ?_⟩
  have hs := share_pos hr hu hm
  have neg : ∀ t, 0 < t → t ≤ min (min 1 (meanCount rows)) (shareLate rows) → bend rows t ≠ 0 := fun t h0 h1 => by
    have h2 := h1.trans (min_le_right _ _)
    have h3 := (h1.trans (min_le_left _ _)).trans (min_le_left _ _)
    have h4 := (h1.trans (min_le_left _ _)).trans (min_le_right _ _)
    rw [bend_first hu h0.le h3 h4]
    exact (mul_neg_of_pos_of_neg h0 (by linarith)).ne
  set d := min (min 1 (meanCount rows)) (shareLate rows) with hd
  have d0 : 0 < d := lt_min (lt_min one_pos hm) hs
  have d1 : d ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  by_cases h : d = t₀
  · exact ⟨d / 2, ⟨by linarith, by linarith⟩, by rw [← h]; linarith, neg _ (by linarith) (by linarith)⟩
  · exact ⟨d, ⟨d0.le, by linarith⟩, h, neg _ d0 le_rfl⟩

/-- The slope in `r`, at the best `p` for each `r`, is 0 at one `r` at most. -/
theorem rise_one_zero (hr : PlainRows rows) (hu : 0 < units rows) (hm : 0 < meanCount rows) (hc : Covered rows) {r r' : ℝ} (h0 : 0 < r) (h0' : 0 < r') (h1 : rise rows r = 0) (h2 : rise rows r' = 0) : r = r' := by
  obtain ⟨L, hL⟩ := exists_past rows
  obtain ⟨t₀, ho⟩ := bend_one_change hr hu hm hc hL
  have key : ∀ {r r' : ℝ}, 0 < r → 0 < r' → rise rows r = 0 → rise rows r' = 0 → ¬r < r' := by
    intro r r' h0 h0' h1 h2 hlt
    have := one_change ho h0 hlt
    rw [rise_eq_bend hu hm hL h0] at h1
    rw [rise_eq_bend hu hm hL h0'] at h2
    rw [(mul_eq_zero.1 h1).resolve_left (by norm_num), (mul_eq_zero.1 h2).resolve_left (by norm_num)] at this
    simp at this
  exact le_antisymm (not_lt.1 (key h0' h0 h2 h1)) (not_lt.1 (key h0 h0' h1 h2))

/-! ## Both slopes -/

/-- The slopes in `r` and in `p`. -/
lemma slope_p (hr : PlainRows rows) (hs : AllSeen rows) (hu : 0 < units rows) {r p : ℝ} (h0 : 0 < r) (h1 : 0 < p) (h2 : p < 1) :
    HasDerivAt (fun p => logLik rows (negBin r p)) (units rows * (r / p - meanCount rows / (1 - p))) p := by
  have q := sub_pos.2 h2
  have d := tally_deriv (rows := rows) (U := fun p y => log (front r y) + (r * log p + (y:ℝ) * log (1 - p))) (d := fun y => (r / p) * 1 + -(1 / (1 - p)) * (y:ℝ)) (t := p) fun y => by
    refine ((((hasDerivAt_log h1.ne').const_mul r).add ((((hasDerivAt_id p).const_sub 1).log q.ne').const_mul (y:ℝ))).const_add _).congr_deriv ?_
    simp only [id]; ring
  rw [tally_add, tally_smul, tally_smul, tally_one, tally_self, survived_eq hu] at d
  refine (d.congr_of_eventuallyEq ?_).congr_deriv (by ring)
  filter_upwards [isOpen_Ioo.mem_nhds (show p ∈ Ioo (0:ℝ) 1 from ⟨h1, h2⟩)] with z hz
  rw [logLik_seen hr hs]
  congr 1; ext y; exact log_negBin h0 hz.1 hz.2 y

lemma slope_r (hr : PlainRows rows) (hs : AllSeen rows) {r p : ℝ} (h0 : 0 < r) (h1 : 0 < p) (h2 : p < 1) :
    HasDerivAt (fun r => logLik rows (negBin r p)) (tally rows (fun y => ∑ j ∈ Finset.range y, 1 / (r + j)) + units rows * log p) r := by
  have d := tally_deriv (rows := rows) (U := fun r y => ∑ j ∈ Finset.range y, (log (r + j) - log ((j:ℝ) + 1)) + (r * log p + (y:ℝ) * log (1 - p))) (d := fun y => ∑ j ∈ Finset.range y, 1 / (r + j) + log p * 1) (t := r) fun y => by
    have l3 : HasDerivAt (fun r => ∑ j ∈ Finset.range y, (log (r + j) - log ((j:ℝ) + 1))) (∑ j ∈ Finset.range y, 1 / (r + j)) r :=
      HasDerivAt.fun_sum fun j _ => (((hasDerivAt_id r).add_const (j:ℝ)).log (by simp only [id]; positivity)).sub_const _
    refine (l3.add (((hasDerivAt_id r).mul_const (log p)).add_const _)).congr_deriv (by ring)
  rw [tally_add, tally_smul, tally_one] at d
  refine (d.congr_of_eventuallyEq ?_).congr_deriv (by ring)
  filter_upwards [lt_mem_nhds h0] with z hz
  rw [logLik_seen hr hs]
  congr 1; ext y
  rw [log_negBin hz h1 h2, front, log_prod fun j _ => by positivity]
  congr 1
  exact Finset.sum_congr rfl fun j _ => log_div (by positivity) (by positivity)

/-- Both slopes of the log-likelihood are 0. -/
def Still (rows : List Row) (x : ℝ × ℝ) : Prop := deriv (fun r => logLik rows (negBin r x.2)) x.1 = 0 ∧ deriv (fun p => logLik rows (negBin x.1 p)) x.2 = 0

lemma still_iff (hr : PlainRows rows) (hs : AllSeen rows) (hu : 0 < units rows) (hm : 0 < meanCount rows) {x : ℝ × ℝ} (hx : x ∈ NegSet) : Still rows x ↔ x.2 = x.1 / (x.1 + meanCount rows) ∧ rise rows x.1 = 0 := by
  obtain ⟨h0, h1, h2⟩ := hx
  have q := sub_pos.2 h2
  unfold Still
  rw [(slope_p hr hs hu h0 h1 h2).deriv, (slope_r hr hs h0 h1 h2).deriv]
  have a : units rows * (x.1 / x.2 - meanCount rows / (1 - x.2)) = 0 ↔ x.2 = x.1 / (x.1 + meanCount rows) := by
    rw [mul_eq_zero, or_iff_right hu.ne', eq_div_iff (by positivity), sub_eq_zero, div_eq_div_iff h1.ne' q.ne']
    constructor <;> intro h <;> linarith
  rw [a, and_comm]
  refine and_congr_right fun h => ?_
  have e : 1 + meanCount rows / x.1 = x.2⁻¹ := by rw [h, inv_div]; field_simp
  rw [rise, e, log_inv, sub_neg_eq_add, div_add' _ _ _ hu.ne', div_eq_zero_iff, or_iff_left hu.ne', mul_comm (log _)]

/-- A top has both slopes 0. -/
lemma still_of_top (hr : PlainRows rows) {x : ℝ × ℝ} (h : IsTopOf (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x) : Still rows x := by
  obtain ⟨hx, hev⟩ := h
  have le : ∀ᶠ y in 𝓝 x, logLik rows (negBin y.1 y.2) ≤ logLik rows (negBin x.1 x.2) := by
    have o : IsOpen NegSet := (isOpen_lt (continuous_const (y := (0:ℝ))) continuous_fst).inter ((isOpen_lt (continuous_const (y := (0:ℝ))) continuous_snd).inter (isOpen_lt continuous_snd (continuous_const (y := (1:ℝ)))))
    filter_upwards [hev, o.mem_nhds hx] with y hy hU
    have l1 := negBin_law hU.1 hU.2.1 hU.2.2
    rw [← l1.log_lik hr.legal, ← (negBin_law hx.1 hx.2.1 hx.2.2).log_lik hr.legal]
    exact log_le_log (l1.lik_pos hr.legal) (hy hU)
  constructor
  · have hc : Tendsto (fun r : ℝ => (r, x.2)) (𝓝 x.1) (𝓝 x) := (by fun_prop : Continuous fun r : ℝ => (r, x.2)).tendsto x.1
    exact IsLocalMax.deriv_eq_zero (hc.eventually le)
  · have hc : Tendsto (fun p : ℝ => (x.1, p)) (𝓝 x.2) (𝓝 x) := (by fun_prop : Continuous fun p : ℝ => (x.1, p)).tendsto x.2
    exact IsLocalMax.deriv_eq_zero (hc.eventually le)

/-- **Theorem 5a** of counts.rst. Let every count be seen exactly, with a variance above the mean and the mean above 0. If the mean is at most 1, or a whole number, or the mean excess over the next whole number is large enough, then there is a best NegativeBinomial, it is the only point at which both slopes are 0, and there is no other top. -/
theorem negBin_one_peak (hr : PlainRows rows) (hs : AllSeen rows) (hm : 0 < meanCount rows) (hv : meanCount rows < varCount rows) (hc : Covered rows) :
    ∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x ∧ (∀ y ∈ NegSet, Still rows y ↔ y = x) ∧ ∀ y, IsTopOf (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet y → y = x := by
  have hne : rows ≠ [] := by obtain ⟨r, m, -⟩ := late_of_mean hm; exact List.ne_nil_of_mem m
  have hu := units_pos hr hne
  obtain ⟨x, hx⟩ := (negBin_seen_iff hr hs hne).2 hv
  have sx : Still rows x := still_of_top hr ⟨hx.1, Eventually.of_forall fun y hy => hx.2 y hy⟩
  have only : ∀ y ∈ NegSet, Still rows y → y = x := by
    intro y hy sy
    obtain ⟨a1, a2⟩ := (still_iff hr hs hu hm hx.1).1 sx
    obtain ⟨b1, b2⟩ := (still_iff hr hs hu hm hy).1 sy
    have e := rise_one_zero hr hu hm hc hy.1 hx.1.1 b2 a2
    exact Prod.ext e (by rw [a1, b1, e])
  exact ⟨x, hx, fun y hy => ⟨only y hy, fun h => h ▸ sx⟩, fun y hy => only y hy.1 (still_of_top hr hy)⟩

/-- The remark of Theorem 5a: a mean excess over the next whole number of one half is always enough. -/
theorem covered_of_half (hm : 0 < meanCount rows) (h : 1 / 2 ≤ excess rows ⌈meanCount rows⌉₊) : Covered rows := by
  refine Or.inr (Or.inr (le_trans ?_ h))
  have M1 : meanCount rows ≤ ⌈meanCount rows⌉₊ := Nat.le_ceil _
  have M2 := Nat.ceil_lt_add_one hm.le
  nlinarith

end Surpyval.CountsNegBinOnePeak

#print axioms Surpyval.CountsNegBinOnePeak.negBin_one_peak
#print axioms Surpyval.CountsNegBinOnePeak.covered_of_half
