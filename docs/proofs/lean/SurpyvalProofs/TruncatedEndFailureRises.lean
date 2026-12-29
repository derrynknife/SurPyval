import SurpyvalProofs.TruncatedEndFailure

/-!
# A GumbelLEV that gains more at the ends of windows than it loses

The first half of **Theorem 9** of `docs/proofs/truncated.rst`: with a failure at the end of its own window before `e*` and with
`Γ ≥ 0` the log-likelihood of a GumbelLEV has no upper limit. The members have their top at `e*` and get steep; every row then adds
what it adds at the most, but for a constant (`row_least`).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedEndFailureRises

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedLosses TruncatedEnough TruncatedFour TruncatedLimitsRight TruncatedEndFailure

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

open Classical in
/-- The weight of a failure at a known time. -/
noncomputable def knownWeight (row : LineRow) : ℝ := if ∃ y, row.seen = .at y then row.n else 0

lemma row_least {row : LineRow} (h : row.Legal) {e : ℝ} (he : (e : EReal) ≤ insideEnd row) :
    ∃ C, ∀ᶠ a in atTop, a * (early e row - late e row) + knownWeight row * log a - C ≤ largest.add a (-(a * e)) row := by
  classical
  have hF := h.fair
  have hn := h.1
  -- one way to show it: what is seen is at least `s` times `g`, the window at most `g / g'`
  have way : ∀ {x k0 : ℝ}, 0 < k0 → (∀ᶠ a in atTop, k0 * exp (a * x + (if ∃ y, row.seen = .at y then 1 else 0) * log a) * largest.chance a (-(a * e)) row.l row.r ≤ largest.seen a (-(a * e)) row.seen) →
      row.n * x = early e row - late e row → ∃ C, ∀ᶠ a in atTop, a * (early e row - late e row) + knownWeight row * log a - C ≤ largest.add a (-(a * e)) row := fun {x k0} hk hw hx => by
    refine ⟨-(row.n * log k0), ?_⟩
    filter_upwards [hw, eventually_gt_atTop 0] with a h1 ha
    have w := largest.chance_pos ha (-(a * e)) hF.window
    have h2 := log_le_log (by positivity) h1
    rw [log_mul (by positivity) w.ne', log_mul hk.ne' (exp_pos _).ne', log_exp] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 hn.le
    have h4 : knownWeight row = row.n * (if ∃ y, row.seen = .at y then 1 else 0) := by unfold knownWeight; split_ifs <;> simp
    rw [h4, ← hx]; unfold Law.add; linarith
  by_cases hs : row.l < row.starts ∧ (e : EReal) < row.starts
  · -- it starts inside after `e*`
    obtain ⟨p, u, hp, hu, heu, hup, hl⟩ := after_start h hs.1 hs.2
    have e1 : late e row = row.n * (p - u) := by rw [late, if_pos hs, hp, hu, EReal.toReal_coe, EReal.toReal_coe]
    have e2 : early e row = 0 := by
      unfold early
      cases es : row.seen with
      | «at» y =>
        have : y = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
        have : e < p := by linarith
        exact if_neg fun c => by linarith [c.2]
      | within p q => rfl
    -- the window
    have win : ∀ a, 0 < a → largest.chance a (-(a * e)) row.l row.r ≤ exp (-(a * (u - e))) := fun a ha => by
      rcases le_total row.l (e : EReal) with hle | hle
      · have : u = e := by rw [max_eq_right hle] at hu; exact (EReal.coe_eq_coe_iff.mp hu).symm
        rw [this, sub_self, mul_zero, neg_zero, exp_zero]; exact largest.chance_le_one _ _ _ _
      · rw [max_eq_left hle] at hu
        have h1 := largest.upTo_le_one a (-(a * e)) row.r
        have h2 := tail_le (a * (u - e))
        unfold Law.chance; rw [hu, Law.upTo_coe, show a * u + -(a * e) = a * (u - e) by ring]; linarith
    refine way (x := -(p - u)) (k0 := exp (-1) / 4) (by positivity) ?_ (by rw [e1, e2]; ring)
    have split : ∀ a, exp (a * -(p - u)) * exp (-(a * (u - e))) = exp (-(a * (p - e))) := fun a => by rw [← exp_add]; congr 1; ring
    have pe : 0 < p - e := by linarith
    cases es : row.seen with
    | «at» y =>
      obtain rfl : y = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
      filter_upwards [eventually_gt_atTop 0] with a ha
      have c : ∃ y', LineSeen.at y = .at y' := ⟨y, rfl⟩
      rw [if_pos c, one_mul, exp_add, exp_log ha]
      have h1 := mul_le_mul_of_nonneg_left (win a ha) (show 0 ≤ exp (-1) / 4 * (exp (a * -(y - u)) * a) by positivity)
      refine h1.trans ?_
      have h2 : exp (-1) ≤ exp (-exp (-(a * (y - e)))) := exp_le_exp.mpr (by have : exp (-(a * (y - e))) ≤ 1 := exp_le_one_iff.mpr (by nlinarith)
                                                                             linarith)
      have h3 := exp_pos (-(a * (y - e)))
      have h4 := exp_pos (-1 : ℝ)
      simp only [Law.seen, Law.dens, largest, show a * y + -(a * e) = a * (y - e) by ring]
      calc _ = exp (-1) / 4 * a * (exp (a * -(y - u)) * exp (-(a * (u - e)))) := by ring
        _ = exp (-1) / 4 * (a * exp (-(a * (y - e)))) := by rw [split]; ring
        _ ≤ exp (-exp (-(a * (y - e)))) * (a * exp (-(a * (y - e)))) := by gcongr; linarith
        _ = _ := by ring
    | within p' q =>
      obtain rfl : p' = p := by rw [LineRow.starts, es] at hp; exact hp
      have hpq := hF.range p q es
      -- what is after `q` is little beside what is after `p`
      have tail : ∀ᶠ a in atTop, 1 - largest.upTo a (-(a * e)) q ≤ exp (-(a * (p - e))) / 4 := by
        induction q with
        | bot => exact absurd hpq not_lt_bot
        | top => exact .of_forall fun a => by simp only [Law.upTo_top, sub_self]; positivity
        | coe q =>
          have hpq := EReal.coe_lt_coe_iff.mp hpq
          filter_upwards [eventually_ge_atTop (log 4 / (q - p))] with a ha
          rw [div_le_iff₀ (by linarith)] at ha
          have h1 := tail_le (a * (q - e))
          rw [Law.upTo_coe, show a * q + -(a * e) = a * (q - e) by ring]
          have h2 : exp (-(a * (q - e))) ≤ exp (-(a * (p - e)) - log 4) := exp_le_exp.mpr (by linarith)
          rw [exp_sub, exp_log (by norm_num)] at h2; linarith
      filter_upwards [eventually_gt_atTop 0, tail] with a ha ht
      have c : ¬ ∃ y', LineSeen.within (p : EReal) q = .at y' := by simp
      rw [if_neg c, zero_mul, add_zero]
      have h1 := mul_le_mul_of_nonneg_left (win a ha) (show 0 ≤ exp (-1) / 4 * exp (a * -(p - u)) by positivity)
      rw [mul_assoc (exp (-1) / 4) (exp (a * -(p - u))) (exp (-(a * (u - e)))), split] at h1
      refine h1.trans ?_
      have h2 := le_tail (z := a * (p - e)) (by positivity)
      have h3 : exp (-1 : ℝ) ≤ 1 := exp_le_one_iff.mpr (by norm_num)
      have h4 := exp_pos (-(a * (p - e)))
      simp only [Law.seen, Law.chance]
      rw [Law.upTo_coe, show a * p + -(a * e) = a * (p - e) by ring]
      nlinarith
  · have e1 : late e row = 0 := if_neg hs
    cases es : row.seen with
    | «at» y =>
      have hy : y ≤ e := by
        by_contra hc
        refine hs ⟨?_, ?_⟩ <;> rw [LineRow.starts, es]
        · obtain ⟨seen, l, r, n⟩ := row; subst es; exact h.2.1
        · exact EReal.coe_lt_coe_iff.mpr (not_le.mp hc)
      rcases hy.eq_or_lt with rfl | hy
      · -- it is at `e*`
        have e2 : early y row = 0 := by simp [early, es]
        refine way (x := 0) (k0 := exp (-1)) (exp_pos _) ?_ (by rw [e1, e2]; ring)
        filter_upwards [eventually_gt_atTop 0] with a ha
        rw [es, if_pos ⟨y, rfl⟩, mul_zero, zero_add, one_mul, exp_log ha]
        have w1 := largest.chance_le_one a (-(a * y)) row.l row.r
        have : largest.seen a (-(a * y)) (.at y) = exp (-1) * a := by
          simp only [Law.seen, Law.dens, largest, show -(a * y + -(a * y)) = 0 by ring, exp_zero]; ring
        rw [this]; exact mul_le_of_le_one_right (by positivity) w1
      · -- it is before `e*`, so at the end of its own window
        have hyr : (y : EReal) = row.r := by
          by_contra hc
          have h1 : row.stops < row.r := lt_of_le_of_ne hF.last (by rw [LineRow.stops, es]; exact hc)
          rw [insideEnd, if_pos h1, LineRow.stops, es] at he
          exact absurd (EReal.coe_le_coe_iff.mp he) (not_le.mpr hy)
        have e2 : early e row = row.n * (e - y) := by simp only [early, es]; exact if_pos ⟨hyr, hy⟩
        refine way (x := e - y) (k0 := 1) one_pos ?_ (by rw [e1, e2]; ring)
        filter_upwards [eventually_gt_atTop 0] with a ha
        rw [es, if_pos ⟨y, rfl⟩, one_mul, one_mul, exp_add, exp_log ha]
        have w1 : largest.chance a (-(a * e)) row.l row.r ≤ largest.F (a * y + -(a * e)) := by
          rw [← hyr]; have := largest.upTo_nonneg a (-(a * e)) row.l; unfold Law.chance; rw [Law.upTo_coe]; linarith
        refine (mul_le_mul_of_nonneg_left w1 (by positivity)).trans_eq ?_
        simp only [Law.seen, Law.dens, largest, show -(a * y + -(a * e)) = a * (e - y) by ring]; ring
    | within p q =>
      -- a range that `e*` explains
      obtain ⟨seen, l, r, n⟩ := row
      obtain rfl : seen = .within p q := es
      have e2 : early e (LineRow.mk (.within p q) l r n) = 0 := rfl
      have k : knownWeight (LineRow.mk (.within p q) l r n) = 0 := if_neg (by simp)
      have ends : q < r → (e : EReal) ≤ q := fun hr => by
        have : (LineRow.mk (.within p q) l r n).stops < (LineRow.mk (.within p q) l r n).r := hr
        rwa [insideEnd, if_pos this] at he
      have := add_range_tends (Family.largest.steep) 0 (c := e) n h.2.1 h.2.2.1 h.2.2.2 (fun hl => not_lt.mp fun hc => hs ⟨hl, hc⟩) ends
      have := this.eventually (lt_mem_nhds (sub_one_lt _))
      refine ⟨-(n * log (shareAt Family.largest.law 0 e p q l r) - 1), this.mono fun a ha => ?_⟩
      rw [e1, e2, k]
      simp only [shift, zero_sub] at ha
      change _ < largest.add a (-(a * e)) _ at ha
      linarith

/-- **Theorem 9, its first half**, of truncated.rst. With some failure at the end of its own window before `e*`, and `Γ ≥ 0`, the log-likelihood of the
GumbelLEV has no upper limit. -/
theorem no_upper_limit_at_ends (hD : ∀ i, (D i).Legal) {e : ℝ} (he : firstEnd D = e) (h : FailsAtEnd D e) (hg : 0 ≤ endGain D e) (M : ℝ) :
    ∃ a b, 0 < a ∧ M < largest.lik D a b := by
  classical
  choose C hC using fun i => row_least (hD i) (e := e) (he ▸ iInf_le (fun i => insideEnd (D i)) i)
  have w0 : ∀ i, 0 ≤ knownWeight (D i) := fun i => by unfold knownWeight; split_ifs; exacts [(hD i).1.le, le_rfl]
  have w1 : 0 < ∑ i, knownWeight (D i) := by
    obtain ⟨i, y, es, -, -⟩ := h
    exact Finset.sum_pos' (fun i _ => w0 i) ⟨i, Finset.mem_univ i, by rw [knownWeight, if_pos ⟨y, es⟩]; exact (hD i).1⟩
  obtain ⟨a, h1, h2, h3⟩ := ((eventually_all.mpr hC).and ((eventually_gt_atTop 0).and
    ((tendsto_log_atTop.const_mul_atTop w1).eventually_gt_atTop (M + ∑ i, C i)))).exists
  refine ⟨a, -(a * e), h2, ?_⟩
  have := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h1 i
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_sub_distrib] at this
  have h4 : 0 ≤ a * endGain D e := mul_nonneg h2.le hg
  unfold endGain at h4
  unfold Law.lik
  linarith

/-- With `s* > e*` the time `e*` is a finite one. -/
lemma first_end_finite (hD : ∀ i, (D i).Legal) (hN : firstEnd D < lastStart D) : ∃ e : ℝ, firstEnd D = e := by
  obtain ⟨i, -⟩ := lt_iSup_iff.mp hN
  haveI : Nonempty ι := ⟨i⟩
  obtain ⟨j, hj⟩ := exists_eq_ciInf_of_finite (f := fun i => insideEnd (D i))
  have hj : insideEnd (D j) = firstEnd D := hj
  by_cases hr : (D j).stops < (D j).r
  · obtain ⟨q, hq⟩ := real_stop (hD j) hr
    exact ⟨q, by rw [← hj, insideEnd, if_pos hr, hq]⟩
  · rw [insideEnd, if_neg hr] at hj; rw [← hj] at hN; exact absurd hN not_top_lt

/-- So there is no highest point. -/
theorem no_best_at_ends (hD : ∀ i, (D i).Legal) {e : ℝ} (he : firstEnd D = e) (h : FailsAtEnd D e) (hg : 0 ≤ endGain D e) : ¬ largest.HasBest D := by
  rintro ⟨a, b, -, hb⟩
  obtain ⟨a', b', ha', h'⟩ := no_upper_limit_at_ends hD he h hg (largest.lik D a b)
  exact absurd (hb a' b' ha') (not_le.mpr h')

end Surpyval.TruncatedEndFailureRises

#print axioms Surpyval.TruncatedEndFailureRises.no_upper_limit_at_ends
#print axioms Surpyval.TruncatedEndFailure.ways_out_at_ends
#print axioms Surpyval.TruncatedEndFailure.best_iff_at_ends
#print axioms Surpyval.TruncatedEndFailure.four_things_at_ends
