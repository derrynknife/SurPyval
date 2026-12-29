import SurpyvalProofs.TruncatedEndFailure

/-!
# A GumbelLEV that gains more at the ends of windows than it loses

The first half of **Theorem 9** of `docs/proofs/truncated.rst`: with a failure at the end of its own window before `e*` and with
`Γ ≥ 0` the log-likelihood of a GumbelLEV has no upper limit. The members have their top at `e*` and get steep; every row then adds
what it adds at the most, but for a constant (`row_least`).

**Theorem 21, its part on Theorem 9** (`ratio_no_upper_limit_at_ends`): with a known hazard ratio `rho` the second sum of `Γ` is multiplied by
`rho`. So the rows are gone through for any law with what is asked in `EndLaw`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedEndFailureRises

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedLosses TruncatedEnough TruncatedFour TruncatedLimitsRight TruncatedEndFailure

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

open Classical in
/-- The weight of a failure at a known time. -/
noncomputable def knownWeight (row : LineRow) : ℝ := if ∃ y, row.seen = .at y then row.n else 0

/-- The law falls like `exp (-rho z)` above `0`, and below `0` its density over the chance is like `exp (-z)`. -/
structure EndLaw (L : Law) (rho : ℝ) : Prop where
  steep : L.Steep
  tail_le : ∀ z, 0 ≤ z → 1 - L.F z ≤ exp (-(rho * z))
  le_tail : ∃ k, 0 < k ∧ ∀ z, 0 ≤ z → k * exp (-(rho * z)) ≤ 1 - L.F z
  dens_ge : ∃ k, 0 < k ∧ ∀ z, 0 ≤ z → k * exp (-(rho * z)) ≤ L.f z
  rev_ge : ∃ k, 0 < k ∧ ∀ z, z ≤ 0 → k * exp (-z) * L.F z ≤ L.f z

lemma largest_endLaw : EndLaw largest 1 where
  steep := Family.largest.steep
  tail_le z _ := by rw [one_mul]; exact tail_le z
  le_tail := ⟨1 / 2, by norm_num, fun z hz => by rw [one_mul]; have := le_tail hz; linarith⟩
  dens_ge := ⟨exp (-1), exp_pos _, fun z hz => by
    have h1 : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have h2 : exp (-1) ≤ exp (-exp (-z)) := exp_le_exp.mpr (by linarith)
    have h3 := exp_pos (-z)
    rw [one_mul]; simp only [largest]; nlinarith⟩
  rev_ge := ⟨1, one_pos, fun z _ => by rw [one_mul]; exact le_rfl⟩

lemma EndLaw.ratio {L : Law} (h : EndLaw L 1) {rho : ℝ} (hr : 0 < rho) : EndLaw (L.ratio rho hr) rho := by
  have S0 : ∀ z, 0 < 1 - L.F z := fun z => sub_pos.mpr (L.F_lt_one z)
  have ex : ∀ z, exp (-(1 * z)) ^ rho = exp (-(rho * z)) := fun z => by rw [← exp_mul]; congr 1; ring
  obtain ⟨k, hk, h1⟩ := h.le_tail
  have low : ∀ z, 0 ≤ z → k ^ rho * exp (-(rho * z)) ≤ (1 - L.F z) ^ rho := fun z hz => by
    rw [← ex, ← mul_rpow hk.le (exp_pos _).le]; exact rpow_le_rpow (by positivity) (h1 z hz) hr.le
  refine ⟨h.steep.ratio hr, fun z hz => ?_, ⟨k ^ rho, rpow_pos_of_pos hk _, fun z hz => ?_⟩, ?_, ?_⟩
  · simp only [Law.ratio, sub_sub_cancel]
    rw [← ex]; exact rpow_le_rpow (S0 z).le (h.tail_le z hz) hr.le
  · simp only [Law.ratio, sub_sub_cancel]; exact low z hz
  · obtain ⟨k', hk', h2⟩ := h.dens_ge
    have kr := rpow_pos_of_pos hk rho
    refine ⟨rho * k' * k ^ rho, by positivity, fun z hz => ?_⟩
    have e : (L.ratio rho hr).f z = rho * (L.f z / (1 - L.F z)) * (1 - L.F z) ^ rho := by
      simp only [Law.ratio]; rw [rpow_sub_one (S0 z).ne']; ring
    have h3 : k' ≤ L.f z / (1 - L.F z) := by
      rw [le_div_iff₀ (S0 z)]
      exact (mul_le_mul_of_nonneg_left (h.tail_le z hz) hk'.le).trans (h2 z hz)
    rw [e]
    calc rho * k' * k ^ rho * exp (-(rho * z)) = rho * k' * (k ^ rho * exp (-(rho * z))) := by ring
      _ ≤ _ := mul_le_mul (mul_le_mul_of_nonneg_left h3 hr.le) (low z hz) (by positivity) (mul_nonneg hr.le (hk'.le.trans h3))
  · obtain ⟨k', hk', h2⟩ := h.rev_ge
    obtain ⟨C, hC, hc⟩ := one_sub_rpow_le hr (L.F_lt_one 0)
    -- the least that the power is before `0`
    obtain ⟨c, hcp, hcl⟩ : ∃ c, 0 < c ∧ ∀ z ≤ 0, c ≤ (1 - L.F z) ^ (rho - 1) := by
      refine ⟨min 1 ((1 - L.F 0) ^ (rho - 1)), lt_min one_pos (rpow_pos_of_pos (S0 0) _), fun z hz => ?_⟩
      have m := L.mono.monotone hz
      rcases le_total 1 rho with h | h
      · exact (min_le_right _ _).trans (rpow_le_rpow (S0 0).le (by linarith) (by linarith))
      · exact (min_le_left _ _).trans (one_le_rpow_of_pos_of_le_one_of_nonpos (S0 z) (by linarith [L.F_pos z]) (by linarith))
    refine ⟨rho * c * k' / C, by positivity, fun z hz => ?_⟩
    have h3 := hc (L.F z) (L.F_pos z) (L.mono.monotone hz)
    simp only [Law.ratio]
    have x0 := exp_pos (-z)
    calc rho * c * k' / C * exp (-z) * (1 - (1 - L.F z) ^ rho) ≤ rho * c * k' / C * exp (-z) * (C * L.F z) := by gcongr
      _ = rho * c * (k' * exp (-z) * L.F z) := by field_simp
      _ ≤ rho * c * L.f z := mul_le_mul_of_nonneg_left (h2 z hz) (by positivity)
      _ = rho * L.f z * c := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (hcl z hz) (mul_pos hr (L.pos z)).le

lemma row_least {L : Law} {rho : ℝ} (hr : 0 < rho) (hL : EndLaw L rho) {row : LineRow} (h : row.Legal) {e : ℝ} (he : (e : EReal) ≤ insideEnd row) :
    ∃ C, ∀ᶠ a in atTop, a * (early e row - rho * late e row) + knownWeight row * log a - C ≤ L.add a (-(a * e)) row := by
  classical
  have hF := h.fair
  have hn := h.1
  -- one way to show it: what is seen is at least `s` times `g`, the window at most `g / g'`
  have way : ∀ {x k0 : ℝ}, 0 < k0 → (∀ᶠ a in atTop, k0 * exp (a * x + (if ∃ y, row.seen = .at y then 1 else 0) * log a) * L.chance a (-(a * e)) row.l row.r ≤ L.seen a (-(a * e)) row.seen) →
      row.n * x = early e row - rho * late e row → ∃ C, ∀ᶠ a in atTop, a * (early e row - rho * late e row) + knownWeight row * log a - C ≤ L.add a (-(a * e)) row := fun {x k0} hk hw hx => by
    refine ⟨-(row.n * log k0), ?_⟩
    filter_upwards [hw, eventually_gt_atTop 0] with a h1 ha
    have w := L.chance_pos ha (-(a * e)) hF.window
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
    have win : ∀ a, 0 < a → L.chance a (-(a * e)) row.l row.r ≤ exp (-(rho * (a * (u - e)))) := fun a ha => by
      rcases le_total row.l (e : EReal) with hle | hle
      · have : u = e := by rw [max_eq_right hle] at hu; exact (EReal.coe_eq_coe_iff.mp hu).symm
        rw [this, sub_self, mul_zero, mul_zero, neg_zero, exp_zero]; exact L.chance_le_one _ _ _ _
      · rw [max_eq_left hle] at hu
        have h1 := L.upTo_le_one a (-(a * e)) row.r
        have h2 := hL.tail_le (a * (u - e)) (mul_nonneg ha.le (by linarith))
        unfold Law.chance; rw [hu, Law.upTo_coe, show a * u + -(a * e) = a * (u - e) by ring]; linarith
    obtain ⟨kt, hkt, le_tail⟩ := hL.le_tail
    obtain ⟨kd, hkd, dens_ge⟩ := hL.dens_ge
    refine way (x := -(rho * (p - u))) (k0 := min kd (kt / 2)) (by positivity) ?_ (by rw [e1, e2]; ring)
    have split : ∀ a, exp (a * -(rho * (p - u))) * exp (-(rho * (a * (u - e)))) = exp (-(rho * (a * (p - e)))) := fun a => by rw [← exp_add]; congr 1; ring
    have pe : 0 < p - e := by linarith
    cases es : row.seen with
    | «at» y =>
      obtain rfl : y = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
      filter_upwards [eventually_gt_atTop 0] with a ha
      have c : ∃ y', LineSeen.at y = .at y' := ⟨y, rfl⟩
      rw [if_pos c, one_mul, exp_add, exp_log ha]
      have m0 : 0 < min kd (kt / 2) := by positivity
      have h1 := mul_le_mul_of_nonneg_left (win a ha) (show 0 ≤ min kd (kt / 2) * (exp (a * -(rho * (y - u))) * a) by positivity)
      refine h1.trans ?_
      have h2 := dens_ge (a * (y - e)) (by positivity)
      have h3 := exp_pos (-(rho * (a * (y - e))))
      simp only [Law.seen, Law.dens, show a * y + -(a * e) = a * (y - e) by ring]
      calc _ = min kd (kt / 2) * a * (exp (a * -(rho * (y - u))) * exp (-(rho * (a * (u - e))))) := by ring
        _ = a * (min kd (kt / 2) * exp (-(rho * (a * (y - e))))) := by rw [split]; ring
        _ ≤ a * (kd * exp (-(rho * (a * (y - e))))) := by gcongr; exact min_le_left _ _
        _ ≤ _ := mul_le_mul_of_nonneg_left h2 ha.le
    | within p' q =>
      obtain rfl : p' = p := by rw [LineRow.starts, es] at hp; exact hp
      have hpq := hF.range p q es
      -- what is after `q` is little beside what is after `p`
      have tail : ∀ᶠ a in atTop, 1 - L.upTo a (-(a * e)) q ≤ kt / 2 * exp (-(rho * (a * (p - e)))) := by
        induction q with
        | bot => exact absurd hpq not_lt_bot
        | top => exact .of_forall fun a => by simp only [Law.upTo_top, sub_self]; positivity
        | coe q =>
          have hpq := EReal.coe_lt_coe_iff.mp hpq
          filter_upwards [eventually_gt_atTop 0, eventually_ge_atTop (-log (kt / 2) / (rho * (q - p)))] with a ha0 ha
          rw [div_le_iff₀ (mul_pos hr (by linarith))] at ha
          have h1 := hL.tail_le (a * (q - e)) (mul_nonneg ha0.le (by linarith))
          rw [Law.upTo_coe, show a * q + -(a * e) = a * (q - e) by ring]
          have h2 : exp (-(rho * (a * (q - e)))) ≤ exp (log (kt / 2) + -(rho * (a * (p - e)))) := exp_le_exp.mpr (by linarith)
          rw [exp_add, exp_log (by positivity)] at h2; linarith
      filter_upwards [eventually_gt_atTop 0, tail] with a ha ht
      have c : ¬ ∃ y', LineSeen.within (p : EReal) q = .at y' := by simp
      rw [if_neg c, zero_mul, add_zero]
      have m0 : 0 < min kd (kt / 2) := by positivity
      have h1 := mul_le_mul_of_nonneg_left (win a ha) (show 0 ≤ min kd (kt / 2) * exp (a * -(rho * (p - u))) by positivity)
      rw [mul_assoc (min kd (kt / 2)) (exp (a * -(rho * (p - u)))) (exp (-(rho * (a * (u - e))))), split] at h1
      refine h1.trans ?_
      have h2 := le_tail (a * (p - e)) (by positivity)
      have h3 := mul_le_mul_of_nonneg_right (min_le_right kd (kt / 2)) (exp_pos (-(rho * (a * (p - e))))).le
      simp only [Law.seen, Law.chance]
      rw [Law.upTo_coe, show a * p + -(a * e) = a * (p - e) by ring]
      linarith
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
        refine way (x := 0) (k0 := L.f 0) (L.pos 0) ?_ (by rw [e1, e2]; ring)
        filter_upwards [eventually_gt_atTop 0] with a ha
        rw [es, if_pos ⟨y, rfl⟩, mul_zero, zero_add, one_mul, exp_log ha]
        have w1 := L.chance_le_one a (-(a * y)) row.l row.r
        have : L.seen a (-(a * y)) (.at y) = L.f 0 * a := by
          simp only [Law.seen, Law.dens, show a * y + -(a * y) = 0 by ring]; ring
        rw [this]; exact mul_le_of_le_one_right (mul_pos (L.pos 0) ha).le w1
      · -- it is before `e*`, so at the end of its own window
        have hyr : (y : EReal) = row.r := by
          by_contra hc
          have h1 : row.stops < row.r := lt_of_le_of_ne hF.last (by rw [LineRow.stops, es]; exact hc)
          rw [insideEnd, if_pos h1, LineRow.stops, es] at he
          exact absurd (EReal.coe_le_coe_iff.mp he) (not_le.mpr hy)
        have e2 : early e row = row.n * (e - y) := by simp only [early, es]; exact if_pos ⟨hyr, hy⟩
        obtain ⟨kr, hkr, rev_ge⟩ := hL.rev_ge
        refine way (x := e - y) (k0 := kr) hkr ?_ (by rw [e1, e2]; ring)
        filter_upwards [eventually_gt_atTop 0] with a ha
        rw [es, if_pos ⟨y, rfl⟩, one_mul, exp_add, exp_log ha]
        have w1 : L.chance a (-(a * e)) row.l row.r ≤ L.F (a * y + -(a * e)) := by
          rw [← hyr]; have := L.upTo_nonneg a (-(a * e)) row.l; unfold Law.chance; rw [Law.upTo_coe]; linarith
        refine (mul_le_mul_of_nonneg_left w1 (by positivity)).trans ?_
        have := mul_le_mul_of_nonneg_left (rev_ge (a * y + -(a * e)) (by nlinarith)) ha.le
        rw [show -(a * y + -(a * e)) = a * (e - y) by ring] at this
        simp only [Law.seen, Law.dens]; linarith
    | within p q =>
      -- a range that `e*` explains
      obtain ⟨seen, l, r, n⟩ := row
      obtain rfl : seen = .within p q := es
      have e2 : early e (LineRow.mk (.within p q) l r n) = 0 := rfl
      have k : knownWeight (LineRow.mk (.within p q) l r n) = 0 := ite_eq_right (by simp)
      have ends : q < r → (e : EReal) ≤ q := fun hr => by
        have : (LineRow.mk (.within p q) l r n).stops < (LineRow.mk (.within p q) l r n).r := hr
        rwa [insideEnd, if_pos this] at he
      have := add_range_tends (hL.steep) 0 (c := e) n h.2.1 h.2.2.1 h.2.2.2 (fun hl => not_lt.mp fun hc => hs ⟨hl, hc⟩) ends
      have := this.eventually (lt_mem_nhds (sub_one_lt _))
      refine ⟨-(n * log (shareAt L 0 e p q l r) - 1), this.mono fun a ha => ?_⟩
      rw [e1, e2, k]
      simp only [shift, zero_sub] at ha
      linarith

/-- For any such law: the rows gain `early` and lose `rho` times `late`. -/
lemma no_upper_limit {L : Law} {rho : ℝ} (hr : 0 < rho) (hL : EndLaw L rho) (hD : ∀ i, (D i).Legal) {e : ℝ} (he : firstEnd D = e) (h : FailsAtEnd D e)
    (hg : 0 ≤ ∑ i, early e (D i) - rho * ∑ i, late e (D i)) (M : ℝ) : ∃ a b, 0 < a ∧ M < L.lik D a b := by
  classical
  choose C hC using fun i => row_least hr hL (hD i) (e := e) (he ▸ iInf_le (fun i => insideEnd (D i)) i)
  have w0 : ∀ i, 0 ≤ knownWeight (D i) := fun i => by unfold knownWeight; split_ifs; exacts [(hD i).1.le, le_rfl]
  have w1 : 0 < ∑ i, knownWeight (D i) := by
    obtain ⟨i, y, es, -, -⟩ := h
    exact Finset.sum_pos' (fun i _ => w0 i) ⟨i, Finset.mem_univ i, by rw [knownWeight, if_pos ⟨y, es⟩]; exact (hD i).1⟩
  obtain ⟨a, h1, h2, h3⟩ := ((eventually_all.mpr hC).and ((eventually_gt_atTop 0).and
    ((tendsto_log_atTop.const_mul_atTop w1).eventually_gt_atTop (M + ∑ i, C i)))).exists
  refine ⟨a, -(a * e), h2, ?_⟩
  have := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h1 i
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_sub_distrib, ← Finset.mul_sum] at this
  have h4 := mul_nonneg h2.le hg
  unfold Law.lik
  linarith

/-- **Theorem 9, its first half**, of truncated.rst. With some failure at the end of its own window before `e*`, and `Γ ≥ 0`, the log-likelihood of the
GumbelLEV has no upper limit. -/
theorem no_upper_limit_at_ends (hD : ∀ i, (D i).Legal) {e : ℝ} (he : firstEnd D = e) (h : FailsAtEnd D e) (hg : 0 ≤ endGain D e) (M : ℝ) :
    ∃ a b, 0 < a ∧ M < largest.lik D a b := no_upper_limit one_pos largest_endLaw hD he h (by rwa [one_mul]) M

/-- **Theorem 21, its part on Theorem 9**, of truncated.rst. With a known hazard ratio `rho` the second sum of `Γ` is multiplied by `rho`. -/
theorem ratio_no_upper_limit_at_ends {rho : ℝ} (hr : 0 < rho) (hD : ∀ i, (D i).Legal) {e : ℝ} (he : firstEnd D = e) (h : FailsAtEnd D e)
    (hg : 0 ≤ ∑ i, early e (D i) - rho * ∑ i, late e (D i)) (M : ℝ) : ∃ a b, 0 < a ∧ M < (largest.ratio rho hr).lik D a b :=
  no_upper_limit hr (largest_endLaw.ratio hr) hD he h hg M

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
#print axioms Surpyval.TruncatedEndFailureRises.ratio_no_upper_limit_at_ends
