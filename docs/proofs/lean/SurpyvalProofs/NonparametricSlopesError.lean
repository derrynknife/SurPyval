import SurpyvalProofs.NonparametricSlopesPeaks

/-!
# The error of a slope

**Theorem 24** of `docs/proofs/nonparametric.rst`: the slope that is worked out from a mean function that is not quite the best at given coefficients, `slopes_slope_error`.

The first half is that of the page's proof: at the best mean function the slope in every allowed direction is not above 0 (`best_first_order`).
-/

set_option linter.unusedSectionVars false

open Set Filter Topology

namespace Surpyval.NonparametricSlopes

open NP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] {how : Bool} {U : ι → Inspected E} {β β' : E} {L L' M : ℝ → ℝ}

/-- The ends of all units. -/
noncomputable def allEnds (how : Bool) (U : ι → Inspected E) : Finset (Σ _ : ι, ℝ) := Finset.univ.sigma fun i => (U i).ends how

/-- A unit's mean at one of its ends. -/
noncomputable def meanAt (U : ι → Inspected E) (β : E) (L : ℝ → ℝ) (k : Σ _ : ι, ℝ) : ℝ := Real.exp (inner ℝ β (U k.1).z) * L k.2

lemma cost_sigma (L : ℝ → ℝ) : cost how U β L = ∑ k ∈ allEnds how U, meanAt U β L k := by rw [allEnds, Finset.sum_sigma]; rfl

lemma ends_pos' {k : Σ _ : ι, ℝ} (hk : k ∈ allEnds how U) : 0 < k.2 := ends_pos (U k.1) (Finset.mem_sigma.1 hk).2

lemma meanAt_nonneg (hL : IsMean L) {k : Σ _ : ι, ℝ} (hk : k ∈ allEnds how U) : 0 ≤ meanAt U β L k :=
  mul_nonneg (Real.exp_pos _).le (mean_nonneg hL (ends_pos' hk).le)

/-- What the logs of the gains add. -/
noncomputable def logGains (how : Bool) (U : ι → Inspected E) (L L' : ℝ → ℝ) : ℝ := ∑ r : Look U, (hits how U r : ℝ) * Real.log (gain how U L' r / gain how U L r)

lemma reward_pos (hL : IsMean L) (h : 0 < slopeLik how U β L) : 0 < reward how U β L := by
  rw [slopeLik_eq hL.zero] at h; exact pos_of_mul_pos_right h (Real.exp_pos _).le

/-- The log of the likelihood at other coefficients and another mean function, from that here. -/
lemma log_lik_sub (hL : IsMean L) (hL' : IsMean L') (h : 0 < slopeLik how U β L) (h' : 0 < slopeLik how U β' L') :
    Real.log (slopeLik how U β' L') - Real.log (slopeLik how U β L) =
      cost how U β L - cost how U β' L' + logGains how U L L' + ∑ r : Look U, (hits how U r : ℝ) * inner ℝ (β' - β) (U r.1).z := by
  have g := (slopeLik_pos_iff hL).1 h
  have g' := (slopeLik_pos_iff hL').1 h'
  have r0 := reward_pos hL h
  have r0' := reward_pos hL' h'
  have e : Real.log (reward how U β' L') - Real.log (reward how U β L) = logGains how U L L' + ∑ r : Look U, (hits how U r : ℝ) * inner ℝ (β' - β) (U r.1).z := by
    have f0 : ∀ r : Look U, (0 : ℝ) < (hits how U r).factorial := fun r => by exact_mod_cast Nat.factorial_pos _
    have ne : ∀ {β : E} {L : ℝ → ℝ}, IsMean L → (∀ r : Look U, hits how U r ≠ 0 → 0 < gain how U L r) → ∀ r : Look U,
        0 < (Real.exp (inner ℝ β (U r.1).z) * gain how U L r) ^ hits how U r := fun hL hg r => by
      by_cases hr : hits how U r = 0
      · rw [hr, pow_zero]; exact one_pos
      · exact pow_pos (mul_pos (Real.exp_pos _) (hg r hr)) _
    rw [reward, reward, Real.log_prod fun r _ => (div_pos (ne hL' g' r) (f0 r)).ne', Real.log_prod fun r _ => (div_pos (ne hL g r) (f0 r)).ne',
      logGains, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Real.log_div (ne hL' g' r).ne' (f0 r).ne', Real.log_div (ne hL g r).ne' (f0 r).ne', Real.log_pow, Real.log_pow]
    by_cases hr : hits how U r = 0
    · simp [hr]
    · rw [Real.log_mul (Real.exp_pos _).ne' (g' r hr).ne', Real.log_mul (Real.exp_pos _).ne' (g r hr).ne', Real.log_exp, Real.log_exp, Real.log_div (g' r hr).ne' (g r hr).ne', inner_sub_left]
      ring
  rw [slopeLik_eq hL.zero, slopeLik_eq hL'.zero, Real.log_mul (Real.exp_pos _).ne' r0'.ne', Real.log_mul (Real.exp_pos _).ne' r0.ne', Real.log_exp, Real.log_exp]
  linarith

/-- On the way from the best mean function to another the log of the likelihood does not rise. -/
lemma best_step (hM : IsMean M) (hbest : slopeLik how U β M = highest how U β) (hL : IsMean L) (h : 0 < slopeLik how U β L) {s : ℝ} (h0 : 0 < s) (h1 : s < 1) :
    s * logGains how U M L ≤ cost how U β (between (1 - s) s M L) - cost how U β M := by
  have hp : 0 < slopeLik how U β M := hbest ▸ highest_pos
  have hs : (1 - s) • β + s • β = β := by rw [← add_smul]; simp
  have hm := isMean_between (sub_pos.2 h1) h0 hM hL
  have r1 := reward_between (how := how) (U := U) (β := β) (β' := β) (sub_pos.2 h1) h0 (by ring) hM hL
  rw [hs] at r1
  have q1 := reward_pos hM hp
  have q2 := reward_pos hL h
  have q3 : 0 < reward how U β M ^ (1 - s) * reward how U β L ^ s := mul_pos (Real.rpow_pos_of_pos q1 _) (Real.rpow_pos_of_pos q2 _)
  have h2 := Real.log_le_log q3 r1
  rw [Real.log_mul (Real.rpow_pos_of_pos q1 _).ne' (Real.rpow_pos_of_pos q2 _).ne', Real.log_rpow q1, Real.log_rpow q2] at h2
  have h3 : slopeLik how U β (between (1 - s) s M L) ≤ slopeLik how U β M := hbest ▸ le_highest hm
  rw [slopeLik_eq hm.zero, slopeLik_eq hM.zero] at h3
  have h4 := Real.log_le_log (mul_pos (Real.exp_pos _) (q3.trans_le r1)) h3
  rw [Real.log_mul (Real.exp_pos _).ne' (q3.trans_le r1).ne', Real.log_mul (Real.exp_pos _).ne' q1.ne', Real.log_exp, Real.log_exp] at h4
  have h5 := log_lik_sub hM hL hp h
  rw [sub_self] at h5
  simp only [inner_zero_left, mul_zero, Finset.sum_const_zero, add_zero] at h5
  rw [slopeLik_eq hM.zero, slopeLik_eq hL.zero, Real.log_mul (Real.exp_pos _).ne' q2.ne', Real.log_mul (Real.exp_pos _).ne' q1.ne', Real.log_exp, Real.log_exp] at h5
  have h6 : logGains how U M L = Real.log (reward how U β L) - Real.log (reward how U β M) := by linarith
  rw [h6]; nlinarith

/-- Where the best mean function is above 0 at an end, so is every other under which the counts can happen. -/
lemma pos_of_best_pos (hM : IsMean M) (hbest : slopeLik how U β M = highest how U β) (hL : IsMean L) (h : 0 < slopeLik how U β L) {k : Σ _ : ι, ℝ}
    (hk : k ∈ allEnds how U) (hMk : 0 < M k.2) : 0 < L k.2 := by
  classical
  refine lt_of_le_of_ne (mean_nonneg hL (ends_pos' hk).le) fun e => ?_
  set m := meanAt U β M k with hm
  have m0 : 0 < m := mul_pos (Real.exp_pos _) hMk
  set K := cost how U β L - cost how U β M - logGains how U M L with hK
  have key : ∀ s, 0 < s → s < 1 → (1 - s) * m ≤ s * K := fun s h0 h1 => by
    have h2 := best_step hM hbest hL h h0 h1
    have h3 : cost how U β (between (1 - s) s M L) + (1 - s) * m ≤ (1 - s) * cost how U β M + s * cost how U β L := by
      rw [cost_sigma, cost_sigma, cost_sigma, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.add_sum_erase _ _ hk, ← Finset.add_sum_erase _ _ hk]
      have e1 : meanAt U β (between (1 - s) s M L) k = 0 := by rw [meanAt, between, ← e, Real.zero_rpow h0.ne']; ring
      have e2 : meanAt U β L k = 0 := by rw [meanAt, ← e, mul_zero]
      have h4 : ∑ x ∈ (allEnds how U).erase k, meanAt U β (between (1 - s) s M L) x ≤ ∑ x ∈ (allEnds how U).erase k, ((1 - s) * meanAt U β M x + s * meanAt U β L x) :=
        Finset.sum_le_sum fun x hx => by
          have hx' := ends_pos' (Finset.mem_of_mem_erase hx)
          have h5 := Real.geom_mean_le_arith_mean2_weighted (sub_pos.2 h1).le h0.le (mean_nonneg hM hx'.le) (mean_nonneg hL hx'.le) (by ring)
          rw [meanAt, meanAt, meanAt, between]
          calc _ ≤ Real.exp (inner ℝ β (U x.1).z) * ((1 - s) * M x.2 + s * L x.2) := mul_le_mul_of_nonneg_left h5 (Real.exp_pos _).le
            _ = _ := by ring
      rw [e1, e2, ← hm]; linarith
    rw [hK]; nlinarith
  have hd : 0 < 2 * (m + |K|) := by positivity
  have h1 := key (m / (2 * (m + |K|))) (div_pos m0 hd) (by rw [div_lt_one hd]; linarith [abs_nonneg K])
  have h2 : m / (2 * (m + |K|)) ≤ 1 / 2 := by rw [div_le_div_iff₀ hd two_pos]; nlinarith [abs_nonneg K]
  have h3 : m / (2 * (m + |K|)) * K < m / 2 := by
    calc m / (2 * (m + |K|)) * K ≤ m / (2 * (m + |K|)) * |K| := mul_le_mul_of_nonneg_left (le_abs_self K) (div_pos m0 hd).le
      _ < m / 2 := by rw [div_mul_eq_mul_div, div_lt_div_iff₀ hd two_pos]; nlinarith [abs_nonneg K]
  nlinarith

/-- **The slope at the best mean function** towards any other is not above 0: what the logs of the gains add is at most what the logs of the means take. -/
lemma best_first_order (hM : IsMean M) (hbest : slopeLik how U β M = highest how U β) (hL : IsMean L) (h : 0 < slopeLik how U β L) :
    logGains how U M L ≤ ∑ k ∈ allEnds how U, meanAt U β M k * Real.log (L k.2 / M k.2) := by
  have key : ∀ s ∈ Ioo (0 : ℝ) 1, logGains how U M L ≤ ∑ k ∈ allEnds how U, meanAt U β M k * Real.log (L k.2 / M k.2) * Real.exp (s * Real.log (L k.2 / M k.2)) := fun s hs => by
    have h2 := best_step hM hbest hL h hs.1 hs.2
    have h3 : cost how U β (between (1 - s) s M L) - cost how U β M ≤
        s * ∑ k ∈ allEnds how U, meanAt U β M k * Real.log (L k.2 / M k.2) * Real.exp (s * Real.log (L k.2 / M k.2)) := by
      rw [cost_sigma, cost_sigma, ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_le_sum fun k hk => ?_
      rcases (mean_nonneg hM (ends_pos' hk).le).eq_or_lt with e | hMk
      · rw [meanAt, meanAt, between, ← e, Real.zero_rpow (sub_pos.2 hs.2).ne']; simp
      · have hLk := pos_of_best_pos hM hbest hL h hk hMk
        set l := Real.log (L k.2 / M k.2) with hl
        have e1 : between (1 - s) s M L k.2 = M k.2 * Real.exp (s * l) := by
          have : L k.2 = M k.2 * Real.exp l := by rw [hl, Real.exp_log (div_pos hLk hMk)]; field_simp
          rw [between, this, Real.mul_rpow hMk.le (Real.exp_pos _).le, ← mul_assoc, ← Real.rpow_add hMk, sub_add_cancel, Real.rpow_one, ← Real.exp_mul, mul_comm l s]
        have h4 : Real.exp (s * l) - 1 ≤ s * l * Real.exp (s * l) := by
          have := Real.add_one_le_exp (-(s * l))
          have h5 := mul_le_mul_of_nonneg_right this (Real.exp_pos (s * l)).le
          rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at h5
          linarith
        rw [meanAt, meanAt, e1]
        have h6 : 0 ≤ Real.exp (inner ℝ β (U k.1).z) * M k.2 := mul_nonneg (Real.exp_pos _).le hMk.le
        have := mul_le_mul_of_nonneg_left h4 h6
        linarith
    exact le_of_mul_le_mul_left (h2.trans h3) hs.1
  have hc : Tendsto (fun s : ℝ => ∑ k ∈ allEnds how U, meanAt U β M k * Real.log (L k.2 / M k.2) * Real.exp (s * Real.log (L k.2 / M k.2))) (𝓝[>] 0)
      (𝓝 (∑ k ∈ allEnds how U, meanAt U β M k * Real.log (L k.2 / M k.2))) := by
    have : Continuous fun s : ℝ => ∑ k ∈ allEnds how U, meanAt U β M k * Real.log (L k.2 / M k.2) * Real.exp (s * Real.log (L k.2 / M k.2)) := by fun_prop
    have h1 := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa using h1
  exact ge_of_tendsto hc (eventually_of_mem (Ioo_mem_nhdsGT one_pos) key)

/-! ## An inequality of numbers -/

lemma log_ge_rational {x : ℝ} (hx : 0 < x) : (x - 1) * (5 * x + 1) / (2 * x * (x + 2)) ≤ Real.log x := by
  let h : ℝ → ℝ := fun x => Real.log x - (x - 1) * (5 * x + 1) / (2 * x * (x + 2))
  have hd : ∀ y, 0 < y → HasDerivAt h ((y - 1) ^ 3 / (y ^ 2 * (y + 2) ^ 2)) y := fun y hy => by
    have h1 : HasDerivAt (fun x : ℝ => (x - 1) * (5 * x + 1)) (1 * (5 * y + 1) + (y - 1) * (5 * 1)) y :=
      ((hasDerivAt_id y).sub_const 1).mul (((hasDerivAt_id y).const_mul 5).add_const 1)
    have h2 : HasDerivAt (fun x : ℝ => 2 * x * (x + 2)) (2 * 1 * (y + 2) + 2 * y * 1) y := ((hasDerivAt_id y).const_mul 2).mul ((hasDerivAt_id y).add_const 2)
    have h3 : 2 * y * (y + 2) ≠ 0 := by positivity
    convert (Real.hasDerivAt_log hy.ne').sub (h1.div h2 h3) using 1
    field_simp
    ring
  have h1 : h 1 = 0 := by simp [h]
  have hc : ContinuousOn h (Ioi 0) := fun y hy => (hd y hy).continuousAt.continuousWithinAt
  have : 0 ≤ h x := by
    rcases le_total 1 x with hx1 | hx1
    · have := monotoneOn_of_deriv_nonneg (convex_Ici 1) (hc.mono fun y (hy : 1 ≤ y) => mem_Ioi.2 (one_pos.trans_le hy)) (fun y hy => by
        rw [interior_Ici] at hy; exact (hd y (one_pos.trans hy)).differentiableAt.differentiableWithinAt) (fun y hy => by
        rw [interior_Ici] at hy; rw [(hd y (one_pos.trans hy)).deriv]
        exact div_nonneg (pow_nonneg (sub_nonneg.2 (le_of_lt hy)) 3) (by positivity)) (mem_Ici.2 le_rfl) (mem_Ici.2 hx1) hx1
      rwa [h1] at this
    · have := antitoneOn_of_deriv_nonpos (convex_Ioc 0 1) (hc.mono fun y hy => hy.1) (fun y hy => by
        rw [interior_Ioc] at hy; exact (hd y hy.1).differentiableAt.differentiableWithinAt) (fun y hy => by
        rw [interior_Ioc] at hy; rw [(hd y hy.1).deriv]
        exact div_nonpos_of_nonpos_of_nonneg (Odd.pow_nonpos (by decide) (sub_nonpos.2 hy.2.le)) (by positivity)) (show x ∈ Ioc (0 : ℝ) 1 from ⟨hx, hx1⟩)
          (show (1 : ℝ) ∈ Ioc (0 : ℝ) 1 from ⟨one_pos, le_rfl⟩) hx1
      rwa [h1] at this
  exact sub_nonneg.1 this

/-- `3 (x - 1)² ≤ (2 x + 4)(x log x - x + 1)`, for `x = a / b`. -/
lemma square_le_kl {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : 0 < a → 0 < b) : 3 * (a - b) ^ 2 ≤ (2 * a + 4 * b) * (b - a - a * Real.log (b / a)) := by
  rcases ha.eq_or_lt with rfl | ha
  · simp; nlinarith
  have hb := hab ha
  have h1 := log_ge_rational (div_pos ha hb)
  have e : Real.log (b / a) = -Real.log (a / b) := by rw [← Real.log_inv, inv_div]
  have e2 : (a / b - 1) * (5 * (a / b) + 1) / (2 * (a / b) * (a / b + 2)) = (a - b) * (5 * a + b) / (2 * a * (a + 2 * b)) := by field_simp
  rw [e2, div_le_iff₀ (by positivity)] at h1
  rw [e]
  nlinarith

/-! ## Theorem 24 -/

/-- The slope of the log of the highest likelihood at `β`, from the best mean function `M` there: the page's `g*`. -/
noncomputable def slopeOf (how : Bool) (U : ι → Inspected E) (β : E) (M : ℝ → ℝ) : E :=
  ∑ i, ∑ t ∈ (U i).ends how, (((U i).until t : ℝ) - Real.exp (inner ℝ β (U i).z) * M t) • (U i).z

lemma inner_slopeOf (v : E) : inner ℝ (slopeOf how U β M) v = slopeAt how U β M v := by
  simp only [slopeOf, slopeAt, sum_inner, inner_smul_left, RCLike.conj_to_real]

/-- All events of a unit go with its covariates. -/
lemma sum_hits_inner (v : E) : ∑ r : Look U, (hits how U r : ℝ) * inner ℝ v (U r.1).z = ∑ k ∈ allEnds how U, ((U k.1).until k.2 : ℝ) * inner ℝ v (U k.1).z := by
  rw [Fintype.sum_sigma, allEnds, Finset.sum_sigma]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h : ((∑ t : {t // t ∈ (U i).visits}, hits how U ⟨i, t⟩ : ℕ) : ℝ) = ((∑ t ∈ (U i).ends how, (U i).until t : ℕ) : ℝ) := congrArg _ (sum_hits i)
  push_cast at h
  have h1 := congrArg (· * inner ℝ v (U i).z) h
  simp only [Finset.sum_mul] at h1
  exact h1

lemma slopeAt_sigma (v : E) : slopeAt how U β L v = ∑ k ∈ allEnds how U, (((U k.1).until k.2 : ℝ) - meanAt U β L k) * inner ℝ (U k.1).z v := by
  rw [allEnds, Finset.sum_sigma]; rfl

/-- It is a slope: the log of the highest likelihood lies below the plane with it. -/
lemma slopeOf_above (hM : IsMean M) (hbest : slopeLik how U β M = highest how U β) (β' : E) :
    Real.log (highest how U β') ≤ Real.log (highest how U β) + inner ℝ (slopeOf how U β M) (β' - β) := by
  obtain ⟨L, hL, e⟩ := exists_highest how U β'
  have hp : 0 < slopeLik how U β M := hbest ▸ highest_pos
  have hp' : 0 < slopeLik how U β' L := e ▸ highest_pos
  have hq : 0 < slopeLik how U β L := (slopeLik_pos_iff hL).2 ((slopeLik_pos_iff hL).1 hp')
  have h1 := log_lik_sub hM hL hp hp'
  have h2 := best_first_order hM hbest hL hq
  rw [← e, ← hbest, inner_slopeOf, slopeAt_sigma]
  rw [sum_hits_inner, cost_sigma, cost_sigma] at h1
  have h3 : ∑ k ∈ allEnds how U, (meanAt U β M k + meanAt U β M k * Real.log (L k.2 / M k.2) + meanAt U β M k * inner ℝ (β' - β) (U k.1).z) ≤ ∑ k ∈ allEnds how U, meanAt U β' L k := by
    refine Finset.sum_le_sum fun k hk => ?_
    rcases (mean_nonneg hM (ends_pos' hk).le).eq_or_lt with e0 | hMk
    · have : meanAt U β M k = 0 := by rw [meanAt, ← e0, mul_zero]
      rw [this]; simpa using meanAt_nonneg hL hk
    · have hLk := pos_of_best_pos hM hbest hL hq hk hMk
      have e1 : meanAt U β' L k = meanAt U β M k * Real.exp (Real.log (L k.2 / M k.2) + inner ℝ (β' - β) (U k.1).z) := by
        rw [meanAt, meanAt, Real.exp_add, Real.exp_log (div_pos hLk hMk), inner_sub_left, Real.exp_sub]
        have := (Real.exp_pos (inner ℝ β (U k.1).z)).ne'
        field_simp
      rw [e1]
      have := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (Real.log (L k.2 / M k.2) + inner ℝ (β' - β) (U k.1).z)) (meanAt_nonneg (U := U) (β := β) hM hk)
      linarith
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib] at h3
  have h4 : ∑ k ∈ allEnds how U, (((U k.1).until k.2 : ℝ) - meanAt U β M k) * inner ℝ (U k.1).z (β' - β) =
      ∑ k ∈ allEnds how U, ((U k.1).until k.2 : ℝ) * inner ℝ (β' - β) (U k.1).z - ∑ k ∈ allEnds how U, meanAt U β M k * inner ℝ (β' - β) (U k.1).z := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by rw [real_inner_comm]; ring
  rw [h4]; linarith

/-- What a mean function is short of the best is at least what the means alone are. -/
lemma kl_le (hM : IsMean M) (hbest : slopeLik how U β M = highest how U β) (hL : IsMean L) {ε : ℝ} (h : 0 < slopeLik how U β L)
    (hε : highest how U β ≤ Real.exp ε * slopeLik how U β L) :
    ∑ k ∈ allEnds how U, (meanAt U β L k - meanAt U β M k - meanAt U β M k * Real.log (meanAt U β L k / meanAt U β M k)) ≤ ε := by
  have hp : 0 < slopeLik how U β M := hbest ▸ highest_pos
  have h1 := log_lik_sub hM hL hp h
  have h2 := best_first_order hM hbest hL h
  have h3 := Real.log_le_log highest_pos hε
  rw [Real.log_mul (Real.exp_pos _).ne' h.ne', Real.log_exp, ← hbest] at h3
  rw [sub_self, cost_sigma, cost_sigma] at h1
  simp only [inner_zero_left, mul_zero, Finset.sum_const_zero, add_zero] at h1
  have e : ∀ k : Σ _ : ι, ℝ, meanAt U β L k / meanAt U β M k = L k.2 / M k.2 := fun k => mul_div_mul_left _ _ (Real.exp_pos _).ne'
  simp only [e, Finset.sum_sub_distrib]
  linarith

/-- **Theorem 24** of nonparametric.rst, the error of a slope. At given coefficients `β` let the mean function `L` be at most `ε` short of the best one in the log of the likelihood. There is a slope `g` of the
log `P` of the highest likelihood at `β` (`P` lies below the plane with it) from which the slope worked out from the means of `L` differs, along every direction `v`, by at most
`√(2 ε Q) + 2/3 ε V`, where `Q` is the sum of the means times the squares of the covariates along `v`, and `V` is at least the size of each of these. -/
theorem slopes_slope_error (hL : IsMean L) {ε : ℝ} (hε : highest how U β ≤ Real.exp ε * slopeLik how U β L) :
    ∃ g : E, (∀ β', Real.log (highest how U β') ≤ Real.log (highest how U β) + inner ℝ g (β' - β)) ∧
      ∀ (v : E) (V : ℝ), 0 ≤ V → (∀ i, |inner ℝ (U i).z v| ≤ V) → |slopeAt how U β L v - inner ℝ g v| ≤
        √(2 * ε * ∑ i, ∑ t ∈ (U i).ends how, Real.exp (inner ℝ β (U i).z) * L t * inner ℝ (U i).z v ^ 2) + 2 / 3 * ε * V := by
  obtain ⟨M, hM, hbest⟩ := exists_highest how U β
  have h : 0 < slopeLik how U β L := pos_of_mul_pos_right (highest_pos.trans_le hε) (Real.exp_pos _).le
  refine ⟨slopeOf how U β M, slopeOf_above hM hbest, fun v V V0 hV => ?_⟩
  set A := allEnds how U with hA
  set m := meanAt U β L with hm
  set n := meanAt U β M with hn
  let x : (Σ _ : ι, ℝ) → ℝ := fun k => inner ℝ (U k.1).z v
  have eQ : ∑ i, ∑ t ∈ (U i).ends how, Real.exp (inner ℝ β (U i).z) * L t * inner ℝ (U i).z v ^ 2 = ∑ k ∈ A, m k * x k ^ 2 := by rw [hA, allEnds, Finset.sum_sigma]; rfl
  rw [eQ]
  set Q := ∑ k ∈ A, m k * x k ^ 2 with hQ
  have m0 : ∀ k ∈ A, 0 ≤ m k := fun k hk => meanAt_nonneg hL hk
  have n0 : ∀ k ∈ A, 0 ≤ n k := fun k hk => meanAt_nonneg hM hk
  have hx : ∀ k, |x k| ≤ V := fun k => hV k.1
  let q : (Σ _ : ι, ℝ) → ℝ := fun k => m k - n k - n k * Real.log (m k / n k)
  have sq : ∀ k ∈ A, 3 * (n k - m k) ^ 2 ≤ (2 * n k + 4 * m k) * q k := fun k hk =>
    square_le_kl (n0 k hk) (m0 k hk) fun hpos => mul_pos (Real.exp_pos _) (pos_of_best_pos hM hbest hL h hk (pos_of_mul_pos_right hpos (Real.exp_pos _).le))
  have q0 : ∀ k ∈ A, 0 ≤ q k := fun k hk => by
    by_contra hc
    have h1 := sq k hk
    have h2 := n0 k hk
    have h3 := m0 k hk
    rcases (by positivity : 0 ≤ 2 * n k + 4 * m k).eq_or_lt with h4 | h4
    · have a : n k = 0 := by linarith
      have b : m k = 0 := by linarith
      exact hc (by simp [q, a, b])
    · nlinarith [mul_pos h4 (neg_pos.2 (not_le.1 hc)), sq_nonneg (n k - m k)]
  have hkl : ∑ k ∈ A, q k ≤ ε := kl_le hM hbest hL h hε
  have ε0 : 0 ≤ ε := (Finset.sum_nonneg q0).trans hkl
  set X := ∑ k ∈ A, |n k - m k| * |x k| with hX
  have X0 : 0 ≤ X := Finset.sum_nonneg fun k _ => by positivity
  have hdiff : |slopeAt how U β L v - inner ℝ (slopeOf how U β M) v| ≤ X := by
    rw [inner_slopeOf, slopeAt_sigma, slopeAt_sigma, ← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => le_of_eq ?_)
    rw [← abs_mul]; congr 1; simp only [x, hm, hn]; ring
  have cauchy : X ^ 2 ≤ (∑ k ∈ A, q k) * ∑ k ∈ A, (2 * n k + 4 * m k) / 3 * x k ^ 2 := by
    refine Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul A q0 (fun k hk => ?_) fun k hk => ?_
    · have := n0 k hk; have := m0 k hk; positivity
    · rw [mul_pow, sq_abs, sq_abs]
      have := mul_le_mul_of_nonneg_right (sq k hk) (sq_nonneg (x k))
      nlinarith
  have hsum : ∑ k ∈ A, (2 * n k + 4 * m k) / 3 * x k ^ 2 ≤ (6 * Q + 2 * V * X) / 3 := by
    have e : (6 * Q + 2 * V * X) / 3 = ∑ k ∈ A, (6 * (m k * x k ^ 2) + 2 * V * (|n k - m k| * |x k|)) / 3 := by
      rw [hQ, hX, ← Finset.sum_div, Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
    rw [e]
    refine Finset.sum_le_sum fun k _ => ?_
    have h1 : (n k - m k) * x k ^ 2 ≤ |n k - m k| * (V * |x k|) := by
      calc (n k - m k) * x k ^ 2 ≤ |n k - m k| * x k ^ 2 := mul_le_mul_of_nonneg_right (le_abs_self _) (sq_nonneg _)
        _ = |n k - m k| * (|x k| * |x k|) := by rw [abs_mul_abs_self, pow_two]
        _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hx k) (abs_nonneg _)) (abs_nonneg _)
    linarith
  have Q0 : 0 ≤ Q := Finset.sum_nonneg fun k hk => mul_nonneg (m0 k hk) (sq_nonneg _)
  have big : X ^ 2 ≤ 2 * ε * Q + 2 / 3 * ε * V * X := by
    have h1 : 0 ≤ ∑ k ∈ A, (2 * n k + 4 * m k) / 3 * x k ^ 2 := Finset.sum_nonneg fun k hk => by have := n0 k hk; have := m0 k hk; positivity
    calc X ^ 2 ≤ ε * ((6 * Q + 2 * V * X) / 3) := cauchy.trans (mul_le_mul hkl hsum h1 ε0)
      _ = _ := by ring
  refine hdiff.trans ?_
  by_contra hc
  have hc := not_le.1 hc
  have s0 := Real.sqrt_nonneg (2 * ε * Q)
  have s1 := Real.sq_sqrt (by positivity : 0 ≤ 2 * ε * Q)
  have h1 : √(2 * ε * Q) < X - 2 / 3 * ε * V := by linarith
  have hw : 0 ≤ 2 / 3 * ε * V := by positivity
  nlinarith

end Surpyval.NonparametricSlopes

#print axioms Surpyval.NonparametricSlopes.slopes_slope_error
