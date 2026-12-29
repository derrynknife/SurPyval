import SurpyvalProofs.NonparametricSlopesExist

/-!
# One height

**Theorem 23** of `docs/proofs/nonparametric.rst`: in the log of the mean function and the coefficients both panel likelihoods are log-concave. Halfway on that scale is the weighted geometric mean of two
mean functions, which also has its meaning where one of them is 0.

* `slopes_log_concave`: between two answers the likelihood is at least the weighted geometric mean of theirs.
* `slopes_no_lower_peak`, `slopes_no_peak_at_zero`: every point between a worse answer and a better one gains.
* `slopes_peak_best`: every peak is a best answer. As near as one likes to an answer that is not a best one there is a better one.
* `slopes_highest_concave`: the log of the highest likelihood at given coefficients is concave in them.
-/

set_option linter.unusedSectionVars false

open Set Filter Topology

namespace Surpyval.NonparametricSlopes

open NP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*} [Fintype ι] {how : Bool} {U : ι → Inspected E} {β β' : E} {L L' : ℝ → ℝ} {a b : ℝ}

/-- The mean function whose log is `a log L + b log L'`; 0 where one of the two is. -/
noncomputable def between (a b : ℝ) (L L' : ℝ → ℝ) (t : ℝ) : ℝ := L t ^ a * L' t ^ b

lemma isMean_between (ha : 0 < a) (hb : 0 < b) (hL : IsMean L) (hL' : IsMean L') : IsMean (between a b L L') where
  zero := by rw [between, hL.zero, Real.zero_rpow ha.ne', zero_mul]
  mono := fun s hs t ht hst => mul_le_mul (Real.rpow_le_rpow (mean_nonneg hL hs) (hL.mono hs ht hst) ha.le)
    (Real.rpow_le_rpow (mean_nonneg hL' hs) (hL'.mono hs ht hst) hb.le) (Real.rpow_nonneg (mean_nonneg hL' hs) _) (Real.rpow_nonneg (mean_nonneg hL ht) _)

/-- Hölder's inequality for two terms. -/
lemma geom_add_le (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) {x y u v : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hu : 0 ≤ u) (hv : 0 ≤ v) :
    x ^ a * y ^ b + u ^ a * v ^ b ≤ (x + u) ^ a * (y + v) ^ b := by
  rcases (add_nonneg hx hu).eq_or_lt with h | h1
  · have e1 : x = 0 := by linarith
    have e2 : u = 0 := by linarith
    simp [e1, e2, Real.zero_rpow ha.ne']
  rcases (add_nonneg hy hv).eq_or_lt with h | h2
  · have e1 : y = 0 := by linarith
    have e2 : v = 0 := by linarith
    simp [e1, e2, Real.zero_rpow hb.ne']
  have key : ∀ {p q : ℝ}, 0 ≤ p → 0 ≤ q → p ^ a * q ^ b ≤ (a * (p / (x + u)) + b * (q / (y + v))) * ((x + u) ^ a * (y + v) ^ b) := fun {p q} hp hq => by
    have h3 := Real.geom_mean_le_arith_mean2_weighted ha.le hb.le (div_nonneg hp h1.le) (div_nonneg hq h2.le) hab
    rw [Real.div_rpow hp h1.le, Real.div_rpow hq h2.le] at h3
    have h4 := Real.rpow_pos_of_pos h1 a
    have h5 := Real.rpow_pos_of_pos h2 b
    calc p ^ a * q ^ b = p ^ a / (x + u) ^ a * (q ^ b / (y + v) ^ b) * ((x + u) ^ a * (y + v) ^ b) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_right h3 (mul_pos h4 h5).le
  have h3 := key hx hy
  have h4 := key hu hv
  have e : a * (x / (x + u)) + b * (y / (y + v)) + (a * (u / (x + u)) + b * (v / (y + v))) = 1 := by
    have e1 : x / (x + u) + u / (x + u) = 1 := by rw [← add_div, div_self h1.ne']
    have e2 : y / (y + v) + v / (y + v) = 1 := by rw [← add_div, div_self h2.ne']
    linear_combination a * e1 + b * e2 + hab
  calc _ ≤ _ := add_le_add h3 h4
    _ = (a * (x / (x + u)) + b * (y / (y + v)) + (a * (u / (x + u)) + b * (v / (y + v)))) * ((x + u) ^ a * (y + v) ^ b) := by ring
    _ = _ := by rw [e, one_mul]

lemma weight_between (z : E) : Real.exp (inner ℝ (a • β + b • β') z) = Real.exp (inner ℝ β z) ^ a * Real.exp (inner ℝ β' z) ^ b := by
  rw [← Real.exp_mul, ← Real.exp_mul, ← Real.exp_add, inner_add_left, inner_smul_left, inner_smul_left]
  simp only [RCLike.conj_to_real]; ring_nf

lemma cost_between (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (hL : IsMean L) (hL' : IsMean L') :
    cost how U (a • β + b • β') (between a b L L') ≤ a * cost how U β L + b * cost how U β' L' := by
  rw [cost, cost, cost, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun t ht => ?_
  have h1 := mean_nonneg hL (ends_pos (U i) ht).le
  have h2 := mean_nonneg hL' (ends_pos (U i) ht).le
  have h3 := Real.geom_mean_le_arith_mean2_weighted ha.le hb.le (mul_nonneg (Real.exp_pos (inner ℝ β (U i).z)).le h1) (mul_nonneg (Real.exp_pos (inner ℝ β' (U i).z)).le h2) hab
  rw [Real.mul_rpow (Real.exp_pos _).le h1, Real.mul_rpow (Real.exp_pos _).le h2] at h3
  rw [weight_between, between]
  calc _ = Real.exp (inner ℝ β (U i).z) ^ a * L t ^ a * (Real.exp (inner ℝ β' (U i).z) ^ b * L' t ^ b) := by ring
    _ ≤ _ := h3

lemma gain_between (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (hL : IsMean L) (hL' : IsMean L') (r : Look U) :
    gain how U L r ^ a * gain how U L' r ^ b ≤ gain how U (between a b L L') r := by
  have s0 : (0 : ℝ) ≤ if how then 0 else (U r.1).before r.2 := by split_ifs; exacts [le_rfl, before_nonneg _ _]
  have g1 := gain_nonneg (how := how) hL r
  have g2 := gain_nonneg (how := how) hL' r
  have h1 := geom_add_le ha hb hab g1 g2 (mean_nonneg hL s0) (mean_nonneg hL' s0)
  simp only [gain_eq, sub_add_cancel] at h1
  simp only [gain_eq, between]
  linarith

lemma reward_between (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (hL : IsMean L) (hL' : IsMean L') :
    reward how U β L ^ a * reward how U β' L' ^ b ≤ reward how U (a • β + b • β') (between a b L L') := by
  have nn : ∀ (β : E) {L : ℝ → ℝ}, IsMean L → ∀ r : Look U, 0 ≤ Real.exp (inner ℝ β (U r.1).z) * gain how U L r := fun β L hL r => mul_nonneg (Real.exp_pos _).le (gain_nonneg hL r)
  have f0 : ∀ r : Look U, (0 : ℝ) < (hits how U r).factorial := fun r => by exact_mod_cast Nat.factorial_pos _
  rw [reward, reward, reward, ← Real.finsetProd_rpow _ _ fun r _ => div_nonneg (pow_nonneg (nn β hL r) _) (f0 r).le,
    ← Real.finsetProd_rpow _ _ fun r _ => div_nonneg (pow_nonneg (nn β' hL' r) _) (f0 r).le, ← Finset.prod_mul_distrib]
  refine Finset.prod_le_prod₀ (fun r _ => mul_nonneg (Real.rpow_nonneg (div_nonneg (pow_nonneg (nn β hL r) _) (f0 r).le) _)
    (Real.rpow_nonneg (div_nonneg (pow_nonneg (nn β' hL' r) _) (f0 r).le) _)) fun r _ => ?_
  rw [Real.div_rpow (pow_nonneg (nn β hL r) _) (f0 r).le, Real.div_rpow (pow_nonneg (nn β' hL' r) _) (f0 r).le, div_mul_div_comm, ← Real.rpow_add (f0 r), hab, Real.rpow_one,
    ← Real.rpow_natCast, ← Real.rpow_natCast, ← Real.rpow_mul (nn β hL r), ← Real.rpow_mul (nn β' hL' r), mul_comm _ a, mul_comm _ b, Real.rpow_mul (nn β hL r),
    Real.rpow_mul (nn β' hL' r), Real.rpow_natCast, Real.rpow_natCast, ← mul_pow]
  refine div_le_div_of_nonneg_right (pow_le_pow_left₀ (mul_nonneg (Real.rpow_nonneg (nn β hL r) _) (Real.rpow_nonneg (nn β' hL' r) _)) ?_ _) (f0 r).le
  rw [weight_between, Real.mul_rpow (Real.exp_pos _).le (gain_nonneg hL r), Real.mul_rpow (Real.exp_pos _).le (gain_nonneg hL' r)]
  calc _ = Real.exp (inner ℝ β (U r.1).z) ^ a * Real.exp (inner ℝ β' (U r.1).z) ^ b * (gain how U L r ^ a * gain how U L' r ^ b) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (gain_between ha hb hab hL hL' r) (mul_nonneg (Real.rpow_nonneg (Real.exp_pos _).le _) (Real.rpow_nonneg (Real.exp_pos _).le _))

/-- **Theorem 23** of nonparametric.rst. In the log of the mean function and the coefficients both likelihoods are log-concave: at the point between two answers, with the shares `a` and `b`, the
likelihood is at least `ℓ ^ a * ℓ' ^ b`. That point is a mean function too, 0 where one of the two is. -/
theorem slopes_log_concave (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (hL : IsMean L) (hL' : IsMean L') :
    IsMean (between a b L L') ∧ slopeLik how U β L ^ a * slopeLik how U β' L' ^ b ≤ slopeLik how U (a • β + b • β') (between a b L L') := by
  have hm := isMean_between ha hb hL hL'
  refine ⟨hm, ?_⟩
  rw [slopeLik_eq hL.zero, slopeLik_eq hL'.zero, slopeLik_eq hm.zero, Real.mul_rpow (Real.exp_pos _).le (reward_nonneg hL), Real.mul_rpow (Real.exp_pos _).le (reward_nonneg hL')]
  have h1 : Real.exp (-cost how U β L) ^ a * Real.exp (-cost how U β' L') ^ b ≤ Real.exp (-cost how U (a • β + b • β') (between a b L L')) := by
    rw [← Real.exp_mul, ← Real.exp_mul, ← Real.exp_add]
    exact Real.exp_le_exp.2 (by linarith [cost_between (how := how) (U := U) (β := β) (β' := β') ha hb hab hL hL'])
  calc _ = Real.exp (-cost how U β L) ^ a * Real.exp (-cost how U β' L') ^ b * (reward how U β L ^ a * reward how U β' L' ^ b) := by ring
    _ ≤ _ := mul_le_mul h1 (reward_between ha hb hab hL hL') (mul_nonneg (Real.rpow_nonneg (reward_nonneg hL) _) (Real.rpow_nonneg (reward_nonneg hL') _)) (Real.exp_pos _).le

/-- Every point between an answer and a better one is better. (Where the better mean function is 0 and the one in hand is not, the points between are not near the one in hand: for peaks see
`slopes_peak_best`.) -/
theorem slopes_no_lower_peak (hL : IsMean L) (hL' : IsMean L') (h0 : 0 < slopeLik how U β L) (h : slopeLik how U β L < slopeLik how U β' L') (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    slopeLik how U β L < slopeLik how U (a • β + b • β') (between a b L L') := by
  refine lt_of_lt_of_le ?_ (slopes_log_concave ha hb hab hL hL').2
  calc slopeLik how U β L = slopeLik how U β L ^ a * slopeLik how U β L ^ b := by rw [← Real.rpow_add h0, hab, Real.rpow_one]
    _ < _ := mul_lt_mul_of_pos_left (Real.rpow_lt_rpow h0.le h hb) (Real.rpow_pos_of_pos h0 _)

/-- Theorem 23: an answer under which the counts cannot happen is no peak either. A share `s` of any mean function under which they can, however small, makes them possible. -/
theorem slopes_no_peak_at_zero (hL : IsMean L) (hL' : IsMean L') (h0 : slopeLik how U β L = 0) (h : 0 < slopeLik how U β' L') {s : ℝ} (hs : 0 < s) (hs1 : s ≤ 1) (γ : E) :
    IsMean (fun t => (1 - s) * L t + s * L' t) ∧ slopeLik how U β L < slopeLik how U γ fun t => (1 - s) * L t + s * L' t := by
  have hm : IsMean fun t => (1 - s) * L t + s * L' t := by
    refine ⟨by rw [hL.zero, hL'.zero]; ring, fun x hx y hy hxy => ?_⟩
    exact add_le_add (mul_le_mul_of_nonneg_left (hL.mono hx hy hxy) (by linarith)) (mul_le_mul_of_nonneg_left (hL'.mono hx hy hxy) hs.le)
  refine ⟨hm, ?_⟩
  rw [h0]
  refine (slopeLik_pos_iff hm).2 fun r hr => ?_
  have h1 := (slopeLik_pos_iff hL').1 h r hr
  have h2 := gain_nonneg (how := how) hL r
  have e : gain how U (fun t => (1 - s) * L t + s * L' t) r = (1 - s) * gain how U L r + s * gain how U L' r := by simp only [gain_eq]; ring
  rw [e]
  have := mul_pos hs h1
  have := mul_nonneg (sub_nonneg.2 hs1) h2
  linarith

/-- The likelihood changes continuously along the mixes of two mean functions. -/
lemma continuous_mix (hL : IsMean L) (hL' : IsMean L') (β' : E) : Continuous fun s : ℝ => slopeLik how U β' fun t => (1 - s) * L' t + s * L t := by
  have e : (fun s : ℝ => slopeLik how U β' fun t => (1 - s) * L' t + s * L t) =
      fun s : ℝ => Real.exp (-cost how U β' fun t => (1 - s) * L' t + s * L t) * reward how U β' fun t => (1 - s) * L' t + s * L t := by
    funext s; exact slopeLik_eq (by rw [hL.zero, hL'.zero]; ring)
  rw [e]
  simp only [cost, reward, gain_eq]
  fun_prop

/-- An answer that is no worse than any other near it: than any whose coefficients, and whose mean function at every inspection, are within some `ε`. -/
def SlopePeak (how : Bool) (U : ι → Inspected E) (β : E) (L : ℝ → ℝ) : Prop :=
  IsMean L ∧ ∃ ε > 0, ∀ β' L', IsMean L' → ‖β' - β‖ < ε → (∀ i, ∀ t ∈ (U i).visits, |L' t - L t| < ε) → slopeLik how U β' L' ≤ slopeLik how U β L

/-- As near as one likes to an answer that is worse than another there is a better one. -/
theorem slopes_better_near (hL : IsMean L) (hL' : IsMean L') (h : slopeLik how U β L < slopeLik how U β' L') {ε : ℝ} (hε : 0 < ε) :
    ∃ β'' L'', IsMean L'' ∧ ‖β'' - β‖ < ε ∧ (∀ i, ∀ t ∈ (U i).visits, |L'' t - L t| < ε) ∧ slopeLik how U β L < slopeLik how U β'' L'' := by
  have pos : ∀ i, ∀ t ∈ (U i).visits, 0 ≤ L t := fun i t ht => mean_nonneg hL ((U i).visits_pos t ht).le
  rcases (show 0 ≤ slopeLik how U β L by rw [slopeLik_eq hL.zero]; exact mul_nonneg (Real.exp_pos _).le (reward_nonneg hL)).eq_or_lt with h0 | h0
  · -- the counts cannot happen: a small share of the other mean function
    have near : ∀ᶠ s : ℝ in 𝓝[>] 0, ∀ i, ∀ t ∈ (U i).visits, |(1 - s) * L t + s * L' t - L t| < ε := by
      refine Filter.eventually_all.2 fun i => (Filter.eventually_all_finset _).2 fun t _ => ?_
      have c : Continuous fun s : ℝ => |(1 - s) * L t + s * L' t - L t| := by fun_prop
      have := (c.tendsto 0).eventually (gt_mem_nhds (show |(1 - (0 : ℝ)) * L t + 0 * L' t - L t| < ε by simpa using hε))
      exact this.filter_mono nhdsWithin_le_nhds
    obtain ⟨s, hs, hs0, hs1⟩ := (near.and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    have h' : 0 < slopeLik how U β' L' := lt_of_eq_of_lt h0 h
    obtain ⟨hm, hg⟩ := slopes_no_peak_at_zero hL hL' h0.symm h' hs0 hs1.le β
    exact ⟨β, _, hm, by simpa using hε, hs, hg⟩
  · -- a better answer that is 0 only where `L` is
    have ev : ∀ᶠ s : ℝ in 𝓝[>] 0, slopeLik how U β L < slopeLik how U β' fun t => (1 - s) * L' t + s * L t := by
      have := ((continuous_mix (how := how) (U := U) hL hL' β').tendsto 0).eventually (lt_mem_nhds (show slopeLik how U β L < slopeLik how U β' fun t => (1 - (0 : ℝ)) * L' t + 0 * L t by
        simpa using h))
      exact this.filter_mono nhdsWithin_le_nhds
    obtain ⟨s, hs, hs0, hs1⟩ := (ev.and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    set M : ℝ → ℝ := fun t => (1 - s) * L' t + s * L t with hMd
    have hM : IsMean M := by
      refine ⟨by simp only [hMd]; rw [hL.zero, hL'.zero]; ring, fun x hx y hy hxy => ?_⟩
      exact add_le_add (mul_le_mul_of_nonneg_left (hL'.mono hx hy hxy) (by linarith)) (mul_le_mul_of_nonneg_left (hL.mono hx hy hxy) hs0.le)
    have near : ∀ᶠ b : ℝ in 𝓝[>] 0, ∀ i, ∀ t ∈ (U i).visits, |between (1 - b) b L M t - L t| < ε := by
      refine Filter.eventually_all.2 fun i => (Filter.eventually_all_finset _).2 fun t ht => ?_
      rcases (pos i t ht).eq_or_lt with z | z
      · filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with b hb
        rw [between, ← z, Real.zero_rpow (show (1 - b) ≠ 0 from (sub_pos.2 hb.2).ne'), zero_mul]; simpa using hε
      · have mp : 0 < M t := add_pos_of_nonneg_of_pos (mul_nonneg (by linarith) (mean_nonneg hL' ((U i).visits_pos t ht).le)) (mul_pos hs0 z)
        have c : Continuous fun b : ℝ => |L t ^ (1 - b) * M t ^ b - L t| :=
          (((Real.continuous_const_rpow z.ne').comp (continuous_const.sub continuous_id)).mul (Real.continuous_const_rpow mp.ne') |>.sub continuous_const).abs
        have := (c.tendsto 0).eventually (gt_mem_nhds (show |L t ^ (1 - (0 : ℝ)) * M t ^ (0 : ℝ) - L t| < ε by simpa using hε))
        exact this.filter_mono nhdsWithin_le_nhds
    have nearβ : ∀ᶠ b : ℝ in 𝓝[>] 0, ‖(1 - b) • β + b • β' - β‖ < ε := by
      have c : Continuous fun b : ℝ => ‖(1 - b) • β + b • β' - β‖ := by fun_prop
      have := (c.tendsto 0).eventually (gt_mem_nhds (show ‖(1 - (0 : ℝ)) • β + (0 : ℝ) • β' - β‖ < ε by simpa using hε))
      exact this.filter_mono nhdsWithin_le_nhds
    obtain ⟨b, ⟨h1, h2⟩, hb0, hb1⟩ := ((near.and nearβ).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    exact ⟨_, _, isMean_between (by linarith) hb0 hL hM, h2, h1, slopes_no_lower_peak hL hM h0 hs (by linarith) hb0 (by ring)⟩

/-- Theorem 23: **every peak is a best answer**, and the other way round. -/
theorem slopes_peak_best : SlopePeak how U β L ↔ SlopeBest how U β L := by
  constructor
  · rintro ⟨hL, ε, hε, hp⟩
    refine ⟨hL, fun β' L' hL' => ?_⟩
    by_contra hn
    obtain ⟨β'', L'', hm, h1, h2, h3⟩ := slopes_better_near hL hL' (not_le.1 hn) hε
    exact absurd (hp β'' L'' hm h1 h2) (not_le.2 h3)
  · exact fun ⟨hL, hb⟩ => ⟨hL, 1, one_pos, fun β' L' hL' _ _ => hb β' L' hL'⟩

/-! ## The highest value at given coefficients -/

instance : Nonempty {L : ℝ → ℝ // IsMean L} := ⟨⟨_, isMean_id⟩⟩

lemma bdd_highest : BddAbove (range fun L : {L : ℝ → ℝ // IsMean L} => slopeLik how U β L) := ⟨1, by rintro _ ⟨L, rfl⟩; exact slopeLik_le_one L.2⟩

lemma le_highest (hL : IsMean L) : slopeLik how U β L ≤ highest how U β := le_ciSup (f := fun L : {L : ℝ → ℝ // IsMean L} => slopeLik how U β L) bdd_highest ⟨L, hL⟩

lemma highest_pos : 0 < highest how U β := lik_id_pos.trans_le (le_highest isMean_id)

/-- The highest value is reached (Theorem 18). -/
lemma exists_highest (how : Bool) (U : ι → Inspected E) (β : E) : ∃ L, IsMean L ∧ slopeLik how U β L = highest how U β := by
  obtain ⟨L, hL, hbest⟩ := exists_panelBest (C := rowOf how U β) (row_legal β)
  exact ⟨L, hL, le_antisymm (le_highest hL) (ciSup_le fun L' => hbest L' L'.2)⟩

/-- Theorem 23: **the log of the highest likelihood at given coefficients is concave in them**. -/
theorem slopes_highest_concave (how : Bool) (U : ι → Inspected E) : ConcaveOn ℝ univ fun β => Real.log (highest how U β) := by
  refine ⟨convex_univ, fun β _ β' _ a b ha hb hab => ?_⟩
  rcases ha.eq_or_lt with rfl | ha
  · rw [zero_add] at hab; subst hab; simp
  rcases hb.eq_or_lt with rfl | hb
  · rw [add_zero] at hab; subst hab; simp
  obtain ⟨L, hL, e⟩ := exists_highest how U β
  obtain ⟨L', hL', e'⟩ := exists_highest how U β'
  obtain ⟨hm, h⟩ := slopes_log_concave (how := how) (U := U) (β := β) (β' := β') ha hb hab hL hL'
  rw [e, e'] at h
  have h1 := Real.log_le_log (mul_pos (Real.rpow_pos_of_pos highest_pos _) (Real.rpow_pos_of_pos highest_pos _)) (h.trans (le_highest hm))
  rwa [Real.log_mul (Real.rpow_pos_of_pos highest_pos _).ne' (Real.rpow_pos_of_pos highest_pos _).ne', Real.log_rpow highest_pos, Real.log_rpow highest_pos] at h1

end Surpyval.NonparametricSlopes

#print axioms Surpyval.NonparametricSlopes.slopes_log_concave
#print axioms Surpyval.NonparametricSlopes.slopes_no_lower_peak
#print axioms Surpyval.NonparametricSlopes.slopes_no_peak_at_zero
#print axioms Surpyval.NonparametricSlopes.slopes_better_near
#print axioms Surpyval.NonparametricSlopes.slopes_peak_best
#print axioms Surpyval.NonparametricSlopes.slopes_highest_concave
